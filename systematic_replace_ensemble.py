

import os
os.environ['HF_HOME'] = '.transformers/'

import logging
import math
import json
import copy

import torch
from torch import optim

from transformers import AutoTokenizer
from transformers import GptOssForCausalLM
from transformers import DynamicCache


from utils import *
from models import *
from evaluation import *
from training import *

import argparse
from discover_argparser import discover_parser

# Load arguments
parser = argparse.ArgumentParser(parents=[discover_parser], description="Arguments governing model architectures and training")

args = parser.parse_args()

random_seed = args.random_seed

if args.json_args is not None:
    with open(args.json_args, 'rt') as f:
        copy_args = argparse.Namespace()
        copy_args.__dict__.update(json.load(f))
        args = parser.parse_args(namespace=copy_args)

# So that the random seed is not restricted to be the same
# as in the loaded args
args.random_seed = random_seed

random.seed(args.random_seed)
np.random.seed(args.random_seed)
torch.manual_seed(args.random_seed)


####################################################################
# Preliminaries
####################################################################

# Check if we are on a GPU
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')


# Create filenames for saving logs and weights
savename = "tpe_ensemble_" + args.llm_name + "_" + args.discover_role_scheme + "_" + str(args.discover_emb_size) + "_" + str(args.discover_role_emb_size)
if args.analogy_foil is not None:
    log_name = args.log_dir + savename  + "_replace_" + args.analogy_type + "-" + args.analogy_foil + ".log"
else:
    log_name = args.log_dir + savename  + "_replace_" + args.analogy_type + ".log"
if args.analogy_all_bidirectionalspec or args.analogy_all_bidirectional:
    log_name = log_name.replace("replace", "replaceall")
elif args.analogy_self_bidirectionalspec or args.analogy_self_bidirectional:
    log_name = log_name.replace("replace", "replaceself")
elif args.analogy_other_bidirectionalspec or args.analogy_other_bidirectional:
    log_name = log_name.replace("replace", "replaceother")
save_model_name = args.weight_dir + savename + ".weights"

logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, force=True, handlers=[logging.StreamHandler(),logging.FileHandler(log_name)])




####################################################################
# Set up the target LLM to be decomposed
####################################################################

if args.llm_name == "gpt-oss":
    llm_model_name = "openai/gpt-oss-20b"
    tokenizer = AutoTokenizer.from_pretrained(llm_model_name)
    llm_model = GptOssForCausalLM.from_pretrained(llm_model_name, torch_dtype=torch.bfloat16, device_map="auto")
llm_model.eval()
llm_model.requires_grad_(False) 


if args.prefix_filename is not None:
    fi = open(args.data_dir + args.prefix_filename, "r")
    prefix = fi.readline().strip().replace("\\n", "\n").replace("\\t", "\t")
    
    args.prefix_str_length = len(prefix.split())

    tokens = tokenizer([prefix], return_tensors="pt")
    args.prefix_length = len(tokens["input_ids"][0])

logging.info(args)

args.truncate_token = None
if args.truncate_after_strs is not None:
    tokens = tokenizer([args.truncate_after_strs.split(",")[0]], return_tensors="pt")["input_ids"][0]
    if len(tokens) == 1:
        args.truncate_token = tokens[0].item()


####################################################################
# Create data loaders
####################################################################

prefix = args.data_dir + "sentences"

train_set = EnsembleDataLoader(prefix + ".train", args.batch_size, stream=True, batches_per_buffer=1, shuffle=True, headers=True, encoding_model=llm_model, tokenizer=tokenizer, add_space=args.add_space, prefix_length=args.prefix_length, suffix_length=args.suffix_length)
valid_set = EnsembleDataLoader(prefix + ".valid", args.batch_size, stream=True, batches_per_buffer=1, shuffle=True, headers=True, encoding_model=llm_model, tokenizer=tokenizer, add_space=args.add_space, prefix_length=args.prefix_length, suffix_length=args.suffix_length)
test_set = EnsembleDataLoader(prefix + ".test", 1, stream=True, batches_per_buffer=1, shuffle=False, headers=True, encoding_model=llm_model, tokenizer=tokenizer, discover_batch_size=1000, add_space=args.add_space, prefix_length=args.prefix_length, suffix_length=args.suffix_length)

analogy_set = EnsembleDataLoader(args.data_dir + "analogies." + args.analogy_type, 1, stream=True, batches_per_buffer=1, shuffle=False, headers=True, encoding_model=llm_model, tokenizer=tokenizer, discover_batch_size=1000, add_space=args.add_space, prefix_length=args.prefix_length, suffix_length=args.suffix_length)
analogy_eval_set = EnsembleDataLoader(args.data_dir + "analogies_eval." + args.analogy_type, 1, stream=True, batches_per_buffer=1, shuffle=False, headers=True, encoding_model=llm_model, tokenizer=tokenizer, discover_batch_size=1000, add_space=args.add_space, prefix_length=args.prefix_length, suffix_length=args.suffix_length)

if args.analogy_foil is not None:
    analogy_foil_set = EnsembleDataLoader(args.data_dir + "analogies." + args.analogy_foil, 1, stream=True, batches_per_buffer=1, shuffle=False, headers=True, encoding_model=llm_model, tokenizer=tokenizer, discover_batch_size=1000, add_space=args.add_space, prefix_length=args.prefix_length, suffix_length=args.suffix_length)
    analogy_foil_eval_set = EnsembleDataLoader(args.data_dir + "analogies_eval." + args.analogy_foil, 1, stream=True, batches_per_buffer=1, shuffle=False, headers=True, encoding_model=llm_model, tokenizer=tokenizer, discover_batch_size=1000, add_space=args.add_space, prefix_length=args.prefix_length, suffix_length=args.suffix_length)
else:
    analogy_foil_set = [None] * 1000
    analogy_foil_eval_set = [None] * 1000



####################################################################
# Create ensemble of tensor product encoders
####################################################################

seq2roles = RoleAssigner(args.discover_role_scheme, filler_indices=True, tokenizer=tokenizer, memoize=False, prefix_length=args.prefix_length, suffix_length=args.suffix_length) 


logging.info("Updating roles")

filler_role_save_prefix = args.data_dir + args.discover_role_scheme
if args.discover_role_scheme + ".filler_token2idx.json" in os.listdir(args.data_dir):
    seq2roles.update_from_files(filler_role_save_prefix)
else:
    seq2roles.update_for_ensemble_dataset(train_set)
    logging.info("Updated for train")
    seq2roles.update_for_ensemble_dataset(valid_set)
    logging.info("Updated for valid")
    seq2roles.update_for_ensemble_dataset(test_set)
    logging.info("Updated for test")

    seq2roles.save_to_files(filler_role_save_prefix)


n_fillers = seq2roles.filler_vocab_size
n_roles = seq2roles.role_vocab_size


logging.info("Number of fillers: " + str(n_fillers))
logging.info("Number of roles: " + str(n_roles))
tpe_ensemble = TensorProductEncoderEnsemble(ensemble_size=llm_model.config.num_hidden_layers+1, hidden_size=llm_model.config.hidden_size, n_fillers=n_fillers, n_roles=n_roles, filler_dim=args.discover_emb_size, role_dim=args.discover_role_emb_size, seq2roles=seq2roles, has_linear_layer=True).to(device=device)

logging.info("Made tpe_ensemble")



logging.info("computing standardization")
mean_vector_list, stddev_vector_list = compute_standardization(train_set, n_layers=llm_model.config.num_hidden_layers+1)
train_set.mean_vector_list = mean_vector_list
train_set.stddev_vector_list = stddev_vector_list
valid_set.mean_vector_list = mean_vector_list
valid_set.stddev_vector_list = stddev_vector_list
test_set.mean_vector_list = mean_vector_list
test_set.stddev_vector_list = stddev_vector_list
analogy_set.mean_vector_list = mean_vector_list
analogy_set.stddev_vector_list = stddev_vector_list
if args.analogy_foil is not None:
    analogy_foil_set.mean_vector_list = mean_vector_list
    analogy_foil_set.stddev_vector_list = stddev_vector_list

tpe_ensemble.load_state_dict(torch.load(save_model_name))
tpe_ensemble.eval()


delete_strings = []
for char in args.delete_strings:
    delete_strings.append(char)


####################################################################
# Manipulate encodings
####################################################################

def halve_role(role):
    if role.startswith("0_"):
        parts = role[2:]
    else:
        parts = role
    parts = parts.split("_")
    first_half = parts[:len(parts)//2]
    return "_".join(first_half)


all_roles = tpe_ensemble.tpe_3.seq2roles.role_token2idx
atomic_roles = {}
for role in all_roles:
    halved_role = halve_role(role)
    if role == "0_" + halved_role + "_" + halved_role:
        atomic_roles[halved_role] = 1

role_splits = {}
for complete_role in all_roles:
    if complete_role in ["<PAD>", "<SOS>", "<EOS>"]:
        continue
    for r1 in atomic_roles:
        for r2 in atomic_roles:
            if complete_role == "0_" + r1 + "_" + r2:
                if complete_role in role_splits:
                    logging.info("COLLISION: " + str(complete_role) + " " + str(role_splits[complete_role]) + " " + str(r1) + " " + str(r2))
                    15/0
                role_splits[complete_role] = [r1, r2]
    if complete_role not in role_splits:
        logging.info("NONE FOUND\t" + complete_role)
        15/0



total_analogies = 0
total_analogies_correct = 0
total_tpe_analogies_correct = 0
total_llm_correct = 0
total_llm_correct_eval = 0
total_tpe_correct = 0
total_tpe_agreement = 0
total_tpe_correct_eval = 0
total_tpe_agreement_eval = 0
total_analogies_agreement = 0
total_tpe_analogies_agreement = 0
total_replace_correct = 0
total_replace_agreement = 0

if args.analogy_foil is not None:
    total_llm_correct_foil = 0
    total_llm_correct_eval_foil = 0
    total_analogies_correct_foil = 0
    total_analogies_agreement_foil = 0


def get_fr_string(orig_f, orig_r, to_add_f, to_add_r, to_subtract_f, to_subtract_r):
    orig_pairs = list(zip(orig_f, orig_r))
    to_add_pairs = list(zip(to_add_f, to_add_r))
    to_subtract_pairs = list(zip(to_subtract_f, to_subtract_r))

    orig_pairs = [elt[0] + "&&&" + elt[1] for elt in orig_pairs if "<PAD>" not in elt]
    to_add_pairs = [elt[0] + "&&&" + elt[1] for elt in to_add_pairs if "<PAD>" not in elt]
    to_subtract_pairs = [elt[0] + "&&&" + elt[1] for elt in to_subtract_pairs if "<PAD>" not in elt]
    all_frs = orig_pairs + to_add_pairs
    updated = []

    for candidate_fr in all_frs:
        if candidate_fr not in to_subtract_pairs:
            updated.append(candidate_fr)
        else:
            if all_frs.count(candidate_fr) == 2 and to_subtract_pairs.count(candidate_fr) == 1 and candidate_fr not in updated:
                updated.append(candidate_fr)

    updated = sorted(updated)

    updated = "%%%".join(updated)
    return updated




index = 0
for index, (examples, examples_eval, examples_foil, examples_foil_eval) in enumerate(zip(analogy_set, analogy_eval_set, analogy_foil_set, analogy_foil_eval_set)):

    indices_to_replace = {}

    output_list, hidden_list = tpe_ensemble(examples)
    
    fillers, role_lists = tpe_ensemble.tpe_3.seq2roles.assign_roles_batch(examples[11])
    all_fillers = fillers[:]
    all_role_lists = role_lists[:]

    fillers_eval, role_lists_eval = tpe_ensemble.tpe_3.seq2roles.assign_roles_batch(examples_eval[11])


    #new_answer_str  new_answer      fr_pairs_old    fr_pairs_new
    fr_pairs_old = examples[0]["fr_pairs_old"][0].split(";")
    fr_pairs_new = examples[0]["fr_pairs_new"][0].split(";")
    fr_replacements = list(zip(fr_pairs_old, fr_pairs_new))
    fr_replacements_processed = []
    max_n_replacements = -1
    for old, new in fr_replacements:
        
        old_fr_pairs = old.replace("(", "").replace(")", "").split("&")
        old_fr_pairs_tuples = [elt.split(",") for elt in old_fr_pairs]
        
        new_fr_pairs = new.replace("(", "").replace(")", "").split("&")
        new_fr_pairs_tuples = [elt.split(",") for elt in new_fr_pairs]

        fr_replacements_processed.append((old_fr_pairs_tuples, new_fr_pairs_tuples))

        n_replacements = len(old_fr_pairs)
        if n_replacements > max_n_replacements:
            max_n_replacements = n_replacements+50

    fillers_to_subtract = [[0]*max_n_replacements for _ in range(hidden_list[0].shape[1])]
    roles_to_subtract = [[0]*max_n_replacements for _ in range(hidden_list[0].shape[1])]

    fillers_to_add = [[0]*max_n_replacements for _ in range(hidden_list[0].shape[1])]
    roles_to_add = [[0]*max_n_replacements for _ in range(hidden_list[0].shape[1])]

    target_fr_combos = {}
    for fr_index, (filler_eval_list, role_eval_list) in enumerate(zip(fillers_eval, role_lists_eval[0])):
        fillers_eval = [tpe_ensemble.tpe_3.seq2roles.filler_idx2token[str(elt)] for elt in filler_eval_list]
        roles_eval = [tpe_ensemble.tpe_3.seq2roles.role_idx2token[str(elt)] for elt in role_eval_list]

        all_pairs = []
        for f_eval, r_eval in zip(fillers_eval, roles_eval):
            combo = str(f_eval) + "&&&" + str(r_eval)
            if f_eval != "<PAD>":
                all_pairs.append(combo)
        all_pairs = sorted(all_pairs)
        full_fr_list_target = "%%%".join(all_pairs)
        target_fr_combos[full_fr_list_target] = 1

   
    #print(fr_replacements_processed)
    for fr_index, (filler_list, role_list) in enumerate(zip(fillers, role_lists[0])):
        fillers = [tpe_ensemble.tpe_3.seq2roles.filler_idx2token[str(elt)] for elt in filler_list]
        roles = [tpe_ensemble.tpe_3.seq2roles.role_idx2token[str(elt)] for elt in role_list]

        #print(fillers)
        #print(roles)
        #print("")

        pairs = list(zip(roles, fillers))
        pairs_no_pad = []
        for pair in pairs:
            if pair[0] != "<PAD>":
                pairs_no_pad.append(pair)

        padded_add_fillers = []
        padded_add_roles = []
        padded_subtract_fillers = []
        padded_subtract_roles = []
        #print("RECORDING")
        #for pair in pairs:
        #    print(pair[0], pair[1])
        #print("")

        #fr_replacements_processed = [([['0__value0', 'Y'], ['0_var_id', 'z']], [['0__value0', 'D'], ['0_var_id', 'z']])]
        #fr_replacement =            ([['0__value0', 'Y'], ['0_var_id', 'z']], [['0__value0', 'D'], ['0_var_id', 'z']])
        #fr_replacement[0] =         [['0__value0', 'Y'], ['0_var_id', 'z']]
        
        if args.analogy_all_bidirectional:
            # Assume there's only one basic one being replaced
            fr_replacement = fr_replacements_processed[0]
            r_to_replace, f_to_replace = fr_replacement[0][0]
            r_to_use, f_to_use = fr_replacement[1][0]
            for pair_r, pair_f in pairs:
                # Don't bother with roles, just assume filler uniqueness
                if pair_f == f_to_replace:
                #if pair_r.startswith("0_" + r_to_replace + "_") and pair_f == f_to_replace:
                    padded_subtract_fillers += [f_to_replace]
                    padded_subtract_roles += [pair_r]
                    padded_add_fillers += [f_to_use]
                    padded_add_roles += [pair_r]

            #print(fillers)
            #print(roles)
            #print(padded_subtract_fillers)
            #print(padded_subtract_roles)
            #print(padded_add_fillers)
            #print(padded_add_roles)
            #print("")

        elif args.analogy_self_bidirectional:
            # Assume there's only one basic one being replaced
            fr_replacement = fr_replacements_processed[0]
            r_to_replace, f_to_replace = fr_replacement[0][0]
            r_to_use, f_to_use = fr_replacement[1][0]
            for pair_r, pair_f in pairs_no_pad[-1:]:
                # Don't bother with roles, just assume filler uniqueness
                if pair_f == f_to_replace:
                #if pair_r.startswith("0_" + r_to_replace + "_") and pair_f == f_to_replace:
                    padded_subtract_fillers += [f_to_replace]
                    padded_subtract_roles += [pair_r]
                    padded_add_fillers += [f_to_use]
                    padded_add_roles += [pair_r]

                    indices_to_replace[fr_index] = 1

            #print(fillers)
            #print(roles)
            #print(padded_subtract_fillers)
            #print(padded_subtract_roles)
            #print(padded_add_fillers)
            #print(padded_add_roles)
            #print("")


        elif args.analogy_other_bidirectional:
            # Assume there's only one basic one being replaced
            fr_replacement = fr_replacements_processed[0]
            r_to_replace, f_to_replace = fr_replacement[0][0]
            r_to_use, f_to_use = fr_replacement[1][0]
            for pair_r, pair_f in pairs_no_pad[:-1]:
                # Don't bother with roles, just assume filler uniqueness
                if pair_f == f_to_replace:
                #if pair_r.startswith("0_" + r_to_replace + "_") and pair_f == f_to_replace:
                    padded_subtract_fillers += [f_to_replace]
                    padded_subtract_roles += [pair_r]
                    padded_add_fillers += [f_to_use]
                    padded_add_roles += [pair_r]
        
        elif args.analogy_all_bidirectionalspec or args.analogy_self_bidirectionalspec or args.analogy_other_bidirectionalspec: 
            # THIS ONE IS VERIFIED

            all_pairs_to_replace = [[fr_replacement[0][0][0], fr_replacement[1][0][0]] for fr_replacement in fr_replacements_processed]
            all_roles_to_replace = {}
            for elt1, elt2 in all_pairs_to_replace:
                all_roles_to_replace[elt1.split("/")[0]] = elt2.split("/")[0]
            for fr_replacement in fr_replacements_processed:
                   
                halved_role = halve_role(pairs_no_pad[-1][0])
                replacement_halved_role = None
                replace_roles = [elt[0][0][0] for elt in fr_replacements_processed]
                #([['0__value0', 'Y'], ['0_var_id', 'z']], [['0__value0', 'D'], ['0_var_id', 'z']])
                #print("halving", halved_role, replace_roles)
                if halved_role in replace_roles:
                    halved_role_index = replace_roles.index(halved_role)
                    replacement_halved_role = fr_replacements_processed[halved_role_index][1][0][0]

                # Assume there's only one basic one being replaced
                #fr_replacement = fr_replacements_processed[0]
                r_to_replace, f_to_replace = fr_replacement[0][0]
                r_to_use, f_to_use = fr_replacement[1][0]


                for pair_r, pair_f in pairs:
                    if "_" not in pair_r:
                        continue

                    if args.analogy_self_bidirectionalspec:
                        # These are exclusively non-self changes
                        continue

                    pair_r_r1, pair_r_r2 = role_splits[pair_r]
                    #print("XYZ", pair_r_r1, pair_r_r2, r_to_replace, pair_f, f_to_replace, pair_r_r1 == r_to_replace.split("/")[0], pair_f == f_to_replace, pair_r != "0_" + r_to_replace.split("/")[0] + "_" + r_to_replace.split("/")[0])
                    #print("XYZ", pair_f)
                    #print("XYZ", r_to_replace)
                    #if pair_r.startswith("0_" + r_to_replace + "_") and pair_f == f_to_replace and pair_r != "0_" + r_to_replace + "_" + r_to_replace: SOFA
                    if pair_r_r1 == r_to_replace.split("/")[0] and pair_f == f_to_replace and pair_r != "0_" + r_to_replace.split("/")[0] + "_" + r_to_replace.split("/")[0]:
                        #print("FOUND ONE", pair_r_r1, pair_r_r2, r_to_replace)

                        if r_to_use != "DUMMY":
                            #candidate_role = pair_r.replace(r_to_replace, r_to_use) SOFA
                            candidate_role = "0_" + r_to_use.split("/")[0] + "_" + pair_r_r2
                            #print("CAND 17", candidate_role)
                            if replacement_halved_role is not None:
                                candidate_role = candidate_role.replace(halved_role, replacement_halved_role)
                            if candidate_role.replace(r_to_use.split("/")[0], r_to_use.split("/")[-1]) in tpe_ensemble.tpe_3.seq2roles.role_token2idx:
                                if (candidate_role.replace(r_to_use.split("/")[0], r_to_use.split("/")[-1]), f_to_use) not in list(zip(padded_add_roles, padded_add_fillers)):
                                    padded_add_roles += [candidate_role.replace(r_to_use.split("/")[0], r_to_use.split("/")[-1])]
                                    if pair_r.replace(r_to_replace.split("/")[0], r_to_replace.split("/")[-1]) in tpe_ensemble.tpe_3.seq2roles.role_token2idx:
                                        padded_subtract_roles += [pair_r.replace(r_to_replace.split("/")[0], r_to_replace.split("/")[-1])]
                                    else:
                                        padded_subtract_roles += [pair_r]
                                    padded_add_fillers += [f_to_use]
                                    padded_subtract_fillers += [f_to_replace]
                                    #print("HERE 5")
                            elif candidate_role in tpe_ensemble.tpe_3.seq2roles.role_token2idx:
                                if (candidate_role, f_to_use) not in list(zip(padded_add_roles, padded_add_fillers)):
                                    padded_add_roles += [candidate_role]
                                    padded_subtract_roles += [pair_r]
                                    padded_add_fillers += [f_to_use]
                                    padded_subtract_fillers += [f_to_replace]
                                    #print("HERE 7")

                            else:
                                if pair_r.replace(r_to_replace.split("/")[0], r_to_replace.split("/")[-1]) in tpe_ensemble.tpe_3.seq2roles.role_token2idx:
                                    if (pair_r.replace(r_to_replace.split("/")[0], r_to_replace.split("/")[-1]), f_to_replace) not in list(zip(padded_subtract_roles, padded_subtract_fillers)):
                                        #print("here1", candidate_role, pair_r, r_to_replace, r_to_use, halved_role, replacement_halved_role)
                                        padded_subtract_roles += [pair_r.replace(r_to_replace.split("/")[0], r_to_replace.split("/")[-1])]
                                        padded_subtract_fillers += [f_to_replace]
                                        #print("HERE 1")
                                else:
                                    if (pair_r, f_to_replace) not in list(zip(padded_subtract_roles, padded_subtract_fillers)):
                                        #print("here1", candidate_role, pair_r, r_to_replace, r_to_use, halved_role, replacement_halved_role)
                                        padded_subtract_roles += [pair_r]
                                        padded_subtract_fillers += [f_to_replace]
                                        #print("HERE 3")

                        else:
                            padded_subtract_fillers += [f_to_replace]
                            padded_subtract_roles += [pair_r.replace(r_to_replace.split("/")[0], r_to_replace.split("/")[-1])]
                            padded_add_fillers += [f_to_use]
                            padded_add_roles += [pair_r.replace(r_to_use.split("/")[0], r_to_use.split("/")[-1])]
                            #print("HERE 9")


                extra_candidate = "0_" + r_to_use.split("/")[0] + "_" + halved_role
                if extra_candidate.replace(r_to_use.split("/")[0], r_to_use.split("/")[-1]) in tpe_ensemble.tpe_3.seq2roles.role_token2idx:
                    if (extra_candidate.replace(r_to_use.split("/")[0], r_to_use.split("/")[-1]), f_to_use) not in list(zip(padded_add_roles, padded_add_fillers)) and halved_role not in all_roles_to_replace: #halved_role != r_to_replace: SOFA

                        if not args.analogy_self_bidirectionalspec:
                        # This is strictly a non-self role
                            padded_add_roles += [extra_candidate.replace(r_to_use.split("/")[0], r_to_use.split("/")[-1])]
                            padded_add_fillers += [f_to_use]
                            #print("HERE 11")
                elif extra_candidate in tpe_ensemble.tpe_3.seq2roles.role_token2idx:
                    if (extra_candidate, f_to_use)not in list(zip(padded_add_roles, padded_add_fillers)) and halved_role not in all_roles_to_replace: #halved_role != r_to_replace: SOFA
                        
                        if not args.analogy_self_bidirectionalspec:
                        # This is strictly a non-self role
                            padded_add_roles += [extra_candidate]
                            padded_add_fillers += [f_to_use]
                            #print("HERE 44")

                #print("ABC", halved_role, r_to_replace)
                if halved_role == r_to_replace.split("/")[0]:
                    for pair_r, pair_f in pairs:
                        if "_" not in pair_r:
                            continue
                        pair_r_r1, pair_r_r2 = role_splits[pair_r]
                        if r_to_replace.split("/")[0] not in [pair_r_r1, pair_r_r2]:
                            continue
                        #if pair_r_r1 != r_to_replace:
                        #    continue
                        
                        #candidate_role = pair_r.replace(r_to_replace, r_to_use) SOFA
                        if pair_r_r1 in all_roles_to_replace:
                            new_r1 = all_roles_to_replace[pair_r_r1]
                        else:
                            new_r1 = pair_r_r1
                        
                        if pair_r_r2 in all_roles_to_replace:
                            new_r2 = all_roles_to_replace[pair_r_r2]
                        else:
                            new_r2 = pair_r_r2
                        candidate_role = "0_" + new_r1 + "_" + new_r2

                        #if pair_r_r1 == r_to_replace:
                        #    new_r1 = r_to_use
                        #else:
                        #    new_r1 = pair_r_r1

                        #if pair_r_r2 == r_to_replace:
                        #    new_r2 = r_to_use
                        #else:
                        #    new_r2 = pair_r_r2
                        #if new_r1 in all_roles_to_replace or new_r2 in all_roles_to_replace:
                        #    continue

                        #print("DEF", candidate_role)
                        if not args.analogy_other_bidirectionalspec:
                            # These are strictly self roles

                            indices_to_replace[fr_index] = 1

                            if candidate_role.replace(r_to_use.split("/")[0], r_to_use.split("/")[-1]) in tpe_ensemble.tpe_3.seq2roles.role_token2idx:
                                replaced_already = False
                                for internal_fr_replacement in fr_replacements_processed:
                                    internal_r_to_replace, internal_f_to_replace = internal_fr_replacement[0][0]
                                    internal_r_to_use, internal_f_to_use = internal_fr_replacement[1][0]
                                    if pair_r_r1 == internal_r_to_replace and pair_f == internal_f_to_replace:
                                        if (candidate_role.replace(r_to_use.split("/")[0], r_to_use.split("/")[-1]), pair_f.replace(internal_f_to_replace, internal_f_to_use)) in list(zip(padded_add_roles, padded_add_fillers)):
                                            replaced_already = True
                                #HEREHEREHERE
                                if (not replaced_already) and ((candidate_role.replace(r_to_use.split("/")[0], r_to_use.split("/")[-1]), pair_f.replace(f_to_replace, f_to_use)) not in list(zip(padded_add_roles, padded_add_fillers))):
                                    padded_add_roles += [candidate_role.replace(r_to_use.split("/")[0], r_to_use.split("/")[-1])]
                                    #if pair_r.replace(r_to_replace.split("/")[0], r_to_replace.split("/")[-1]) in tpe_ensemble.tpe_3.seq2roles.role_token2idx:
                                    padded_subtract_roles += [pair_r.replace(r_to_replace.split("/")[0], r_to_replace.split("/")[-1])]
                                    #else:
                                    #    padded_subtract_roles += [pair_r]
                                    if pair_r == "0_" + r_to_replace + "_" + r_to_replace and pair_f == f_to_replace:
                                        padded_add_fillers += [pair_f.replace(f_to_replace, f_to_use)]
                                    else:
                                        padded_add_fillers += [pair_f]
                                    padded_subtract_fillers += [pair_f]
                                    #print("HERE 15", candidate_role, r_to_use, candidate_role.replace(r_to_use.split("/")[0], r_to_use.split("/")[-1]), f_to_replace, f_to_use, pair_f)

                            else:
                                if (not replaced_already) and ((pair_r.replace(r_to_replace.split("/")[0], r_to_replace.split("/")[-1]), pair_f) not in list(zip(padded_subtract_roles, padded_subtract_fillers))):
                                    #print("here2")
                                    padded_subtract_roles += [pair_r.replace(r_to_replace.split("/")[0], r_to_replace.split("/")[-1])]
                                    padded_subtract_fillers += [pair_f]

                                    #print("HERE 2")

                    complete_fillers = all_fillers[-1][:]
                    complete_roles = all_role_lists[0][-1][:]
                    complete_fillers = [elt for elt in complete_fillers if elt != "<PAD>"]
                    complete_roles = [elt for elt in complete_roles if elt != "<PAD>"]
                    complete_fillers = [tpe_ensemble.tpe_3.seq2roles.filler_idx2token[str(elt)] for elt in complete_fillers]
                    complete_roles = [tpe_ensemble.tpe_3.seq2roles.role_idx2token[str(elt)] for elt in complete_roles]

                    halved_role_complete = halve_role(complete_roles[-1])
                    #print("COMPLETE", halved_role_complete)
                    #print("cf", complete_fillers)
                    #print("cr", complete_roles)
                    for this_r, this_f in zip(complete_roles, complete_fillers):
                        
                        #sentence_position = this_r.replace("0_", "").replace("_" + halved_role_complete, "") SOFA
                        sentence_position, _ = role_splits[this_r]
                        if sentence_position in all_roles_to_replace:
                            sentence_position = all_roles_to_replace[sentence_position]
                        
                        
                        candidate_role = "0_" + sentence_position + "_" + r_to_use.split("/")[0]
                        if sentence_position == r_to_replace.split("/")[0]:
                            continue
                        #print("cand", candidate_role)
                        if candidate_role.replace(r_to_use.split("/")[0], r_to_use.split("/")[-1]) in tpe_ensemble.tpe_3.seq2roles.role_token2idx and candidate_role in tpe_ensemble.tpe_3.seq2roles.role_token2idx and (candidate_role.replace(r_to_use.split("/")[0], r_to_use.split("/")[-1]), this_f) not in list(zip(padded_add_roles, padded_add_fillers)):
                            if candidate_role == "0_" + r_to_use.split("/")[0] + "_" + r_to_use.split("/")[0]:
                                count_seen = 0
                                for role_seen in padded_add_roles:
                                    if role_seen == candidate_role:
                                        count_seen += 1
                                count_to_replace = 0
                                for role in roles:
                                    if role == "0_" + r_to_replace.split("/")[0] + "_" + r_to_replace.split("/")[0]:
                                        count_to_replace += 1
                                if count_seen >= count_to_replace:
                                    continue

                            replaced_already = False
                            for internal_fr_replacement in fr_replacements_processed:
                                internal_r_to_replace, internal_f_to_replace = internal_fr_replacement[0][0]
                                internal_r_to_use, internal_f_to_use = internal_fr_replacement[1][0]
                                #if sentence_position == internal_r_to_replace and this_f == internal_f_to_replace:
                                if (candidate_role.replace(r_to_use.split("/")[0], r_to_use.split("/")[-1]),this_f.replace(internal_f_to_replace, internal_f_to_use)) in list(zip(padded_add_roles, padded_add_fillers)):
                                    replaced_already = True

                            for internal_fr_replacement1 in fr_replacements_processed:
                                internal_r_to_replace1, internal_f_to_replace1 = internal_fr_replacement1[0][0]
                                internal_r_to_use1, internal_f_to_use1 = internal_fr_replacement1[1][0]
                                for internal_fr_replacement2 in fr_replacements_processed:
                                    internal_r_to_replace2, internal_f_to_replace2 = internal_fr_replacement2[0][0]
                                    internal_r_to_use2, internal_f_to_use2 = internal_fr_replacement2[1][0]
                                    if sentence_position == internal_r_to_replace1 and this_f == internal_f_to_replace1 and internal_r_to_replace1 == r_to_replace and internal_r_to_use1 == r_to_use:
                                        if ("0_" + sentence_position.replace(internal_r_to_replace1, internal_r_to_use1) + "_" + r_to_use.split("/")[0],this_f.replace(internal_f_to_replace, internal_f_to_use)) in list(zip(padded_add_roles, padded_add_fillers)):
                                            replaced_already = True

                            if not replaced_already and not args.analogy_other_bidirectionalspec:
                                # These are strictly self roles
                                padded_add_roles += [candidate_role.replace(r_to_use.split("/")[0], r_to_use.split("/")[-1])]
                                padded_add_fillers += [this_f]
                                #print("HERE 42", candidate_role, this_f)


            #print(fr_replacement)
            #print(halved_role, replacement_halved_role)
            #print(fillers)
            #print(roles)
            #print(padded_subtract_fillers)
            #print(padded_subtract_roles)
            #print(padded_add_fillers)
            #print(padded_add_roles)
            #print("")

            fr_string = get_fr_string(fillers, roles, padded_add_fillers, padded_add_roles, padded_subtract_fillers, padded_subtract_roles)
            if fr_string not in target_fr_combos and not args.analogy_no_check_tpr:
                print("DEBUGGING INFO")
                print("WHAT WE HAVE")
                pairs = fr_string.split("%%%")
                pairs = [elt.split("&&&") for elt in pairs]
                debug_fillers = [elt[0] for elt in pairs]
                debug_roles = [elt[1] for elt in pairs]
                print(debug_fillers)
                print(debug_roles)
                print("")
                print("WHAT WE WANT")
                for combo in target_fr_combos:
                    pairs = combo.split("%%%")
                    pairs = [elt.split("&&&") for elt in pairs]
                    debug_fillers = [elt[0] for elt in pairs]
                    debug_roles = [elt[1] for elt in pairs]
                    print(debug_fillers)
                    print(debug_roles)
                    print("")
                15/0


            #print(fillers)
            #print(roles)
            #print(padded_subtract_fillers)
            #print(padded_subtract_roles)
            #print(padded_add_fillers)
            #print(padded_add_roles)
            #print("")
            #print("")
            #print("")
            #print("")


        
        else:

            for fr_replacement in fr_replacements_processed:
                #print("\n\n\n\n")
                #print("CHECKING REPLACEMENT", fr_replacement)
                #print(pairs)
                all_roles_present = True
                found_pair = False
                for r, f in fr_replacement[0]:
                    #print("")
                    #print(r, f)
                    for pair_r, pair_f in pairs:
                        #print(r, f)
                        #print(pair_r, pair_f)
                        #print("")
                        if pair_r == r and pair_f == f:
                            found_pair = True

                    if not found_pair:
                        all_roles_present = False

                
                if all_roles_present:
                    #print("REPLACING")
                    #print(fr_replacement)
                    
                    #r_to_f = {}
                    #for r_inner, f_inner in fr_replacement[0]:
                    #    r_to_f[r_inner] = f_inner
                    #for r_inner, f_inner in fr_replacement[1]:
                    #    if r_inner not in r_to_f or f_inner != r_to_f[r_inner]:
                    #        replaced_filler = r_to_f[r_inner]
                    #        new_filler = f_inner

                    #for orig_filler, orig_role in zip(fillers, roles):
                    #    if orig_filler == replaced_filler and orig_role not in [elt[0] for elt in fr_replacement[0]]:
                    #        fr_replacement[0].append([orig_role, replaced_filler])
                    #        fr_replacement[1].append([orig_role, new_filler])

                    padded_subtract_fillers += [elt[1] for elt in fr_replacement[0]]
                    padded_subtract_roles += [elt[0] for elt in fr_replacement[0]]
                    padded_add_fillers += [elt[1] for elt in fr_replacement[1]]
                    padded_add_roles += [elt[0] for elt in fr_replacement[1]]


        #max_n_replacements = max([len(padded_subtract_fillers), len(padded_add_fillers)])


        while len(padded_subtract_fillers) < max_n_replacements:
            padded_subtract_fillers.append("<PAD>")
        fillers_to_subtract[fr_index] = [tpe_ensemble.tpe_3.seq2roles.filler_token2idx[elt] for elt in padded_subtract_fillers]

        while len(padded_subtract_roles) < max_n_replacements:
            padded_subtract_roles.append("<PAD>")
        roles_to_subtract[fr_index] = [tpe_ensemble.tpe_3.seq2roles.role_token2idx[elt] for elt in padded_subtract_roles]


        while len(padded_add_fillers) < max_n_replacements:
            padded_add_fillers.append("<PAD>")
        fillers_to_add[fr_index] = [tpe_ensemble.tpe_3.seq2roles.filler_token2idx[elt] for elt in padded_add_fillers]

        while len(padded_add_roles) < max_n_replacements:
            padded_add_roles.append("<PAD>")
        roles_to_add[fr_index] = [tpe_ensemble.tpe_3.seq2roles.role_token2idx[elt] for elt in padded_add_roles]
                       

    #print("SUBTRACTORS")
    #print(fillers_to_subtract)
    #print(roles_to_subtract)
    #print(15/0)

    batch_to_subtract = [{"fillers":fillers_to_subtract, "roles":roles_to_subtract}]*25
    batch_to_add = [{"fillers":fillers_to_add, "roles":roles_to_add}]*25

    _, tpe_to_subtract = tpe_ensemble(batch_to_subtract)
    _, tpe_to_add = tpe_ensemble(batch_to_add)

    _, hidden_list = tpe_ensemble(examples)
    _, hidden_list_eval = tpe_ensemble(examples_eval)
    
    if analogy_set.mean_vector_list is not None:
        hidden_list = [(hidden*analogy_set.stddev_vector_list[layer_index]) + analogy_set.mean_vector_list[layer_index] for layer_index, hidden in enumerate(hidden_list)]
        hidden_list_eval = [(hidden*analogy_set.stddev_vector_list[layer_index]) + analogy_set.mean_vector_list[layer_index] for layer_index, hidden in enumerate(hidden_list_eval)]
    else:
        hidden_list = [hidden for layer_index, hidden in enumerate(hidden_list)]
        hidden_list_eval = [hidden for layer_index, hidden in enumerate(hidden_list_eval)] 



    llm_string = tokenizer.batch_decode([examples[0]["input_seq"][-1]], skip_special_tokens=False)[0]
    model_inputs = tokenizer([llm_string], return_tensors="pt").to(llm_model.device)

    # We assume there's only one example in the batch (because
    # swapping accuracy only works in that case)
    correct_answer = examples[0]["answer"][0]

    m_outputs = llm_model(**model_inputs, output_hidden_states=True, use_cache=True)
    m_hidden = m_outputs.hidden_states
    answer_hidden, _, hidden = generate_text_from_hidden(tokenizer, model_inputs, llm_model, m_hidden, truncate_token=args.truncate_token, max_length=args.max_length)
    solution_hidden = postprocess_llm_answer(answer_hidden, args.prefix_str_length, truncate_before_strs=args.truncate_before_strs, truncate_after_strs=args.truncate_after_strs, delete_strings=delete_strings)


    llm_string_eval = tokenizer.batch_decode([examples_eval[0]["input_seq"][-1]], skip_special_tokens=False)[0]
    model_inputs_eval = tokenizer([llm_string_eval], return_tensors="pt").to(llm_model.device)

    # We assume there's only one example in the batch (because
    # swapping accuracy only works in that case)
    correct_answer_eval = examples_eval[0]["answer"][0]

    m_outputs = llm_model(**model_inputs_eval, output_hidden_states=True, use_cache=True)
    m_hidden = m_outputs.hidden_states
    answer_hidden_eval, _, _ = generate_text_from_hidden(tokenizer, model_inputs_eval, llm_model, m_hidden, truncate_token=args.truncate_token, max_length=args.max_length)
    solution_hidden_eval = postprocess_llm_answer(answer_hidden_eval, args.prefix_str_length, truncate_before_strs=args.truncate_before_strs, truncate_after_strs=args.truncate_after_strs, delete_strings=delete_strings)



    if examples_foil is not None:

        llm_string_foil = tokenizer.batch_decode([examples_foil[0]["input_seq"][-1]], skip_special_tokens=False)[0]
        model_inputs_foil = tokenizer([llm_string_foil], return_tensors="pt").to(llm_model.device)

        # We assume there's only one example in the batch (because
        # swapping accuracy only works in that case)
        correct_answer_foil = examples_foil[0]["answer"][0]

        m_outputs = llm_model(**model_inputs_foil, output_hidden_states=True, use_cache=True)
        m_hidden = m_outputs.hidden_states
        answer_hidden_foil, _, hidden_foil = generate_text_from_hidden(tokenizer, model_inputs_foil, llm_model, m_hidden, truncate_token=args.truncate_token, max_length=args.max_length)
        solution_hidden_foil = postprocess_llm_answer(answer_hidden_foil, args.prefix_str_length, truncate_before_strs=args.truncate_before_strs, truncate_after_strs=args.truncate_after_strs, delete_strings=delete_strings)


        llm_string_foil_eval = tokenizer.batch_decode([examples_foil_eval[0]["input_seq"][-1]], skip_special_tokens=False)[0]
        model_inputs_foil_eval = tokenizer([llm_string_foil_eval], return_tensors="pt").to(llm_model.device)

        # We assume there's only one example in the batch (because
        # swapping accuracy only works in that case)
        correct_answer_foil_eval = examples_foil_eval[0]["answer"][0]

        m_outputs = llm_model(**model_inputs_foil_eval, output_hidden_states=True, use_cache=True)
        m_hidden = m_outputs.hidden_states
        answer_hidden_foil_eval, _, _ = generate_text_from_hidden(tokenizer, model_inputs_foil_eval, llm_model, m_hidden, truncate_token=args.truncate_token, max_length=args.max_length)
        solution_hidden_foil_eval = postprocess_llm_answer(answer_hidden_foil_eval, args.prefix_str_length, truncate_before_strs=args.truncate_before_strs, truncate_after_strs=args.truncate_after_strs, delete_strings=delete_strings)






    if args.suffix_length is not None:
        hidden_modified = [x.squeeze(0)[:-1*args.suffix_length] for x in hidden]
        if examples_foil is not None:
            hidden_foil_modified = [x.squeeze(0)[:-1*args.suffix_length] for x in hidden_foil]
    else:
        hidden_modified = [x.squeeze(0)[:args.prefix_length] for x in hidden]
        if examples_foil is not None:
            hidden_foil_modified = [x.squeeze(0)[:args.prefix_length] for x in hidden_foil] 


    encoding_list = [examples[example_index]["encoding"] for example_index in range(len(examples))]
    if analogy_set.mean_vector_list is not None:
        encoding_list = [hidden for layer_index, hidden in enumerate(encoding_list)]
        tpe_to_subtract = [(hidden*analogy_set.stddev_vector_list[layer_index]) + analogy_set.mean_vector_list[layer_index] for layer_index, hidden in enumerate(tpe_to_subtract)]
        tpe_to_add = [(hidden*analogy_set.stddev_vector_list[layer_index]) + analogy_set.mean_vector_list[layer_index] for layer_index, hidden in enumerate(tpe_to_add)]
    else:
        encoding_list = [hidden for layer_index, hidden in enumerate(encoding_list)]
        tpe_to_subtract = [hidden for layer_index, hidden in enumerate(tpe_to_subtract)] 
        tpe_to_add = [hidden for layer_index, hidden in enumerate(tpe_to_add)]


    if examples_foil is not None:
        encoding_list_foil = [examples_foil[example_index]["encoding"] for example_index in range(len(examples_foil))]
        if analogy_foil_set.mean_vector_list is not None:
            encoding_list_foil = [hidden for layer_index, hidden in enumerate(encoding_list_foil)]
        else:
            encoding_list_foil = [hidden for layer_index, hidden in enumerate(encoding_list_foil)]


    hidden_list_analogy = [hidden.clone().detach() for layer_index, hidden in enumerate(hidden_list)]
    hidden_list_replace = [hidden.clone().detach() for layer_index, hidden in enumerate(hidden_list)]
    hidden_list = [x.to(dtype=torch.bfloat16).squeeze(0) for x in hidden_list]
    hidden_list_eval = [x.to(dtype=torch.bfloat16).squeeze(0) for x in hidden_list_eval]
    hidden_combined = [torch.cat([hidden_modified[i], hidden_list[i]], 0).unsqueeze(0) for i in range(len(hidden_list))]
    hidden_combined_eval = [torch.cat([hidden_modified[i], hidden_list_eval[i]], 0).unsqueeze(0) for i in range(len(hidden_list_eval))]

    answer_rec, _ = generate_text_from_hidden(tokenizer, model_inputs, llm_model, hidden_combined, truncate_token=args.truncate_token, max_length=args.max_length)
    solution_rec = postprocess_llm_answer(answer_rec, args.prefix_str_length, truncate_before_strs=args.truncate_before_strs, truncate_after_strs=args.truncate_after_strs, delete_strings=delete_strings)


    answer_rec_eval, _ = generate_text_from_hidden(tokenizer, model_inputs_eval, llm_model, hidden_combined_eval, truncate_token=args.truncate_token, max_length=args.max_length)
    solution_rec_eval = postprocess_llm_answer(answer_rec_eval, args.prefix_str_length, truncate_before_strs=args.truncate_before_strs, truncate_after_strs=args.truncate_after_strs, delete_strings=delete_strings)


    for encoding_index in range(len(encoding_list)):
        encoding_list[encoding_index] = encoding_list[encoding_index] - tpe_to_subtract[encoding_index] + tpe_to_add[encoding_index]
        hidden_list_analogy[encoding_index] = hidden_list_analogy[encoding_index] - tpe_to_subtract[encoding_index] + tpe_to_add[encoding_index]
      
        if examples_foil is not None:
            encoding_list_foil[encoding_index] = encoding_list_foil[encoding_index] - tpe_to_subtract[encoding_index] + tpe_to_add[encoding_index]

    
    if args.analogy_self_bidirectional or args.analogy_self_bidirectionalspec:
        for encoding_index in range(len(encoding_list)):
            for index_to_replace in indices_to_replace:
                hidden_list_replace[encoding_index][0][index_to_replace] = tpe_to_add[encoding_index][0][index_to_replace]
        hidden_list_replace = [x.to(dtype=torch.bfloat16).squeeze(0) for x in hidden_list_replace]
        encoding_combined_replace = [torch.cat([hidden_modified[i], hidden_list_replace[i]], 0).unsqueeze(0) for i in range(len(encoding_list))]

        answer_replace, _ = generate_text_from_hidden(tokenizer, model_inputs, llm_model, encoding_combined_replace, truncate_token=args.truncate_token, max_length=args.max_length)
        solution_replace = postprocess_llm_answer(answer_replace, args.prefix_str_length, truncate_before_strs=args.truncate_before_strs, truncate_after_strs=args.truncate_after_strs, delete_strings=delete_strings)



    hidden_list_analogy = [x.to(dtype=torch.bfloat16).squeeze(0) for x in hidden_list_analogy]

    encoding_list = [x.to(dtype=torch.bfloat16).squeeze(0) for x in encoding_list]
    encoding_combined_analogy = [torch.cat([hidden_modified[i], hidden_list_analogy[i]], 0).unsqueeze(0) for i in range(len(encoding_list))]
    encoding_combined = [torch.cat([hidden_modified[i], encoding_list[i]], 0).unsqueeze(0) for i in range(len(encoding_list))]
    answer_encoding, _ = generate_text_from_hidden(tokenizer, model_inputs, llm_model, encoding_combined, truncate_token=args.truncate_token, max_length=args.max_length)
    solution_encoding = postprocess_llm_answer(answer_encoding, args.prefix_str_length, truncate_before_strs=args.truncate_before_strs, truncate_after_strs=args.truncate_after_strs, delete_strings=delete_strings)

    if examples_foil is not None:
        encoding_list_foil = [x.to(dtype=torch.bfloat16).squeeze(0) for x in encoding_list_foil]
        encoding_combined_foil = [torch.cat([hidden_foil_modified[i], encoding_list_foil[i]], 0).unsqueeze(0) for i in range(len(encoding_list_foil))]
        answer_encoding_foil, _ = generate_text_from_hidden(tokenizer, model_inputs_foil, llm_model, encoding_combined_foil, truncate_token=args.truncate_token, max_length=args.max_length)
        solution_encoding_foil = postprocess_llm_answer(answer_encoding_foil, args.prefix_str_length, truncate_before_strs=args.truncate_before_strs, truncate_after_strs=args.truncate_after_strs, delete_strings=delete_strings)
        correct_new_answer_foil = examples_foil[0]["new_answer"][0]


    answer_tpe_encoding, _ = generate_text_from_hidden(tokenizer, model_inputs, llm_model, encoding_combined_analogy, truncate_token=args.truncate_token, max_length=args.max_length)
    solution_tpe_encoding = postprocess_llm_answer(answer_tpe_encoding, args.prefix_str_length, truncate_before_strs=args.truncate_before_strs, truncate_after_strs=args.truncate_after_strs, delete_strings=delete_strings)

    correct_new_answer = examples[0]["new_answer"][0]

    logging.info(llm_string)
    logging.info("LLM orig:          " + solution_hidden)
    logging.info("TPE orig:          " + solution_rec)
    logging.info("Correct orig:      " + correct_answer)
    logging.info("LLM orig eval:     " + solution_hidden_eval)
    logging.info("TPE eval:          " + solution_rec_eval)
    if args.analogy_self_bidirectional or args.analogy_self_bidirectionalspec:
        logging.info("Replace:           " + solution_replace)
    logging.info("TPE enc solution:  " + solution_tpe_encoding)
    if examples_foil is not None:
        logging.info("LLM foil:          " + solution_hidden_foil)
        logging.info("Correct orig foil: " + correct_answer_foil)
        logging.info("LLM foil eval:     " + solution_hidden_foil_eval)
        logging.info("Enc soln foil:     " + solution_encoding_foil)
        logging.info("Correct foil:      " + correct_new_answer_foil)
    logging.info("Enc solution:      " + solution_encoding)
    logging.info("Correct:           " + correct_new_answer)
    logging.info("")


    total_analogies += 1
    if args.analogy_self_bidirectional or args.analogy_self_bidirectionalspec:
        if solution_replace == correct_new_answer:
            total_replace_correct += 1
        if solution_replace == solution_hidden_eval:
            total_replace_agreement += 1
    if solution_encoding == correct_new_answer:
        total_analogies_correct += 1
    if solution_encoding == solution_hidden_eval:
        total_analogies_agreement += 1
    if solution_tpe_encoding == correct_new_answer:
        total_tpe_analogies_correct += 1
    if solution_tpe_encoding == solution_hidden_eval:
        total_tpe_analogies_agreement += 1
    if solution_hidden == correct_answer:
        total_llm_correct += 1
    if solution_hidden_eval == correct_answer_eval:
        total_llm_correct_eval += 1
    if solution_rec == correct_answer:
        total_tpe_correct += 1
    if solution_rec == solution_hidden:
        total_tpe_agreement += 1
    if solution_rec_eval == correct_new_answer:
        total_tpe_correct_eval += 1
    if solution_rec_eval == solution_hidden_eval:
        total_tpe_agreement_eval += 1

    if examples_foil is not None:
        if solution_hidden_foil == correct_answer_foil:
            total_llm_correct_foil += 1
        if solution_hidden_foil_eval == correct_answer_foil_eval:
            total_llm_correct_eval_foil += 1
        if solution_encoding_foil == correct_new_answer_foil:
            total_analogies_correct_foil += 1
        if solution_encoding_foil == solution_hidden_foil_eval:
            total_analogies_agreement_foil += 1


logging.info("Test target acc:      " + str(total_llm_correct*1.0/total_analogies))
logging.info("Test accuracy:        " + str(total_tpe_correct*1.0/total_analogies))
logging.info("Test agreement:       " + str(total_tpe_agreement*1.0/total_analogies))
logging.info("Test target acc eval: " + str(total_llm_correct_eval*1.0/total_analogies))
logging.info("Test TPE acc eval:    " + str(total_tpe_correct_eval*1.0/total_analogies))
logging.info("Test TPE agr eval:    " + str(total_tpe_agreement_eval*1.0/total_analogies))
if args.analogy_self_bidirectional or args.analogy_self_bidirectionalspec:
    logging.info("Replace acc:          " + str(total_replace_correct*1.0/total_analogies))
    logging.info("Replace agr:          " + str(total_replace_agreement*1.0/total_analogies))
logging.info("TPE analogy acc:      " + str(total_tpe_analogies_correct*1.0/total_analogies))
logging.info("TPE analogy agr:      " + str(total_tpe_analogies_agreement*1.0/total_analogies))
if args.analogy_foil is not None:
    logging.info("Foil target acc:      " + str(total_llm_correct_foil*1.0/total_analogies))
    logging.info("Foil target acc eval: " + str(total_llm_correct_eval_foil*1.0/total_analogies))
logging.info("Analogy acc:          " + str(total_analogies_correct*1.0/total_analogies))
logging.info("Analogy agr:          " + str(total_analogies_agreement*1.0/total_analogies)) 
if args.analogy_foil is not None:
    logging.info("Analogy acc foil:     " + str(total_analogies_correct_foil*1.0/total_analogies))
    logging.info("Analogy agr foil:     " + str(total_analogies_agreement_foil*1.0/total_analogies))



