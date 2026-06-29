

import os
os.environ['HF_HOME'] = '.transformers/'

import logging
import math
import json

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

if args.json_args is not None:
    with open(args.json_args, 'rt') as f:
        copy_args = argparse.Namespace()
        copy_args.__dict__.update(json.load(f))
        args = parser.parse_args(namespace=copy_args)

####################################################################
# Preliminaries
####################################################################

# Check if we are on a GPU
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')


# Create filenames for saving logs and weights
savename = "tpe_ensemble_" + args.llm_name + "_" + args.discover_role_scheme + args.log_suffix
if not args.no_train:
    model_index = 0
    tmp_savename = savename + "_" + str(model_index)
    while tmp_savename + ".log" in os.listdir(args.log_dir):
        model_index += 1
        tmp_savename = savename + "_" + str(model_index)
    savename = tmp_savename
    args.model_index = model_index

    if args.random_seed is None:
        args.random_seed = model_index

random.seed(args.random_seed)
np.random.seed(args.random_seed)
torch.manual_seed(args.random_seed)



log_name = args.log_dir + savename  + ".log"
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

logging.info("Model precision: " + str(llm_model.dtype))
if torch.cuda.is_available():
    device_idx = torch.cuda.current_device()
    logging.info("GPU type:" + str(torch.cuda.get_device_name(device_idx)))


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

prefix = args.data_dir + args.discover_dataset_prefix

train_set = EnsembleDataLoader(prefix + ".train", args.batch_size, stream=True, batches_per_buffer=1, shuffle=True, headers=True, encoding_model=llm_model, tokenizer=tokenizer, add_space=args.add_space, prefix_length=args.prefix_length, suffix_length=args.suffix_length)
valid_set = EnsembleDataLoader(prefix + ".valid", args.batch_size, stream=True, batches_per_buffer=1, shuffle=True, headers=True, encoding_model=llm_model, tokenizer=tokenizer, add_space=args.add_space, prefix_length=args.prefix_length, suffix_length=args.suffix_length)
test_set = EnsembleDataLoader(prefix + ".test", 1, stream=True, batches_per_buffer=1, shuffle=False, headers=True, encoding_model=llm_model, tokenizer=tokenizer, discover_batch_size=1000, add_space=args.add_space, prefix_length=args.prefix_length, suffix_length=args.suffix_length)

valid_set_for_acc = EnsembleDataLoader(prefix + ".valid", 1, stream=True, batches_per_buffer=1, shuffle=False, headers=True, encoding_model=llm_model, tokenizer=tokenizer, discover_batch_size=1000, add_space=args.add_space, prefix_length=args.prefix_length, suffix_length=args.suffix_length)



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
valid_set_for_acc.mean_vector_list = mean_vector_list
valid_set_for_acc.stddev_vector_list = stddev_vector_list



####################################################################
# Train
####################################################################


delete_strings = []
for char in args.delete_strings:
    delete_strings.append(char)

if not args.no_train:
    logging.info("starting to train!")
    train(model=tpe_ensemble, training_set=train_set, valid_set=valid_set, n_epochs=100, patience=args.patience, learning_rate_decay_patience=args.learning_rate_decay_patience, stopping_criterion="loss", eval_every=args.eval_every, eval_acc_every=args.eval_acc_every, valid_set_for_acc=valid_set_for_acc, target_model=llm_model, model_name=savename, lr=args.lr, task_type="encoding_ensemble", no_eos=False, get_padding_loss=False, weight_dir=args.weight_dir, tokenizer=tokenizer, truncate_token=args.truncate_token, prefix_length=args.prefix_length, suffix_length=args.suffix_length, prefix_str_length=args.prefix_str_length, max_length=args.max_length, truncate_before_strs=args.truncate_before_strs, truncate_after_strs=args.truncate_after_strs, valid_stop_early_index=args.valid_stop_early_index, valid_acc_stop_early_index=args.valid_acc_stop_early_index, delete_strings=delete_strings, first_word=args.first_word, l21_lambda_fillers_ens=args.l21_lambda_fillers_ens, l21_lambda_roles_ens=args.l21_lambda_roles_ens)

tpe_ensemble.load_state_dict(torch.load(save_model_name))




####################################################################
# Evaluate
####################################################################


extra_evaluation_sets = []
if args.extra_evaluation_suffixes is not None:

    for extra_evaluation_suffix in args.extra_evaluation_suffixes.split(","):
        extra_eval_set = EnsembleDataLoader(prefix + extra_evaluation_suffix, 1, stream=True, batches_per_buffer=1, shuffle=False, headers=True, encoding_model=llm_model, tokenizer=tokenizer, discover_batch_size=1000, add_space=args.add_space, prefix_length=args.prefix_length, suffix_length=args.suffix_length)
        extra_eval_set.mean_vector_list = mean_vector_list
        extra_eval_set.stddev_vector_list = stddev_vector_list
        extra_evaluation_sets.append([extra_evaluation_suffix, extra_eval_set])


if not args.no_train:

    results = evaluate(tpe_ensemble, valid_set, task_type="encoding_ensemble", criterion=nn.MSELoss())
    valid_loss = results["loss"]


    logging.info("Final validation loss: " + str(valid_loss))

    results = evaluate(tpe_ensemble, valid_set_for_acc, target_model=llm_model, task_type="encoding_ensemble_acc", criterion=None, tokenizer=tokenizer, truncate_token=args.truncate_token, prefix_length=args.prefix_length, suffix_length=args.suffix_length, prefix_str_length=args.prefix_str_length, truncate_before_strs=args.truncate_before_strs, truncate_after_strs=args.truncate_after_strs, max_length=args.max_length, delete_strings=delete_strings, first_word=args.first_word, stop_early_index=args.valid_acc_stop_early_index,)

    valid_acc = results["accuracy"]
    valid_agr = results["agreement"]
    valid_target_acc = results["target_model_accuracy"]

    logging.info("Final valid target acc: " + str(valid_target_acc))
    logging.info("Final valid accuracy:   " + str(valid_acc))
    logging.info("Final valid agreement:  " + str(valid_agr))
    logging.info("")

    results = evaluate(tpe_ensemble, test_set, target_model=llm_model, task_type="encoding_ensemble_acc", criterion=None, tokenizer=tokenizer, truncate_token=args.truncate_token, prefix_length=args.prefix_length, suffix_length=args.suffix_length, prefix_str_length=args.prefix_str_length, truncate_before_strs=args.truncate_before_strs, truncate_after_strs=args.truncate_after_strs, max_length=args.max_length, delete_strings=delete_strings, first_word=args.first_word)
    test_acc = results["accuracy"]
    test_agr = results["agreement"]
    test_target_acc = results["target_model_accuracy"]

    logging.info("Test target acc: " + str(test_target_acc))
    logging.info("Test accuracy:   " + str(test_acc))
    logging.info("Test agreement:  " + str(test_agr))

if len(extra_evaluation_sets) != 0:
    for name, dataset in extra_evaluation_sets:
        results = evaluate(tpe_ensemble, dataset, target_model=llm_model, task_type="encoding_ensemble_acc", criterion=None, tokenizer=tokenizer, truncate_token=args.truncate_token, prefix_length=args.prefix_length, suffix_length=args.suffix_length, prefix_str_length=args.prefix_str_length, truncate_before_strs=args.truncate_before_strs, truncate_after_strs=args.truncate_after_strs, max_length=args.max_length, delete_strings=delete_strings, first_word=args.first_word)
        gen_acc = results["accuracy"]
        gen_agr = results["agreement"]
        gen_target_acc = results["target_model_accuracy"]

        logging.info("Target acc on " + name + ": " + str(gen_target_acc))
        logging.info("Accuracy on " + name + ":   " + str(gen_acc))
        logging.info("Agreement on " + name + ":  " + str(gen_agr))


if not args.no_train:
    with open(args.log_dir + savename + ".decomposition_args.json", 'w') as fo:
        json.dump(vars(args), fo)



