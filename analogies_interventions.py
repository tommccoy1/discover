
import os
import logging

os.environ['HF_HOME'] = '.transformers/'

from models import *
from utils import *
from evaluation import *

import argparse
from discover_argparser import discover_parser


####################################################################
# Process arguments for training and architecture
####################################################################

parser = argparse.ArgumentParser(parents=[discover_parser], description="Arguments governing model architectures and training")
args = parser.parse_args()

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

if args.json_args is not None:
    with open(args.json_args, 'rt') as f:
        copy_args = argparse.Namespace()
        copy_args.__dict__.update(json.load(f))
        args = parser.parse_args(namespace=copy_args)

if args.discover_json_args is not None:
    with open(args.discover_json_args, 'rt') as f:
        copy_args = argparse.Namespace()
        copy_args.__dict__.update(json.load(f))
        discover_args = parser.parse_args(namespace=copy_args)




if (args.architecture == "Transformer" and not args.bottleneck) or (args.decoder_architecture == "Transformer" and not args.bottleneck):
    args.encoding_is_seq = True

if args.architecture == "Transformer" and args.dim_feedforward is None:
    args.dim_feedforward = args.hidden_size * 4
elif args.decoder_architecture == "Transformer" and args.decoder_dim_feedforward is None:
    if args.decoder_hidden_size is not None:
        args.decoder_dim_feedforward = args.decoder_hidden_size * 4
    else:
        args.decoder_dim_feedforward = args.hidden_size * 4



if args.dataset_prefix_to_encode is None:
    args.dataset_prefix_to_encode = args.dataset_prefix

if args.encoder_model_name is None:
    args.encoder_model_name = args.decoder_model_name


if args.intervention_suffixes != "":
    logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, handlers=[logging.StreamHandler(),logging.FileHandler(args.log_dir + args.model_name + ".interventions_" + args.intervention_suffixes + "_log")])
else:
    logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, handlers=[logging.StreamHandler(),logging.FileHandler(args.log_dir + args.model_name + ".analogies_log")])


####################################################################
# Load the data
####################################################################

src_token2idx, src_idx2token, src_vocab_size, trg_token2idx, trg_idx2token, trg_vocab_size, max_src_length, max_trg_length = src_trg_dicts_from_file_prefix(args.dataset_prefix, data_dir=args.data_dir, headers=args.headers)

args.vocab_size = src_vocab_size
args.decoder_vocab_size = trg_vocab_size

if args.architecture == "MLP" or args.decoder_architecture == "MLP":
    if args.uniform_src_length is None:
        args.uniform_src_length = max_src_length
    if args.uniform_trg_length is None:
        args.uniform_trg_length = max_trg_length

logging.info(args)

args.indices2tokens = src_idx2token
args.decoder_indices2tokens = trg_idx2token

# If we are generating encodings on the fly,
# specify the encoder used to do this (namely,
# the target model's encoder)
if args.encode_on_the_fly:
    file_prefix = ""
    file_suffix = ""
else:
    if args.decoder_model_name is None:
        file_prefix = args.architecture + "_"
    else:
        file_prefix = args.decoder_model_name + "_"
    file_suffix = "_encodings"


train_set = DataLoader(args.data_dir + file_prefix + args.dataset_prefix_to_encode + ".train" + file_suffix, args.batch_size, stream=args.stream, batches_per_buffer=args.batches_per_buffer, shuffle=args.shuffle, headers=args.headers, role_scheme=args.discover_role_scheme, src_token2idx=src_token2idx, trg_token2idx=trg_token2idx, pad_src_left=args.pad_src_left, pad_trg_left=args.pad_trg_left, uniform_src_length=args.uniform_src_length, uniform_trg_length=args.uniform_trg_length, input_sos=args.input_sos, encoding_is_seq=args.encoding_is_seq, dataset_size=args.training_size, encoding_model=None, standardization_filename=args.standardization_filename)
valid_set = DataLoader(args.data_dir + file_prefix + args.dataset_prefix_to_encode + ".valid" + file_suffix, args.batch_size, stream=args.stream, batches_per_buffer=args.batches_per_buffer, shuffle=args.shuffle, headers=args.headers, role_scheme=args.discover_role_scheme, src_token2idx=src_token2idx, trg_token2idx=trg_token2idx, pad_src_left=args.pad_src_left, pad_trg_left=args.pad_trg_left, uniform_src_length=args.uniform_src_length, uniform_trg_length=args.uniform_trg_length, input_sos=args.input_sos, encoding_is_seq=args.encoding_is_seq, encoding_model=None, standardization_filename=args.standardization_filename)
test_set = DataLoader(args.data_dir + file_prefix + args.dataset_prefix_to_encode + ".test" + file_suffix, args.batch_size, stream=args.stream, batches_per_buffer=args.batches_per_buffer, shuffle=args.shuffle, headers=args.headers, role_scheme=args.discover_role_scheme, src_token2idx=src_token2idx, trg_token2idx=trg_token2idx, pad_src_left=args.pad_src_left, pad_trg_left=args.pad_trg_left, uniform_src_length=args.uniform_src_length, uniform_trg_length=args.uniform_trg_length, input_sos=args.input_sos, encoding_is_seq=args.encoding_is_seq, encoding_model=None, standardization_filename=args.standardization_filename)


if args.dataset_prefix + ".gen" in os.listdir(args.data_dir):
    gen_set = DataLoader(args.data_dir + file_prefix + args.dataset_prefix_to_encode + ".gen" + file_suffix, args.batch_size, stream=args.stream, batches_per_buffer=args.batches_per_buffer, shuffle=args.shuffle, headers=args.headers, role_scheme=args.discover_role_scheme, src_token2idx=src_token2idx, trg_token2idx=trg_token2idx, pad_src_left=args.pad_src_left, pad_trg_left=args.pad_trg_left, uniform_src_length=args.uniform_src_length, uniform_trg_length=args.uniform_trg_length, input_sos=args.input_sos, encoding_is_seq=args.encoding_is_seq, encoding_model=None, standardization_filename=args.standardization_filename)
else:
    gen_set = None


####################################################################
# Create and load the target model
####################################################################

if args.role_scheme is not None:
    seq2roles = RoleAssigner(args.role_scheme, uniform_seq_length=args.uniform_src_length, memoize=args.memoize, src_idx2token=src_idx2token, src_token2idx=src_token2idx, pad_src_left=args.pad_src_left)

    seq2roles.update_for_dataset(train_set)
    seq2roles.update_for_dataset(valid_set)
    seq2roles.update_for_dataset(test_set)

    if gen_set is not None:
        seq2roles.update_for_dataset(gen_set)

    args.seq2roles = seq2roles
    args.n_roles = seq2roles.role_vocab_size

if args.decoder_role_scheme is not None:
    decoder_seq2roles = RoleAssigner(args.decoder_role_scheme, uniform_seq_length=args.uniform_trg_length, memoize=args.memoize, src_idx2token=src_idx2token, src_token2idx=src_token2idx, pad_src_left=args.pad_src_left)

    decoder_seq2roles.update_for_dataset(train_set)
    decoder_seq2roles.update_for_dataset(valid_set)
    decoder_seq2roles.update_for_dataset(test_set)

    if gen_set is not None:
        decoder_seq2roles.update_for_dataset(gen_set)

    args.decoder_seq2roles = decoder_seq2roles
    args.decoder_n_roles = decoder_seq2roles.role_vocab_size



if args.architecture == "HiddenDecoder":
    model = HiddenOnlyDecoder(vocab_size=trg_vocab_size, size_to_compress=args.size_to_compress, hidden_size=args.hidden_size, n_layers=args.n_layers, dropout=args.dropout, max_length=max_trg_length+5,  n_head=args.n_head, dim_feedforward=args.dim_feedforward).to(device=device)
else:
    model = Seq2Seq(**args.__dict__).to(device=device)
model.load_state_dict(torch.load(args.weight_dir + args.model_name + ".weights", map_location=device))


####################################################################
# Create and load the TPE (if relevant)
####################################################################


if args.intervention_suffixes != "":


    discover_seq2roles = RoleAssigner(discover_args.discover_role_scheme, uniform_seq_length=discover_args.uniform_src_length, memoize=discover_args.memoize, src_idx2token=src_idx2token, src_token2idx=src_token2idx, pad_src_left=discover_args.pad_src_left)

    # Assign fillers and roles to all the sequences in 
    # the training, validation, and test sets so that the
    # role assigner can build up a list of all observed
    # fillers and roles
    logging.info("Establishing role scheme")
    discover_seq2roles.update_for_dataset(train_set)
    discover_seq2roles.update_for_dataset(valid_set)
    discover_seq2roles.update_for_dataset(test_set)

    if gen_set is not None:
        discover_seq2roles.update_for_dataset(gen_set)

    discover_args.discover_seq2roles = discover_seq2roles
    n_fillers = discover_seq2roles.filler_vocab_size
    discover_args.discover_n_roles = discover_seq2roles.role_vocab_size
    logging.info("Role scheme established. Number of roles: " + str(discover_args.discover_n_roles - 3) + " Number of fillers: " + str(n_fillers))

    logging.info("Creating TPE")

    tpe = TensorProductEncoder(hidden_size=discover_args.discover_hidden_size, n_fillers=n_fillers, n_roles=discover_args.discover_n_roles, filler_dim=discover_args.discover_emb_size, role_dim=discover_args.discover_role_emb_size, seq2roles=discover_seq2roles, has_linear_layer=discover_args.discover_has_linear_layer, return_bindings=discover_args.return_bindings).to(device=device)

    # Load the best saved weights of the DISCOVER encoder
    tpe.load_state_dict(torch.load(discover_args.weight_dir + discover_args.model_name + ".weights", map_location=device))







####################################################################
# Run analogy evaluations
####################################################################


# The task of interleaving a sequence
# E.g., interleaved([a,b,c,d,e,f]) = [a,f,b,e,c,d]
def interleaved(sequence, start_right=False):
    if len(sequence) <= 1:
        return list(sequence)
    else:
        if start_right:
            return [sequence[-1], sequence[0]] + interleaved(sequence[1:-1], start_right=start_right)
        else:
            return [sequence[0], sequence[-1]] + interleaved(sequence[1:-1], start_right=start_right)



def remove_excess_spaces(sentence):
    if "  " in sentence:
        return remove_excess_spaces(sentence.replace("  ", " "))
    else:
        return sentence

# Mapping an input sequence to the output
# predicted by the task
def transform(sequence, task):
    if task == "copy_sentence":
        return remove_excess_spaces(" ".join(sequence).replace(".", " .").replace(",", " ,")).lower().split()
    if task == "copy_list":
        return " ".join(sequence).replace(".", "").replace(",", "").replace("Here is a list of words: ", "").split()
    if task == "copy":
        return sequence
    if task == "reverse":
        return sequence[::-1]
    if task == "sort_ascending":
        return sorted(sequence)
    if task == "sort_descending":
        return sorted(sequence)[::-1]
    if task == "interleave":
        return interleaved(sequence)


model.eval()

if args.analogy_suffixes != "":

    accuracies = []
    for analogy_suffix in args.analogy_suffixes.split(","):

        if args.architecture == "HiddenDecoder":
            encodings = {}
            fi_encoding = open(args.data_dir + args.encoder_model_name + "_" + args.dataset_prefix_to_encode + "." + analogy_suffix + "_encodings", "r")
            first = True
            for line in fi_encoding:
                if first:
                    first = False
                    continue
                parts = line.strip().split("\t")
                encodings[parts[0]] = torch.tensor([[[float(x) for x in parts[2].strip().split()]]]).to(device=device)
                encodings[parts[0]] = (encodings[parts[0]] - train_set.mean_vector) / train_set.stddev_vector

        fi = open(args.data_dir + args.analogy_prefix + analogy_suffix, "r")

        analogies = []

        first = True
        for line in fi:
            if first:
                first = False
                continue
            else:
                parts = line.strip().split("\t")
                analogies.append([parts[0].split(), parts[1].split(), parts[2].split(), parts[3].split()])

        fi.close()

        count_correct = 0
        count_total = 0
        for index, analogy in enumerate(analogies):
            batch1 = {}
            batch2 = {}
            batch4 = {}

            if args.uniform_src_length is not None:
                tokens1 = [0]*args.uniform_src_length
                tokens1[:len(analogy[0])] = [src_token2idx[elt] for elt in analogy[0]]
                batch1["input_seq"] = [tokens1]

                tokens2 = [0]*args.uniform_src_length
                tokens2[:len(analogy[1])] = [src_token2idx[elt] for elt in analogy[1]]
                batch2["input_seq"] = [tokens2]

                tokens4 = [0]*args.uniform_src_length
                tokens4[:len(analogy[3])] = [src_token2idx[elt] for elt in analogy[3]]
                batch4["input_seq"] = [tokens4]
            else:
                batch1["input_seq"] = [[src_token2idx[elt] for elt in analogy[0]]]
                batch2["input_seq"] = [[src_token2idx[elt] for elt in analogy[1]]]
                batch4["input_seq"] = [[src_token2idx[elt] for elt in analogy[3]]]

                batch1["target_seq"] = [[trg_token2idx[elt] for elt in transform(analogy[0], args.task)]]
                batch2["target_seq"] = [[trg_token2idx[elt] for elt in transform(analogy[1], args.task)]]
                batch4["target_seq"] = [[trg_token2idx[elt] for elt in transform(analogy[3], args.task)]]
            
            batch1["input_lengths"] = [len(analogy[0])]
            batch2["input_lengths"] = [len(analogy[1])]
            batch4["input_lengths"] = [len(analogy[3])]

            batch1["target_lengths"] = [len(transform(analogy[0], args.task))]
            batch2["target_lengths"] = [len(transform(analogy[1], args.task))]
            batch4["target_lengths"] = [len(transform(analogy[3], args.task))]

            if args.encoding_is_seq:
                enc1, _ = model.encoder(batch1)
                enc2, _ = model.encoder(batch2)
                enc4, _ = model.encoder(batch4)

                modified_enc = enc1 - enc2 + enc4
                log_probs = model.decoder(batch1, modified_enc, None, tf_ratio=0.0)
            else:

                if args.architecture == "HiddenDecoder":
                    enc1 = encodings[" ".join(analogy[0])]
                    enc2 = encodings[" ".join(analogy[1])]
                    enc4 = encodings[" ".join(analogy[3])]

                    modified_enc = enc1 - enc2 + enc4
                    log_probs = model(batch1, None, modified_enc, tf_ratio=0.0)

                else:
                    _, enc1 = model.encoder(batch1)
                    _, enc2 = model.encoder(batch2)
                    _, enc4 = model.encoder(batch4)

                    modified_enc = enc1 - enc2 + enc4
                    log_probs = model.decoder(batch1, None, modified_enc, tf_ratio=0.0)
            
            topv, topi = log_probs.transpose(0,1).topk(1)
            preds = topi.squeeze(2).tolist()[0]
            preds = trim_at_eos(preds)
            pred = [trg_idx2token[elt] for elt in preds]
            correct = transform(analogy[2], args.task) + ["<EOS>"]

            if pred == correct:
                count_correct += 1
            count_total += 1

            if args.prnt and index < 5:
                logging.info("Correct:   " + " ".join(transform(analogy[2], args.task)))
                logging.info("Predicted: " + " ".join(pred[:-1]))
                logging.info("")

        logging.info("Accuracy on " + analogy_suffix + " analogies: " + str(count_correct * 1.0 / count_total))
        logging.info("")

        accuracies.append("Accuracy on " + analogy_suffix + " analogies: " + str(count_correct * 1.0 / count_total))

    logging.info("")
    logging.info("")
    logging.info("")
    logging.info("")
    logging.info("Accuracy summary:")
    for acc in accuracies:
        logging.info(acc)





####################################################################
# Run causal interventions
####################################################################

if args.intervention_suffixes != "":

    accuracies = []
    for intervention_suffix in args.intervention_suffixes.split(","):

        if args.architecture == "HiddenDecoder":
            encodings = {}
            fi_encoding = open(args.data_dir + args.encoder_model_name + "_" + args.dataset_prefix_to_encode + "." + intervention_suffix + "_encodings", "r")
            first = True
            for line in fi_encoding:
                if first:
                    first = False
                    continue
                parts = line.strip().split("\t")
                encodings[parts[0]] = torch.tensor([[[float(x) for x in parts[2].strip().split()]]]).to(device=device)
                encodings[parts[0]] = (encodings[parts[0]] - train_set.mean_vector) / train_set.stddev_vector


        fi = open(args.data_dir + args.intervention_prefix + intervention_suffix, "r")

        interventions = []

        first = True
        for line in fi:
            if first:
                first = False
                continue
            else:
                parts = line.strip().split("\t")
                seq1 = parts[0].split()
                seq2 = parts[2].split()
                changes = parts[1].split(";")
                change_list = []
                for change in changes:
                    inp, outp = change.split("->")
                    inp_role, inp_filler = inp.split("&")
                    outp_role, outp_filler = outp.split("&")
                    change_list.append(((inp_role, inp_filler), (outp_role, outp_filler)))
                interventions.append([seq1, change_list, seq2])

        fi.close()

        count_correct = 0
        count_total = 0
        for index, intervention in enumerate(interventions):
            batch = {}

            if args.uniform_src_length is not None:
                tokens = [0]*args.uniform_src_length
                tokens[:len(intervention[0])] = [src_token2idx[elt] for elt in intervention[0]]
                batch["input_seq"] = [tokens]

            else:
                batch["input_seq"] = [[src_token2idx[elt] for elt in intervention[0]]]
                batch["target_seq"] = [[trg_token2idx[elt] for elt in transform(intervention[0], args.task)]]
            
            batch["input_lengths"] = [len(intervention[0])]
            batch["target_lengths"] = [len(transform(intervention[0], args.task))]



            batch_to_subtract = {}
            batch_to_add = {}

            roles_to_subtract = [elt[0][0] for elt in intervention[1]]
            fillers_to_subtract = [elt[0][1] for elt in intervention[1]]

            roles_to_add = [elt[1][0] for elt in intervention[1]]
            fillers_to_add = [elt[1][1] for elt in intervention[1]]

            roles_to_subtract = [discover_seq2roles.role_token2idx[elt] for elt in roles_to_subtract]
            fillers_to_subtract = [discover_seq2roles.filler_token2idx[elt] for elt in fillers_to_subtract]

            roles_to_add = [discover_seq2roles.role_token2idx[elt] for elt in roles_to_add]
            fillers_to_add = [discover_seq2roles.filler_token2idx[elt] for elt in fillers_to_add]

            batch_to_subtract["roles"] = [roles_to_subtract]
            batch_to_subtract["fillers"] = [fillers_to_subtract]

            batch_to_add["roles"] = [roles_to_add]
            batch_to_add["fillers"] = [fillers_to_add]


            if args.encoding_is_seq:
                # Not implemented
                pass
            else:
                if args.architecture == "HiddenDecoder":
                    enc = encodings[" ".join(intervention[0])]

                    _, enc_to_subtract = tpe(batch_to_subtract)
                    _, enc_to_add = tpe(batch_to_add)

                    modified_enc = enc - enc_to_subtract + enc_to_add
                    log_probs = model(batch, None, modified_enc, tf_ratio=0.0)

                else:
                    _, enc = model.encoder(batch)

                    _, enc_to_subtract = tpe(batch_to_subtract)
                    _, enc_to_add = tpe(batch_to_add)

                    modified_enc = enc - enc_to_subtract + enc_to_add
                    log_probs = model.decoder(batch, None, modified_enc, tf_ratio=0.0)
            
            topv, topi = log_probs.transpose(0,1).topk(1)
            preds = topi.squeeze(2).tolist()[0]
            preds = trim_at_eos(preds)
            pred = [trg_idx2token[elt] for elt in preds]
            correct = transform(intervention[2], args.task) + ["<EOS>"]

            if pred == correct:
                count_correct += 1
            count_total += 1

            if args.prnt and index < 5:
                logging.info("Correct:   " + " ".join(transform(intervention[2], args.task)))
                logging.info("Predicted: " + " ".join(pred[:-1]))
                logging.info("")

        logging.info("Accuracy on " + intervention_suffix + " interventions: " + str(count_correct * 1.0 / count_total))
        logging.info("")

        accuracies.append("Accuracy on " + intervention_suffix + " interventions: " + str(count_correct * 1.0 / count_total))

    logging.info("")
    logging.info("")
    logging.info("")
    logging.info("")
    logging.info("Accuracy summary:")
    for acc in accuracies:
        logging.info(acc)











