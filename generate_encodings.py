
import os
import json

from models import *
from role_assignment_functions import *
from token_dictionary import *
from utils import *

import argparse
from discover_argparser import discover_parser

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')


####################################################################
# Process arguments
####################################################################

parser = argparse.ArgumentParser(parents=[discover_parser], description="Arguments governing model architectures and training")

args = parser.parse_args()

def remove_padding(lst):
    return [value for value in lst if value != "<PAD>"]

if args.json_args is not None:
    with open(args.json_args, 'rt') as f:
        copy_args = argparse.Namespace()
        copy_args.__dict__.update(json.load(f))
        args = parser.parse_args(namespace=copy_args)

if args.dataset_prefix_to_encode is None:
    args.dataset_prefix_to_encode = args.dataset_prefix




####################################################################
# Load the data
####################################################################

src_token2idx, src_idx2token, src_vocab_size, trg_token2idx, trg_idx2token, trg_vocab_size, max_src_length, max_trg_length = src_trg_dicts_from_file_prefix(args.dataset_prefix_to_encode, data_dir=args.data_dir, headers=args.headers)

args.indices2tokens = src_idx2token
args.decoder_indices2tokens = trg_idx2token

if args.vocab_size > src_vocab_size:
    for i in range(src_vocab_size, args.vocab_size):
        src_token2idx[str(i-3)] = i
        src_idx2token[i] = str(i-3)

        trg_token2idx[str(i-3)] = i
        trg_idx2token[i] = str(i-3)

train_set = DataLoader(args.data_dir + args.dataset_prefix_to_encode + ".train", 1, stream=args.stream, batches_per_buffer=args.batches_per_buffer, shuffle=args.shuffle, headers=args.headers, role_scheme=args.role_scheme, src_token2idx=src_token2idx, trg_token2idx=trg_token2idx, pad_src_left=args.pad_src_left, pad_trg_left=args.pad_trg_left, uniform_src_length=args.uniform_src_length, uniform_trg_length=args.uniform_trg_length, input_sos=args.input_sos, encoding_is_seq=args.encoding_is_seq)
valid_set = DataLoader(args.data_dir + args.dataset_prefix_to_encode + ".valid", 1, stream=args.stream, batches_per_buffer=args.batches_per_buffer, shuffle=args.shuffle, headers=args.headers, role_scheme=args.role_scheme, src_token2idx=src_token2idx, trg_token2idx=trg_token2idx, pad_src_left=args.pad_src_left, pad_trg_left=args.pad_trg_left, uniform_src_length=args.uniform_src_length, uniform_trg_length=args.uniform_trg_length, input_sos=args.input_sos, encoding_is_seq=args.encoding_is_seq)
test_set = DataLoader(args.data_dir + args.dataset_prefix_to_encode + ".test", 1, stream=args.stream, batches_per_buffer=args.batches_per_buffer, shuffle=args.shuffle, headers=args.headers, role_scheme=args.role_scheme, src_token2idx=src_token2idx, trg_token2idx=trg_token2idx, pad_src_left=args.pad_src_left, pad_trg_left=args.pad_trg_left, uniform_src_length=args.uniform_src_length, uniform_trg_length=args.uniform_trg_length, input_sos=args.input_sos, encoding_is_seq=args.encoding_is_seq)


if args.dataset_prefix_to_encode + ".gen" in os.listdir(args.data_dir):
    gen_set = DataLoader(args.data_dir + args.dataset_prefix_to_encode + ".gen", 1, stream=args.stream, batches_per_buffer=args.batches_per_buffer, shuffle=args.shuffle, headers=args.headers, role_scheme=args.role_scheme, src_token2idx=src_token2idx, trg_token2idx=trg_token2idx, pad_src_left=args.pad_src_left, pad_trg_left=args.pad_trg_left, uniform_src_length=args.uniform_src_length, uniform_trg_length=args.uniform_trg_length, input_sos=args.input_sos, encoding_is_seq=args.encoding_is_seq)
else:
    gen_set = None

# For when the target model's encoder and/or decoder uses roles (this is rare)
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

    args.decoder_seq2roles= decoder_seq2roles
    args.decoder_n_roles = decoder_seq2roles.role_vocab_size



####################################################################
# Create the model
####################################################################

model = Seq2Seq(**args.__dict__)

model.load_state_dict(torch.load(args.weight_dir + args.model_name + ".weights"))
model.to(device=device)


####################################################################
# Write encodings from the models to a file
####################################################################

model.eval()

for suffix, dataset in [(".train_encodings", train_set), (".valid_encodings", valid_set), (".test_encodings", test_set), (".gen_encodings", gen_set)]:

    if dataset is None:
        continue

    fo = open(args.data_dir + args.model_name + "_" + args.dataset_prefix_to_encode + suffix, "w")

    if args.headers:
        fo.write("input_seq\ttarget_seq\tencoding\n")

    for batch in dataset:
        src_seq = batch["input_seq"]
        trg_seq = batch["target_seq"]
        src_seq = remove_padding([src_idx2token[token] for token in src_seq[0]])
        trg_seq = remove_padding([trg_idx2token[token] for token in trg_seq[0]])

        if args.encoding_is_seq:
            encoding, _ = model.encoder(batch)
            encoding = encoding.squeeze(1).tolist()
            encoding_str = "/".join([" ".join([str(x) for x in sub_encoding]) for sub_encoding in encoding])
        else:
            _, encoding = model.encoder(batch)
            encoding = encoding.tolist()[0][0]
            encoding_str = " ".join([str(x) for x in encoding])
    
        fo.write(" ".join(src_seq) + "\t" + " ".join(trg_seq) + "\t" + encoding_str + "\n")


