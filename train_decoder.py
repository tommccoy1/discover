
import os
import logging
import json
import numpy as np
from sklearn.decomposition import PCA

os.environ['HF_HOME'] = '.transformers/'

from models import *
from token_dictionary import *
from utils import *
from training import *
from evaluation import *
from role_assignment_functions import *

import argparse
from discover_argparser import discover_parser


####################################################################
# Preliminaries
####################################################################

# Check whether we are on a GPU
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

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

args.stopping_criterion = "loss"

if not args.no_train:
    model_index = 0
    model_name = args.model_name
    args.model_name = model_name + "_" + str(model_index)
    while args.model_name + ".log" in os.listdir(args.log_dir):
        model_index += 1
        args.model_name = model_name + "_" + str(model_index)

    if args.random_seed is None:
        args.random_seed = model_index

random.seed(args.random_seed)
np.random.seed(args.random_seed)
torch.manual_seed(args.random_seed)

if args.dataset_prefix_to_encode is None:
    args.dataset_prefix_to_encode = args.dataset_prefix

if args.encoder_model_name is None:
    args.encoder_model_name = args.decoder_model_name

# Even if the target model was trained with an input SOS token,
# we don't include it in the decomposition
args.input_sos = False

logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, handlers=[logging.StreamHandler(),logging.FileHandler(args.log_dir + args.model_name + ".log")])
logging.info(args)



####################################################################
# Load the data
####################################################################

src_token2idx, src_idx2token, src_vocab_size, trg_token2idx, trg_idx2token, trg_vocab_size, max_src_length, max_trg_length = src_trg_dicts_from_file_prefix(args.dataset_prefix, data_dir=args.data_dir, headers=args.headers)

args.indices2tokens = src_idx2token
args.decoder_indices2tokens = trg_idx2token

if args.architecture == "MLP" or args.decoder_architecture == "MLP":
    if args.uniform_src_length is None:
        args.uniform_src_length = max_src_length
    if args.uniform_trg_length is None:
        args.uniform_trg_length = max_trg_length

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

# Create data loaders for the training, validation, and test data
train_set = DataLoader(args.data_dir + file_prefix + args.dataset_prefix_to_encode + ".train" + file_suffix, args.batch_size, stream=args.stream, batches_per_buffer=args.batches_per_buffer, shuffle=args.shuffle, headers=args.headers, role_scheme=args.discover_role_scheme, src_token2idx=src_token2idx, trg_token2idx=trg_token2idx, pad_src_left=args.pad_src_left, pad_trg_left=args.pad_trg_left, uniform_src_length=args.uniform_src_length, uniform_trg_length=args.uniform_trg_length, input_sos=args.input_sos, encoding_is_seq=args.encoding_is_seq, dataset_size=args.training_size, encoding_model=None, standardization_filename=args.standardization_filename)
valid_set = DataLoader(args.data_dir + file_prefix + args.dataset_prefix_to_encode + ".valid" + file_suffix, args.batch_size, stream=args.stream, batches_per_buffer=args.batches_per_buffer, shuffle=args.shuffle, headers=args.headers, role_scheme=args.discover_role_scheme, src_token2idx=src_token2idx, trg_token2idx=trg_token2idx, pad_src_left=args.pad_src_left, pad_trg_left=args.pad_trg_left, uniform_src_length=args.uniform_src_length, uniform_trg_length=args.uniform_trg_length, input_sos=args.input_sos, encoding_is_seq=args.encoding_is_seq, dataset_size=args.training_size, encoding_model=None, standardization_filename=args.standardization_filename)
test_set = DataLoader(args.data_dir + file_prefix + args.dataset_prefix_to_encode + ".test" + file_suffix, args.batch_size, stream=args.stream, batches_per_buffer=args.batches_per_buffer, shuffle=args.shuffle, headers=args.headers, role_scheme=args.discover_role_scheme, src_token2idx=src_token2idx, trg_token2idx=trg_token2idx, pad_src_left=args.pad_src_left, pad_trg_left=args.pad_trg_left, uniform_src_length=args.uniform_src_length, uniform_trg_length=args.uniform_trg_length, input_sos=args.input_sos, encoding_is_seq=args.encoding_is_seq, dataset_size=args.training_size, encoding_model=None, standardization_filename=args.standardization_filename)


if file_prefix + args.dataset_prefix_to_encode + ".gen" + file_suffix in os.listdir(args.data_dir):
    gen_set = DataLoader(args.data_dir + file_prefix + args.dataset_prefix_to_encode + ".gen" + file_suffix, args.batch_size, stream=args.stream, batches_per_buffer=args.batches_per_buffer, shuffle=args.shuffle, headers=args.headers, role_scheme=args.discover_role_scheme, src_token2idx=src_token2idx, trg_token2idx=trg_token2idx, pad_src_left=args.pad_src_left, pad_trg_left=args.pad_trg_left, uniform_src_length=args.uniform_src_length, uniform_trg_length=args.uniform_trg_length, input_sos=args.input_sos, encoding_is_seq=args.encoding_is_seq, dataset_size=args.training_size, encoding_model=None, standardization_filename=args.standardization_filename)
else:
    gen_set = None




####################################################################
# Create the decoding model
####################################################################

logging.info("Creating decoder model")

# Adding wiggle room to the max_length to allow for the EOS token and to get
# a better view of model errors
decoder = HiddenDecoder(vocab_size=trg_vocab_size, size_to_compress=args.size_to_compress, hidden_size=args.hidden_size, n_layers=args.n_layers, dropout=args.dropout, max_length=max_trg_length+5,  n_head=args.n_head, dim_feedforward=args.dim_feedforward).to(device=device)



####################################################################
# Train the model
####################################################################

if args.no_train:
    if args.model_name + ".weights" not in os.listdir(args.weight_dir):
        torch.save(model.state_dict(), args.weight_dir + args.model_name + ".weights")

else:
    # Train the model
    args.stopping_criterion = "loss"
    args.task_type = "seq2seq"

    train(model=decoder, training_set=train_set, valid_set=valid_set, **args.__dict__)


# Load best saved weights
decoder.load_state_dict(torch.load(args.weight_dir + args.model_name + ".weights"))




####################################################################
# Evaluate
####################################################################

results = evaluate(decoder, test_set, task_type="seq2seq", no_eos=args.no_eos, tf_ratio=0.0, pad_trg_left=args.pad_trg_left, prnt=args.prnt, index2token=trg_idx2token)
test_acc = results["accuracy"]
logging.info("Test accuracy: " + str(test_acc))



# Log the arguments used in the decomposition
args.indices2tokens = None
args.decoder_indices2tokens = None
with open(args.log_dir + args.model_name + ".training_args.json", 'w') as fo:
    json.dump(vars(args), fo)


