
import os
import logging
import json
import numpy as np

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
if args.encoding_is_seq:
    args.return_bindings = True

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

logging.basicConfig(format='%(asctime)s %(levelname)-8s %(message)s', level=logging.INFO, handlers=[logging.StreamHandler(),logging.FileHandler(args.log_dir + args.model_name + args.log_suffix + ".log")])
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

# For when the target model's encoder and/or decoder uses roles (this is rare)
if args.role_scheme is not None:

    train_set_for_roles = DataLoader(args.data_dir + file_prefix + args.dataset_prefix + ".train" + file_suffix, args.batch_size, stream=args.stream, batches_per_buffer=args.batches_per_buffer, shuffle=args.shuffle, headers=args.headers, role_scheme=args.discover_role_scheme, src_token2idx=src_token2idx, trg_token2idx=trg_token2idx, pad_src_left=args.pad_src_left, pad_trg_left=args.pad_trg_left, uniform_src_length=args.uniform_src_length, uniform_trg_length=args.uniform_trg_length, input_sos=args.input_sos, encoding_is_seq=args.encoding_is_seq, dataset_size=args.training_size, encoding_model=None, standardization_filename=args.standardization_filename)
    valid_set_for_roles = DataLoader(args.data_dir + file_prefix + args.dataset_prefix + ".valid" + file_suffix, args.batch_size, stream=args.stream, batches_per_buffer=args.batches_per_buffer, shuffle=args.shuffle, headers=args.headers, role_scheme=args.discover_role_scheme, src_token2idx=src_token2idx, trg_token2idx=trg_token2idx, pad_src_left=args.pad_src_left, pad_trg_left=args.pad_trg_left, uniform_src_length=args.uniform_src_length, uniform_trg_length=args.uniform_trg_length, input_sos=args.input_sos, encoding_is_seq=args.encoding_is_seq, dataset_size=args.training_size, encoding_model=None, standardization_filename=args.standardization_filename)
    test_set_for_roles = DataLoader(args.data_dir + file_prefix + args.dataset_prefix + ".test" + file_suffix, args.batch_size, stream=args.stream, batches_per_buffer=args.batches_per_buffer, shuffle=args.shuffle, headers=args.headers, role_scheme=args.discover_role_scheme, src_token2idx=src_token2idx, trg_token2idx=trg_token2idx, pad_src_left=args.pad_src_left, pad_trg_left=args.pad_trg_left, uniform_src_length=args.uniform_src_length, uniform_trg_length=args.uniform_trg_length, input_sos=args.input_sos, encoding_is_seq=args.encoding_is_seq, dataset_size=args.training_size, encoding_model=None, standardization_filename=args.standardization_filename)

    if args.architecture == "AtomicPair":
        seq2pairs = PairAssigner(args.role_scheme)
        seq2pairs.update_for_dataset(train_set_for_roles)
        seq2pairs.update_for_dataset(valid_set_for_roles)
        seq2pairs.update_for_dataset(test_set_for_roles)

        args.seq2pairs = seq2pairs
        args.n_pairs = seq2pairs.pair_vocab_size

    else:
        seq2roles = RoleAssigner(args.role_scheme, uniform_seq_length=args.uniform_src_length, memoize=args.memoize, src_idx2token=src_idx2token, src_token2idx=src_token2idx, pad_src_left=args.pad_src_left)

        seq2roles.update_for_dataset(train_set_for_roles)
        seq2roles.update_for_dataset(valid_set_for_roles)
        seq2roles.update_for_dataset(test_set_for_roles)

        args.seq2roles = seq2roles
        args.n_roles = seq2roles.role_vocab_size

if args.decoder_role_scheme is not None:
    decoder_seq2roles = RoleAssigner(args.decoder_role_scheme, uniform_seq_length=args.uniform_trg_length, memoize=args.memoize, src_idx2token=src_idx2token, src_token2idx=src_token2idx, pad_src_left=args.pad_src_left)
    decoder_seq2roles.update_for_dataset(train_set)
    decoder_seq2roles.update_for_dataset(valid_set)
    decoder_seq2roles.update_for_dataset(test_set)
    
    args.decoder_seq2roles= decoder_seq2roles
    args.decoder_n_roles = decoder_seq2roles.role_vocab_size





####################################################################
# Create the target model (the model we are trying to approximate)
####################################################################

if not args.discover_no_load_target:


    target_model = Seq2Seq(**args.__dict__)
    target_model.load_state_dict(torch.load(args.weight_dir + args.decoder_model_name + ".weights", map_location=device))
    target_model.to(device=device)

    # No dropout in the target model
    target_model.eval()

    # If we are generating encodings on the fly,
    # specify the encoder used to do this (namely,
    # the target model's encoder)
    if args.encode_on_the_fly:
        encoding_model = target_model.encoder
        for name, param in encoding_model.named_parameters():
            param.requires_grad = False
        train_set.encoding_model = encoding_model
        valid_set.encoding_model = encoding_model
        test_set.encoding_model = encoding_model

        # Need to reset the datasets so that they
        # now compute the encodings
        train_set.reset(hard_reset=True)
        valid_set.reset(hard_reset=True)
        test_set.reset(hard_reset=True)



####################################################################
# Create the role scheme for the DISCOVER model
####################################################################

discover_seq2roles = RoleAssigner(args.discover_role_scheme, uniform_seq_length=args.uniform_src_length, memoize=args.memoize, src_idx2token=src_idx2token, src_token2idx=src_token2idx, pad_src_left=args.pad_src_left) 

# Assign fillers and roles to all the sequences in 
# the training, validation, and test sets so that the
# role assigner can build up a list of all observed
# fillers and roles
logging.info("Establishing role scheme")
discover_seq2roles.update_for_dataset(train_set)
discover_seq2roles.update_for_dataset(valid_set)
discover_seq2roles.update_for_dataset(test_set)


args.discover_seq2roles = discover_seq2roles
n_fillers = discover_seq2roles.filler_vocab_size
args.discover_n_roles = discover_seq2roles.role_vocab_size
logging.info("Role scheme established. Number of roles: " + str(args.discover_n_roles - 3) + " Number of fillers: " + str(n_fillers))





####################################################################
# Create the DISCOVER model
####################################################################

logging.info("Creating TPE")

tpe = TensorProductEncoder(hidden_size=args.discover_hidden_size, n_fillers=n_fillers, n_roles=args.discover_n_roles, filler_dim=args.discover_emb_size, role_dim=args.discover_role_emb_size, seq2roles=discover_seq2roles, has_linear_layer=args.discover_has_linear_layer, return_bindings=args.return_bindings).to(device=device)





####################################################################
# Run the decomposition
####################################################################

logging.info("Beginning decomposition")
if args.no_train:
    pass

else:
    # Train a DISCOVER encoder on mean squared error with the target encodings
    # This is the "standard" usage of DISCOVER (e.g., what we've done in
    # the TPDN paper and the ROLE paper)
    train(model=tpe, training_set=train_set, valid_set=valid_set, **args.__dict__)

# Load the best saved weights of the DISCOVER encoder
tpe.load_state_dict(torch.load(args.weight_dir + args.model_name + ".weights", map_location=device))

logging.info("TPE parameter count: " + str(count_params(tpe)))

# Subtracting 3 due to the 3 extra ones (EOS/SOS/pad)
logging.info("Number of roles: " + str(args.discover_n_roles - 3))





####################################################################
# Evaluate
####################################################################


if args.extra_evaluation_suffixes is not None:
    extra_eval_sets = []

    for extra_evaluation_suffix in args.extra_evaluation_suffixes.split(","):

        if extra_evaluation_suffix == "NONE":
            continue
        
        gen_set = DataLoader(args.data_dir + file_prefix + args.dataset_prefix_to_encode + extra_evaluation_suffix + file_suffix, args.batch_size, stream=args.stream, batches_per_buffer=args.batches_per_buffer, shuffle=args.shuffle, headers=args.headers, role_scheme=args.discover_role_scheme, src_token2idx=src_token2idx, trg_token2idx=trg_token2idx, pad_src_left=args.pad_src_left, pad_trg_left=args.pad_trg_left, uniform_src_length=args.uniform_src_length, uniform_trg_length=args.uniform_trg_length, input_sos=args.input_sos, encoding_is_seq=args.encoding_is_seq, dataset_size=args.training_size, encoding_model=None, standardization_filename=args.standardization_filename)
        if args.encode_on_the_fly:
            gen_set.encoding_model = encoding_model
        gen_set.reset(hard_reset=True)

        extra_eval_sets.append([extra_evaluation_suffix, gen_set])




# Get MSE on test set
if args.encoding_is_seq:
    results = evaluate(tpe, test_set, task_type="encoding_seq", no_eos=args.no_eos, criterion=nn.MSELoss(), pad_trg_left=args.pad_trg_left) 
    test_loss = results["loss"]
else:
    results = evaluate(tpe, test_set, task_type="encoding", no_eos=args.no_eos, criterion=nn.MSELoss(), pad_trg_left=args.pad_trg_left) 
    test_loss = results["loss"]

logging.info("Test MSE:" + str(test_loss))

if args.extra_evaluation_suffixes is not None:
    for gen_name, gen_set in extra_eval_sets:
        
        # Get MSE on gen set
        if args.encoding_is_seq:
            results = evaluate(tpe, gen_set, task_type="encoding_seq", no_eos=args.no_eos, criterion=nn.MSELoss(), pad_trg_left=args.pad_trg_left)
            gen_loss = results["loss"]
        else:
            results = evaluate(tpe, gen_set, task_type="encoding", no_eos=args.no_eos, criterion=nn.MSELoss(), pad_trg_left=args.pad_trg_left)
            gen_loss = results["loss"]
        logging.info("MSE on " + gen_name + ":" + str(gen_loss))


# Swapping accuracy and swapping agreement
if args.eval_swapping:

    if args.hidden_decoder_name is not None:
        decoder = HiddenOnlyDecoder(vocab_size=trg_vocab_size, size_to_compress=args.size_to_compress, hidden_size=args.hidden_size, n_layers=args.n_layers, dropout=args.dropout, max_length=max_trg_length+5,  n_head=args.n_head, dim_feedforward=args.dim_feedforward).to(device=device)
        decoder.load_state_dict(torch.load(args.hidden_decoder_name + ".weights", map_location=device))
        swapping_model = Seq2Seq(encoder=tpe, decoder=decoder).to(device=device)

        target_model = HiddenDecoder(vocab_size=trg_vocab_size, size_to_compress=args.size_to_compress, hidden_size=args.hidden_size, n_layers=args.n_layers, dropout=args.dropout, max_length=max_trg_length+5, n_head=args.n_head, dim_feedforward=args.dim_feedforward).to(device=device)
        target_model.load_state_dict(torch.load(args.hidden_decoder_name + ".weights", map_location=device))

    else:
    
        # Create the model for swapping accuracy
        swapping_model = Seq2Seq(**args.__dict__)
        swapping_model.load_state_dict(torch.load(args.weight_dir + args.decoder_model_name + ".weights", map_location=device))

        swapping_model.encoder = tpe
        swapping_model.to(device=device)


    # Evaluate on the test set
    results = evaluate(swapping_model, test_set, task_type="seq2seq", no_eos=args.no_eos, tf_ratio=0.0, target_model=target_model, pad_trg_left=args.pad_trg_left, prnt=args.prnt, index2token=trg_idx2token)
    test_acc = results["accuracy"]
    logging.info("Test accuracy: " + str(test_acc))

    test_agreement = results["agreement"]
    logging.info("Test agreement: " + str(test_agreement))


    if args.extra_evaluation_suffixes is not None:
        for gen_name, gen_set in extra_eval_sets:

            # Evaluate on the gen set
            results = evaluate(swapping_model, gen_set, task_type="seq2seq", no_eos=args.no_eos, tf_ratio=0.0, target_model=target_model, pad_trg_left=args.pad_trg_left, prnt=args.prnt, index2token=trg_idx2token)

            accuracy = results["accuracy"]
            agreement = results["agreement"]

            logging.info("Accuracy on " + gen_name + ": " + str(accuracy))
            logging.info("Agreement on " + gen_name + ": " + str(agreement))


# Nearest neighbor evaluation: For every item in the test set,
# get the DISCOVER encoding. Then, find the DISCOVER encoding's
# nearest neighbor among all of the target encodings across the
# train, validation, and test sets. Check whether the nearest
# neighbor is the right one
if args.eval_nearest_neighbor_all:
    train_set.reset()
    valid_set.reset()
    test_set.reset()

    nn_acc = nearest_neighbor(tpe, test_set, [train_set, valid_set, test_set])
    logging.info("Nearest neighbor accuracy (all): " + str(nn_acc))

    if args.extra_evaluation_suffixes is not None:
        for gen_name, gen_set in extra_eval_sets:
        
            train_set.reset()
            valid_set.reset()
            test_set.reset()
            for _, indiv_gen_set in extra_eval_sets:
                indiv_gen_set.reset()

            nn_acc = nearest_neighbor(tpe, gen_set, [train_set, valid_set, test_set] + [extra_eval_set[1] for extra_eval_set in extra_eval_sets])
            logging.info("Nearest neighbor accuracy (all) on " + gen_name + ": " + str(nn_acc))

# Nearest neighbor evaluation: For every item in the test set,
# get the DISCOVER encoding. Then, find the DISCOVER encoding's
# nearest neighbor among the target encodings just for the
# test set. Check whether the nearest neighbor is the right one
if args.eval_nearest_neighbor_test:
    test_set.reset()

    nn_acc = nearest_neighbor(tpe, test_set, [test_set])
    logging.info("Nearest neighbor accuracy (test): " + str(nn_acc))


    if args.extra_evaluation_suffixes is not None:
        for gen_name, gen_set in extra_eval_sets:
            gen_set.reset()
            nn_acc = nearest_neighbor(tpe, gen_set, [gen_set])
            logging.info("Nearest neighbor accuracy (gen) on " + gen_name + ": " + str(nn_acc))

# Total variation distance
if args.eval_tvd:

    test_set.reset()
    tvd_results = one_minus_tvd(tpe, target_model.decoder, test_set, target_encoder=target_model.encoder, no_eos=args.no_eos, pad_trg_left=args.pad_trg_left, encoding_is_seq=args.encoding_is_seq) 

    logging.info("1 - TVD: " + str(tvd_results))

    if args.extra_evaluation_suffixes is not None:
        for gen_name, gen_set in extra_eval_sets:
            gen_set.reset()

            tvd_results = one_minus_tvd(tpe, target_model.decoder, gen_set, target_encoder=target_model.encoder, no_eos=args.no_eos, pad_trg_left=args.pad_trg_left, encoding_is_seq=args.encoding_is_seq)
            logging.info("1 - TVD (" + gen_name + "): " + str(tvd_results))

# Explained variance
if args.eval_r_squared:
    test_set.reset()
    r2 = r_squared(tpe, test_set, encoding_is_seq=args.encoding_is_seq)
    logging.info("R2: " + str(r2))

    if args.extra_evaluation_suffixes is not None:
        for gen_name, gen_set in extra_eval_sets:
            gen_set.reset()

            r2 = r_squared(tpe, gen_set, encoding_is_seq=args.encoding_is_seq)
            logging.info("R2 (" + gen_name + "): " + str(r2))


# Log the arguments used in the decomposition
if not args.no_train:
    args.seq2roles = None
    args.seq2pairs = None
    args.decoder_seq2roles = None
    args.discover_seq2roles = None
    args.indices2tokens = None
    args.decoder_indices2tokens = None
    with open(args.log_dir + args.model_name + ".decomposition_args.json", 'w') as fo:
        json.dump(vars(args), fo)


