import numpy as np
import random
from random import shuffle

import json
import argparse


from datetime import datetime



####################################################################
# Dataset creation arguments
####################################################################

parser = argparse.ArgumentParser()
parser.add_argument("--n_train", help="size of the training set", type=int, default=0)
parser.add_argument("--n_valid", help="size of the validation set", type=int, default=0)
parser.add_argument("--n_test", help="size of the test set", type=int, default=0)
parser.add_argument("--n_gen", help="size of each generalization set", type=int, default=0)
parser.add_argument("--max_seq_length", help="maximum sequence length", type=int, default=6)
parser.add_argument("--min_seq_length", help="minimum sequence length", type=int, default=1)
parser.add_argument("--withheld_ltr", help="comma-separated list of withheld letter/position pairs; each pair should be letter-hyphen-position. E.g., A-1,C-3 means to withhold A in position 1 and C in position 3", type=str, default="")
parser.add_argument("--withheld_rtl", help="comma-separated list of withheld letter/position pairs where positions count from right to left; each pair should be letter-hyphen-position. E.g., A-1,C-3 means to withhold A in position 2nd-from-right and C in position 4th-from-right", type=str, default="")
parser.add_argument("--withheld_abc", help="comma-separated list of withheld letter/position pairs where positions count from first to last in alphabetical order; each pair should be letter-hyphen-position. E.g., M-1,T-3 means to withhold M in position 2nd in alphabetical order and T in position 4th in alphabetical order", type=str, default="")
parser.add_argument("--withheld_ltr_valid", help="comma-separated list of withheld letter/position pairs for gen validation; each pair should be letter-hyphen-position. E.g., A-1,C-3 means to withhold A in position 1 and C in position 3", type=str, default="")
parser.add_argument("--withheld_rtl_valid", help="comma-separated list of withheld letter/position pairs for gen validation where positions count from right to left; each pair should be letter-hyphen-position. E.g., A-1,C-3 means to withhold A in position 2nd-from-right and C in position 4th-from-right", type=str, default="")
parser.add_argument("--withheld_abc_valid", help="comma-separated list of withheld letter/position pairs for gen validation where positions count from first to last in alphabetical order; each pair should be letter-hyphen-position. E.g., M-1,T-3 means to withhold M in position 2nd in alphabetical order and T in position 4th in alphabetical order", type=str, default="")
parser.add_argument("--withheld_prev", help="prefix of previously-generated data that should be withheld", type=str, default=None)
parser.add_argument("--prefix", help="prefix of file to save the sequences to", type=str, default=None)
parser.add_argument("--task", help="task", type=str, default=None)
parser.add_argument("--random_seed", help="random seed", type=int, default=12345)
parser.add_argument("--data_dir", help="directory for saving data", type=str, default="data/")
args = parser.parse_args()

if args.random_seed is None:
    args.random_seed = random.randint(0,1000)

random.seed(args.random_seed)
np.random.seed(args.random_seed)




####################################################################
# Define tasks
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

# Mapping an input sequence to the output
# predicted by the task
def transform(sequence, task):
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
    if task == "interleave_right":
        return interleaved(sequence, start_right=True)



####################################################################
# Deal with systematic withholding
####################################################################



# Determining whether a sequence is in-distribution based on the 
# withholding specified by args.withheld_ltr
withhold_ltr_dict = {}
withhold_rtl_dict = {}
withhold_abc_dict = {}

withhold_ltr_valid_dict = {}
withhold_rtl_valid_dict = {}
withhold_abc_valid_dict = {}

for withhold_dict, withhold_str in [(withhold_ltr_dict, args.withheld_ltr), (withhold_rtl_dict, args.withheld_rtl), (withhold_abc_dict, args.withheld_abc),
                                    (withhold_ltr_valid_dict, args.withheld_ltr_valid), (withhold_rtl_valid_dict, args.withheld_rtl_valid), (withhold_abc_valid_dict, args.withheld_abc_valid)
        ]:

    if len(withhold_str) != 0:
        withhold_pairs = withhold_str.split(",")
    else:
        withhold_pairs = []

    for pair in withhold_pairs:
        parts = pair.split("-")
        letter = parts[0]
        index = int(parts[1])

        if index not in withhold_dict:
            withhold_dict[index] = []
        if letter not in withhold_dict[index]:
            withhold_dict[index].append(letter)


def count_ood(seq):
    indices_ood = {}
    tagged_seq = [(index, elt) for index, elt in enumerate(seq)]

    for ltr_index, (index, elt) in enumerate(tagged_seq):
        if (ltr_index in withhold_ltr_dict and elt in withhold_ltr_dict[ltr_index]) or (ltr_index in withhold_ltr_valid_dict and elt in withhold_ltr_valid_dict[ltr_index]):
            indices_ood[index] = 1

    for rtl_index, (index, elt) in enumerate(tagged_seq[::-1]):
        if (rtl_index in withhold_rtl_dict and elt in withhold_rtl_dict[rtl_index]) or (rtl_index in withhold_rtl_valid_dict and elt in withhold_rtl_valid_dict[rtl_index]):
            indices_ood[index] = 1

    for abc_index, (index, elt) in enumerate(sorted(tagged_seq, key=lambda x: x[1])):
        if (abc_index in withhold_abc_dict and elt in withhold_abc_dict[abc_index]) or (abc_index in withhold_abc_valid_dict and elt in withhold_abc_valid_dict[abc_index]):
            indices_ood[index] = 1

    return len(indices_ood)

def count_doubly_ood(seq):
    
    number_doubly_ood = 0
    for index, elt in enumerate(seq):
        ltr_index = index
        rtl_index = len(seq) - ltr_index - 1

        if (ltr_index in withhold_ltr_dict and elt in withhold_ltr_dict[ltr_index]) or (ltr_index in withhold_ltr_valid_dict and elt in withhold_ltr_valid_dict[ltr_index]):
            if (rtl_index in withhold_rtl_dict and elt in withhold_rtl_dict[rtl_index]) or (rtl_index in withhold_rtl_valid_dict and elt in withhold_rtl_valid_dict[rtl_index]):
                number_doubly_ood += 1

    return number_doubly_ood




####################################################################
# Example generation
####################################################################


seen_examples = {}
if args.withheld_prev is not None:
    for suffix in [".train", ".valid", ".test"]:

        fi = open(args.data_dir + args.withheld_prev + suffix, "r")

        first = True
        for line in fi:
            if first:
                first = False
                continue
            else:
                seq = tuple(line.strip().split("\t")[0].split())
                seen_examples[seq] = 1

        fi.close()



alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Creates a list of num_examples_needed examples
# Each example consists of a sequence of letters of
# length seq_length, where each letter is randomly
# drawn from A to Z
# If ood is False, all examples must be in-distribution
# Else, all examples must be out-of-distribution
# All examples must be unique
def generate_examples(min_seq_length, max_seq_length, num_examples_needed, doubly_ood=False, number_ood=0, gen_valid=False, dict_examples={}):

    list_examples = []

    num_examples = 0
    while num_examples < num_examples_needed:

        if number_ood > 0:
            seq_length = max_seq_length
        else:
            seq_length = min_seq_length + np.random.randint(max_seq_length - min_seq_length + 1)

        seq = list(np.random.randint(26,size=seq_length))
        seq = [alphabet[x] for x in seq]
        if gen_valid:
            seq = make_ood_valid(seq, number_ood)
        else:
            seq = make_ood(seq, number_ood)
        seq = tuple(seq)

        if seq not in dict_examples:
            if doubly_ood and number_ood > 0:
                count_ood_elts = count_doubly_ood(seq)
            else:
                count_ood_elts = count_ood(seq)

            if count_ood_elts == number_ood:
                list_examples.append((seq, transform(seq, args.task)))
                dict_examples[seq] = 1
                num_examples += 1

    return list_examples, dict_examples


# Given a sequence, modify n_ood of its
# elements to make them out-of-distribution
def make_ood(seq, n_ood):

    new_seq = seq[:]

    # If we're doing bidirectional withholding, we assume that
    # the call is set up such that left-to-right whithholding
    # automatically takes care of bidirectional withholding too
    if len(withhold_ltr_dict) != 0:
       
        positions_to_withhold = list(withhold_ltr_dict.keys())
        shuffle(positions_to_withhold)
        positions_to_withhold = positions_to_withhold[:n_ood]


        for position_to_withhold in positions_to_withhold:
            new_seq[position_to_withhold] = random.choice(withhold_ltr_dict[position_to_withhold])

    elif len(withhold_rtl_dict) != 0:
        
        positions_to_withhold = list(withhold_rtl_dict.keys())
        shuffle(positions_to_withhold)
        positions_to_withhold = positions_to_withhold[:n_ood]

        new_seq = new_seq[::-1]
        for position_to_withhold in positions_to_withhold:
            new_seq[position_to_withhold] = random.choice(withhold_rtl_dict[position_to_withhold])
        new_seq = new_seq[::-1]

    elif len(withhold_abc_dict) != 0:

        positions_to_withhold = list(withhold_abc_dict.keys())
        shuffle(positions_to_withhold)
        positions_to_withhold = positions_to_withhold[:n_ood]

        new_seq = sorted(new_seq)
        for position_to_withhold in positions_to_withhold:
            new_seq[position_to_withhold] = random.choice(withhold_abc_dict[position_to_withhold])
        shuffle(new_seq)

    return new_seq


# Given a sequence, modify n_ood of its
# elements to make them out-of-distribution
def make_ood_valid(seq, n_ood):

    new_seq = seq[:]

    # If we're doing bidirectional withholding, we assume that
    # the call is set up such that left-to-right whithholding
    # automatically takes care of bidirectional withholding too
    if len(withhold_ltr_valid_dict) != 0:

        positions_to_withhold = list(withhold_ltr_valid_dict.keys())
        shuffle(positions_to_withhold)
        positions_to_withhold = positions_to_withhold[:n_ood]

        for position_to_withhold in positions_to_withhold:
            new_seq[position_to_withhold] = random.choice(withhold_ltr_valid_dict[position_to_withhold])

    elif len(withhold_rtl_valid_dict) != 0:

        positions_to_withhold = list(withhold_rtl_valid_dict.keys())
        shuffle(positions_to_withhold)
        positions_to_withhold = positions_to_withhold[:n_ood]

        new_seq = new_seq[::-1]
        for position_to_withhold in positions_to_withhold:
            new_seq[position_to_withhold] = random.choice(withhold_rtl_valid_dict[position_to_withhold])
        new_seq = new_seq[::-1]

    elif len(withhold_abc_valid_dict) != 0:

        positions_to_withhold = list(withhold_abc_valid_dict.keys())
        shuffle(positions_to_withhold)
        positions_to_withhold = positions_to_withhold[:n_ood]

        new_seq = sorted(new_seq)
        for position_to_withhold in positions_to_withhold:
            new_seq[position_to_withhold] = random.choice(withhold_abc_valid_dict[position_to_withhold])
        shuffle(new_seq)

    return new_seq




####################################################################
# Generate the examples and save to files
####################################################################


# pairs is a list of pairs of lists
# fo is the name of an output fille
# This prints pairs to fo: one pair
#    per line, with a tab between
#    the first and second elements
#    of the pair, and with the sequences
#    space-delimited
def pairs_to_file(pairs, fo):
    fo = open(fo, "w")
    fo.write("input_seq\ttarget_seq\n")
    for pair in pairs:
        fo.write(" ".join([str(x) for x in pair[0]]) + "\t" + " ".join([str(x) for x in pair[1]]) + "\n")
    fo.close()



# We generate the train, validation, and test examples all at once like
# this so that there won't be any differences in length distribution
# across the three sets
iid_examples, seen_examples = generate_examples(args.min_seq_length, args.max_seq_length, args.n_train+args.n_valid+args.n_test, number_ood=0, dict_examples=seen_examples)
shuffle(iid_examples)
train_set = iid_examples[:args.n_train]
valid_set = iid_examples[args.n_train:args.n_train + args.n_valid]
test_set = iid_examples[args.n_train + args.n_valid:]

# Save the sequences to files
if args.n_train > 0:
    pairs_to_file(train_set, args.data_dir + args.prefix + ".train")
if args.n_valid > 0: 
    pairs_to_file(valid_set, args.data_dir + args.prefix + ".valid")
if args.n_test > 0:
    pairs_to_file(test_set, args.data_dir + args.prefix + ".test")


# Create generalization sets
if args.n_gen > 0:
    #for number_ood in range(1,args.max_seq_length-1):
    for number_ood in range(1,5):

        if args.withheld_ltr != "" and args.withheld_rtl != "":
            ood_examples, seen_examples = generate_examples(args.min_seq_length, args.max_seq_length, args.n_gen, doubly_ood=True, number_ood=number_ood, dict_examples=seen_examples)
        else:
            ood_examples, seen_examples = generate_examples(args.min_seq_length, args.max_seq_length, args.n_gen, doubly_ood=False, number_ood=number_ood, dict_examples=seen_examples)
        gen_set = ood_examples
        
        pairs_to_file(gen_set, args.data_dir + args.prefix + ".gen" + str(number_ood))

    for number_ood in range(1,3):

        if args.withheld_ltr != "" and args.withheld_rtl != "":
            ood_examples, seen_examples = generate_examples(args.min_seq_length, args.max_seq_length, args.n_gen, doubly_ood=True, number_ood=number_ood, gen_valid=True, dict_examples=seen_examples)
        else:
            ood_examples, seen_examples = generate_examples(args.min_seq_length, args.max_seq_length, args.n_gen, doubly_ood=False, number_ood=number_ood, gen_valid=True, dict_examples=seen_examples)
        gen_set = ood_examples
        
        pairs_to_file(gen_set, args.data_dir + args.prefix + ".gen" + str(number_ood) + "_valid")


with open(args.data_dir + args.prefix + ".dataset_creation_args.json", 'w') as fo:
    args.current_time = str(datetime.now())
    json.dump(vars(args), fo)

