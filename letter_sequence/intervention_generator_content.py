import numpy as np
import random
from random import shuffle

from tree_role_functions import *

import json
import argparse


from datetime import datetime


####################################################################
# Dataset creation arguments
####################################################################



parser = argparse.ArgumentParser()
parser.add_argument("--n", help="number of interventions to generate", type=int, default=0)
parser.add_argument("--max_seq_length", help="maximum sequence length", type=int, default=6)
parser.add_argument("--min_seq_length", help="minimum sequence length", type=int, default=1)
parser.add_argument("--suffix", help="suffix of file to save the sequences to", type=str, default=None)
parser.add_argument("--role_scheme", help="task", type=str, default=None)
parser.add_argument("--random_seed", help="random seed", type=int, default=None)
parser.add_argument("--data_dir", help="directory for saving data", type=str, default="data/")
parser.add_argument("--same_length", help="for BOW or Tree interventions, whether all sequences should be the same length (for bidirectional, they have to be; for LTR and RTL, they have to not be; so this argument is not used in those cases). If false, they must be different lengths.", action='store_true')
parser.add_argument("--withheld_prev_list", help="list of prefixes of previously-generated data that should be withheld", type=str, default=None)
args = parser.parse_args()

if args.random_seed is None:
    args.random_seed = random.randint(0,1000)

random.seed(args.random_seed)
np.random.seed(args.random_seed)


alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"



####################################################################
# Example generation
####################################################################

# Creates a list of num_examples_needed examples
# Each example consists of a sequence of letters of
# length seq_length, where each letter is randomly
# drawn from A to Z
# All examples must be unique
# The argument repeats_allowed governs whether
# letters can be repeated within a sequence
def generate_examples(min_seq_length, max_seq_length, num_examples_needed, repeats_allowed=True, dict_examples={}):

    list_examples = []

    num_examples = 0
    while num_examples < num_examples_needed:
        seq_length = min_seq_length + np.random.randint(max_seq_length - min_seq_length + 1)
        seq = list(np.random.randint(26,size=seq_length))
        seq = tuple([alphabet[x] for x in seq])
        if seq not in dict_examples:
            valid = False
            if repeats_allowed:
                valid = True
            elif len(list(set(seq))) == len(seq):
                valid = True

            if valid:
                list_examples.append(seq) 
                dict_examples[seq] = 1
                num_examples += 1

    return list_examples



####################################################################
# Functions for creating interventions
####################################################################

alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# Left-to-right interventions. Must involve 2 different sequence lengths
def ltr_intervention_from_example(example):
    example = list(example)
    seq_length = len(example)
    index = random.choice(list(range(len(example))))

    replacement_found = False
    while not replacement_found:
        replacement = random.choice(list(alphabet))
        if replacement != example[index]:
            replacement_found = True

    seq2 = example[:]
    seq2[index] = replacement

    role = "0_LTR" + str(index)
    change_string = role + "&" + example[index] + "->" + role + "&" + seq2[index]

    return [example, change_string, seq2]


# Right-to-left interventions. Must involve 2 different sequence lengths
def rtl_intervention_from_example(example):
    example = list(example)
    seq_length = len(example)
    index = random.choice(list(range(len(example))))
    index_rev = -1*(index+1)

    replacement_found = False
    while not replacement_found:
        replacement = random.choice(list(alphabet))
        if replacement != example[index_rev]:
            replacement_found = True

    seq2 = example[:]
    seq2[index_rev] = replacement


    role = "0_RTL" + str(index)
    change_string = role + "&" + example[index_rev] + "->" + role + "&" + seq2[index_rev]

    return [example, change_string, seq2]




# Bidirectional interventions. Must involve a uniform sequence length
def bidirectional_intervention_from_example(example):
    example = list(example)
    seq_length = len(example)
    index = random.choice(list(range(len(example))))

    replacement_found = False
    while not replacement_found:
        replacement = random.choice(list(alphabet))
        if replacement != example[index]:
            replacement_found = True

    seq2 = example[:]
    seq2[index] = replacement

    rtl_index = seq_length - 1 - index
    role = "0_(" + str(index) + ", " + str(rtl_index) + ")"
    change_string = role + "&" + example[index] + "->" + role + "&" + seq2[index]

    return [example, change_string, seq2]



def letters_before(letter):
    ind_letter = list(alphabet).index(letter)
    prev_letters = list(alphabet)[:ind_letter]

    return prev_letters

def letters_after(letter):
    ind_letter = list(alphabet).index(letter)
    post_letters = list(alphabet)[ind_letter+1:]

    return post_letters

# ABC order interventions. All elements in each sequence must be unique within that sequence.
# The positions of the swapped-out digits must be different in all 4 sequences.
def abc_intervention_from_example(example):
    example = list(example)
    seq_length = len(example)

    sorted_example = sorted(example)

    found = False
    attempts = 0
    while not found:
        attempts += 1
        if attempts > 1000:
            return None
        
        index_to_replace = random.choice(list(range(len(sorted_example))))
        elt_to_replace = sorted_example[index_to_replace]

        if index_to_replace == 0:
            after_preceding_list = list(alphabet)
        else:
            preceding_elt = sorted_example[index_to_replace-1]
            after_preceding_list = letters_after(preceding_elt)

        if index_to_replace == len(sorted_example) - 1:
            before_following_list = list(alphabet)
        else:
            following_elt = sorted_example[index_to_replace+1]
            before_following_list = letters_before(following_elt)

        allowed_replacements = []
        for elt in after_preceding_list:
            if elt != elt_to_replace and elt in before_following_list:
                allowed_replacements.append(elt)


        if len(allowed_replacements) == 0:
            continue
        else:
            replacement = random.choice(allowed_replacements)


        seq2 = sorted_example[:]
        seq2[index_to_replace] = replacement

        random.shuffle(seq2)
        seq2_suffled_satisfactorily = False

        while not seq2_suffled_satisfactorily:
            random.shuffle(seq2)

            overlap = 0
            for elt1, elt2 in zip(example, seq2):
                if elt1 == elt2:
                    overlap += 1
            if overlap == 0:
                seq2_suffled_satisfactorily = True

        found = True


    role = "0_" + str(index_to_replace)
    change_string = role + "&" + sorted_example[index_to_replace] + "->" + role + "&" + replacement

    return [example, change_string, seq2]




# Bag-of-words interventions. All elements in each sequence must be unique within that sequence.
# The positions of the swapped-out digits must be different in all 4 sequences.
# It cannot be a valid ABC intervention.
def bow_intervention_from_example(example):
    example = list(example)
    seq_length = len(example)

    # Choose a single token to replace the token that the 2 sequences share.
    # This token must not be in either sequence.
    replacement_found = False
    attempts = 0
    while not replacement_found:
        attempts += 1
        if attempts > 1000:
            return None

        replacement = random.choice(list(alphabet))
        if replacement not in example:

            # Ensure it's not a valid ABC analogy
            count_diffs = 0
            sorted_seq1 = sorted(example)
            temp_seq2 = example[:]
            temp_seq2[0] = replacement
            sorted_seq2 = sorted(temp_seq2)
            for elt1, elt2 in zip(sorted_seq1, sorted_seq2):
                if elt1 != elt2:
                    count_diffs += 1

            if count_diffs > 1:
                replacement_found = True

    original = example[0]
    seq2 = example[:]
    seq2[0] = replacement


    random.shuffle(example)

    seq2_shuffled_satisfactorily = False
    while not seq2_shuffled_satisfactorily:
        random.shuffle(seq2)

        overlap = 0
        for elt1, elt2 in zip(example, seq2):
            if elt1 == elt2:
                overlap += 1

        if overlap == 0:
            seq2_shuffled_satisfactorily = True
    
    role = "0_0"
    change_string = role + "&" + original + "->" + role + "&" + replacement

    return [example, change_string, seq2]


# Tree interventions. The swapped digits must have the same tree role but
# differ in their left-to-right role and right-to-left role
seq2treeroles = create_tree_roles()
def tree_intervention_from_example(example):
    example = list(example)
    _, example_roles = seq2treeroles(example, None, None)
    seq_length = len(example)

    diff_seq_found = False
    attempts = 0
    while not diff_seq_found:
        attempts += 1
        if attempts >= 1000:
            return None


        replace_role = random.choice(example_roles)

        # Choose a single new letter to swap in
        replacement_found = False
        while not replacement_found:
            replacement = random.choice(list(alphabet))
            if replacement != example[example_roles.index(replace_role)]:
                replacement_found = True

            seq2 = example[:]
            seq2[example_roles.index(replace_role)] = replacement

            _, seq2_roles = seq2treeroles(seq2, None, None)

            if seq2_roles == example_roles:
                diff_seq_found = True

    role = "0_" + seq2_roles[example_roles.index(replace_role)]
    change_string = role + "&" + example[example_roles.index(replace_role)] + "->" + role + "&" + seq2[example_roles.index(replace_role)]

    return [example, change_string, seq2]









####################################################################
# Generate the interventions
####################################################################

seen_examples = {}
if args.withheld_prev_list is not None:

    for withheld_prev in args.withheld_prev_list.split(","):

        for suffix in [".train", ".valid", ".test"]:

            fi = open(args.data_dir + withheld_prev + suffix, "r")

            first = True
            for line in fi:
                if first:
                    first = False
                    continue
                else:
                    seq = tuple(line.strip().split("\t")[0].split())
                    seen_examples[seq] = 1

            fi.close()


interventions = []

if args.role_scheme == "ltr":
    seq1s = generate_examples(args.min_seq_length, args.max_seq_length, args.n, dict_examples=seen_examples)
    for seq1 in seq1s:
        interventions.append(ltr_intervention_from_example(seq1))
elif args.role_scheme == "rtl":
    seq1s = generate_examples(args.min_seq_length, args.max_seq_length, args.n, dict_examples=seen_examples)
    for seq1 in seq1s:
        interventions.append(rtl_intervention_from_example(seq1))
elif args.role_scheme == "bi":
    seq1s = generate_examples(args.min_seq_length, args.max_seq_length, args.n, dict_examples=seen_examples)
    for seq1 in seq1s:
        interventions.append(bidirectional_intervention_from_example(seq1))
elif args.role_scheme == "bow":
    seq1s = generate_examples(args.min_seq_length, args.max_seq_length, 100*args.n, repeats_allowed=False, dict_examples=seen_examples)
    for seq1 in seq1s:
        new_intervention = bow_intervention_from_example(seq1)
        if new_intervention is not None:
            interventions.append(new_intervention)
            if len(interventions) == args.n:
                break
elif args.role_scheme == "tree":
    seq1s = generate_examples(args.min_seq_length, args.max_seq_length, 100*args.n, dict_examples=seen_examples)
    for seq1 in seq1s:
        new_intervention = tree_intervention_from_example(seq1)
        if new_intervention is not None:
            interventions.append(new_intervention)
            if len(interventions) == args.n:
                break
elif args.role_scheme == "abc":
    seq1s = generate_examples(args.min_seq_length, args.max_seq_length, 100*args.n, repeats_allowed=False, dict_examples=seen_examples)
    for seq1 in seq1s:
        new_intervention = abc_intervention_from_example(seq1)
        if new_intervention is not None:
            interventions.append(new_intervention)
            if len(interventions) == args.n:
                break
else:
    # Not implemented for other role schemes
    pass



####################################################################
# Save the interventions to a file
####################################################################

def trios_to_file(trios, fo):
    fo = open(fo, "w")
    fo.write("seq1\tpairs\tseq2\n")
    for trio in trios:
        fo.write("\t".join([" ".join(trio[0]), trio[1], " ".join(trio[2])]) + "\n")


random.shuffle(interventions)
trios_to_file(interventions, args.data_dir + "interventions." + args.suffix)

with open(args.data_dir + "interventions." + args.suffix + "_creation_args.json", 'w') as fo:
    json.dump(vars(args), fo)


