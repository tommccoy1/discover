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
parser.add_argument("--n", help="number of analogies to generate", type=int, default=0)
parser.add_argument("--max_seq_length", help="maximum sequence length", type=int, default=6)
parser.add_argument("--min_seq_length", help="minimum sequence length", type=int, default=1)
parser.add_argument("--suffix", help="suffix of file to save the sequences to", type=str, default="content")
parser.add_argument("--role_scheme", help="task", type=str, default=None)
parser.add_argument("--random_seed", help="random seed", type=int, default=None)
parser.add_argument("--data_dir", help="directory for saving data", type=str, default="data/")
parser.add_argument("--same_length", help="for BOW or Tree analogies, whether all sequences should be the same length (for bidirectional, they have to be; for LTR and RTL, they have to not be; so this argument is not used in those cases). If false, they must be different lengths.", action='store_true')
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
# Functions for creating analogies
####################################################################

alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# Left-to-right analogies. Must involve 2 different sequence lengths
def ltr_analogy_from_example(example, dict_examples={}):
    seq1 = list(example)
    seq_length = len(seq1)

    three_new_found = False
    while not three_new_found:

        diff_seq_found = False
        while not diff_seq_found:
            new_length = random.choice(list(range(args.min_seq_length, args.max_seq_length)))
            seq3 = list(np.random.randint(26,size=new_length))
            seq3 = [alphabet[x] for x in seq3]

            index = random.choice(list(range(len(seq1))))

            if new_length != seq_length and index < len(seq3):
                seq3[index] = seq1[index]
                diff_seq_found = True

        replacement_found = False
        while not replacement_found:
            replacement = random.choice(list(alphabet))
            if replacement != seq3[index]:
                replacement_found = True

        seq2 = seq1[:]
        seq2[index] = replacement

        seq4 = seq3[:]
        seq4[index] = replacement

        three_new_found = True
        for potential_seq in [seq2, seq3, seq4]:
            if tuple(potential_seq) in dict_examples:
                three_new_found = False

    return [[seq1, seq2, seq3, seq4], [index, index, index, index]]


# Right-to-left analogies. Must involve 2 different sequence lengths
def rtl_analogy_from_example(example, dict_examples={}):
    seq1 = list(example)
    seq_length = len(seq1)

    three_new_found = False
    while not three_new_found:

        diff_seq_found = False
        while not diff_seq_found:
            new_length = random.choice(list(range(args.min_seq_length, args.max_seq_length)))
            seq3 = list(np.random.randint(26,size=new_length))
            seq3 = [alphabet[x] for x in seq3]

            index = random.choice(list(range(len(seq1))))
            index_rev = -1*(index+1)

            if new_length != seq_length and index < len(seq3):
                seq3[index_rev] = seq1[index_rev]
                diff_seq_found = True

        replacement_found = False
        while not replacement_found:
            replacement = random.choice(list(alphabet))
            if replacement != seq3[index_rev]:
                replacement_found = True

        seq2 = seq1[:]
        seq2[index_rev] = replacement

        seq4 = seq3[:]
        seq4[index_rev] = replacement

        three_new_found = True
        for potential_seq in [seq2, seq3, seq4]:
            if tuple(potential_seq) in dict_examples:
                three_new_found = False


    return [[seq1, seq2, seq3, seq4], [len(seq1) + index_rev, len(seq1) + index_rev, len(seq3) + index_rev, len(seq3) + index_rev]]


# Bidirectional analogies. Must involve a uniform sequence length
def bidirectional_analogy_from_example(example, dict_examples={}):
    seq1 = list(example)
    seq_length = len(seq1)

    three_new_found = False
    while not three_new_found:

        diff_seq_found = False
        while not diff_seq_found:
            seq3 = list(np.random.randint(26,size=seq_length))
            seq3 = [alphabet[x] for x in seq3]

            index = random.choice(list(range(len(seq1))))
            seq3[index] = seq1[index]

            if seq3 != seq1:
                diff_seq_found = True

        replacement_found = False
        while not replacement_found:
            replacement = random.choice(list(alphabet))
            if replacement != seq3[index]:
                replacement_found = True

        seq2 = seq1[:]
        seq2[index] = replacement

        seq4 = seq3[:]
        seq4[index] = replacement

        three_new_found = True
        for potential_seq in [seq2, seq3, seq4]:
            if tuple(potential_seq) in dict_examples:
                three_new_found = False


    return [[seq1, seq2, seq3, seq4], [index, index, index, index]]



def letters_before(letter):
    ind_letter = list(alphabet).index(letter)
    prev_letters = list(alphabet)[:ind_letter]

    return prev_letters

def letters_after(letter):
    ind_letter = list(alphabet).index(letter)
    post_letters = list(alphabet)[ind_letter+1:]

    return post_letters

# ABC order analogies. All elements in each sequence must be unique within that sequence.
# The positions of the swapped-out digits must be different in all 4 sequences.
def abc_analogy_from_example(example, dict_examples={}):
    seq1 = list(example)
    seq_length = len(seq1)

    sorted_seq1 = sorted(seq1)

    three_new_found = False
    outer_attempts = 0
    while not three_new_found:

        outer_attempts += 1
        if outer_attempts > 1000:
            return None

        found = False
        attempts = 0
        while not found:
            attempts += 1
            if attempts > 1000:
                return None
            
            index_to_replace = random.choice(list(range(len(sorted_seq1))))
            elt_to_replace = sorted_seq1[index_to_replace]

            if index_to_replace == 0:
                after_preceding_list = list(alphabet)
            else:
                preceding_elt = sorted_seq1[index_to_replace-1]
                after_preceding_list = letters_after(preceding_elt)

            if index_to_replace == len(sorted_seq1) - 1:
                before_following_list = list(alphabet)
            else:
                following_elt = sorted_seq1[index_to_replace+1]
                before_following_list = letters_before(following_elt)

            allowed_replacements = []
            for elt in after_preceding_list:
                if elt != elt_to_replace and elt in before_following_list:
                    allowed_replacements.append(elt)


            if len(allowed_replacements) == 0:
                continue
            else:
                replacement = random.choice(allowed_replacements)


            preceding_original = letters_before(elt_to_replace)
            preceding_replacement = letters_before(replacement)

            following_original = letters_after(elt_to_replace)
            following_replacement = letters_after(replacement)

            preceding_options = []
            for elt in preceding_original:
                if elt in preceding_replacement and elt not in sorted_seq1:
                    preceding_options.append(elt)

            following_options = []
            for elt in following_original:
                if elt in following_replacement and elt not in sorted_seq1:
                    following_options.append(elt)

            if len(preceding_options) < index_to_replace:
                continue
            if len(following_options) < len(sorted_seq1) - index_to_replace - 1:
                continue

            random.shuffle(preceding_options)
            random.shuffle(following_options)

            prefix = preceding_options[:index_to_replace]
            suffix = following_options[:len(sorted_seq1) - index_to_replace - 1]

            seq2 = sorted_seq1[:]
            seq2[index_to_replace] = replacement
            seq3 = prefix + [elt_to_replace] + suffix
            seq4 = prefix + [replacement] + suffix


            random.shuffle(seq2)
            seq2_suffled_satisfactorily = False

            while not seq2_suffled_satisfactorily:
                random.shuffle(seq2)

                overlap = 0
                for elt1, elt2 in zip(seq1, seq2):
                    if elt1 == elt2:
                        overlap += 1
                if overlap == 0:
                    seq2_suffled_satisfactorily = True

            random.shuffle(seq3)
            random.shuffle(seq4)

            seq4_shuffled_satisfactorily = False
            while not seq4_shuffled_satisfactorily:
                random.shuffle(seq4)

                overlap = 0
                for elt1, elt2 in zip(seq1, seq4):
                    if elt1 == elt2:
                        overlap += 1

                for elt1, elt2 in zip(seq3, seq4):
                    if elt1 == elt2:
                        overlap += 1

                for elt1, elt2 in zip(seq2, seq4):
                    if elt1 == elt2:
                        overlap += 1

                if overlap == 0:
                    seq4_shuffled_satisfactorily = True

            found = True

            for index, elt in enumerate(seq1):
                if elt not in seq2:
                    ind1 = index

            for index, elt in enumerate(seq2):
                if elt not in seq1:
                    ind2 = index

            for index, elt in enumerate(seq3):
                if elt not in seq4:
                    ind3 = index

            for index, elt in enumerate(seq4):
                if elt not in seq3:
                    ind4 = index


        three_new_found = True
        for potential_seq in [seq2, seq3, seq4]:
            if tuple(potential_seq) in dict_examples:
                three_new_found = False


    return [[seq1, seq2, seq3, seq4], [ind1, ind2, ind3, ind4]]




# Bag-of-words analogies. All elements in each sequence must be unique within that sequence.
# The positions of the swapped-out digits must be different in all 4 sequences.
# It cannot be a valid ABC analogy.
def bow_analogy_from_example(example, dict_examples={}):
    seq1 = list(example)
    seq_length = len(seq1)

    three_new_found = False
    outer_attempts = 0
    while not three_new_found:

        outer_attempts += 1
        if outer_attempts > 1000:
            return None

        diff_seq_found = False
        attempts = 0
        while not diff_seq_found:
            attempts += 1
            if attempts > 1000:
                return None
            
            if args.same_length:
                new_length = seq_length
            else:
                new_length = random.choice(list(range(args.min_seq_length, args.max_seq_length)))
                if new_length == seq_length:
                    continue

            seq3 = list(np.random.randint(26,size=seq_length))
            seq3 = [alphabet[x] for x in seq3]

            if seq3 != seq1 and seq1[0] not in seq3 and len(list(set(seq1 + seq3))) == len(seq1 + seq3):
                seq3[0] = seq1[0]
                diff_seq_found = True

        # Choose a single token to replace the token that the 2 sequences share.
        # This token must not be in either sequence.
        replacement_found = False
        attempts = 0
        while not replacement_found:
            attempts += 1
            if attempts > 1000:
                return None

            replacement = random.choice(list(alphabet))
            if replacement != seq3[0] and replacement not in seq1 and replacement not in seq3:

                # Ensure it's not a valid ABC analogy
                count_diffs = 0
                sorted_seq1 = sorted(seq1)
                temp_seq2 = seq1[:]
                temp_seq2[0] = replacement
                sorted_seq2 = sorted(temp_seq2)
                for elt1, elt2 in zip(sorted_seq1, sorted_seq2):
                    if elt1 != elt2:
                        count_diffs += 1

                if count_diffs > 1:
                    replacement_found = True

        seq2 = seq1[:]
        seq2[0] = replacement

        seq4 = seq3[:]
        seq4[0] = replacement

        random.shuffle(seq1)

        seq3_suffled_satisfactorily = False
        while not seq3_suffled_satisfactorily:
            random.shuffle(seq3)

            overlap = 0
            for elt1, elt2 in zip(seq1, seq3):
                if elt1 == elt2:
                    overlap += 1
            if overlap == 0:
                seq3_suffled_satisfactorily = True

        seq2_shuffled_satisfactorily = False
        while not seq2_shuffled_satisfactorily:
            random.shuffle(seq2)

            overlap = 0
            for elt1, elt2 in zip(seq1, seq2):
                if elt1 == elt2:
                    overlap += 1

            for elt1, elt2 in zip(seq3, seq2):
                if elt1 == elt2:
                    overlap += 1

            if overlap == 0:
                seq2_shuffled_satisfactorily = True

        seq4_shuffled_satisfactorily = False
        while not seq4_shuffled_satisfactorily:
            random.shuffle(seq4)

            overlap = 0
            for elt1, elt2 in zip(seq1, seq4):
                if elt1 == elt2:
                    overlap += 1

            for elt1, elt2 in zip(seq3, seq4):
                if elt1 == elt2:
                    overlap += 1

            for elt1, elt2 in zip(seq2, seq4):
                if elt1 == elt2:
                    overlap += 1

            if overlap == 0:
                seq4_shuffled_satisfactorily = True


        for index, elt in enumerate(seq1):
            if elt not in seq2:
                ind1 = index

        for index, elt in enumerate(seq2):
            if elt not in seq1:
                ind2 = index

        for index, elt in enumerate(seq3):
            if elt not in seq4:
                ind3 = index

        for index, elt in enumerate(seq4):
            if elt not in seq3:
                ind4 = index

        three_new_found = True
        for potential_seq in [seq2, seq3, seq4]:
            if tuple(potential_seq) in dict_examples:
                three_new_found = False


    return [[seq1, seq2, seq3, seq4], [ind1, ind2, ind3, ind4]]








# Helper function for parsing a sequence of letters
def parse_letters_helper(letter_seq, tree_so_far, max_based=False, merge_left=False):
    if len(letter_seq) == 1:
        return tree_so_far + [[[0]]]

    else:
        # We exclude the leftmost value if merging left,
        # or the rightmost if merging right
        if merge_left:
            letter_seq_for_index = letter_seq[1:]
        else:
            letter_seq_for_index = letter_seq[:-1]

        # Find the max/min value
        if max_based:
            max_or_min = max(letter_seq_for_index)
        else:
            max_or_min = min(letter_seq_for_index)

        index_of_max_or_min = letter_seq_for_index.index(max_or_min)
        if merge_left:
            # Add 1 to the index, since we removed the first letter above
            index_of_max_or_min += 1

        start_vec = range(len(letter_seq))
        if merge_left:
            new_vec = list(start_vec[:index_of_max_or_min - 1]) + list([[index_of_max_or_min - 1, index_of_max_or_min]]) + list(start_vec[index_of_max_or_min + 1:])
        else:
            new_vec = list(start_vec[:index_of_max_or_min]) + list([[index_of_max_or_min, index_of_max_or_min + 1]]) + list(start_vec[index_of_max_or_min + 2:])

        return  parse_letters_helper(letter_seq[:index_of_max_or_min] + letter_seq[index_of_max_or_min + 1:], tree_so_far + [new_vec], max_based=max_based, merge_left=merge_left)


# At each step, cluster the alphabetically first letter
# with the letter after it, and replace the pair
# with the second letter. Iterate until there's just
# one letter left.
def parse_letters(letter_seq, max_based=False, merge_left=False):
    tree_so_far = [range(len(letter_seq))]

    if len(letter_seq) == 1:
        return [[[0]]]

    start_seq = parse_letters_helper(letter_seq, tree_so_far, max_based=max_based, merge_left=merge_left)

    new_seq = []
    for elt in start_seq:
        new_elt = []
        for inner_elt in elt:
            if isinstance(inner_elt, int):
                new_elt.append([inner_elt])
            else:
                new_elt.append(inner_elt)
        new_seq.append(new_elt)

    return new_seq


# Given a tree, return the sequence of 
# roles such as LRLL or RRRLRR or R
def tree_to_lr_roles(tree):
    if tree == [[[0]]]: 
        return ["L"]

    current_list = ["L", "R"]
    this_list = tree[:-2][::-1]

    for item in this_list:
        next_list = []
        for index, elt in enumerate(item):
            if len(elt) == 1:
                next_list.append(current_list[index])
            else:
                next_list.append(current_list[index] + "L")
                next_list.append(current_list[index] + "R")
            
        current_list = next_list
                
    return current_list


# Tree position roles: Each filler's role is its
# position in a parse tree defined by the letter-parsing
# algorithm defined above
def create_tree_roles(max_based=False, merge_left=False):
    
    # Given a tree, assign tree roles to it
    def get_tree_roles(tree):

        if tree == [[[0]]]:
            return ["L"]

        current_list = ["L", "R"]
        this_list = tree[:-2][::-1]

        for item in this_list:
            next_list = []
            for index, elt in enumerate(item):
                if len(elt) == 1:
                    next_list.append(current_list[index])
                else:
                    next_list.append(current_list[index] + "L")
                    next_list.append(current_list[index] + "R")

            current_list = next_list

        final_list = []
        for elt in current_list:
            final_list.append(elt)

        return final_list

    # Given a sequence, parse it and assign tree roles
    def tree_roles(seq, batch, index_in_batch):
        # The role wrapper has already converted the
        # indices to their tokens
        tree = parse_letters(seq, max_based=max_based, merge_left=merge_left)

        roles = get_tree_roles(tree)

        return seq, roles

    return tree_roles







# Tree analogies. The swapped digits must have the same tree role but
# differ in their left-to-right role and right-to-left role
seq2treeroles = create_tree_roles()
def tree_analogy_from_example(example, dict_examples={}):
    seq1 = list(example)
    _, seq1_roles = seq2treeroles(seq1, None, None)
    seq_length = len(seq1)

    three_new_found = False
    outer_attempts = 0
    while not three_new_found:

        outer_attempts += 1
        if outer_attempts > 1000:
            return None

        diff_seq_found = False
        attempts = 0
        while not diff_seq_found:
            attempts += 1
            if attempts >= 1000:
                return None

            if args.same_length:
                new_length = seq_length
            else:
                new_length = random.choice(list(range(args.min_seq_length, args.max_seq_length)))

            seq3 = list(np.random.randint(26,size=seq_length))
            seq3 = [alphabet[x] for x in seq3]

            if new_length != seq_length or args.same_length:
                _, seq3_roles = seq2treeroles(seq3, None, None)

                # Find the roles they have in common
                overlap_roles = []
                for role in seq1_roles:
                    if role in seq3_roles:
                        if seq1_roles.index(role) != seq3_roles.index(role) and len(seq1_roles) - seq1_roles.index(role) != len(seq3_roles) - seq3_roles.index(role):
                            overlap_roles.append(role)


                if overlap_roles == []:
                    continue

                replace_role = random.choice(overlap_roles)

                ind_seq1 = seq1_roles.index(replace_role)
                ind_seq3 = seq3_roles.index(replace_role)

                seq3[ind_seq3] = seq1[ind_seq1]

                seq3_roles_prev = seq3_roles[:]
                _, seq3_roles = seq2treeroles(seq3, None, None)

                if seq3_roles != seq3_roles_prev:
                    continue

                # Choose a single new letter to swap in
                replacement_found = False
                while not replacement_found:
                    replacement = random.choice(list(alphabet))
                    if replacement != seq3[ind_seq3]:
                        replacement_found = True

                seq2 = seq1[:]
                seq2[ind_seq1] = replacement

                seq4 = seq3[:]
                seq4[ind_seq3] = replacement

                _, seq2_roles = seq2treeroles(seq2, None, None)
                _, seq4_roles = seq2treeroles(seq4, None, None)

                if seq2_roles == seq1_roles and seq4_roles == seq3_roles:
                    diff_seq_found = True

        three_new_found = True
        for potential_seq in [seq2, seq3, seq4]:
            if tuple(potential_seq) in dict_examples:
                three_new_found = False


    return [[seq1, seq2, seq3, seq4], [ind_seq1, ind_seq1, ind_seq3, ind_seq3]]








####################################################################
# Generate the analogies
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



analogies = []

if args.role_scheme == "ltr":
    seq1s = generate_examples(args.min_seq_length, args.max_seq_length, args.n, dict_examples=seen_examples)
    for seq1 in seq1s:
        analogies.append(ltr_analogy_from_example(seq1, dict_examples=seen_examples))
elif args.role_scheme == "rtl":
    seq1s = generate_examples(args.min_seq_length, args.max_seq_length, args.n, dict_examples=seen_examples)
    for seq1 in seq1s:
        analogies.append(rtl_analogy_from_example(seq1, dict_examples=seen_examples))
elif args.role_scheme == "bi":
    seq1s = generate_examples(args.min_seq_length, args.max_seq_length, args.n, dict_examples=seen_examples)
    for seq1 in seq1s:
        analogies.append(bidirectional_analogy_from_example(seq1, dict_examples=seen_examples))
elif args.role_scheme == "bow":
    seq1s = generate_examples(args.min_seq_length, args.max_seq_length, 100*args.n, repeats_allowed=False, dict_examples=seen_examples)
    for seq1 in seq1s:
        new_analogy = bow_analogy_from_example(seq1, dict_examples=seen_examples)
        if new_analogy is not None:
            analogies.append(new_analogy)
            if len(analogies) == args.n:
                break
elif args.role_scheme == "tree":
    seq1s = generate_examples(args.min_seq_length, args.max_seq_length, 100*args.n, dict_examples=seen_examples)
    for seq1 in seq1s:
        new_analogy = tree_analogy_from_example(seq1, dict_examples=seen_examples)
        if new_analogy is not None:
            analogies.append(new_analogy)
            if len(analogies) == args.n:
                break
elif args.role_scheme == "abc":
    seq1s = generate_examples(args.min_seq_length, args.max_seq_length, 100*args.n, repeats_allowed=False, dict_examples=seen_examples)
    for seq1 in seq1s:
        new_analogy = abc_analogy_from_example(seq1, dict_examples=seen_examples)
        if new_analogy is not None:
            analogies.append(new_analogy)
            if len(analogies) == args.n:
                break
else:
    # Not implemented for other role schemes
    pass



####################################################################
# Save the analogies to a file
####################################################################

def quartets_to_file(quartets, fo):
    fo = open(fo, "w")
    fo.write("seq0\tseq1\tseq2\tseq3\tindices\n")
    for quartet in quartets:
        fo.write("\t".join([" ".join([str(x) for x in quartet[0][index]]) for index in range(4)]) + "\t" + " ".join([str(y) for y in quartet[1]]) + "\n")


random.shuffle(analogies)
quartets_to_file(analogies, args.data_dir + "analogies." + args.suffix)

with open(args.data_dir + "analogies." + args.suffix + "_creation_args.json", 'w') as fo:
    json.dump(vars(args), fo)


