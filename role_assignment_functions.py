
import config

import math
import json

from collections import defaultdict

from token_dictionary import *
from dep_parse import *

import logging

####################################################################
# Overall role assignment pipeline
####################################################################

class RoleAssigner:

    def __init__(self, role_scheme, uniform_seq_length=None, memoize=True, src_idx2token=None, src_token2idx=None, pad_src_left=None, filler_indices=False, tokenizer=None, prefix_length=24, suffix_length=None):
        
        # For memoization
        self.seqdict = {}

        self.filler_token2idx, self.filler_idx2token, self.filler_vocab_size = init_dictionary()
        self.role_token2idx, self.role_idx2token, self.role_vocab_size = init_dictionary()

        self.uniform_seq_length = uniform_seq_length
        self.memoize = memoize
        self.src_idx2token = src_idx2token
        self.src_token2idx = src_token2idx
        self.pad_src_left = pad_src_left
        self.filler_indices = filler_indices

        # A list of role assignment functions
        # In most cases this list will just have one element
        # The option for having multiple is so that
        # we can sum together multiple role schemes
        self.seq2roles_list = create_role_function(role_scheme, idx2token=self.src_idx2token, token2idx=self.src_token2idx, tokenizer=tokenizer, prefix_length=prefix_length, suffix_length=None)

    # Update the dictionary of fillers based on a sequence of fillers
    def update_fillers(self, filler_seq):
        for filler in filler_seq:
            if filler not in self.filler_token2idx:
                self.filler_token2idx[filler] = self.filler_vocab_size
                self.filler_idx2token[self.filler_vocab_size] = filler
                self.filler_vocab_size += 1

    # Update the dictionary of roles based on a sequence of roles
    def update_roles(self, role_seq):
        for role in role_seq:
            if role not in self.role_token2idx:
                self.role_token2idx[role] = self.role_vocab_size
                self.role_idx2token[self.role_vocab_size] = role
                self.role_vocab_size += 1
   
    # Given a dataset, update the filler and role dictionaries
    # to include all fillers and roles present in the dataset
    def update_for_dataset(self, dataset):

        dataset.reset()

        original_no_encode = dataset.no_encode
        dataset.no_encode = True

        for index, batch in enumerate(dataset):
            
            if batch is None:
                # done with dataset
                break

            _, _ = self.assign_roles_batch(batch, update_dicts=True)

        dataset.length = index

        # Standardize the dictionaries so that, upon reloading, 
        # they have the same mappings
        self.filler_token2idx, self.filler_idx2token = standardize_dictionary(self.filler_token2idx)
        self.role_token2idx, self.role_idx2token = standardize_dictionary(self.role_token2idx)

        dataset.reset()
        dataset.no_encode = original_no_encode



    # Given a dataset, update the filler and role dictionaries
    # to include all fillers and roles present in the dataset
    def update_for_ensemble_dataset(self, dataset):


        original_no_encode = dataset.no_encode
        dataset.no_encode = True

        dataset.reset()


        for index, batch_list in enumerate(dataset):

            if batch_list is None:
                # done with dataset
                break

            for batch in batch_list:
                _, _ = self.assign_roles_batch(batch, update_dicts=True)

        dataset.length = index
        # Standardize the dictionaries so that, upon reloading, 
        # they have the same mappings
        self.filler_token2idx, self.filler_idx2token = standardize_dictionary(self.filler_token2idx)
        self.role_token2idx, self.role_idx2token = standardize_dictionary(self.role_token2idx)

        dataset.no_encode = original_no_encode
        dataset.reset()


    def update_from_files(self, filler_role_save_prefix):
        with open(filler_role_save_prefix + ".filler_token2idx.json") as json_file:
            self.filler_token2idx = json.load(json_file)
        with open(filler_role_save_prefix + ".filler_idx2token.json") as json_file:
            self.filler_idx2token = json.load(json_file)
        with open(filler_role_save_prefix + ".role_token2idx.json") as json_file:
            self.role_token2idx = json.load(json_file)
        with open(filler_role_save_prefix + ".role_idx2token.json") as json_file:
            self.role_idx2token = json.load(json_file)

        fi_filler_vocab = open(filler_role_save_prefix + ".filler_vocab_size.txt")
        self.filler_vocab_size = int(fi_filler_vocab.readline().strip())
        fi_filler_vocab.close()

        fi_role_vocab = open(filler_role_save_prefix + ".role_vocab_size.txt")
        self.role_vocab_size = int(fi_role_vocab.readline().strip())
        fi_role_vocab.close()


    def save_to_files(self, filler_role_save_prefix):
        with open(filler_role_save_prefix + ".filler_token2idx.json", "w") as json_file:
            json.dump(self.filler_token2idx, json_file)
        with open(filler_role_save_prefix + ".filler_idx2token.json", "w") as json_file:
            json.dump(self.filler_idx2token, json_file)
        with open(filler_role_save_prefix + ".role_token2idx.json", "w") as json_file:
            json.dump(self.role_token2idx, json_file)
        with open(filler_role_save_prefix + ".role_idx2token.json", "w") as json_file:
            json.dump(self.role_idx2token, json_file)

        fo_filler_vocab = open(filler_role_save_prefix + ".filler_vocab_size.txt", "w")
        fo_filler_vocab.write(str(self.filler_vocab_size) + "\n")
        fo_filler_vocab.close()

        fo_role_vocab = open(filler_role_save_prefix + ".role_vocab_size.txt", "w")
        fo_role_vocab.write(str(self.role_vocab_size) + "\n")
        fo_role_vocab.close()


    # Assign roles to a single sequence, with a single
    # role assignment function
    def assign_roles(self, seq, batch, index_in_batch, seq2roles):
        if self.memoize:
            if tuple(seq) in self.seqdict:
                return self.seqdict[tuple(seq)]
            else:
                fillers, roles = seq2roles(seq, batch, index_in_batch)
                self.seqdict[tuple(seq)] = (fillers, roles)

                return (fillers, roles)

        else:
            fillers, roles = seq2roles(seq, batch, index_in_batch)
            return (fillers, roles)

    # 1. Assigns roles
    # 2. Converts roles to indices
    # 3. Pads the batch
    def assign_roles_batch(self, batch, update_dicts=False):

        input_seqs = batch["input_seq"]
        input_lengths = batch["input_lengths"]

        # A list of lists of roles
        # There is one list of roles for each role scheme
        # being used (in most cases, just one role scheme)
        all_padded_roles = []

        # Loop over all role assignment functions
        for index, seq2roles in enumerate(self.seq2roles_list):
            
            # For differentiating roles from
            # different role schemes that are
            # being summed
            role_prefix = str(index) + "_"

            unpadded_filler_list = []
            unpadded_role_list = []

            # Loop over all input sequences and their lengths
            for index_in_batch, (seq, length) in enumerate(zip(input_seqs, input_lengths)):
                if not self.filler_indices:
                    input_seq = [self.src_idx2token[x] for x in seq]
                else:
                    input_seq = seq[:]

                if self.pad_src_left:
                    unpadded_fillers, unpadded_roles = self.assign_roles(input_seq[-1*length:], batch, index_in_batch, seq2roles)
                else:
                    unpadded_fillers, unpadded_roles = self.assign_roles(input_seq[:length], batch, index_in_batch, seq2roles)


                # Add prefix specific to this role scheme
                unpadded_roles = [role_prefix + str(role) for role in unpadded_roles]

                if update_dicts:
                    # In the initial pass over a file, we need to
                    # update the dicts to include all the relevant
                    # fillers and roles
                    self.update_fillers(unpadded_fillers)
                    self.update_roles(unpadded_roles)

                # Convert fillers and roles to token ids
                unpadded_fillers = [self.filler_token2idx[filler] for filler in unpadded_fillers]
                unpadded_roles = [self.role_token2idx[role] for role in unpadded_roles]

                unpadded_filler_list.append(unpadded_fillers)
                unpadded_role_list.append(unpadded_roles)
        
            # Pad the fillers and the roles to the length of the
            # longest sequence in the batch
            filler_lengths = [len(filler_seq) for filler_seq in unpadded_filler_list]
            max_filler_length = max(filler_lengths)

            if self.uniform_seq_length is not None:
                max_filler_length = self.uniform_seq_length

            if self.pad_src_left:
                padded_fillers = [[config.PAD_TOKEN]*(max_filler_length-len(unpadded_fillers)) + unpadded_fillers for unpadded_fillers in unpadded_filler_list]
                padded_roles = [[config.PAD_TOKEN]*(max_filler_length-len(unpadded_roles)) + unpadded_roles for unpadded_roles in unpadded_role_list]
            else:
                padded_fillers = [unpadded_fillers + [config.PAD_TOKEN]*(max_filler_length-len(unpadded_fillers)) for unpadded_fillers in unpadded_filler_list]
                padded_roles = [unpadded_roles + [config.PAD_TOKEN]*(max_filler_length-len(unpadded_roles)) for unpadded_roles in unpadded_role_list]

            all_padded_roles.append(padded_roles)

        return padded_fillers, all_padded_roles











# The following 3 functions together cover the task of taking in a 
# role scheme name and returning a function that assigns roles to
# a sequence of fillers.
# We need the 3 functions to cover 2 special cases: "sum" role schmes
# and "combo" role schemes

# Splits into a set of role schemes being summed,
# and creates a role assignment function for each of them
def create_role_function(role_scheme, idx2token=None, token2idx=None, tokenizer=None, prefix_length=24, suffix_length=None):
    
    role_schemes_to_sum = role_scheme.split("+")

    seq2roles_list = []

    for sub_role_scheme in role_schemes_to_sum:
        sub_seq2roles = create_role_function_helper(sub_role_scheme, idx2token=idx2token, token2idx=token2idx, tokenizer=tokenizer, prefix_length=prefix_length, suffix_length=suffix_length)
        seq2roles_list.append(sub_seq2roles)
        
    return seq2roles_list


# Deals with "combo" role schemes, where each role is the 
# concatenation of two roles from two other role schemes
def create_role_function_helper(role_scheme, idx2token=None, token2idx=None, tokenizer=None, prefix_length=24, suffix_length=None):

    if role_scheme.startswith("combo"):
        role_scheme_parts = role_scheme.split("-")

        # role_scheme_parts[0] is the word "combo"
        role_scheme_1 = role_scheme_parts[1]
        role_scheme_2 = role_scheme_parts[2]

        seq2roles_1 = seq2roles_from_string(role_scheme_1, idx2token=idx2token, token2idx=token2idx, tokenizer=tokenizer, prefix_length=prefix_length, suffix_length=suffix_length)
        seq2roles_2 = seq2roles_from_string(role_scheme_2, idx2token=idx2token, token2idx=token2idx, tokenizer=tokenizer, prefix_length=prefix_length, suffix_length=suffix_length)

        seq2roles = create_combo_roles(seq2roles_1, seq2roles_2)

    else:
        seq2roles = seq2roles_from_string(role_scheme, idx2token=idx2token, token2idx=token2idx, tokenizer=tokenizer, prefix_length=prefix_length, suffix_length=suffix_length)

    return seq2roles


def create_combo_roles(seq2roles_1, seq2roles_2):

    def combo_roles(seq, batch, index_in_batch):
        # We assume that both role schemes use the same fillers
        fillers, roles_1 = seq2roles_1(seq, batch, index_in_batch)
        _, roles_2 = seq2roles_2(seq, batch, index_in_batch)

        roles = list(zip(roles_1, roles_2))

        return fillers, roles

    return combo_roles



# Given a role scheme name (specifically, a normal role
# scheme that is not a sum or a combo), returns a 
# role assignment function
def seq2roles_from_string(role_scheme, idx2token=None, token2idx=None, tokenizer=None, prefix_length=24, suffix_length=None):

    if role_scheme == "ltr":
        seq2roles = create_ltr_roles()
    elif role_scheme == "rtl":
        seq2roles = create_rtl_roles()
    elif role_scheme == "bi":
        seq2roles = create_bi_roles()
    elif role_scheme == "bow":
        seq2roles = create_bow_roles()
    elif role_scheme == "wickel":
        seq2roles = create_wickel_roles()
    elif role_scheme == "tree":
        seq2roles = create_tree_roles()
    elif role_scheme == "interleave":
        seq2roles = create_interleave_roles()
    elif role_scheme == "interleave_right":
        seq2roles = create_interleave_roles(right=True)
    elif role_scheme == "abc":
        seq2roles = create_sort_roles(rev=False)
    elif role_scheme == "revabc":
        seq2roles = create_sort_roles(rev=True)
    elif role_scheme == "biabc":
        seq2roles = create_sort_roles(rev=False, biabc=True) 



    elif role_scheme == "svo_causal":
        seq2roles = create_svo_causal_roles(subj=True, obj=True, verb=True, distinct_args=True, bow=False)
    elif role_scheme == "vargs_causal":
        seq2roles = create_svo_causal_roles(subj=True, obj=True, verb=True, distinct_args=False, bow=False)
    elif role_scheme == "bow_causal":
        seq2roles = create_svo_causal_roles(subj=True, obj=True, verb=True, distinct_args=False, bow=True)
    elif role_scheme == "s_causal":
        seq2roles = create_svo_causal_roles(subj=True, obj=False, verb=False, distinct_args=True, bow=False)
    elif role_scheme == "v_causal":
        seq2roles = create_svo_causal_roles(subj=False, obj=False, verb=True, distinct_args=True, bow=False)
    elif role_scheme == "o_causal":
        seq2roles = create_svo_causal_roles(subj=False, obj=True, verb=False, distinct_args=True, bow=False)
    elif role_scheme == "svo_lexical_causal":
        seq2roles = create_svo_lexical_causal_roles()



    elif role_scheme == "snvnon_conj":
        seq2roles = create_snvnon_conj_roles()
    elif role_scheme == "snvnon_lex_conj":
        seq2roles = create_snvnon_lex_conj_roles()



    elif role_scheme == "bow_list":
        seq2roles = create_bow_list_roles()
    elif role_scheme == "ltr_list":
        seq2roles = create_ltr_list_roles()
    elif role_scheme == "rtl_list":
        seq2roles = create_rtl_list_roles()
    elif role_scheme == "bi_list":
        seq2roles = create_bi_list_roles()
    elif role_scheme.startswith("indivltr") and role_scheme.endswith("list"):
        n = int(role_scheme.split("_")[1])
        seq2roles = create_firstlastnsingle_list_roles(first=True, n=n)
    elif role_scheme.startswith("indivrtl") and role_scheme.endswith("list"):
        n = int(role_scheme.split("_")[1])
        seq2roles = create_firstlastnsingle_list_roles(first=False, n=n)
    elif role_scheme == "predecessor_list":
        seq2roles = create_predecessor_successor_list_roles(length=False, successor=False)
    elif role_scheme == "successor_list":
        seq2roles = create_predecessor_successor_list_roles(length=False, successor=True)



    elif role_scheme == "bow_var":
        seq2roles = create_bow_var_roles()
    elif role_scheme == "ltr_var":
        seq2roles = create_ltr_var_roles()
    elif role_scheme == "rtl_var":
        seq2roles = create_rtl_var_roles()
    elif role_scheme == "bi_var":
        seq2roles = create_bi_var_roles()
    elif role_scheme == "path2root_var":
        seq2roles = create_path2root_var_roles()
    elif role_scheme == "path2rootnoroot_var":
        seq2roles = create_path2rootnoroot_var_roles()
    elif role_scheme == "head_var":
        seq2roles = create_head_var_roles()
    elif role_scheme == "headnoroot_var":
        seq2roles = create_headnoroot_var_roles()
    elif role_scheme == "maximal_var":
        seq2roles = create_maximal_var_roles()



    return seq2roles







####################################################################
# Defining specific role schemes
####################################################################


# The rest of this file defines role assignment functions
# A role assignment function takes in:
#      1. The sequence to be assigned roles to
#      2. The batch of which this sequence is a part
#      3. This sequence's position in the batch
# And it returns:
#      1. The list of fillers
#      2. The list of roles.
# Each function below is a function which returns a role assignment function

# Bag-of-words roles: All fillers have
# the same role
def create_bow_roles():

    def bow_roles(seq, batch, index_in_batch):
        return seq, [0 for _ in seq]

    return bow_roles



# Left-to-right roles: Each filler's role is its position
# in the sequence, counting from left to right
def create_ltr_roles():

    def ltr_roles(seq, batch, index_in_batch):
        return seq, ["LTR" + str(x) for x in list(range(len(seq)))]
    
    return ltr_roles

# Right-to-left roles: Each filler's role is its position
# in the sequence, counting from right to left
def create_rtl_roles():

    def rtl_roles(seq, batch, index_in_batch):
        return seq, ["RTL" + str(x) for x in list(range(len(seq)))[::-1]]
    
    return rtl_roles


# Bidirectional roles: Each filler's role is a 2-tuple of
# its position in the sequence counting from left to right,
# and its position in the sequence countring from right to left
def create_bi_roles():
	
    def bi_roles(seq, batch, index_in_batch):
        ltr = list(range(len(seq)))
        rtl = list(range(len(seq)))[::-1]
        bi = zip(ltr, rtl)
        bi = [x for x in bi]
        return seq, bi

    return bi_roles



# Wickelroles: Each filler has a contextual role representing
# the filler before it and the filler after it
def create_wickel_roles():

    # Assign wickelroles to a sequence
    def wickel_roles(seq, batch, index_in_batch):
        prev_num = "#"
		
        wickels = []
        for index, item in enumerate(seq):
            if index == len(seq) - 1:
                next_num = "#"
            else:
                next_num = seq[index + 1]
			
            wickels.append(str(prev_num) + "_" + str(next_num))
            prev_num = item
		
        return seq, wickels

    return wickel_roles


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

# Interleave roles
def create_interleave_roles(right=False):

    # Assign interleaving roles to a sequence
    def interleave_roles(seq, batch, index_in_batch):
	
        length = len(seq)

        positions = range(length)
        start_ind = 0
        end_ind = length - 1

        start = True
        if right:
            start = False

        to_fill = [0 for _ in positions]
        for elt in positions:
            if start:
                to_fill[start_ind] = elt
                start_ind += 1
                start = False
            else:
                to_fill[end_ind] = elt
                end_ind -= 1
                start = True
		
        return seq, to_fill

    return interleave_roles


# rev=False and biabc=False gives ABC order roles: Each filler's role is its position
#     in the sequence after sorting alphabetically
# rev=True and biabc=False gives reverse ABC order roles: Each filler's role is its position
#     in the sequence after sorting reverse alphabetically
# rev=False and biabc=True gives roles that are a 2-tuple of (ABC order role, reverse ABC order role)
def create_sort_roles(rev=False, biabc=False):

    # Assign sort-based to a sequence
    def sort_roles(seq, batch, index_in_batch):
	
        # Gives sorted tuples of the form (element, index)
        sorted_seq = sorted([[seq[x], x] for x in range(len(seq))], key=lambda y: y[0], reverse=rev)

        # Gives each original element's position in sorted_seq
        roles = [p[0] for p in sorted([[index, z[1]] for index, z in enumerate(sorted_seq)], key=lambda q:q[1])]
        roles = [x for x in roles]

        if biabc:
            sorted_seq_opposite = sorted([[seq[x], x] for x in range(len(seq))], key=lambda y: y[0], reverse=(not rev))
            roles_opposite = [p[0] for p in sorted([[index, z[1]] for index, z in enumerate(sorted_seq_opposite)], key=lambda q:q[1])]
            roles_opposite = [x for x in roles_opposite]

            roles = zip(roles, roles_opposite)
            roles = [x for x in roles]

        return seq, roles

    return sort_roles




# Roles specific to the case where the sentence is
# of the form "The SUBJECT VERBED the OBJECT"
def create_svo_causal_roles(subj=False, obj=False, verb=False, distinct_args=False, bow=False):

    def svo_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch].replace(".", "")
        words = sentence.split()

        fillers = []
        roles = []

        if subj:
            fillers.append(words[1])
            if bow:
                roles.append("word")
            elif distinct_args:
                roles.append("subj")
            else:
                roles.append("arg")

        if obj:
            fillers.append(words[4])
            if bow:
                roles.append("word")
            elif distinct_args:
                roles.append("obj")
            else:
                roles.append("arg")

        if verb:
            fillers.append(words[2])
            if bow:
                roles.append("word")
            else:
                roles.append("verb")

        return fillers, roles

    return svo_roles


def create_svo_lexical_causal_roles():

    def svo_lexical_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch].replace(".", "")
        words = sentence.split()

        subj = words[1]
        verb = words[2]
        obj = words[4]

        fillers = [subj, verb, obj]
        roles = ["subj_" + verb, "verb", "obj_" + verb]

        return fillers, roles

    return svo_lexical_roles





def create_snvnon_conj_roles():

    def snvnon_conj_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch].replace(".", "").replace(",", "")
        words = sentence.split()

        subj1 = words[1]
        verb1 = words[2]
        obj1 = words[4]
        subj2 = words[7]
        verb2 = words[8]
        obj2 = words[10]

        fillers = [subj1, verb1, obj1, subj2, verb2, obj2]
        roles = ["subj1", "verb1", "obj1", "subj2", "verb2", "obj2"]

        return fillers, roles

    return snvnon_conj_roles



def create_snvnon_lex_conj_roles():

    def snvnon_lex_conj_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch].replace(".", "").replace(",", "")
        words = sentence.split()

        subj1 = words[1]
        verb1 = words[2]
        obj1 = words[4]
        subj2 = words[7]
        verb2 = words[8]
        obj2 = words[10]

        fillers = [subj1, verb1, obj1, subj2, verb2, obj2]
        roles = ["subj1_" + verb1, "verb1", "obj1_" + verb1, "subj2_" + verb2, "verb2", "obj2_" + verb2]

        return fillers, roles

    return snvnon_lex_conj_roles









# Roles specific to lists passed to an autoregressive language model

def create_bow_list_roles():

    def bow_list_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch].replace(".", "")
        sentence = sentence[sentence.index(":")+1:].strip()
        words = [word.strip() for word in sentence.split(",")]

        fillers = words
        roles = [0 for _ in words]

        return fillers, roles

    return bow_list_roles




def create_ltr_list_roles():

    def ltr_list_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch].replace(".", "")
        sentence = sentence[sentence.index(":")+1:].strip()
        words = [word.strip() for word in sentence.split(",")]

        fillers = words
        roles = ["LTR" + str(x) for x in list(range(len(words)))]

        return fillers, roles

    return ltr_list_roles

def create_rtl_list_roles():

    def rtl_list_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch].replace(".", "")
        sentence = sentence[sentence.index(":")+1:].strip()
        words = [word.strip() for word in sentence.split(",")]

        fillers = words
        roles = ["RTL" + str(x) for x in list(range(len(words)))[::-1]]

        return fillers, roles

    return rtl_list_roles


def create_bi_list_roles():

    def bi_list_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch].replace(".", "")
        sentence = sentence[sentence.index(":")+1:].strip()
        words = [word.strip() for word in sentence.split(",")]

        fillers = words

        ltr = list(range(len(words)))
        rtl = list(range(len(words)))[::-1]
        bi = zip(ltr, rtl)
        roles = [x for x in bi]

        return fillers, roles

    return bi_list_roles


def create_firstlastnsingle_list_roles(first=True, n=0):

    def firstlastnsingle_list_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch].replace(".", "")
        sentence = sentence[sentence.index(":")+1:].strip()
        words = [word.strip() for word in sentence.split(",")]

        if not first:
            words = words[::-1]

        fillers = [words[n]]

        if first:
            rolename = "ltr_" + str(n)
        else:
            rolename = "rtl_" + str(n)

        roles = [rolename]

        return fillers, roles

    return firstlastnsingle_list_roles

def create_predecessor_successor_list_roles(length=False, successor=False):

    def predecessor_list_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch].replace(".", "")
        sentence = sentence[sentence.index(":")+1:].strip()
        words = [word.strip() for word in sentence.split(",")]

        augmented_words = ["#"] + words + ["#"]
        if successor:
            fillers = augmented_words[:-1]
            roles = ["_" + x for x in augmented_words[1:]]
        else:
            fillers = augmented_words[1:]
            roles = [x + "_" for x in augmented_words[:-1]]

        if length:
            roles = [x + "_L" + str(len(words)) for x in roles]

        return fillers, roles

    return predecessor_list_roles




def create_bow_var_roles():

    def bow_var_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch]
        parent_indices, parent_types, words = dep_parse(sentence)
        fillers = words[1:] # Ignore root
        roles = ["w" for _ in fillers]

        return fillers, roles

    return bow_var_roles


def create_ltr_var_roles():

    def ltr_var_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch]
        parent_indices, parent_types, words = dep_parse(sentence)
        fillers = words[1:] # Ignore root
        roles = ["LTR" + str(x) for x in range(len(fillers))]

        return fillers, roles

    return ltr_var_roles

def create_rtl_var_roles():

    def rtl_var_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch]
        parent_indices, parent_types, words = dep_parse(sentence)
        fillers = words[1:] # Ignore root
        roles = ["RTL" + str(x) for x in range(len(fillers))][::-1]

        return fillers, roles

    return rtl_var_roles

def create_bi_var_roles():

    def bi_var_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch]
        parent_indices, parent_types, words = dep_parse(sentence)
        fillers = words[1:] # Ignore root
        roles_ltr = ["LTR" + str(x) for x in range(len(fillers))]
        roles_rtl = ["RTL" + str(x) for x in range(len(fillers))][::-1]

        roles = [str(x) for x in list(zip(roles_ltr, roles_rtl))]

        return fillers, roles

    return bi_var_roles


def create_path2root_var_roles():

    def path2root_var_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch]
        parent_indices, parent_types, words = dep_parse(sentence)
        fillers = words

        roles = all_paths(parent_indices, parent_types)

        return fillers, roles

    return path2root_var_roles

def create_path2rootnoroot_var_roles():

    def path2rootnoroot_var_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch]
        parent_indices, parent_types, words = dep_parse(sentence)
        fillers = words[1:]

        roles = all_paths(parent_indices, parent_types)[1:]

        return fillers, roles

    return path2rootnoroot_var_roles


def create_head_var_roles():

    def head_var_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch]
        parent_indices, parent_types, words = dep_parse(sentence)
        fillers = words

        roles = heads(words, parent_indices)

        return fillers, roles

    return head_var_roles

def create_headnoroot_var_roles():

    def headnoroot_var_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch]
        parent_indices, parent_types, words = dep_parse(sentence)
        fillers = words[1:]

        roles = heads(words, parent_indices)[1:]

        return fillers, roles

    return headnoroot_var_roles


def create_maximal_var_roles():

    def maximal_var_roles(seq, batch, index_in_batch):

        sentence = batch["sentence"][index_in_batch]
        fillers = simple_tokenize(sentence)
        poses = sent2pos(fillers)
        joined_poses = "_".join(poses)

        roles = []

        for index, _ in enumerate(poses):
            role = poses[:index] + ["*" + poses[index] + "*"] + poses[index+1:]
            roles.append("_".join(role))

        return fillers, roles

    return maximal_var_roles



####################################################
# For an encoder that sums atomic embeddings of 
# filler-role pairs
####################################################



def seq2pairs_from_seq2roles(seq2roles):

    def seq2pairs(seq, batch, index_in_batch):

        fillers, roles = seq2roles(seq, batch, index_in_batch)

        pairs = [str(fillers[i]) + "_" + str(roles[i]) for i in range(len(fillers))]
        return pairs

    return seq2pairs



class PairAssigner:

    def __init__(self, role_scheme):
        
        # For memoization
        self.seqdict = {}

        self.pair_token2idx, self.pair_idx2token, self.pair_vocab_size = init_dictionary()

        self.seq2pairs = seq2pairs_from_seq2roles(seq2roles_from_string(role_scheme))


    # Update the dictionary of pairs based on a sequence of pairs
    def update_pairs(self, pair_seq):
        for pair in pair_seq:
            if pair not in self.pair_token2idx:
                self.pair_token2idx[pair] = self.pair_vocab_size
                self.pair_idx2token[self.pair_vocab_size] = pair
                self.pair_vocab_size += 1

   
    # Given a dataset, update the pair dictionaries
    # to include all pairs present in the dataset
    def update_for_dataset(self, dataset):

        dataset.reset()

        original_no_encode = dataset.no_encode
        dataset.no_encode = True

        for index, batch in enumerate(dataset):
            
            if batch is None:
                # done with dataset
                break

            _ = self.assign_pairs_batch(batch, update_dicts=True)

        dataset.length = index

        # Standardize the dictionaries so that, upon reloading, 
        # they have the same mappings
        self.pair_token2idx, self.pair_idx2token = standardize_dictionary(self.pair_token2idx)

        dataset.reset()
        dataset.no_encode = original_no_encode


    # Assign roles to a single sequence, with a single
    # role assignment function
    def assign_pairs(self, seq, batch, index_in_batch, seq2pairs):
        pairs = seq2pairs(seq, batch, index_in_batch)
        return pairs

    # 1. Assigns pairs
    # 2. Converts pairs to indices
    # 3. Pads the batch
    def assign_pairs_batch(self, batch, update_dicts=False):

        input_seqs = batch["input_seq"]
        input_lengths = batch["input_lengths"]

        # A list of pairs
        all_padded_pairs = []
        
        unpadded_pair_list = []

        # Loop over all input sequences and their lengths
        for index_in_batch, (seq, length) in enumerate(zip(input_seqs, input_lengths)):
            
            input_seq = seq[:]

            unpadded_pairs = self.assign_pairs(input_seq[:length], batch, index_in_batch, self.seq2pairs)

            if update_dicts:
                # In the initial pass over a file, we need to
                # update the dicts to include all the relevant
                # pairs
                self.update_pairs(unpadded_pairs)

            # Convert pairs to token ids
            unpadded_pairs = [self.pair_token2idx[pair] for pair in unpadded_pairs]

            unpadded_pair_list.append(unpadded_pairs)
    
        # Pad the fillers and the roles to the length of the
        # longest sequence in the batch
        pair_lengths = [len(pair_seq) for pair_seq in unpadded_pair_list]
        max_pair_length = max(pair_lengths)

        padded_pairs = [unpadded_pairs + [config.PAD_TOKEN]*(max_pair_length-len(unpadded_pairs)) for unpadded_pairs in unpadded_pair_list]


        return padded_pairs








if __name__ == "__main__":


    seq2roles = create_firstlastnsingle_list_roles(first=False, n=3)

    sentence = "Here is a list of words: intelligent, composer, manuscript, calendar" 
    batch = {}
    batch["sentence"] = [sentence]

    print(sentence)
    print(seq2roles(None, batch, 0))


    15/0

    seq2roles = create_maximal_var_roles()

    role_dict = {}
    dirname = "variable_no_adj/"
    filenames = [dirname + "data/sentences.test", dirname + "data/sentences.valid", dirname + "data/sentences.train"]
    filenames = [dirname + "data/sentences.train"]
    for filename in filenames:
        fi = open(filename, "r")
        first = True

        for line in fi:
            if first:
                first = False
                continue

            fillers, roles = seq2roles(None, {"sentence":[line.strip()]}, 0)
            for role in roles:
                if role not in role_dict:
                    role_dict[role] = 0
                role_dict[role] += 1

    count_over1 = 0
    min_count = 10000000000
    for role in role_dict:
        if role_dict[role] > 10:
            count_over1 += 1

        count = role_dict[role]
        if count < min_count:
            min_count = count

    print(count_over1, len(role_dict))
    print("MIN COUNT:", min_count)







