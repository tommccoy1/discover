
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
        seq2roles = create_predecessor_successor_list_roles(successor=False)
    elif role_scheme == "successor_list":
        seq2roles = create_predecessor_successor_list_roles(successor=True)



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


    elif role_scheme == "bow_prefix":
        seq2roles = create_bow_prefix_roles(prefix_length=prefix_length)
    elif role_scheme == "biall_prefix":
        seq2roles = create_biall_prefix_roles(prefix_length=prefix_length, tokenizer=tokenizer)
    elif role_scheme == "biself_prefix":
        seq2roles = create_biself_prefix_roles(prefix_length=prefix_length)

    elif role_scheme == "biall0_prefix":
        seq2roles = create_biall_prefix_roles(prefix_length=prefix_length, tokenizer=tokenizer, maxhops=0)
    elif role_scheme == "biall1_prefix":
        seq2roles = create_biall_prefix_roles(prefix_length=prefix_length, tokenizer=tokenizer, maxhops=1)
    elif role_scheme == "biall2_prefix":
        seq2roles = create_biall_prefix_roles(prefix_length=prefix_length, tokenizer=tokenizer, maxhops=2)
    elif role_scheme == "biall3_prefix":
        seq2roles = create_biall_prefix_roles(prefix_length=prefix_length, tokenizer=tokenizer, maxhops=3)



    elif role_scheme == "arithmetic_bi":
        seq2roles = create_arithmetic_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=True)
    elif role_scheme == "arithmetic_single":
        seq2roles = create_arithmetic_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=False)


    elif role_scheme == "logic_bi":
        seq2roles = create_logic_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=True)
    elif role_scheme == "logic_single":
        seq2roles = create_logic_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=False)


    elif role_scheme.startswith("code_bi"):
        bool_string = role_scheme.split("_")[-1]
        bool_values = []
        for letter in bool_string:
            if letter == "t":
                bool_values.append(True)
            elif letter == "f":
                bool_values.append(False)
        seq2roles = create_code_roles(prefix_length=prefix_length, tokenizer=tokenizer, annotate_function_name=bool_values[0], annotate_function_position=bool_values[1], annotate_variable_name=bool_values[2], annotate_variable_position=bool_values[3], incl_varvalues=bool_values[4], incl_valuevars=bool_values[5], incl_fvalues=bool_values[6], incl_varpos=bool_values[7], incl_fpos=bool_values[8], incl_fid=bool_values[9])

    elif role_scheme.startswith("code_single"):
        # fffftttfft -> 0.925
        # incl_varvalues -> 0.841
        # incl_valuevars -> 0.373
        # incl_fvalues -> 0.833
        # incl_fid -> 0.752
        bool_string = role_scheme.split("_")[-1]
        bool_values = []
        for letter in bool_string:
            if letter == "t":
                bool_values.append(True)
            elif letter == "f":
                bool_values.append(False)
        seq2roles = create_code_roles(prefix_length=prefix_length, tokenizer=tokenizer, annotate_function_name=bool_values[0], annotate_function_position=bool_values[1], annotate_variable_name=bool_values[2], annotate_variable_position=bool_values[3], incl_varvalues=bool_values[4], incl_valuevars=bool_values[5], single=True, incl_fvalues=bool_values[6], incl_varpos=bool_values[7], incl_fpos=bool_values[8], incl_fid=bool_values[9])


    elif role_scheme == "codegen_bi":
        seq2roles = create_code_gen_roles(prefix_length=prefix_length, tokenizer=tokenizer, single=False)
    elif role_scheme == "codegen_single":
        seq2roles = create_code_gen_roles(prefix_length=prefix_length, tokenizer=tokenizer, single=True)


    elif role_scheme == "passive_bi":
        seq2roles = create_passive_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=True)
    elif role_scheme == "passive_single":
        seq2roles = create_passive_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=False)
    elif role_scheme == "passive_bi0dep":
        seq2roles = create_passive_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=True, maxhops=0)
    elif role_scheme == "passive_bi1dep":
        seq2roles = create_passive_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=True, maxhops=1)
    elif role_scheme == "passive_bi2dep":
        seq2roles = create_passive_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=True, maxhops=2)
    elif role_scheme == "passive_bi3dep":
        seq2roles = create_passive_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=True, maxhops=3)
    elif role_scheme == "passive_bi1lindep":
        seq2roles = create_passive_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=True, maxhops=1, linhops=True)
    elif role_scheme == "passive_bi2lindep":
        seq2roles = create_passive_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=True, maxhops=2, linhops=True)
    elif role_scheme == "passive_bi3lindep":
        seq2roles = create_passive_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=True, maxhops=3, linhops=True)
    elif role_scheme == "passive_bi1lin":
        seq2roles = create_passive_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=True, maxhops=1, linhops=True, linhopsonly=True)
    elif role_scheme == "passive_bi2lin":
        seq2roles = create_passive_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=True, maxhops=2, linhops=True, linhopsonly=True)
    elif role_scheme == "passive_bi3lin":
        seq2roles = create_passive_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=True, maxhops=3, linhops=True, linhopsonly=True)


    elif role_scheme == "subjaux_bi":
        seq2roles = create_subjaux_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=True)
    elif role_scheme == "subjaux_single":
        seq2roles = create_subjaux_roles(tokenizer=tokenizer, prefix_length=prefix_length, bidirectional=False)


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

    # Assign sort-based roles to a sequence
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

def create_predecessor_successor_list_roles(successor=False):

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






####################################################
# Generic LLM roles
####################################################

def create_bow_prefix_roles(prefix_length=24):

    def bow_prefix_roles(seq, batch, index_in_batch):

        sentence = batch["input_seq"][index_in_batch]
        trimmed_sentence = []
        for word in sentence:
            if word != 0:
                trimmed_sentence.append(word)
            else:
                break

        trimmed_sentence = trimmed_sentence[prefix_length:]

        fillers = [str(word) for word in trimmed_sentence]
        roles = ["word" for x in range(len(fillers))]

        return fillers, roles

    return bow_prefix_roles



def create_biall_prefix_roles(prefix_length=24, tokenizer=None, maxhops=None):

    def biall_prefix_roles(seq, batch, index_in_batch):

        sentence = batch["input_seq"][index_in_batch]
        trimmed_sentence = []
        for word in sentence:
            if word != 0:
                trimmed_sentence.append(word)
            else:
                break

        trimmed_sentence = trimmed_sentence[prefix_length:]
        fillers = [str(word) for word in trimmed_sentence]

        roles_ltr = ["LTR" + str(x) for x in range(len(fillers))]
        roles_rtl = ["RTL" + str(x) for x in range(len(fillers))][::-1]

        roles = [(roles_ltr[i], roles_rtl[i]) for i in range(len(roles_ltr))]

        if maxhops is not None:
            fillers = fillers[-1*(maxhops+1):]
            roles = roles[-1*(maxhops+1):]

        return fillers, roles

    return biall_prefix_roles



def create_biself_prefix_roles(prefix_length=24):

    def biself_prefix_roles(seq, batch, index_in_batch):

        sentence = batch["input_seq"][index_in_batch]
        trimmed_sentence = []
        for word in sentence:
            if word != 0:
                trimmed_sentence.append(word)
            else:
                break

        trimmed_sentence = trimmed_sentence[prefix_length:]

        fillers = [str(word) for word in trimmed_sentence]
        roles_ltr = ["LTR" + str(x) for x in range(len(fillers))]
        roles_rtl = ["RTL" + str(x) for x in range(len(fillers))][::-1]

        roles = [(roles_ltr[i], roles_rtl[i]) for i in range(len(roles_ltr))]

        fillers = fillers[-1:]
        roles = roles[-1:]

        return fillers, roles

    return biself_prefix_roles



####################################################
# Arithmetic roles
####################################################


def create_arithmetic_roles(tokenizer=None, prefix_length=24, bidirectional=False):

    def arithmetic_roles(seq, batch, index_in_batch):

        sentence = batch["input_seq"][index_in_batch]
        fillers = []
        for word in sentence:
            if word != 0:
                fillers.append(word)
            else:
                break

        fillers = fillers[prefix_length:]

        fillers = [tokenizer.batch_decode([filler], skip_special_tokens=False)[0].strip() for filler in fillers]
        arithmetic_positions = parse_arithmetic(fillers)

        original_fillers = fillers[:]
        current_role = arithmetic_positions[-1]

        roles = [elt + "-" + current_role for elt in arithmetic_positions]

        if not bidirectional:
            fillers = [fillers[-1]]
            roles = [roles[-1]]

        return fillers, roles

    return arithmetic_roles


def parse_arithmetic(sequence):

    roles = []
    prev_seq = []

    for elt in sequence:
        new_role = parse_arithmetic_step(elt, prev_seq, roles)
        roles.append(new_role)
        prev_seq.append(elt)

    return roles


def parse_arithmetic_step(elt, prev_seq, prev_roles_init):

    prev_roles = ["_".join(elt.split("_")[:-1]) for elt in prev_roles_init]

    sequence_signature = []
    for prev_elt in prev_seq:
        if prev_elt.replace("-", "") in ["+", "*"]:
            sequence_signature.append(prev_elt.replace("-", ""))
    sequence_signature = "".join(sequence_signature)

    if elt in ["<|end|>", "<|start|>", "assistant", "<|channel|>", "final"]:
        role = "formatting"

    elif elt == "-" and prev_roles == []:
        role = "neg_L"

    elif prev_roles == []:
        role = "L"

    elif prev_roles[-1] == "neg_L":
        role = "negated_L"


    elif prev_roles[-1] in ["L", "negated_L"]:
        role = "O"

    elif prev_roles[-1] == "O" and elt == "":
        role = "space_after_O"

    elif prev_roles[-1] == "O" and elt == "-":
        role = "neg_R"

    elif prev_roles[-1] == "space_after_O":
        role = "R"

    elif prev_roles[-1] == "neg_R":
        role = "negated_R"



    elif prev_roles[-1] in ["R", "negated_R"]:
        role = "OO"

    elif prev_roles[-1] == "OO" and elt == "":
        role = "space_after_OO"

    elif prev_roles[-1] == "OO" and elt == "-":
        role = "neg_RR"

    elif prev_roles[-1] == "space_after_OO":
        role = "RR"

    elif prev_roles[-1] == "neg_RR":
        role = "negated_RR"


    elif prev_roles[-1] in ["RR", "negated_RR"]:
        role = "OOO"

    elif prev_roles[-1] == "OOO" and elt == "":
        role = "space_after_OOO"

    elif prev_roles[-1] == "OOO" and elt == "-":
        role = "neg_RRR"

    elif prev_roles[-1] == "space_after_OOO":
        role = "RRR"

    elif prev_roles[-1] == "neg_RRR":
        role = "negated_RRR"


    elif prev_roles[-1] in ["RRR", "negated_RRR"]:
        role = "OOOO"

    elif prev_roles[-1] == "OOOO" and elt == "":
        role = "space_after_OOOO"

    elif prev_roles[-1] == "OOOO" and elt == "-":
        role = "neg_RRRR"

    elif prev_roles[-1] == "space_after_OOOO":
        role = "RRRR"

    elif prev_roles[-1] == "neg_RRRR":
        role = "negated_RRRR"



    else:
        print(elt)
        print(prev_seq)
        print(prev_roles)


    return role + "_" + sequence_signature




####################################################
# Logic roles
####################################################

def create_logic_roles(tokenizer=None, prefix_length=24, bidirectional=False):

    def logic_roles(seq, batch, index_in_batch):

        sentence = batch["input_seq"][index_in_batch]
        fillers = []
        for word in sentence:
            if word != 0:
                fillers.append(word)
            else:
                break

        fillers = fillers[prefix_length:]

        fillers = [tokenizer.batch_decode([filler], skip_special_tokens=False)[0].strip() for filler in fillers]
        logic_positions = parse_logic(fillers)

        original_fillers = fillers[:]

        current_role = logic_positions[-1]

        roles = [elt + "-" + current_role for elt in logic_positions]

        if not bidirectional:
            fillers = [fillers[-1]]
            roles = [roles[-1]]

        return fillers, roles

    return logic_roles





word2pos = {}
word2pos["was"] = "WAS"

word2pos[","] = "PUNCT"
word2pos["."] = "PUNCT"

word2pos["and"] = "Conj"

word2pos["that"] = "Comp"
word2pos["who"] = "Comp"

word2pos["by"] = "PassBy"

word2pos["the"] = "Det"

word2pos["near"] = "Prep"

word2pos["when"] = "Temp"
word2pos["after"] = "Temp"
word2pos["before"] = "Temp"

word2pos["knew"] = "VM"
word2pos["believed"] = "VM"
word2pos["thought"] = "VM"
word2pos["said"] = "VM"

word2pos["senator"] = "N"
word2pos["journalist"] = "N"
word2pos["composer"] = "N"
word2pos["director"] = "N"
word2pos["physicist"] = "N"
word2pos["scientist"] = "N"
word2pos["mathematician"] = "N"
word2pos["philosopher"] = "N"
word2pos["economist"] = "N"
word2pos["runner"] = "N"
word2pos["teacher"] = "N"
word2pos["artist"] = "N"
word2pos["librarian"] = "N"
word2pos["programmer"] = "N"
word2pos["barber"] = "N"
word2pos["tourist"] = "N"
word2pos["drummer"] = "N"
word2pos["magician"] = "N"
word2pos["captain"] = "N"
word2pos["explorer"] = "N"
word2pos["photographer"] = "N"
word2pos["carpenter"] = "N"
word2pos["technician"] = "N"
word2pos["poet"] = "N"
word2pos["pilot"] = "N"
word2pos["referee"] = "N"
word2pos["swimmer"] = "N"
word2pos["treasurer"] = "N"
word2pos["cartoonist"] = "N"
word2pos["lawyer"] = "N"
word2pos["blacksmith"] = "N"
word2pos["dancer"] = "N"
word2pos["secretary"] = "N"
word2pos["banker"] = "N"
word2pos["umpire"] = "N"
word2pos["engineer"] = "N"
word2pos["accountant"] = "N"
word2pos["governor"] = "N"
word2pos["illustrator"] = "N"
word2pos["intern"] = "N"
word2pos["actor"] = "N"
word2pos["butler"] = "N"
word2pos["author"] = "N"
word2pos["reporter"] = "N"
word2pos["cyclist"] = "N"
word2pos["professor"] = "N"
word2pos["novelist"] = "N"
word2pos["tutor"] = "N"
word2pos["coach"] = "N"
word2pos["sailor"] = "N"
word2pos["astronaut"] = "N"
word2pos["violinist"] = "N"
word2pos["architect"] = "N"
word2pos["doctor"] = "N"
word2pos["spy"] = "N"
word2pos["student"] = "N"
word2pos["astronomer"] = "N"
word2pos["ambassador"] = "N"
word2pos["chemist"] = "N"
word2pos["mayor"] = "N"
word2pos["miner"] = "N"
word2pos["manager"] = "N"
word2pos["painter"] = "N"
word2pos["biologist"] = "N"
word2pos["writer"] = "N"
word2pos["musician"] = "N"
word2pos["nurse"] = "N"
word2pos["inventor"] = "N"
word2pos["linguist"] = "N"
word2pos["baker"] = "N"
word2pos["detective"] = "N"
word2pos["translator"] = "N"
word2pos["chef"] = "N"
word2pos["president"] = "N"
word2pos["editor"] = "N"
word2pos["judge"] = "N"
word2pos["politician"] = "N"
word2pos["farmer"] = "N"
word2pos["gardener"] = "N"
word2pos["athlete"] = "N"
word2pos["psychologists"] = "N"
word2pos["tutors"] = "N"
word2pos["writers"] = "N"
word2pos["lawyers"] = "N"
word2pos["drivers"] = "N"
word2pos["dancers"] = "N"
word2pos["farmers"] = "N"
word2pos["surfers"] = "N"
word2pos["hunters"] = "N"
word2pos["analysts"] = "N"
word2pos["swimmers"] = "N"
word2pos["professors"] = "N"
word2pos["divers"] = "N"
word2pos["singers"] = "N"
word2pos["models"] = "N"
word2pos["directors"] = "N"
word2pos["artists"] = "N"
word2pos["riders"] = "N"
word2pos["agents"] = "N"
word2pos["servers"] = "N"
word2pos["scientists"] = "N"
word2pos["philosophers"] = "N"
word2pos["students"] = "N"
word2pos["hikers"] = "N"
word2pos["designers"] = "N"
word2pos["assistants"] = "N"
word2pos["poets"] = "N"
word2pos["workers"] = "N"
word2pos["painters"] = "N"
word2pos["doctors"] = "N"
word2pos["riders"] = "N"
word2pos["investors"] = "N"
word2pos["gamblers"] = "N"
word2pos["cleaners"] = "N"
word2pos["models"] = "N"
word2pos["guards"] = "N"
word2pos["actors"] = "N"
word2pos["engineers"] = "N"
word2pos["managers"] = "N"
word2pos["administrators"] = "N"
word2pos["musicians"] = "N"
word2pos["nurses"] = "N"
word2pos["scholars"] = "N"
word2pos["buyers"] = "N"
word2pos["professors"] = "N"
word2pos["divers"] = "N"
word2pos["presidents"] = "N"
word2pos["cooks"] = "N"
word2pos["senators"] = "N"
word2pos["athletes"] = "N"
word2pos["chefs"] = "N"
word2pos["musicians"] = "N"
word2pos["golfers"] = "N"
word2pos["cyclists"] = "N"
word2pos["miners"] = "N"
word2pos["teachers"] = "N"
word2pos["planners"] = "N"
word2pos["sailors"] = "N"
word2pos["runners"] = "N"
word2pos["dentists"] = "N"
word2pos["students"] = "N"
word2pos["accountants"] = "N"
word2pos["doctors"] = "N"
word2pos["therapists"] = "N"
word2pos["bankers"] = "N"


word2pos["recommended"] = "V"
word2pos["visited"] = "V"
word2pos["helped"] = "V"
word2pos["supported"] = "V"
word2pos["surprised"] = "V"
word2pos["hired"] = "V"
word2pos["avoided"] = "V"
word2pos["advised"] = "V"
word2pos["refuted"] = "V"
word2pos["stopped"] = "V"
word2pos["introduced"] = "V"
word2pos["mentioned"] = "V"
word2pos["encouraged"] = "V"
word2pos["thanked"] = "V"
word2pos["recognized"] = "V"
word2pos["admired"] = "V"

word2pos["happy"] = "Adj"
word2pos["famous"] = "Adj"
word2pos["clever"] = "Adj"
word2pos["tall"] = "Adj"
word2pos["important"] = "Adj"
word2pos["helpful"] = "Adj"
word2pos["popular"] = "Adj"
word2pos["careful"] = "Adj"
word2pos["intelligent"] = "Adj"
word2pos["polite"] = "Adj"

word2pos["ROOT"] = "ROOT"


def parse_logic(logic_sequence):

    roles = []
    prev_seq = []
    for word in logic_sequence:
        roles.append(parse_logic_step(word, roles, prev_seq))
        prev_seq.append(word)

    return roles



def parse_logic_step(word, prev_roles, prev_seq):


    role = None

    # First sentence
    if prev_roles == []:
        if word in ["All", "No", "Some"]:
            role = "s1_quantifier"
            return role

    if prev_roles[-1] == "s1_quantifier" or prev_roles[-1] == "s1_adj1":
        if word2pos[word] == "Adj":
            role = "s1_adj1"
        elif word2pos[word] == "N":
            role = "s1_subj"

    if prev_roles[-1] == "s1_subj" and word == "are":
        role = "s1_are"

    if prev_roles[-1] == "s1_are" or prev_roles[-1] == "s1_not" or prev_roles[-1] == "s1_adj2":
        if word == "not":
            role = "s1_not"
        elif word2pos[word] == "Adj":
            role = "s1_adj2"
        elif word2pos[word] == "N":
            role = "s1_obj"

    if prev_roles[-1] == "s1_obj" and word.strip() == ".":
        role = "s1_period"


    # Second sentence
    if prev_roles[-1] == "s1_period":
        if word in ["All", "No", "Some"]:
            role = "s2_quantifier"

    if prev_roles[-1] == "s2_quantifier" or prev_roles[-1] == "s2_adj1":
        if word2pos[word] == "Adj":
            role = "s2_adj1"
        elif word2pos[word] == "N":
            role = "s2_subj"

    if prev_roles[-1] == "s2_subj" and word == "are":
        role = "s2_are"

    if prev_roles[-1] == "s2_are" or prev_roles[-1] == "s2_not" or prev_roles[-1] == "s2_adj2":
        if word == "not":
            role = "s2_not"
        elif word2pos[word] == "Adj":
            role = "s2_adj2"
        elif word2pos[word] == "N":
            role = "s2_obj"

    if prev_roles[-1] == "s2_obj" and word.strip() == ".":
        role = "s2_period"


    # Third sentence
    if prev_roles[-1] == "s2_period":
        if word in ["All", "No", "Some"]:
            role = "s3_quantifier"

    if prev_roles[-1] == "s3_quantifier" or prev_roles[-1] == "s3_adj1":
        if word2pos[word] == "Adj":
            role = "s3_adj1"
        elif word2pos[word] == "N":
            role = "s3_subj"

    if prev_roles[-1] == "s3_subj" and word == "are":
        role = "s3_are"

    if prev_roles[-1] == "s3_are" or prev_roles[-1] == "s3_not" or prev_roles[-1] == "s3_adj2":
        if word == "not":
            role = "s3_not"
        elif word2pos[word] == "Adj":
            role = "s3_adj2"
        elif word2pos[word] == "N":
            role = "s3_obj"

    if prev_roles[-1] == "s3_obj" and word.strip() == ".":
        role = "s3_period"



    # Fourth sentence
    if prev_roles[-1] == "s3_period":
        if word in ["All", "No", "Some"]:
            role = "s4_quantifier"

    if prev_roles[-1] == "s4_quantifier" or prev_roles[-1] == "s4_adj1":
        if word2pos[word] == "Adj":
            role = "s4_adj1"
        elif word2pos[word] == "N":
            role = "s4_subj"

    if prev_roles[-1] == "s4_subj" and word == "are":
        role = "s4_are"

    if prev_roles[-1] == "s4_are" or prev_roles[-1] == "s4_not" or prev_roles[-1] == "s4_adj2":
        if word == "not":
            role = "s4_not"
        elif word2pos[word] == "Adj":
            role = "s4_adj2"
        elif word2pos[word] == "N":
            role = "s4_obj"

    if prev_roles[-1] == "s4_obj" and word.strip() == ".":
        role = "s4_period"

    # Query
    if prev_roles[-1].endswith("_period") and word == "Please":
        role = "query_1"

    if prev_roles[-1].startswith("query_") and word in ["return", "the", "first", "conclusion", "listed", "below", "that", "follows", "from", "these", "premises", ":", ":\n"]:
        query_int = int(prev_roles[-1].split("_")[1])
        role = "query_" + str(query_int + 1)


    # Option 1
    if prev_roles[-1].startswith("query_") and word in ["All", "Some", "No"]:
        role = "qs1_quantifier"

    if prev_roles[-1] == "qs1_quantifier" or prev_roles[-1] == "qs1_adj1":
        if word2pos[word] == "Adj":
            role = "qs1_adj1"
        elif word2pos[word] == "N":
            role = "qs1_subj"

    if prev_roles[-1] == "qs1_subj" and word == "are":
        role = "qs1_are"

    if prev_roles[-1] == "qs1_are" or prev_roles[-1] == "qs1_not" or prev_roles[-1] == "qs1_adj2":
        if word == "not":
            role = "qs1_not"
        elif word2pos[word] == "Adj":
            role = "qs1_adj2"
        elif word2pos[word] == "N":
            role = "qs1_obj"

    if prev_roles[-1] == "qs1_obj" and word.strip() == ".":
        role = "qs1_period"



    # Option 2
    if prev_roles[-1] == "qs1_period":
        role = "qs2_quantifier"

    if prev_roles[-1] == "qs2_quantifier" or prev_roles[-1] == "qs2_adj1":
        if word2pos[word] == "Adj":
            role = "qs2_adj1"
        elif word2pos[word] == "N":
            role = "qs2_subj"

    if prev_roles[-1] == "qs2_subj" and word == "are":
        role = "qs2_are"

    if prev_roles[-1] == "qs2_are" or prev_roles[-1] == "qs2_not" or prev_roles[-1] == "qs2_adj2":
        if word == "not":
            role = "qs2_not"
        elif word2pos[word] == "Adj":
            role = "qs2_adj2"
        elif word2pos[word] == "N":
            role = "qs2_obj"

    if prev_roles[-1] == "qs2_obj" and word.strip() == ".":
        role = "qs2_period"

    # Option 3
    if prev_roles[-1] == "qs2_period":
        role = "qs3_quantifier"

    if prev_roles[-1] == "qs3_quantifier" or prev_roles[-1] == "qs3_adj1":
        if word2pos[word] == "Adj":
            role = "qs3_adj1"
        elif word2pos[word] == "N":
            role = "qs3_subj"

    if prev_roles[-1] == "qs3_subj" and word == "are":
        role = "qs3_are"

    if prev_roles[-1] == "qs3_are" or prev_roles[-1] == "qs3_not" or prev_roles[-1] == "qs3_adj2":
        if word == "not":
            role = "qs3_not"
        elif word2pos[word] == "Adj":
            role = "qs3_adj2"
        elif word2pos[word] == "N":
            role = "qs3_obj"

    if prev_roles[-1] == "qs3_obj" and word.strip() == ".":
        role = "qs3_period"



    # Option 4
    if prev_roles[-1] == "qs3_period":
        role = "qs4_quantifier"

    if prev_roles[-1] == "qs4_quantifier" or prev_roles[-1] == "qs4_adj1":
        if word2pos[word] == "Adj":
            role = "qs4_adj1"
        elif word2pos[word] == "N":
            role = "qs4_subj"

    if prev_roles[-1] == "qs4_subj" and word == "are":
        role = "qs4_are"

    if prev_roles[-1] == "qs4_are" or prev_roles[-1] == "qs4_not" or prev_roles[-1] == "qs4_adj2":
        if word == "not":
            role = "qs4_not"
        elif word2pos[word] == "Adj":
            role = "qs4_adj2"
        elif word2pos[word] == "N":
            role = "qs4_obj"

    if prev_roles[-1] == "qs4_obj" and word.strip() == ".":
        role = "qs4_period"

    if word in ["<|end|>", "<|start|>", "assistant", "<|channel|>", "final"]:
        role = "formatting"


    if role is None:
        logging.info(str(word))
        logging.info(str(prev_roles))
        logging.info(str(prev_seq))
        15/0

    return role




####################################################
# Code roles
####################################################


# Functions for parsing a list command in Python
def parse_list_command_condensed(token_list):

    categories = []

    prev_cat = None
    for token in token_list:
        category = parse_list_command_condensed_step(prev_cat, token)
        prev_cat = category
        categories.append(category)


    first_function_name = None
    second_function_name = None
    first_var = None
    second_var = None
    for token, category in zip(token_list, categories):
        if category == "function_name":
            if first_function_name is None:
                first_function_name = token
            else:
                second_function_name = token
        if category == "var_lhs":
            if first_var is None:
                first_var = token
            else:
                second_var = token



    first_function_seen = False
    second_function_seen = False
    first_var_seen = False
    second_var_seen = False
    augmented_categories = []
    for category in categories:
        if category == "def":
            if first_function_seen:
                augmented_categories.append("second_" + category)
                second_function_seen = True
            else:
                augmented_categories.append("first_" + category)
                first_function_seen = True
        elif category.startswith("function_"):
            if first_function_seen and not second_function_seen:
                augmented_categories.append(category.replace("function_", "function_first_" + first_function_name + "_"))
            else:
                augmented_categories.append(category.replace("function_", "function_second_" + second_function_name + "_"))
        elif category == "var_lhs":
            if not first_var_seen:
                first_var_seen = True
                augmented_categories.append(category.replace("var_", "var_first_" + first_var + "_"))
            else:
                second_var_seen = True
                augmented_categories.append(category.replace("var_", "var_second_" + second_var + "_"))
        elif category.startswith("var_"):
            if first_var_seen and not second_var_seen:
                augmented_categories.append(category.replace("var_", "var_first_" + first_var + "_"))
            else:
                augmented_categories.append(category.replace("var_", "var_second_" + second_var + "_"))
        else:
            augmented_categories.append(category)

    return augmented_categories



def parse_list_command_condensed_step(prev_cat, token_raw):

    token = token_raw.strip()

    if token == "def":
        return "def"

    if prev_cat == "def":
        if token in ["change", "alter"]:
            return "function_name"

    if prev_cat == "function_name":
        return "function_1"

    if prev_cat.startswith("function_"):
        if token in ["x", "y"]:
            return "var_lhs"
        else:
            parts = prev_cat.split("_")
            index = int(parts[-1])
            parts[-1] = str(index + 1)
            return "_".join(parts)


    if prev_cat == "var_lhs" and token == "=":
        return "var_equals"

    if prev_cat == "var_equals" and token == "":
        return "var_space_after_equals"


    if prev_cat == "var_equals" and '[' in token:
        return "var_open_bracket"

    if prev_cat == "var_space_after_equals" and "[" in token:
        return "var_open_bracket"


    if prev_cat == "var_open_bracket" and (token.lower() != token or token.isdigit()):
        return "var_value0"


    if prev_cat == "var_value0" and ',' in token:
        return "var_comma"

    if prev_cat == "var_value0" and ']' in token:
        return "var_close_bracket"


    if prev_cat == "var_comma" and (token == '"' or token == ''):
        return "var_open_quote_or_space1"


    if prev_cat == "var_open_quote_or_space1" and (token.lower() != token or token.isdigit()):
        return "var_value1"

    if prev_cat == "var_value1" and ']' in token:
        return "var_close_bracket"


    if prev_cat == "var_value1" and ',' in token:
        return "var_comma2"

    if prev_cat == "var_comma2" and (token == '"' or token == ''):
        return "var_open_quote_or_space2"

    if prev_cat == "var_open_quote_or_space2" and (token.lower() != token or token.isdigit()):
        return "var_value2"

    if prev_cat == "var_value2" and ']' in token:
        return "var_close_bracket"


    if prev_cat == "var_close_bracket" and token in ["x", "y"]:
        return "var_lhs"




    if token in ["alter", "change"]:
        return "call_name_" + token


    if prev_cat.startswith("call_name") and token == "(x":
        return "arg_x"

    if prev_cat.startswith("call_name") and token == "(y":
        return "arg_y"

    if token == ")":
        return "close_paren"

    if token.startswith("<"):
        return token.replace("<", "").replace("|", "").replace(">", "")

    if token == "assistant" or token == "final":
        return token

    print(prev_cat, token)
    15/0





def create_code_roles(prefix_length=24, tokenizer=None, single=False, annotate_function_name=True, annotate_function_position=True, annotate_variable_name=True, annotate_variable_position=True, incl_varvalues=True, incl_valuevars=True, incl_fvalues=True, incl_varpos=False, incl_fpos=False, incl_fid=False):

    def code_roles(seq, batch, index_in_batch):

        sentence = batch["input_seq"][index_in_batch]
        trimmed_sentence = []
        for word in sentence:
            if word != 0:
                trimmed_sentence.append(word)
            else:
                break

        trimmed_sentence = trimmed_sentence[prefix_length:]
        fillers = [str(word) for word in trimmed_sentence]
        fillers = [tokenizer.batch_decode([int(filler)], skip_special_tokens=False)[0].strip() for filler in fillers]
        words = fillers[:]

        token_types = parse_list_command_condensed(words)

        original_token_types = token_types[:]
        token_type_dict = {}
        for filler, token_type in zip(fillers, original_token_types):
            token_type_dict[token_type.replace("first_", "").replace("second_", "")] = filler

        orig_token_type = token_types[-1]
        extra_fillers = []
        extra_roles = []

        if incl_varvalues:
            if fillers[-1] == "(x":
                if "var_x_value0" in token_type_dict:
                    extra_roles.append("arg_value0")
                    extra_fillers.append(token_type_dict["var_x_value0"])
                if "var_x_value1" in token_type_dict:
                    extra_roles.append("arg_value1")
                    extra_fillers.append(token_type_dict["var_x_value1"])
                if "var_x_value2" in token_type_dict:
                    extra_roles.append("arg_value2")
                    extra_fillers.append(token_type_dict["var_x_value2"])
            elif fillers[-1] == "(y":
                if "var_y_value0" in token_type_dict:
                    extra_roles.append("arg_value0")
                    extra_fillers.append(token_type_dict["var_y_value0"])
                if "var_y_value1" in token_type_dict:
                    extra_roles.append("arg_value1")
                    extra_fillers.append(token_type_dict["var_y_value1"])
                if "var_y_value2" in token_type_dict:
                    extra_roles.append("arg_value2")
                    extra_fillers.append(token_type_dict["var_y_value2"])


        if incl_fvalues:
            if token_types[-1].startswith("call_name"):
                fname = fillers[-1]

                fparts = batch[fname][index_in_batch].split("_")
                extra_roles = extra_roles + [fparts[0] + "_" + str(x) for x in list(range(len(fparts)))]
                extra_fillers = extra_fillers + [fparts[0] + "_" + fpart for fpart in fparts]



        if incl_valuevars:
            if orig_token_type.startswith("var_first_x") or orig_token_type.startswith("var_second_x") or orig_token_type.startswith("var_first_y") or orig_token_type.startswith("var_second_y"):
                extra_fillers.append(orig_token_type.replace("first_", "").replace("second_", ""))
                extra_roles.append("var_id")

        
        if incl_varpos:
            if orig_token_type.startswith("var_first_x") or orig_token_type.startswith("var_first_y"):
                extra_fillers.append("varpos_first")
                extra_roles.append("varpos")
            if orig_token_type.startswith("var_second_x") or orig_token_type.startswith("var_second_y"):
                extra_fillers.append("varpos_second")
                extra_roles.append("varpos")

        if incl_fpos:
            if orig_token_type.startswith("function_first"):
                extra_fillers.append("fpos_first")
                extra_roles.append("fpos")
            if orig_token_type.startswith("function_second"):
                extra_fillers.append("fpos_second")
                extra_roles.append("fpos")

        if incl_fid:
            if orig_token_type.startswith("function_first_alter") or orig_token_type.startswith("function_second_alter"):
                extra_fillers.append("fid_alter")
                extra_roles.append("fid")
            if orig_token_type.startswith("function_first_change") or orig_token_type.startswith("function_second_change"):
                extra_fillers.append("fid_change")
                extra_roles.append("fid")

        


        if not annotate_function_name and not annotate_function_position:
            token_types = [elt.replace("first_def", "def").replace("second_def", "def").replace("function_first_change", "function").replace("function_first_alter", "function").replace("function_second_change", "function").replace("function_second_alter", "function") for elt in token_types]
        elif annotate_function_name and not annotate_function_position:
            token_types = [elt.replace("first_def", "def").replace("second_def", "def").replace("function_first_change", "function_change").replace("function_first_alter", "function_alter").replace("function_second_change", "function_change").replace("function_second_alter", "function_alter") for elt in token_types]
        elif not annotate_function_name and annotate_function_position:
            token_types = [elt.replace("function_first_change", "function_first").replace("function_first_alter", "function_first").replace("function_second_change", "function_second").replace("function_second_alter", "function_second") for elt in token_types]


        if not annotate_variable_name and not annotate_variable_position:
            token_types = [elt.replace("var_first_x", "var").replace("var_first_y", "var").replace("var_second_x", "var").replace("var_second_y", "var") for elt in token_types]
        elif annotate_variable_name and not annotate_variable_position:
            token_types = [elt.replace("var_first_x", "var_x").replace("var_first_y", "var_y").replace("var_second_x", "var_x").replace("var_second_y", "var_y") for elt in token_types]
        elif not annotate_variable_name and annotate_variable_position:
            token_types = [elt.replace("var_first_x", "var_first").replace("var_first_y", "var_first").replace("var_second_x", "var_second").replace("var_second_y", "var_second") for elt in token_types]



        token_type = token_types[-1]


        fillers = []
        roles = []

        if single:
            fillers = fillers + words[-1:]
            roles = roles + [token_type]
        else:
            fillers = fillers + words
            roles = roles + [x + "-" + token_type for x in token_types]

        fillers = fillers + extra_fillers
        roles = roles + extra_roles

        return fillers, roles

    return code_roles














# Functions for parsing a list command in Python
def parse_list_command_gen(token_list):

    categories = []

    prev_cat = None
    for token in token_list:
        category = parse_list_command_gen_step(prev_cat, token)
        prev_cat = category
        categories.append(category)


    first_function_name = None
    second_function_name = None
    third_function_name = None
    first_var = None
    second_var = None
    third_var = None
    for token, category in zip(token_list, categories):
        if category == "function_name":
            if first_function_name is None:
                first_function_name = token
            elif second_function_name is None:
                second_function_name = token
            else:
                third_function_name = token
        if category == "var_lhs":
            if first_var is None:
                first_var = token
            elif second_var is None:
                second_var = token
            else:
                third_var = token



    first_function_seen = False
    second_function_seen = False
    third_function_seen = False
    first_var_seen = False
    second_var_seen = False
    third_var_seen = False
    augmented_categories = []
    for category in categories:
        if category == "def":
            if first_function_seen and second_function_seen:
                augmented_categories.append("third_" + category)
                third_function_seen = True
            elif first_function_seen:
                augmented_categories.append("second_" + category)
                second_function_seen = True
            else:
                augmented_categories.append("first_" + category)
                first_function_seen = True
        elif category.startswith("function_"):
            if first_function_seen and not second_function_seen:
                augmented_categories.append(category.replace("function_", "function_first_" + first_function_name + "_"))
            elif second_function_seen and not third_function_seen:
                augmented_categories.append(category.replace("function_", "function_second_" + second_function_name + "_"))
            else:
                augmented_categories.append(category.replace("function_", "function_third_" + third_function_name + "_"))
        elif category == "var_lhs":
            if not first_var_seen:
                first_var_seen = True
                augmented_categories.append(category.replace("var_", "var_first_" + first_var + "_"))
            elif not second_var_seen:
                second_var_seen = True
                augmented_categories.append(category.replace("var_", "var_second_" + second_var + "_"))
            else:
                third_var_seen = True
                augmented_categories.append(category.replace("var_", "var_third_" + third_var + "_"))
        elif category.startswith("var_"):
            if first_var_seen and not second_var_seen:
                augmented_categories.append(category.replace("var_", "var_first_" + first_var + "_"))
            elif second_var_seen and not third_var_seen:
                augmented_categories.append(category.replace("var_", "var_second_" + second_var + "_"))
            else:
                augmented_categories.append(category.replace("var_", "var_third_" + third_var + "_"))
        else:
            augmented_categories.append(category)

    return augmented_categories



def parse_list_command_gen_step(prev_cat, token_raw):

    token = token_raw.strip()

    if token == "def":
        return "def"

    if prev_cat == "def":
        if token in ["change", "alter", "modify"]:
            return "function_name"

    if prev_cat == "function_name":
        return "function_1"

    if prev_cat.startswith("function_"):
        if token in ["x", "y", "z"]:
            return "var_lhs"
        else:
            parts = prev_cat.split("_")
            index = int(parts[-1])
            parts[-1] = str(index + 1)
            return "_".join(parts)


    if prev_cat == "var_lhs" and token == "=":
        return "var_equals"

    if prev_cat == "var_equals" and token == "":
        return "var_space_after_equals"


    if prev_cat == "var_equals" and '[' in token:
        return "var_open_bracket"

    if prev_cat == "var_space_after_equals" and "[" in token:
        return "var_open_bracket"


    if prev_cat == "var_open_bracket" and (token.lower() != token or token.isdigit()):
        return "var_value0"


    if prev_cat == "var_value0" and ',' in token:
        return "var_comma"

    if prev_cat == "var_value0" and ']' in token:
        return "var_close_bracket"


    if prev_cat == "var_comma" and (token == '"' or token == ''):
        return "var_open_quote_or_space1"


    if prev_cat == "var_open_quote_or_space1" and (token.lower() != token or token.isdigit()):
        return "var_value1"

    if prev_cat == "var_value1" and ']' in token:
        return "var_close_bracket"


    if prev_cat == "var_value1" and ',' in token:
        return "var_comma2"

    if prev_cat == "var_comma2" and (token == '"' or token == ''):
        return "var_open_quote_or_space2"

    if prev_cat == "var_open_quote_or_space2" and (token.lower() != token or token.isdigit()):
        return "var_value2"

    if prev_cat == "var_value2" and ']' in token:
        return "var_close_bracket"


    if prev_cat == "var_close_bracket" and token in ["x", "y", "z"]:
        return "var_lhs"




    if token in ["alter", "change", "modify"] and prev_cat == "var_close_bracket":
        return "call_name_first1_" + token

    if token in ["(change", "(al", "(mod"] and prev_cat.startswith("call_name_first"):
        return "call_name_second1_" + token.replace("(", "")

    if token in ["ter", "ify"] and prev_cat.startswith("call_name_second1"):
        return "call_name_second2_" + token.replace("(", "")


    if token in  ["(change", "(al", "(mod"] and prev_cat.startswith("call_name_second"):
        return "call_name_third1_" + token.replace("(", "")

    if token in ["ter", "ify"] and prev_cat.startswith("call_name_third1"):
        return "call_name_third2_" + token.replace("(", "")



    if prev_cat.startswith("call_name") and token == "(x":
        return "arg_x"

    if prev_cat.startswith("call_name") and token == "(y":
        return "arg_y"

    if prev_cat.startswith("call_name") and token == "(z":
        return "arg_z"

    if token == ")" or token == "))" or token == ")))":
        return "close_paren"

    if token.startswith("<"):
        return token.replace("<", "").replace("|", "").replace(">", "")

    if token == "assistant" or token == "final":
        return token

    print(prev_cat, token)
    15/0





def create_code_gen_roles(prefix_length=24, tokenizer=None, single=False): 

    def code_gen_roles(seq, batch, index_in_batch):

        sentence = batch["input_seq"][index_in_batch]
        trimmed_sentence = []
        for word in sentence:
            if word != 0:
                trimmed_sentence.append(word)
            else:
                break

        trimmed_sentence = trimmed_sentence[prefix_length:]
        fillers = [str(word) for word in trimmed_sentence]
        fillers = [tokenizer.batch_decode([int(filler)], skip_special_tokens=False)[0].strip() for filler in fillers]
        words = fillers[:]

        token_types = parse_list_command_gen(words)

        original_token_types = token_types[:]
        token_type_dict = {}
        for filler, token_type in zip(fillers, original_token_types):
            token_type_dict[token_type.replace("first_", "").replace("second_", "")] = filler

        orig_token_type = token_types[-1]

        token_type = token_types[-1]


        fillers = []
        roles = []

        if single:
            fillers = fillers + words[-1:]
            roles = roles + [token_type]
        else:
            fillers = fillers + words
            roles = roles + [x + "-" + token_type for x in token_types]

        return fillers, roles

    return code_gen_roles



####################################################
# Passive roles (also used for tense reinflection)
####################################################




pr2h = {}
pr2h["obj_adj"] = ["obj_n"]
pr2h["obj_det"] = ["obj_n"]
pr2h["obj_n"] = ["main_v"]
pr2h["obj_pp_adj"] = ["obj_pp_pobj"]
pr2h["obj_pp_det"] = ["obj_pp_pobj"]
pr2h["obj_pp_p"] = ["obj_n", "obj_pp_pobj"]
pr2h["obj_pp_pobj"] = ["obj_pp_p", "obj_n"]
pr2h["obj_rc_comp"] = ["obj_n", "obj_rc_v"]
pr2h["obj_rc_obj_adj"] = ["obj_rc_obj_n"]
pr2h["obj_rc_obj_det"] = ["obj_rc_obj_n"]
pr2h["obj_rc_obj_n"] = ["obj_rc_v"]
pr2h["obj_rc_obj_pp_adj"] = ["obj_rc_obj_pp_pobj"]
pr2h["obj_rc_obj_pp_det"] = ["obj_rc_obj_pp_pobj"]
pr2h["obj_rc_obj_pp_p"] = ["obj_rc_obj_n", "obj_rc_obj_pp_pobj"]
pr2h["obj_rc_obj_pp_pobj"] = ["obj_rc_obj_pp_p", "obj_rc_obj_n"]
pr2h["obj_rc_subj_adj"] = ["obj_rc_subj_n"]
pr2h["obj_rc_subj_det"] = ["obj_rc_subj_n"]
pr2h["obj_rc_subj_n"] = ["obj_rc_v"]
pr2h["obj_rc_subj_pp_adj"] = ["obj_rc_subj_pp_pobj"]
pr2h["obj_rc_subj_pp_det"] = ["obj_rc_subj_pp_pobj"]
pr2h["obj_rc_subj_pp_p"] = ["obj_rc_subj_n", "obj_rc_subj_pp_pobj"]
pr2h["obj_rc_subj_pp_pobj"] = ["obj_rc_subj_n", "obj_rc_subj_pp_p"]
pr2h["obj_rc_v"] = ["obj_n", "obj_rc_comp"]
pr2h["punct"] = ["main_v"]
pr2h["subj_adj"] = ["subj_n"]
pr2h["subj_det"] = ["subj_n"]
pr2h["subj_n"] = ["main_v"]
pr2h["subj_pp_adj"] = ["subj_pp_pobj"]
pr2h["subj_pp_det"] = ["subj_pp_pobj"]
pr2h["subj_pp_pobj"] = ["subj_pp_p", "subj_n"]
pr2h["subj_rc_comp"] = ["subj_n", "subj_rc_v"]
pr2h["subj_rc_obj_adj"] = ["subj_rc_obj_n"]
pr2h["subj_rc_obj_det"] = ["subj_rc_obj_n"]
pr2h["subj_rc_obj_n"] = ["subj_rc_v"]
pr2h["subj_rc_obj_pp_adj"] = ["subj_rc_obj_pp_pobj"]
pr2h["subj_rc_obj_pp_det"] = ["subj_rc_obj_pp_pobj"]
pr2h["subj_rc_obj_pp_p"] = ["subj_rc_obj_pp_pobj", "subj_rc_obj_n"]
pr2h["subj_rc_obj_pp_pobj"] = ["subj_rc_obj_pp_p", "subj_rc_obj_n"]
pr2h["subj_rc_subj_adj"] = ["subj_rc_subj_n"]
pr2h["subj_rc_subj_det"] = ["subj_rc_subj_n"]
pr2h["subj_rc_subj_n"] = ["subj_rc_v"]
pr2h["subj_rc_subj_pp_adj"] = ["subj_rc_subj_pp_pobj"]
pr2h["subj_rc_subj_pp_det"] = ["subj_rc_subj_pp_pobj"]
pr2h["subj_rc_subj_pp_p"] = ["subj_rc_subj_n", "subj_rc_subj_pp_pobj"]
pr2h["subj_rc_subj_pp_pobj"] = ["subj_rc_subj_n", "subj_rc_subj_pp_p"]
pr2h["subj_rc_v"] = ["subj_rc_comp", "subj_n"]


pr_pair2dist = {}
for key in pr2h:
    values = pr2h[key]
    for value in values:
        pr_pair2dist[tuple(sorted([key, value]))] = 1
        pr_pair2dist[tuple(sorted([key, key]))] = 0
        pr_pair2dist[tuple(sorted([value, value]))] = 0

all_keys = list(pr_pair2dist.keys())[:]
for elt1, elt2 in all_keys:

    if pr_pair2dist[(elt1, elt2)] != 1:
        continue

    for elt3, elt4 in all_keys:

        if pr_pair2dist[(elt3, elt4)] != 1:
            continue

        if elt1 == elt3:
            if tuple(sorted([elt2, elt4])) not in pr_pair2dist:
                pr_pair2dist[tuple(sorted([elt2, elt4]))] = 2

        if elt1 == elt4:
            if tuple(sorted([elt2, elt3])) not in pr_pair2dist:
                pr_pair2dist[tuple(sorted([elt2, elt3]))] = 2

        if elt2 == elt3:
            if tuple(sorted([elt1, elt4])) not in pr_pair2dist:
                pr_pair2dist[tuple(sorted([elt1, elt4]))] = 2

        if elt2 == elt4:
            if tuple(sorted([elt1, elt3])) not in pr_pair2dist:
                pr_pair2dist[tuple(sorted([elt1, elt3]))] = 2


all_keys = list(pr_pair2dist.keys())[:]
for elt1, elt2 in all_keys:

    if pr_pair2dist[(elt1, elt2)] != 2:
        continue

    for elt3, elt4 in all_keys:

        if pr_pair2dist[(elt3, elt4)] != 1:
            continue

        if elt1 == elt3:
            if tuple(sorted([elt2, elt4])) not in pr_pair2dist:
                pr_pair2dist[tuple(sorted([elt2, elt4]))] = 3

        if elt1 == elt4:
            if tuple(sorted([elt2, elt3])) not in pr_pair2dist:
                pr_pair2dist[tuple(sorted([elt2, elt3]))] = 3

        if elt2 == elt3:
            if tuple(sorted([elt1, elt4])) not in pr_pair2dist:
                pr_pair2dist[tuple(sorted([elt1, elt4]))] = 3

        if elt2 == elt4:
            if tuple(sorted([elt1, elt3])) not in pr_pair2dist:
                pr_pair2dist[tuple(sorted([elt1, elt3]))] = 3


word2pos_passive = {}
fi_list = ["passive/cfg.txt", "tense/cfg.txt"]
for fi_name in fi_list:
    fi = open(fi_name, "r")
    for line in fi:
        parts = line.strip().split()
        if len(parts) >= 3:
            words = parts[2:]
            for word in words:
                word2pos_passive[word] = parts[1]
    fi.close()



def parse_passive(words):

    roles = []
    prev_seq = []
    pos_tags = []
    for word in words:
        if word.lower() in word2pos_passive:
            pos_tags.append(word2pos_passive[word.lower()].replace("Nsg", "N").replace("Npl", "N").replace("Vsg", "V").replace("Vpl", "V"))
        else:
            pos_tags.append(word)

    for word in pos_tags:
        roles.append(parse_passive_step(word, roles, prev_seq))
        prev_seq.append(word)

    return roles



def parse_passive_step(word, prev_roles, prev_seq):

    role = None
    if prev_roles == [] and word == "Det":
        role = "subj_det"
        return role

    if prev_roles[-1] == "subj_det" or prev_roles[-1] == "subj_adj":
        if word == "Adj":
            role = "subj_adj"

        if word == "N":
            role = "subj_n"

    if (prev_roles[-1] == "subj_n" or prev_roles[-1] == "subj_pp_p") and word == "P":
        role = "subj_pp_p"



    if prev_roles[-1] == "subj_pp_p" and word == "Det":
        role = "subj_pp_det"

    if prev_roles[-1] == "subj_pp_det" or prev_roles[-1] == "subj_pp_adj":
        if word == "Adj":
            role = "subj_pp_adj"

        if word == "N":
            role = "subj_pp_pobj"

    if (prev_roles[-1] == "subj_n" or prev_roles[-1] == "subj_pp_pobj") and word == "Comp":
        role = "subj_rc_comp"

    if (prev_roles[-1] == "subj_n" or prev_roles[-1] == "subj_pp_pobj") and word == "V":
        role = "main_v"

    if prev_roles[-1] == "subj_rc_comp":
        if word == "V":
            role = "subj_rc_v"
        if word == "Det":
            role = "subj_rc_subj_det"


    if prev_roles[-1] == "subj_rc_subj_det" or prev_roles[-1] == "subj_rc_subj_adj":
        if word == "Adj":
            role = "subj_rc_subj_adj"

        if word == "N":
            role = "subj_rc_subj_n"


    if (prev_roles[-1] == "subj_rc_subj_n" or prev_roles[-1] == "subj_rc_subj_pp_p") and word == "P":
        role = "subj_rc_subj_pp_p"

    if prev_roles[-1] == "subj_rc_subj_pp_p" and word == "Det":
        role = "subj_rc_subj_pp_det"

    if prev_roles[-1] == "subj_rc_subj_pp_det" or prev_roles[-1] == "subj_rc_subj_pp_adj":
        if word == "Adj":
            role = "subj_rc_subj_pp_adj"

        if word == "N":
            role = "subj_rc_subj_pp_pobj"




    if (prev_roles[-1] == "subj_rc_subj_n" or prev_roles[-1] == "subj_rc_subj_pp_pobj") and word == "V":
        role = "subj_rc_v"

    if prev_roles[-1] == "subj_rc_v":
        if word == "Det":
            role = "subj_rc_obj_det"

        if word == "V":
            role = "main_v"

    if prev_roles[-1] == "subj_rc_obj_det" or prev_roles[-1] == "subj_rc_obj_adj":
        if word == "N":
            role = "subj_rc_obj_n"

        if word == "Adj":
            role = "subj_rc_obj_adj"


    if (prev_roles[-1] == "subj_rc_obj_n" or prev_roles[-1] == "subj_rc_obj_pp_p") and word == "P":
        role = "subj_rc_obj_pp_p"

    if prev_roles[-1] == "subj_rc_obj_pp_p" and word == "Det":
        role = "subj_rc_obj_pp_det"

    if prev_roles[-1] == "subj_rc_obj_pp_det" or prev_roles[-1] == "subj_rc_obj_pp_adj":
        if word == "Adj":
            role = "subj_rc_obj_pp_adj"

        if word == "N":
            role = "subj_rc_obj_pp_pobj"






    if (prev_roles[-1] == "subj_rc_obj_n" or prev_roles[-1] == "subj_rc_obj_pp_pobj") and word == "V":
        role = "main_v"



    if prev_roles[-1] == "main_v" and word == "Det":
        role = "obj_det"
        return role

    if prev_roles[-1] == "obj_det" or prev_roles[-1] == "obj_adj":
        if word == "Adj":
            role = "obj_adj"

        if word == "N":
            role = "obj_n"


    if (prev_roles[-1] == "obj_n" or prev_roles[-1] == "obj_pp_p") and word == "P":
        role = "obj_pp_p"

    if prev_roles[-1] == "obj_pp_p" and word == "Det":
        role = "obj_pp_det"

    if prev_roles[-1] == "obj_pp_det" or prev_roles[-1] == "obj_pp_adj":
        if word == "Adj":
            role = "obj_pp_adj"

        if word == "N":
            role = "obj_pp_pobj"






    if (prev_roles[-1] == "obj_n" or prev_roles[-1] == "obj_pp_pobj") and word == "Comp":
        role = "obj_rc_comp"

    if (prev_roles[-1] == "obj_n" or prev_roles[-1] == "obj_pp_pobj") and word == "Punct":
        role = "punct"

    if prev_roles[-1] == "obj_rc_comp":
        if word == "V":
            role = "obj_rc_v"
        if word == "Det":
            role = "obj_rc_subj_det"

    if prev_roles[-1] == "obj_rc_subj_det" or prev_roles[-1] == "obj_rc_subj_adj":
        if word == "Adj":
            role = "obj_rc_subj_adj"

        if word == "N":
            role = "obj_rc_subj_n"



    if (prev_roles[-1] == "obj_rc_subj_n" or prev_roles[-1] == "obj_rc_subj_pp_p") and word == "P":
        role = "obj_rc_subj_pp_p"

    if prev_roles[-1] == "obj_rc_subj_pp_p" and word == "Det":
        role = "obj_rc_subj_pp_det"

    if prev_roles[-1] == "obj_rc_subj_pp_det" or prev_roles[-1] == "obj_rc_subj_pp_adj":
        if word == "Adj":
            role = "obj_rc_subj_pp_adj"

        if word == "N":
            role = "obj_rc_subj_pp_pobj"




    if (prev_roles[-1] == "obj_rc_subj_n" or prev_roles[-1] == "obj_rc_subj_pp_pobj") and word == "V":
        role = "obj_rc_v"

    if prev_roles[-1] == "obj_rc_v":
        if word == "Det":
            role = "obj_rc_obj_det"

        if word == "Punct":
            role = "punct"

    if prev_roles[-1] == "obj_rc_obj_det" or prev_roles[-1] == "obj_rc_obj_adj":
        if word == "N":
            role = "obj_rc_obj_n"

        if word == "Adj":
            role = "obj_rc_obj_adj"


    if (prev_roles[-1] == "obj_rc_obj_n" or prev_roles[-1] == "obj_rc_obj_pp_p") and word == "P":
        role = "obj_rc_obj_pp_p"

    if prev_roles[-1] == "obj_rc_obj_pp_p" and word == "Det":
        role = "obj_rc_obj_pp_det"

    if prev_roles[-1] == "obj_rc_obj_pp_det" or prev_roles[-1] == "obj_rc_obj_pp_adj":
        if word == "Adj":
            role = "obj_rc_obj_pp_adj"

        if word == "N":
            role = "obj_rc_obj_pp_pobj"


    if (prev_roles[-1] == "obj_rc_obj_n" or prev_roles[-1] == "obj_rc_obj_pp_pobj") and word == "Punct":
        role = "punct"


    if word in ["<|end|>", "<|start|>", "assistant", "<|channel|>", "final"]:
        role = "formatting"


    if role is None:
        logging.info(word)
        logging.info(prev_roles)
        logging.info(prev_seq)
        logging.info("")
        15/0

    return role







def create_passive_roles(tokenizer=None, prefix_length=24, bidirectional=False, maxhops=None, linhops=False, linhopsonly=False):

    def passive_roles(seq, batch, index_in_batch):

        sentence = batch["input_seq"][index_in_batch]
        fillers = []
        for word in sentence:
            if word != 0:
                fillers.append(word)
            else:
                break

        fillers = fillers[prefix_length:]
        fillers = [tokenizer.batch_decode([filler], skip_special_tokens=False)[0].strip() for filler in fillers]
        syntax_positions = parse_passive(fillers)

        current_role = syntax_positions[-1]

        if maxhops is None:
            roles = [elt + "-" + current_role for elt in syntax_positions]

        else:
            role_pairs = [(elt, current_role) for elt in syntax_positions]

            to_use_fillers = [fillers[-1]]
            to_use_roles = [role_pairs[-1]]
            for index, (filler, role_pair) in enumerate(zip(fillers[:-1], role_pairs[:-1])):
                to_add = False

                if linhops and (index >= len(fillers) - 1 - maxhops):
                    to_add = True
                else:
                    if not linhopsonly:
                        role_pair_tuple = tuple(sorted(list(role_pair)))
                        if role_pair_tuple in pr_pair2dist:
                            if pr_pair2dist[role_pair_tuple] <= maxhops:
                                to_add = True

                if to_add:
                    to_use_fillers.append(filler)
                    to_use_roles.append(role_pair)

            fillers = to_use_fillers[:]
            roles = [elt[0] + "-" + elt[1] for elt in to_use_roles]



        if not bidirectional:
            fillers = [fillers[-1]]
            roles = [roles[-1]]


        return fillers, roles

    return passive_roles




####################################################
# Subj-aux roles
####################################################


word2pos_subjaux = {}
fi = open("subjaux/cfg.txt", "r")
for line in fi:
    parts = line.strip().split()
    if len(parts) >= 3:
        words = parts[2:]
        for word in words:
            word2pos_subjaux[word] = parts[1]
fi.close()


def parse_subjaux(words):

    roles = []
    prev_seq = []
    pos_tags = []
    for word in words:
        if word.lower() in word2pos_subjaux:
            pos_tags.append(word2pos_subjaux[word.lower()])
        else:
            pos_tags.append(word)

    for word in pos_tags:
        roles.append(parse_subjaux_step(word, roles, prev_seq))
        prev_seq.append(word)

    return roles


def parse_subjaux_step(word, prev_roles, prev_seq):

    role = None
    if prev_roles == [] and word == "Det":
        role = "subj_det"
        return role

    if prev_roles[-1] == "subj_det" or prev_roles[-1] == "subj_adj":
        if word == "Adj":
            role = "subj_adj"

        if word == "N":
            role = "subj_n"



    if (prev_roles[-1] == "subj_n" or prev_roles[-1] == "subj_pp_p") and word == "P":
        role = "subj_pp_p"

    if prev_roles[-1] == "subj_pp_p" and word == "Det":
        role = "subj_pp_det"

    if prev_roles[-1] == "subj_pp_det" or prev_roles[-1] == "subj_pp_adj":
        if word == "Adj":
            role = "subj_pp_adj"

        if word == "N":
            role = "subj_pp_pobj"




    if (prev_roles[-1] == "subj_n" or prev_roles[-1] == "subj_pp_pobj") and word == "Comp":
        role = "subj_rc_comp"

    if (prev_roles[-1] == "subj_n" or prev_roles[-1] == "subj_pp_pobj") and word == "Aux":
        role = "main_aux"

    if prev_roles[-1] == "main_aux" and word == "V":
        role = "main_v"

    if prev_roles[-1] == "subj_rc_comp":
        if word == "Aux":
            role = "subj_rc_aux"
        if word == "Det":
            role = "subj_rc_subj_det"

    if prev_roles[-1] == "subj_rc_aux" and word == "V":
        role = "subj_rc_v"

    if prev_roles[-1] == "subj_rc_subj_det" or prev_roles[-1] == "subj_rc_subj_adj":
        if word == "Adj":
            role = "subj_rc_subj_adj"

        if word == "N":
            role = "subj_rc_subj_n"





    if (prev_roles[-1] == "subj_rc_subj_n" or prev_roles[-1] == "subj_rc_subj_pp_p") and word == "P":
        role = "subj_rc_subj_pp_p"

    if prev_roles[-1] == "subj_rc_subj_pp_p" and word == "Det":
        role = "subj_rc_subj_pp_det"

    if prev_roles[-1] == "subj_rc_subj_pp_det" or prev_roles[-1] == "subj_rc_subj_pp_adj":
        if word == "Adj":
            role = "subj_rc_subj_pp_adj"

        if word == "N":
            role = "subj_rc_subj_pp_pobj"





    if (prev_roles[-1] == "subj_rc_subj_n" or prev_roles[-1] == "subj_rc_subj_pp_pobj") and word == "Aux":
        role = "subj_rc_aux"

    if prev_roles[-1] == "subj_rc_aux" and word == "V":
        role = "subj_rc_v"

    if prev_roles[-1] == "subj_rc_v":
        if word == "Det":
            role = "subj_rc_obj_det"

        if word == "Aux":
            role = "main_aux"

    if prev_roles[-1] == "subj_rc_obj_det" or prev_roles[-1] == "subj_rc_obj_adj":
        if word == "N":
            role = "subj_rc_obj_n"

        if word == "Adj":
            role = "subj_rc_obj_adj"



    if (prev_roles[-1] == "subj_rc_obj_n" or prev_roles[-1] == "subj_rc_obj_pp_p") and word == "P":
        role = "subj_rc_obj_pp_p"

    if prev_roles[-1] == "subj_rc_obj_pp_p" and word == "Det":
        role = "subj_rc_obj_pp_det"

    if prev_roles[-1] == "subj_rc_obj_pp_det" or prev_roles[-1] == "subj_rc_obj_pp_adj":
        if word == "Adj":
            role = "subj_rc_obj_pp_adj"

        if word == "N":
            role = "subj_rc_obj_pp_pobj"





    if (prev_roles[-1] == "subj_rc_obj_n" or prev_roles[-1] == "subj_rc_obj_pp_pobj") and word == "Aux":
        role = "main_aux"



    if prev_roles[-1] == "main_v" and word == "Det":
        role = "obj_det"
        return role

    if prev_roles[-1] == "obj_det" or prev_roles[-1] == "obj_adj":
        if word == "Adj":
            role = "obj_adj"

        if word == "N":
            role = "obj_n"


    if (prev_roles[-1] == "obj_n" or prev_roles[-1] == "obj_pp_p") and word == "P":
        role = "obj_pp_p"

    if prev_roles[-1] == "obj_pp_p" and word == "Det":
        role = "obj_pp_det"

    if prev_roles[-1] == "obj_pp_det" or prev_roles[-1] == "obj_pp_adj":
        if word == "Adj":
            role = "obj_pp_adj"

        if word == "N":
            role = "obj_pp_pobj"





    if (prev_roles[-1] == "obj_n" or prev_roles[-1] == "obj_pp_pobj") and word == "Comp":
        role = "obj_rc_comp"

    if (prev_roles[-1] == "obj_n" or prev_roles[-1] == "obj_pp_pobj") and word == "Punct":
        role = "punct"

    if prev_roles[-1] == "obj_rc_comp":
        if word == "Aux":
            role = "obj_rc_aux"
        if word == "Det":
            role = "obj_rc_subj_det"

    if prev_roles[-1] == "obj_rc_aux" and word == "V":
        role = "obj_rc_v"

    if prev_roles[-1] == "obj_rc_subj_det" or prev_roles[-1] == "obj_rc_subj_adj":
        if word == "Adj":
            role = "obj_rc_subj_adj"

        if word == "N":
            role = "obj_rc_subj_n"




    if (prev_roles[-1] == "obj_rc_subj_n" or prev_roles[-1] == "obj_rc_subj_pp_p") and word == "P":
        role = "obj_rc_subj_pp_p"

    if prev_roles[-1] == "obj_rc_subj_pp_p" and word == "Det":
        role = "obj_rc_subj_pp_det"

    if prev_roles[-1] == "obj_rc_subj_pp_det" or prev_roles[-1] == "obj_rc_subj_pp_adj":
        if word == "Adj":
            role = "obj_rc_subj_pp_adj"

        if word == "N":
            role = "obj_rc_subj_pp_pobj"



    if (prev_roles[-1] == "obj_rc_subj_n" or prev_roles[-1] == "obj_rc_subj_pp_pobj") and word == "Aux":
        role = "obj_rc_aux"

    if prev_roles[-1] == "obj_rc_v":
        if word == "Det":
            role = "obj_rc_obj_det"

        if word == "Punct":
            role = "punct"

    if prev_roles[-1] == "obj_rc_obj_det" or prev_roles[-1] == "obj_rc_obj_adj":
        if word == "N":
            role = "obj_rc_obj_n"

        if word == "Adj":
            role = "obj_rc_obj_adj"





    if (prev_roles[-1] == "obj_rc_obj_n" or prev_roles[-1] == "obj_rc_obj_pp_p") and word == "P":
        role = "obj_rc_obj_pp_p"

    if prev_roles[-1] == "obj_rc_obj_pp_p" and word == "Det":
        role = "obj_rc_obj_pp_det"

    if prev_roles[-1] == "obj_rc_obj_pp_det" or prev_roles[-1] == "obj_rc_obj_pp_adj":
        if word == "Adj":
            role = "obj_rc_obj_pp_adj"

        if word == "N":
            role = "obj_rc_obj_pp_pobj"




    if (prev_roles[-1] == "obj_rc_obj_n" or prev_roles[-1] == "obj_rc_obj_pp_pobj") and word == "Punct":
        role = "punct"


    if word in ["<|end|>", "<|start|>", "assistant", "<|channel|>", "final"]:
        role = "formatting"


    if role is None:
        logging.info(word)
        logging.info(prev_roles)
        logging.info(prev_seq)
        logging.info("")
        15/0

    return role







def create_subjaux_roles(tokenizer=None, prefix_length=24, bidirectional=False):

    def subjaux_roles(seq, batch, index_in_batch):

        sentence = batch["input_seq"][index_in_batch]
        fillers = []
        for word in sentence:
            if word != 0:
                fillers.append(word)
            else:
                break

        fillers = fillers[prefix_length:]

        fillers = [tokenizer.batch_decode([filler], skip_special_tokens=False)[0].strip() for filler in fillers]
        syntax_positions = parse_subjaux(fillers)

        original_fillers = fillers[:]

        current_role = syntax_positions[-1]

        roles = [elt + "-" + current_role for elt in syntax_positions]

        if not bidirectional:
            fillers = [fillers[-1]]
            roles = [roles[-1]]

        return fillers, roles

    return subjaux_roles







if __name__ == "__main__":


    
    
    sentence = "The careful painter who the journalist introduced refuted the polite politician."
    sentence = "When the popular baker helped the tourist, the captain hired the famous detective."
    print(dep_parse(sentence))

    seq2roles = create_path2rootnoroot_var_roles()
    batch = {}
    batch["sentence"] = [sentence]
    print(sentence)
    print(seq2roles(None, batch, 0))
    
    15/0
    
    seq2roles = create_sort_roles()
    seq = ["Q", "M", "V", "A", "Z"]
    print(seq2roles(seq, None, None))
    15/0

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







