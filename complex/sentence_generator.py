


import random
from random import shuffle

import argparse

from dep_parse import dep_string
from const_parse import const_parse
from cfg_gen import *

parser = argparse.ArgumentParser()
parser.add_argument("--prefix", help="prefix of file to save the sequences to", type=str, default="data/sentences")
parser.add_argument("--cfg", help="file containing the CFG that defines the grammar to sample from", type=str, default="cfg.txt")
args = parser.parse_args()

def remove_excess_spaces(sentence):
    if "  " in sentence:
        return remove_excess_spaces(sentence.replace("  ", " "))
    else:
        return sentence

def format_sentence(sentence):
    new_sentence = sentence.strip().lower()
    new_sentence = new_sentence.replace(".", " . ").replace(",", " , ")
    new_sentence = remove_excess_spaces(new_sentence).strip()

    return new_sentence


cfg = fi_to_cfg(args.cfg)



n_train = 200000
n_valid = 5000
n_test = 5000

sentences = []
sentences_dict = {}

while len(sentences) < n_train + n_valid + n_test:
   
    sentence = generate(cfg)

    target_seq = format_sentence(sentence)
    dep = dep_string(target_seq)
    const = const_parse(target_seq, "expanded_cfg.txt")

    if sentence not in sentences_dict:
        sentences_dict[sentence] = 1
        sentences.append([sentence, target_seq, const, dep])

        if len(sentences) % 10000 == 0:
            print(len(sentences))

shuffle(sentences)

train_set = sentences[:n_train]
valid_set = sentences[n_train:n_train+n_valid]
test_set = sentences[n_train+n_valid:]

fo_train = open(args.prefix + ".train", "w")
fo_valid = open(args.prefix + ".valid", "w")
fo_test = open(args.prefix + ".test", "w")


fo_train.write("sentence\ttarget_seq\tconst_parse\tlinearized_dep_tree\n")
for line in train_set:
    fo_train.write("\t".join(line) + "\n")

fo_valid.write("sentence\ttarget_seq\tconst_parse\tlinearized_dep_tree\n")
for line in valid_set:
    fo_valid.write("\t".join(line) + "\n") 

fo_test.write("sentence\ttarget_seq\tconst_parse\tlinearized_dep_tree\n")
for line in test_set:
    fo_test.write("\t".join(line) + "\n") 


