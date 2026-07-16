

import random
from random import shuffle

import argparse

from cfg_gen import *
from to_past import *
from role_assignment_functions import create_passive_roles

from transformers import AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--prefix", help="prefix of file to save the sequences to", type=str, default="base_sentences/sentences")
parser.add_argument("--cfg", help="file containing the CFG that defines the grammar to sample from", type=str, default="cfg.txt")
args = parser.parse_args()


cfg = fi_to_cfg(args.cfg)


seq2roles = create_passive_roles(bidirectional=True)


n_interventions = 100

sentences = []
sentences_dict = {}

vocab = {}


while len(sentences) < n_interventions:

    sentence = generate(cfg)
    words = sentence.lower().replace(".", "").replace(",", "").split()
    content_words = []
    for word in words:
        vocab[word] = 1
        if word not in ["the", "who", ".", "by", "near", "next", "to", "in", "front", "of", "behind", "across", "from"]:
            content_words.append(word)

    if len(list(set(content_words))) != len(content_words):
        # No repeats of content words
        continue

    fillers, roles = seq2roles(sentence.replace(".", " .").replace(",", " ,").split(), None, None, pretokenized=True)
    roles = [elt.split("-")[0].replace("0_", "") for elt in roles]

    poses = sent2pos(sentence.lower().replace(".", " .").replace(",", " ,").split())
    ind_adj = []
    ind_n = []
    for index, pos in enumerate(poses):
        if pos == "Adj":
            ind_adj.append(index)
        elif pos in ["Nsg", "Npl"]:
            ind_n.append(index)

    if len(ind_adj) == 0:
        continue

    adj_to_move = random.choice(ind_adj)
    new_position = random.choice(ind_n)
    if new_position - 1 in ind_adj:
        continue

    this_adj = fillers[adj_to_move]
    current_role = roles[adj_to_move]

    orig_role = roles[new_position][:]
    new_role = roles[new_position].replace("n", "adj").replace("pobj", "adj")
    if new_role == orig_role:
        print(orig_role)
        15/0


    if sentence not in sentences_dict:
        sentences_dict[sentence] = 1
        split_sentence = sentence.replace(".", " .").replace(",", " ,").split()
        if adj_to_move < new_position:
            new_sentence = split_sentence[:adj_to_move] + split_sentence[adj_to_move+1:new_position] + [split_sentence[adj_to_move]] + split_sentence[new_position:]
        else:
            new_sentence = split_sentence[:new_position] + [split_sentence[adj_to_move]] + split_sentence[new_position:adj_to_move] + split_sentence[adj_to_move+1:]
        new_sentence = " ".join(new_sentence).replace(" .", ".")
        sentences.append([to_past(sentence), to_past(sentence), sentence, to_past(new_sentence), new_sentence, "(" + current_role + "," + this_adj + ")", "(" + new_role + "," + this_adj + ")"])

        if len(sentences) % 10000 == 0:
            print(len(sentences))



# Check if vocab is all 1 token
model_name = "openai/gpt-oss-20b"
tokenizer = AutoTokenizer.from_pretrained(model_name)

for word in vocab:
    tokens = tokenizer([" " + word], return_tensors="pt")["input_ids"][0].tolist()
    if len(tokens) > 1:
        print(word)
        print(tokens)
        print(" ")



fo = open("base_sentences/interventions.adjmove", "w")
fo_eval = open("base_sentences/interventions_eval.adjmove", "w")

fo.write("sentence\ttarget_seq\tanswer\tnew_sentence\tnew_answer\tfr_pairs_old\tfr_pairs_new\n")
fo_eval.write("sentence\ttarget_seq\tanswer\n")
for line in sentences:
    fo.write("\t".join(line) + "\n")
    fo_eval.write(line[3] + "\t" + line[3] + "\t" + line[4] + "\n")
fo.close()
fo_eval.close()





