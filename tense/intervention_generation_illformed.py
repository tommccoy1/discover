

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

settings = [
            ["rcfront", ["Det", "Nsg", "Comp", "Det", "Adj", "Nsg", "Vsg", "Vsg", "Det", "Nsg"], "subj_rc_subj_adj", "obj_adj", 4, 9,
                        [2, 6], "obj_adj", "obj_rc_obj_adj",
                ],

            ["rcback", ["Det", "Nsg", "Comp", "Det", "Nsg", "Vsg", "Vsg", "Det", "Adj", "Nsg"], "obj_adj", "subj_rc_subj_adj", 8, 4,
                       [2, 5], "obj_rc_obj_adj", "obj_adj",
                ],

            ["ppfront", ["Det", "Nsg", "P", "Det", "Adj", "Nsg", "Vsg", "Det", "Nsg"], "subj_pp_adj", "obj_adj", 4, 8,
                        [2, 6], "obj_adj", "obj_pp_adj",
                ],

            ["ppback", ["Det", "Nsg", "P", "Det", "Nsg", "Vsg", "Det", "Adj", "Nsg"], "obj_adj", "subj_pp_adj", 7, 4,
                       [2, 5], "obj_pp_adj", "obj_adj",
                ],
        ]


for filename, template, orig_role, new_role, adj_to_move, new_position, [swap1, swap2], orig_role2, new_role2 in settings:

    sentences = []
    sentences_swap = []
    sentences_dict = {}

    vocab = {}


    while len(sentences) < n_interventions:

        sentence = [generate(cfg, start=pos).lower() for pos in template]
        sentence_swap = sentence[:swap1] + [sentence[swap2]] + sentence[swap1+1:swap2] + [sentence[swap1]] + sentence[swap2+1:]
        sentence = " ".join(sentence) + "."
        sentence_swap = " ".join(sentence_swap) + "."

        words = sentence.lower().replace(".", "").replace(",", "").split()
        content_words = []
        count_long_preps = 0
        for word in words:
            vocab[word] = 1
            if word not in ["the", "who", ".", "by", "near", "next", "to", "in", "front", "of", "behind", "across", "from"]:
                content_words.append(word)
            if word in ["next", "to", "in", "front", "of", "across", "from"]:
                count_long_preps += 1

        if count_long_preps > 0:
            continue

        if len(list(set(content_words))) != len(content_words):
            # No repeats of content words
            continue

        fillers, roles = seq2roles(sentence.replace(".", " .").replace(",", " ,").split(), None, None, pretokenized=True)
        roles = [elt.split("-")[0].replace("0_", "") for elt in roles]

        this_adj = fillers[adj_to_move]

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
            sentences.append([to_past(sentence), to_past(sentence), sentence.capitalize(), to_past(new_sentence), new_sentence.capitalize(), "(" + orig_role + "," + this_adj + ")", "(" + new_role + "," + this_adj + ")"])



            split_sentence_swap = sentence_swap.replace(".", " .").replace(",", " ,").split()
            if adj_to_move < new_position:
                new_sentence_swap = split_sentence_swap[:adj_to_move] + split_sentence_swap[adj_to_move+1:new_position] + [split_sentence_swap[adj_to_move]] + split_sentence_swap[new_position:]
            else:
                new_sentence_swap = split_sentence_swap[:new_position] + [split_sentence_swap[adj_to_move]] + split_sentence_swap[new_position:adj_to_move] + split_sentence_swap[adj_to_move+1:]
            new_sentence_swap = " ".join(new_sentence_swap).replace(" .", ".")
            sentences_swap.append([to_past(sentence_swap), to_past(sentence_swap), sentence_swap.capitalize(), to_past(new_sentence_swap), new_sentence_swap.capitalize(), "(" + orig_role2 + "," + this_adj + ")", "(" + new_role2 + "," + this_adj + ")"])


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


    for name, sentence_list in [(filename + "1", sentences), (filename + "2", sentences_swap)]:

        fo = open("base_sentences/interventions." + name, "w")
        fo_eval = open("base_sentences/interventions_eval." + name, "w")

        fo.write("sentence\ttarget_seq\tanswer\tnew_sentence\tnew_answer\tfr_pairs_old\tfr_pairs_new\n")
        fo_eval.write("sentence\ttarget_seq\tanswer\n")
        for line in sentence_list:
            fo.write("\t".join(line) + "\n")
            fo_eval.write(line[3] + "\t" + line[3] + "\t" + line[4] + "\n")
        fo.close()
        fo_eval.close()




