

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

    count_pp = 0
    for word in words:
        if word in ["by", "near", "next", "in", "behind", "across"]:
            count_pp += 1

    if count_pp == 0:
        continue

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


    inside_pp = False
    ind_pp = []
    this_tuple = []
    for index, role in enumerate(roles):
        if inside_pp:
            if "pp" not in role:
                ind_pp.append(this_tuple)
                this_tuple = []
                inside_pp = False
            else:
                this_tuple.append(index)
        if not inside_pp and "pp" in role:
            this_tuple.append(index)
            inside_pp = True


    if len(ind_pp) == 0:
        continue


    ends_of_non_pp_nps = []
    for index, role in enumerate(roles):
        if role.endswith("_n") and not roles[index+1].endswith("_p"):
            # Excludes pobjs intentionally
            ends_of_non_pp_nps.append(index)
        #elif role.endswith("_rc_v") and (roles[index+1].endswith("_v") or roles[index+1].endswith("_punct")):
        #    ends_of_non_pp_nps.append(index)

    pp_to_move = random.choice(ind_pp)

    old_position = pp_to_move[0]
    if len(ends_of_non_pp_nps) == 0:
        continue

    new_position = random.choice(ends_of_non_pp_nps)
    new_noun_role = roles[new_position].replace("_n", "")
    #if new_noun_role == "subj_rc_v":
    #    new_noun_role = "subj"
    if new_noun_role.endswith("_v"):
        print(new_noun_role)
        19/0
    print(new_noun_role)
    current_noun_role = roles[old_position].replace("_pp_p", "")
    print(current_noun_role)
    print("")
    #17/0

    pairs_to_replace = []
    pairs_to_insert = []

    for index in pp_to_move:
        filler = fillers[index]
        if filler in p2p:
            filler = p2p[filler]
        current_role = roles[index]

        new_role = current_role[:].replace("pobj", "TEMP").replace(current_noun_role, new_noun_role).replace("TEMP", "pobj")

        pairs_to_replace.append("(" + current_role + "," + filler + ")")
        pairs_to_insert.append("(" + new_role + "," + filler + ")")

    if sentence not in sentences_dict:
        sentences_dict[sentence] = 1
        split_sentence = sentence.replace(".", " .").replace(",", " ,").split()
        if new_position > old_position:
            new_sentence = split_sentence[:pp_to_move[0]] + split_sentence[pp_to_move[-1]+1:new_position+1] + split_sentence[pp_to_move[0]:pp_to_move[-1]+1] + split_sentence[new_position+1:]
        else:
            new_sentence = split_sentence[:new_position+1] + split_sentence[pp_to_move[0]:pp_to_move[-1]+1] + split_sentence[new_position+1:pp_to_move[0]] + split_sentence[pp_to_move[-1]+1:]


        word_prev_orig = split_sentence[pp_to_move[0]-1]
        word_prev_new = split_sentence[new_position]

        if word2pos[word_prev_orig] == word2pos[word_prev_new]:
            new_sentence = " ".join(new_sentence).replace(" .", ".")
            sentences.append([to_past(sentence), to_past(sentence), sentence, to_past(new_sentence), new_sentence, ";".join(pairs_to_replace), ";".join(pairs_to_insert)])
        else:
            print(" ".join(new_sentence))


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



fo = open("base_sentences/interventions.ppmove", "w")
fo_eval = open("base_sentences/interventions_eval.ppmove", "w")

fo.write("sentence\ttarget_seq\tanswer\tnew_sentence\tnew_answer\tfr_pairs_old\tfr_pairs_new\n")
fo_eval.write("sentence\ttarget_seq\tanswer\n")
for line in sentences:
    fo.write("\t".join(line) + "\n")
    fo_eval.write(line[3] + "\t" + line[3] + "\t" + line[4] + "\n")
fo.close()
fo_eval.close()






