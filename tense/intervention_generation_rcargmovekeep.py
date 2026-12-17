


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

    if "who" not in words:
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


    ind_rc_detn = []
    inside_rcarg = False
    this_tuple = []
    for index, role in enumerate(roles):
        if inside_rcarg:
            if (("rc" in role and role.endswith("_v")) or ("rc" not in role)):
                ind_rc_detn.append(this_tuple)
                this_tuple = []
                inside_rcarg = False
            else:
                this_tuple.append(index)
        if not inside_rcarg and "rc" in role and role.endswith("_det"):
            this_tuple.append(index)
            inside_rcarg = True


    if len(ind_rc_detn) == 0:
        continue


    np_to_move = random.choice(ind_rc_detn)
    pairs_to_replace = []
    pairs_to_insert = []

    for index in np_to_move:
        filler = fillers[index]
        if filler in p2p:
            filler = p2p[filler]
        current_role = roles[index]

        new_role = current_role[:]
        if "rc_subj" in new_role:
            new_role = new_role.replace("rc_subj", "rc_obj")
        elif "rc_obj" in new_role:
            new_role = new_role.replace("rc_obj", "rc_subj")
        else:
            15/0

        pairs_to_replace.append("(" + current_role + "," + filler + ")")
        pairs_to_insert.append("(" + new_role + "," + filler + ")")


    if sentence not in sentences_dict:
        sentences_dict[sentence] = 1
        split_sentence = sentence.replace(".", " .").replace(",", " ,").split()
        #The baker near the composer who the polite painter next to the intern avoided introduced the spy in front of the author who the happy musician hired.   
        #The baker near the composer who intern the polite painter next to the avoided introduced the spy in front of the author who the happy musician hired .
        if "rc_subj" in current_role:
            new_sentence = split_sentence[:np_to_move[0]] + split_sentence[np_to_move[-1]+1:np_to_move[-1]+2] + split_sentence[np_to_move[0]:np_to_move[-1]+1] + split_sentence[np_to_move[-1]+2:]
        #The helpful doctor in front of the polite mayor helped the photographer who the careful advised governor .
        else:
            new_sentence = split_sentence[:np_to_move[0]-1] + split_sentence[np_to_move[0]:np_to_move[-1]+1] + split_sentence[np_to_move[0]-1:np_to_move[0]] + split_sentence[np_to_move[-1]+1:]
        new_sentence_naive = " ".join(new_sentence).replace(" .", ".")

        new_sentence_updated = []

        pos_tags = sent2pos([word.lower() for word in new_sentence])
        new_sentence_updated = correct_number(new_sentence, pos_tags)
        #for index, (word, pos_tag) in enumerate(zip(new_sentence, pos_tags)):
        #    mismatch = False
        #    if pos_tag == "Vsg":
        #        if pos_tags[index-1] == "Comp":
        #            if pos_tags[index-2] == "Npl":
        #                mismatch = True
        #    if pos_tag == "Vpl":
        #        if pos_tags[index-1] == "Comp":
        #            if pos_tags[index-2] == "Nsg":
        #                mismatch = True
        #    
        #    if mismatch:
        #        new_sentence_updated.append(toggle_number(word))
        #    else:
        #        new_sentence_updated.append(word)


        new_sentence = " ".join(new_sentence_updated).replace(" .", ".")

        if new_sentence == new_sentence_naive:
            sentences.append([to_past(sentence), to_past(sentence), sentence, to_past(new_sentence), new_sentence, ";".join(pairs_to_replace), ";".join(pairs_to_insert)])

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



fo = open("base_sentences/interventions.rcargmovekeep", "w")
fo_eval = open("base_sentences/interventions_eval.rcargmovekeep", "w")

fo.write("sentence\ttarget_seq\tanswer\tnew_sentence\tnew_answer\tfr_pairs_old\tfr_pairs_new\n")
fo_eval.write("sentence\ttarget_seq\tanswer\n")
for line in sentences:
    fo.write("\t".join(line) + "\n")
    fo_eval.write(line[3] + "\t" + line[3] + "\t" + line[4] + "\n")
fo.close()
fo_eval.close()




