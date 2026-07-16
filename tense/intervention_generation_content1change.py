


import random
from random import shuffle

import argparse

from cfg_gen import *
from to_past import *

from transformers import AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--prefix", help="prefix of file to save the sequences to", type=str, default="base_sentences/sentences")
parser.add_argument("--cfg", help="file containing the CFG that defines the grammar to sample from", type=str, default="cfg.txt")
args = parser.parse_args()


cfg = fi_to_cfg(args.cfg)


n_interventions = 100

sentences = []
sentences_dict = {}

vocab = {}


def check_pps(words):
    in_pp = False
    for word in words:
        if in_pp:
            if sent2pos([word.lower()])[0] == "Nsg":
                if prev_num == "pl":
                    return False
                in_pp = False
            if sent2pos([word.lower()])[0] == "Npl":
                if prev_num == "sg":
                    return False
                in_pp = False

        elif sent2pos([word.lower()])[0] == "P":
            in_pp = True

        elif sent2pos([word.lower()])[0] == "Nsg":
            prev_num = "sg"

        elif sent2pos([word.lower()])[0] == "Npl":
            prev_num = "pl"

    return True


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

    word_to_replace = random.choice(content_words)
    pos = sent2pos([word_to_replace])[0]
    if pos == "Nsg":
        new_word = generate(cfg, start="Npl").lower()
    elif pos == "Npl":
        new_word = generate(cfg, start="Nsg").lower()
    else:
        continue

    if new_word == word_to_replace:
        continue


    if sentence not in sentences_dict:
        sentences_dict[sentence] = 1
        new_sentence_naive = sentence.replace(".", " .").split()
        new_sentence_naive_updated = []
        for word in new_sentence_naive:
            if word == word_to_replace:
                new_sentence_naive_updated.append(new_word)
            else:
                new_sentence_naive_updated.append(word)

        new_sentence_naive = " ".join(new_sentence_naive_updated)
        new_sentence_naive = new_sentence_naive.replace(" .", ".")

        new_sentence_updated = []
        pos_tags = sent2pos([word.lower() for word in new_sentence_naive.replace(".", " .").split()])
        new_sentence_updated = correct_number(new_sentence_naive.replace(".", " .").split(), pos_tags)
        new_sentence = " ".join(new_sentence_updated).replace(" .", ".")

        words1 = new_sentence.split()
        words2 = new_sentence_naive.split()

        count_diffs = 0
        for w1, w2 in zip(words1, words2):
            if w1 != w2:
                count_diffs += 1

        f1 = word_to_replace
        if f1 in p2p:
            f1 = p2p[f1]
        f2 = new_word
        if f2 in p2p:
            f2 = p2p[f2]

        if count_diffs == 1:
            if check_pps(new_sentence.replace(".", "").split()):
                sentences.append([to_past(sentence), to_past(sentence), sentence, to_past(new_sentence), new_sentence, "(DUMMY," + f1 + ")", "(DUMMY," + f2 + ")"])
            else:
                print(new_sentence)
        else:
            pass
            #print(new_sentence)
            #print(new_sentence_naive)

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



fo = open("base_sentences/interventions.content1change", "w")
fo_eval = open("base_sentences/interventions_eval.content1change", "w")

fo.write("sentence\ttarget_seq\tanswer\tnew_sentence\tnew_answer\tfr_pairs_old\tfr_pairs_new\n")
fo_eval.write("sentence\ttarget_seq\tanswer\n")
for line in sentences:
    fo.write("\t".join(line) + "\n")
    fo_eval.write(line[3] + "\t" + line[3] + "\t" + line[4] + "\n")
fo.close()
fo_eval.close()




