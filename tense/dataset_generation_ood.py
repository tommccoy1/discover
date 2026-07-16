

import random
from random import shuffle

import argparse

from cfg_gen import *
from to_past import *

from transformers import AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--prefix", help="prefix of file to save the sequences to", type=str, default="base_sentences/sentences_ood")
parser.add_argument("--cfg", help="file containing the CFG that defines the grammar to sample from", type=str, default="cfg_ood.txt")
args = parser.parse_args()


cfg = fi_to_cfg(args.cfg)



nouns_sg = ["senator", "journalist", "composer", "director", "scientist", "philosopher", "economist", "runner", "teacher", "artist", "librarian", "programmer", "tourist", "explorer", "photographer", "technician", "poet", "pilot", "swimmer", "lawyer", "dancer", "banker", "engineer", "accountant", "governor", "intern", "actor", "author", "reporter", "cyclist", "professor", "tutor", "coach", "sailor", "astronaut", "architect", "doctor", "spy", "student", "ambassador", "miner", "manager", "painter", "writer", "musician", "nurse", "detective", "translator", "chef", "president", "editor", "judge", "politician", "farmer", "gardener", "athlete"]
nouns_pl = ["senators", "journalists", "composers", "directors", "scientists", "philosophers", "economists", "runners", "teachers", "artists", "librarians", "programmers", "tourists", "explorers", "photographers", "technicians", "poets", "pilots", "swimmers", "lawyers", "dancers", "bankers", "engineers", "accountants", "governors", "interns", "actors", "authors", "reporters", "cyclists", "professors", "tutors", "coaches", "sailors", "astronauts", "architects", "doctors", "spies", "students", "ambassadors", "miners", "managers", "painters", "writers", "musicians", "nurses", "detectives", "translators", "chefs", "presidents", "editors", "judges", "politicians", "farmers", "gardeners", "athletes"]

withheld_1 = nouns_sg[:3] + nouns_pl[:3]
withheld_2 = nouns_sg[6:9] + nouns_pl[6:9]
withheld_3 = nouns_sg[12:15] + nouns_pl[12:15]
withheld_4 = nouns_sg[18:21] + nouns_pl[18:21]
withheld_5 = nouns_sg[24:27] + nouns_pl[24:27]
withheld_6 = nouns_sg[30:33] + nouns_pl[30:33]


withheld_1_valid = nouns_sg[3:6] + nouns_pl[3:6]
withheld_2_valid = nouns_sg[9:12] + nouns_pl[9:12]
withheld_3_valid = nouns_sg[15:18] + nouns_pl[15:18]
withheld_4_valid = nouns_sg[21:24] + nouns_pl[21:24]
withheld_5_valid = nouns_sg[27:30] + nouns_pl[27:30]
withheld_6_valid = nouns_sg[33:36] + nouns_pl[33:36]



def generate_n_withheld(n_withheld, valid=False):
    if valid:
        indices = [(1, withheld_1_valid), (4, withheld_2_valid), (8, withheld_3_valid), (11, withheld_4_valid), (14, withheld_5_valid), (18, withheld_6_valid)]
    else:
        indices = [(1, withheld_1), (4, withheld_2), (8, withheld_3), (11, withheld_4), (14, withheld_5), (18, withheld_6)]
    random.shuffle(indices)
    to_withhold = indices[:n_withheld]

    sentence = generate(cfg)

    words = sentence.lower().replace(".", "").replace(",", "").split()

    for index, withheld_list in to_withhold:
        correct_found = False
        while not correct_found:
            new_word = random.choice(withheld_list)
            if words[index] in nouns_sg and new_word in nouns_sg:
                correct_found = True
            if words[index] in nouns_pl and new_word in nouns_pl:
                correct_found = True
            if correct_found:
                words[index] = new_word

    new_sentence = " ".join(words).capitalize() + "."

    return new_sentence



n_train = 200000
n_valid = 1000
n_test = 1000
n_ood = 400


sentences_w0 = []
sentences_w1 = []
sentences_w2 = []
sentences_w3 = []
sentences_w4 = []
sentences_w5 = []
sentences_w6 = []
sentences_w1_valid = []
sentences_w2_valid = []
sentences_w3_valid = []
sentences_w4_valid = []
sentences_w5_valid = []
sentences_w6_valid = []
sentences_dict = {}

vocab = {}


n_withheld = 0
valid = False
while (len(sentences_w0) < n_train + n_valid + n_test) or len(sentences_w1) < n_ood or len(sentences_w2) < n_ood or len(sentences_w3) < n_ood or len(sentences_w4) < n_ood or len(sentences_w5) < n_ood or len(sentences_w6) < n_ood or len(sentences_w1_valid) < n_ood or len(sentences_w2_valid) < n_ood or len(sentences_w3_valid) < n_ood or len(sentences_w4_valid) < n_ood or len(sentences_w5_valid) < n_ood or len(sentences_w6_valid) < n_ood:

    n_withheld += 1
    n_withheld %= 7
    if not (len(sentences_w1) < n_ood or len(sentences_w2) < n_ood or len(sentences_w3) < n_ood or len(sentences_w4) < n_ood or len(sentences_w5) < n_ood or len(sentences_w6) < n_ood or len(sentences_w1_valid) < n_ood or len(sentences_w2_valid) < n_ood or len(sentences_w3_valid) < n_ood or len(sentences_w4_valid) < n_ood or len(sentences_w5_valid) < n_ood or len(sentences_w6_valid) < n_ood):
        n_withheld = 0

    if not (len(sentences_w1) < n_ood or len(sentences_w2) < n_ood or len(sentences_w3) < n_ood or len(sentences_w4) < n_ood or len(sentences_w5) < n_ood or len(sentences_w6) < n_ood):
        valid = True

    sentence = generate_n_withheld(n_withheld, valid=valid)
    words = sentence.lower().replace(".", "").replace(",", "").split()
    content_words = []
    for word in words:
        vocab[word] = 1
        if word not in ["the", "who", ".", "by", "near", "next", "to", "in", "front", "of", "behind", "across", "from"]:
            content_words.append(word)

    if len(list(set(content_words))) != len(content_words):
        # No repeats of content words
        continue

    count_ood = 0
    if words[1] in withheld_1 + withheld_1_valid:
        count_ood += 1
    if words[4] in withheld_2 + withheld_2_valid:
        count_ood += 1
    if words[8] in withheld_3 + withheld_3_valid:
        count_ood += 1
    if words[11] in withheld_4 + withheld_4_valid:
        count_ood += 1
    if words[14] in withheld_5 + withheld_5_valid:
        count_ood += 1
    if words[18] in withheld_6 + withheld_6_valid:
        count_ood += 1

    if count_ood != n_withheld:
        # Need to skip to ensure split of gen_valid vs. gen_test
        continue


    if sentence not in sentences_dict:
        sentences_dict[sentence] = 1
        if not valid:
            if count_ood == 0:
                sentences_w0.append([to_past(sentence), to_past(sentence), sentence])
            elif count_ood == 1:
                sentences_w1.append([to_past(sentence), to_past(sentence), sentence])
            elif count_ood == 2:
                sentences_w2.append([to_past(sentence), to_past(sentence), sentence])
            elif count_ood == 3:
                sentences_w3.append([to_past(sentence), to_past(sentence), sentence])
            elif count_ood == 4:
                sentences_w4.append([to_past(sentence), to_past(sentence), sentence])
            elif count_ood == 5:
                sentences_w5.append([to_past(sentence), to_past(sentence), sentence])
            elif count_ood == 6:
                sentences_w6.append([to_past(sentence), to_past(sentence), sentence])
        else:
            if count_ood == 0:
                sentences_w0.append([to_past(sentence), to_past(sentence), sentence])
            elif count_ood == 1:
                sentences_w1_valid.append([to_past(sentence), to_past(sentence), sentence])
            elif count_ood == 2:
                sentences_w2_valid.append([to_past(sentence), to_past(sentence), sentence])
            elif count_ood == 3:
                sentences_w3_valid.append([to_past(sentence), to_past(sentence), sentence])
            elif count_ood == 4:
                sentences_w4_valid.append([to_past(sentence), to_past(sentence), sentence])
            elif count_ood == 5:
                sentences_w5_valid.append([to_past(sentence), to_past(sentence), sentence])
            elif count_ood == 6:
                sentences_w6_valid.append([to_past(sentence), to_past(sentence), sentence])

        if len(sentences_w0) % 10000 == 0:
            print(len(sentences_w0), len(sentences_w3), len(sentences_w6), len(sentences_w6_valid))


# Check if vocab is all 1 token
model_name = "openai/gpt-oss-20b"
tokenizer = AutoTokenizer.from_pretrained(model_name)

for word in vocab:
    tokens = tokenizer([" " + word], return_tensors="pt")["input_ids"][0].tolist()
    if len(tokens) > 1:
        print(word)
        print(tokens)
        print(" ")


shuffle(sentences_w0)

train_set = sentences_w0[:n_train]
valid_set = sentences_w0[n_train:n_train+n_valid]
test_set = sentences_w0[n_train+n_valid:n_train+n_valid+n_test]

gen1_set = sentences_w1[:n_ood]
gen2_set = sentences_w2[:n_ood]
gen3_set = sentences_w3[:n_ood]
gen4_set = sentences_w4[:n_ood]
gen5_set = sentences_w5[:n_ood]
gen6_set = sentences_w6[:n_ood]

gen1_valid_set = sentences_w1_valid[:n_ood]
gen2_valid_set = sentences_w2_valid[:n_ood]
gen3_valid_set = sentences_w3_valid[:n_ood]
gen4_valid_set = sentences_w4_valid[:n_ood]
gen5_valid_set = sentences_w5_valid[:n_ood]
gen6_valid_set = sentences_w6_valid[:n_ood]


fo_train = open(args.prefix + ".train", "w")
fo_valid = open(args.prefix + ".valid", "w")
fo_test = open(args.prefix + ".test", "w")
fo_gen1 = open(args.prefix + ".gen1", "w")
fo_gen2 = open(args.prefix + ".gen2", "w")
fo_gen3 = open(args.prefix + ".gen3", "w")
fo_gen4 = open(args.prefix + ".gen4", "w")
fo_gen5 = open(args.prefix + ".gen5", "w")
fo_gen6 = open(args.prefix + ".gen6", "w")
fo_gen1_valid = open(args.prefix + ".gen1_valid", "w")
fo_gen2_valid = open(args.prefix + ".gen2_valid", "w")
fo_gen3_valid = open(args.prefix + ".gen3_valid", "w")
fo_gen4_valid = open(args.prefix + ".gen4_valid", "w")
fo_gen5_valid = open(args.prefix + ".gen5_valid", "w")
fo_gen6_valid = open(args.prefix + ".gen6_valid", "w")




fo_train.write("sentence\ttarget_seq\tanswer\n")
for line in train_set:
    fo_train.write("\t".join(line) + "\n")

fo_valid.write("sentence\ttarget_seq\tanswer\n")
for line in valid_set:
    fo_valid.write("\t".join(line) + "\n")

fo_test.write("sentence\ttarget_seq\tanswer\n")
for line in test_set:
    fo_test.write("\t".join(line) + "\n")


fo_gen1.write("sentence\ttarget_seq\tanswer\n")
for line in gen1_set:
    fo_gen1.write("\t".join(line) + "\n")

fo_gen2.write("sentence\ttarget_seq\tanswer\n")
for line in gen2_set:
    fo_gen2.write("\t".join(line) + "\n")

fo_gen3.write("sentence\ttarget_seq\tanswer\n")
for line in gen3_set:
    fo_gen3.write("\t".join(line) + "\n")

fo_gen4.write("sentence\ttarget_seq\tanswer\n")
for line in gen4_set:
    fo_gen4.write("\t".join(line) + "\n")

fo_gen5.write("sentence\ttarget_seq\tanswer\n")
for line in gen5_set:
    fo_gen5.write("\t".join(line) + "\n")

fo_gen6.write("sentence\ttarget_seq\tanswer\n")
for line in gen6_set:
    fo_gen6.write("\t".join(line) + "\n")



fo_gen1_valid.write("sentence\ttarget_seq\tanswer\n")
for line in gen1_valid_set:
    fo_gen1_valid.write("\t".join(line) + "\n")

fo_gen2_valid.write("sentence\ttarget_seq\tanswer\n")
for line in gen2_valid_set:
    fo_gen2_valid.write("\t".join(line) + "\n")

fo_gen3_valid.write("sentence\ttarget_seq\tanswer\n")
for line in gen3_valid_set:
    fo_gen3_valid.write("\t".join(line) + "\n")

fo_gen4_valid.write("sentence\ttarget_seq\tanswer\n")
for line in gen4_valid_set:
    fo_gen4_valid.write("\t".join(line) + "\n")

fo_gen5_valid.write("sentence\ttarget_seq\tanswer\n")
for line in gen5_valid_set:
    fo_gen5_valid.write("\t".join(line) + "\n")

fo_gen6_valid.write("sentence\ttarget_seq\tanswer\n")
for line in gen6_valid_set:
    fo_gen6_valid.write("\t".join(line) + "\n")




fo_train.close()
fo_valid.close()
fo_test.close()
fo_gen1.close()
fo_gen2.close()
fo_gen3.close()
fo_gen4.close()
fo_gen5.close()
fo_gen6.close()
fo_gen1_valid.close()
fo_gen2_valid.close()
fo_gen3_valid.close()
fo_gen4_valid.close()
fo_gen5_valid.close()
fo_gen6_valid.close()





