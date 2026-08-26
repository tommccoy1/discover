
import random
from random import shuffle

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--prefix", help="prefix of file to save the sequences to", type=str, default="/gpfs/radev/home/rtm34/scratch/discover/conj/data/sentences_ood_sameverb")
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


other_dataset = {}
for suffix in [".train", ".valid", ".test"]:
    fi = open("/gpfs/radev/home/rtm34/scratch/discover/conj/data/sentences" + suffix, "r")

    for line in fi:
        parts = line.strip().split("\t")
        other_dataset[parts[0]] = 1

    fi.close()

nouns_sg = ["senator", "journalist", "composer", "director", "physicist", "scientist", "mathematician", "philosopher", "economist", "runner", "teacher", "artist", "librarian", "programmer", "barber", "tourist", "drummer", "magician", "captain", "explorer", "photographer", "carpenter", "technician", "poet", "pilot", "referee", "swimmer", "treasurer", "cartoonist", "lawyer", "blacksmith", "dancer", "secretary", "banker", "umpire", "engineer", "accountant", "governor", "illustrator", "intern", "actor", "butler", "author", "reporter", "cyclist", "professor", "novelist", "tutor", "coach", "sailor", "astronaut", "violinist", "architect", "doctor", "spy", "student", "astronomer", "ambassador", "chemist", "mayor", "miner", "manager", "painter", "biologist", "writer", "musician", "nurse", "inventor", "linguist", "baker", "detective", "translator", "chef", "president", "editor", "judge", "politician", "farmer", "gardener", "athlete"]
transitive_verbs =  ["recommended", "called", "helped","supported","contacted","believed","avoided","advised","saw","stopped","introduced","mentioned","encouraged","thanked","recognized","admired"]

subj1_withheld = nouns_sg[:10]
subj2_withheld = nouns_sg[10:20]
obj1_withheld = nouns_sg[20:30]
obj2_withheld = nouns_sg[30:40]


n_train = 100000
n_valid = 5000
n_test = 5000
n_gen1 = 5000
n_gen2 = 5000
n_gen3 = 5000
n_gen4 = 5000

sentences = []
sentences_gen1 = []
sentences_gen2 = []
sentences_gen3 = []
sentences_gen4 = []
sentences_dict = {}

while len(sentences) < n_train + n_valid + n_test: 
    subj1 = random.choice(nouns_sg)
    subj2 = random.choice(nouns_sg)
    dobj1 = random.choice(nouns_sg)
    dobj2 = random.choice(nouns_sg)
    verb1 = random.choice(transitive_verbs)
    verb2 = random.choice(transitive_verbs)

    sentence = " ".join(["The", subj1, verb1, "the", dobj1 + ",", "and", "the", subj2, verb2, "the", dobj2 + "."])

    count_withheld = 0
    if subj1 in subj1_withheld:
        count_withheld += 1
    if subj2 in subj2_withheld:
        count_withheld += 1
    if dobj1 in obj1_withheld:
        count_withheld += 1
    if dobj2 in obj2_withheld:
        count_withheld += 1

    if sentence not in sentences_dict and sentence not in other_dataset:
        if count_withheld == 0 and len(sentences) < n_train + n_valid + n_test:
            sentences.append(sentence)
        sentences_dict[sentence] = 1

while (len(sentences_gen1) < n_gen1) or (len(sentences_gen2) < n_gen2) or (len(sentences_gen3) < n_gen3) or (len(sentences_gen4) < n_gen4):
    subj1 = random.choice(nouns_sg)
    subj2 = random.choice(nouns_sg)
    dobj1 = random.choice(nouns_sg)
    dobj2 = random.choice(nouns_sg)
    verb1 = random.choice(transitive_verbs)
    verb2 = verb1

    sentence = " ".join(["The", subj1, verb1, "the", dobj1 + ",", "and", "the", subj2, verb2, "the", dobj2 + "."])

    count_withheld = 0
    if subj1 in subj1_withheld:
        count_withheld += 1
    if subj2 in subj2_withheld:
        count_withheld += 1
    if dobj1 in obj1_withheld:
        count_withheld += 1
    if dobj2 in obj2_withheld:
        count_withheld += 1

    if sentence not in sentences_dict and sentence not in other_dataset:
        if count_withheld == 1 and len(sentences_gen1) < n_gen1:
            sentences_gen1.append(sentence)
        if count_withheld == 2 and len(sentences_gen2) < n_gen2:
            sentences_gen2.append(sentence)
        if count_withheld == 3 and len(sentences_gen3) < n_gen3:
            sentences_gen3.append(sentence)
        if count_withheld == 4 and len(sentences_gen4) < n_gen4:
            sentences_gen4.append(sentence)
            if len(sentences_gen4) % 100 == 0:
                print(len(sentences_gen4))
        sentences_dict[sentence] = 1


shuffle(sentences)

train_set = sentences[:n_train]
valid_set = sentences[n_train:n_train+n_valid]
test_set = sentences[n_train+n_valid:]

fo_train = open(args.prefix + ".train", "w")
fo_valid = open(args.prefix + ".valid", "w")
fo_test = open(args.prefix + ".test", "w")

fo_gen1 = open(args.prefix + ".gen1", "w")
fo_gen2 = open(args.prefix + ".gen2", "w")
fo_gen3 = open(args.prefix + ".gen3", "w")
fo_gen4 = open(args.prefix + ".gen4", "w")

fo_train.write("sentence\ttarget_seq\n")
for line in train_set:
    fo_train.write(line + "\t" + format_sentence(line) + "\n")
fo_train.close()

fo_valid.write("sentence\ttarget_seq\n")
for line in valid_set:
    fo_valid.write(line + "\t" + format_sentence(line) + "\n")
fo_valid.close()

fo_test.write("sentence\ttarget_seq\n")
for line in test_set:
    fo_test.write(line + "\t" + format_sentence(line) + "\n")
fo_test.close()


fo_gen1.write("sentence\ttarget_seq\n")
for line in sentences_gen1:
    fo_gen1.write(line + "\t" + format_sentence(line) + "\n")
fo_gen1.close()


fo_gen2.write("sentence\ttarget_seq\n")
for line in sentences_gen2:
    fo_gen2.write(line + "\t" + format_sentence(line) + "\n")
fo_gen2.close()


fo_gen3.write("sentence\ttarget_seq\n")
for line in sentences_gen3:
    fo_gen3.write(line + "\t" + format_sentence(line) + "\n")
fo_gen3.close()


fo_gen4.write("sentence\ttarget_seq\n")
for line in sentences_gen4:
    fo_gen4.write(line + "\t" + format_sentence(line) + "\n")
fo_gen4.close()



