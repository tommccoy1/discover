
import random
from random import shuffle

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--prefix", help="prefix of file to save the sequences to", type=str, default="/gpfs/radev/home/rtm34/scratch/discover/conj/data/sentences")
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


nouns_sg = ["senator", "journalist", "composer", "director", "physicist", "scientist", "mathematician", "philosopher", "economist", "runner", "teacher", "artist", "librarian", "programmer", "barber", "tourist", "drummer", "magician", "captain", "explorer", "photographer", "carpenter", "technician", "poet", "pilot", "referee", "swimmer", "treasurer", "cartoonist", "lawyer", "blacksmith", "dancer", "secretary", "banker", "umpire", "engineer", "accountant", "governor", "illustrator", "intern", "actor", "butler", "author", "reporter", "cyclist", "professor", "novelist", "tutor", "coach", "sailor", "astronaut", "violinist", "architect", "doctor", "spy", "student", "astronomer", "ambassador", "chemist", "mayor", "miner", "manager", "painter", "biologist", "writer", "musician", "nurse", "inventor", "linguist", "baker", "detective", "translator", "chef", "president", "editor", "judge", "politician", "farmer", "gardener", "athlete"]
transitive_verbs =  ["recommended", "called", "helped","supported","contacted","believed","avoided","advised","saw","stopped","introduced","mentioned","encouraged","thanked","recognized","admired"]


n_train = 100000
n_valid = 5000
n_test = 5000

sentences = []
sentences_dict = {}

while (len(sentences) < n_train + n_valid + n_test): 
    subj1 = random.choice(nouns_sg)
    subj2 = random.choice(nouns_sg)
    dobj1 = random.choice(nouns_sg)
    dobj2 = random.choice(nouns_sg)
    verb1 = random.choice(transitive_verbs)
    verb2 = random.choice(transitive_verbs)

    sentence = " ".join(["The", subj1, verb1, "the", dobj1 + ",", "and", "the", subj2, verb2, "the", dobj2 + "."])

    if sentence not in sentences_dict:
        sentences.append(sentence)
        sentences_dict[sentence] = 1

shuffle(sentences)

train_set = sentences[:n_train]
valid_set = sentences[n_train:n_train+n_valid]
test_set = sentences[n_train+n_valid:]

fo_train = open(args.prefix + ".train", "w")
fo_valid = open(args.prefix + ".valid", "w")
fo_test = open(args.prefix + ".test", "w")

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





