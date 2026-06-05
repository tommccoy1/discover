
import os
import json
import random
from random import shuffle

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--prefix", help="prefix of file to save the sequences to", type=str, default="/gpfs/radev/home/rtm34/scratch/discover/conj/data/interventions")
parser.add_argument("--n_interventions", help="number of interventions to create", type=int, default=1000)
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

def quartets_to_file(quartets, fo):
    fo = open(fo, "w")
    fo.write("seq0\tseq1\tseq2\tseq3\tindices\n")
    for quartet in quartets:
        fo.write("\t".join([" ".join([str(x) for x in quartet[0][index]]) for index in range(4)]) + "\t" + " ".join([str(y) for y in quartet[1]]) + "\n")

nouns_sg = ["senator", "journalist", "composer", "director", "physicist", "scientist", "mathematician", "philosopher", "economist", "runner", "teacher", "artist", "librarian", "programmer", "barber", "tourist", "drummer", "magician", "captain", "explorer", "photographer", "carpenter", "technician", "poet", "pilot", "referee", "swimmer", "treasurer", "cartoonist", "lawyer", "blacksmith", "dancer", "secretary", "banker", "umpire", "engineer", "accountant", "governor", "illustrator", "intern", "actor", "butler", "author", "reporter", "cyclist", "professor", "novelist", "tutor", "coach", "sailor", "astronaut", "violinist", "architect", "doctor", "spy", "student", "astronomer", "ambassador", "chemist", "mayor", "miner", "manager", "painter", "biologist", "writer", "musician", "nurse", "inventor", "linguist", "baker", "detective", "translator", "chef", "president", "editor", "judge", "politician", "farmer", "gardener", "athlete"]
transitive_verbs =  ["recommended", "called", "helped","supported","contacted","believed","avoided","advised","saw","stopped","introduced","mentioned","encouraged","thanked","recognized","admired"]


data_dir = "/gpfs/radev/home/rtm34/scratch/discover/conj/data/"
seen_lists = {}
for prefix in ["sentences_ood_sameverb", "sentences"]:
    for suffix in [".train", ".valid", ".test",
            ".gen1", ".gen2", ".gen3", ".gen4"]:

        filename = data_dir + prefix + suffix
        if filename not in os.listdir(data_dir):
            continue

        fi = open(filename, "r")
        first = True

        for line in fi:
            if first:
                first = False
                continue
            else:
                this_list = line.strip().split("\t")[0]
                seen_lists[this_list] = 1




interventions = []
while len(interventions) < args.n_interventions:

    # All verbs are the same, to allow for lexicalized roles
    verb = random.choice(transitive_verbs)

    subj11 = random.choice(nouns_sg)
    subj12 = random.choice(nouns_sg)
    dobj11 = random.choice(nouns_sg)
    dobj12 = random.choice(nouns_sg)

    words1 = [subj11, verb, dobj11, subj12, verb, dobj12]

    subj21 = random.choice(nouns_sg)
    subj22 = random.choice(nouns_sg)
    dobj21 = random.choice(nouns_sg)
    dobj22 = random.choice(nouns_sg)

    words2 = [subj21, verb, dobj21, subj22, verb, dobj22]

    nouns1 = [subj11, dobj11, subj12, dobj12]
    nouns2 = [subj21, dobj21, subj22, dobj22]

    if len(list(set(nouns1 + nouns2))) != len(nouns1 + nouns2):
        continue

    replace_index = random.choice([0,2,3,5])

    s1 = words1[:]

    s2 = words1[:]
    s2[replace_index] = words2[replace_index]


    role_list = ["subj1_" + verb, "verb1", "obj1_" + verb, "subj2_" + verb, "verb2", "obj2_" + verb]
    change = "0_" + role_list[replace_index] + "&" + s1[replace_index] + "->" + "0_" + role_list[replace_index] + "&" + s2[replace_index]


    sent1 = " ".join(["The", s1[0], s1[1], "the", s1[2] + ",", "and", "the", s1[3], s1[4], "the", s1[5] + "."])
    sent2 = " ".join(["The", s2[0], s2[1], "the", s2[2] + ",", "and", "the", s2[3], s2[4], "the", s2[5] + "."])

    if sent1 not in seen_lists and sent2 not in seen_lists:
        interventions.append([sent1, change, sent2])

random.shuffle(interventions)


fo = open(args.prefix + ".interventions", "w")
fo.write("seq1\tpairs\tseq2\n")
for intervention in interventions:
    fo.write("\t".join(intervention) + "\n")
fo.close()

with open(args.prefix + ".interventions_creation_args.json", 'w') as fo:
    json.dump(vars(args), fo)








