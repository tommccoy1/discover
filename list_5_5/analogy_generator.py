
import os

import numpy as np
import random
from random import shuffle

import json
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--prefix", help="prefix of file to save the sequences to", type=str, default="/gpfs/radev/home/rtm34/scratch/discover/list_5_5/data/analogies")
parser.add_argument("--n_analogies", help="number of analogies to create", type=int, default=1000)
args = parser.parse_args()



def remove_excess_spaces(sentence):
    if "  " in sentence:
        return remove_excess_spaces(sentence.replace("  ", " "))
    else:
        return sentence

def format_sentence(sentence):
    new_sentence = sentence.split(":")[1].strip()
    new_sentence = new_sentence.strip().lower()
    new_sentence = new_sentence.replace(".", "").replace(",", "")
    new_sentence = remove_excess_spaces(new_sentence).strip()

    return new_sentence

def quartets_to_file(quartets, fo):
    fo = open(fo, "w")
    fo.write("seq0\tseq1\tseq2\tseq3\tindices\n")
    for quartet in quartets:
        fo.write("\t".join([" ".join([str(x) for x in quartet[0][index]]) for index in range(4)]) + "\t" + " ".join([str(y) for y in quartet[1]]) + "\n")


# From the Toronto Word List: https://memory.psych.upenn.edu/files/wordpools/nouns.txt
words = ["absence", "accord", "account", "acre", "angel", "angle", "apple", "armor", "array", "arrow", "artist", "aspect", "author", "autumn", "baby", "banner", "bargain", "barrel", "basin", "beauty", "beaver", "bedroom", "belief", "berry", "blanket", "boundary", "building", "bushel", "button", "cabin", "cable", "canal", "candle", "canoe", "canvas", "captain", "career", "carpet", "carriage", "castle", "cattle", "center", "chamber", "channel", "chapter", "cherry", "chimney", "circle", "city", "climate", "closet", "cluster", "collar", "college", "color", "column", "concert", "congress", "contest", "contract", "copy", "corner", "costume", "cottage", "cotton", "country", "county", "couple", "courage", "creature", "credit", "crystal", "culture", 
        "danger", "daughter", "degree", "device", "dinner", "distance", "district", "dollar", "doorway", "double", "dragon", "eagle", "effect", "effort", "elder", "engine", "errand", "estate", "evening", "extent", "fabric", "factor", "farmer", "father", "feather", "feeling", "figure", "flavor", "folly", "football", "forehead", "fortune", "fountain", "fury", "future", "garden", "garment", "genius", "habit", "hammer", "harvest", "hero", "hotel", "husband", "image", "income", "instant", "interest", "island", "jersey", "journal", "journey", "judgment", "justice", "kindness", "kingdom", "kitchen", "lady", "language", "laughter", "lawyer", "layer", "leader", "legend", "lemon", "letter", "lily", "limit", "lion", "liquid", "lumber", "luncheon", 
        "manner", "marble", "market", "marriage", "mayor", "meadow", "meaning", "meeting", "merchant", "mercy", "merit", "metal", "million", "minute", "mischief", "mission", "mistake", "mixture", "model", "moment", "monarch", "money", "mother", "motion", "motive", "mountain", "movie", "muscle", "music", "nephew", "nothing", "novel", "number", "object", "ocean", "onion", "opera", "orange", "orchard", "outline", "oven", "owner", "oyster", "painter", "painting", "paper", "parcel", "parlor", "partner", "passion", "pasture", "patent", "patience", "patient", "pattern", "payment", "penny", "pepper", "person", "picture", "pigeon", "pillow", "pitcher", "planet", "platform", "pocket", "poem", "police", "pony", "powder", "prairie", "princess", "product", "program", "project", "prospect", "province", "puzzle", 
        "quarter", "question", "rabbit", "rattle", "reason", "record", "relief", "resort", "resource", "ribbon", "rival", "river", "robin", "rubber", "saddle", "sailor", "sandwich", "scatter", "scholar", "section", "senate", "series", "service", "shelter", "sheriff", "shipping", "silence", "singer", "sister", "sparrow", "speaker", "spirit", "standard", "stanza", "station", "status", "steamer", "stocking", "student", "subject", "success", "sugar", "surface", "system", "table", "talent", "teacher", "theater", "theory", "thunder", "ticket", "timber", "total", "training", "treasure", "tribute", "triumph", "trouble", "tunnel", "twilight", "uncle", "union", "unit", "valley", "vapor", "vessel", "village", "voyage", "water", "wedding", "willow", "window", "winter", "wisdom", "witness", "writer", "writing"]


        
def generate_lists(min_seq_length, max_seq_length, num_examples_needed):

    list_examples = []
    dict_examples = {}

    while len(list_examples) < num_examples_needed:
        seq_length = min_seq_length + np.random.randint(max_seq_length - min_seq_length + 1)
        word_list = []
        for _ in range(seq_length):
            word_list.append(random.choice(words))

        if len(list(set(word_list))) < len(word_list):
            continue # Don't have repeated elements

        word_list = ", ".join(word_list)

        if word_list not in dict_examples:
            list_examples.append(word_list)
            dict_examples[word_list] = 1

    return list_examples


data_dir = "/gpfs/radev/home/rtm34/scratch/discover/list_5_5/data/"
seen_lists = {}
for prefix in ["sentences_ood_split", "sentences"]:
    for suffix in [".train", ".valid", ".test", 
            ".gen1_test", ".gen2_test", ".gen3_test", ".gen4_test", ".gen5_test",
            ".gen1_valid", ".gen2_valid", ".gen3_valid", ".gen4_valid", ".gen5_valid"]:
        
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





analogies = []
while len(analogies) < args.n_analogies:
    words1 = []
    words2 = []

    for _ in range(5):
        words1.append(random.choice(words))
        words2.append(random.choice(words))

    if len(list(set(words1+words2))) != len(words1+words2):
        continue

    replace_index = random.choice(list(range(len(words1))))

    s1 = words1[:]

    s2 = words1[:]
    s2[replace_index] = words2[replace_index]

    s3 = words2[:]
    s3[replace_index] = s1[replace_index]

    s4 = words2[:]

    sent1 = "Here is a list of words: " + ", ".join(s1) + "."
    sent2 = "Here is a list of words: " + ", ".join(s2) + "."
    sent3 = "Here is a list of words: " + ", ".join(s3) + "."
    sent4 = "Here is a list of words: " + ", ".join(s4) + "."

    positions = [replace_index, replace_index, replace_index, replace_index]

    if sent1 not in seen_lists and sent2 not in seen_lists and sent3 not in seen_lists and sent4 not in seen_lists:
        analogies.append([sent1, sent2, sent3, sent4, positions])

random.shuffle(analogies)


fo = open(args.prefix + ".analogies", "w")
fo.write("seq0\tseq1\tseq2\tseq3\tindices\n")
for analogy in analogies:
    fo.write("\t".join(analogy[:4]) + "\t" + " ".join([str(elt) for elt in analogy[4]]) + "\n")
fo.close()

with open(args.prefix + ".analogies_creation_args.json", 'w') as fo:
    json.dump(vars(args), fo)


