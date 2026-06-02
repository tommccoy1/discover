
import numpy as np
import random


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


n_train = 100000
n_valid = 1000
n_test = 5000
lists = generate_lists(3, 5, n_train + n_valid + n_test)
random.shuffle(lists)
train_set = lists[:n_train]
valid_set = lists[n_train:n_train+n_valid]
test_set = lists[n_train+n_valid:]

for filename, prefix in [
        ("sentences", "Here is a list of words: ")
        ]:
   
    for suffix, examples in [(".train", train_set), (".valid", valid_set), (".test", test_set)]:
        fo = open("data/" + filename + suffix, "w")
        fo.write("sentence\ttarget_seq\n")
        for example in examples:
            output = prefix.strip() + " " + example + "."
            fo.write(output + "\t" + format_sentence(output) + "\n")
        fo.close()





