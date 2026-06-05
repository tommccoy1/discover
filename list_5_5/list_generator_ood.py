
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



def generate_list_n_withheld_valid(n_withheld=None):
    positions = [0,1,2,3,4]

    random.shuffle(positions)
    withheld_positions = positions[:n_withheld]

    withheld_lists = [withheld_1_valid, withheld_2_valid, withheld_3_valid, withheld_4_valid, withheld_5_valid]
    allowed_lists = [allowed_1, allowed_2, allowed_3, allowed_4, allowed_5]

    word_list = []
    for index in range(5):
        if index in withheld_positions:
            word = random.choice(withheld_lists[index])
        else:
            word = random.choice(allowed_lists[index])

        word_list.append(word)

    return ", ".join(word_list)


def generate_list_n_withheld_test(n_withheld=None):
    positions = [0,1,2,3,4]

    random.shuffle(positions)
    withheld_positions = positions[:n_withheld]

    withheld_lists = [withheld_1_test, withheld_2_test, withheld_3_test, withheld_4_test, withheld_5_test]
    allowed_lists = [allowed_1, allowed_2, allowed_3, allowed_4, allowed_5]

    word_list = []
    for index in range(5):
        if index in withheld_positions:
            word = random.choice(withheld_lists[index])
        else:
            word = random.choice(allowed_lists[index])

        word_list.append(word)

    return ", ".join(word_list)




def generate_list_iid(min_seq_length, max_seq_length):

    seq_length = min_seq_length + np.random.randint(max_seq_length - min_seq_length + 1)

    found = False
    while not found:
        word_list = []
        for _ in range(seq_length):
            word_list.append(random.choice(words))

        if len(list(set(word_list))) < len(word_list):
            continue # Don't have repeated elements

        found = True
        if len(word_list) >= 1:
            if word_list[0] in withheld_1 or word_list[-1] in withheld_5:
                found = False
        if len(word_list) >= 2:
            if word_list[1] in withheld_2 or word_list[-2] in withheld_4:
                found = False
        if len(word_list) >= 3:
            if word_list[2] in withheld_3 or word_list[-3] in withheld_3:
                found = False
        if len(word_list) >= 4:
            if word_list[3] in withheld_4 or word_list[-4] in withheld_2:
                found = False
        if len(word_list) >= 5:
            if word_list[4] in withheld_5 or word_list[-5] in withheld_1:
                found = False

        word_list = ", ".join(word_list)

    return word_list


        
def generate_lists(min_seq_length=None, max_seq_length=None, num_examples_needed=None, num_gen1_needed=None, num_gen2_needed=None, num_gen3_needed=None, num_gen4_needed=None, num_gen5_needed=None, seen_lists=None):

    dict_examples = {}

    list_examples = []
    gen1_valid = []
    gen2_valid = []
    gen3_valid = []
    gen4_valid = []
    gen5_valid = []
    gen1_test = []
    gen2_test = []
    gen3_test = []
    gen4_test = []
    gen5_test = []

    print("Generating 0 withheld")
    while len(list_examples) < num_examples_needed:
        example = generate_list_iid(min_seq_length, max_seq_length)

        if len(list(set(example.split(", ")))) < len(example.split(", ")):
            continue # Don't have repeated elements

        if example not in dict_examples and example not in seen_lists:
            dict_examples[example] = 1
            list_examples.append(example)

    print("Generating 1 withheld")
    while len(gen1_valid) < num_gen1_needed:
        example = generate_list_n_withheld_valid(n_withheld=1)

        if len(list(set(example.split(", ")))) < len(example.split(", ")):
            continue # Don't have repeated elements

        if example not in dict_examples and example not in seen_lists:
            dict_examples[example] = 1
            gen1_valid.append(example)

    print("Generating 2 withheld")
    while len(gen2_valid) < num_gen2_needed:
        example = generate_list_n_withheld_valid(n_withheld=2)

        if len(list(set(example.split(", ")))) < len(example.split(", ")):
            continue # Don't have repeated elements

        if example not in dict_examples and example not in seen_lists:
            dict_examples[example] = 1
            gen2_valid.append(example)

    print("Generating 3 withheld")
    while len(gen3_valid) < num_gen3_needed:
        example = generate_list_n_withheld_valid(n_withheld=3)

        if len(list(set(example.split(", ")))) < len(example.split(", ")):
            continue # Don't have repeated elements

        if example not in dict_examples and example not in seen_lists:
            dict_examples[example] = 1
            gen3_valid.append(example)

    print("Generating 4 withheld")
    while len(gen4_valid) < num_gen4_needed:
        example = generate_list_n_withheld_valid(n_withheld=4)

        if len(list(set(example.split(", ")))) < len(example.split(", ")):
            continue # Don't have repeated elements

        if example not in dict_examples and example not in seen_lists:
            dict_examples[example] = 1
            gen4_valid.append(example)

    print("Generating 5 withheld")
    while len(gen5_valid) < num_gen5_needed:
        example = generate_list_n_withheld_valid(n_withheld=5)

        if len(list(set(example.split(", ")))) < len(example.split(", ")):
            continue # Don't have repeated elements

        if example not in dict_examples and example not in seen_lists:
            dict_examples[example] = 1
            gen5_valid.append(example)




    print("Generating 1 withheld")
    while len(gen1_test) < num_gen1_needed:
        example = generate_list_n_withheld_test(n_withheld=1)

        if len(list(set(example.split(", ")))) < len(example.split(", ")):
            continue # Don't have repeated elements

        if example not in dict_examples and example not in seen_lists:
            dict_examples[example] = 1
            gen1_test.append(example)

    print("Generating 2 withheld")
    while len(gen2_test) < num_gen2_needed:
        example = generate_list_n_withheld_test(n_withheld=2)

        if len(list(set(example.split(", ")))) < len(example.split(", ")):
            continue # Don't have repeated elements

        if example not in dict_examples and example not in seen_lists:
            dict_examples[example] = 1
            gen2_test.append(example)

    print("Generating 3 withheld")
    while len(gen3_test) < num_gen3_needed:
        example = generate_list_n_withheld_test(n_withheld=3)

        if len(list(set(example.split(", ")))) < len(example.split(", ")):
            continue # Don't have repeated elements

        if example not in dict_examples and example not in seen_lists:
            dict_examples[example] = 1
            gen3_test.append(example)

    print("Generating 4 withheld")
    while len(gen4_test) < num_gen4_needed:
        example = generate_list_n_withheld_test(n_withheld=4)

        if len(list(set(example.split(", ")))) < len(example.split(", ")):
            continue # Don't have repeated elements

        if example not in dict_examples and example not in seen_lists:
            dict_examples[example] = 1
            gen4_test.append(example)

    print("Generating 5 withheld")
    while len(gen5_test) < num_gen5_needed:
        example = generate_list_n_withheld_test(n_withheld=5)

        if len(list(set(example.split(", ")))) < len(example.split(", ")):
            continue # Don't have repeated elements

        if example not in dict_examples and example not in seen_lists:
            dict_examples[example] = 1
            gen5_test.append(example)


    return list_examples, gen1_valid, gen2_valid, gen3_valid, gen4_valid, gen5_valid, gen1_test, gen2_test, gen3_test, gen4_test, gen5_test




seen_lists = {}
for suffix in [".train", ".valid", ".test"]:
    fi = open("data/sentences" + suffix, "r")

    first = True
    for line in fi:
        if first:
            first = False
            continue
        else:
            parts = line.strip().split("\t")
            word_list = ", ".join(parts[1].split())
            seen_lists[word_list] = 1

    fi.close()

withheld_1 = words[:20]
withheld_2 = words[20:40]
withheld_3 = words[40:60]
withheld_4 = words[60:80]
withheld_5 = words[80:100]

withheld_1_valid = withheld_1[:10]
withheld_1_test = withheld_1[10:]

withheld_2_valid = withheld_2[:10]
withheld_2_test = withheld_2[10:]

withheld_3_valid = withheld_3[:10]
withheld_3_test = withheld_3[10:]

withheld_4_valid = withheld_4[:10]
withheld_4_test = withheld_4[10:]

withheld_5_valid = withheld_5[:10]
withheld_5_test = withheld_5[10:]



allowed_1 = words[20:]
allowed_2 = words[:20] + words[40:]
allowed_3 = words[:40] + words[60:]
allowed_4 = words[:60] + words[80:]
allowed_5 = words[:80] + words[100:]


lists_gen1 = []
lists_gen2 = []
lists_gen3 = []
lists_gen4 = []
lists_gen5 = []



n_train = 50000
n_valid = 1000
n_test = 5000

n_gen1 = 5000
n_gen2 = 5000
n_gen3 = 5000
n_gen4 = 5000
n_gen5 = 5000

lists, gen1_valid, gen2_valid, gen3_valid, gen4_valid, gen5_valid, gen1_test, gen2_test, gen3_test, gen4_test, gen5_test = generate_lists(min_seq_length=5, max_seq_length=5, num_examples_needed=(n_train + n_valid + n_test), num_gen1_needed=n_gen1, num_gen2_needed=n_gen2, num_gen3_needed=n_gen3, num_gen4_needed=n_gen4, num_gen5_needed=n_gen5, seen_lists=seen_lists)

random.shuffle(lists)
train_set = lists[:n_train]
valid_set = lists[n_train:n_train+n_valid]
test_set = lists[n_train+n_valid:]

for filename, prefix in [
        ("sentences_ood_split", "Here is a list of words: ")
        ]:
   
    for suffix, examples in [(".train", train_set), (".valid", valid_set), (".test", test_set), 
            (".gen1_valid", gen1_valid), (".gen2_valid", gen2_valid), (".gen3_valid", gen3_valid), (".gen4_valid", gen4_valid), (".gen5_valid", gen5_valid),
            (".gen1_test", gen1_test), (".gen2_test", gen2_test), (".gen3_test", gen3_test), (".gen4_test", gen4_test), (".gen5_test", gen5_test)]:

        fo = open("data/" + filename + suffix, "w")
        fo.write("sentence\ttarget_seq\n")
        for example in examples:
            output = prefix.strip() + " " + example + "."
            fo.write(output + "\t" + format_sentence(output) + "\n")
        fo.close()





