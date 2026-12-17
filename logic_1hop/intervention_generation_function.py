

import random

from transformers import AutoTokenizer


# a: all A are B
# e: no A are B
# i: some A are B
# o: some A are not B
#
# Figure 1: B C, A B -> A C. 
# Figure 2: C B, A B -> A C
# Figure 3: B C, B A -> A C
# Figure 4: C B, B A -> A C

possible_syllogisms = [["All Y are Z.\\nAll X are Y.", "All X are Z."],
    ["No Y are Z.\\nAll X are Y.", "No X are Z."],
    ["All Y are Z.\\nSome X are Y.", "Some X are Z."],
    ["No Y are Z.\\nSome X are Y.", "Some X are not Z."],
    ["All Y are Z.\\nAll X are Y.", "Some X are Z."],
    ["No Y are Z.\\nAll X are Y.", "Some X are not Z."],

    ["All Z are Y.\\nNo X are Y.", "No X are Z."],
    ["No Z are Y.\\nAll X are Y.", "No X are Z."],
    ["No Z are Y.\\nSome X are Y.", "Some X are not Z."],
    ["All Z are Y.\\nSome X are not Y.", "Some X are not Z."],
    ["All Z are Y.\\nNo X are Y.", "Some X are not Z."],
    ["No Z are Y.\\nAll X are Y.", "Some X are not Z."],

    ["All Y are Z.\\nSome Y are X.", "Some X are Z."],
    ["Some Y are Z.\\nAll Y are X.", "Some X are Z."],
    ["Some Y are not Z.\\nAll Y are X.", "Some X are not Z."],
    ["No Y are Z.\\nSome Y are X.", "Some X are not Z."],
    ["All Y are Z.\\nAll Y are X.", "Some X are Z."],
    ["No Y are Z.\\nAll Y are X.", "Some X are not Z."],

    ["All Z are Y.\\nNo Y are X.", "No X are Z."],
    ["Some Z are Y.\\nAll Y are X.", "Some X are Z."],
    ["No Z are Y.\\nSome Y are X.", "Some X are not Z."],
    ["All Z are Y.\\nNo Y are X.", "Some X are not Z."],
    ["No Z are Y.\\nAll Y are X.", "Some X are not Z."],
    ["All Z are Y.\\nAll Y are X.", "Some X are Z."]
]


syllogism_dict = {}
for lhs, rhs in possible_syllogisms:
    if lhs not in syllogism_dict:
        syllogism_dict[lhs] = []
    syllogism_dict[lhs].append(rhs)

strongest_syllogism_dict = {}
for lhs in syllogism_dict:
    if len(syllogism_dict[lhs]) == 1:
        strongest_syllogism_dict[lhs] = syllogism_dict[lhs][0]
    elif len(syllogism_dict[lhs]) == 2:
        rhses = syllogism_dict[lhs]
        if rhses == ["All X are Z.", "Some X are Z."]:
            strongest_syllogism_dict[lhs] = "All X are Z."
        elif rhses == ["Some X are Z.", "All X are Z."]:
            strongest_syllogism_dict[lhs] = "All X are Z."
        elif rhses == ["No X are Z.", "Some X are not Z."]:
            strongest_syllogism_dict[lhs] = "No X are Z."
        elif rhses == ["Some X are not Z.", "No X are Z."]:
            strongest_syllogism_dict[lhs] = "No X are Z."
        else:
            print(lhs, syllogism_dict[lhs])
    else:
        print(lhs, syllogism_dict[lhs])


syllogism_pairs = []
for lhs1 in strongest_syllogism_dict:
    for lhs2 in strongest_syllogism_dict:

        if lhs1 == lhs2:
            continue

        rhs1 = strongest_syllogism_dict[lhs1]
        rhs2 = strongest_syllogism_dict[lhs2]

        if rhs1 == rhs2:
            continue

        lhs1_s1, lhs1_s2 = lhs1.split("\\n")
        lhs2_s1, lhs2_s2 = lhs2.split("\\n")

        if lhs1_s1 != lhs2_s1 and lhs1_s2 == lhs2_s2 and len(lhs1_s1.split()) == len(lhs2_s1.split()):
            syllogism_pair = {}
            syllogism_pair["lhs1"] = lhs1
            syllogism_pair["lhs2"] = lhs2
            syllogism_pair["rhs1"] = rhs1
            syllogism_pair["rhs2"] = rhs2
            syllogism_pair["role"] = "s1_quantifier"
            syllogism_pair["filler1"] = lhs1_s1.split()[0]
            syllogism_pair["filler2"] = lhs2_s1.split()[0]

            if lhs1_s1.replace(syllogism_pair["filler1"], syllogism_pair["filler2"]) == lhs2_s1:
                syllogism_pairs.append(syllogism_pair)


        if lhs1_s2 != lhs2_s2 and lhs1_s1 == lhs2_s1 and len(lhs1_s2.split()) == len(lhs2_s2.split()):
            syllogism_pair = {}
            syllogism_pair["lhs1"] = lhs1
            syllogism_pair["lhs2"] = lhs2
            syllogism_pair["rhs1"] = rhs1
            syllogism_pair["rhs2"] = rhs2
            syllogism_pair["role"] = "s2_quantifier"
            syllogism_pair["filler1"] = lhs1_s2.split()[0]
            syllogism_pair["filler2"] = lhs2_s2.split()[0]

            if lhs1_s2.replace(syllogism_pair["filler1"], syllogism_pair["filler2"]) == lhs2_s2:
                syllogism_pairs.append(syllogism_pair)

# opticians -> dentists
# cashiers -> accountants
# clerks -> administrators
# tellers -> teachers
# linguists -> professors
# chemists -> lawyers
# porters -> senators
# butchers -> musicians
# barbers -> presidents
# novelists -> philosophers
# florists -> artists
# skaters -> divers
# joggers -> guards
# carpenters -> engineers
# waiters -> servers
# tailors -> directors
# sculptors -> tutors
# actuaries -> psychologists
word_triples = [["psychologists", "tutors", "writers"],
        ["lawyers", "drivers", "dancers"],
        ["dancers", "bankers", "riders"],
        ["farmers", "surfers", "writers"],
        ["hunters", "analysts", "swimmers"],
        ["professors", "divers", "singers"],
        ["models", "directors", "artists"],
        ["riders", "agents", "servers"],
        ["scientists", "philosophers", "artists"],
        ["students", "hikers", "designers"],
        ["assistants", "poets", "scientists"],
        ["lawyers", "workers", "painters"],
        ["doctors", "riders", "investors"],
        ["gamblers", "cleaners", "models"],
        ["guards", "actors", "engineers"],
        ["managers", "administrators", "musicians"],
        ["nurses", "scholars", "buyers"],
        ["riders", "philosophers", "professors"],
        ["divers", "presidents", "cooks"],
        ["surfers", "painters", "senators"],
        ["athletes", "assistants", "chefs"],
        ["administrators", "musicians", "athletes"],
        ["drivers", "senators", "lawyers"],
        ["golfers", "cyclists", "assistants"],
        ["professors", "cooks", "models"],
        ["miners", "teachers", "poets"],
        ["planners", "sailors", "engineers"],
        ["runners", "dentists", "administrators"],
        ["students", "accountants", "doctors"],
        ["therapists", "hikers", "dentists"]]


adjectives = ["happy", "famous", "clever", "tall", "important", "helpful", "popular", "careful", "intelligent", "polite"]


model_name = "openai/gpt-oss-20b"
tokenizer = AutoTokenizer.from_pretrained(model_name)

flattened_words = []
for word_triple in word_triples:
    for word in word_triple:
        tokens = tokenizer([" " + word], return_tensors="pt")["input_ids"][0].tolist()
        if len(tokens) > 1:
            print(word)
            print(tokens)
            print("")
        flattened_words.append(word)

flattened_adjectives = []
for adjective in adjectives:
    tokens = tokenizer([" " + adjective], return_tensors="pt")["input_ids"][0].tolist()
    if len(tokens) > 1:
        print(adjective)
        print(tokens)
        print("")
    flattened_adjectives.append(adjective)


flattened_words = list(set(flattened_words))
#print(len(flattened_words))



def gen_example():

    done = False

    while not done:
        syllogism = random.choice(syllogism_pairs)
        lhs = syllogism["lhs1"]
        rhs = syllogism["rhs1"]

        x = random.choice(flattened_words)
        if random.choice([True, False]):
            x = random.choice(flattened_adjectives) + " " + x

        y = random.choice(flattened_words)
        if random.choice([True, False]):
            y = random.choice(flattened_adjectives) + " " + y

        z = random.choice(flattened_words)
        if random.choice([True, False]):
            z = random.choice(flattened_adjectives) + " " + z

        full_seq = (x + " " + y + " " + z).split()
        if len(list(set(full_seq))) == len(list(full_seq)):
            done = True

        lhs_orig = lhs[:]
        rhs_orig = rhs[:]

        lhs = lhs.replace("X", x).replace("Y", y).replace("Z", z)
        rhs = rhs.replace("X", x).replace("Y", y).replace("Z", z)

    fr_pairs_old = "(" + syllogism["role"] + "," + syllogism["filler1"] + ")"
    fr_pairs_new = "(" + syllogism["role"] + "," + syllogism["filler2"] + ")"

    answer_new = syllogism["rhs2"].replace("X", x).replace("Y", y).replace("Z", z)

    options = "\\nAll X are Z.\\nSome X are Z.\\nNo X are Z.\\nSome X are not Z.".replace("X", x).replace("Y", y).replace("Z", z)
    query = "We are given two premises:\\n" + lhs + "\\n\\nPlease return the first conclusion listed below that follows from these premises:" + options

    query2 = "We are given two premises:\\n" + syllogism["lhs2"].replace("X", x).replace("Y", y).replace("Z", z) + "\\n\\nPlease return the first conclusion listed below that follows from these premises:" + options
    lhs2 = syllogism["lhs2"].replace("X", x).replace("Y", y).replace("Z", z)
    rhs2 = syllogism["rhs2"].replace("X", x).replace("Y", y).replace("Z", z)

    pieces = [query, lhs, rhs, x, y, z, lhs_orig, rhs_orig, answer_new, fr_pairs_old, fr_pairs_new]
    pieces2 = [query2, lhs2, rhs2]
    return "\t".join(pieces), "\t".join(pieces2)

n_interventions = 100


examples = []
for _ in range(n_interventions):
    examples.append(gen_example())

fo_eval = open("base_sentences/interventions_eval.function", "w")
fo = open("base_sentences/interventions.function", "w")

fo_eval.write("sentence\ttarget_seq\tanswer\n")
fo.write("sentence\ttarget_seq\tanswer\tX\tY\tZ\tLHS\tRHS\tnew_answer\tfr_pairs_old\tfr_pairs_new\n")
for example, example_eval in examples:
    fo.write(example + "\n")
    fo_eval.write(example_eval + "\n")
fo.close()
fo_eval.close()








