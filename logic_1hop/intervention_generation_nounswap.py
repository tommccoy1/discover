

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




swappable_syllogism_dict = {}
for lhs in strongest_syllogism_dict:
    parts = lhs.split("\\n")
    part1, part2 = parts
    new_part1 = part1.replace("Z", "TEMP").replace("Y", "Z").replace("TEMP", "Y")
    new_part2 = part2.replace("Y", "TEMP").replace("X", "Y").replace("TEMP", "X")

    new_lhs_1 = new_part1 + "\\n" + part2
    new_lhs_2 = part1 + "\\n" + new_part2

    if new_lhs_1 in strongest_syllogism_dict:
        if strongest_syllogism_dict[new_lhs_1] != strongest_syllogism_dict[lhs]:
            if lhs not in swappable_syllogism_dict:
                swappable_syllogism_dict[lhs] = []
            swappable_syllogism_dict[lhs].append([new_lhs_1, "s1"])
    
    if new_lhs_2 in strongest_syllogism_dict:
        if strongest_syllogism_dict[new_lhs_2] != strongest_syllogism_dict[lhs]:
            if lhs not in swappable_syllogism_dict:
                swappable_syllogism_dict[lhs] = []
            swappable_syllogism_dict[lhs].append([new_lhs_2, "s2"])

#print(swappable_syllogism_dict)
#
#for lhs in swappable_syllogism_dict:
#    for new_lhs in swappable_syllogism_dict[lhs]:
#        print(lhs, strongest_syllogism_dict[lhs])
#        print(new_lhs, strongest_syllogism_dict[new_lhs])
#        print("")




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

def gen_example():

    done = False

    while not done:
        lhs = random.choice(list(swappable_syllogism_dict.keys()))
        lhs_new, replaced_sentence = random.choice(swappable_syllogism_dict[lhs])

        rhs = strongest_syllogism_dict[lhs]
        rhs_new = strongest_syllogism_dict[lhs_new]

        x = random.choice(flattened_words)
        y = random.choice(flattened_words)
        z = random.choice(flattened_words)

        full_seq = (x + " " + y + " " + z).split()
        if len(list(set(full_seq))) == len(list(full_seq)):
            done = True

        lhs_orig = lhs[:]
        rhs_orig = rhs[:]

        lhs = lhs.replace("X", x).replace("Y", y).replace("Z", z)
        rhs = rhs.replace("X", x).replace("Y", y).replace("Z", z)

        s1_orig, s2_orig = lhs.replace(".", "").split("\\n")
        s1_words = s1_orig.split()
        s2_words = s2_orig.split()
        s1_subj = s1_words[1]
        s1_obj = s1_words[-1]
        s2_subj = s2_words[1]
        s2_obj = s2_words[-1]



    if replaced_sentence == "s1":
        fr_pairs_old = "(s1_subj," + s1_subj + ");(s1_obj," + s1_obj + ")"
        fr_pairs_new = "(s1_obj," + s1_subj + ");(s1_subj," + s1_obj + ")"
    elif replaced_sentence == "s2":
        fr_pairs_old = "(s2_subj," + s2_subj + ");(s2_obj," + s2_obj + ")"
        fr_pairs_new = "(s2_obj," + s2_subj + ");(s2_subj," + s2_obj + ")"

    answer_new = rhs_new.replace("X", x).replace("Y", y).replace("Z", z)

    options = "\\nAll X are Z.\\nSome X are Z.\\nNo X are Z.\\nSome X are not Z.".replace("X", x).replace("Y", y).replace("Z", z)
    query = "We are given two premises:\\n" + lhs + "\\n\\nPlease return the first conclusion listed below that follows from these premises:" + options
    pieces = [query, lhs, rhs, x, y, z, lhs_orig, rhs_orig, answer_new, fr_pairs_old, fr_pairs_new]

    query2 = "We are given two premises:\\n" + lhs_new.replace("X", x).replace("Y", y).replace("Z", z) + "\\n\\nPlease return the first conclusion listed below that follows from these premises:" + options
    pieces2 = [query2, lhs_new, answer_new]
    return "\t".join(pieces), "\t".join(pieces2)


n_interventions = 100


examples = []
for _ in range(n_interventions):
    examples.append(gen_example())


fo = open("base_sentences/interventions.nounswap", "w")
fo_eval = open("base_sentences/interventions_eval.nounswap", "w")

fo_eval.write("sentence\ttarget_seq\tanswer\n")
fo.write("sentence\ttarget_seq\tanswer\tX\tY\tZ\tLHS\tRHS\tnew_answer\tfr_pairs_old\tfr_pairs_new\n")
for example, example_eval in examples:
    fo.write(example + "\n")
    fo_eval.write(example_eval + "\n")
fo.close()
fo_eval.close()








