

import random





def suffix(text, ending):

    text = text + [ending]

    return text


def prefix(text, start):

    text = [start] + text

    return text


def repeat(text, count):

    text = text * count

    return text


def reverse(text):

    return text[::-1]

def sort_list(text):
    return sorted(text)


def mod_value(text, new_value, index):
    text[index] = new_value

    return text


alphabet = "ABCDEFGHIJKLMNOPQRSTUVWX"

withheld_1 = "AB"
withheld_2 = "EF"
withheld_3 = "IJ"
withheld_4 = "MN"
withheld_5 = "QR"
withheld_6 = "UV"


withheld_1_valid = "CD"
withheld_2_valid = "GH"
withheld_3_valid = "KL"
withheld_4_valid = "OP"
withheld_5_valid = "ST"
withheld_6_valid = "WX"

def gen_full(n_withheld, valid=False):

    withheld_pairs = list(range(6))
    withheld_lists_valid = [withheld_1_valid, withheld_2_valid, withheld_3_valid, withheld_4_valid, withheld_5_valid, withheld_6_valid]
    withheld_lists = [withheld_1, withheld_2, withheld_3, withheld_4, withheld_5, withheld_6]
    random.shuffle(withheld_pairs)
    to_withhold = withheld_pairs[:n_withheld]


    found_unique = False
    while not found_unique:
        letters = []
        for index in range(6):
            if index in to_withhold:
                if valid:
                    letters.append(random.choice(list(withheld_lists_valid[index])))
                else:
                    letters.append(random.choice(list(withheld_lists[index])))
            else:
                found = False
                while not found:
                    letter_choice = random.choice(list(alphabet))
                    if letter_choice not in list(withheld_lists[index]) + list(withheld_lists_valid[index]):
                        found = True
                letters.append(letter_choice)
        if len(list(set(letters))) == len(letters):
            found_unique = True
            x = letters[:3]
            y = letters[3:]


    ordering = [("x", x), ("y", y)]

    lines = []
    for name, value in ordering:
        list_string = '", "'.join([char for char in value])
        lines.append(name + ' = ["' + list_string + '"]\\n')

    lines = "".join(lines)

    ordering_args = [("x", x), ("y", y)]
    random.shuffle(ordering_args)

    arg_name = ordering_args[0][0]
    base_string = ordering_args[0][1]


    rep_count = random.choice([2, 3, 4])
    mod_index = random.choice(list(range(len(base_string))))

    found_unique_extras = False
    while not found_unique_extras:
        suffix_letter = "Z"
        prefix_letter = "Y"

        new_letters = [suffix_letter, prefix_letter]
        combined = x + y + new_letters
        if len(list(set(combined))) == len(combined):
            found_unique_extras = True


    f_types = [
            ("suffix_" + suffix_letter, lambda x: suffix(x, suffix_letter), "def NAME(sequence):\\n\\n\\treturn sequence + [\"" + str(suffix_letter) + "\"]\\n\\n"),
            ("prefix_" + prefix_letter, lambda x: prefix(x, prefix_letter), "def NAME(sequence):\\n\\n\\treturn [\"" + str(prefix_letter) + "\"] + sequence\\n\\n"),
            ]

    change = f_types[0]
    alter = f_types[1]

    f_type_vars = [("change", change), ("alter", alter)]
    f_type_lines = []
    for name, value in f_type_vars:
        f_type_line = value[2].replace("NAME", name)
        f_type_lines.append(f_type_line)
    f_type_lines = "".join(f_type_lines)


    f_type = random.choice(f_type_vars)
    f_name = f_type[0]
    f_category = f_type[1][0]
    f_funct = f_type[1][1]

    modified_string = f_funct(base_string)
    command = f_name + "(" + arg_name + ")"

    full_command = f_type_lines + lines + command
    order = [elt[0] for elt in ordering_args]
    order = "".join(order)

    return full_command, change[0], alter[0], "".join(x), "".join(y), order, "".join(modified_string), modified_string



def example_and_function(n_withheld, valid=False):

    done = False
    while not done:
        query, change, alter, x, y, order, answer_str, answer = gen_full(n_withheld, valid=valid)
        done = True

    return query, change, alter, x, y, order, answer_str, answer

n_train = 200000
n_valid = 1000
n_test = 1000
n_gen = 400


examples = []
for _ in range(n_train + n_valid + n_test):
    query, change, alter, x, y, order, answer_str, answer = example_and_function(0)
    example = query + "\t" + query + "\t" + change + "\t" + alter + "\t" + str(x) + "\t" + str(y) + "\t" + order + "\t" +  str(answer_str) + "\t" + str(answer) + "\n"
    example = example.replace("'", '"')
    examples.append(example)

examples_w1 = []
for _ in range(n_gen):
    query, change, alter, x, y, order, answer_str, answer = example_and_function(1)
    example = query + "\t" + query + "\t" + change + "\t" + alter + "\t" + str(x) + "\t" + str(y) + "\t" + order + "\t" +  str(answer_str) + "\t" + str(answer) + "\n"
    example = example.replace("'", '"')
    examples_w1.append(example)

examples_w2 = []
for _ in range(n_gen):
    query, change, alter, x, y, order, answer_str, answer = example_and_function(2)
    example = query + "\t" + query + "\t" + change + "\t" + alter + "\t" + str(x) + "\t" + str(y) + "\t" + order + "\t" +  str(answer_str) + "\t" + str(answer) + "\n"
    example = example.replace("'", '"')
    examples_w2.append(example)

examples_w3 = []
for _ in range(n_gen):
    query, change, alter, x, y, order, answer_str, answer = example_and_function(3)
    example = query + "\t" + query + "\t" + change + "\t" + alter + "\t" + str(x) + "\t" + str(y) + "\t" + order + "\t" +  str(answer_str) + "\t" + str(answer) + "\n"
    example = example.replace("'", '"')
    examples_w3.append(example)

examples_w4 = []
for _ in range(n_gen):
    query, change, alter, x, y, order, answer_str, answer = example_and_function(4)
    example = query + "\t" + query + "\t" + change + "\t" + alter + "\t" + str(x) + "\t" + str(y) + "\t" + order + "\t" +  str(answer_str) + "\t" + str(answer) + "\n"
    example = example.replace("'", '"')
    examples_w4.append(example)

examples_w5 = []
for _ in range(n_gen):
    query, change, alter, x, y, order, answer_str, answer = example_and_function(5)
    example = query + "\t" + query + "\t" + change + "\t" + alter + "\t" + str(x) + "\t" + str(y) + "\t" + order + "\t" +  str(answer_str) + "\t" + str(answer) + "\n"
    example = example.replace("'", '"')
    examples_w5.append(example)

examples_w6 = []
for _ in range(n_gen):
    query, change, alter, x, y, order, answer_str, answer = example_and_function(6)
    example = query + "\t" + query + "\t" + change + "\t" + alter + "\t" + str(x) + "\t" + str(y) + "\t" + order + "\t" +  str(answer_str) + "\t" + str(answer) + "\n"
    example = example.replace("'", '"')
    examples_w6.append(example)



examples_w1_valid = []
for _ in range(n_gen):
    query, change, alter, x, y, order, answer_str, answer = example_and_function(1, valid=True)
    example = query + "\t" + query + "\t" + change + "\t" + alter + "\t" + str(x) + "\t" + str(y) + "\t" + order + "\t" +  str(answer_str) + "\t" + str(answer) + "\n"
    example = example.replace("'", '"')
    examples_w1_valid.append(example)


examples_w2_valid = []
for _ in range(n_gen):
    query, change, alter, x, y, order, answer_str, answer = example_and_function(2, valid=True)
    example = query + "\t" + query + "\t" + change + "\t" + alter + "\t" + str(x) + "\t" + str(y) + "\t" + order + "\t" +  str(answer_str) + "\t" + str(answer) + "\n"
    example = example.replace("'", '"')
    examples_w2_valid.append(example)


examples_w3_valid = []
for _ in range(n_gen):
    query, change, alter, x, y, order, answer_str, answer = example_and_function(3, valid=True)
    example = query + "\t" + query + "\t" + change + "\t" + alter + "\t" + str(x) + "\t" + str(y) + "\t" + order + "\t" +  str(answer_str) + "\t" + str(answer) + "\n"
    example = example.replace("'", '"')
    examples_w3_valid.append(example)


examples_w4_valid = []
for _ in range(n_gen):
    query, change, alter, x, y, order, answer_str, answer = example_and_function(4, valid=True)
    example = query + "\t" + query + "\t" + change + "\t" + alter + "\t" + str(x) + "\t" + str(y) + "\t" + order + "\t" +  str(answer_str) + "\t" + str(answer) + "\n"
    example = example.replace("'", '"')
    examples_w4_valid.append(example)


examples_w5_valid = []
for _ in range(n_gen):
    query, change, alter, x, y, order, answer_str, answer = example_and_function(5, valid=True)
    example = query + "\t" + query + "\t" + change + "\t" + alter + "\t" + str(x) + "\t" + str(y) + "\t" + order + "\t" +  str(answer_str) + "\t" + str(answer) + "\n"
    example = example.replace("'", '"')
    examples_w5_valid.append(example)



examples_w6_valid = []
for _ in range(n_gen):
    query, change, alter, x, y, order, answer_str, answer = example_and_function(6, valid=True)
    example = query + "\t" + query + "\t" + change + "\t" + alter + "\t" + str(x) + "\t" + str(y) + "\t" + order + "\t" +  str(answer_str) + "\t" + str(answer) + "\n"
    example = example.replace("'", '"')
    examples_w6_valid.append(example)





fo = open("base_sentences/sentences_ood.train", "w")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
for example in examples[:n_train]:
    fo.write(example)
fo.close()

fo = open("base_sentences/sentences_ood.valid", "w")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
for example in examples[n_train:n_train+n_valid]:
    fo.write(example)
fo.close()

fo = open("base_sentences/sentences_ood.test", "w")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
for example in examples[n_train+n_valid:]:
    fo.write(example)
fo.close()


fo = open("base_sentences/sentences_ood.gen1", "w")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
for example in examples_w1:
    fo.write(example)
fo.close()


fo = open("base_sentences/sentences_ood.gen2", "w")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
for example in examples_w2:
    fo.write(example)
fo.close()

fo = open("base_sentences/sentences_ood.gen3", "w")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
for example in examples_w3:
    fo.write(example)
fo.close()

fo = open("base_sentences/sentences_ood.gen4", "w")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
for example in examples_w4:
    fo.write(example)
fo.close()

fo = open("base_sentences/sentences_ood.gen5", "w")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
for example in examples_w5:
    fo.write(example)
fo.close()

fo = open("base_sentences/sentences_ood.gen6", "w")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
for example in examples_w6:
    fo.write(example)
fo.close()







fo = open("base_sentences/sentences_ood.gen1_valid", "w")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
for example in examples_w1_valid:
    fo.write(example)
fo.close()

fo = open("base_sentences/sentences_ood.gen2_valid", "w")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
for example in examples_w2_valid:
    fo.write(example)
fo.close()

fo = open("base_sentences/sentences_ood.gen3_valid", "w")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
for example in examples_w3_valid:
    fo.write(example)
fo.close()

fo = open("base_sentences/sentences_ood.gen4_valid", "w")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
for example in examples_w4_valid:
    fo.write(example)
fo.close()

fo = open("base_sentences/sentences_ood.gen5_valid", "w")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
for example in examples_w5_valid:
    fo.write(example)
fo.close()

fo = open("base_sentences/sentences_ood.gen6_valid", "w")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
for example in examples_w6_valid:
    fo.write(example)
fo.close()






