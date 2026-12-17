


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



alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def gen_full():

    found_unique = False
    while not found_unique:

        lengths = random.choice([[1,2], [2,3]])
        random.shuffle(lengths)
        x_length = lengths[0]
        y_length = lengths[1]

        x = ""
        for _ in range(x_length):
            x += random.choice(list(alphabet))

        y = ""
        for _ in range(y_length):
            y += random.choice(list(alphabet))

        x = list(x)
        y = list(y)

        combined = x + y
        if len(list(set(combined))) == len(combined):
            found_unique = True

    ordering = [("x", x), ("y", y)]
    random.shuffle(ordering)


    if len(x) == 1 and len(y) == 2:
        if ordering[0][0] == "x":
            fr_old = "(var_second_y_value1," + y[1] + ");(var_second_y_comma,\",);(var_second_y_open_quote_or_space1,\")"
            fr_new = "(var_first_x_value1," + y[1] + ");(var_first_x_comma,\",);(var_first_x_open_quote_or_space1,\")"
        if ordering[0][0] == "y":
            fr_old = "(var_first_y_value1," + y[1] + ");(var_first_y_comma,\",);(var_first_y_open_quote_or_space1,\")"
            fr_new = "(var_second_x_value1," + y[1] + ");(var_second_x_comma,\",);(var_second_x_open_quote_or_space1,\")"
        x_new = x + [y[1]]
        y_new = y[:1]
    elif len(y) == 1 and len(x) == 2:
        if ordering[0][0] == "x":
            fr_new = "(var_second_y_value1," + x[1] + ");(var_second_y_comma,\",);(var_second_y_open_quote_or_space1,\")"
            fr_old = "(var_first_x_value1," + x[1] + ");(var_first_x_comma,\",);(var_first_x_open_quote_or_space1,\")"
        if ordering[0][0] == "y":
            fr_new = "(var_first_y_value1," + x[1] + ");(var_first_y_comma,\",);(var_first_y_open_quote_or_space1,\")"
            fr_old = "(var_second_x_value1," + x[1] + ");(var_second_x_comma,\",);(var_second_x_open_quote_or_space1,\")"
        x_new = x[:1]
        y_new = y + [x[1]]
    elif len(x) == 2 and len(y) == 3:
        if ordering[0][0] == "x":
            fr_old = "(var_second_y_value2," + y[2] + ");(var_second_y_comma2,\",);(var_second_y_open_quote_or_space2,\")"
            fr_new = "(var_first_x_value2," + y[2] + ");(var_first_x_comma2,\",);(var_first_x_open_quote_or_space2,\")"
        if ordering[0][0] == "y":
            fr_old = "(var_first_y_value2," + y[2] + ");(var_first_y_comma2,\",);(var_first_y_open_quote_or_space2,\")"
            fr_new = "(var_second_x_value2," + y[2] + ");(var_second_x_comma2,\",);(var_second_x_open_quote_or_space2,\")"
        x_new = x + [y[2]]
        y_new = y[:2]
    elif len(y) == 2 and len(x) == 3:
        if ordering[0][0] == "x":
            fr_new = "(var_second_y_value2," + x[2] + ");(var_second_y_comma2,\",);(var_second_y_open_quote_or_space2,\")"
            fr_old = "(var_first_x_value2," + x[2] + ");(var_first_x_comma2,\",);(var_first_x_open_quote_or_space2,\")"
        if ordering[0][0] == "y":
            fr_new = "(var_first_y_value2," + x[2] + ");(var_first_y_comma2,\",);(var_first_y_open_quote_or_space2,\")"
            fr_old = "(var_second_x_value2," + x[2] + ");(var_second_x_comma2,\",);(var_second_x_open_quote_or_space2,\")"
        x_new = x[:2]
        y_new = y + [x[2]]



    lines = []
    lines_new = []
    for name, value in ordering:
        list_string = '", "'.join([char for char in value])
        lines.append(name + ' = ["' + list_string + '"]\\n')

        if name == "x":
            new_list_string = '", "'.join([char for char in x_new])
        else:
            new_list_string = '", "'.join([char for char in y_new])
        lines_new.append(name + ' = ["' + new_list_string + '"]\\n')


    lines = "".join(lines)
    lines_new = "".join(lines_new)

    ordering_args = [("x", x), ("y", y)]
    random.shuffle(ordering_args)

    arg_name = ordering_args[0][0]
    base_string = ordering_args[0][1]
    if arg_name == "x":
        modified_base_string = x_new
    else:
        modified_base_string = y_new

    rep_count = random.choice([2, 3, 4])


    found_unique_extras = False
    while not found_unique_extras:
        suffix_letter = random.choice(list(alphabet))
        prefix_letter = random.choice(list(alphabet))
        mod_letter = random.choice(list(alphabet))

        new_letters = [suffix_letter, prefix_letter, mod_letter]
        combined = x + y + new_letters
        if len(list(set(combined))) == len(combined):
            found_unique_extras = True

    f_types = [
            ("reverse", lambda x: reverse(x), "def NAME(sequence):\\n\\n\\treturn sequence[::-1]\\n\\n"),
            ("sort", lambda x: sort_list(x), "def NAME(sequence):\\n\\n\\treturn sorted(sequence)\\n\\n"),
            ("repeat_" + str(rep_count), lambda x: repeat(x, rep_count), "def NAME(sequence):\\n\\n\\treturn sequence * " + str(rep_count) + "\\n\\n"),
            ("suffix_" + suffix_letter, lambda x: suffix(x, suffix_letter), "def NAME(sequence):\\n\\n\\treturn sequence + [\"" + str(suffix_letter) + "\"]\\n\\n"),
            ("prefix_" + prefix_letter, lambda x: prefix(x, prefix_letter), "def NAME(sequence):\\n\\n\\treturn [\"" + str(prefix_letter) + "\"] + sequence\\n\\n"),
            ]



    random.shuffle(f_types)
    change = f_types[0]
    alter = f_types[1]

    f_type_vars = [("change", change), ("alter", alter)]
    random.shuffle(f_type_vars)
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
    modified_modified_string = f_funct(modified_base_string)
    command = f_name + "(" + arg_name + ")"

    full_command = f_type_lines + lines + command
    full_command_modified = f_type_lines + lines_new + command
    order = [elt[0] for elt in ordering_args]
    order = "".join(order)


    return full_command, change[0], alter[0], "".join(x), "".join(y), order, "".join(modified_string), modified_string, modified_modified_string, fr_old, fr_new, full_command_modified, x_new, y_new



def example_and_function():

    done = False
    while not done:
        query, change, alter, x, y, order, answer_str, answer, new_answer, fr_pairs_old, fr_pairs_new, full_command_modified, modified_x, modified_y = gen_full()
        done = True

    return query, change, alter, x, y, order, answer_str, answer, new_answer, fr_pairs_old, fr_pairs_new, full_command_modified, modified_x, modified_y


n_intervention = 100


examples = []
examples_intervention = []
for _ in range(n_intervention):
    query, change, alter, x, y, order, answer_str, answer, new_answer, fr_pairs_old, fr_pairs_new, full_command_modified, modified_x, modified_y = example_and_function()
    example = full_command_modified + "\t" + full_command_modified + "\t" + change + "\t" + alter + "\t" + str(modified_x) + "\t" + str(modified_y) + "\t" + order + "\t" + "".join(new_answer) + "\t" + str(new_answer) + "\n"
    example = example.replace("'", '"')

    example_intervention = query + "\t" + query + "\t" + change + "\t" + alter + "\t" + str(x) + "\t" + str(y) + "\t" + order + "\t" +  str(answer_str) + "\t" + str(answer) + "\t" + str(new_answer) + "\t" + fr_pairs_old + "\t" + fr_pairs_new + "\n"
    example_intervention = example_intervention.replace("'", '"')

    examples.append(example)
    examples_intervention.append(example_intervention)


fo = open("base_sentences/interventions.listmove", "w")
fo_eval = open("base_sentences/interventions_eval.listmove", "w")
fo_eval.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\tnew_answer\tfr_pairs_old\tfr_pairs_new\n")
for example, example_intervention in zip(examples, examples_intervention):
    fo_eval.write(example)
    fo.write(example_intervention)





