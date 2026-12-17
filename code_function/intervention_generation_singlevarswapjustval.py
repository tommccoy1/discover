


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

        x = ""
        for _ in range(random.choice([3])):
            x += random.choice(list(alphabet))

        y = ""
        for _ in range(random.choice([3])):
            y += random.choice(list(alphabet))

        x = list(x)
        y = list(y)

        combined = x + y
        if len(list(set(combined))) == len(combined):
            found_unique = True

    ordering = [("x", x), ("y", y)]
    random.shuffle(ordering)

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

    modified_base_string = ordering_args[1][1]

    lines = []
    lines_modified = []
    for name, value in ordering:
        list_string = '", "'.join([char for char in value])
        lines.append(name + ' = ["' + list_string + '"]\\n')
        lines_modified.append(name.replace("x", "TMP").replace("y", "x").replace("TMP", "y")  + ' = ["' + list_string + '"]\\n')

    lines = "".join(lines)
    lines_modified = "".join(lines_modified)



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
    full_command_modified = f_type_lines + lines_modified + command
    order = [elt[0] for elt in ordering_args]
    order = "".join(order)

    #"var_y_close_bracket": 132, "var_y_comma": 133, "var_y_comma2": 134, "var_y_equals": 135, "var_y_lhs": 136, "var_y_open_bracket": 137, "var_y_open_quote_or_space1": 138, "var_y_open_quote_or_space2": 139, "var_y_value0": 140, "var_y_value1": 141, "var_y_value2"
    fr_old = "(0_var_id,var_x_value0);(0_var_id,var_x_value1);(0_var_id,var_x_value2);(0_var_id,var_x_close_bracket);(0_var_id,var_x_comma);(0_var_id,var_x_comma2);(0_varid,var_x_open_bracket);(0_varid,var_x_open_quote_or_space1);(0_varid,var_x_open_quote_or_space2);(0_var_id,var_y_value0);(0_var_id,var_y_value1);(0_var_id,var_y_value2);(0_var_id,var_y_close_bracket);(0_var_id,var_y_comma);(0_var_id,var_y_comma2);(0_varid,var_y_open_bracket);(0_varid,var_y_open_quote_or_space1);(0_varid,var_y_open_quote_or_space2)"
    fr_new = fr_old.replace("var_x", "TMP").replace("var_y", "var_x").replace("TMP", "var_y")

    #fr_old = fr_old + ";(0_var_lhs,x);(0_var_lhs,y);(0_var_id,var_x_lhs);(0_var_id,var_y_lhs);(0_var_id,var_x_equals);(0_var_id,var_y_equals)"
    #fr_new = fr_new + ";(0_var_lhs,y);(0_var_lhs,x);(0_var_id,var_y_lhs);(0_var_id,var_x_lhs);(0_var_id,var_y_equals);(0_var_id,var_x_equals)"


    #fr_args_old = []
    #fr_args_new = []
    #if arg_name == "x":
    #    for index, (elt_old, elt_new) in enumerate(zip(x, y)):
    #        fr_args_old.append("(0_arg_value" + str(index) + "," + elt_old + ")") 
    #        fr_args_new.append("(0_arg_value" + str(index) + "," + elt_new + ")")
    #elif arg_name == "y":
    #    for index, (elt_old, elt_new) in enumerate(zip(y, x)):
    #        fr_args_old.append("(0_arg_value" + str(index) + "," + elt_old + ")")
    #        fr_args_new.append("(0_arg_value" + str(index) + "," + elt_new + ")")


    #fr_arg_old = ";".join(fr_args_old)
    #fr_arg_new = ";".join(fr_args_new)

    #fr_old = fr_old + ";" + fr_arg_old
    #fr_new = fr_new + ";" + fr_arg_new

    return full_command, change[0], alter[0], "".join(x), "".join(y), order, "".join(modified_string), modified_string, modified_modified_string, fr_old, fr_new, full_command_modified, y, x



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


fo = open("base_sentences/interventions.singlevarswapjustval", "w")
fo_eval = open("base_sentences/interventions_eval.singlevarswapjustval", "w")
fo_eval.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\n")
fo.write("sentence\ttarget_seq\tchange\talter\tx\ty\torder\tanswer_str\tanswer\tnew_answer\tfr_pairs_old\tfr_pairs_new\n")
for example, example_intervention in zip(examples, examples_intervention):
    fo_eval.write(example)
    fo.write(example_intervention)





