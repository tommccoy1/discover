

import random


digits = [str(x) for x in [elt - 10 for elt in list(range(1,20))]]
operations = [("*", "+"), ("+", "*")]

expressions = []


def apply_arithmetic(expr_orig):

    expr_string = " ".join(expr_orig)
    expr = expr_string.split()

    if expr[-1] == "=":
        return apply_arithmetic(expr[:-1])

    if expr[-1] == "*" or expr[-1] == "+" or expr[-1] == "-":
        return apply_arithmetic(expr[:-1])

    if "(" in expr:
        if ")" in expr:
            ind_open = expr.index("(")
            ind_close = expr.index(")")
            sub_expr = expr[ind_open+1:ind_close]
            sub_expr_value = apply_arithmetic(sub_expr)
            new_expr = expr[:ind_open] + [str(sub_expr_value)] + expr[ind_close+1:]
            return apply_arithmetic(new_expr)
        else:
            return apply_arithmetic(expr_string.replace("( ", "").split())

    if "*" in expr:
        index_times = expr.index("*")
        n1 = expr[index_times-1]
        n2 = expr[index_times+1]

        new_expr = expr[:index_times-1] + [str(int(n1)*int(n2))] + expr[index_times+2:]

        return apply_arithmetic(new_expr)


    if "+" in expr:
        index_plus = expr.index("+")
        n1 = expr[index_plus-1]
        n2 = expr[index_plus+1]

        new_expr = expr[:index_plus-1] + [str(int(n1)+int(n2))] + expr[index_plus+2:]

        return apply_arithmetic(new_expr)

    if "-" in expr:
        index_minus = expr.index("-")
        n1 = expr[index_minus-1]
        n2 = expr[index_minus+1]

        new_expr = expr[:index_minus-1] + [str(int(n1)-int(n2))] + expr[index_minus+2:]

        return apply_arithmetic(new_expr)

    if len(expr) == 1:
        return int(expr[0])


n_interventions = 100
interventions = []
while len(interventions) < n_interventions:
    found = False
    while not found:
        d1 = random.choice(digits)
        d2 = random.choice(digits)
        d3 = random.choice(digits)

        count_neg = 0
        for num in [d1, d2, d3]:
            if int(num) < 0:
                count_neg += 1

        selected_digits = [abs(int(d1)), abs(int(d2)), abs(int(d3))]
        if len(list(set(selected_digits))) == len(selected_digits) and d1 != "0" and d2 != "0" and d3 != "0":
            if count_neg == 1:
                found = True

    for index, num in enumerate([d1, d2, d3]):
        if int(num) < 0:
            index_neg = index

    o1, o2 = random.choice(operations)

    expression = " ".join([d1, o1, d2, o2, d3])
    total = apply_arithmetic(expression.split())


    if index_neg == 0:
        new_neg_position = random.choice([1, 2])
    elif index_neg == 1:
        new_neg_position = random.choice([0, 2])
    elif index_neg == 2:
        new_neg_position = random.choice([0, 1])

    if index_neg == 0 or new_neg_position == 0:
        continue


    fr_pairs_old = []
    fr_pairs_new = []

    if index_neg == 0:
        old_role = "neg_L_"
        fr_pairs_old.append("(negated_L_," + str(abs(int(d1))) + ")")
        fr_pairs_new.append("(L_," + str(abs(int(d1))) + ")")
    elif index_neg == 1:
        old_role = "neg_R_" + o1
        fr_pairs_old.append("(negated_R_" + o1 + "," + str(abs(int(d2))) + ")")
        fr_pairs_new.append("(R_" + o1 + "," + str(abs(int(d2))) + ")")
    elif index_neg == 2:
        old_role = "neg_RR_" + o1 + o2
        fr_pairs_old.append("(negated_RR_" + o1 + o2 + "," + str(abs(int(d3))) + ")")
        fr_pairs_new.append("(RR_" + o1 + o2 + "," + str(abs(int(d3))) + ")")

    if new_neg_position == 0:
        new_role = "neg_L_"
        fr_pairs_new.append("(negated_L_," + str(abs(int(d1))) + ")")
        fr_pairs_old.append("(L_," + str(abs(int(d1))) + ")")
    elif new_neg_position == 1:
        new_role = "neg_R_" + o1
        fr_pairs_new.append("(negated_R_" + o1 + "," + str(abs(int(d2))) + ")")
        fr_pairs_old.append("(R_" + o1 + "," + str(abs(int(d2))) + ")")
    elif new_neg_position == 2:
        new_role = "neg_RR_" + o1 + o2
        fr_pairs_new.append("(negated_RR_" + o1 + o2 + "," + str(abs(int(d3))) + ")")
        fr_pairs_old.append("(RR_" + o1 + o2 + "," + str(abs(int(d3))) + ")")

    if index_neg == 1 and new_neg_position == 2:
        fr_pairs_old.append("(space_after_OO_" + o1 + o2 + ",)")
        fr_pairs_new.append("(space_after_O_" + o1 + ",)")
    elif index_neg == 2 and new_neg_position == 1:
        fr_pairs_old.append("(space_after_O_" + o1 + ",)")
        fr_pairs_new.append("(space_after_OO_" + o1 + o2 + ",)")


    fr_pairs_old.append("(" + old_role + ",-)")
    fr_pairs_new.append("(" + new_role + ",-)")

    fr_pairs_old = ";".join(fr_pairs_old)
    fr_pairs_new = ";".join(fr_pairs_new)


    new_digits = [d1, d2, d3]
    new_digits[index_neg] = str(-1*int(new_digits[index_neg]))
    new_digits[new_neg_position] = str(-1*int(new_digits[new_neg_position]))
    new_expression = " ".join([new_digits[0], o1, new_digits[1], o2, new_digits[2]])
    new_total = apply_arithmetic(new_expression.split())
    if new_total != total:
        interventions.append([expression, str(total), new_expression, str(new_total), fr_pairs_old, fr_pairs_new])



fo = open("base_sentences/interventions.negmove", "w")
fo_eval = open("base_sentences/interventions_eval.negmove", "w")
fo.write("sentence\ttarget_seq\tanswer\tnew_answer\tfr_pairs_old\tfr_pairs_new\n")
fo_eval.write("sentence\ttarget_seq\tanswer\n")
for example in interventions:
    fo.write(example[0] + "\t" + example[0] + "\t" + example[1] + "\t" + example[3] + "\t" + example[4] + "\t" + example[5] + "\n")
    fo_eval.write(example[2] + "\t" + example[2] + "\t" + example[3] + "\n")
fo.close()
fo_eval.close()





