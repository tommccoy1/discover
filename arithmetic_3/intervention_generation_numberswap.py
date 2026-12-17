

import random


digits = [str(x) for x in [elt - 10 for elt in list(range(10,20))]]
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
for _ in range(n_interventions):
    found = False
    while not found:
        d1 = random.choice(digits)
        d2 = random.choice(digits)
        d3 = random.choice(digits)

        selected_digits = [abs(int(d1)), abs(int(d2)), abs(int(d3))]
        if len(list(set(selected_digits))) == len(selected_digits) and d1 != "0" and d2 != "0" and d3 != "0":
            found = True

    o1, o2 = random.choice(operations)

    expression = " ".join([d1, o1, d2, o2, d3])
    total = apply_arithmetic(expression.split())

    to_swap = random.choice(["12", "13", "23"])
    if to_swap == "12":
        new_expression = " ".join([d2, o1, d1, o2, d3])
        if o1 == "+" and o2 == "*":
            fr_pairs_old = "(L_," + d1 + ");(R_+," + d2 + ")"
            fr_pairs_new = "(R_+," + d1 + ");(L_," + d2 + ")"
        elif o1 == "*" and o2 == "+":
            fr_pairs_old = "(L_," + d1 + ");(R_*," + d2 + ")"
            fr_pairs_new = "(R_*," + d1 + ");(L_," + d2 + ")"

    elif to_swap == "13":
        new_expression = " ".join([d3, o1, d2, o2, d1])
        if o1 == "+" and o2 == "*":
            fr_pairs_old = "(L_," + d1 + ");(RR_+*," + d3 + ")"
            fr_pairs_new = "(RR_+*," + d1 + ");(L_," + d3 + ")"
        elif o1 == "*" and o2 == "+":
            fr_pairs_old = "(L_," + d1 + ");(RR_*+," + d3 + ")"
            fr_pairs_new = "(RR_*+," + d1 + ");(L_," + d3 + ")"

    elif to_swap == "23":
        new_expression = " ".join([d1, o1, d3, o2, d2])
        if o1 == "+" and o2 == "*":
            fr_pairs_old = "(R_+," + d2 + ");(RR_+*," + d3 + ")"
            fr_pairs_new = "(RR_+*," + d2 + ");(R_+," + d3 + ")"
        elif o1 == "*" and o2 == "+":
            fr_pairs_old = "(R_*," + d2 + ");(RR_*+," + d3 + ")"
            fr_pairs_new = "(RR_*+," + d2 + ");(R_*," + d3 + ")"


    new_total = apply_arithmetic(new_expression.split())
    if new_total == total:
        continue


    interventions.append([expression, str(total), new_expression, str(new_total), fr_pairs_old, fr_pairs_new])


fo = open("base_sentences/interventions.numberswap", "w")
fo_eval = open("base_sentences/interventions_eval.numberswap", "w")
fo.write("sentence\ttarget_seq\tanswer\tnew_answer\tfr_pairs_old\tfr_pairs_new\n")
fo_eval.write("sentence\ttarget_seq\tanswer\n")
for example in interventions:
    fo.write(example[0] + "\t" + example[0] + "\t" + example[1] + "\t" + example[3] + "\t" + example[4] + "\t" + example[5] + "\n")
    fo_eval.write(example[2] + "\t" + example[2] + "\t" + example[3] + "\n")
fo.close()
fo_eval.close()





