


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




withheld_1 = [1, 2]
withheld_2 = [4, 5]
withheld_3 = [7, 8]
withheld_1_valid = [3]
withheld_2_valid = [6]
withheld_3_valid = [9]

expressions_w0 = []

expressions_w1 = []
expressions_w2 = []
expressions_w3 = []

expressions_w1_valid = []
expressions_w2_valid = []
expressions_w3_valid = []


for d1 in digits:
    for d2 in digits:
        for d3 in digits:
            for o1, o2 in operations:
                expression = " ".join([d1, o1, d2, o2, d3])
                total = apply_arithmetic(expression.split())

                count_ood = 0
                contains_ood_valid = False
                contains_ood_test = False

                if abs(int(d1)) in withheld_1:
                    count_ood += 1
                    contains_ood_test = True
                if abs(int(d2)) in withheld_2:
                    count_ood += 1
                    contains_ood_test = True
                if abs(int(d3)) in withheld_3:
                    count_ood += 1
                    contains_ood_test = True
                if abs(int(d1)) in withheld_1_valid:
                    count_ood += 1
                    contains_ood_valid = True
                if abs(int(d2)) in withheld_2_valid:
                    count_ood += 1
                    contains_ood_valid = True
                if abs(int(d3)) in withheld_3_valid:
                    count_ood += 1
                    contains_ood_valid = True

                if count_ood == 0:
                    expressions_w0.append([expression, str(total)])

                elif count_ood == 1 and contains_ood_test and not contains_ood_valid:
                    expressions_w1.append([expression, str(total)])
                elif count_ood == 1 and not contains_ood_test and contains_ood_valid:
                    expressions_w1_valid.append([expression, str(total)])

                elif count_ood == 2 and contains_ood_test and not contains_ood_valid:
                    expressions_w2.append([expression, str(total)])
                elif count_ood == 2 and not contains_ood_test and contains_ood_valid:
                    expressions_w2_valid.append([expression, str(total)])

                elif count_ood == 3 and contains_ood_test and not contains_ood_valid:
                    expressions_w3.append([expression, str(total)])
                elif count_ood == 3 and not contains_ood_test and contains_ood_valid:
                    expressions_w3_valid.append([expression, str(total)])



random.shuffle(expressions_w0)
total = len(expressions_w0)


test = expressions_w0[:500]
valid = expressions_w0[500:1000]
train = expressions_w0[1000:]


fo_train = open("base_sentences/sentences_ood.train", "w")
fo_train.write("sentence\ttarget_seq\tanswer\n")
for example in train:
    fo_train.write(example[0] + "\t" + example[0] + "\t" + example[1] + "\n")
fo_train.close()


fo_valid = open("base_sentences/sentences_ood.valid", "w")
fo_valid.write("sentence\ttarget_seq\tanswer\n")
for example in valid:
    fo_valid.write(example[0] + "\t" + example[0] + "\t" + example[1] + "\n")
fo_valid.close()


fo_test = open("base_sentences/sentences_ood.test", "w")
fo_test.write("sentence\ttarget_seq\tanswer\n")
for example in test:
    fo_test.write(example[0] + "\t" + example[0] + "\t" + example[1] + "\n")
fo_test.close()


fo_gen1 = open("base_sentences/sentences_ood.gen1", "w")
fo_gen1.write("sentence\ttarget_seq\tanswer\n")
for example in expressions_w1[:400]:
    fo_gen1.write(example[0] + "\t" + example[0] + "\t" + example[1] + "\n")
fo_gen1.close()

fo_gen2 = open("base_sentences/sentences_ood.gen2", "w")
fo_gen2.write("sentence\ttarget_seq\tanswer\n")
for example in expressions_w2[:400]:
    fo_gen2.write(example[0] + "\t" + example[0] + "\t" + example[1] + "\n")
fo_gen2.close()

fo_gen3 = open("base_sentences/sentences_ood.gen3", "w")
fo_gen3.write("sentence\ttarget_seq\tanswer\n")
for example in expressions_w3[:400]:
    fo_gen3.write(example[0] + "\t" + example[0] + "\t" + example[1] + "\n")
fo_gen3.close()


fo_gen1_valid = open("base_sentences/sentences_ood.gen1_valid", "w")
fo_gen1_valid.write("sentence\ttarget_seq\tanswer\n")
for example in expressions_w1_valid[:400]:
    fo_gen1_valid.write(example[0] + "\t" + example[0] + "\t" + example[1] + "\n")
fo_gen1_valid.close()

fo_gen2_valid = open("base_sentences/sentences_ood.gen2_valid", "w")
fo_gen2_valid.write("sentence\ttarget_seq\tanswer\n")
for example in expressions_w2_valid[:400]:
    fo_gen2_valid.write(example[0] + "\t" + example[0] + "\t" + example[1] + "\n")
fo_gen2_valid.close()

fo_gen3_valid = open("base_sentences/sentences_ood.gen3_valid", "w")
fo_gen3_valid.write("sentence\ttarget_seq\tanswer\n")
for example in expressions_w3_valid[:400]:
    fo_gen3_valid.write(example[0] + "\t" + example[0] + "\t" + example[1] + "\n")
fo_gen3_valid.close()





