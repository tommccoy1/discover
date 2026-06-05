
import math


def pretty_print_chart(chart):
    for index, row in enumerate(chart):
        print("ROW " + str(index))
        for cell in row:
            print(cell)
        print("")

def file2grammar(filename):
    fi = open(filename, "r")
    grammar = {}

    for line in fi:
        if line.strip() == "":
            continue
        
        parts = line.strip().split()
        weight = math.log(float(parts[0]))
        lhs = parts[1]
        rhs = tuple(parts[2:])

        if rhs not in grammar:
            grammar[rhs] = []
        grammar[rhs].append([lhs, weight])

    return grammar


def init_chart(sentence_length):
    chart = [[{} for _ in range(sentence_length)] for _ in range(sentence_length)]

    return chart


def initialize_diagonal(chart, grammar, sentence):
    for index, word in enumerate(sentence):
        rhs_candidates = grammar[(word,)]
        for rhs_nt, rhs_logprob in rhs_candidates:
            entry = {}
            entry["logprob"] = rhs_logprob
            entry["backpointer"] = [word]
            chart[index][index][rhs_nt] = entry
    return chart


def fill_in_cell(chart, grammar, index1, index2):

    for midpoint in range(index1, index2):

        position1 = [index1, midpoint]
        position2 = [midpoint+1, index2]

        options1 = chart[position1[0]][position1[1]]
        options2 = chart[position2[0]][position2[1]]

        for option1 in options1:
            logprob1 = options1[option1]["logprob"]
            for option2 in options2:
                logprob2 = options2[option2]["logprob"]
                candidate_rhs = tuple([option1, option2])
               
                if candidate_rhs in grammar:
                    possible_lhs_list = grammar[candidate_rhs]
                    for lhs_nonterm, lhs_logprob in possible_lhs_list:
                        overall_logprob = lhs_logprob + logprob1 + logprob2

                        if lhs_nonterm not in chart[index1][index2]:
                            entry = {}
                            entry["logprob"] = overall_logprob
                            entry["backpointer"] = [[position1, option1], [position2, option2]]
                            chart[index1][index2][lhs_nonterm] = entry
                        elif chart[index1][index2][lhs_nonterm]["logprob"] < overall_logprob:
                            entry = {}
                            entry["logprob"] = overall_logprob
                            entry["backpointer"] = [[position1, option1], [position2, option2]]
                            chart[index1][index2][lhs_nonterm] = entry

    
    return chart


def fill_in_initialized_chart(chart, grammar):

    for offset in range(1, len(chart)):

        for index1 in range(0, len(chart)-offset):

            index2 = index1 + offset

            chart = fill_in_cell(chart, grammar, index1, index2)

    return chart

def children_of_node(chart, index1, index2, nonterminal):

    backpointer = chart[index1][index2][nonterminal]["backpointer"]

    if len(backpointer) == 1:
        return [nonterminal, backpointer]
    else:
        left_child = backpointer[0]
        right_child = backpointer[1]

        left_subtree = children_of_node(chart, left_child[0][0], left_child[0][1], left_child[1])
        right_subtree = children_of_node(chart, right_child[0][0], right_child[0][1], right_child[1])

        return [nonterminal, left_subtree, right_subtree]

def tree_from_chart(chart):
    if "S" not in chart[0][len(chart)-1]:
        return []
    else:
        return children_of_node(chart, 0, len(chart)-1, "S")

def prob_from_chart(chart):
    if "S" not in chart[0][len(chart)-1]:
        return -math.inf
    else:
        return chart[0][len(chart)-1]["S"]["logprob"]


def parse_sentence(sentence, grammar_filename):
    words = sentence.split()

    #print(words)

    grammar = file2grammar(grammar_filename)
    #print(grammar)
    chart = init_chart(len(words))
    chart = initialize_diagonal(chart, grammar, words)
    #print(chart)
    chart = fill_in_initialized_chart(chart, grammar)

    tree = tree_from_chart(chart)
    prob = prob_from_chart(chart)

    #print(chart)
    #print("")
    #for row in chart:
    #    print(row)
    #print("")

    return tree, prob




def tree2string(tree):

    if isinstance(tree, str):
        return tree

    elif len(tree) == 1:
        return tree2string(tree[0])

    elif len(tree) == 2:
        return "[" + tree[0] + " " + tree2string(tree[1]) + " ]"

    elif len(tree) == 3:
        return "[" + tree[0] + " " + tree2string(tree[1]) + " " + tree2string(tree[2]) + " ]"

    else:
        print(len(tree), tree)



def const_parse(sentence, grammar_file):

    tree, prob = parse_sentence(sentence, grammar_file)

    return tree2string(tree)






