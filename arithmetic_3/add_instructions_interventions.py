

for filename in ["interventions.negmove", "interventions_eval.negmove",
                "interventions.content", "interventions_eval.content",
                "interventions.numberswap", "interventions_eval.numberswap",
        ]:
    first = True
    fi = open("base_sentences/" + filename, "r")
    fo = open("data/" + filename, "w")

    for line in fi:
        if first:
            fo.write(line)
            first = False
        else:
            fo.write("<|start|>user<|message|>-9 + 10 * 7<|end|><|start|>assistant<|channel|>final<|message|>61<|end|><|start|>user<|message|>18 * 7 + -9<|end|><|start|>assistant<|channel|>final<|message|>117<|end|><|start|>user<|message|>" + line.strip().split("\t")[0] + "<|end|><|start|>assistant<|channel|>final" + "\t" + "\t".join(line.strip().split("\t")[1:]) + "\n")

    fi.close()
    fo.close()



