

for filename in ["interventions.content", "interventions_eval.content",
                "interventions.adjmove", "interventions_eval.adjmove",
                "interventions.ppmove", "interventions_eval.ppmove",
                "interventions.rcmove", "interventions_eval.rcmove",
                "interventions.rcargmove", "interventions_eval.rcargmove",
        ]:
    first = True
    fi = open("base_sentences/" + filename, "r")
    fo = open("data/" + filename, "w")

    for line in fi:
        if first:
            fo.write(line)
            first = False
        else:
            fo.write("<|start|>user<|message|>Convert the following sentence to a yes/no question: The professor who the painter will encourage would visit the musician near the famous runner.<|end|><|start|>assistant<|channel|>final<|message|>Would the professor who the painter will encourage visit the musician near the famous runner?<|end|><|start|>user<|message|>Convert the following sentence to a yes/no question: " + line.strip().split("\t")[0] + "<|end|><|start|>assistant<|channel|>final" + "\t" + "\t".join(line.strip().split("\t")[1:]) + "\n")

    fi.close()
    fo.close()




