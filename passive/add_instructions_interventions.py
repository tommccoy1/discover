

for filename in ["interventions.content", "interventions_eval.content", 
        "interventions.adjmove", "interventions_eval.adjmove", 
        "interventions.rcargmove", "interventions_eval.rcargmove", 
        "interventions.rcmove", "interventions_eval.rcmove", 
        "interventions.ppmove", "interventions_eval.ppmove",
        "interventions.ppback1", "interventions_eval.ppback1",
        "interventions.ppback2", "interventions_eval.ppback2",
        "interventions.ppfront1", "interventions_eval.ppfront1",
        "interventions.ppfront2", "interventions_eval.ppfront2",
        "interventions.rcback1", "interventions_eval.rcback1",
        "interventions.rcback2", "interventions_eval.rcback2",
        "interventions.rcfront1", "interventions_eval.rcfront1",
        "interventions.rcfront2", "interventions_eval.rcfront2",
        ]:
    first = True
    fi = open("base_sentences/" + filename, "r")
    fo = open("data/" + filename, "w")

    for line in fi:
        if first:
            fo.write(line)
            first = False
        else:
            fo.write("<|start|>user<|message|>Passivize the following sentence: The swimmer who the polite politician advised avoided the accountant near the clever gardener.<|end|><|start|>assistant<|channel|>final<|message|>The accountant near the clever gardener was avoided by the swimmer who the polite politician advised.<|end|><|start|>user<|message|>Passivize the following sentence: " + line.strip().split("\t")[0] + "<|end|><|start|>assistant<|channel|>final" + "\t" + "\t".join(line.strip().split("\t")[1:]) + "\n")

    fi.close()
    fo.close()






