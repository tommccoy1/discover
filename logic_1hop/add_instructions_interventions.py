
for filename in ["interventions.content", "interventions_eval.content", 
        "interventions.function", "interventions_eval.function", 
        "interventions.nounswap", "interventions_eval.nounswap"]:
    first = True
    fi = open("base_sentences/" + filename, "r")
    fo = open("data/" + filename, "w")

    for line in fi:
        if first:
            fo.write(line)
            first = False
        else:
            fo.write("<|start|>user<|message|>We are given two premises:\\nNo polite agents are painters.\\nAll gamblers are painters.\\n\\nPlease return the first conclusion listed below that follows from these premises:\\nAll gamblers are polite agents.\\nSome gamblers are polite agents.\\nNo gamblers are polite agents.\\nSome gamblers are not polite agents.<|end|><|start|>assistant<|channel|>final<|message|>No gamblers are polite agents.<|end|><|start|>user<|message|>" + line.strip().split("\t")[0] + "<|end|><|start|>assistant<|channel|>final" + "\t" + "\t".join(line.strip().split("\t")[1:]) + "\n")

    fi.close()
    fo.close()


fo = open("data/prefix.txt", "w")
fo.write('<|start|>user<|message|>We are given two premises:\\nNo polite agents are painters.\\nAll gamblers are painters.\\n\\nPlease return the first conclusion listed below that follows from these premises:\\nAll gamblers are polite agents.\\nSome gamblers are polite agents.\\nNo gamblers are polite agents.\\nSome gamblers are not polite agents.<|end|><|start|>assistant<|channel|>final<|message|>No gamblers are polite agents.<|end|><|start|>user<|message|>We are given two premises:\\n\n')
fo.close()



