

for filename in ["sentences.train", "sentences.valid", "sentences.test"]:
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


fo = open("data/prefix.txt", "w")
fo.write("<|start|>user<|message|>Passivize the following sentence: The swimmer who the polite politician advised avoided the accountant near the clever gardener.<|end|><|start|>assistant<|channel|>final<|message|>The accountant near the clever gardener was avoided by the swimmer who the polite politician advised.<|end|><|start|>user<|message|>Passivize the following sentence:\n")
fo.close()

