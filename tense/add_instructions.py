

for filename in ["sentences.train", "sentences.valid", "sentences.test"]:
    first = True
    fi = open("base_sentences/" + filename, "r")
    fo = open("data/" + filename, "w")

    for line in fi:
        if first:
            fo.write(line)
            first = False
        else:
            fo.write("<|start|>user<|message|>Convert the following sentence to the present tense: The important detective who recommended the astronauts recognized the tall detective.<|end|><|start|>assistant<|channel|>final<|message|>The important detective who recommends the astronauts recognizes the tall detective.<|end|><|start|>user<|message|>Convert the following sentence to the present tense: " + line.strip().split("\t")[0] + "<|end|><|start|>assistant<|channel|>final" + "\t" + "\t".join(line.strip().split("\t")[1:]) + "\n")

    fi.close()
    fo.close()


fo = open("data/prefix.txt", "w")
fo.write("<|start|>user<|message|>Convert the following sentence to the present tense: The important detective who recommended the astronauts recognized the tall detective.<|end|><|start|>assistant<|channel|>final<|message|>The important detective who recommends the astronauts recognizes the tall detective.<|end|><|start|>user<|message|>Convert the following sentence to the present tense:\n")
fo.close()



