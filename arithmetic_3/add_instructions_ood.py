


for filename in ["sentences_ood.train", "sentences_ood.valid", "sentences_ood.test",
        "sentences_ood.gen1", "sentences_ood.gen2", "sentences_ood.gen3",
        "sentences_ood.gen1_valid", "sentences_ood.gen2_valid", "sentences_ood.gen3_valid",
        ]:
    first = True
    fi = open("base_sentences/" + filename, "r")
    fo = open("data/" + filename, "w")

    for line in fi:
        if first:
            fo.write(line)
            first = False
        else:
            fo.write("<|start|>user<|message|>-4 * -8 + 1<|end|><|start|>assistant<|channel|>final<|message|>33<|end|><|start|>user<|message|>9 + 7 * -4<|end|><|start|>assistant<|channel|>final<|message|>-19<|end|><|start|>user<|message|>" + line.strip().split("\t")[0] + "<|end|><|start|>assistant<|channel|>final" + "\t" + "\t".join(line.strip().split("\t")[1:]) + "\n")

    fi.close()
    fo.close()


fo = open("data/prefix_ood.txt", "w")
fo.write("<|start|>user<|message|>-4 * -8 + 1<|end|><|start|>assistant<|channel|>final<|message|>33<|end|><|start|>user<|message|>9 + 7 * -4<|end|><|start|>assistant<|channel|>final<|message|>-19<|end|><|start|>user<|message|>\n")
fo.close()



