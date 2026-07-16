


for filename in ["sentences_ood.train", "sentences_ood.valid", "sentences_ood.test",
        "sentences_ood.gen1", "sentences_ood.gen2", "sentences_ood.gen3",
        "sentences_ood.gen4", "sentences_ood.gen5", "sentences_ood.gen6",
        "sentences_ood.gen1_valid", "sentences_ood.gen2_valid", "sentences_ood.gen3_valid",
        "sentences_ood.gen4_valid", "sentences_ood.gen5_valid", "sentences_ood.gen6_valid"]:
    first = True
    fi = open("base_sentences/" + filename, "r")
    fo = open("data/" + filename, "w")

    for line in fi:
        if first:
            fo.write(line)
            first = False
        else:
            fo.write("<|start|>user<|message|>Passivize the following sentence: The reporter near the philosopher who stopped the runner admired the poet near the technician who encouraged the scientist.<|end|><|start|>assistant<|channel|>final<|message|>The poet near the technician who encouraged the scientist was admired by the reporter near the philosopher who stopped the runner.<|end|><|start|>user<|message|>Passivize the following sentence: " + line.strip().split("\t")[0] + "<|end|><|start|>assistant<|channel|>final" + "\t" + "\t".join(line.strip().split("\t")[1:]) + "\n")

    fi.close()
    fo.close()


fo = open("data/prefix_ood.txt", "w")
fo.write("<|start|>user<|message|>Passivize the following sentence: The reporter near the philosopher who stopped the runner admired the poet near the technician who encouraged the scientist.<|end|><|start|>assistant<|channel|>final<|message|>The poet near the technician who encouraged the scientist was admired by the reporter near the philosopher who stopped the runner.<|end|><|start|>user<|message|>Passivize the following sentence:\n")
fo.close()




