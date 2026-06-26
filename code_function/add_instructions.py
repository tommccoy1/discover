


for filename in ["sentences.train", "sentences.valid", "sentences.test"]:
    first = True
    fi = open("base_sentences/" + filename, "r")
    fo = open("data/" + filename, "w")

    for line in fi:
        if first:
            fo.write(line)
            first = False
        else:
            fo.write("<|start|>user<|message|>def change(sequence):\\n\\n\\treturn [\"Q\"] + sequence\\n\\ndef alter(sequence):\\n\\n\\treturn sequence[::-1]\\n\\ny = [\"S\", \"M\", \"V\"]\\nx = [\"U\", \"C\"]\\nchange(y)<|end|><|start|>assistant<|channel|>final<|message|>[\"Q\", \"S\", \"M\", \"V\"]<|end|><|start|>user<|message|>" + line.strip().split("\t")[0] + "<|end|><|start|>assistant<|channel|>final" + "\t" + "\t".join(line.strip().split("\t")[1:]) + "\n")

    fi.close()
    fo.close()



fo = open("data/prefix.txt", "w")
fo.write('<|start|>user<|message|>def change(sequence):\\n\\n\\treturn ["Q"] + sequence\\n\\ndef alter(sequence):\\n\\n\\treturn sequence[::-1]\\n\\ny = ["S", "M", "V"]\\nx = ["U", "C"]\\nchange(y)<|end|><|start|>assistant<|channel|>final<|message|>["Q", "S", "M", "V"]<|end|><|start|>user<|message|>\n')
fo.close()



