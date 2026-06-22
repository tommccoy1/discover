


suffixes = [".train_encodings", ".valid_encodings", ".test_encodings", ".train_encodings.stats"]

for suffix in suffixes:

    for model, layers in [
        ("gemma-3-27b-pt", "1,16,31,46,62"),
        ("gpt2-xl", "1,12,24,36,48"),
        ("gpt-oss-20b", "1,6,12,18,24"),
        ("pythia-12b", "1,9,18,27,36"),
        ("Qwen3-14B", "1,10,20,30,40"),
        ("OLMo-2-1124-13B", "1,10,20,30,40"),
        ("Llama-3.1-8B", "1,8,16,24,32")
        ]:

        for layer in layers.split(","):

            fi = open("/gpfs/radev/home/rtm34/scratch/discover/complex/data/" + model + "_" + layer + "_sentences" + suffix, "r")
            fo_const = open("/gpfs/radev/home/rtm34/scratch/discover/complex/data/" + model + "_" + layer + "_const_parse" + suffix, "w")
            fo_dep = open("/gpfs/radev/home/rtm34/scratch/discover/complex/data/" + model + "_" + layer + "_dep_parse" + suffix, "w")

            
            if suffix == ".train_encodings.stats":
                for line in fi:
                    fo_const.write(line)
                    fo_dep.write(line)
            else:
                    
                fo_const.write("sentence\ttarget_seq\tencoding\n")
                fo_dep.write("sentence\ttarget_seq\tencoding\n")

                first = True
                index2header = {}
                header2index = {}
                for line in fi:
                    if first:
                        parts = line.strip().split("\t")
                        for index, header in enumerate(parts):
                            index2header[index] = header
                            header2index[header] = index
                        first = False
                    else:
                        parts = line.strip().split("\t")
                        sentence = parts[header2index["sentence"]]
                        const_parse = parts[header2index["const_parse"]]
                        dep_parse = parts[header2index["linearized_dep_tree"]]
                        encoding = parts[header2index["encoding"]]

                        fo_const.write(sentence + "\t" + const_parse + "\t" + encoding + "\n")
                        fo_dep.write(sentence + "\t" + dep_parse + "\t" + encoding + "\n")



            fi.close()
            fo_const.close()
            fo_dep.close()

