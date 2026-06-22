


suffixes = [".train", ".valid", ".test"]

for suffix in suffixes:

            fi = open("/gpfs/radev/home/rtm34/scratch/discover/complex/data/sentences" + suffix, "r")
            fo_const = open("/gpfs/radev/home/rtm34/scratch/discover/complex/data/const_parse" + suffix, "w")
            fo_dep = open("/gpfs/radev/home/rtm34/scratch/discover/complex/data/dep_parse" + suffix, "w")

        
            fo_const.write("sentence\ttarget_seq\n")
            fo_dep.write("sentence\ttarget_seq\n")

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

                    fo_const.write(sentence + "\t" + const_parse + "\n")
                    fo_dep.write(sentence + "\t" + dep_parse + "\n")



            fi.close()
            fo_const.close()
            fo_dep.close()

