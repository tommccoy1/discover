
import os

count_seen = 0
count_total = 0

fo = open("logs/aggregated_tpe_accs.txt", "w")

for model in ["mlp", "gru", "transformer", "transformer_bottleneck"]: 

    for task in ["copy", "reverse", "interleave", "sort"]:

        for role_scheme in ["ltr", "rtl", "bi", "wickel", "tree", "bow", "abc"]:

            accs = []
            for index in range(10):
                
                count_total += 1

                model_name = "_".join([model, task, str(index)])


                if model == "transformer":
                    filename = "tpe_" + role_scheme + "_encoding_seq_" + model_name + "_0.log"
                else:
                    filename = "tpe_" + role_scheme + "_encoding_" + model_name + "_0.log"
                
                if filename not in os.listdir("logs/"):
                    continue
                fi = open("logs/" + filename, "r")


                acc = None
                for line in fi:
                    if "Test accuracy:" in line:
                        acc = line.strip().split(":")[-1]

                if acc is None:
                    pass
                else:
                    count_seen += 1
                    accs.append(str(acc))

            fo.write("_".join([model, task, role_scheme]) + " <- c(" + ",".join(accs) + ")\n")

    fo.write("\n")


print(count_seen, count_total)
