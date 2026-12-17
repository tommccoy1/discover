

fo = open("logs/aggregated_intervention_acc.txt", "w")

total_seen = 0
total_count = 0

all_accs = []

for architecture in ["mlp", "gru", "transformer_bottleneck"]:

    for task in ["copy", "reverse", "interleave", "sort"]:

        for suffix in ["ltr", "rtl", "bi", "bow", "tree", "abc"]:
            accs = []
            for index in range(10):
                fi = open("logs/" + architecture + "_" + task + "_" + str(index) + ".interventions_" + suffix + "_log", "r")

                total_count += 1
                for line in fi:
                    if "Accuracy on " + suffix + " interventions" in line:
                        acc = line.strip().split(":")[-1].strip()
                fi.close()
                accs.append(acc)
                total_seen += 1

            fo.write("_".join([architecture, task, suffix]) + " <- " + "c(" + ",".join(accs) + ")\n")

            
            if task == "sort":
                if suffix == "abc":
                    all_accs.append("_".join([architecture, task, suffix]))
            else:
                if suffix == "bi":
                    all_accs.append("_".join([architecture, task, suffix]))

        fo.write("\n")
    fo.write("\n")

fo.write("all_accs <- c(" + ", ".join(all_accs) + ")\n")

fo.close()

print(total_seen, total_count)



