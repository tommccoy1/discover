
import os

count_seen = 0
count_total = 0

fo = open("logs/aggregated_tpe_accs_ood_hypsearch.txt", "w")

for model in ["mlp", "gru", "transformer", "transformer_bottleneck"]: 

    for task in ["copy", "reverse", "interleave", "sort"]:

        if task == "sort":
            role_scheme = "abc"
        else:
            role_scheme = "bi"


        accs_gen2 = [[], [], [], []]

        for top_index in range(2):

            best_acc = -1
            best_l1_lambda = None
            for index, l1_lambda in enumerate(["0.0", "0.01", "0.001", "0.0001"]): 
                
                count_total += 1

                model_name = "_".join([model, task, str(top_index)])

                if model == "transformer":
                    filename = "tpe_ood_l1" + l1_lambda + "_" + role_scheme + "_encoding_seq_" + model_name + "_0.log"
                else:
                    filename = "tpe_ood_l1" + l1_lambda + "_" + role_scheme + "_encoding_" + model_name + "_0.log"
                
                if filename not in os.listdir("logs/"):
                    print(filename)
                    continue
                fi = open("logs/" + filename, "r")


                acc_2 = None
                for line in fi:
                    if "Accuracy on .gen2" in line:
                        acc_2 = line.strip().split(":")[-1]

                if acc_2 is None:
                    print(filename)
                    pass
                else:
                    accs_gen2[index].append(acc_2)
                    count_seen += 1

        best_acc = -1
        best_l1_lambda = None
        for index, l1_lambda in enumerate(["0.0", "0.01", "0.001", "0.0001"]):
            avg_acc = (float(accs_gen2[index][0]) + float(accs_gen2[index][1]))/2
            if avg_acc > best_acc:
                best_acc = avg_acc 
                best_l1_lambda = l1_lambda


        fo.write("_".join([model, task, role_scheme, "gen2"]) + "\t" + str(best_l1_lambda) + "\t" + str(best_acc) + "\n")

    fo.write("\n")


print(count_seen, count_total)
