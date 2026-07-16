
import os

count_seen = 0
count_total = 0

fo = open("logs/aggregated_tpe_accs_ood_hypsearch.txt", "w")
fo_all = open("logs/aggregated_all_tpe_accs_ood_hypsearch.txt", "w")

for model in ["mlp", "gru", "transformer", "transformer_bottleneck"]: 

    for task in ["copy", "reverse", "interleave", "sort"]:

        if task == "sort":
            role_scheme = "abc"
        else:
            role_scheme = "bi"


        accs_gen2 = [[], [], [], [], [], []]

        for top_index in range(5):

            best_acc = -1
            best_l21_lambda = None
            for index, l21_lambda in enumerate(["0.0", "0.01", "0.001", "0.0001", "0.00001", "0.000001"]): 
                
                count_total += 1

                model_name = "_".join([model, task, str(top_index)])

                if model == "transformer":
                    filename = "tpe_ood_l21" + l21_lambda + "_" + role_scheme + "_encoding_seq_" + model_name + "_0.log"
                else:
                    filename = "tpe_ood_l21" + l21_lambda + "_" + role_scheme + "_encoding_" + model_name + "_0.log"
                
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
        best_l21_lambda = None
        any_short = False
        for index, l21_lambda in enumerate(["0.0", "0.01", "0.001", "0.0001", "0.00001", "0.000001"]):
            if len(accs_gen2[index]) == 5:
                avg_acc = sum([float(elt) for elt in accs_gen2[index]])/len(accs_gen2[index])
                fo_all.write("_".join([model, task, role_scheme, l21_lambda]) + "\t" + str(avg_acc) + "\n")
                if avg_acc > best_acc:
                    best_acc = avg_acc 
                    best_l21_lambda = l21_lambda
            else:
                any_short = True

        if any_short:
            best_acc = -1
            best_l21_lambda = None


        fo.write("_".join([model, task, role_scheme, "gen2"]) + "\t" + str(best_l21_lambda) + "\t" + str(best_acc) + "\n")

    fo.write("\n")
    fo_all.write("\n")


print(count_seen, count_total)

fo.close()
fo_all.close()
