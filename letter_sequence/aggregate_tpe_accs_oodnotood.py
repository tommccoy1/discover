
import os

count_seen = 0
count_total = 0

fo = open("logs/aggregated_tpe_accs_oodnotood.txt", "w")
fo_agr = open("logs/aggregated_tpe_agrs_oodnotood.txt", "w") 
all_acc_list = []
all_agr_list = []

for model in ["mlp", "gru", "transformer_bottleneck", "transformer"]: 

    for task in ["copy", "reverse", "interleave", "sort"]:

        if task == "sort":
            role_scheme = "abc"
        else:
            role_scheme = "bi"

        accs = []
        agrs = []
        for index in range(10):
            
            count_total += 1

            model_name = "_".join([model, task, "ood", role_scheme, str(index)])


            if model == "transformer":
                filename = "tpe_oodnotood_" + role_scheme + "_encoding_seq_" + model_name + "_0.log"
            else:
                filename = "tpe_oodnotood_" + role_scheme + "_encoding_" + model_name + "_0.log"
            
            if filename not in os.listdir("logs/"):
                continue
            fi = open("logs/" + filename, "r")

            acc = None
            agr = None
            for line in fi:
                if "Test accuracy:" in line:
                    acc = line.strip().split(":")[-1]

                if "Test agreement:" in line:
                    agr = line.strip().split(":")[-1]

            if acc is None or agr is None:
                pass
            else:
                count_seen += 1
                accs.append(str(acc))
                agrs.append(str(agr))

        fo.write("_".join([model, task, role_scheme]) + " <- c(" + ",".join(accs) + ")\n")
        fo_agr.write("_".join([model, task, role_scheme]) + " <- c(" + ",".join(agrs) + ")\n")
        all_acc_list.append("_".join([model, task, role_scheme]))
        all_agr_list.append("_".join([model, task, role_scheme]))

fo.write("\n")


fo.write("\n")
fo.write("all_accs <- c(" + ", ".join(all_acc_list) + ")\n")


print(count_seen, count_total)
