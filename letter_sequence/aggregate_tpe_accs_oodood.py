
import os

count_seen = 0
count_total = 0

fo = open("logs/aggregated_tpe_accs_oodood.txt", "w")
fo_agr = open("logs/aggregated_tpe_agrs_oodood.txt", "w")

all_accs = []
all_agrs = []

for model in ["mlp", "gru", "transformer_bottleneck", "transformer"]: 

    for task in ["copy", "reverse", "interleave", "sort"]:

        if task == "sort":
            role_scheme = "abc"
        else:
            role_scheme = "bi"


        accs_gen0 = []
        accs_gen1 = []
        accs_gen2 = []
        accs_gen3 = []
        accs_gen4 = []

        agrs_gen0 = []
        agrs_gen1 = []
        agrs_gen2 = []
        agrs_gen3 = []
        agrs_gen4 = []

        for index in range(10):
            
            count_total += 1

            model_name = "_".join([model, task, "ood", role_scheme, str(index)])


            if model == "transformer":
                filename = "tpe_oodood_" + role_scheme + "_encoding_seq_" + model_name + "_0.log"
            else:
                filename = "tpe_oodood_" + role_scheme + "_encoding_" + model_name + "_0.log"
            
            if filename not in os.listdir("logs/"):
                continue
            fi = open("logs/" + filename, "r")


            acc = None
            acc_1 = None
            acc_2 = None
            acc_3 = None
            acc_4 = None

            agr = None
            agr_1 = None
            agr_2 = None
            agr_3 = None
            agr_4 = None
            for line in fi:
                if "Test accuracy:" in line:
                    acc = line.strip().split(":")[-1]
                if "Accuracy on .gen1" in line:
                    acc_1 = line.strip().split(":")[-1]
                if "Accuracy on .gen2" in line:
                    acc_2 = line.strip().split(":")[-1]
                if "Accuracy on .gen3" in line:
                    acc_3 = line.strip().split(":")[-1]
                if "Accuracy on .gen4" in line:
                    acc_4 = line.strip().split(":")[-1]
                
                if "Test agreement:" in line:
                    agr = line.strip().split(":")[-1]
                if "Agreement on .gen1" in line:
                    agr_1 = line.strip().split(":")[-1]
                if "Agreement on .gen2" in line:
                    agr_2 = line.strip().split(":")[-1]
                if "Agreement on .gen3" in line:
                    agr_3 = line.strip().split(":")[-1]
                if "Agreement on .gen4" in line:
                    agr_4 = line.strip().split(":")[-1]

            if acc is None or agr is None:
                pass
            else:
                accs_gen0.append(str(acc))
                agrs_gen0.append(str(agr))

            if acc_1 is None or agr_1 is None:
                pass
            else:
                accs_gen1.append(str(acc_1))
                agrs_gen1.append(str(agr_1))

            if acc_2 is None or agr_2 is None:
                pass
            else:
                accs_gen2.append(str(acc_2))
                agrs_gen2.append(str(agr_2))


            if acc_3 is None or agr_3 is None:
                pass
            else:
                accs_gen3.append(str(acc_3))
                agrs_gen3.append(str(agr_3))


            if acc_4 is None or agr_4 is None:
                pass
            else:
                count_seen += 1
                accs_gen4.append(str(acc_4))
                agrs_gen4.append(str(agr_4))



        fo.write("_".join([model, task, role_scheme, "gen0"]) + " <- c(" + ",".join(accs_gen0) + ")\n")
        fo.write("_".join([model, task, role_scheme, "gen1"]) + " <- c(" + ",".join(accs_gen1) + ")\n")
        fo.write("_".join([model, task, role_scheme, "gen2"]) + " <- c(" + ",".join(accs_gen2) + ")\n")
        fo.write("_".join([model, task, role_scheme, "gen3"]) + " <- c(" + ",".join(accs_gen3) + ")\n")
        fo.write("_".join([model, task, role_scheme, "gen4"]) + " <- c(" + ",".join(accs_gen4) + ")\n")
        all_accs = all_accs + ["_".join([model, task, role_scheme, "gen0"]), "_".join([model, task, role_scheme, "gen1"]), "_".join([model, task, role_scheme, "gen2"]), "_".join([model, task, role_scheme, "gen3"]), "_".join([model, task, role_scheme, "gen4"])]

        fo_agr.write("_".join([model, task, role_scheme, "gen0"]) + " <- c(" + ",".join(agrs_gen0) + ")\n")
        fo_agr.write("_".join([model, task, role_scheme, "gen1"]) + " <- c(" + ",".join(agrs_gen1) + ")\n")
        fo_agr.write("_".join([model, task, role_scheme, "gen2"]) + " <- c(" + ",".join(agrs_gen2) + ")\n")
        fo_agr.write("_".join([model, task, role_scheme, "gen3"]) + " <- c(" + ",".join(agrs_gen3) + ")\n")
        fo_agr.write("_".join([model, task, role_scheme, "gen4"]) + " <- c(" + ",".join(agrs_gen4) + ")\n")
        all_agrs = all_agrs + ["_".join([model, task, role_scheme, "gen0"]), "_".join([model, task, role_scheme, "gen1"]), "_".join([model, task, role_scheme, "gen2"]), "_".join([model, task, role_scheme, "gen3"]), "_".join([model, task, role_scheme, "gen4"])]


    fo.write("\n")


fo.write("all_accs <- c(" + ", ".join(all_accs) + ")\n")
fo_agr.write("all_agrs <- c(" + ", ".join(all_agrs) + ")\n")
fo.close()


print(count_seen, count_total)
