

fo = open("logs/aggregated_tpe_accs_ood.txt", "w")

tasks = ["arithmetic_3", "logic_1hop", "code_function", "passive", "tense", "subjaux"]
task_specific_bi_roles = ["arithmetic_bi", "logic_bi", "code_bi_ttttffffff", "passive_bi", "passive_bi", "subjaux_bi"]
ood_counts = [3, 3, 6, 6, 6, 6]

seen = 0
total = 0
all_accs = []
for task, bi_role, ood_count in zip(tasks, task_specific_bi_roles, ood_counts):

    accs_g0 = []
    accs_g1 = []
    accs_g2 = []
    accs_g3 = []
    accs_g4 = []
    accs_g5 = []
    accs_g6 = []
    for seed in range(5):

        fi = open("../" + task + "/logs/tpe_ensemble_gpt-oss_" + bi_role + "_ood_" + str(seed) + ".log", "r")
        for line in fi:
            if "Test accuracy:" in line:
                acc = line.strip().split()[-1]
                accs_g0.append(acc)
            elif "Accuracy on .gen1:" in line:
                acc = line.strip().split()[-1]
                accs_g1.append(acc)
            elif "Accuracy on .gen2:" in line:
                acc = line.strip().split()[-1]
                accs_g2.append(acc)
            elif "Accuracy on .gen3:" in line:
                acc = line.strip().split()[-1]
                accs_g3.append(acc)
            elif "Accuracy on .gen4:" in line:
                acc = line.strip().split()[-1]
                accs_g4.append(acc)
            elif "Accuracy on .gen5:" in line:
                acc = line.strip().split()[-1]
                accs_g5.append(acc)
            elif "Accuracy on .gen6:" in line:
                acc = line.strip().split()[-1]
                accs_g6.append(acc)
        fi.close()

    all_ood_accs = [accs_g0, accs_g1, accs_g2, accs_g3, accs_g4, accs_g5, accs_g6]
    for index, acc_list in enumerate(all_ood_accs):
        if index <= ood_count:
            total += 1
            if len(acc_list) == 5:
                fo.write("_".join([task, str(index)]) + " <- c(" + ", ".join(acc_list) + ")\n")
                all_accs.append("_".join([task, str(index)]))
                seen += 1
            else:
                print("ERROR: too short")
        else:
            if len(acc_list) != 0:
                print("ERROR: too long")

    fo.write("\n")


fo.write("all_accs <- c(" + ", ".join(all_accs) + ")\n\n")
fo.close()

print(seen, total)





