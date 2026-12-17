

fo = open("logs/aggregated_tpe_accs.txt", "w")

tasks = ["arithmetic_3", "logic_1hop", "code_function", "passive", "tense", "subjaux"]
task_specific_single_roles = ["arithmetic_single", "logic_single", "code_single_ttttffffff", "passive_single", "passive_single", "subjaux_single"]
task_specific_bi_roles = ["arithmetic_bi", "logic_bi", "code_bi_ttttffffff", "passive_bi", "passive_bi", "subjaux_bi"]

seen = 0
total = 0
all_accs = []
for task, single_role, bi_role in zip(tasks, task_specific_single_roles, task_specific_bi_roles):

    for role in ["bow_prefix", "biself_prefix", "biall_prefix", "specific_single", "specific_bi"]:
        
        accs = []
        for seed in range(5):

            if role == "specific_single":
                rolename = single_role
            elif role == "specific_bi":
                rolename = bi_role
            else:
                rolename = role

            fi = open("../" + task + "/logs/tpe_ensemble_gpt-oss_" + rolename + "_" + str(seed) + ".log", "r")
            total += 1
            for line in fi:
                if "Test accuracy:" in line:
                    acc = line.strip().split()[-1]
                    accs.append(acc)
                    seen += 1
            fi.close()

        if len(accs) == 5:
            fo.write("_".join([task, role]) + " <- c(" + ", ".join(accs) + ")\n")
            all_accs.append("_".join([task, role]))

    fo.write("\n")

fo.write("all_accs <- c(" + ", ".join(all_accs) + ")\n\n")
fo.close()

print(seen, total)





