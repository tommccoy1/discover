
import os
import statistics

tasks = ["arithmetic_3", "logic_1hop", "code_function", "passive", "tense", "subjaux"]
task_specific_bi_roles = ["arithmetic_bi", "logic_bi", "code_bi_ttttffffff", "passive_bi", "passive_bi", "subjaux_bi"]


task2interventionlist = {}

all_means = []

task2interventionlist["arithmetic_3"] = ["content", "numberswap", "negmove"]
task2interventionlist["logic_1hop"] = ["content", "function", "nounswap"]
task2interventionlist["code_function"] = ["contentlist", "contentaffix", "contentrep", "contentarg", "contentcall", "listmove", ]
task2interventionlist["passive"] = ["content", "adjmove", "rcargmove", "ppmove", "rcmove"]
task2interventionlist["tense"] = ["content", "content1change", "content2change", "adjmove", "rcargmovekeep", "rcargmoveswap", "ppmove", "rcmovekeep", "rcmoveswap"]
task2interventionlist["subjaux"] = ["content", "adjmove", "rcargmove", "ppmove", "rcmove"]

seen = 0
total = 0
fo = open("logs/aggregated_tpe_intervention_accs_extended.txt", "w")
fo_table = open("logs/aggregated_tpe_intervention_accs_extended_table.txt", "w")
fo_table.write("\n\n")

fo_table_acc = open("logs/aggregated_tpe_intervention_accs_extended_table_acc.txt", "w")
fo_table_acc.write("\n\n")

fo_table_agr = open("logs/aggregated_tpe_intervention_accs_extended_table_agr.txt", "w")
fo_table_agr.write("\n\n")


for task, role in zip(tasks, task_specific_bi_roles):

    for intervention in task2interventionlist[task]:
       
        target_acc_eval = None

        mean_all_acc = None
        sd2_all_acc = None
        mean_all_agr = None
        sd2_all_agr = None

        mean_self_acc = None
        sd2_self_acc = None
        mean_self_agr = None
        sd2_self_agr = None 

        mean_other_acc = None
        sd2_other_acc = None
        mean_other_agr = None
        sd2_other_agr = None 


        for intervention_type in ["all", "self", "other"]:

            accs = []
            agrs = []
            replace_accs = []
            replace_agrs = []
            for seed in range(5):

                filename = "tpe_ensemble_gpt-oss_" + role + "_" + str(seed) + "_replace" + intervention_type + "_" + intervention + ".log"
                total += 1

                if filename in os.listdir("../" + task + "/logs/"):
                    fi = open("../" + task + "/logs/" + filename, "r")

                    for line in fi:
                        if "Intervention acc:" in line:
                            accs.append(line.strip().split()[-1])
                            seen += 1
                        if "Intervention agr:" in line:
                            agrs.append(line.strip().split()[-1])
                        if "Replace acc:" in line:
                            replace_accs.append(line.strip().split()[-1])
                        if "Replace agr:" in line:
                            replace_agrs.append(line.strip().split()[-1])
                        if "Test target acc eval:" in line:
                            target_acc_eval = line.strip().split()[-1]
                    fi.close()
                else:
                    print(filename)

            if len(accs) == 5:
                fo.write("_".join([task, intervention, intervention_type]) + " <- c(" + ", ".join(accs) + ")\n")
                fo.write("Mean: " + str(statistics.mean([float(x) for x in accs])) + "\n")
                fo.write("2SD: " + str(2*statistics.stdev([float(x) for x in accs])) + "\n\n")
                
                if intervention_type == "all":
                    mean_all_acc = statistics.mean([float(x) for x in accs])
                    sd2_all_acc = 2*statistics.stdev([float(x) for x in accs])

                    mean_all_agr = statistics.mean([float(x) for x in agrs])
                    sd2_all_agr = 2*statistics.stdev([float(x) for x in agrs])

                elif intervention_type == "self":
                    mean_self_acc = statistics.mean([float(x) for x in accs])
                    sd2_self_acc = 2*statistics.stdev([float(x) for x in accs])

                    mean_self_agr = statistics.mean([float(x) for x in agrs])
                    sd2_self_agr = 2*statistics.stdev([float(x) for x in agrs])

                    mean_rep_acc = statistics.mean([float(x) for x in replace_accs])
                    sd2_rep_acc = 2*statistics.stdev([float(x) for x in replace_accs])

                    mean_rep_agr = statistics.mean([float(x) for x in replace_agrs])
                    sd2_rep_agr = 2*statistics.stdev([float(x) for x in replace_agrs])

                elif intervention_type == "other":
                    mean_other_acc = statistics.mean([float(x) for x in accs])
                    sd2_other_acc = 2*statistics.stdev([float(x) for x in accs])

                    mean_other_agr = statistics.mean([float(x) for x in agrs])
                    sd2_other_agr = 2*statistics.stdev([float(x) for x in agrs])
            else:
                print("ERROR", task, intervention, len(accs))

        table_lines = [task, intervention, 
                f"{float(target_acc_eval):.3f}", f"{mean_all_acc:.3f}" + " $\pm$ " + f"{sd2_all_acc:.3f}", f"{mean_all_agr:.3f}" + " $\pm$ " + f"{sd2_all_agr:.3f}",
                f"{mean_other_acc:.3f}" + " $\pm$ " + f"{sd2_other_acc:.3f}", f"{mean_other_agr:.3f}" + " $\pm$ " + f"{sd2_other_agr:.3f}",
                f"{mean_self_acc:.3f}" + " $\pm$ " + f"{sd2_self_acc:.3f}", f"{mean_self_agr:.3f}" + " $\pm$ " + f"{sd2_self_agr:.3f}",
                f"{mean_rep_acc:.3f}" + " $\pm$ " + f"{sd2_rep_acc:.3f}", f"{mean_rep_agr:.3f}" + " $\pm$ " + f"{sd2_rep_agr:.3f}"
                ]

        fo_table.write(" & ".join(table_lines) + "\\\\ \n")

        table_lines_acc = [task, intervention,
                f"{float(target_acc_eval):.3f}", f"{mean_all_acc:.3f}" + " $\pm$ " + f"{sd2_all_acc:.3f}", 
                f"{mean_other_acc:.3f}" + " $\pm$ " + f"{sd2_other_acc:.3f}", 
                f"{mean_self_acc:.3f}" + " $\pm$ " + f"{sd2_self_acc:.3f}", 
                f"{mean_rep_acc:.3f}" + " $\pm$ " + f"{sd2_rep_acc:.3f}", 
                ]

        fo_table_acc.write(" & ".join(table_lines_acc) + "\\\\ \n")
        all_means.append(mean_all_acc)

        table_lines_agr = [task, intervention,
                f"{float(target_acc_eval):.3f}", 
                f"{mean_all_agr:.3f}" + " $\pm$ " + f"{sd2_all_agr:.3f}",
                f"{mean_other_agr:.3f}" + " $\pm$ " + f"{sd2_other_agr:.3f}",
                f"{mean_self_agr:.3f}" + " $\pm$ " + f"{sd2_self_agr:.3f}",
                f"{mean_rep_agr:.3f}" + " $\pm$ " + f"{sd2_rep_agr:.3f}"
                ]

        fo_table_agr.write(" & ".join(table_lines_agr) + "\\\\ \n")
    

fo.close()
print(seen, total)

fo_table.write("\n\n")
fo_table.close()

fo_table_acc.write("\n\n")
fo_table_acc.close()

fo_table_agr.write("\n\n")
fo_table_agr.close()


print(len(all_means))
print(sum(all_means)*1.0/len(all_means))
