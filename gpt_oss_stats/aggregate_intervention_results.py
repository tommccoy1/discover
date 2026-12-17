
import os
import statistics

tasks = ["arithmetic_3", "logic_1hop", "code_function", "passive", "tense", "subjaux"]
task_specific_bi_roles = ["arithmetic_bi", "logic_bi", "code_bi_ttttffffff", "passive_bi", "passive_bi", "subjaux_bi"]


task2interventionlist = {}
for task in tasks:
    task2interventionlist[task] = []

    for filename in os.listdir("../" + task + "/data/"):
        if filename.startswith("interventions.") and "back" not in filename and "front" not in filename:
            task2interventionlist[task].append(filename.split(".")[-1])


seen = 0
total = 0
fo = open("logs/aggregated_tpe_intervention_accs.txt", "w")
for task, role in zip(tasks, task_specific_bi_roles):

    for intervention in task2interventionlist[task]:
        accs = []
        for seed in range(5):

            if "single" in intervention:
                filename = "tpe_ensemble_gpt-oss_code_single_fffftttfft_" + str(seed) + "_replace_" + intervention + ".log"
            else:
                filename = "tpe_ensemble_gpt-oss_" + role + "_" + str(seed) + "_replaceall_" + intervention + ".log"
            total += 1

            if filename in os.listdir("../" + task + "/logs/"):
                fi = open("../" + task + "/logs/" + filename, "r")

                for line in fi:
                    if "Intervention acc:" in line:
                        accs.append(line.strip().split()[-1])
                        seen += 1
                fi.close()
            else:
                print(filename)

        if len(accs) == 5:
            fo.write("_".join([task, intervention]) + " <- c(" + ", ".join(accs) + ")\n")
            fo.write("Mean: " + str(statistics.mean([float(x) for x in accs])) + "\n")
            fo.write("2SD: " + str(2*statistics.stdev([float(x) for x in accs])) + "\n\n")
        else:
            print("ERROR", task, intervention, len(accs))


fo.close()
print(seen, total)




