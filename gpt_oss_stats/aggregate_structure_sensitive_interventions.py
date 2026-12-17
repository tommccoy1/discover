
import os
import statistics

tasks = ["passive", "tense"]
task_specific_bi_roles = ["passive_bi", "passive_bi"]


task2interventionlist = {}

all_means = []

task2interventionlist["passive"] = ["ppback1-ppback1", "ppback1-ppback2", "ppback2-ppback1", "ppback2-ppback2",
        "rcback1-rcback1", "rcback1-rcback2", "rcback2-rcback1", "rcback2-rcback2",
        "ppfront1-ppfront1", "ppfront1-ppfront2", "ppfront2-ppfront1", "ppfront2-ppfront2",
        "rcfront1-rcfront1", "rcfront1-rcfront2", "rcfront2-rcfront1", "rcfront2-rcfront2"]
task2interventionlist["tense"] = ["ppback1-ppback1", "ppback1-ppback2", "ppback2-ppback1", "ppback2-ppback2",
        "rcback1-rcback1", "rcback1-rcback2", "rcback2-rcback1", "rcback2-rcback2",
        "ppfront1-ppfront1", "ppfront1-ppfront2", "ppfront2-ppfront1", "ppfront2-ppfront2",
        "rcfront1-rcfront1", "rcfront1-rcfront2", "rcfront2-rcfront1", "rcfront2-rcfront2"]

seen = 0
total = 0
fo = open("logs/aggregated_tpe_intervention_accs_structure.txt", "w")

for task, role in zip(tasks, task_specific_bi_roles):

    for intervention in task2interventionlist[task]:
       
        for intervention_type in ["all"]:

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
                        if "Intervention acc foil:" in line:
                            accs.append(line.strip().split()[-1])
                            seen += 1
                    fi.close()
                else:
                    print(filename)

            if len(accs) == 5:
                fo.write("_".join([task, intervention, intervention_type]) + " <- c(" + ", ".join(accs) + ")\n")
                fo.write("Mean: " + str(statistics.mean([float(x) for x in accs])) + "\n")
                fo.write("2SD: " + str(2*statistics.stdev([float(x) for x in accs])) + "\n\n")
                
            else:
                print("ERROR", task, intervention, len(accs))

    

fo.close()
print(seen, total)

