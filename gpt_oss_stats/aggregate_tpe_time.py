
from datetime import datetime
import os


def get_start_end_time(fi):
    start = None
    end = None

    for line in fi:
        parts = line.strip().split()
        if len(parts) >= 2:
            time = " ".join(parts[:2])

            if start is None:
                start = time
            else:
                end = time

    return start, end


def time_diff(start, end):
    time_format = "%Y-%m-%d %H:%M:%S,%f"

    time1 = datetime.strptime(start, time_format)
    time2 = datetime.strptime(end, time_format)

    time_difference = time2 - time1
    time_difference = time_difference.total_seconds()

    return time_difference


fo = open("logs/aggregated_tpe_time.txt", "w")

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
            start, end = get_start_end_time(fi)
            job_time = time_diff(start, end)/3600
            print(task, role, seed, job_time)
            total += job_time
            fi.close()


tasks = ["arithmetic_3", "logic_1hop", "code_function", "passive", "tense", "subjaux"]
task_specific_bi_roles = ["arithmetic_bi", "logic_bi", "code_bi_ttttffffff", "passive_bi", "passive_bi", "subjaux_bi"]

for task, bi_role in zip(tasks, task_specific_bi_roles):

    for seed in range(5):

        fi = open("../" + task + "/logs/tpe_ensemble_gpt-oss_" + bi_role + "_ood_" + str(seed) + ".log", "r")
        start, end = get_start_end_time(fi)
        job_time = time_diff(start, end)/3600
        print(task, role, seed, job_time)
        total += job_time
        fi.close()



tasks = ["arithmetic_3", "logic_1hop", "code_function", "passive", "tense", "subjaux"]
task_specific_bi_roles = ["arithmetic_bi", "logic_bi", "code_bi_ttttffffff", "passive_bi", "passive_bi", "subjaux_bi"]


task2interventionlist = {}
for task in tasks:
    task2interventionlist[task] = []

    for filename in os.listdir("../" + task + "/data/"):
        if filename.startswith("interventions.") and "back" not in filename and "front" not in filename:
            task2interventionlist[task].append(filename.split(".")[-1])


for task, role in zip(tasks, task_specific_bi_roles):

    for intervention in task2interventionlist[task]:
        accs = []
        for seed in range(5):

            if "single" in intervention:
                filename = "tpe_ensemble_gpt-oss_code_single_fffftttfft_" + str(seed) + "_replace_" + intervention + ".log"
            else:
                filename = "tpe_ensemble_gpt-oss_" + role + "_" + str(seed) + "_replaceall_" + intervention + ".log"


            fi = open("../" + task + "/logs/" + filename, "r")
            start, end = get_start_end_time(fi)
            job_time = time_diff(start, end)/3600
            print(task, role, seed, job_time)
            total += job_time
            fi.close()



fo.write(str(total))
fo.close()

print(total)





