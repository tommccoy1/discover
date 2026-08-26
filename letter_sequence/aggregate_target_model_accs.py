
import os


fo = open("logs/aggregated_target_model_acc.txt", "w")


count_seen = 0
count_total = 0
for model in ["mlp", "gru", "transformer_bottleneck", "transformer"]:

    for task in ["copy", "reverse", "interleave", "sort"]:


        accs = []
        for index in range(10):

            count_total += 1

            model_name = "_".join([model, task, str(index)])
            filename = model_name + ".log"

            if filename not in os.listdir("logs/"):
                continue

            fi = open("logs/" + model_name + ".log")

            acc = None
            for line in fi:
                if "Test accuracy:" in line:
                    acc = line.strip().split(":")[-1].strip()

            if acc is None:
                pass
            else:
                count_seen += 1
                accs.append(acc)

        fo.write(model + "_" + task + " <- c(" + ", ".join(accs) + ")\n")

    fo.write("\n")

print(count_seen, count_total)

