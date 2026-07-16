

domains = ["arithmetic_3", "logic_1hop", "code_function", "passive", "tense", "subjaux"]

fo = open("logs/aggregated_target_accs.txt", "w")
for domain in domains:

    accs = []

    for seed in range(5):
        fi = open("../" + domain + "/logs/tpe_ensemble_gpt-oss_bow_prefix_" + str(seed) + ".log")

        for line in fi:
            if "Test target acc:" in line:
                acc = float(line.strip().split()[-1])
                accs.append(acc)

        fi.close()

    if len(accs) == 5:
        avg_acc = sum(accs)*1.0/len(accs)
        fo.write(domain + " <- " + str(avg_acc) + "\n")

fo.write("\n")
fo.write("all_accs <- c(" + ", ".join(domains) + ")\n\n")




