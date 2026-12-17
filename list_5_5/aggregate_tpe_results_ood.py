

import os



fo_acc = open("logs/aggregated_tpe_acc_ood.txt", "w")
fo_agr = open("logs/aggregated_tpe_agr_ood.txt", "w")
fo_r2 = open("logs/aggregated_tpe_r2_ood.txt", "w")

model_list = [("gemma-3-27b-pt", "1,16,31,46,62", 5376),
        ("gpt2-xl", "1,12,24,36,48", 1600),
        ("gpt-oss-20b", "1,6,12,18,24", "2880"),
        ("pythia-12b", "1,9,18,27,36", 5120),
        ("Qwen3-14B", "1,10,20,30,40", 5120),
        ("OLMo-2-1124-13B", "1,10,20,30,40", 5120),
        ("Llama-3.1-8B", "1,8,16,24,32", 4096)]

total_seen = 0
total_expected = 0

all_accs = []
all_agrs = []
all_r2s = []

for model, layer_list, hidden_size in model_list:
    for role_scheme in ["target", "bi_list"]:
        for layer in [x for x in layer_list.split(",")]:

            test_accs = []
            test_agrs = []
            test_r2s = []

            gen1_accs = []
            gen1_agrs = []
            gen1_r2s = []

            gen2_accs = []
            gen2_agrs = []
            gen2_r2s = []

            gen3_accs = []
            gen3_agrs = []
            gen3_r2s = []

            gen4_accs = []
            gen4_agrs = []
            gen4_r2s = []

            gen5_accs = []
            gen5_agrs = []
            gen5_r2s = []


            for seed in range(5):


                total_expected += 1
                

                if role_scheme == "target":
                    filename = "decoder_" + model + "_" + layer + "_" + str(seed) + ".log"
                else:
                    filename = "tpe_ood_0.001_" + model + "_" + layer + "_" + role_scheme + "_sentences_ood_split_" + str(seed) + ".log"
                
                if filename in os.listdir("logs/"):
                    fi = open("logs/" + filename, "r")

                    for line in fi:
                        if "Test accuracy:" in line:
                            test_accs.append(str(round(float(line.strip().split()[-1]), 2)))
                        if "Test agreement:" in line:
                            test_agrs.append(str(round(float(line.strip().split()[-1]), 2)))
                        if "R2:" in line:
                            test_r2s.append(str(round(float(line.strip().split()[-1]), 2)))

                        if "Accuracy on .gen1_test:" in line:
                            gen1_accs.append(str(round(float(line.strip().split()[-1]), 2)))
                        if "Accuracy on .gen2_test:" in line:
                            gen2_accs.append(str(round(float(line.strip().split()[-1]), 2)))
                        if "Accuracy on .gen3_test:" in line:
                            gen3_accs.append(str(round(float(line.strip().split()[-1]), 2)))
                        if "Accuracy on .gen4_test:" in line:
                            gen4_accs.append(str(round(float(line.strip().split()[-1]), 2)))
                        if "Accuracy on .gen5_test:" in line:
                            gen5_accs.append(str(round(float(line.strip().split()[-1]), 2)))

                        if "Agreement on .gen1_test:" in line:
                            gen1_agrs.append(str(round(float(line.strip().split()[-1]), 2)))
                        if "Agreement on .gen2_test:" in line:
                            gen2_agrs.append(str(round(float(line.strip().split()[-1]), 2)))
                        if "Agreement on .gen3_test:" in line:
                            gen3_agrs.append(str(round(float(line.strip().split()[-1]), 2)))
                        if "Agreement on .gen4_test:" in line:
                            gen4_agrs.append(str(round(float(line.strip().split()[-1]), 2)))
                        if "Agreement on .gen5_test:" in line:
                            gen5_agrs.append(str(round(float(line.strip().split()[-1]), 2)))

                        
                        if "R2 (.gen1_test):" in line:
                            gen1_r2s.append(str(round(float(line.strip().split()[-1]), 2)))
                        if "R2 (.gen2_test):" in line:
                            gen2_r2s.append(str(round(float(line.strip().split()[-1]), 2)))
                        if "R2 (.gen3_test):" in line:
                            gen3_r2s.append(str(round(float(line.strip().split()[-1]), 2)))
                        if "R2 (.gen4_test):" in line:
                            gen4_r2s.append(str(round(float(line.strip().split()[-1]), 2)))
                        if "R2 (.gen5_test):" in line:
                            gen5_r2s.append(str(round(float(line.strip().split()[-1]), 2)))


                    fi.close()

            if role_scheme == "target":
                total_seen += len(test_accs)
                if len(test_accs) != 5:
                    print(model + "_" + role_scheme, len(test_accs))
                fo_acc.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + " <- c(" + ",".join(test_accs) + ")\n")
                #all_accs.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer)
            else:
                total_seen += len(gen5_r2s)
                if len(gen5_r2s) != 5:
                    print(model + "_" + role_scheme + "_" + layer, len(gen5_r2s))
               
                fo_acc.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_0" + " <- c(" + ", ".join([str(x) for x in test_accs]) + ")\n")
                fo_acc.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_1" + " <- c(" + ", ".join([str(x) for x in gen1_accs]) + ")\n")
                fo_acc.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_2" + " <- c(" + ", ".join([str(x) for x in gen2_accs]) + ")\n")
                fo_acc.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_3" + " <- c(" + ", ".join([str(x) for x in gen3_accs]) + ")\n")
                fo_acc.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_4" + " <- c(" + ", ".join([str(x) for x in gen4_accs]) + ")\n")
                fo_acc.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_5" + " <- c(" + ", ".join([str(x) for x in gen5_accs]) + ")\n")

                fo_agr.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_0" + " <- c(" + ", ".join([str(x) for x in test_agrs]) + ")\n")
                fo_agr.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_1" + " <- c(" + ", ".join([str(x) for x in gen1_agrs]) + ")\n")
                fo_agr.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_2" + " <- c(" + ", ".join([str(x) for x in gen2_agrs]) + ")\n")
                fo_agr.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_3" + " <- c(" + ", ".join([str(x) for x in gen3_agrs]) + ")\n")
                fo_agr.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_4" + " <- c(" + ", ".join([str(x) for x in gen4_agrs]) + ")\n")
                fo_agr.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_5" + " <- c(" + ", ".join([str(x) for x in gen5_agrs]) + ")\n")

                fo_r2.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_0" + " <- c(" + ", ".join([str(x) for x in test_r2s]) + ")\n")
                fo_r2.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_1" + " <- c(" + ", ".join([str(x) for x in gen1_r2s]) + ")\n")
                fo_r2.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_2" + " <- c(" + ", ".join([str(x) for x in gen2_r2s]) + ")\n")
                fo_r2.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_3" + " <- c(" + ", ".join([str(x) for x in gen3_r2s]) + ")\n")
                fo_r2.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_4" + " <- c(" + ", ".join([str(x) for x in gen4_r2s]) + ")\n")
                fo_r2.write(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_5" + " <- c(" + ", ".join([str(x) for x in gen5_r2s]) + ")\n")

                all_accs.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_0")
                all_accs.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_1")
                all_accs.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_2")
                all_accs.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_3")
                all_accs.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_4")
                all_accs.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_5")

                all_agrs.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_0")
                all_agrs.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_1")
                all_agrs.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_2")
                all_agrs.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_3")
                all_agrs.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_4")
                all_agrs.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_5")

                all_r2s.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_0")
                all_r2s.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_1")
                all_r2s.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_2")
                all_r2s.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_3")
                all_r2s.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_4")
                all_r2s.append(model.replace("-", "_") + "_" + role_scheme + "_" + layer + "_5")


    fo_acc.write("\n")
    fo_agr.write("\n")
    fo_r2.write("\n")


fo_acc.write("all_accs <- c(" + ",".join(all_accs) + ")\n")
fo_agr.write("all_agrs <- c(" + ",".join(all_agrs) + ")\n")
fo_r2.write("all_r2s <- c(" + ",".join(all_r2s) + ")\n")

fo_acc.close()
fo_agr.close()
fo_r2.close()

print(total_seen, total_expected)



