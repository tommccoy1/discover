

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
for model, layer_list, hidden_size in model_list:
    for role_scheme in ["target", "bi_list"]:
        for layer in [x for x in layer_list.split(",")]:


            layer_accs = []
            layer_agrs = []
            layer_r2s = []

            total_expected += 1
            

            test_acc = None
            test_agr = None
            test_r2 = None
            gen1_acc = None
            gen1_agr = None
            gen1_r2 = None
            gen2_acc = None
            gen2_agr = None
            gen2_r2 = None
            gen3_acc = None
            gen3_agr = None
            gen3_r2 = None
            gen4_acc = None
            gen4_agr = None
            gen4_r2 = None
            gen5_acc = None
            gen5_agr = None
            gen5_r2 = None
            
            if role_scheme == "target":
                filename = "decoder_" + model + "_" + layer + "_0.log"
            else:
                filename = "tpe_ood_0.00001_" + model + "_" + layer + "_" + role_scheme + "_sentences_ood_split_0.log"
            
            if filename in os.listdir("logs/"):
                fi = open("logs/" + filename, "r")

                for line in fi:
                    if "Test accuracy:" in line:
                        test_acc = round(float(line.strip().split()[-1]), 2)
                    if "Test agreement:" in line:
                        test_agr = round(float(line.strip().split()[-1]), 2)
                    if "R2:" in line:
                        test_r2 = round(float(line.strip().split()[-1]), 2)

                    if "Accuracy on .gen1_test:" in line:
                        gen1_acc = round(float(line.strip().split()[-1]), 2)
                    if "Accuracy on .gen2_test:" in line:
                        gen2_acc = round(float(line.strip().split()[-1]), 2)
                    if "Accuracy on .gen3_test:" in line:
                        gen3_acc = round(float(line.strip().split()[-1]), 2)
                    if "Accuracy on .gen4_test:" in line:
                        gen4_acc = round(float(line.strip().split()[-1]), 2)
                    if "Accuracy on .gen5_test:" in line:
                        gen5_acc = round(float(line.strip().split()[-1]), 2)

                    if "Agreement on .gen1_test:" in line:
                        gen1_agr = round(float(line.strip().split()[-1]), 2)
                    if "Agreement on .gen2_test:" in line:
                        gen2_agr = round(float(line.strip().split()[-1]), 2)
                    if "Agreement on .gen3_test:" in line:
                        gen3_agr = round(float(line.strip().split()[-1]), 2)
                    if "Agreement on .gen4_test:" in line:
                        gen4_agr = round(float(line.strip().split()[-1]), 2)
                    if "Agreement on .gen5_test:" in line:
                        gen5_agr = round(float(line.strip().split()[-1]), 2)

                    
                    if "R2 (.gen1_test):" in line:
                        gen1_r2 = round(float(line.strip().split()[-1]), 2)
                    if "R2 (.gen2_test):" in line:
                        gen2_r2 = round(float(line.strip().split()[-1]), 2)
                    if "R2 (.gen3_test):" in line:
                        gen3_r2 = round(float(line.strip().split()[-1]), 2)
                    if "R2 (.gen4_test):" in line:
                        gen4_r2 = round(float(line.strip().split()[-1]), 2)
                    if "R2 (.gen5_test):" in line:
                        gen5_r2 = round(float(line.strip().split()[-1]), 2)


                fi.close()

            if role_scheme == "target":
                if test_acc is not None:
                    total_seen += 1
                layer_accs = test_acc
                fo_acc.write(model + "_" + role_scheme + " <- c(" + str(test_acc) + ")\n")
            else:
                if gen5_r2 is not None:
                    total_seen += 1
                
                layer_accs = [test_acc, gen1_acc, gen2_acc, gen3_acc, gen4_acc, gen5_acc]
                layer_agrs = [test_agr, gen1_agr, gen2_agr, gen3_agr, gen4_agr, gen5_agr]
                layer_r2s = [test_r2, gen1_r2, gen2_r2, gen3_r2, gen4_r2, gen5_r2]

                fo_acc.write(model + "_" + role_scheme + "_" + layer + " <- c(" + ", ".join([str(x) for x in layer_accs]) + ")\n")
                fo_agr.write(model + "_" + role_scheme + "_" + layer  + " <- c(" + ", ".join([str(x) for x in layer_agrs]) + ")\n")
                fo_r2.write(model + "_" + role_scheme + "_" + layer  + " <- c(" + ", ".join([str(x) for x in layer_r2s]) + ")\n")


    fo_acc.write("\n")
    fo_agr.write("\n")
    fo_r2.write("\n")

fo_acc.close()
fo_agr.close()
fo_r2.close()

print(total_seen, total_expected)



