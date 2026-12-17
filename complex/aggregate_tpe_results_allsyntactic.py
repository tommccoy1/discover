

import os


fo_acc = open("logs/aggregated_tpe_syntax_acc.txt", "w")

all_accs = []
for syntax_type in ["", "const", "dep"]:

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
        for role_scheme in ["target", "bow_var", "bi_var", "path2root_var"]:

            for layer_index, layer in enumerate([x for x in layer_list.split(",")]):
                layer_accs = []

                for seed in range(5):

                    total_expected += 1
                    
                    test_acc = None
                    test_agr = None
                    test_r2 = None
                    
                    if syntax_type == "":
                        if role_scheme == "target":
                            filename = "decoder_" + model + "_" + layer + "_" + str(seed) + ".log"
                        else:
                            filename = "tpe_" + model + "_" + layer + "_" + role_scheme + "_sentences_" + str(seed) + ".log"
                    else:
                        if role_scheme == "target":
                            filename = "decoder_" + syntax_type + "_" + model + "_" + layer + "_" + str(seed) + ".log"
                        else:
                            filename = "tpe_" + model + "_" + layer + "_" + role_scheme + "_sentences_" + str(seed) + "_" + syntax_type + ".log"
                    
                    if filename in os.listdir("logs/"):
                        fi = open("logs/" + filename, "r")

                        for line in fi:
                            if "Test accuracy:" in line:
                                test_acc = round(float(line.strip().split()[-1]), 2)
                            if "Test agreement:" in line:
                                test_agr = round(float(line.strip().split()[-1]), 2)
                            if "R2:" in line:
                                test_r2 = round(float(line.strip().split()[-1]), 2)

                        fi.close()

                    if role_scheme == "target":
                        if test_acc is not None:
                            total_seen += 1
                        layer_accs.append(test_acc)
                    else:
                        if test_r2 is not None:
                            total_seen += 1
                        else:
                            print(filename)
                        
                        layer_accs.append(test_acc)


                if syntax_type == "":
                    fo_acc.write(model.replace("-", "_") + "_" + role_scheme + "_linear_" + str(layer_index) + " <- c(" + ", ".join([str(x) for x in layer_accs]) + ")\n")
                    all_accs.append(model.replace("-", "_") + "_" + role_scheme + "_linear_" + str(layer_index))
                else:
                    fo_acc.write(model.replace("-", "_") + "_" + role_scheme + "_" + syntax_type + "_" + str(layer_index) + " <- c(" + ", ".join([str(x) for x in layer_accs]) + ")\n")
                    all_accs.append(model.replace("-", "_") + "_" + role_scheme + "_" + syntax_type + "_" + str(layer_index))

        fo_acc.write("\n")

fo_acc.write("\n")
fo_acc.write("all_accs <- c(" + ", ".join(all_accs) + ")\n\n")
fo_acc.close()
print(total_seen, total_expected)



