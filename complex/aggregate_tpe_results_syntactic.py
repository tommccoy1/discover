

import os



for syntax_type in ["const", "dep"]:

    fo_acc = open("logs/aggregated_tpe_" + syntax_type + "_acc.txt", "w")
    fo_agr = open("logs/aggregated_tpe_" + syntax_type + "_agr.txt", "w")
    fo_r2 = open("logs/aggregated_tpe_" + syntax_type + "_r2.txt", "w")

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
        for role_scheme in ["target", "bow_var", "bi_var", "ltr_var", "rtl_var", "headnoroot_var", "path2root_var", "maximal_var", "combo-path2root_var-head_var"]:
            layer_accs = []
            layer_agrs = []
            layer_r2s = []
            for layer in [x for x in layer_list.split(",")]:

                total_expected += 1
                

                test_acc = None
                test_agr = None
                test_r2 = None
                
                if role_scheme == "target":
                    filename = "decoder_" + syntax_type + "_" + model + "_" + layer + "_0.log"
                else:
                    filename = "tpe_" + model + "_" + layer + "_" + role_scheme + "_" + syntax_type + "_parse_0.log"
                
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
                    layer_agrs.append(test_agr)
                    layer_r2s.append(test_r2)

        
            fo_acc.write(model + "_" + role_scheme + " <- c(" + ", ".join([str(x) for x in layer_accs]) + ")\n")
            if role_scheme != "target":
                fo_agr.write(model + "_" + role_scheme + " <- c(" + ", ".join([str(x) for x in layer_agrs]) + ")\n")
                fo_r2.write(model + "_" + role_scheme + " <- c(" + ", ".join([str(x) for x in layer_r2s]) + ")\n")

        fo_acc.write("\n")
        fo_agr.write("\n")
        fo_r2.write("\n")

    fo_acc.close()
    fo_agr.close()
    fo_r2.close()

    print(total_seen, total_expected)



