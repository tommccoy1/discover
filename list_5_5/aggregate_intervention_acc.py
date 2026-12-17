
import os


fo = open("logs/aggregated_intervention_acc.txt", "w")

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
for model, layer_list, hidden_size in model_list:
    for layer in [int(x) for x in layer_list.split(",")]:
        
        for condition in ["target", "intervention"]:

            list_accs = []
            for seed in range(5):
            
                if condition == "target":
                    filename = "decoder_" + model + "_" + str(layer) + "_" + str(seed) + ".log"
                    total_expected += 1
                    analogy_acc = None
                    if filename in os.listdir("logs/"):
                        fi = open("logs/" + filename, "r")

                        for line in fi:
                            if "Test accuracy:" in line:
                                analogy_acc = round(float(line.strip().split()[-1]), 2)

                else:

                    filename = "decoder_" + model + "_" + str(layer) + "_" + str(seed) + ".interventions_interventions_log"
                    total_expected += 1
                    analogy_acc = None
                    if filename in os.listdir("logs/"):
                        fi = open("logs/" + filename, "r")

                        for line in fi:
                            if "Accuracy on interventions interventions:" in line:
                                analogy_acc = round(float(line.strip().split()[-1]), 2)

                list_accs.append(str(analogy_acc))
                if analogy_acc is not None:
                    total_seen += 1


                    
            fo.write(model.replace("-", "_") + "_" + str(layer) + "_" + condition + "_list" + " <- c(" + ", ".join(list_accs) + ")\n")
            all_accs.append(model.replace("-", "_") + "_" + str(layer) + "_" + condition + "_list")


fo.write("all_accs <- c(" + ",".join(all_accs) + ")\n")

print(total_seen, total_expected)
fo.close()

