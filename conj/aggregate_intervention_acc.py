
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
for model, layer_list, hidden_size in model_list:
    list_accs = []
    for layer in [int(x) for x in layer_list.split(",")]:
        
        
        filename = "decoder_" + model + "_" + str(layer) + "_0.interventions_interventions_log"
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


            
    fo.write(model + " <- c(" + ", ".join(list_accs) + ")\n")


print(total_seen, total_expected)


