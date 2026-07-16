
import os


fo = open("logs/aggregated_hidden_decoder_accs.txt", "w")

total_seen = 0
total_expected = 0
all_accs = []
for model, layers, hidden_size in [
        ("gemma-3-27b-pt", "1,16,31,46,62", "5376"),
        ("gpt2-xl", "1,12,24,36,48", "1600"),
        ("gpt-oss-20b", "1,6,12,18,24", "2880"),
        ("pythia-12b", "1,9,18,27,36", "5120"),
        ("Qwen3-14B", "1,10,20,30,40", "5120"),
        ("OLMo-2-1124-13B", "1,10,20,30,40", "5120"),
        ("Llama-3.1-8B", "1,8,16,24,32", "4096")
        ]:

    for layer in layers.split(","):
        
        test_accs = []
        
        for model_index in range(5):

            total_expected += 1

            test_acc = None
            filename = "decoder_" + model + "_" + layer + "_" + str(model_index) + ".log"
            if filename in os.listdir("logs/"):
                fi = open("logs/" + filename, "r")
                for line in fi:
                    if "Test accuracy:" in line:
                        test_acc = round(float(line.strip().split()[-1]), 2)
                        total_seen += 1
                fi.close()
            test_accs.append(str(test_acc))

        fo.write("hidden_decode_acc_" + model.replace("-", "_") + "_" + layer + " <- c(" + ", ".join(test_accs) + ")\n")
        all_accs.append("hidden_decode_acc_" + model.replace("-", "_") + "_" + layer)

fo.write("all_accs <- c(" + ", ".join(all_accs) + ")\n\n")

fo.close()
print(total_seen, total_expected)
