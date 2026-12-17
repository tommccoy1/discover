

directory = "/gpfs/radev/home/rtm34/scratch/discover/list_5_5"

fo = open("interventions_reruns.sh", "w")

model_list = [("gemma-3-27b-pt", "1,16,31,46,62", 5376),
        ("gpt2-xl", "1,12,24,36,48", 1600),
        ("gpt-oss-20b", "1,6,12,18,24", "2880"),
        ("pythia-12b", "1,9,18,27,36", 5120),
        ("Qwen3-14B", "1,10,20,30,40", 5120),
        ("OLMo-2-1124-13B", "1,10,20,30,40", 5120),
        ("Llama-3.1-8B", "1,8,16,24,32", 4096)]

for model, layer_list, hidden_size in model_list:
    for layer in [int(x) for x in layer_list.split(",")]:
        for role_scheme in ["bi_list"]:
            for seed in range(1,5):
                
                emb_size = 300
                role_emb_size = 100

                preliminaries = "module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; "
                command = "python analogies_interventions.py --json_args list_5_5/logs/decoder_" + model + "_" + str(layer) + "_" + str(seed) + ".training_args.json  --task copy_list --intervention_suffixes interventions --discover_json_args list_5_5/logs/tpe_" + model + "_" + str(layer) + "_" + role_scheme + "_sentences_" + str(seed) + ".decomposition_args.json --prnt --architecture HiddenDecoder"


                
                fo.write(preliminaries + command + "\n")


fo.close()


