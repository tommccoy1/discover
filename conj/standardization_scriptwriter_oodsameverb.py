

fo = open("standardization_oodsameverb.sh", "w")

for model, layers in [
        ("gemma-3-27b-pt", "1,16,31,46,62"), 
        ("gpt2-xl", "1,12,24,36,48"), 
        ("gpt-oss-20b", "1,6,12,18,24"),
        ("pythia-12b", "1,9,18,27,36"), 
        ("Qwen3-14B", "1,10,20,30,40"), 
        ("OLMo-2-1124-13B", "1,10,20,30,40"), 
        ("Llama-3.1-8B", "1,8,16,24,32")
        ]:

    for layer in layers.split(","):
    
        for prefix in ["sentences_ood_sameverb"]:
            
            preliminaries = "module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; "
            command = "python compute_standardization_vectors.py --filename /gpfs/radev/home/rtm34/scratch/discover/conj/data/" + model + "_" + layer + "_" + prefix + ".train_encodings"
            fo.write(preliminaries + command + "\n")

fo.close()


