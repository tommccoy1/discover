

fo = open("encodings_interventions.sh", "w")

for model, layers in [
        ("gemma-3-27b-pt", "1,16,31,46,62"), 
        ("gpt2-xl", "1,12,24,36,48"), 
        ("gpt-oss-20b", "1,6,12,18,24"),
        ("pythia-12b", "1,9,18,27,36"), 
        ("Qwen3-14B", "1,10,20,30,40"), 
        ("OLMo-2-1124-13B", "1,10,20,30,40"), 
        ("Llama-3.1-8B", "1,8,16,24,32")
        ]:

    command = "python generate_encodings_llm.py --data_dir /gpfs/radev/home/rtm34/scratch/discover/list_5_5/data/ --architecture " + model + " --dataset_prefix sentences --token_to_encode . --layers " + layers + " --headers --batch_size 32 --files_to_encode .interventions"

    fo.write(command + "\n")


fo.close()

