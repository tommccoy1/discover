

directory = "conj"

fo = open("decompose_llms.sh", "w")

model_list = [("gemma-3-27b-pt", "1,16,31,46,62", 5376),
        ("gpt2-xl", "1,12,24,36,48", 1600),
        ("gpt-oss-20b", "1,6,12,18,24", "2880"),
        ("pythia-12b", "1,9,18,27,36", 5120),
        ("Qwen3-14B", "1,10,20,30,40", 5120),
        ("OLMo-2-1124-13B", "1,10,20,30,40", 5120),
        ("Llama-3.1-8B", "1,8,16,24,32", 4096)]

for seed in range(5):

    for model, layer_list, hidden_size in model_list:
        for layer in [int(x) for x in layer_list.split(",")]:
            for role_scheme in ["snvnon_conj", "snvnon_lex_conj"]:
                
                emb_size = 100
                role_emb_size = 100

                preliminaries = "module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; "
                command = "python decompose.py --architecture " + model + " --decoder_model_name " + model + "_" + str(layer) + " --discover_hidden_size " + str(hidden_size) + " --discover_emb_size " + str(emb_size) + " --discover_role_emb_size " + str(role_emb_size) + " --discover_role_scheme " + role_scheme + " --discover_has_linear_layer --patience 5 --learning_rate_decay_patience 5 --eval_every 100 --dropout 0.1 --lr 0.001 --eval_r_squared --eval_swapping --data_dir /gpfs/radev/home/rtm34/scratch/discover/" + directory + "/data/ --weight_dir /gpfs/radev/home/rtm34/scratch/discover/" + directory + "/weights/ --log_dir " + directory + "/logs/ --batch_size 32 --batches_per_buffer 100 --task_type encoding --shuffle --stream --dataset_prefix sentences --model_name tpe_" + model + "_" + str(layer) + "_" + role_scheme + "_sentences --headers --discover_no_load_target --hidden_decoder_name /gpfs/radev/home/rtm34/scratch/discover/" + directory + "/weights/decoder_" + model + "_" + str(layer) + "_" + str(seed) + " --prnt --size_to_compress " + str(hidden_size) + " --hidden_size 1024 --n_layers 6 --n_head 16 --dim_feedforward 4096 --standardization_filename /gpfs/radev/home/rtm34/scratch/discover/" + directory + "/data/" + model + "_" + str(layer) + "_sentences.train_encodings.stats"

                fo.write(preliminaries + command + "\n")





