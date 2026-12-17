

directory = "/gpfs/radev/home/rtm34/scratch/discover/complex"

fo = open("decompose_llms_syntactic_notrain.sh", "w")

model_list = [("gemma-3-27b-pt", "1,16,31,46,62", 5376),
        ("gpt2-xl", "1,12,24,36,48", 1600),
        ("gpt-oss-20b", "1,6,12,18,24", "2880"),
        ("pythia-12b", "1,9,18,27,36", 5120),
        ("Qwen3-14B", "1,10,20,30,40", 5120),
        ("OLMo-2-1124-13B", "1,10,20,30,40", 5120),
        ("Llama-3.1-8B", "1,8,16,24,32", 4096)]

for syntax_type in ["const", "dep"]:

    for seed in ["0", "1", "2", "3", "4"]:

            for model, layer_list, hidden_size in model_list:
                for layer in [int(x) for x in layer_list.split(",")]:
                    for role_scheme in ["bow_var", "bi_var", "ltr_var", "rtl_var", "headnoroot_var", "path2root_var", "maximal_var", "combo-path2root_var-head_var"]:
                        
                        emb_size = 300
                        role_emb_size = 100


                        preliminaries = "module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; "
                        command = "python decompose.py --architecture " + model + " --decoder_model_name " + model + "_" + str(layer) + " --discover_hidden_size " + str(hidden_size) + " --discover_emb_size " + str(emb_size) + " --discover_role_emb_size " + str(role_emb_size) + " --discover_role_scheme " + role_scheme + " --discover_has_linear_layer --patience 5 --learning_rate_decay_patience 5 --eval_every 100 --dropout 0.1 --lr 0.001 --eval_r_squared --eval_swapping --data_dir " + directory + "/data/ --weight_dir " + directory + "/weights/ --log_dir complex/logs/ --batch_size 32 --batches_per_buffer 100 --task_type encoding --shuffle --stream --dataset_prefix " + syntax_type + "_parse --model_name tpe_" + model + "_" + str(layer) + "_" + role_scheme + "_sentences_" + seed + " --headers --discover_no_load_target --hidden_decoder_name " + directory + "/weights/decoder_" + syntax_type + "_" + model + "_" + str(layer) + "_" + seed + " --prnt --size_to_compress " + str(hidden_size) + " --hidden_size 1024 --n_layers 6 --n_head 16 --dim_feedforward 4096 --standardization_filename " + directory + "/data/" + model + "_" + str(layer) + "_" + syntax_type + "_parse.train_encodings.stats  --dataset_prefix_to_encode " + syntax_type + "_parse --no_train --random_seed " + str(seed) + " --log_suffix _" + syntax_type



                        fo.write(preliminaries + command + "\n")



fo.close()






