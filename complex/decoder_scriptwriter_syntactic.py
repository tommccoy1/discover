

fo = open("hidden_decoder_syntactic.sh", "w")
directory = "/gpfs/radev/home/rtm34/scratch/discover/complex"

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

        preliminaries = "module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; "
        command = "python train_decoder.py --size_to_compress " + hidden_size + " --hidden_size 1024 --n_layers 6 --n_head 16 --dim_feedforward 4096 --architecture " + model + " --decoder_model_name " + model + "_" + layer + " --patience 5 --learning_rate_decay_patience 5 --eval_every 100 --dropout 0.1 --lr 0.0001 --data_dir " + directory + "/data/ --weight_dir " + directory + "/weights/ --log_dir complex/logs/ --batch_size 32 --batches_per_buffer 100  --shuffle --stream --dataset_prefix const_parse --model_name decoder_const_" + model + "_" + layer + " --headers --prnt --standardization_filename " + directory + "/data/" + model + "_" + str(layer) + "_const_parse.train_encodings.stats"
        fo.write(preliminaries + command + "\n")


        command = "python train_decoder.py --size_to_compress " + hidden_size + " --hidden_size 1024 --n_layers 6 --n_head 16 --dim_feedforward 4096 --architecture " + model + " --decoder_model_name " + model + "_" + layer + " --patience 5 --learning_rate_decay_patience 5 --eval_every 100 --dropout 0.1 --lr 0.0001 --data_dir " + directory + "/data/ --weight_dir " + directory + "/weights/ --log_dir complex/logs/ --batch_size 32 --batches_per_buffer 100  --shuffle --stream --dataset_prefix dep_parse --model_name decoder_dep_" + model + "_" + layer + " --headers --prnt --standardization_filename " + directory + "/data/" + model + "_" + str(layer) + "_dep_parse.train_encodings.stats"
        fo.write(preliminaries + command + "\n")



fo.close()

