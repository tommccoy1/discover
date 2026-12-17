fo = open("train_target_models_ood.sh", "w")

for task in ["copy_ood_bi", "reverse_ood_bi", "interleave_ood_bi", "sort_ood_abc"]:

    if task == "sort_ood_abc":
        mlp_command = "python train_seq2seq.py --architecture MLP --hidden_size 128 --emb_size 10 --n_layers 1 --decoder_n_layers 2 --patience 5 --learning_rate_decay_patience 5 --batch_size 32 --eval_every 300 --dropout 0.1 --dataset_prefix " + task + " --headers --model_name mlp_" + task + " --data_dir letter_sequence/data/ --weight_dir letter_sequence/weights/ --log_dir letter_sequence/logs/ --extra_evaluation_suffixes .gen1,.gen2,.gen3,.gen4"
    else:
        mlp_command = "python train_seq2seq.py --architecture MLP --hidden_size 64 --emb_size 10 --n_layers 1 --decoder_n_layers 2 --patience 5 --learning_rate_decay_patience 5 --batch_size 32 --eval_every 300 --dropout 0.1 --dataset_prefix " + task + " --headers --model_name mlp_" + task + " --data_dir letter_sequence/data/ --weight_dir letter_sequence/weights/ --log_dir letter_sequence/logs/ --extra_evaluation_suffixes .gen1,.gen2,.gen3,.gen4"

    gru_command = "python train_seq2seq.py --architecture GRU --hidden_size 64 --emb_size 10 --patience 5 --learning_rate_decay_patience 5 --batch_size 32 --eval_every 300 --dropout 0.1 --dataset_prefix " + task + " --headers --model_name gru_" + task + " --data_dir letter_sequence/data/ --weight_dir letter_sequence/weights/ --log_dir letter_sequence/logs/ --extra_evaluation_suffixes .gen1,.gen2,.gen3,.gen4"

    transformer_command = "python train_seq2seq.py --architecture Transformer --hidden_size 64 --emb_size 10 --n_layers 4 --n_head 8 --patience 5 --learning_rate_decay_patience 5 --batch_size 32 --eval_every 300 --dropout 0.1 --dataset_prefix " + task + " --headers --model_name transformer_" + task + " --data_dir letter_sequence/data/ --weight_dir letter_sequence/weights/ --log_dir letter_sequence/logs/ --extra_evaluation_suffixes .gen1,.gen2,.gen3,.gen4"

    bottleneck_command = "python train_seq2seq.py --architecture Transformer --bottleneck --hidden_size 64 --emb_size 10 --n_layers 4 --n_head 8 --patience 5 --learning_rate_decay_patience 5 --batch_size 32 --eval_every 300 --dropout 0.1 --dataset_prefix " + task + " --headers --model_name transformer_bottleneck_" + task + " --data_dir letter_sequence/data/ --weight_dir letter_sequence/weights/ --log_dir letter_sequence/logs/ --extra_evaluation_suffixes .gen1,.gen2,.gen3,.gen4"


    preliminaries = "module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; "

    fo.write(preliminaries + mlp_command + "\n")
    fo.write(preliminaries + gru_command + "\n")
    fo.write(preliminaries + transformer_command + "\n")
    fo.write(preliminaries + bottleneck_command + "\n")


