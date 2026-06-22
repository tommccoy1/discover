

python train_seq2seq.py --architecture AtomicPair --role_scheme ltr --hidden_size 64 --emb_size 64 --decoder_architecture Transformer --bottleneck --decoder_n_layers 4 --decoder_n_head 8 --patience 5 --learning_rate_decay_patience 5 --batch_size 32 --eval_every 300 --dropout 0.1 --dataset_prefix copy --headers --model_name atomicpair_copy --data_dir letter_sequence/data/ --weight_dir letter_sequence/weights/ --log_dir letter_sequence/logs/ --no_train_encoder


python train_seq2seq.py --architecture TPR --role_scheme ltr --hidden_size 64 --emb_size 10 --role_emb_size 10 --has_linear_layer --decoder_architecture Transformer --bottleneck --decoder_n_layers 4 --decoder_n_head 8 --patience 5 --learning_rate_decay_patience 5 --batch_size 32 --eval_every 300 --dropout 0.1 --dataset_prefix copy --headers --model_name tpr_copy --data_dir letter_sequence/data/ --weight_dir letter_sequence/weights/ --log_dir letter_sequence/logs/ --no_train_encoder

