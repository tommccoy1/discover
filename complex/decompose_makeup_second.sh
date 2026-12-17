

module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; python decompose.py --architecture gemma-3-27b-pt --decoder_model_name gemma-3-27b-pt_62 --discover_hidden_size 5376 --discover_emb_size 300 --discover_role_emb_size 100 --discover_role_scheme maximal_var --discover_has_linear_layer --patience 5 --learning_rate_decay_patience 5 --eval_every 100 --dropout 0.1 --lr 0.001 --eval_r_squared --eval_swapping --data_dir /gpfs/radev/home/rtm34/scratch/discover/complex/data/ --weight_dir /gpfs/radev/home/rtm34/scratch/discover/complex/weights/ --log_dir complex/logs/ --batch_size 32 --batches_per_buffer 100 --task_type encoding --shuffle --stream --dataset_prefix sentences --model_name tpe_gemma-3-27b-pt_62_maximal_var_sentences --headers --discover_no_load_target --hidden_decoder_name /gpfs/radev/home/rtm34/scratch/discover/complex/weights/decoder_gemma-3-27b-pt_62_2 --prnt --size_to_compress 5376 --hidden_size 1024 --n_layers 6 --n_head 16 --dim_feedforward 4096 --standardization_filename /gpfs/radev/home/rtm34/scratch/discover/complex/data/gemma-3-27b-pt_62_sentences.train_encodings.stats  --dataset_prefix_to_encode sentences



