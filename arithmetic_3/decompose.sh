

python decompose_ensemble.py --llm_name gpt-oss --discover_role_scheme biall_prefix --discover_emb_size 100 --discover_role_emb_size 50 --log_dir arithmetic_3/logs/ --weight_dir arithmetic_3/weights/ --data_dir arithmetic_3/data/ --truncate_after_strs '<|end|>,<' --truncate_before_strs 'final<|message|>' --delete_strings ")}" --first_word --batch_size 24 --prefix_filename prefix.txt --lr 0.0001 --patience 10 --learning_rate_decay_patience 5 --eval_every 200 --eval_acc_every 2000 --valid_stop_early_index 100 --valid_acc_stop_early_index 100 --max_length 50 --random_seed 12345

python decompose_ensemble.py --llm_name gpt-oss --discover_role_scheme biself_prefix --discover_emb_size 100 --discover_role_emb_size 50 --log_dir arithmetic_3/logs/ --weight_dir arithmetic_3/weights/ --data_dir arithmetic_3/data/ --truncate_after_strs '<|end|>,<' --truncate_before_strs 'final<|message|>' --delete_strings ")}" --first_word --batch_size 24 --prefix_filename prefix.txt --lr 0.0001 --patience 10 --learning_rate_decay_patience 5 --eval_every 200 --eval_acc_every 2000 --valid_stop_early_index 100 --valid_acc_stop_early_index 100 --max_length 50 --random_seed 12345

python decompose_ensemble.py --llm_name gpt-oss --discover_role_scheme bow_prefix --discover_emb_size 100 --discover_role_emb_size 50 --log_dir arithmetic_3/logs/ --weight_dir arithmetic_3/weights/ --data_dir arithmetic_3/data/ --truncate_after_strs '<|end|>,<' --truncate_before_strs 'final<|message|>' --delete_strings ")}" --first_word --batch_size 24 --prefix_filename prefix.txt --lr 0.0001 --patience 10 --learning_rate_decay_patience 5 --eval_every 200 --eval_acc_every 2000 --valid_stop_early_index 100 --valid_acc_stop_early_index 100 --max_length 50 --random_seed 12345

python decompose_ensemble.py --llm_name gpt-oss --discover_role_scheme arithmetic_bi --discover_emb_size 100 --discover_role_emb_size 50 --log_dir arithmetic_3/logs/ --weight_dir arithmetic_3/weights/ --data_dir arithmetic_3/data/ --truncate_after_strs '<|end|>,<' --truncate_before_strs 'final<|message|>' --delete_strings ")}" --first_word --batch_size 24 --prefix_filename prefix.txt --lr 0.0001 --patience 10 --learning_rate_decay_patience 5 --eval_every 200 --eval_acc_every 2000 --valid_stop_early_index 100 --valid_acc_stop_early_index 100 --max_length 50 --random_seed 12345


python decompose_ensemble.py --llm_name gpt-oss --discover_role_scheme arithmetic_single --discover_emb_size 100 --discover_role_emb_size 50 --log_dir arithmetic_3/logs/ --weight_dir arithmetic_3/weights/ --data_dir arithmetic_3/data/ --truncate_after_strs '<|end|>,<' --truncate_before_strs 'final<|message|>' --delete_strings ")}" --first_word --batch_size 24 --prefix_filename prefix.txt --lr 0.0001 --patience 10 --learning_rate_decay_patience 5 --eval_every 200 --eval_acc_every 2000 --valid_stop_early_index 100 --valid_acc_stop_early_index 100 --max_length 50 --random_seed 12345




