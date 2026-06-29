
python decompose_ensemble.py --llm_name gpt-oss --discover_role_scheme biall_prefix --discover_emb_size 100 --discover_role_emb_size 50 --log_dir code_function/logs/ --weight_dir code_function/weights/ --data_dir code_function/data/ --truncate_after_strs '<|end|>,<' --truncate_before_strs 'final<|message|>' --batch_size 12 --prefix_filename prefix.txt --lr 0.0001 --patience 20 --learning_rate_decay_patience 10 --eval_every 200 --eval_acc_every 2000 --valid_stop_early_index 100 --valid_acc_stop_early_index 100 --max_length 50 --random_seed 12345

python decompose_ensemble.py --llm_name gpt-oss --discover_role_scheme biself_prefix --discover_emb_size 100 --discover_role_emb_size 50 --log_dir code_function/logs/ --weight_dir code_function/weights/ --data_dir code_function/data/ --truncate_after_strs '<|end|>,<' --truncate_before_strs 'final<|message|>' --batch_size 12 --prefix_filename prefix.txt --lr 0.0001 --patience 20 --learning_rate_decay_patience 10 --eval_every 200 --eval_acc_every 2000 --valid_stop_early_index 100 --valid_acc_stop_early_index 100 --max_length 50 --random_seed 12345


python decompose_ensemble.py --llm_name gpt-oss --discover_role_scheme bow_prefix --discover_emb_size 100 --discover_role_emb_size 50 --log_dir code_function/logs/ --weight_dir code_function/weights/ --data_dir code_function/data/ --truncate_after_strs '<|end|>,<' --truncate_before_strs 'final<|message|>' --batch_size 12 --prefix_filename prefix.txt --lr 0.0001 --patience 20 --learning_rate_decay_patience 10 --eval_every 200 --eval_acc_every 2000 --valid_stop_early_index 100 --valid_acc_stop_early_index 100 --max_length 50 --random_seed 12345


python decompose_ensemble.py --llm_name gpt-oss --discover_role_scheme code_bi_ttttffffff --discover_emb_size 100 --discover_role_emb_size 50 --log_dir code_function/logs/ --weight_dir code_function/weights/ --data_dir code_function/data/ --truncate_after_strs '<|end|>,<' --truncate_before_strs 'final<|message|>' --batch_size 12 --prefix_filename prefix.txt --lr 0.0001 --patience 20 --learning_rate_decay_patience 10 --eval_every 200 --eval_acc_every 2000 --valid_stop_early_index 100 --valid_acc_stop_early_index 100 --max_length 50 --random_seed 12345


python decompose_ensemble.py --llm_name gpt-oss --discover_role_scheme code_single_ttttffffff --discover_emb_size 100 --discover_role_emb_size 50 --log_dir code_function/logs/ --weight_dir code_function/weights/ --data_dir code_function/data/ --truncate_after_strs '<|end|>,<' --truncate_before_strs 'final<|message|>' --batch_size 12 --prefix_filename prefix.txt --lr 0.0001 --patience 20 --learning_rate_decay_patience 10 --eval_every 200 --eval_acc_every 2000 --valid_stop_early_index 100 --valid_acc_stop_early_index 100 --max_length 50 --random_seed 12345

