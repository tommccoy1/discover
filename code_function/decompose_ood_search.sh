





python decompose_ensemble.py --llm_name gpt-oss --discover_role_scheme code_bi_ttttffffff --discover_emb_size 100 --discover_role_emb_size 50 --log_dir code_function/logs/ --weight_dir code_function/weights/ --data_dir code_function/data/ --truncate_after_strs '<|end|>,<' --truncate_before_strs 'final<|message|>' --batch_size 12 --prefix_filename prefix_ood.txt --lr 0.0001 --patience 5 --learning_rate_decay_patience 2 --eval_every 200 --eval_acc_every 2000 --valid_stop_early_index 100 --valid_acc_stop_early_index 100 --max_length 50 --discover_dataset_prefix sentences_ood --extra_evaluation_suffixes .gen1_valid,.gen2_valid --log_suffix _ood_l21_0.01 --l21_lambda_fillers_ens 0.01 --l21_lambda_roles_ens 0.01


python decompose_ensemble.py --llm_name gpt-oss --discover_role_scheme code_bi_ttttffffff --discover_emb_size 100 --discover_role_emb_size 50 --log_dir code_function/logs/ --weight_dir code_function/weights/ --data_dir code_function/data/ --truncate_after_strs '<|end|>,<' --truncate_before_strs 'final<|message|>' --batch_size 12 --prefix_filename prefix_ood.txt --lr 0.0001 --patience 5 --learning_rate_decay_patience 2 --eval_every 200 --eval_acc_every 2000 --valid_stop_early_index 100 --valid_acc_stop_early_index 100 --max_length 50 --discover_dataset_prefix sentences_ood --extra_evaluation_suffixes .gen1_valid,.gen2_valid --log_suffix _ood_l21_0.001 --l21_lambda_fillers_ens 0.001 --l21_lambda_roles_ens 0.001

python decompose_ensemble.py --llm_name gpt-oss --discover_role_scheme code_bi_ttttffffff --discover_emb_size 100 --discover_role_emb_size 50 --log_dir code_function/logs/ --weight_dir code_function/weights/ --data_dir code_function/data/ --truncate_after_strs '<|end|>,<' --truncate_before_strs 'final<|message|>' --batch_size 12 --prefix_filename prefix_ood.txt --lr 0.0001 --patience 5 --learning_rate_decay_patience 2 --eval_every 200 --eval_acc_every 2000 --valid_stop_early_index 100 --valid_acc_stop_early_index 100 --max_length 50 --discover_dataset_prefix sentences_ood --extra_evaluation_suffixes .gen1_valid,.gen2_valid --log_suffix _ood_l21_0.0001 --l21_lambda_fillers_ens 0.0001 --l21_lambda_roles_ens 0.0001

python decompose_ensemble.py --llm_name gpt-oss --discover_role_scheme code_bi_ttttffffff --discover_emb_size 100 --discover_role_emb_size 50 --log_dir code_function/logs/ --weight_dir code_function/weights/ --data_dir code_function/data/ --truncate_after_strs '<|end|>,<' --truncate_before_strs 'final<|message|>' --batch_size 12 --prefix_filename prefix_ood.txt --lr 0.0001 --patience 5 --learning_rate_decay_patience 2 --eval_every 200 --eval_acc_every 2000 --valid_stop_early_index 100 --valid_acc_stop_early_index 100 --max_length 50 --discover_dataset_prefix sentences_ood --extra_evaluation_suffixes .gen1_valid,.gen2_valid --log_suffix _ood_l21_0.0 --l21_lambda_fillers_ens 0.0 --l21_lambda_roles_ens 0.0



