

content_list = ["content",
        ]

structure_list = ["function", "nounswap"]



command_file = open("interventions.sh", "w")

for model_index in range(5):

    for structure in structure_list:
        command = "python interventions_ensemble.py --json_args logic_1hop/logs/tpe_ensemble_gpt-oss_logic_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + structure + " --intervention_all_bidirectionalspec --log_suffix _" + str(model_index)
        command_file.write("module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; " + command + "\n")

        command = "python interventions_ensemble.py --json_args logic_1hop/logs/tpe_ensemble_gpt-oss_logic_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + structure + " --intervention_other_bidirectionalspec --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write("module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; " + command + "\n")

        command = "python interventions_ensemble.py --json_args logic_1hop/logs/tpe_ensemble_gpt-oss_logic_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + structure + " --intervention_self_bidirectionalspec --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write("module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; " + command + "\n")


    for content in content_list:
        command = "python interventions_ensemble.py --json_args logic_1hop/logs/tpe_ensemble_gpt-oss_logic_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + content + " --intervention_all_bidirectional --log_suffix _" + str(model_index)
        command_file.write("module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; " + command + "\n")

        command = "python interventions_ensemble.py --json_args logic_1hop/logs/tpe_ensemble_gpt-oss_logic_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + content + " --intervention_other_bidirectional --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write("module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; " + command + "\n")

        command = "python interventions_ensemble.py --json_args logic_1hop/logs/tpe_ensemble_gpt-oss_logic_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + content + " --intervention_self_bidirectional --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write("module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; " + command + "\n")


command_file.close()

