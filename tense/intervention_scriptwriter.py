


content_list = ["content",
        "content1change",
        "content2change",
        ]

valid_list = ["rcargmovekeep", "rcargmoveswap",
        "rcmovekeep", "rcmoveswap",
        "ppmove",
        "adjmove",
        ]

invalid_list = ["rcfront", "rcback", "ppfront", "ppback"]

command_file = open("interventions.sh", "w")

preliminaries = "module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; "
for model_index in range(5):

    for valid in valid_list:
        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + valid + " --intervention_all_bidirectionalspec --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")

        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + valid + " --intervention_other_bidirectionalspec --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")

        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + valid + " --intervention_self_bidirectionalspec --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")


    for content in content_list:
        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + content + " --intervention_all_bidirectional --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")

        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + content + " --intervention_other_bidirectional --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")

        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + content + " --intervention_self_bidirectional --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")






    for invalid in invalid_list:
        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + invalid + "1 --intervention_foil " + invalid + "2 --intervention_all_bidirectionalspec --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")

        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + invalid + "2 --intervention_foil " + invalid + "1 --intervention_all_bidirectionalspec --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")

        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + invalid + "1 --intervention_foil " + invalid + "1 --intervention_all_bidirectionalspec --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")

        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + invalid + "2 --intervention_foil " + invalid + "2 --intervention_all_bidirectionalspec --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")



        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + invalid + "1 --intervention_foil " + invalid + "2 --intervention_other_bidirectionalspec --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")

        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + invalid + "2 --intervention_foil " + invalid + "1 --intervention_other_bidirectionalspec --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")

        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + invalid + "1 --intervention_foil " + invalid + "1 --intervention_other_bidirectionalspec --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")

        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + invalid + "2 --intervention_foil " + invalid + "2 --intervention_other_bidirectionalspec --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")


        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + invalid + "1 --intervention_foil " + invalid + "2 --intervention_self_bidirectionalspec --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")

        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + invalid + "2 --intervention_foil " + invalid + "1 --intervention_self_bidirectionalspec --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")

        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + invalid + "1 --intervention_foil " + invalid + "1 --intervention_self_bidirectionalspec --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")

        command = "python interventions_ensemble.py --json_args tense/logs/tpe_ensemble_gpt-oss_passive_bi_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + invalid + "2 --intervention_foil " + invalid + "2 --intervention_self_bidirectionalspec --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")


command_file.close()




