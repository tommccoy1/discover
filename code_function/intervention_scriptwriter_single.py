


content_list = ["singlevarswapall",
        "singlevarswapjustarg", 
        "singlevarswapjustlhs", 
        "singlevarswapjustval",
        "singlevarswapnoarg",
        "singlevarswapnolhs", 
        "singlevarswapnoval", 
        "singlefswapall", 
        "singlefswapjustcall", 
        "singlefswapjustlhs",
        "singlefswapjustval", 
        "singlefswapnocall",
        "singlefswapnolhs", 
        "singlefswapnoval"
        ]

valid_list = [
        ]

invalid_list = [
        ]

command_file = open("interventions_single.sh", "w")

preliminaries = "module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; "
for model_index in range(5):

    for content in content_list:
        if "swapall" in content:
            command = "python interventions_ensemble.py --json_args code_function/logs/tpe_ensemble_gpt-oss_code_single_fffftttfft_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + content + " --log_suffix _" + str(model_index)
        else:
            command = "python interventions_ensemble.py --json_args code_function/logs/tpe_ensemble_gpt-oss_code_single_fffftttfft_" + str(model_index) + ".decomposition_args.json --random_seed 12345 --intervention_type " + content + " --intervention_no_check_tpr --log_suffix _" + str(model_index)
        command_file.write(preliminaries + command + "\n")








command_file.close()




