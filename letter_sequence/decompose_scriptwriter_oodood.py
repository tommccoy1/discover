

fo = open("decompose_oodood.sh", "w")





fi = open("logs/aggregated_tpe_accs_ood_hypsearch.txt", "r")
name2lambda = {}
for line in fi:
    if line.strip() == "":
        continue
    parts = line.strip().split()
    model_name = "_".join(parts[0].split("_")[:-1])
    l21_lambda = parts[1]
    name2lambda[model_name] = l21_lambda
fi.close()


for model in ["mlp", "gru", "transformer", "transformer_bottleneck"]:
    for task in ["copy", "reverse", "interleave", "sort"]:
        for index in range(10):

            if task == "sort":
                role_scheme = "abc"
            else:
                role_scheme = "bi"

            task_type = "encoding"
            if model == "transformer":
                task_type = "encoding_seq"
                evals = " --eval_swapping --eval_tvd"
            else:
                evals = " --eval_swapping --eval_tvd --eval_nearest_neighbor_test --eval_r_squared"


            model_name = model + "_" + task + "_ood_" + role_scheme + "_" + str(index)
            json = "letter_sequence/logs/" + model_name + ".training_args.json"


            l21_lambda = name2lambda[model + "_" + task + "_" + role_scheme]

            discover_emb_size = "20"

            if model == "mlp" and task == "sort":
                discover_hidden = "128"
            else:
                discover_hidden = "64"

            preliminaries = "module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; "
            command = "python decompose.py --json_args " + json + " --discover_hidden_size " + discover_hidden + " --discover_emb_size " + discover_emb_size + " --discover_role_emb_size 20 --discover_role_scheme " + role_scheme + " --discover_has_linear_layer --eval_every 300 --batch_size 32 --model_name tpe_oodood_" + role_scheme + "_" + task_type + "_" + model_name + " --decoder_model_name " + model_name + " --task_type " + task_type + " --encode_on_the_fly" + evals + " --dataset_prefix_to_encode " + task + "_ood_" + role_scheme + " --extra_evaluation_suffixes .gen1,.gen2,.gen3,.gen4 --l21_lambda_fillers " + l21_lambda + " --l21_lambda_roles " + l21_lambda

            fo.write(preliminaries + command + "\n")




