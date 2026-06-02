

fo = open("decompose.sh", "w")

for model in ["mlp", "gru", "transformer", "transformer_bottleneck"]:
    for task in ["copy", "reverse", "interleave", "sort"]:
        for index in range(10):
            for role_scheme in ["ltr", "rtl", "bi", "wickel", "tree", "bow", "abc"]:

                for task_type in ["encoding"]:

                    if model == "transformer":
                        task_type = "encoding_seq"
                        evals = " --eval_swapping --eval_tvd"
                    else:
                        evals = " --eval_swapping --eval_tvd --eval_nearest_neighbor_test --eval_r_squared"


                    model_name = model + "_" + task + "_" + str(index)
                    json = "letter_sequence/logs/" + model_name + ".training_args.json"


                    discover_emb_size = "20"

                    if model == "mlp" and task == "sort":
                        discover_hidden = "128"
                    else:
                        discover_hidden = "64"

                    preliminaries = "module load Python/3.10.8-GCCcore-12.2.0; source .venv/bin/activate; "
                    command = "python decompose.py --json_args " + json + " --discover_hidden_size " + discover_hidden + " --discover_emb_size " + discover_emb_size + " --discover_role_emb_size 20 --discover_role_scheme " + role_scheme + " --discover_has_linear_layer --eval_every 300 --batch_size 32 --model_name tpe_" + role_scheme + "_" + task_type + "_" + model_name + " --decoder_model_name " + model_name + " --task_type " + task_type + " --encode_on_the_fly" + evals

                    fo.write(preliminaries + command + "\n")




