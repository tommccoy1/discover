

fo = open("interventions.sh", "w")

for task in ["copy", "reverse", "interleave", "sort"]:

    for architecture in ["mlp", "gru", "transformer_bottleneck"]:

        for index in range(10):

            for suffix in ["ltr", "rtl", "bi", "bow", "tree", "abc"]:
                command = "python analogies_interventions.py --json_args letter_sequence/logs/" + architecture + "_" + task + "_" + str(index) + ".training_args.json --encode_on_the_fly --task " + task.replace("sort", "sort_ascending") + " --intervention_suffixes " + suffix + " --discover_json_args letter_sequence/logs/tpe_" + suffix + "_encoding_" + architecture + "_" + task + "_" + str(index) + "_0.decomposition_args.json --prnt"
                fo.write(command + "\n")

fo.close()

