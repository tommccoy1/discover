

fo = open("analogies.sh", "w")

for task in ["copy", "reverse", "interleave", "sort"]:

    for architecture in ["mlp", "gru", "transformer_bottleneck"]:

        for index in range(10):

            command = "python analogies_interventions.py --json_args letter_sequence/logs/" + architecture + "_" + task + "_" + str(index) + ".training_args.json --encode_on_the_fly --task " + task.replace("sort", "sort_ascending") + " --analogy_suffixes ltr,rtl,bi,bow,tree,abc --prnt"
            fo.write(command + "\n")

fo.close()

