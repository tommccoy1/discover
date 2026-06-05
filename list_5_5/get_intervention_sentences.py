


def remove_excess_spaces(sentence):
    if "  " in sentence:
        return remove_excess_spaces(sentence.replace("  ", " "))
    else:
        return sentence

def format_sentence(sentence):
    new_sentence = sentence.strip().lower()
    new_sentence = new_sentence.replace(".", " . ").replace(",", " , ")
    new_sentence = remove_excess_spaces(new_sentence).strip()

    return new_sentence

fi = open("/gpfs/radev/home/rtm34/scratch/discover/list_5_5/data/interventions.interventions", "r")

fo = open("/gpfs/radev/home/rtm34/scratch/discover/list_5_5/data/sentences.interventions", "w")

fo.write("sentence\ttarget_seq\n")

first = True
for line in fi:
    if first:
        first = False
        continue
    parts = line.strip().split("\t")
    for sentence in [parts[0], parts[2]]:
        fo.write(sentence + "\t" + format_sentence(sentence) + "\n")



fi.close()
fo.close()


