



def remove_excess_space(string):
    if "  " in string:
        return remove_excess_space(string.replace("  ", " "))
    else:
        return string



# For variable sentences
word2pos = {}
word2pos["ROOT"] = "ROOT"
word2pos["was"] = "WAS"

word2pos[","] = "PUNCT"
word2pos["."] = "PUNCT"

word2pos["and"] = "Conj"

word2pos["that"] = "Comp"
word2pos["who"] = "Comp"

word2pos["by"] = "PassBy"

word2pos["the"] = "Det"

word2pos["near"] = "Prep"

word2pos["when"] = "Temp"
word2pos["after"] = "Temp"
word2pos["before"] = "Temp"

word2pos["knew"] = "VM"
word2pos["believed"] = "VM"
word2pos["thought"] = "VM"
word2pos["said"] = "VM"

word2pos["senator"] = "N"
word2pos["journalist"] = "N"
word2pos["composer"] = "N"
word2pos["director"] = "N"
word2pos["physicist"] = "N"
word2pos["scientist"] = "N"
word2pos["mathematician"] = "N"
word2pos["philosopher"] = "N"
word2pos["economist"] = "N"
word2pos["runner"] = "N"
word2pos["teacher"] = "N"
word2pos["artist"] = "N"
word2pos["librarian"] = "N"
word2pos["programmer"] = "N"
word2pos["barber"] = "N"
word2pos["tourist"] = "N"
word2pos["drummer"] = "N"
word2pos["magician"] = "N"
word2pos["captain"] = "N"
word2pos["explorer"] = "N"
word2pos["photographer"] = "N"
word2pos["carpenter"] = "N"
word2pos["technician"] = "N"
word2pos["poet"] = "N"
word2pos["pilot"] = "N"
word2pos["referee"] = "N"
word2pos["swimmer"] = "N"
word2pos["treasurer"] = "N"
word2pos["cartoonist"] = "N"
word2pos["lawyer"] = "N"
word2pos["blacksmith"] = "N"
word2pos["dancer"] = "N"
word2pos["secretary"] = "N"
word2pos["banker"] = "N"
word2pos["umpire"] = "N"
word2pos["engineer"] = "N"
word2pos["accountant"] = "N"
word2pos["governor"] = "N"
word2pos["illustrator"] = "N"
word2pos["intern"] = "N"
word2pos["actor"] = "N"
word2pos["butler"] = "N"
word2pos["author"] = "N"
word2pos["reporter"] = "N"
word2pos["cyclist"] = "N"
word2pos["professor"] = "N"
word2pos["novelist"] = "N"
word2pos["tutor"] = "N"
word2pos["coach"] = "N"
word2pos["sailor"] = "N"
word2pos["astronaut"] = "N"
word2pos["violinist"] = "N"
word2pos["architect"] = "N"
word2pos["doctor"] = "N"
word2pos["spy"] = "N"
word2pos["student"] = "N"
word2pos["astronomer"] = "N"
word2pos["ambassador"] = "N"
word2pos["chemist"] = "N"
word2pos["mayor"] = "N"
word2pos["miner"] = "N"
word2pos["manager"] = "N"
word2pos["painter"] = "N"
word2pos["biologist"] = "N"
word2pos["writer"] = "N"
word2pos["musician"] = "N"
word2pos["nurse"] = "N"
word2pos["inventor"] = "N"
word2pos["linguist"] = "N"
word2pos["baker"] = "N"
word2pos["detective"] = "N"
word2pos["translator"] = "N"
word2pos["chef"] = "N"
word2pos["president"] = "N"
word2pos["editor"] = "N"
word2pos["judge"] = "N"
word2pos["politician"] = "N"
word2pos["farmer"] = "N"
word2pos["gardener"] = "N"
word2pos["athlete"] = "N"

word2pos["recommended"] = "V"
word2pos["visited"] = "V"
word2pos["helped"] = "V"
word2pos["supported"] = "V"
word2pos["surprised"] = "V"
word2pos["hired"] = "V"
word2pos["avoided"] = "V"
word2pos["advised"] = "V"
word2pos["refuted"] = "V"
word2pos["stopped"] = "V"
word2pos["introduced"] = "V"
word2pos["mentioned"] = "V"
word2pos["encouraged"] = "V"
word2pos["thanked"] = "V"
word2pos["recognized"] = "V"
word2pos["admired"] = "V"
word2pos["saw"] = "V"
word2pos["called"] = "V"

word2pos["happy"] = "Adj"
word2pos["famous"] = "Adj"
word2pos["clever"] = "Adj"
word2pos["tall"] = "Adj"
word2pos["important"] = "Adj"
word2pos["helpful"] = "Adj"
word2pos["popular"] = "Adj"
word2pos["careful"] = "Adj"
word2pos["intelligent"] = "Adj"
word2pos["polite"] = "Adj"



def simple_tokenize(sent):
    sent = remove_excess_space(sent.replace(".", " . ").replace(",", " , ").strip()).lower()

    return sent.split()

def sent2pos(words):

    return [word2pos[word] for word in words]





def dep_parse(sentence):
    
    words = ["ROOT"] + simple_tokenize(sentence)
    poses = sent2pos(words)

    parent_indices = ["_" for word in words]
    parent_types = ["_" for word in words]
    edited_words = words[:]
    for index, (word, pos) in enumerate(zip(words, poses)):
        if pos == "Adj":
            if poses[index+1] == "N":
                parent_indices[index] = index + 1
                parent_types[index] = "adj"
                edited_words[index] = ""
        elif pos == "Det":
            if poses[index+1] == "N":
                parent_indices[index] = index + 1
                parent_types[index] = "ndet"
                edited_words[index] = ""
            elif poses[index+2] == "N":
                parent_indices[index] = index + 2
                parent_types[index] = "ndet"
                edited_words[index] = ""
        elif pos == "ROOT":
            parent_indices[index] = index
            parent_types[index] = "ROOT"
            edited_words[index] = ""
        elif pos == "PUNCT":
            parent_indices[index] = 0
            parent_types[index] = "punct"
            if word == ".":
                edited_words[index] = ""
        elif pos == "Prep":
            if poses[index+2] == "N":
                parent_indices[index] = index + 2
                parent_types[index] = "prepn"
                parent_indices[index+2] = index - 1
                parent_types[index+2] = "npobj"

                edited_words[index] = ""
                edited_words[index+1] = ""
                edited_words[index+2] = ""
            elif poses[index+3] == "N":
                parent_indices[index] = index + 3
                parent_types[index] = "prepn"
                parent_indices[index+3] = index - 1
                parent_types[index+3] = "npobj"

                edited_words[index] = ""
                edited_words[index+1] = ""
                edited_words[index+2] = ""
                edited_words[index+3] = ""
        elif pos == "Comp":
            if poses[index-1] == "V":
                # Verb with complement clause
                pass
            elif poses[index-1] == "N":
                # Noun with relative clause
                if poses[index+1] == "V":
                    if poses[index+3] == "N":
                        parent_indices[index] = index + 1
                        parent_types[index] = "rccompv"
                        parent_indices[index+1] = index - 1
                        parent_types[index+1] = "rcvhead"
                        parent_indices[index+3] = index + 1
                        parent_types[index+3] = "rcobjv"

                        edited_words[index] = ""
                        edited_words[index+1] = ""
                        edited_words[index+2] = ""
                        edited_words[index+3] = ""
                    elif poses[index+3] == "Adj" and poses[index+4] == "N":
                        parent_indices[index] = index + 1
                        parent_types[index] = "rccompv"
                        parent_indices[index+1] = index - 1
                        parent_types[index+1] = "rcvhead"
                        parent_indices[index+4] = index + 1
                        parent_types[index+4] = "rcobjv"

                        edited_words[index] = ""
                        edited_words[index+1] = ""
                        edited_words[index+2] = ""
                        edited_words[index+3] = ""
                        edited_words[index+4] = ""
                elif poses[index+2] == "N":
                    parent_indices[index] = index + 3
                    parent_types[index] = "rccompv"
                    parent_indices[index+2] = index + 3
                    parent_types[index+2] = "rcsubjv"
                    parent_indices[index+3] = index - 1
                    parent_types[index+3] = "rcvhead"

                    edited_words[index] = ""
                    edited_words[index+1] = ""
                    edited_words[index+2] = ""
                    edited_words[index+3] = ""
                elif poses[index+3] == "N":
                    parent_indices[index] = index + 4
                    parent_types[index] = "rccompv"
                    parent_indices[index+3] = index + 4
                    parent_types[index+3] = "rcsubjv"
                    parent_indices[index+4] = index - 1
                    parent_types[index+4] = "rcvhead"

                    edited_words[index] = ""
                    edited_words[index+1] = ""
                    edited_words[index+2] = ""
                    edited_words[index+3] = ""
                    edited_words[index+4] = ""

    nonempty_poses = []
    indices_nonempty = []

    for index, (word, pos, edited_word) in enumerate(zip(words, poses, edited_words)):
        if edited_word == "":
            continue
        else:
            nonempty_poses.append(pos)
            indices_nonempty.append(index)

    if nonempty_poses == ["N", "WAS", "V", "PassBy", "N"]:
        parent_indices[indices_nonempty[0]] = indices_nonempty[2]
        parent_types[indices_nonempty[0]] = "nsubjpass"
        edited_words[indices_nonempty[0]] = ""

        parent_indices[indices_nonempty[1]] = indices_nonempty[2]
        parent_types[indices_nonempty[1]] = "waspass"
        edited_words[indices_nonempty[1]] = ""

        parent_indices[indices_nonempty[2]] = 0
        parent_types[indices_nonempty[2]] = "mainvpass"
        edited_words[indices_nonempty[2]] = ""

        parent_indices[indices_nonempty[3]] = indices_nonempty[4]
        parent_types[indices_nonempty[3]] = "preppass"
        edited_words[indices_nonempty[3]] = ""

        parent_indices[indices_nonempty[4]] = indices_nonempty[2]
        parent_types[indices_nonempty[4]] = "objpass"
        edited_words[indices_nonempty[4]] = ""

    if nonempty_poses == ["N", "WAS", "V"]:
        parent_indices[indices_nonempty[0]] = indices_nonempty[2]
        parent_types[indices_nonempty[0]] = "nsubjpass"
        edited_words[indices_nonempty[0]] = ""

        parent_indices[indices_nonempty[1]] = indices_nonempty[2]
        parent_types[indices_nonempty[1]] = "waspass"
        edited_words[indices_nonempty[1]] = ""

        parent_indices[indices_nonempty[2]] = 0
        parent_types[indices_nonempty[2]] = "mainvpass"
        edited_words[indices_nonempty[2]] = ""


    if nonempty_poses == ["N", "V", "N"]:
        parent_indices[indices_nonempty[0]] = indices_nonempty[1]
        parent_types[indices_nonempty[0]] = "nsubj"
        edited_words[indices_nonempty[0]] = ""

        parent_indices[indices_nonempty[1]] = 0
        parent_types[indices_nonempty[1]] = "mainv"
        edited_words[indices_nonempty[1]] = ""

        parent_indices[indices_nonempty[2]] = indices_nonempty[1]
        parent_types[indices_nonempty[2]] = "dobj"
        edited_words[indices_nonempty[2]] = ""

    if nonempty_poses == ["N", "VM", "Comp", "N", "V", "N"]:
        parent_indices[indices_nonempty[0]] = indices_nonempty[1]
        parent_types[indices_nonempty[0]] = "nsubj"
        edited_words[indices_nonempty[0]] = ""

        parent_indices[indices_nonempty[1]] = 0
        parent_types[indices_nonempty[1]] = "mainv"
        edited_words[indices_nonempty[1]] = ""

        parent_indices[indices_nonempty[2]] = indices_nonempty[4]
        parent_types[indices_nonempty[2]] = "compclausev"
        edited_words[indices_nonempty[2]] = ""

        parent_indices[indices_nonempty[3]] = indices_nonempty[4]
        parent_types[indices_nonempty[3]] = "nsubj"
        edited_words[indices_nonempty[3]] = ""

        parent_indices[indices_nonempty[4]] = indices_nonempty[1]
        parent_types[indices_nonempty[4]] = "compvmainv"
        edited_words[indices_nonempty[4]] = ""

        parent_indices[indices_nonempty[5]] = indices_nonempty[4]
        parent_types[indices_nonempty[5]] = "dobj"
        edited_words[indices_nonempty[5]] = ""

    if nonempty_poses == ["N", "V", "N", "PUNCT", "Conj", "N", "V", "N"]:
        parent_indices[indices_nonempty[0]] = indices_nonempty[1]
        parent_types[indices_nonempty[0]] = "nsubj"
        edited_words[indices_nonempty[0]] = ""

        parent_indices[indices_nonempty[1]] = indices_nonempty[4]
        parent_types[indices_nonempty[1]] = "leftvconj"
        edited_words[indices_nonempty[1]] = ""

        parent_indices[indices_nonempty[2]] = indices_nonempty[1]
        parent_types[indices_nonempty[2]] = "dobj"
        edited_words[indices_nonempty[2]] = ""

        parent_indices[indices_nonempty[3]] = 0
        parent_types[indices_nonempty[3]] = "commaroot"
        edited_words[indices_nonempty[3]] = ""

        parent_indices[indices_nonempty[4]] = 0
        parent_types[indices_nonempty[4]] = "conjroot"
        edited_words[indices_nonempty[4]] = ""

        parent_indices[indices_nonempty[5]] = indices_nonempty[6]
        parent_types[indices_nonempty[5]] = "nsubj"
        edited_words[indices_nonempty[5]] = ""

        parent_indices[indices_nonempty[6]] = indices_nonempty[4]
        parent_types[indices_nonempty[6]] = "rightvconj"
        edited_words[indices_nonempty[6]] = ""

        parent_indices[indices_nonempty[7]] = indices_nonempty[6]
        parent_types[indices_nonempty[7]] = "dobj"
        edited_words[indices_nonempty[7]] = ""

    
    if nonempty_poses == ["Temp", "N", "V", "N", "PUNCT", "N", "V", "N"]:
        parent_indices[indices_nonempty[0]] = indices_nonempty[2]
        parent_types[indices_nonempty[0]] = "tempv"
        edited_words[indices_nonempty[0]] = ""

        parent_indices[indices_nonempty[1]] = indices_nonempty[2]
        parent_types[indices_nonempty[1]] = "nsubj"
        edited_words[indices_nonempty[1]] = ""

        parent_indices[indices_nonempty[2]] = indices_nonempty[6]
        parent_types[indices_nonempty[2]] = "vtempleftmain"
        edited_words[indices_nonempty[2]] = ""

        parent_indices[indices_nonempty[3]] = indices_nonempty[2]
        parent_types[indices_nonempty[3]] = "dobj"
        edited_words[indices_nonempty[3]] = ""

        parent_indices[indices_nonempty[4]] = 0
        parent_types[indices_nonempty[4]] = "puncttemproot"
        edited_words[indices_nonempty[4]] = ""

        parent_indices[indices_nonempty[5]] = indices_nonempty[6]
        parent_types[indices_nonempty[5]] = "nsubj"
        edited_words[indices_nonempty[5]] = ""

        parent_indices[indices_nonempty[6]] = 0
        parent_types[indices_nonempty[6]] = "mainv"
        edited_words[indices_nonempty[6]] = ""

        parent_indices[indices_nonempty[7]] = indices_nonempty[6]
        parent_types[indices_nonempty[7]] = "dobj"
        edited_words[indices_nonempty[7]] = ""

    if nonempty_poses == ["N", "V", "N", "Temp", "N", "V", "N"]:
        parent_indices[indices_nonempty[0]] = indices_nonempty[1]
        parent_types[indices_nonempty[0]] = "nsubj"
        edited_words[indices_nonempty[0]] = ""

        parent_indices[indices_nonempty[1]] = 0
        parent_types[indices_nonempty[1]] = "mainv"
        edited_words[indices_nonempty[1]] = ""

        parent_indices[indices_nonempty[2]] = indices_nonempty[1]
        parent_types[indices_nonempty[2]] = "dobj"
        edited_words[indices_nonempty[2]] = ""

        parent_indices[indices_nonempty[3]] = indices_nonempty[5]
        parent_types[indices_nonempty[3]] = "tempv"
        edited_words[indices_nonempty[3]] = ""

        parent_indices[indices_nonempty[4]] = indices_nonempty[5]
        parent_types[indices_nonempty[4]] = "nsubj"
        edited_words[indices_nonempty[4]] = ""

        parent_indices[indices_nonempty[5]] = indices_nonempty[1]
        parent_types[indices_nonempty[5]] = "vtemprightmain"
        edited_words[indices_nonempty[5]] = ""

        parent_indices[indices_nonempty[6]] = indices_nonempty[5]
        parent_types[indices_nonempty[6]] = "dobj"
        edited_words[indices_nonempty[6]] = ""
    
    
    nonempty_poses = []
    indices_nonempty = []

    for index, (word, pos, edited_word) in enumerate(zip(words, poses, edited_words)):
        if edited_word == "":
            continue
        else:
            nonempty_poses.append(pos)
            indices_nonempty.append(index)


    nonempty_poses_empty = True
    for elt in nonempty_poses:
        if elt != "":
            nonempty_poses_empty = False

    if not nonempty_poses_empty:
        print(sentence)
        print(edited_words)
        print(nonempty_poses)
        print("")
    return parent_indices, parent_types, words


def path_to_root(index, parent_indices, parent_types):
    done = False
    path = []
    current_index = index

    while not done:
        parent_index = parent_indices[current_index]
        parent_type = parent_types[current_index]
        path.append(parent_type)
        current_index = parent_index
        if parent_type == "ROOT":
            done = True

    return "_".join(path)

def all_paths(parent_indices, parent_types):
    
    paths = []

    for index in range(len(parent_indices)):
        path = path_to_root(index, parent_indices, parent_types)
        paths.append(path)

    return paths

def heads(words, parent_indices):

    return [words[parent_indices[index]] for index in range(len(words))]




def children_of_index(index, words, parent_indices, parent_types):

    children = []
    for word_index, (word, parent_index, parent_type) in enumerate(zip(words, parent_indices, parent_types)):

        if word_index == 0:
            pass

        elif parent_index == index:
            children.append(parent_type)
            children.append(word)

            children = children + children_of_index(word_index, words, parent_indices, parent_types)

    children.append("<end>")

    return children

def dep_string(sentence):

    parent_indices, parent_types, words = dep_parse(sentence)
    linearized_dep_tree = children_of_index(0, words, parent_indices, parent_types)[:-1]
    if len(linearized_dep_tree) != 3*len(words[1:]):
        print(words)
        print(linearized_dep_tree)
        print(len(words), len(linearized_dep_tree))
        raise Exception("Dependency string is the wrong length")

    return " ".join(linearized_dep_tree)



if __name__ == "__main__":

    sentence = "The architect near the musician was avoided."

    print(dep_string(sentence))
    15/0

    parent_indices, parent_types, words = dep_parse(sentence)
    print(parent_indices)
    print(parent_types)
    print(words)
    print(all_paths(parent_indices, parent_types))
    print(heads(words, parent_indices))


    print(children_of_index(0, words, parent_indices, parent_types))

    15/0
    indices_to_check = [0]
    dep_tree = []
    while len(current_index) != 0:
        current_index = indices_to_check[-1]
        indices_to_check = indices_to_check[:-1]
        for word, parent_index, parent_type in zip(words, parent_indices, parent_types):
            print(word, parent_index, words[parent_index])

            if parent_index == current_index:
                dep_tree.append(parent_type)
                dep_tree.append(word)

                indices_to_check






    15/0

    filenames = ["variable/data/sentences.test", "variable/data/sentences.valid", "variable/data/sentences.train"]

    nonempty_roles = 0
    total_roles = 0

    for filename in filenames:
        fi = open(filename, "r")
        first = True

        for line in fi:
            if first:
                first = False
                continue

            roles = dep_parse(line.strip())
            for role in roles:
                if role != "_":
                    nonempty_roles += 1
                total_roles += 1

    print(round(nonempty_roles/total_roles, 2), nonempty_roles, total_roles)






