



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

word2pos["can"] = "Aux"
word2pos["will"] = "Aux"
word2pos["does"] = "Aux"
word2pos["has"] = "Aux"
word2pos["would"] = "Aux"
word2pos["could"] = "Aux"
word2pos["should"] = "Aux"


word2pos["recommends"] = "Vs"
word2pos["visits"] = "Vs"
word2pos["helps"] = "Vs"
word2pos["supports"] = "Vs"
word2pos["surprises"] = "Vs"
word2pos["hires"] = "Vs"
word2pos["avoids"] = "Vs"
word2pos["advises"] = "Vs"
word2pos["refutes"] = "Vs"
word2pos["stops"] = "Vs"
word2pos["introduces"] = "Vs"
word2pos["mentions"] = "Vs"
word2pos["encourages"] = "Vs"
word2pos["thanks"] = "Vs"
word2pos["recognizes"] = "Vs"
word2pos["admires"] = "Vs"
word2pos["sees"] = "Vs"
word2pos["calls"] = "Vs"

word2pos["recommend"] = "V"
word2pos["visit"] = "V"
word2pos["help"] = "V"
word2pos["support"] = "V"
word2pos["surprise"] = "V"
word2pos["hire"] = "V"
word2pos["avoid"] = "V"
word2pos["advise"] = "V"
word2pos["refute"] = "V"
word2pos["stop"] = "V"
word2pos["introduce"] = "V"
word2pos["mention"] = "V"
word2pos["encourage"] = "V"
word2pos["thank"] = "V"
word2pos["recognize"] = "V"
word2pos["admire"] = "V"
word2pos["see"] = "V"
word2pos["call"] = "V"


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


word2pos["senators"] = "Ns"
word2pos["journalists"] = "Ns"
word2pos["composers"] = "Ns"
word2pos["directors"] = "Ns"
word2pos["physicists"] = "Ns"
word2pos["scientists"] = "Ns"
word2pos["mathematicians"] = "Ns"
word2pos["philosophers"] = "Ns"
word2pos["economists"] = "Ns"
word2pos["runners"] = "Ns"
word2pos["teachers"] = "Ns"
word2pos["artists"] = "Ns"
word2pos["librarians"] = "Ns"
word2pos["programmers"] = "Ns"
word2pos["barbers"] = "Ns"
word2pos["tourists"] = "Ns"
word2pos["drummers"] = "Ns"
word2pos["magicians"] = "Ns"
word2pos["captains"] = "Ns"
word2pos["explorers"] = "Ns"
word2pos["photographers"] = "Ns"
word2pos["carpenters"] = "Ns"
word2pos["technicians"] = "Ns"
word2pos["poets"] = "Ns"
word2pos["pilots"] = "Ns"
word2pos["referees"] = "Ns"
word2pos["swimmers"] = "Ns"
word2pos["treasurers"] = "Ns"
word2pos["cartoonists"] = "Ns"
word2pos["lawyers"] = "Ns"
word2pos["blacksmiths"] = "Ns"
word2pos["dancers"] = "Ns"
word2pos["secretaries"] = "Ns"
word2pos["bankers"] = "Ns"
word2pos["umpires"] = "Ns"
word2pos["engineers"] = "Ns"
word2pos["accountants"] = "Ns"
word2pos["governors"] = "Ns"
word2pos["illustrators"] = "Ns"
word2pos["interns"] = "Ns"
word2pos["actors"] = "Ns"
word2pos["butlers"] = "Ns"
word2pos["authors"] = "Ns"
word2pos["reporters"] = "Ns"
word2pos["cyclists"] = "Ns"
word2pos["professors"] = "Ns"
word2pos["novelists"] = "Ns"
word2pos["tutors"] = "Ns"
word2pos["coaches"] = "Ns"
word2pos["sailors"] = "Ns"
word2pos["astronauts"] = "Ns"
word2pos["violinists"] = "Ns"
word2pos["architects"] = "Ns"
word2pos["doctors"] = "Ns"
word2pos["spies"] = "Ns"
word2pos["students"] = "Ns"
word2pos["astronomers"] = "Ns"
word2pos["ambassadors"] = "Ns"
word2pos["chemists"] = "Ns"
word2pos["mayors"] = "Ns"
word2pos["miners"] = "Ns"
word2pos["managers"] = "Ns"
word2pos["painters"] = "Ns"
word2pos["biologists"] = "Ns"
word2pos["writers"] = "Ns"
word2pos["musicians"] = "Ns"
word2pos["nurses"] = "Ns"
word2pos["inventors"] = "Ns"
word2pos["linguists"] = "Ns"
word2pos["bakers"] = "Ns"
word2pos["detectives"] = "Ns"
word2pos["translators"] = "Ns"
word2pos["chefs"] = "Ns"
word2pos["presidents"] = "Ns"
word2pos["editors"] = "Ns"
word2pos["judges"] = "Ns"
word2pos["politicians"] = "Ns"
word2pos["farmers"] = "Ns"
word2pos["gardeners"] = "Ns"
word2pos["athletes"] = "Ns"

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


pst2sg = {}
pst2pl = {}

pst2sg["recommended"] = "recommends"
pst2sg["visited"] = "visits"
pst2sg["helped"] = "helps"
pst2sg["supported"] = "supports"
pst2sg["surprised"] = "surprises"
pst2sg["hired"] = "hires"
pst2sg["avoided"] = "avoids"
pst2sg["advised"] = "advises"
pst2sg["refuted"] = "refutes"
pst2sg["stopped"] = "stops"
pst2sg["introduced"] = "introduces"
pst2sg["mentioned"] = "mentions"
pst2sg["encouraged"] = "encourages"
pst2sg["thanked"] = "thanks"
pst2sg["recognized"] = "recognizes"
pst2sg["admired"] = "admires"
pst2sg["saw"] = "sees"
pst2sg["called"] = "calls"

pst2pl["recommended"] = "recommend"
pst2pl["visited"] = "visit"
pst2pl["helped"] = "help"
pst2pl["supported"] = "support"
pst2pl["surprised"] = "surprise"
pst2pl["hired"] = "hire"
pst2pl["avoided"] = "avoid"
pst2pl["advised"] = "advise"
pst2pl["refuted"] = "refute"
pst2pl["stopped"] = "stop"
pst2pl["introduced"] = "introduce"
pst2pl["mentioned"] = "mention"
pst2pl["encouraged"] = "encourage"
pst2pl["thanked"] = "thank"
pst2pl["recognized"] = "recognize"
pst2pl["admired"] = "admire"
pst2pl["saw"] = "see"
pst2pl["called"] = "call"

def inflect_verb(verb, number):

    if number == "sg":
        return pst2sg[verb]

    if number == "pl":
        return pst2pl[verb]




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


def path_to_root(index, parent_indices, parent_types, truncate=None):
    done = False
    path = []
    current_index = index

    while not done:
        parent_index = parent_indices[current_index]
        parent_type = parent_types[current_index]
        path.append(parent_type)
        current_index = parent_index
        if parent_type.upper() == "ROOT":
            done = True

    if truncate is not None:
        path = path[-1*truncate:]

    return "_".join(path)

def all_paths(parent_indices, parent_types, truncate=None):
    
    paths = []

    for index in range(len(parent_indices)):
        path = path_to_root(index, parent_indices, parent_types, truncate=truncate)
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

    print(sentence)
    print(dep_string(sentence))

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






