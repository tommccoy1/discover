


# Helper function for parsing a sequence of letters
def parse_letters_helper(letter_seq, tree_so_far, max_based=False, merge_left=False):
    if len(letter_seq) == 1:
        return tree_so_far + [[[0]]]

    else:
        # We exclude the leftmost value if merging left,
        # or the rightmost if merging right
        if merge_left:
            letter_seq_for_index = letter_seq[1:]
        else:
            letter_seq_for_index = letter_seq[:-1]

        # Find the max/min value
        if max_based:
            max_or_min = max(letter_seq_for_index)
        else:
            max_or_min = min(letter_seq_for_index)

        index_of_max_or_min = letter_seq_for_index.index(max_or_min)
        if merge_left:
            # Add 1 to the index, since we removed the first letter above
            index_of_max_or_min += 1

        start_vec = range(len(letter_seq))
        if merge_left:
            new_vec = list(start_vec[:index_of_max_or_min - 1]) + list([[index_of_max_or_min - 1, index_of_max_or_min]]) + list(start_vec[index_of_max_or_min + 1:])
        else:
            new_vec = list(start_vec[:index_of_max_or_min]) + list([[index_of_max_or_min, index_of_max_or_min + 1]]) + list(start_vec[index_of_max_or_min + 2:])

        return  parse_letters_helper(letter_seq[:index_of_max_or_min] + letter_seq[index_of_max_or_min + 1:], tree_so_far + [new_vec], max_based=max_based, merge_left=merge_left)


# At each step, cluster the alphabetically first letter
# with the letter after it, and replace the pair
# with the second letter. Iterate until there's just
# one letter left.
def parse_letters(letter_seq, max_based=False, merge_left=False):
    tree_so_far = [range(len(letter_seq))]

    if len(letter_seq) == 1:
        return [[[0]]]

    start_seq = parse_letters_helper(letter_seq, tree_so_far, max_based=max_based, merge_left=merge_left)

    new_seq = []
    for elt in start_seq:
        new_elt = []
        for inner_elt in elt:
            if isinstance(inner_elt, int):
                new_elt.append([inner_elt])
            else:
                new_elt.append(inner_elt)
        new_seq.append(new_elt)

    return new_seq


# Given a tree, return the sequence of 
# roles such as LRLL or RRRLRR or R
def tree_to_lr_roles(tree):
    if tree == [[[0]]]: 
        return ["L"]

    current_list = ["L", "R"]
    this_list = tree[:-2][::-1]

    for item in this_list:
        next_list = []
        for index, elt in enumerate(item):
            if len(elt) == 1:
                next_list.append(current_list[index])
            else:
                next_list.append(current_list[index] + "L")
                next_list.append(current_list[index] + "R")
            
        current_list = next_list
                
    return current_list


# Tree position roles: Each filler's role is its
# position in a parse tree defined by the letter-parsing
# algorithm defined above
def create_tree_roles(max_based=False, merge_left=False):
    
    # Given a tree, assign tree roles to it
    def get_tree_roles(tree):

        if tree == [[[0]]]:
            return ["L"]

        current_list = ["L", "R"]
        this_list = tree[:-2][::-1]

        for item in this_list:
            next_list = []
            for index, elt in enumerate(item):
                if len(elt) == 1:
                    next_list.append(current_list[index])
                else:
                    next_list.append(current_list[index] + "L")
                    next_list.append(current_list[index] + "R")

            current_list = next_list

        final_list = []
        for elt in current_list:
            final_list.append(elt)

        return final_list

    # Given a sequence, parse it and assign tree roles
    def tree_roles(seq, batch, index_in_batch):
        # The role wrapper has already converted the
        # indices to their tokens
        tree = parse_letters(seq, max_based=max_based, merge_left=merge_left)

        roles = get_tree_roles(tree)

        return seq, roles

    return tree_roles



