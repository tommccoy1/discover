
import random
import torch
import math

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')



# Key arguments:
# - stream: If true, only load part of the file at a time.
#           If false, load the whole file from the start.
# - encoding_model: If included, use this model to compute
#                   the encodings to be approximated by DISCOVER
#                   as you go along. Otherwise, use pre-computed encodings.
#                   (not relevant if you're training a target model, rather
#                   than a DISCOVER model)
class DataLoader():

    def __init__(self, filename, batch_size, stream=False, batches_per_buffer=0, shuffle=False, headers=False, role_scheme=None, src_token2idx=None, trg_token2idx=None, filler_token2idx=None, role_token2idx=None, pad_src_left=False, pad_trg_left=False, uniform_src_length=None, uniform_trg_length=None, input_sos=False, encoding_is_seq=False, dataset_size=None, encoding_model=None, no_encode=False, standardization_filename=None):
        
        self.filename = filename
        self.batch_size = batch_size
        self.stream = stream
        self.batches_per_buffer = batches_per_buffer
        self.buffer_size = batches_per_buffer*batch_size

        if not self.stream:
            # So that we read lines until the file ends
            self.buffer_size = math.inf

        self.shuffle = shuffle
        self.headers = headers
        self.role_scheme = role_scheme
        self.src_token2idx = src_token2idx
        self.trg_token2idx = trg_token2idx
        self.filler_token2idx = filler_token2idx
        self.role_token2idx = role_token2idx
        self.pad_src_left = pad_src_left
        self.pad_trg_left = pad_trg_left
        self.uniform_src_length = uniform_src_length
        self.uniform_trg_length = uniform_trg_length
        self.input_sos = input_sos
        self.encoding_is_seq = encoding_is_seq
        self.dataset_size = dataset_size
        self.encoding_model = encoding_model
        self.done_with_file = False

        
        self.no_encode = no_encode

        self.standardize_encodings = False
        self.mean_vector = None
        self.stddev_vector = None

        if standardization_filename is not None:
            self.standardize_encodings = True

            fi = open(standardization_filename, "r")
            for line in fi:
                parts = line.strip().split("\t")
                if parts[0] == "mean":
                    self.mean_vector = torch.tensor([float(x) for x in parts[1].split()]).to(device=device)
                if parts[0] == "stddev":
                    self.stddev_vector = torch.tensor([float(x) for x in parts[1].split()]).to(device=device)

        self.fi = open(self.filename, "r")

        self.index2header = {}
        self.header2index = {}
        if headers:
            header_list = self.fi.readline().strip().split("\t")
            for index, header in enumerate(header_list):
                self.index2header[index] = header
                self.header2index[header] = index

        else:
            self.index2header[0] = "input_seq"
            self.index2header[1] = "target_seq"
            self.index2header[2] = "encoding"

            self.header2index["input_seq"] = 0
            self.header2index["target_seq"] = 1
            self.header2index["encoding"] = 2

        # List of batches that have been loaded
        self.current_batches = []
        
        # Position in the list of batches
        self.pointer = 0

        # Number of examples in the file that
        # have been read
        self.line_in_file = 0

        # If we're streaming, this loads the buffer
        # Else, it loads the whole file
        self.reload_buffer()

        if not self.stream:
            # We're done with the file, so don't 
            # need to keep it open
            self.fi.close()

    # Starting a new epoch
    def reset(self, hard_reset=False):
        
        if self.stream or hard_reset:
            # Need to reopen the file and start
            # from the beginning
            self.fi.close()

            self.fi = open(self.filename, "r")
            self.done_with_file = False
            if self.headers:
                # We have already read the headers in __init__, so 
                # no need to reprocess them
                _ = self.fi.readline()

            self.current_batches = []
            self.reload_buffer()
        
            self.pointer = 0
            self.line_in_file = 0

            if not self.stream:
                self.fi.close()
        else:
            # No need to reopen the file; instead,
            # just shuffle the batches and reset the
            # pointer to 0
            if self.shuffle:
                random.shuffle(self.current_batches)

            self.pointer = 0

    # Load the buffer
    # If we are not streaming, this loads the whole file
    def reload_buffer(self):

        # Batches on the buffer
        self.current_batches = []

        # Current position in current_batches
        self.pointer = 0

        lines_read = 0

        examples = []

        # If we're not streaming, self.buffer_size is infinity, so
        # we keep reading until the file is done
        while lines_read < self.buffer_size:
            line = self.fi.readline()
            lines_read += 1
            self.line_in_file += 1

            # Stop reading new examples because we've hit
            # the desired dataset size
            if self.dataset_size is not None and self.line_in_file > self.dataset_size:
                break

            # We've hit the end of the file
            if line == "":
                break
           
            line_parts = line.strip().split("\t")
            example = {}

            for index, elt in enumerate(line_parts):
                header = self.index2header[index]

                if header == "input_seq":
                    src = elt.split()
                    if self.input_sos:
                        src = ["<SOS>"] + src

                    src = [self.src_token2idx[token] for token in src]
                    example[header] = src
                    example["input_sentence"] = elt

                elif header == "target_seq":
                    trg = elt.split()
                    trg = [self.trg_token2idx[token] for token in trg]
                    example[header] = trg
                    example["target_sentence"] = elt

                elif header == "encoding":
                    encoding = elt.split()

                    if self.encoding_is_seq:
                        encoding = " ".join(encoding)
                        encoding = encoding.split("/")
                        encoding = [[float(x) for x in elt.split()] for elt in encoding]
                    else:
                        encoding = [float(x) for x in encoding]

                    example[header] = encoding

                elif header == "word_index":
                    example[header] = int(elt)

                else:
                    example[header] = elt

            if ("input_seq" not in example or "target_seq" not in example) and "sentence" in example:
                src = example["sentence"].split()
                if self.input_sos:
                    src = ["<SOS>"] + src

                src = [self.src_token2idx[token] for token in src]
                if "input_seq" not in example:
                    example["input_seq"] = src
                if "target_seq" not in example:
                    example["target_seq"] = src

            if self.role_scheme in example:
                fillers_and_roles = example[self.role_scheme]
                fillers, roles = fillers_and_roles.split("/")

                fillers = [self.filler_token2idx[filler] for filler in fillers.split()]
                roles = [self.role_token2idx[role] for role in roles.split()]

                example["fillers"] = fillers
                example["roles"] = roles


            examples.append(example)


        self.current_batches = batchify(examples, self.batch_size, pad_src_left=self.pad_src_left, pad_trg_left=self.pad_trg_left, uniform_src_length=self.uniform_src_length, uniform_trg_length=self.uniform_trg_length, standardize_encodings=self.standardize_encodings, mean_vector=self.mean_vector, stddev_vector=self.stddev_vector)

        if self.shuffle:
            random.shuffle(self.current_batches)

    def __iter__(self):
        return self

    def __next__(self):

        if self.pointer == len(self.current_batches):
            if self.stream:
                self.reload_buffer()
            else:
                # Indicates that we have finished an epoch 
                # inside a non-streaming DataLoader
                raise StopIteration

        # Indicates that we have finished an epoch inside
        # a streaming DataLoader
        if len(self.current_batches) == 0:
            raise StopIteration
        else:
            to_return = self.current_batches[self.pointer]

            # For computing encodings on the fly
            if self.encoding_model is not None and not self.no_encode:
                if self.encoding_is_seq:
                    encoding, _ = self.encoding_model(to_return)
                else:
                    _, encoding = self.encoding_model(to_return)

                to_return["encoding"] = encoding.detach()

            self.pointer += 1

            return to_return



# batch_size, combined with batches_per_buffer, determines how many sentences
#    encoded by the target LLM are stored in memory at a time (it will be
#    batch_size*batches_per_buffer)
# discover_batch_size says how many hidden states are passed through the TPR
#    approximator at a time. 
# When training a DISCOVER model, you can omit discover_batch_size and just vary
# batch_size and batches_per_buffer. When evaluating swapping accuracy, then 
# batch_size and batches_per_buffer should be 1 (to avoid padding issues that 
# arise when packing multiple sentences into a batch), but discover_batch_size should
# be large (so that all hidden states from this single sentence get passed through 
# DISCOVER at the same time)
class EnsembleDataLoader():

    def __init__(self, filename, batch_size, stream=False, batches_per_buffer=0, shuffle=False, headers=False, role_scheme=None, src_token2idx=None, trg_token2idx=None, filler_token2idx=None, role_token2idx=None, encoding_model=None, no_encode=False, tokenizer=None, discover_batch_size=None, add_space=False, prefix_length=0, suffix_length=None):

        self.filename = filename
        self.batch_size = batch_size
        if discover_batch_size is None:
            self.discover_batch_size = self.batch_size
        else:
            self.discover_batch_size = discover_batch_size
        self.stream = stream
        self.batches_per_buffer = batches_per_buffer
        self.buffer_size = batches_per_buffer*batch_size

        if not self.stream:
            # So that we read lines until the file ends
            self.buffer_size = math.inf

        self.shuffle = shuffle
        self.headers = headers
        self.role_scheme = role_scheme
        self.src_token2idx = src_token2idx
        self.trg_token2idx = trg_token2idx
        self.filler_token2idx = filler_token2idx
        self.role_token2idx = role_token2idx
        self.encoding_model = encoding_model
        self.no_encode = no_encode
        self.tokenizer = tokenizer
        self.done_with_file = False
        self.add_space = add_space
        self.prefix_length = prefix_length
        self.suffix_length = suffix_length


        self.length = None
        self.fi = open(self.filename, "r")

        self.index2header = {}
        self.header2index = {}
        if headers:
            header_list = self.fi.readline().strip().split("\t")
            for index, header in enumerate(header_list):
                self.index2header[index] = header
                self.header2index[header] = index

        else:
            self.index2header[0] = "input_seq"
            self.index2header[1] = "target_seq"
            self.index2header[2] = "encoding"

            self.header2index["input_seq"] = 0
            self.header2index["target_seq"] = 1
            self.header2index["encoding"] = 2

        # List of batches that have been loaded
        self.current_batches = []

        # Position in the list of batches
        self.pointer = 0

        # Number of examples in the file that
        # have been read
        self.line_in_file = 0

        # If we're streaming, this loads the buffer
        # Else, it loads the whole file
        self.reload_buffer()

        if not self.stream:
            # We're done with the file, so don't
            # need to keep it open
            self.fi.close()

        # If populated, these give statistics for z-scoring vectors
        self.mean_vector_list = None
        self.stddev_vector_list = None


    # Starting a new epoch
    def reset(self, hard_reset=False):

        if self.stream or hard_reset:
            # Need to reopen the file and start
            # from the beginning
            self.fi.close()

            self.fi = open(self.filename, "r")
            self.done_with_file = False
            if self.headers:
                # We have already read the headers in __init__, so 
                # no need to reprocess them
                _ = self.fi.readline()

            self.current_batches = []
            self.reload_buffer()

            self.pointer = 0
            self.line_in_file = 0

            if not self.stream:
                self.fi.close()
        else:
            # No need to reopen the file; instead,
            # just shuffle the batches and reset the
            # pointer to 0
            if self.shuffle:
                random.shuffle(self.current_batches)

            self.pointer = 0


    # Load the buffer
    # If we are not streaming, this loads the whole file
    def reload_buffer(self):

        # Batches on the buffer
        del self.current_batches
        self.current_batches = []

        # Current position in current_batches
        self.pointer = 0

        lines_read = 0

        sentences = []

        # If we're not streaming, self.buffer_size is infinity, so
        # we keep reading until the file is done
        while lines_read < self.buffer_size:
            line = self.fi.readline().replace("NEWLINE", "\n")
            lines_read += 1
            self.line_in_file += 1

            # We've hit the end of the file
            if line == "":
                break

            parts = line.strip().split("\t")
            parts = [x.replace("\\t", "\t").replace("\\n", "\n") for x in parts]
            if self.add_space:
                parts[0] = parts[0] + " "
            sentences.append(parts)


        if len(sentences) != 0:

            if self.no_encode:
                encoding = self.tokenizer([x[0] for x in sentences], return_tensors="pt", padding="longest")
                all_layer_examples = discover_batch_from_encoding(encoding, sentences, self.index2header, prefix_length=self.prefix_length, suffix_length=self.suffix_length)

            else:
                encoding, hidden, _ = get_hiddens(self.encoding_model, self.tokenizer, [x[0] for x in sentences])
                all_layer_examples = discover_batch_from_hiddens(encoding, hidden, sentences, self.index2header, prefix_length=self.prefix_length, suffix_length=self.suffix_length)

            batched_all_layer_examples = []

            for layer_examples in all_layer_examples:
                batched_layer_examples = batchify(layer_examples, self.discover_batch_size)
                if self.shuffle:
                    random.shuffle(batched_layer_examples)
                batched_all_layer_examples.append(batched_layer_examples)


            # Rearrange: it starts as a list of size [n_layers, n_batches_per_layer];
            # we want [n_batches_per_layer, n_layers]
            rearranged_batches = []
            for batch_index in range(len(batched_all_layer_examples[0])):
                new_batch = [batched_all_layer_examples[i][batch_index] for i in range(len(batched_all_layer_examples))]
                rearranged_batches.append(new_batch)


            self.current_batches = rearranged_batches
        else:
            self.current_batches = []


    def __iter__(self):
        return self

    def __next__(self):

        if self.pointer == len(self.current_batches):
            if self.stream:
                self.reload_buffer()
            else:
                # Indicates that we have finished an epoch 
                # inside a non-streaming DataLoader
                raise StopIteration

        # Indicates that we have finished an epoch inside
        # a streaming DataLoader
        if len(self.current_batches) == 0:
            raise StopIteration
        else:
            to_return = self.current_batches[self.pointer]
            self.pointer += 1

            return to_return




def get_hiddens(model, tokenizer, sentence_list):

    encoding = tokenizer(sentence_list, return_tensors="pt", padding="longest")

    for key in encoding:
        encoding[key] = encoding[key].to(device)
    outputs = model(**encoding, output_hidden_states=True)
    hidden = outputs.hidden_states
    true_past_key_values = outputs.past_key_values
  
    # encoding: dict with the following keys:
    #  - input_ids: shape [batch_size, max_seq_len]
    #  - attention_mask: shape [batch_size, max_seq_len]
    # hidden: tuple of length n_layers+1
    #  - Each element of the tuple has shape [batch_size, max_seq_len, hidden_size]
    # true_past_key_values: DynamicCache of length n_layers 
    #  - Each element is a tuple of shape 2 (the keys and the values)
    #  - Each element of that 2-tuple is of shape [batch_size, num_key_value_heads, max_seq_len, d_out_kv // num_key_value_heads]
    return encoding, hidden, true_past_key_values


# There are two ways of selecting the tokens we train on: Either specify a prefix length and take all tokens
# after the end of that prefix, or specify a suffix length and take only the tokens in that suffix
def discover_batch_from_hiddens(encoding, hidden, all_fields, index2header, prefix_length=0, suffix_length=None):

    # encoding: dict with the following keys:
    #  - input_ids: shape [batch_size, max_seq_len]
    #  - attention_mask: shape [batch_size, max_seq_len]
    # hidden: tuple of length n_layers+1
    #  - Each element of the tuple has shape [batch_size, max_seq_len, hidden_size]
    # all_fields: a list of lists. Each list has k elements, where k is the
    #    number of headers in index2header. The indices in that list correspond
    #    to the indices in index2header

    input_ids = encoding["input_ids"]
    attention_mask = encoding["attention_mask"]

    batch_size, max_seq_len = input_ids.shape

    all_layer_examples = []


    for layer in hidden:

        layer_example_list = []

        if suffix_length is not None:

            # We only consider tokens in the suffix
            for batch_position in range(batch_size):

                # Figure out how many padding tokens there are
                # Padding tokens always have an id of 0
                n_padding = 0
                rev_attn_mask = list(attention_mask[batch_position])[::-1]
                for elt in rev_attn_mask:
                    if elt == 0:
                        n_padding += 1
                    else:
                        break


                for seq_position in list(range(suffix_length))[::-1]:
                    position = -1 * (seq_position + 1 + n_padding)

                    # Ignore padding tokens, which get 0 in the attention_mask
                    if attention_mask[batch_position][position] != 0:

                        # We get the hidden state at this position
                        hidden_state = layer[batch_position][position]

                        # The fillers are all tokens up to and including the current one
                        # (since we only consider autoregressive LLMs, these are all the
                        # tokens that could be factored into the current one)
                        if position + 1 == 0:
                            fillers = input_ids[batch_position]
                        else:
                            fillers = input_ids[batch_position][:position+1]

                        example = {}
                        example["input_seq"] = fillers.tolist()
                        example["encoding"] = hidden_state.tolist()
                        for header_index in index2header:
                            # header_index=0 is assumed to be the complete prompt, and we
                            # use "input_seq" above in its place
                            if header_index != 0:
                                header = index2header[header_index]
                                value = all_fields[batch_position][header_index]
                                example[header] = value

                        layer_example_list.append(example)


        else:
            # We ignore the tokens that are part of the prefix
            for batch_position in range(batch_size):

                for seq_position in range(max_seq_len-prefix_length):

                    # Ignore padding tokens, which get 0 in the attention_mask
                    if attention_mask[batch_position][prefix_length+seq_position] != 0:

                        # We get the hidden state at this position
                        hidden_state = layer[batch_position][prefix_length+seq_position]

                        # The fillers are all tokens up to and including the current one
                        # (since we only consider autoregressive LLMs, these are all the 
                        # tokens that could be factored into the current one)
                        fillers = input_ids[batch_position][:prefix_length+seq_position+1]

                        example = {}
                        example["input_seq"] = fillers.tolist()
                        example["encoding"] = hidden_state.tolist()
                        for header_index in index2header:
                            # header_index=0 is assumed to be the complete prompt, and we
                            # use "input_seq" above in its place
                            if header_index != 0:
                                header = index2header[header_index]
                                value = all_fields[batch_position][header_index]
                                example[header] = value

                        layer_example_list.append(example)

        all_layer_examples.append(layer_example_list)

    return all_layer_examples





def discover_batch_from_encoding(encoding, all_fields, index2header, prefix_length=0, suffix_length=None):

    # encoding: dict with the following keys:
    #  - input_ids: shape [batch_size, max_seq_len]
    #  - attention_mask: shape [batch_size, max_seq_len]
    # all_fields: a list of lists. Each list has k elements, where k is the
    #    number of headers in index2header. The indices in that list correspond
    #    to the indices in index2header

    input_ids = encoding["input_ids"]
    attention_mask = encoding["attention_mask"]

    batch_size, max_seq_len = input_ids.shape

    all_layer_examples = []

    for layer in [0]:

        layer_example_list = []

        if suffix_length is not None:
            for batch_position in range(batch_size):
                n_padding = 0
                rev_attn_mask = list(attention_mask[batch_position])[::-1]
                for elt in rev_attn_mask:
                    if elt == 0:
                        n_padding += 1
                    else:
                        break

                for seq_position in list(range(suffix_length))[::-1]:

                    position = -1 * (seq_position + 1 + n_padding)
                    # Ignore padding tokens, which get 0 in the attention_mask
                    if attention_mask[batch_position][position] != 0:
                        if position + 1 == 0:
                            fillers = input_ids[batch_position]
                        else:
                            fillers = input_ids[batch_position][:position+1]

                        example = {}
                        example["input_seq"] = fillers.tolist()
                        for header_index in index2header:
                            if header_index != 0:
                                header = index2header[header_index]
                                value = all_fields[batch_position][header_index]
                                example[header] = value

                        layer_example_list.append(example)
        else:
            for batch_position in range(batch_size):
                for seq_position in range(max_seq_len-prefix_length):

                    # Ignore padding tokens, which get 0 in the attention_mask
                    if attention_mask[batch_position][prefix_length+seq_position] != 0:
                        fillers = input_ids[batch_position][:prefix_length+seq_position+1]

                        example = {}
                        example["input_seq"] = fillers.tolist()
                        for header_index in index2header:
                            if header_index != 0:
                                header = index2header[header_index]
                                value = all_fields[batch_position][header_index]
                                example[header] = value

                        layer_example_list.append(example)

        all_layer_examples.append(layer_example_list)

    return all_layer_examples






# Convert a dataset into batches
def batchify(dataset, batch_size, pad_src_left=False, pad_trg_left=False, uniform_src_length=None, uniform_trg_length=None, standardize_encodings=False, mean_vector=None, stddev_vector=None):
    batched = []

    if len(dataset) == 0:
        return batched

    key_for_counting = "input_seq"
    if "input_seq" not in dataset[0]:
        key_for_counting = "sentence"

    this_batch = {}
    for key in dataset[0]:
        this_batch[key] = []

    for pair in dataset:
        for key in pair:
            if isinstance(pair[key], int):
                this_batch[key].append(pair[key])
            else:
                this_batch[key].append(pair[key][:])
            
        if len(this_batch[key_for_counting]) == batch_size:
            padded_batch = pad_batch(this_batch, pad_src_left=pad_src_left, pad_trg_left=pad_trg_left, uniform_src_length=uniform_src_length, uniform_trg_length=uniform_trg_length) 
            if standardize_encodings:
                padded_batch["encoding"] = (padded_batch["encoding"] - mean_vector) / stddev_vector

            batched.append(padded_batch)


            this_batch = {}
            for key in dataset[0]:
                this_batch[key] = []

    if len(this_batch[key_for_counting]) > 0:
        padded_batch = pad_batch(this_batch, pad_src_left=pad_src_left, pad_trg_left=pad_trg_left, uniform_src_length=uniform_src_length, uniform_trg_length=uniform_trg_length)
        if standardize_encodings:
            padded_batch["encoding"] = (padded_batch["encoding"] - mean_vector) / stddev_vector

        batched.append(padded_batch)

    return batched



# Add padding to input and target sequences to make
# all lengths uniform within a batch
# Also pad the filler and role sequences, if relevant
def pad_batch(batch, pad_src_left=False, pad_trg_left=False, uniform_src_length=None, uniform_trg_length=None):
    new_batch = {}
    
    if "input_seq" in batch:
        src = batch["input_seq"]
        batch_size = len(src)

        src_lengths = [len(seq) for seq in src]
        if uniform_src_length is None:
            src_length = max(src_lengths)
        else:
            src_length = uniform_src_length


        new_src = [[0]*src_length for seq in src]
        for index, seq in enumerate(src):
            if pad_src_left:
                new_src[index][-1*src_lengths[index]:] = seq
            else:
                new_src[index][:src_lengths[index]] = seq

        new_batch["input_seq"] = new_src
        new_batch["input_lengths"] = src_lengths


    if "target_seq" in batch:
        trg = batch["target_seq"]
        batch_size = len(trg)

        trg_lengths = [len(seq) for seq in trg]
        if uniform_trg_length is None:
            trg_length = max(trg_lengths)
        else:
            trg_length = uniform_trg_length

        new_trg = [[0]*trg_length for seq in trg]
        for index, seq in enumerate(trg):
            if pad_trg_left:
                new_trg[index][-1*trg_lengths[index]:] = seq
            else:
                new_trg[index][:trg_lengths[index]] = seq
   
        new_batch["target_seq"] = new_trg
        new_batch["target_lengths"] = trg_lengths

    if "encoding" in batch:
        if isinstance(batch["encoding"][0][0], float):
            # Encoding is a single vector
            new_batch["encoding"] = torch.FloatTensor(batch["encoding"]).unsqueeze(0).to(device=device)
        else:
            # Encoding is a list of vectors
            new_encoding = []
            for elt in batch["encoding"]:
                while len(elt) < src_length:
                    zeroes = [0]*len(batch["encoding"][0][0])
                    elt.append(zeroes) 
                new_encoding.append(elt)
            new_batch["encoding"] = torch.FloatTensor(new_encoding).transpose(0,1).to(device=device)

    if "fillers" in batch:
        filler_lengths = [len(seq) for seq in batch["fillers"]]
        filler_length = max(filler_lengths)

        new_fillers = [[0]*filler_length for seq in batch["fillers"]]
        for index, seq in enumerate(batch["fillers"]):
            new_fillers[index][:filler_lengths[index]] = seq

        new_batch["fillers"] = new_fillers


    if "roles" in batch:
        role_lengths = [len(seq) for seq in batch["roles"]]
        role_length = max(role_lengths)

        new_roles = [[0]*role_length for seq in batch["roles"]]
        for index, seq in enumerate(batch["roles"]):
            new_roles[index][:role_lengths[index]] = seq

        new_batch["roles"] = new_roles

    for key in batch:
        if key not in new_batch:
            new_batch[key] = batch[key][:]

    return new_batch



# Return the number of parameters
# in a PyTorch model
def count_params(model):
    total_params = sum(p.numel() for p in model.parameters())

    return total_params





# Get the index of the last occurrence
# of target_elt in lst
def last_in_list(lst, target_elt):
    
    index_elt = None
    for index, elt in enumerate(lst):
        if elt == target_elt:
            index_elt = index
            
    return index_elt




def compute_standardization(train_set, n_layers=None):

    # Compute mean
    sum_vector_list = [None for _ in range(n_layers)]
    count_batches = 0

    for batch_list in train_set:
        if count_batches > 1000:
            break

        hiddens = [batch["encoding"].squeeze(0) for batch in batch_list]
        for layer_index, batch in enumerate(hiddens):
            for hidden_index, hidden in enumerate(batch):

                if sum_vector_list[layer_index] is None:
                    sum_vector_list[layer_index] = hidden
                else:
                    sum_vector_list[layer_index] = sum_vector_list[layer_index] + hidden

                if layer_index == 0:
                    count_batches += 1

    mean_vector_list = [sum_vector/count_batches for sum_vector in sum_vector_list]


    # Compute standard deviation
    sum_squared_diffs_list = [None for _ in range(n_layers)]
    count_batches = 0

    train_set.reset()
    for batch_list in train_set:
        if count_batches > 1000:
            break

        hiddens = [batch["encoding"].squeeze(0) for batch in batch_list]

        for layer_index, batch in enumerate(hiddens):

            for hidden_index, hidden in enumerate(batch):

                squared_diff = torch.pow(hidden - mean_vector_list[layer_index], 2)

                if sum_squared_diffs_list[layer_index] is None:
                    sum_squared_diffs_list[layer_index] = squared_diff
                else:
                    sum_squared_diffs_list[layer_index] = sum_squared_diffs_list[layer_index] + squared_diff

                if layer_index == 0:
                    count_batches += 1

    # Add a small constant to avoid dividing by zero
    stddev_vector_list = [torch.pow(sum_squared_diffs/count_batches, 0.5) + 1e-10 for sum_squared_diffs in sum_squared_diffs_list]

    mean_vector_list = [torch.nn.Parameter(mean_vector.to(device)) for mean_vector in mean_vector_list]
    stddev_vector_list = [torch.nn.Parameter(stddev_vector.to(device)) for stddev_vector in stddev_vector_list]

    for mean_vector in mean_vector_list:
        mean_vector.requires_grad = False
    for stddev_vector in stddev_vector_list:
        stddev_vector.requires_grad = False


    return mean_vector_list, stddev_vector_list























