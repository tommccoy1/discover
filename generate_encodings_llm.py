
import os
import json

os.environ['HF_HOME'] = '.transformers/'

from models import *
from role_assignment_functions import *
from token_dictionary import *
from utils import *

import argparse
from discover_argparser import discover_parser


import os
os.environ['HF_HOME'] = '.transformers/'

from transformers import AutoTokenizer, AutoModelForCausalLM, GPT2Tokenizer, GPT2LMHeadModel, Gemma3ForConditionalGeneration, GptOssForCausalLM

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')


####################################################################
# Process arguments
####################################################################

parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", help="directory for saving data", type=str, default="data/")
parser.add_argument("--architecture", help="architecture", type=str, default="llama") 
parser.add_argument("--dataset_prefix", help="prefix for dataset", type=str, default=None)
parser.add_argument("--token_to_encode", help="token to encode", type=str, default=None)
parser.add_argument("--space_before_token", help="put a space before the token to encode", action='store_true')
parser.add_argument("--layers", help="layers to save, separated by commas (no spaces)", type=str, default=None) 
parser.add_argument("--headers", help="input files have headers", action='store_true')
parser.add_argument("--batch_size", help="batch size", type=int, default=32)
parser.add_argument("--files_to_encode", help="suffixes of files to generate LLM encodings for", type=str, default=".test,.train,.valid,.gen_subj,.gen_obj,.gen_both,.gen,.gen1,.gen2,.gen3,.gen4,.gen5,.gen1_valid,.gen2_valid,.gen3_valid,.gen4_valid,.gen5_valid,.gen1_test,.gen2_test,.gen3_test,.gen4_test,.gen5_test")
args = parser.parse_args()


layers = [int(x) for x in args.layers.split(",")]

fo_name_list = []
for layer in layers:
    fo_start = args.data_dir + args.architecture + "_" + str(layer)
    fo_name_list.append([layer, fo_start])




####################################################################
# Create the model
####################################################################

if args.architecture.startswith("gpt-oss"):
    model_name = "openai/" + args.architecture
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = GptOssForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")
elif args.architecture.startswith("gpt"):
    tokenizer = GPT2Tokenizer.from_pretrained(args.architecture)
    model = GPT2LMHeadModel.from_pretrained(args.architecture).to(device)
elif args.architecture.lower().startswith("llama"):
    model_name = "meta-llama/" + args.architecture 
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto").to(device)
elif args.architecture.startswith("gemma"):
    model_name = "google/" + args.architecture
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = Gemma3ForConditionalGeneration.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")
elif args.architecture.lower().startswith("pythia"):
    model_name = "EleutherAI/" + args.architecture
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto").to(device)
elif args.architecture.lower().startswith("qwen"):
    model_name = "Qwen/" + args.architecture
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto").to(device)
elif args.architecture.lower().startswith("olmo"):
    model_name = "allenai/" + args.architecture
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto").to(device)

model.eval()

print(model)

tokenizer.pad_token = tokenizer.eos_token
if args.token_to_encode == "QUOTE":
    token_id = tokenizer('"')["input_ids"][-1]
elif args.space_before_token:
    token_id = tokenizer(" " + args.token_to_encode)["input_ids"][-1]
else:
    token_id = tokenizer(args.token_to_encode)["input_ids"][-1]


####################################################################
# Encode sequences
####################################################################

for file_suffix in args.files_to_encode.split(","):
    filename = args.dataset_prefix + file_suffix
    if filename in os.listdir(args.data_dir):
        fi = open(args.data_dir + filename)

        first = True
        lines = []

        for line in fi:
            if first and args.headers:
                first = False
                header = line.strip()
                continue

            lines.append(line.strip())
            
        fo_list = []
        for layer, fo_start in fo_name_list:
            fo = open(fo_start + "_" + filename + "_encodings", "w")
            if args.headers:
                fo.write(header + "\tencoding\n")
            else:
                fo.write("sentence\ttarget_seq\tencoding\n")
            fo_list.append([layer, fo])

        current_batch = []
        current_lines = []
        for line in lines:
            sentence = line.strip().split("\t")[0].strip()
            current_batch.append(sentence)
            current_lines.append(line)
            if len(current_batch) == args.batch_size:
                encoding_no_padding = tokenizer(current_batch)
                for tokens in encoding_no_padding["input_ids"]:
                    if tokens[-1] != token_id:
                        print(tokens)
                        print(current_batch)
                        print(encoding_no_padding)
                        print(token_id)
                        raise Exception("Input does not end with intended token")

                encoding = tokenizer(current_batch, return_tensors='pt', padding="longest")
                for key in encoding:
                    encoding[key] = encoding[key].to(device)

                with torch.no_grad():
                    llm_outputs = model(**encoding, output_hidden_states=True)

                hidden = llm_outputs.hidden_states
                
                for layer, fo in fo_list:
                    layer_embs = hidden[layer] #[batch, seq_length, hidden_size]
                    for index_sent, (sentence, line) in enumerate(zip(current_batch, current_lines)):
                        index_token = last_in_list(encoding.input_ids[index_sent], token_id)
                        word_emb = layer_embs[index_sent][index_token].tolist()
                        fo.write(line + "\t" + " ".join([str(x) for x in word_emb]) + "\n")
                
                current_batch = []
                current_lines = []


        if len(current_batch) != 0:        
            encoding_no_padding = tokenizer(current_batch)
            for tokens in encoding_no_padding["input_ids"]:
                if tokens[-1] != token_id:
                    print(tokens)
                    print(current_batch)
                    print(encoding_no_padding)
                    print(token_id)
                    raise Exception("Input does not end with intended token")

            encoding = tokenizer(current_batch, return_tensors='pt', padding="longest")
            for key in encoding:
                encoding[key] = encoding[key].to(device)

            with torch.no_grad():
                llm_outputs = model(**encoding, output_hidden_states=True)

            hidden = llm_outputs.hidden_states
            for layer, fo in fo_list:
                layer_embs = hidden[layer] #[batch, seq_length, hidden_size]
                for index_sent, (sentence, line) in enumerate(zip(current_batch, current_lines)):
                    index_token = last_in_list(encoding.input_ids[index_sent], token_id)
                    word_emb = layer_embs[index_sent][index_token].tolist()
                    fo.write(line + "\t" + " ".join([str(x) for x in word_emb]) + "\n")
            current_batch = []
            current_lines = []



    for layer, fo in fo_list:
        fo.close()







