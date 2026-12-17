

from transformers import AutoTokenizer
from role_assignment_functions import create_code_gen_roles, create_arithmetic_roles, create_logic_roles




model_name = "openai/gpt-oss-20b"
tokenizer = AutoTokenizer.from_pretrained(model_name)

#seq2roles = create_code_gen_roles(prefix_length=0, tokenizer=tokenizer, single=False)
#seq2roles = create_arithmetic_roles(tokenizer=tokenizer, prefix_length=0, bidirectional=True)
seq2roles = create_logic_roles(tokenizer=tokenizer, prefix_length=0, bidirectional=True)


#fi = open("code_1/base_sentences/sentences.valid", "r")
#fi = open("arithmetic_3num/base_sentences/sentences.valid", "r")
fi = open("logic_hop1/base_sentences/sentences.valid", "r")
first = True
for line in fi:
    if first:
        first = False
        continue
    else:
        parts = line.strip().split("\t")
        inp = parts[1].replace("\\t", "\t").replace("\\n", "\n")

        tokens = tokenizer([inp], return_tensors="pt")["input_ids"][0].tolist()
        #print(tokens)

        batch = {}
        batch["input_seq"] = [tokens]
        roles = seq2roles(tokens, batch, 0)
        fillers = [tokenizer.batch_decode([int(filler)], skip_special_tokens=False)[0].strip() for filler in tokens]

        print(fillers)
        print(roles)
        print("")



fi.close()

