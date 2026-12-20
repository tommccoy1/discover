
# DISCOVER

DISsecting COmpositionality in VEctor Representations



## Requirements
0. Create a python venv to run code in:
```
python -m venv .venv
```

1. Activate the venv
```
source .venv/bin/activate
```

2. Install requirements. We used Python 3.10.8, Pytorch version 2.11.0+cu128, Numpy version 2.2.6, Hugging Face Transformers version 5.9.0, and Accelerate version 1.13.0. On a standard Macbook laptop, we found the installation process to take 25 minutes.
```
pip install -U pip setuptools wheel
pip install torch
pip install numpy

pip install transformers
pip install accelerate
```


## Quickstart

In this quickstart, we first train a simple sequence-to-sequence model (specifically, a GRU) to reverse sequences of letters. We then analyze it using the DISCOVER method; specifically, we approximate its representations using an interpretable structure in which the input is encoded using bidirectional positions, and we test how well this approximation can reconstruct the behavior of the original model. This quickstart took about 10 minutes on a standard Macbook laptop.

0. Set up directory (make sure you have first installed the Requirements described above)
```
mkdir quickstart
cd quickstart
mkdir data
mkdir logs
mkdir weights
cp ../letter_sequence/dataset_generation.py .
```

1. Generate data. You should see the data inside `data/`
```
python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --max_seq_length 6 --min_seq_length 1 --prefix reverse --task reverse --random_seed 12345 --data_dir data/
```

2. Train the target model. You should see metrics printing out as it trains. The weights will be saved in `quickstart/weights`. The final accuracy should be 1.0 (or close to it).
```
cd ..
python train_seq2seq.py --architecture GRU --hidden_size 64 --emb_size 10 --patience 5 --learning_rate_decay_patience 5 --batch_size 32 --eval_every 300 --dropout 0.1 --dataset_prefix reverse --headers --model_name gru_reverse --data_dir quickstart/data/ --weight_dir quickstart/weights/ --log_dir quickstart/logs/
```

3. Approximate the target model's weights with a TPR. It should get a high accuracy and agreement (printed at the very end), with values that are 1.0 (or close to it). This is the result of approximating the target model with bidirectional roles; you can also try left-to-right or right-to-left roles by changing the argument `--discover_role_scheme` from `bi` to `ltr` (for left-to-right) or `rtl` (for right-to-left), and also similarly changing the `bi` inside `--model_name`; you should find that left-to-right works poorly while right-to-left is almost as good as bidirectional.
```
python decompose.py --json_args quickstart/logs/gru_reverse_0.training_args.json --discover_hidden_size 64 --discover_emb_size 20 --discover_role_emb_size 20 --discover_role_scheme bi --discover_has_linear_layer --eval_every 300 --batch_size 32 --model_name tpe_bi_reverse --decoder_model_name gru_reverse_0 --task_type encoding --encode_on_the_fly --eval_swapping
```

## Letter sequence experiments


### Basic DISCOVER

1. Generate data
```
cd letter_sequence/
source dataset_creation.sh
```

2. Train models
```
python train_target_models_scriptwriter.py 
cd ..

# Run this 10 times to get 10 reruns of each
source letter_sequence/train_target_models.sh

# Collect the results; they will be in logs/aggregated_target_model_acc.txt
cd letter_sequence/
python aggregate_target_model_accs.py
cd ..
```

3. Run DISCOVER. The outputs of aggregate_tpe_accs.py provide the data needed to reproduce Figure 3.2 of the paper.
```
cd letter_sequence/
python decompose_scriptwriter.py
cd ..
source letter_sequence/decompose.sh

# Collect the results; they will be in logs/aggregated_tpe_accs.txt 
cd letter_sequence/
python aggregate_tpe_accs.py 
cd ..
```


### DISCOVER with OOD generalization


1. Generate data
```
cd letter_sequence/
source dataset_creation_ood.sh
```

2. Do hyperparameter search for the weight for the L1 loss term
```
python decompose_scriptwriter_ood_hypsearch.py
cd ..
source letter_sequence/decompose_ood_hypsearch.sh 
cd letter_sequence/
python aggregate_tpe_accs_ood_hypsearch.py
```

3. Run DISCOVER
```
python decompose_scriptwriter_ood.py 
cd ..
source letter_sequence/decompose_ood.sh

# Collect the results; they will be in logs/aggregated_tpe_accs_ood.txt
cd letter_sequence/
python aggregate_tpe_accs_ood.py
```


### Constituent surgery / causal interventions

1. Generate interventions
```
cd letter_sequence/
source intervention_generation.sh 
```

2. Run the interventions
```
python intervention_scriptwriter.py 
cd ..
source letter_sequence/interventions.sh
```

3. Aggregate the results; they will be in logs/aggregated_intervention_acc.txt
```
cd letter_sequence/
python aggregate_interventions.py
```


### Analogies

1. Generate analogies
```
cd letter_sequence/
source analogy_generation.sh
```

2. Run the analogies
```
python analogy_scriptwriter.py
cd ..
source letter_sequence/analogies.sh
```

3. Aggregate the results; they will be in logs/aggregated_analogy_acc.txt
```
cd letter_sequence/
python aggregate_analogies.py
```


### Whitebox models


1. Train models
```
# Run this 10 times to get 10 reruns of each
source letter_sequence/train_target_models_whitebox.sh

# Collect the results; they will be in logs/aggregated_target_model_acc_whitebox.txt
cd letter_sequence/
python aggregate_target_model_accs_whitebox.py
cd ..
```


2. Do hyperparameter search for the weight for the L1 loss term
```
python decompose_scriptwriter_ood_hypsearch_whitebox.py
cd ..
source letter_sequence/decompose_ood_hypsearch_whitebox.sh
cd letter_sequence/
python aggregate_tpe_accs_ood_hypsearch_whitebox.py
```

2. Run DISCOVER
```
python decompose_scriptwriter_ood_whitebox.py
cd ..
source letter_sequence/decompose_ood_whitebox.sh

# Collect the results; they will be in logs/aggregated_tpe_accs_ood_whitebox.txt
cd letter_sequence/
python aggregate_tpe_accs_ood_whitebox.py
```


### Target models with OOD generalization

1. Train target models
```
cd letter_sequence/
python train_target_models_ood_scriptwriter.py
cd ..

# Run 10 times each, to train 10 seeds
source letter_sequence/train_target_models_ood.sh 
```

2. Decompose
```
cd letter_sequence/
python decompose_scriptwriter_oodood.py 
python decompose_scriptwriter_oodnotood.py 

cd ..
source letter_sequence/decompose_oodood.sh
source letter_sequence/decompose_oodnotood.sh
```







## Period encoding experiments

### SVO sentences

1. Generate the sentences:
```
cd svo
python svo_sentence_generator.py
```

2. Encode the sentences
```
python encoding_scriptwriter.py
cd ..
source svo/encodings.sh
```

3. Compute means and standard deviations for z-scoring
```
cd svo
python standardization_scriptwriter.py
cd ..
source svo/standardization.sh
```

4. Train decoder
```
cd svo
python decoder_scriptwriter.py
cd ..

# Run 5 times to get 5 seeds
source svo/hidden_decoder.sh
cd svo

# Results will be in logs/aggregated_hidden_decoder_accs.txt 
python aggregate_decoder_acc.py 
```

5. Run DISCOVER. The results of aggregate_tpe_results.py will give the data needed to reproduce Figure 4.1 (middle).
```
cd svo/
python decompose_scriptwriter.py 
cd ..
source svo/decompose_llms.sh
cd svo

# Results will be in:
#   logs/aggregated_tpe_acc.txt
#   logs/aggregated_tpe_agr.txt
#   logs/aggregated_tpe_r2.txt
python aggregate_tpe_results.py 
```


### Lists

1. Generate the lists
```
cd list_3_5
python list_generator.py
```

2. Encode the lists
```
python encoding_scriptwriter.py
cd ..
source list_3_5/encodings.sh
```

3. Compute means and standard deviations for z-scoring
```
cd list_3_5
python standardization_scriptwriter.py
cd ..
source list_3_5/standardization.sh
```

4. Train decoder
```
cd list_3_5
python decoder_scriptwriter.py
cd ..

# Run 5 times to get 5 seeds
source list_3_5/hidden_decoder.sh


# Results will be in logs/aggregated_hidden_decoder_accs.txt 
python aggregate_decoder_acc.py 
```


5. Run DISCOVER. The results of aggregate_tpe_results.py will give the data needed to reproduce Figure 4.1 (top).
```
cd list_3_5/
python decompose_scriptwriter.py 
cd ..
source list_3_5/decompose_llms.sh
cd list_3_5/

# Results will be in:
#   logs/aggregated_tpe_acc.txt
#   logs/aggregated_tpe_agr.txt
#   logs/aggregated_tpe_r2.txt
python aggregate_tpe_results.py
```



### Complex sentences

1. Generate the sentences:
```
cd complex
python sentence_generator.py
```

2. Encode the sentences
```
python encoding_scriptwriter.py
cd ..
source complex/encodings.sh
```


3. Compute means and standard deviations for z-scoring
```
cd complex
python standardization_scriptwriter.py
cd ..
source complex/standardization.sh
```

4. Train decoder
```
cd complex
python decoder_scriptwriter.py
cd ..

# Run 5 times to get 5 seeds
source complex/hidden_decoder.sh


# Results will be in logs/aggregated_hidden_decoder_accs.txt 
python aggregate_decoder_acc.py 
```


5. Run DISCOVER. The results of aggregate_tpe_results.py will give the data needed to reproduce Figure 4.1 (bottom).
```
cd complex/
python decompose_scriptwriter.py
cd ..
source complex/decompose_llms.sh
cd complex/

# Results will be in:
#   logs/aggregated_tpe_acc.txt
#   logs/aggregated_tpe_agr.txt
#   logs/aggregated_tpe_r2.txt
python aggregate_tpe_results.py
```







### Complex sentences: Syntactic

1. Generate the sentences:
```
cd complex
python extract_syntactic_datasets.py
python extract_syntactic_encodings.py 

```

2. Train decoder
```
cd complex
python decoder_scriptwriter_syntactic.py
cd ..

# Run 5 times to get 5 seeds
source complex/hidden_decoder_syntactic.sh


# Results will be in logs/aggregated_hidden_decoder_accs.txt 
python aggregate_decoder_syntactic_acc.py 
```


5. Run DISCOVER
```
cd complex/
python decompose_scriptwriter_syntactic.py
cd ..
source complex/decompose_llms_syntactic.sh
cd complex/

# Results will be in:
#   logs/aggregated_tpe_dep_acc.txt
#   logs/aggregated_tpe_dep_agr.txt
#   logs/aggregated_tpe_dep_r2.txt
#   logs/aggregated_tpe_const_acc.txt
#   logs/aggregated_tpe_const_agr.txt
#   logs/aggregated_tpe_const_r2.txt
python aggregate_tpe_results_syntactic.py
```











### OOD: Lists

1. Generate the sentences
```
cd list_5_5
python list_generator.py
python list_generator_ood.py 
```

2. Encode the sentences
```
python encoding_scriptwriter.py 
python encoding_scriptwriter_ood_split.py
cd ..
source list_5_5/encodings.sh
source list_5_5/encodings_ood_split.sh
```

3. Compute means and standard deviations for z-scoring
```
cd list_5_5
python standardization_scriptwriter.py
python standardization_scriptwriter_ood_split.py
cd ..
source list_5_5/standardization.sh
source list_5_5/standardization_ood_split.sh
```

4. Train decoder
```
cd list_5_5/
python decoder_scriptwriter.py
cd ..

# Run 5 times to get 5 seeds
source list_5_5/hidden_decoder.sh

# Results will be in logs/aggregated_hidden_decoder_accs.txt 
python aggregate_decoder_acc.py
```

5. Run a hyperparameter search for the L21 lambda hyperparameter
```
cd list_5_5
python decompose_scriptwriter_l21.py
cd ..
source list_5_5/decompose_llms_l21_hypsearch.sh
```


5. Run DISCOVER
```
cd list_5_5/
python decompose_scriptwriter_ood.py
cd ..
source list_5_5/decompose_llms_ood.sh
cd list_5_5/

# Results will be in:
#   logs/aggregated_tpe_acc.txt
#   logs/aggregated_tpe_agr.txt
#   logs/aggregated_tpe_r2.txt
python aggregate_tpe_results_ood.py
```





### OOD: Sentences

1. Generate the sentences
```
cd conj
python sentence_generator.py 
python sentence_generator_ood_sameverb.py  
```

2. Encode the sentences
```
python encoding_scriptwriter.py 
python encoding_scriptwriter_oodsameverb.py 
cd ..
source conj/encodings.sh
source conj/encodings_ood_sameverb.sh
```


3. Compute means and standard deviations for z-scoring
```
cd conj
python standardization_scriptwriter.py
python standardization_scriptwriter_oodsameverb.py
cd ..
source conj/standardization.sh
source conj/standardization_oodsameverb.sh
```

4. Train decoder
```
cd conj/
python decoder_scriptwriter.py
cd ..

# Run 5 times to get 5 seeds
source conj/hidden_decoder.sh
```


5. Run DISCOVER
```
cd conj/
python decompose_scriptwriter_ood.py
cd ..
source conj/decompose_llms_ood_sameverb.sh
cd conj/

# Results will be in:
#   logs/aggregated_tpe_acc.txt
#   logs/aggregated_tpe_agr.txt
#   logs/aggregated_tpe_r2.txt
python aggregate_tpe_results_ood.py
```



### Analogies: Lists

1. Generate the analogies
```
cd list_5_5
python analogy_generator.py
```

2. Encode the analogy sentences
```
python get_analogy_sentences.py
python encoding_scriptwriter_analogies.py

cd ..
source list_5_5/encodings_analogies.sh
```

3. Run analogies
```
cd list_5_5
python analogy_scriptwriter.py
cd ..
source list_5_5/analogies.sh
cd list_5_5

# Results will be in logs/aggregated_analogy_acc.txt 
python aggregate_analogy_acc.py
```


### Analogies: Sentences

1. Generate the analogies
```
cd conj
python analogy_generator.py
```

2. Encode the analogy sentences
```
python get_analogy_sentences.py
python encoding_scriptwriter_analogies.py 
cd ../
source conj/encodings_analogies.sh 
```

3. Run analogies
```
cd conj
python analogy_scriptwriter.py
cd ..
source conj/analogies.sh
cd conj

# Results will be in logs/aggregated_analogy_acc.txt 
python aggregate_analogy_acc.py 
```



### Interventions: Lists

1. Generate the intervention data
```
cd list_5_5
python intervention_generator.py
```

2. Encode the intervention sentences
```
python get_intervention_sentences.py
python encoding_scriptwriter_interventions.py
source encodings_interventions.sh
```

3. Run DISCOVER
```
cd list_5_5/
python decompose_scriptwriter.py
cd ..
source list_5_5/decompose_llms.sh
cd list_5_5/

# Results will be in:
#   logs/aggregated_tpe_acc.txt
#   logs/aggregated_tpe_agr.txt
#   logs/aggregated_tpe_r2.txt
python aggregate_tpe_results.py
```

4. Run interventions
```
python intervention_scriptwriter.py
cd ../
source list_5_5/interventions.sh
cd list_5_5

# Results will be in logs/aggregated_intervention_acc.txt 
python aggregate_intervention_acc.py 
```



### Interventions: Sentences

1. Generate the intervention data
```
cd conj
python intervention_generator.py
```

2. Encode the intervention sentences
```
python get_intervention_sentences.py 
python encoding_scriptwriter_interventions.py 
source conj/encodings_interventions.sh
```


3. Run DISCOVER
```
cd conj/
python decompose_scriptwriter.py
cd ..
source conj/decompose_llms.sh
cd conj/

# Results will be in:
#   logs/aggregated_tpe_acc.txt
#   logs/aggregated_tpe_agr.txt
#   logs/aggregated_tpe_r2.txt
python aggregate_tpe_results.py
```


4. Run interventions
```
python intervention_scriptwriter.py
cd ../
source conj/interventions.sh
cd conj

# Results will be in logs/aggregated_intervention_acc.txt 
python aggregate_intervention_acc.py
```





## LLM experiments

### Arithmetic

1. Generate dataset
```
cd arithmetic_3
python dataset_generation.py
python add_instructions.py
cd ../
```

2. Decompose LLM (run 5 times to get 5 seeds)
```
source arithmetic_3/decompose.sh
```

3. Generate OOD dataset
```
cd arithmetic_3/
python dataset_generation_ood.py
python add_instructions_ood.py
cd ../
```

4. Do a hyperparameter search over the regularizaton lambda (run each just once; this has two scripts because we ran a follow-up to further narrow down the optimal hyperparameter after seeing the initial results) 
```
source arithmetic_3/decompose_ood_search.sh
source arithmetic_3/decompose_ood_search_second.sh 
```

5. Decompose LLM on OOD examples (run 5 times to get 5 seeds; note that this script builds in the result of our hyperparameter search in the previous step)
```
source arithmetic_3/decompose_ood.sh
```


6. Generate interventions
```
cd arithmetic/
python intervention_generation_content.py
python intervention_generation_negmove.py
python intervention_generation_numberswap.py
python add_instructions_interventions.py
python intervention_scriptwriter.py 
```

7. Run interventions
```
cd ..
source arithmetic/interventions.sh
```


8. Run experiments with varying difficulty level
```
cd arithmetic_3num/
python dataset_generation.py 
python add_instructions.py
cd ../

# Run 5 times, to get 5 seeds
source arithmetic_3num/decompose.sh


cd arithmetic_4num/
python dataset_generation.py
python add_instructions.py
cd ../

# Run 5 times, to get 5 seeds
source arithmetic_4num/decompose.sh

cd arithmetic_5num/
python dataset_generation.py
python add_instructions.py
cd ../

# Run 5 times, to get 5 seeds
source arithmetic_5num/decompose.sh
```




### Syllogisms

1. Generate dataset
```
cd logic_1hop
python dataset_generation.py
python add_instructions.py
cd ../
```

2. Decompose LLM (run 5 times to get 5 seeds)
```
source logic_1hop/decompose.sh
```


3. Generate OOD dataset
```
cd logic_1hop/
python dataset_generation_ood.py
python add_instructions_ood.py
cd ../
```

4. Do a hyperparameter search over the regularizaton lambda (run each just once; this has two scripts because we ran a follow-up to further narrow down the optimal hyperparameter after seeing the initial results)
```
source logic_1hop/decompose_ood_search.sh
source arithmetic_3/decompose_ood_search_second.sh 
```

5. Decompose LLM on OOD examples (run 5 times to get 5 seeds; note that this script builds in the result of our hyperparameter search in the previous step)
```
source logic_1hop/decompose_ood.sh
```

6. Generate interventions
```
cd logic_1hop/
python intervention_generation_content.py
python intervention_generation_function.py
python intervention_generation_nounswap.py
python add_instructions_interventions.py
python intervention_scriptwriter.py 
```

7. Run interventions
```
cd ..
source logic_1hop/interventions.sh
```

8. Run experiments with varying difficulty level
```
cd logic_hop1/
python dataset_generation.py
python add_instructions.py
cd ../

# Run 5 times, to get 5 seeds
source logic_hop1/decompose.sh


cd logic_hop2/
python dataset_generation.py
python add_instructions.py
cd ../

# Run 5 times, to get 5 seeds
source logic_hop2/decompose.sh


cd logic_hop3/
python dataset_generation.py
python add_instructions.py
cd ../

# Run 5 times, to get 5 seeds
source logic_hop3/decompose.sh
```


### Code

1. Generate dataset
```
cd code_function/
python dataset_generation.py
python add_instructions.py
cd ../
```

2. Decompose LLM (run 5 times to get 5 seeds)
```
source code_function/decompose.sh
```


3. Generate OOD dataset
```
cd code_function/
python dataset_generation_ood.py
python add_instructions_ood.py
cd ../
```

4. Do a hyperparameter search over the regularizaton lambda (run just once)
```
source code_function/decompose_ood_search.sh
```

5. Decompose LLM on OOD examples (run 5 times to get 5 seeds; note that this script builds in the result of our hyperparameter search in the previous step)
```
source code_function/decompose_ood.sh
```

6. Generate interventions
```
cd code_function/
python intervention_generation_contentlist.py
python intervention_generation_contentaffix.py
python intervention_generation_contentrep.py
python intervention_generation_contentarg.py
python intervention_generation_contentcall.py
python intervention_generation_listmove.py

# Ones for the code_single role scheme
python intervention_generation_singlevarswapall.py
python intervention_generation_singlevarswapjustarg.py
python intervention_generation_singlevarswapjustlhs.py 
python intervention_generation_singlevarswapjustval.py
python intervention_generation_singlevarswapnoarg.py
python intervention_generation_singlevarswapnolhs.py
python intervention_generation_singlevarswapnoval.py

python intervention_generation_singlefswapall.py
python intervention_generation_singlefswapjustcall.py
python intervention_generation_singlefswapjustlhs.py
python intervention_generation_singlefswapjustval.py
python intervention_generation_singlefswapnocall.py 
python intervention_generation_singlefswapnolhs.py
python intervention_generation_singlefswapnoval.py

python add_instructions_interventions.py
python intervention_scriptwriter.py 
python intervention_scriptwriter_single.py
```

7. Run interventions
```
cd ..
source code_function/interventions.sh
source code_function/interventions_single.sh
```



8. Generate datasets for varying difficulty
```
cd code_1/
python dataset_generation.py
python add_instructions.py
cd ../

cd code_2/
python dataset_generation.py
python add_instructions.py
cd ../

cd code_3/
python dataset_generation.py
python add_instructions.py
cd ../
```

9. Decompose LLM with varying difficulty level (run 5 times to get 5 seeds)
```
source code_1/decompose.sh
source code_2/decompose.sh
source code_3/decompose.sh
```





### Passivization

1. Generate dataset
```
cd passive/
python dataset_generation.py
python add_instructions.py
cd ../
```

2. Decompose LLM (run 5 times to get 5 seeds)
```
source passive/decompose.sh
```


3. Generate OOD dataset
```
cd passive/
python dataset_generation_ood.py
python add_instructions_ood.py
cd ../
```

4. Do a hyperparameter search over the regularizaton lambda (run just once)
```
source passive/decompose_ood_search.sh
```

5. Decompose LLM on OOD examples (run 5 times to get 5 seeds; note that this script builds in the result of our hyperparameter search in the previous step)
```
source passive/decompose_ood.sh
```


6. Generate interventions
```
cd passive/
python intervention_generation_content.py
python intervention_generation_adjmove.py
python intervention_generation_ppmove.py
python intervention_generation_rcmove.py
python intervention_generation_rcargmove.py
python intervention_generation_illformed.py
python add_instructions_interventions.py
python intervention_scriptwriter.py 
```

7. Run interventions
```
cd ..
source subjaux/interventions.sh
```






### Tense reinflection

1. Generate dataset
```
cd tense/
python dataset_generation.py
python add_instructions.py
cd ../
```

2. Decompose LLM (run 5 times to get 5 seeds)
```
source tense/decompose.sh
```

3. Generate OOD dataset
```
cd tense/
python dataset_generation_ood.py
python add_instructions_ood.py
cd ../
```

4. Do a hyperparameter search over the regularizaton lambda (run just once)
```
source tense/decompose_ood_search.sh
```

5. Decompose LLM on OOD examples (run 5 times to get 5 seeds; note that this script builds in the result of our hyperparameter search in the previous step)
```
source subjaux/decompose_ood.sh
```


6. Generate interventions
```
cd tense/
python intervention_generation_content.py
python intervention_generation_content1change.py
python intervention_generation_content2change.py
python intervention_generation_adjmove.py
python intervention_generation_ppmove.py
python intervention_generation_rcmovekeep.py
python intervention_generation_rcmoveswap.py
python intervention_generation_rcargmovekeep.py
python intervention_generation_rcargmoveswap.py
python intervention_generation_illformed.py
python add_instructions_interventions.py
python intervention_scriptwriter.py 
```

7. Run interventions
```
cd ..
source tense/interventions.sh
```




### Subject-auxiliary inversion

1. Generate dataset
```
cd subjaux/
python dataset_generation.py
python add_instructions.py
cd ../
```

2. Decompose LLM (run 5 times to get 5 seeds)
```
source subjaux/decompose.sh
```


3. Generate OOD dataset
```
cd subjaux/
python dataset_generation_ood.py
python add_instructions_ood.py
cd ../
```

4. Do a hyperparameter search over the regularizaton lambda (run just once)
```
source subjaux/decompose_ood_search.sh
```

5. Decompose LLM on OOD examples (run 5 times to get 5 seeds; note that this script builds in the result of our hyperparameter search in the previous step)
```
source subjaux/decompose_ood.sh
```


6. Generate interventions
```
cd subjaux/
python intervention_generation_content.py
python intervention_generation_adjmove.py
python intervention_generation_ppmove.py
python intervention_generation_rcmove.py
python intervention_generation_rcargmove.py
python add_instructions_interventions.py
python intervention_scriptwriter.py 
```

7. Run interventions
```
cd ..
source subjaux/interventions.sh
```


### Reproducing Figure 5.1

Once the experiments described above using GPT-OSS have been run, the results in Figure 5.1 can be reproduced by running `python aggregate_tpe_accs.py` inside the directory `gpt_oss_stats`. Meanwhile, the causal intervention results in Section 6 can be reproduced with `python aggregate_intervention_results.py`, and the results in Section 7 regarding generalization to novel role-filler pairs can be reproduced with `python aggregate_tpe_accs_ood.py`.


### Investigate number of roles
1. Decompose with role schemes that vary the role count.
```
# Run 5 times for 5 seeds.
source tense/decompose_rolecount.sh
```


### Sources

Some code in this repository comes from [https://github.com/microsoft/discover](https://github.com/microsoft/discover). The relevant files indicate this origin where appropriate. 



