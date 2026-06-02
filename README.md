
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

2. Install requirements
```
pip install -U pip setuptools wheel
pip install torch
pip install numpy

pip install transformers
pip install accelerate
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

3. Run DISCOVER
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

2. Run DISCOVER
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




