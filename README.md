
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
```

### DISCOVER with OOD generalization


n. Generate data
```
source dataset_creation_ood.sh
```

### Constituent surgery / causal interventions


### Analogies






