

python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --max_seq_length 6 --min_seq_length 1 --prefix copy --task copy --random_seed 12345 --data_dir data/
python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --max_seq_length 6 --min_seq_length 1 --prefix reverse --task reverse --random_seed 12345 --data_dir data/
python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --max_seq_length 6 --min_seq_length 1 --prefix interleave --task interleave --random_seed 12345 --data_dir data/
python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --max_seq_length 6 --min_seq_length 1 --prefix sort --task sort_ascending --random_seed 12345 --data_dir data/



