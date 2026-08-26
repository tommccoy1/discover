

python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --n_gen 500 --max_seq_length 6 --min_seq_length 1 --prefix copy_ood_bi --task copy --random_seed 12345 --data_dir data/ --withheld_ltr A-0,C-2,D-3,F-5 --withheld_rtl A-5,C-3,D-2,F-0 --withheld_ltr_valid B-1,E-4 --withheld_rtl_valid B-4,E-1 --withheld_prev copy
python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --n_gen 500 --max_seq_length 6 --min_seq_length 1 --prefix reverse_ood_bi --task reverse --random_seed 12345 --data_dir data/ --withheld_ltr A-0,C-2,D-3,F-5 --withheld_rtl A-5,C-3,D-2,F-0 --withheld_ltr_valid B-1,E-4 --withheld_rtl_valid B-4,E-1 --withheld_prev reverse
python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --n_gen 500 --max_seq_length 6 --min_seq_length 1 --prefix interleave_ood_bi --task interleave --random_seed 12345 --data_dir data/ --withheld_ltr A-0,C-2,D-3,F-5 --withheld_rtl A-5,C-3,D-2,F-0 --withheld_ltr_valid B-1,E-4 --withheld_rtl_valid B-4,E-1 --withheld_prev interleave
python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --n_gen 500 --max_seq_length 6 --min_seq_length 1 --prefix sort_ood_bi --task sort_ascending --random_seed 12345 --data_dir data/ --withheld_ltr A-0,C-2,D-3,F-5 --withheld_rtl A-5,C-3,D-2,F-0 --withheld_ltr_valid B-1,E-4 --withheld_rtl_valid B-4,E-1 --withheld_prev sort

python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --n_gen 500 --max_seq_length 6 --min_seq_length 1 --prefix copy_ood_abc --task copy --random_seed 12345 --data_dir data/ --withheld_abc E-0,K-2,O-3,Y-5 --withheld_abc_valid H-1,T-4 --withheld_prev copy
python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --n_gen 500 --max_seq_length 6 --min_seq_length 1 --prefix reverse_ood_abc --task reverse --random_seed 12345 --data_dir data/ --withheld_abc E-0,K-2,O-3,Y-5 --withheld_abc_valid H-1,T-4 --withheld_prev reverse
python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --n_gen 500 --max_seq_length 6 --min_seq_length 1 --prefix interleave_ood_abc --task interleave --random_seed 12345 --data_dir data/ --withheld_abc E-0,K-2,O-3,Y-5 --withheld_abc_valid H-1,T-4 --withheld_prev interleave
python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --n_gen 500 --max_seq_length 6 --min_seq_length 1 --prefix sort_ood_abc --task sort_ascending --random_seed 12345 --data_dir data/ --withheld_abc E-0,K-2,O-3,Y-5 --withheld_abc_valid H-1,T-4 --withheld_prev sort



