

python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --n_gen 1000 --max_seq_length 6 --min_seq_length 1 --prefix copy_ood_bi --task copy --random_seed 12345 --data_dir data/ --withheld_ltr A-0,B-1,C-2,D-3,E-4,F-5 --withheld_rtl A-5,B-4,C-3,D-2,E-1,F-0 --withheld_ltr_valid G-0,H-1,I-2,J-3,K-4,L-5 --withheld_rtl_valid G-5,H-4,I-3,J-2,K-1,L-0
python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --n_gen 1000 --max_seq_length 6 --min_seq_length 1 --prefix reverse_ood_bi --task reverse --random_seed 12345 --data_dir data/ --withheld_ltr A-0,B-1,C-2,D-3,E-4,F-5 --withheld_rtl A-5,B-4,C-3,D-2,E-1,F-0 --withheld_ltr_valid G-0,H-1,I-2,J-3,K-4,L-5 --withheld_rtl_valid G-5,H-4,I-3,J-2,K-1,L-0
python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --n_gen 1000 --max_seq_length 6 --min_seq_length 1 --prefix interleave_ood_bi --task interleave --random_seed 12345 --data_dir data/ --withheld_ltr A-0,B-1,C-2,D-3,E-4,F-5 --withheld_rtl A-5,B-4,C-3,D-2,E-1,F-0 --withheld_ltr_valid G-0,H-1,I-2,J-3,K-4,L-5 --withheld_rtl_valid G-5,H-4,I-3,J-2,K-1,L-0
python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --n_gen 1000 --max_seq_length 6 --min_seq_length 1 --prefix sort_ood_bi --task sort_ascending --random_seed 12345 --data_dir data/ --withheld_ltr A-0,B-1,C-2,D-3,E-4,F-5 --withheld_rtl A-5,B-4,C-3,D-2,E-1,F-0 --withheld_ltr_valid G-0,H-1,I-2,J-3,K-4,L-5 --withheld_rtl_valid G-5,H-4,I-3,J-2,K-1,L-0

python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --n_gen 1000 --max_seq_length 6 --min_seq_length 1 --prefix copy_ood_abc --task copy --random_seed 12345 --data_dir data/ --withheld_abc E-0,H-1,K-2,O-3,T-4,Y-5 --withheld_abc_valid F-0,I-1,L-2,P-3,U-4,X-5
python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --n_gen 1000 --max_seq_length 6 --min_seq_length 1 --prefix reverse_ood_abc --task reverse --random_seed 12345 --data_dir data/ --withheld_abc E-0,H-1,K-2,O-3,T-4,Y-5 --withheld_abc_valid F-0,I-1,L-2,P-3,U-4,X-5
python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --n_gen 1000 --max_seq_length 6 --min_seq_length 1 --prefix interleave_ood_abc --task interleave --random_seed 12345 --data_dir data/ --withheld_abc E-0,H-1,K-2,O-3,T-4,Y-5 --withheld_abc_valid F-0,I-1,L-2,P-3,U-4,X-5
python dataset_generation.py --n_train 50000 --n_valid 2000 --n_test 5000 --n_gen 1000 --max_seq_length 6 --min_seq_length 1 --prefix sort_ood_abc --task sort_ascending --random_seed 12345 --data_dir data/ --withheld_abc E-0,H-1,K-2,O-3,T-4,Y-5 --withheld_abc_valid F-0,I-1,L-2,P-3,U-4,X-5



