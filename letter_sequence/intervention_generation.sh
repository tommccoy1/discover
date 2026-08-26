
python intervention_generator_content.py --n 1000 --max_seq_length 6 --min_seq_length 1 --suffix ltr --role_scheme ltr --random_seed 12345 --data_dir data/ --withheld_prev_list copy,reverse,sort,interleave
python intervention_generator_content.py --n 1000 --max_seq_length 6 --min_seq_length 1 --suffix rtl --role_scheme rtl --random_seed 12345 --data_dir data/ --withheld_prev_list copy,reverse,sort,interleave
python intervention_generator_content.py --n 1000 --max_seq_length 6 --min_seq_length 2 --suffix bi --role_scheme bi --random_seed 12345 --data_dir data/ --withheld_prev_list copy,reverse,sort,interleave
python intervention_generator_content.py --n 1000 --max_seq_length 6 --min_seq_length 3 --suffix abc --role_scheme abc --random_seed 12345 --data_dir data/ --withheld_prev_list copy,reverse,sort,interleave
python intervention_generator_content.py --n 1000 --max_seq_length 6 --min_seq_length 3 --suffix tree --role_scheme tree --random_seed 12345 --data_dir data/ --withheld_prev_list copy,reverse,sort,interleave
python intervention_generator_content.py --n 1000 --max_seq_length 6 --min_seq_length 3 --suffix bow --role_scheme bow --random_seed 12345 --data_dir data/ --withheld_prev_list copy,reverse,sort,interleave

