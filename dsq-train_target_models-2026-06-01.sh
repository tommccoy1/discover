#!/bin/bash
#SBATCH --output dsq-train_target_models-%A_%2a-%N.out
#SBATCH --array 0-15
#SBATCH --job-name dsq-train_target_models
#SBATCH -t 5:00:00 --mail-type END --partition day --mem-per-cpu 8g

# DO NOT EDIT LINE BELOW
/apps/software/system/software/dSQ/1.05/dSQBatch.py --job-file /nfs/roberts/project/pi_rtm34/rtm34/discover/letter_sequence/train_target_models.sh --status-dir /nfs/roberts/project/pi_rtm34/rtm34/discover

