#!/bin/bash
#SBATCH --job-name=koop-repro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/%x_%A_%a.out
# Submit:  mkdir -p slurm && sbatch --array=1-$(wc -l < jobs.txt)%8 slurm_array.sh
# EDIT for your cluster: partition/account lines and the environment activation below.
source ~/.bashrc
# conda activate koop
cd "$SLURM_SUBMIT_DIR"
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" jobs.txt)
./run_one.sh $LINE
