#!/bin/bash
#SBATCH --job-name=koop-gpt2
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=slurm/%x_%j.out
# usage: mkdir -p slurm && sbatch slurm_gpt2.sh A        (then: sbatch --export=ALL,BEST_LR=1.2e-3 slurm_gpt2.sh B)
# EDIT for your cluster: partition/account, environment activation, NGPU if not 8.
source ~/.bashrc
# conda activate koop
cd "$SLURM_SUBMIT_DIR"
NGPU=${NGPU:-8} bash run_grid.sh $1
