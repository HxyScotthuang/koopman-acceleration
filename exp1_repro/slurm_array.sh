#!/bin/bash
#SBATCH --job-name=koop-repro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --partition=normal
#SBATCH --account=users
#SBATCH --qos=short
#SBATCH --output=slurm/%x_%A_%a.out
# Submit:  mkdir -p slurm && sbatch --array=1-$(wc -l < jobs.txt)%8 slurm_array.sh
# Cluster: noether (Oxford CS), partition normal = 4x A10 24GB per node; QoS short = 3 h, <=10 GPUs per user.
source /slurm-storage/miniconda3/etc/profile.d/conda.sh
conda activate koop
export PYTHONNOUSERSITE=1  # ignore packages in ~/.local
cd "$SLURM_SUBMIT_DIR"
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" ${JOBS:-jobs.txt})
./run_one.sh $LINE
