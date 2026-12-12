#!/bin/bash
#SBATCH --job-name=koop-gpt2
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --partition=normal
#SBATCH --account=users
#SBATCH --qos=medium
#SBATCH --time=24:00:00
#SBATCH --output=slurm/%x_%j.out
# usage: mkdir -p slurm && sbatch slurm_gpt2.sh A        (then: sbatch --export=ALL,BEST_LR=1.2e-3 slurm_gpt2.sh B)
#        one job per run: for i in 1 2 3 4; do sbatch slurm_gpt2.sh A $i; done
# Cluster: noether (Oxford CS), partition normal = 4x A10 24GB per node (no 8-GPU nodes); QoS medium = 1 day, <=4 GPUs/user.
# A10: micro-batch 32 does not fit in 24 GB -> micro-batch 8 (more accumulation, same 0.5M-token optimiser step).
source /slurm-storage/miniconda3/etc/profile.d/conda.sh
conda activate koop
export PYTHONNOUSERSITE=1  # ignore packages in ~/.local
# Eval/safeguard sets are per-rank batch counts: scale them so the sets keep the designed size (8 GPUs x 32 seqs):
#   val 40x32x8 = 10240 seqs -> 160x8x4; safeguard 8x32x8 = 2048 seqs -> 64x8x4.
export GPT2_EXTRA=${GPT2_EXTRA:---micro-batch 8 --eval-batches 160 --safeguard-batches 64}
cd "$SLURM_SUBMIT_DIR"
NGPU=${NGPU:-4} bash run_grid.sh $1 ${2:-0}
