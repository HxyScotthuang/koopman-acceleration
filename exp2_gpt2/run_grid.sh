#!/bin/bash
# GPT-2 124M on FineWeb-Edu, 5,000 steps x 0.5M tokens (~2.6B tokens) per run.
# Stage A tunes AdamW's peak lr; stage B adds shared Koopman jumps at the best lr (set BEST_LR after stage A).
# usage: bash run_grid.sh A   |   BEST_LR=1.2e-3 bash run_grid.sh B
#        bash run_grid.sh A 2       (only the 2nd run of the stage; used to submit one SLURM job per run)
#        GPT2_EXTRA="--micro-batch 8" adds arguments to every run (keep identical across all compared runs)
# Each line runs on one node with $NGPU GPUs; submit lines separately with slurm_gpt2.sh if preferred.
NGPU=${NGPU:-8}; ONLY=${2:-0}; K=0
run() { K=$((K+1)); if [ "$ONLY" = 0 ] || [ "$ONLY" = "$K" ]; then
  torchrun --standalone --nproc_per_node=$NGPU train_gpt2.py --data data/fineweb10B $GPT2_EXTRA "$@"; fi; }
RUN=run
case $1 in
A) for lr in 6e-4 1.2e-3 1.8e-3 2.4e-3; do $RUN --lr $lr --out runs/adamw_lr$lr; done ;;
B) L=${BEST_LR:?set BEST_LR}
   $RUN --lr $L --koopman --safeguard --post-jump-opt keep      --out runs/koop_sg_keep_lr$L
   $RUN --lr $L --koopman --safeguard --post-jump-opt predicted --out runs/koop_sg_pred_lr$L
   $RUN --lr $L --koopman --safeguard --post-jump-opt reset     --out runs/koop_sg_reset_lr$L
   $RUN --lr $L --koopman              --post-jump-opt keep      --out runs/koop_nosg_keep_lr$L
   $RUN --lr 6e-4 --koopman --safeguard --post-jump-opt keep      --out runs/koop_sg_keep_lr6e-4 ;;
C) # optional: smaller batch (64k tokens/step) to probe the gradient-noise regime, AdamW vs Koopman at BEST_LR
   L=${BEST_LR:?set BEST_LR}
   $RUN --lr $L --batch-tokens 65536 --micro-batch 8 --total-steps 20000 --warmup 2000 --koop-start 4000 --out runs/small_adamw_lr$L
   $RUN --lr $L --batch-tokens 65536 --micro-batch 8 --total-steps 20000 --warmup 2000 --koop-start 4000 --koopman --safeguard --out runs/small_koop_lr$L ;;
esac
