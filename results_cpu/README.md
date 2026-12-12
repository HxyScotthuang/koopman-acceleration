# CPU results (2-core CPU, fp32; to be confirmed on GPU)

## MNIST reproduction, TTB-Acc protocol (5 seeds per row)

Full table: `mnist_ttb_acc_cpu.txt` (produced by `exp1_repro/analyze.py`). "TTB step red." is the median reduction in
optimiser steps to reach the plain optimiser's best test accuracy, over the seeds that reach it.

| Setting | Paper version (predicted Adam states, lr 1e-3): Koopman / shared | Public code (weights only, fresh optimiser at 0.25 x lr): Koopman | Same schedule, no jump (lrdrop) |
|---|---|---|---|
| FCN-dropout + Adam | 15.8% (3/5 reach) / -7.7% (2/5) | 38.9% (5/5), 0/10 jumps accepted | 38.9% (5/5) |
| FCN-dropout + AdamW | 15.0% (3/5) / 22.2% (3/5) | 38.9% (5/5), 9/10 accepted | 42.1% (5/5) |
| FCN + Adam | -26.7% (2/5) / -18.3% (2/5) | 40.0% (3/5) | 40.0% (3/5) |
| FCN + AdamW | 14.8% (2/5) / 4.8% (3/5) | 42.9% (3/5), 10/10 accepted | 42.9% (3/5) |

Readings:
- Public code: the speed-up is reproduced by the learning-rate drop and optimiser reset alone.
- Paper version (our approximation via the official `restore_optimizer_state` path): the target is reached in only
  2-3 of 5 seeds and the reductions range from -27% to +22%. In FCN-dropout + Adam the safeguard accepted 0 of 10 jumps,
  yet the run differs from plain Adam by 15.8%, which shows the run-to-run noise of this metric on MNIST.
- The paper's Koopman code may differ from this approximation (v clamping, step counter); to be checked with the authors.

## Other CPU findings (details in the project write-up)
- Forecast cosine (MNIST MLP, 200 steps) rises with batch size: 0.00 (64), 0.15 (256), 0.35 (1,024), 0.62 (4,096),
  0.69 (8,192) for shared operators; per-neuron operators diverge in 6 of 9 runs at batch <= 1,024.
- Without the safeguard, per-neuron operators diverge in 17/20 Adam and 10/10 SGD runs (batch 64), and 4/5 runs on a
  0.8M-parameter GPT-2. Shared operators never diverged.
- Tuned learning rate: on the MNIST MLP, doubling Adam's lr gives 1.4-1.5x, more than Koopman's 1.18x; on the small
  GPT-2, shared jumps on top of the tuned AdamW lr give at most 1.07x with validation loss within +-0.025.
