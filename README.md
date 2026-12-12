# Koopman training acceleration: reproduction and symmetry-aware operators

Two GPU experiments that follow up CPU results from our analysis of
*Accelerating Neural Network Training with Augmented Koopman Dynamics* (Huang, Miao, Margellos, Goulart).

| | Question | Where |
|---|---|---|
| Exp 1 | Under the paper's own protocol (TTB-Acc on MNIST and CIFAR-10), how much of the speed-up comes from the Koopman jump itself? Compares the paper version, the public-code version, a learning-rate-drop control and our shared operators. | `exp1_repro/` |
| Exp 2 | Do shared (symmetry-aware) Koopman jumps accelerate GPT-2 124M pre-training against a tuned AdamW + cosine schedule, at the batch sizes used in practice? | `exp2_gpt2/` |

Setup: `pip install -r requirements.txt` (a CUDA build of PyTorch).

## Exp 1: reproduction on MNIST and CIFAR-10

`exp1_repro/src` is the authors' public code (`KYMiao/Accelerating-NN-Training-with-Augmented-Koopman`) with these changes only:

- test accuracy logged every epoch (the line was commented out), CIFAR-10 loading and models, no torchvision dependency;
- `KOOP_MODE=shared`: one operator per layer chunk, fitted by pooled ridge regression over all output units (same scaling as the official ridge fit);
- `KOOP_MODE=lrdrop`: the same schedule as a Koopman run, but the selected jump is never applied;
- `KOOP_MODE=plain`: the optimiser alone at constant lr for the whole budget (the paper's baseline);
- `KOOP_RESTORE=1`: substitute the predicted Adam states at the jump (the paper version, according to the authors). The public code substitutes weights only and continues with a fresh optimiser at 0.25 x lr (`VERSION=old`).

Settings follow the paper's appendix (MNIST: 22 epochs, batch 64, stride 8, H = 100, ridge 1e-4; CIFAR-10: 40 epochs, batch 128,
stride 2 / 4, H = 50, ridge 1e-3; safeguard of 500 samples). Block sizes for CIFAR layers are not given in the paper; we use 32
(`KOOP_BLOCK`). On AlexNet only the convolutional layers are predicted, because per-neuron operators on the 4096-wide FC layers
do not fit in memory.

```bash
cd exp1_repro
./download_data.sh
python make_jobs.py                                   # 150 runs: 6 settings x 5 runs x 5 seeds
mkdir -p slurm && sbatch --array=1-$(wc -l < jobs.txt)%8 slurm_array.sh
python analyze.py                                     # TTB-Acc table per setting
```

Single run: `./run_one.sh cifar10 fcn adamw shared paper 0`. MNIST runs take about a minute on a GPU; CIFAR runs 10-30 minutes.
Host memory: the official code keeps all snapshots in RAM (about 27 GB for the CIFAR ConvNet at stride 2).

## Exp 2: GPT-2 124M with shared Koopman jumps

`train_gpt2.py` trains GPT-2 small (nanoGPT-style) with AdamW, warm-up and cosine decay. With `--koopman` it accumulates Gram
matrices online (only the previous snapshot is stored) for shared operators x_i <- A x_i + B xbar over chunks of 16 input
columns, one per weight group (Q, K, V rows, attention output, MLP in, MLP out, per layer), and jumps every cycle.
Per-neuron operators are not run: they would need about 9c = 144 floats per parameter.

```bash
cd exp2_gpt2
python prepare_data.py --source fineweb --tokens 3e9 --out data/fineweb10B
mkdir -p slurm
sbatch slurm_gpt2.sh A                                 # AdamW lr sweep: 6e-4, 1.2e-3, 1.8e-3, 2.4e-3
sbatch --export=ALL,BEST_LR=1.2e-3 slurm_gpt2.sh B     # Koopman variants at the best lr (set from stage A)
python analyze_gpt2.py runs/adamw_lr1.2e-3             # compare every run with the tuned baseline
```

Key flags: `--safeguard` (choose the horizon on held-out training batches), `--post-jump-opt keep|predicted|reset`,
`--advance-schedule` (an accepted jump of h snapshots advances the lr schedule by h*d steps), `--koop-stride/-window/-horizon`.
Each 5,000-step run (2.6B tokens) takes roughly 1-2 hours on 8 A100/H100 GPUs. Metrics: final validation loss, and backprop
steps and wall-clock time (including Koopman overhead) to reach the tuned AdamW run's final validation loss.

## CPU results so far

See `results_cpu/README.md`.
