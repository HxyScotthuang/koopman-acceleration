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

## GPU runs (noether cluster): changes to scripts and settings

No experiment logic was changed. Changes made to run on this cluster (4x A10 24 GB per node; no 8-GPU nodes):

- `exp1_repro/slurm_array.sh`, `exp2_gpt2/slurm_gpt2.sh`: partition/account/QoS and conda env lines; `PYTHONNOUSERSITE=1`
  so packages in `~/.local` do not shadow the env. exp1 jobs use QoS `short` (3 h limit, was 6 h).
- `exp2_gpt2/run_grid.sh`: optional second argument selects one run of a stage (`bash run_grid.sh A 2`), so each run is
  its own SLURM job (`for i in 1 2 3 4; do sbatch slurm_gpt2.sh A $i; done`); `GPT2_EXTRA` appends arguments to every run.
- exp2 runs on 4 A10 GPUs instead of 8 A100/H100: `--micro-batch 8` (32 does not fit in 24 GB; the optimiser step is still
  524,288 tokens, through 16 accumulation steps), and `--eval-batches 160 --safeguard-batches 64`, because these counts
  are per rank: this keeps the validation set at 10,240 sequences and the safeguard set at 2,048 sequences, the sizes of
  the 8 x 32 design. All stage A and stage B runs use these settings.
- **Bug fix in the official code** (`exp1_repro/src/utils.py`, `restore_optimizer_state_from_lifted_step`, used by
  `KOOP_RESTORE=1`, i.e. the paper version): the predicted weight was reshaped to the layer's shape but the predicted
  Adam states (`exp_avg`, `exp_avg_sq`) were left flattened. On conv layers (out, in, k, k) this made Adam's next step
  fail (all 20 CIFAR paper-version runs crashed at the first jump). The states are now reshaped like the weight. On
  linear layers the reshape is a no-op, so the MNIST runs and all CPU results are unaffected.
- exp1 CIFAR ConvNet runs need more than 64 GB of host RAM (public-code version hit the limit at about 60 GB after
  5 minutes); failed CIFAR runs were resubmitted with `--mem=128G`.
- **New switch `KOOP_NOSAFEGUARD=1`** (exp1, `src/train.py`): skips the validation-based choice of the jump length and
  always jumps to the last predicted step (the code's own commented-out `best_step = T_pred` baseline). Used for the
  divergence test, per-neuron vs shared operators without the safeguard (MNIST, paper version, 4 settings x 5 seeds):
  `sbatch --array=1-40%4 --export=ALL,JOBS=jobs_nosg.txt,RUNS=runs_nosg,KOOP_NOSAFEGUARD=1 slurm_array.sh`, then
  `python analyze.py runs_nosg` (the MNIST plain runs are symlinked into `runs_nosg/`). `run_one.sh` takes `RUNS` (output
  root) and `slurm_array.sh` takes `JOBS` (job list); defaults are unchanged.
- Note for GPU vs CPU comparisons: the official exp1 code trains with bf16 autocast on CUDA (`use_amp=True` in
  `src/train.py`); the CPU results were fp32.

## CPU results so far

See `results_cpu/README.md`.
