# Context for a Claude Code session on the cluster

Project: follow-up to Huang, Miao, Margellos, Goulart, *Accelerating Neural Network Training with Augmented Koopman
Dynamics*. Owner: Xingyue (Scott) Huang. Co-author of the original paper: Jingyi Huang.

## What we know from CPU experiments (see results_cpu/README.md)
- Koopman forecasts recover drift, not minibatch noise: on an MNIST MLP the 200-step forecast cosine rises from 0.00
  (batch 64) to 0.70 (batch 8192) for every operator.
- Per-neuron operators (the paper's partition) diverge without the safeguard (17/20 Adam, 10/10 SGD runs at batch 64;
  4/5 runs on a 0.8M GPT-2). Shared operators (one per weight group and chunk, pooled over rows) never diverged.
- Pooling rows of different roles hurts (Transformer forecast cosine 0.18 vs 0.29); finer equivariant structure
  (tied Q/K, conv kernels, DWS) adds nothing.
- Against a tuned learning rate, jumps add little: raising Adam's lr gives 1.4-2x, shared jumps on top add at most
  ~1.07x (GPT-2 0.8M) with validation loss unchanged.
- Public code (old version: weights only, fresh optimiser at 0.25 x lr): the lr-drop control without any jump matches
  its TTB-Acc reduction on all four MNIST settings. The paper version substitutes predicted Adam states and keeps lr;
  exp1 tests both.

## Experiments to run here
- exp1_repro: TTB-Acc on MNIST and CIFAR-10, plain vs koopman vs shared (paper version) and koopman vs lrdrop (old).
- exp2_gpt2: GPT-2 124M on FineWeb-Edu; stage A tunes AdamW lr, stage B adds shared Koopman jumps at the best lr.

## Conventions
- Report held-out performance (test accuracy / validation loss), never training loss alone.
- Always compare against a tuned learning rate, and report wall-clock time including Koopman overhead.
- Do not change the official code beyond the documented switches without noting it in README.md.
