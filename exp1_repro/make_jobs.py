"""Writes jobs.txt: one run per line (arguments of run_one.sh). Edit the lists to change the grid."""
seeds = range(5)
grid = [  # (dataset, model, optimiser)
    ("mnist", "mnist_mlp", "adam"), ("mnist", "mnist_mlp", "adamw"), ("mnist", "fcnet", "adam"), ("mnist", "fcnet", "adamw"),
    ("cifar10", "fcn", "adamw"), ("cifar10", "alexnet_cifar", "adam"),  # the CIFAR rows of the paper's Table 1
]
jobs = []
for s in seeds:
    for d, m, o in grid:
        jobs.append(f"{d} {m} {o} plain paper {s}")                 # baseline: constant lr
        for mode in ("koopman", "shared"): jobs.append(f"{d} {m} {o} {mode} paper {s}")
        for mode in ("koopman", "lrdrop"): jobs.append(f"{d} {m} {o} {mode} old {s}")  # public-code version + control
open("jobs.txt", "w").write("\n".join(jobs) + "\n"); print(len(jobs), "jobs")
