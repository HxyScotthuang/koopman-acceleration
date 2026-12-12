"""Summarises runs/ with the paper's TTB-Acc protocol: steps and wall-clock time to reach the plain optimiser's best
test accuracy (same seed), best and final test accuracy, and how many Koopman jumps the safeguard accepted.
usage: python analyze.py [runs_dir]"""
import json, glob, re, sys, collections, numpy as np
root = sys.argv[1] if len(sys.argv) > 1 else "runs"
runs = collections.defaultdict(dict)
for d in glob.glob(f"{root}/*"):
    m = re.match(rf"{root}/(mnist|cifar10)_(.+)_(adam|adamw)_(plain|koopman|shared|lrdrop)_(paper|old)_s(\d+)$", d)
    if not m: continue
    try: h = json.load(open(f"{d}/training_progress.json"))
    except Exception: continue
    if isinstance(h, dict): h = next(v for v in h.values() if isinstance(v, list))
    ds, model, opt, mode, ver, s = m.groups()
    test = [(r["global_step"], r["runtime_sec"], r["train_acc"]) for r in h if r["phase"] == "test"]
    if not test: continue
    jumps = [int(x) for x in re.findall(r"best step (\d+)", open(f"{d}/log.txt").read())]
    runs[(ds, model, opt, int(s))][f"{mode}_{ver}"] = dict(test=test, jumps=jumps)
def first(test, thr):
    for st, t, a in test:
        if a >= thr: return st, t
    return None, None
tab = collections.defaultdict(lambda: collections.defaultdict(list))
for (ds, model, opt, s), r in runs.items():
    if "plain_paper" not in r: continue
    p = r["plain_paper"]["test"]; thr = max(a for _, _, a in p); ps, pt = first(p, thr)
    for k, o in r.items():
        st, t = first(o["test"], thr)
        tab[(ds, model, opt)][k].append(dict(sr=100 * (1 - st / ps) if st else None, tr=100 * (1 - t / pt) if t else None,
            best=max(a for _, _, a in o["test"]), final=o["test"][-1][2],
            acc=0 if k.startswith("lrdrop") else sum(j > 0 for j in o["jumps"]), tot=0 if k.startswith("lrdrop") else len(o["jumps"])))
order = ["plain_paper", "koopman_paper", "shared_paper", "koopman_old", "lrdrop_old", "shared_old"]
for key, modes in sorted(tab.items()):
    print("\n" + " / ".join(key))
    print(f"  {'run':15s} {'n':>2s} {'reached':>8s} {'TTB step red.':>14s} {'TTB time red.':>14s} {'best acc':>9s} {'final acc':>9s} {'jumps':>7s}")
    for k in order:
        if k not in modes: continue
        L = modes[k]; sr = [x["sr"] for x in L if x["sr"] is not None]; tr = [x["tr"] for x in L if x["tr"] is not None]
        print(f"  {k:15s} {len(L):2d} {len(sr):4d}/{len(L):<3d} {np.median(sr) if sr else float('nan'):13.1f}% {np.median(tr) if tr else float('nan'):13.1f}% "
              f"{np.mean([x['best'] for x in L]):9.2f} {np.mean([x['final'] for x in L]):9.2f} {sum(x['acc'] for x in L):3d}/{sum(x['tot'] for x in L):<3d}")
