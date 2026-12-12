"""Compares runs/*/log.jsonl: final validation loss, backprop steps and wall-clock (incl. Koopman overhead), and
steps/time each run needs to reach a reference run's final validation loss.
usage: python analyze_gpt2.py runs/adamw_lr1.2e-3   (reference run; all runs/* are compared to it)"""
import json, glob, sys, os
def load(d):
    ev = [json.loads(l) for l in open(f"{d}/log.jsonl")]
    evals = [e for e in ev if e["event"] in ("eval", "jump", "final")]
    fin = [e for e in ev if e["event"] == "final"]
    jumps = [e for e in ev if e["event"] == "jump"]
    return evals, (fin[-1] if fin else None), jumps
ref = sys.argv[1]; ref_e, ref_f, _ = load(ref)
target = ref_f["val"]
def reach(evals):
    for e in evals:
        if e["val"] <= target: return e["step"], e["time"]
    return None, None
print(f"reference {os.path.basename(ref)}: final val {target:.4f} at {ref_f['step']} steps, {ref_f['time']/3600:.2f} h")
print(f"{'run':32s} {'final val':>9s} {'steps':>6s} {'hours':>6s} {'koop h':>6s} {'jumps acc/tot':>13s} {'steps to ref':>12s} {'speed-up':>8s}")
for d in sorted(glob.glob(os.path.join(os.path.dirname(ref.rstrip('/')), "*"))):
    if not os.path.exists(f"{d}/log.jsonl"): continue
    ev, f, jumps = load(d)
    if f is None: print(f"{os.path.basename(d):32s} (unfinished)"); continue
    s, t = reach(ev); ref_s, _ = reach(ref_e)
    acc = sum(j["horizon"] > 0 for j in jumps)
    print(f"{os.path.basename(d):32s} {f['val']:9.4f} {f['step']:6d} {f['time']/3600:6.2f} {f.get('koop_time',0)/3600:6.2f} {acc:6d}/{len(jumps):<6d} "
          f"{(s if s else '-'):>12} {(f'{ref_s/s:.2f}x' if s else 'never'):>8s}")
