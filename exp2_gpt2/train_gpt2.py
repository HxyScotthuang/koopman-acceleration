"""GPT-2 pre-training with and without shared Koopman jumps.

Single GPU:   python train_gpt2.py --out runs/adamw_lr6e-4
Multi-GPU:    torchrun --nproc_per_node=8 train_gpt2.py --koopman --out runs/koop_lr6e-4

Schedule: linear warm-up, then cosine decay to min_lr_frac * lr over `total_steps` schedule steps.
Koopman (--koopman): after `koop_start` steps, every cycle records L+1 snapshots with stride d (Gram matrices are
accumulated online), fits shared operators, rolls out up to H snapshots and jumps. With --safeguard the horizon is
chosen among {0, H/4, H/2, 3H/4, H} by loss on held-out training batches (as in Huang et al.); otherwise the jump is H.
An accepted jump of h snapshots advances the learning-rate schedule by h*d steps (--advance-schedule, default on),
so a run with jumps finishes the schedule in fewer backpropagation steps.
Every run logs validation loss against backprop steps, tokens and wall-clock time to <out>/log.jsonl.
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from model import GPT, GPTConfig
from koopman import SharedKoopman

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/fineweb10B")
p.add_argument("--out", required=True)
p.add_argument("--n-layer", type=int, default=12); p.add_argument("--n-head", type=int, default=12)
p.add_argument("--n-embd", type=int, default=768); p.add_argument("--block-size", type=int, default=1024)
p.add_argument("--batch-tokens", type=int, default=524288, help="tokens per optimiser step (all GPUs)")
p.add_argument("--micro-batch", type=int, default=32, help="sequences per GPU per micro-step")
p.add_argument("--total-steps", type=int, default=5000, help="schedule length in optimiser steps")
p.add_argument("--warmup", type=int, default=500)
p.add_argument("--lr", type=float, default=6e-4); p.add_argument("--min-lr-frac", type=float, default=0.1)
p.add_argument("--wd", type=float, default=0.1); p.add_argument("--beta2", type=float, default=0.95)
p.add_argument("--grad-clip", type=float, default=1.0)
p.add_argument("--eval-every", type=int, default=100); p.add_argument("--eval-batches", type=int, default=40)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--compile", action="store_true")
# Koopman
p.add_argument("--koopman", action="store_true")
p.add_argument("--koop-start", type=int, default=1000, help="first schedule step at which recording starts")
p.add_argument("--koop-stride", type=int, default=10, help="d: optimiser steps between snapshots")
p.add_argument("--koop-window", type=int, default=20, help="L: snapshot pairs per fit")
p.add_argument("--koop-horizon", type=int, default=20, help="H: maximum jump in snapshots (H*d optimiser steps)")
p.add_argument("--koop-chunk", type=int, default=16); p.add_argument("--koop-ridge", type=float, default=1e-3)
p.add_argument("--koop-no-mean", action="store_true", help="drop the B*xbar term (pure per-row shared operator)")
p.add_argument("--koop-stop", type=float, default=1.0, help="no jumps after this fraction of the schedule")
p.add_argument("--safeguard", action="store_true"); p.add_argument("--safeguard-batches", type=int, default=8)
p.add_argument("--post-jump-opt", default="keep", choices=["keep", "predicted", "reset"])
p.add_argument("--advance-schedule", type=int, default=1)
args = p.parse_args()

ddp = int(os.environ.get("RANK", -1)) != -1
if ddp:
    dist.init_process_group("nccl"); rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"]); device = f"cuda:{local}"; torch.cuda.set_device(device)
else:
    rank, world = 0, 1; device = "cuda" if torch.cuda.is_available() else "cpu"
master = rank == 0
torch.manual_seed(args.seed + rank); np.random.seed(args.seed + rank)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
dtype_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if "cuda" in device else torch.autocast("cpu", enabled=False)
os.makedirs(args.out, exist_ok=True)
if master: json.dump(vars(args), open(f"{args.out}/config.json", "w"), indent=1)

# ---------------- data ----------------
train_data = np.memmap(f"{args.data}/train.bin", dtype=np.uint16, mode="r")
val_data = np.memmap(f"{args.data}/val.bin", dtype=np.uint16, mode="r")
T = args.block_size
accum = args.batch_tokens // (args.micro_batch * T * world)
assert accum >= 1, "batch_tokens too small for micro_batch * block_size * world"
rng = np.random.default_rng(args.seed * 1000 + rank)
def get_batch(data, B, gen):
    ix = gen.integers(0, len(data) - T - 1, B)
    x = torch.from_numpy(np.stack([data[i:i + T].astype(np.int64) for i in ix]))
    y = torch.from_numpy(np.stack([data[i + 1:i + 1 + T].astype(np.int64) for i in ix]))
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)
val_gen = np.random.default_rng(12345 + rank)
val_batches = [get_batch(val_data, args.micro_batch, val_gen) for _ in range(args.eval_batches)]
sg_gen = np.random.default_rng(777 + rank)  # safeguard batches: training data, fixed per cycle draw

# ---------------- model / optimiser ----------------
cfg = GPTConfig(block_size=T, n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
model = GPT(cfg).to(device)
raw = model
decay = [q for n, q in model.named_parameters() if q.dim() >= 2]
no_decay = [q for n, q in model.named_parameters() if q.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, args.beta2), eps=1e-8, fused="cuda" in device)
if args.compile: model = torch.compile(model)
if ddp: model = DDP(model, device_ids=[local])

def lr_at(s):
    if s < args.warmup: return args.lr * (s + 1) / args.warmup
    r = min(1.0, (s - args.warmup) / max(1, args.total_steps - args.warmup))
    return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * r)))

@torch.no_grad()
def mean_loss(batches):
    model.eval(); tot = torch.zeros((), device=device)
    for x, y in batches:
        with dtype_ctx: tot += model(x, y)[1].float()
    tot /= len(batches)
    if ddp: dist.all_reduce(tot, op=dist.ReduceOp.AVG)
    model.train(); return tot.item()

def broadcast_state():
    if not ddp: return
    for q in raw.parameters(): dist.broadcast(q.data, 0)
    for st in opt.state.values():
        for k in ("exp_avg", "exp_avg_sq"):
            if k in st: dist.broadcast(st[k], 0)

koop = SharedKoopman(raw.koopman_groups(), opt, args.koop_chunk, args.koop_ridge, not args.koop_no_mean) if args.koopman else None
log = open(f"{args.out}/log.jsonl", "a") if master else None
def emit(**kw):
    if master: log.write(json.dumps(kw) + "\n"); log.flush(); print(kw, flush=True)

# ---------------- training ----------------
sched, bp, tokens, t0, koop_time = 0, 0, 0, time.time(), 0.0
cycle_steps = 0
emit(event="eval", step=bp, sched=sched, tokens=tokens, time=0.0, val=mean_loss(val_batches))
while sched < args.total_steps:
    for g in opt.param_groups: g["lr"] = lr_at(sched)
    opt.zero_grad(set_to_none=True)
    for micro in range(accum):
        x, y = get_batch(train_data, args.micro_batch, rng)
        if ddp: model.require_backward_grad_sync = micro == accum - 1
        with dtype_ctx: loss = model(x, y)[1] / accum
        loss.backward()
    torch.nn.utils.clip_grad_norm_(raw.parameters(), args.grad_clip)
    opt.step(); bp += 1; sched += 1; tokens += args.batch_tokens
    if bp % args.eval_every == 0:
        emit(event="eval", step=bp, sched=sched, tokens=tokens, time=time.time() - t0, val=mean_loss(val_batches), train=loss.item() * accum)

    if koop is None or sched < args.koop_start or sched >= args.koop_stop * args.total_steps: continue
    t1 = time.time()
    cycle_steps += 1
    if cycle_steps % args.koop_stride == 1 or args.koop_stride == 1:
        koop.snapshot()
    if koop.pairs >= args.koop_window:
        koop.fit()
        H = args.koop_horizon
        cands = sorted({max(1, H // 4), max(1, H // 2), max(1, 3 * H // 4), H}) if args.safeguard else [H]
        preds = koop.rollout(cands)
        choice = H
        if args.safeguard:
            sgb = [get_batch(train_data, args.micro_batch, sg_gen) for _ in range(args.safeguard_batches)]
            backup = [q.data.clone() for q in raw.parameters()]
            losses = {0: mean_loss(sgb)}
            for h in cands:
                koop.apply(preds[h], "keep"); losses[h] = mean_loss(sgb)
                for q, b in zip(raw.parameters(), backup): q.data.copy_(b)
            choice = min(losses, key=losses.get)
            del backup
        if choice > 0:
            koop.apply(preds[choice], args.post_jump_opt)
            broadcast_state()
            if args.advance_schedule: sched += choice * args.koop_stride
        koop.reset(); cycle_steps = 0
        koop_time += time.time() - t1
        emit(event="jump", step=bp, sched=sched, horizon=choice, steps_skipped=choice * args.koop_stride,
             time=time.time() - t0, koop_time=koop_time, val=mean_loss(val_batches))
        continue
    koop_time += time.time() - t1

emit(event="final", step=bp, sched=sched, tokens=tokens, time=time.time() - t0, koop_time=koop_time, val=mean_loss(val_batches))
if ddp: dist.destroy_process_group()
