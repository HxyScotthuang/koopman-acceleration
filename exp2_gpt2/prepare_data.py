"""Tokenise a corpus with the GPT-2 tokenizer into uint16 train.bin / val.bin.

  python prepare_data.py --source fineweb --tokens 3e9 --out data/fineweb10B   # FineWeb-Edu sample-10BT (needs HF access)
  python prepare_data.py --source text --text input.txt --out data/tiny        # any local text file (smoke tests)
"""
import argparse, os, numpy as np, tiktoken
p = argparse.ArgumentParser()
p.add_argument("--source", choices=["fineweb", "text"], default="fineweb")
p.add_argument("--text"); p.add_argument("--out", required=True)
p.add_argument("--tokens", type=float, default=3e9, help="training tokens to write (fineweb)")
p.add_argument("--val-tokens", type=float, default=1e7)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
enc = tiktoken.get_encoding("gpt2"); eot = enc.eot_token
if a.source == "text":
    ids = np.array(enc.encode_ordinary(open(a.text).read()), dtype=np.uint16)
    n = int(0.9 * len(ids)); ids[:n].tofile(f"{a.out}/train.bin"); ids[n:].tofile(f"{a.out}/val.bin")
    print("train", n, "val", len(ids) - n); raise SystemExit
from datasets import load_dataset
ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
targets = {"val": int(a.val_tokens), "train": int(a.tokens)}
files = {k: open(f"{a.out}/{k}.bin", "wb") for k in targets}; done = {k: 0 for k in targets}
buf, split = [], "val"  # the first documents go to validation
for doc in ds:
    t = [eot] + enc.encode_ordinary(doc["text"]); buf.extend(t)
    if len(buf) >= 1 << 20:
        arr = np.array(buf, dtype=np.uint16); files[split].write(arr.tobytes()); done[split] += len(arr); buf = []
        if done[split] >= targets[split]:
            if split == "train": break
            split = "train"
        if done["train"] % (1 << 27) < (1 << 20): print(done, flush=True)
for f in files.values(): f.close()
print("done", done)
