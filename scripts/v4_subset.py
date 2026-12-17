"""Copy the first FRAC of every source of mix_v1_k64 (plus vocab files) to OUT, for shipping to remote GPUs.
usage: python scripts/v4_subset.py FRAC OUT"""
import json, os, shutil, sys
import numpy as np
SRC = "data/mix_v1_k64"
frac, out = float(sys.argv[1]), sys.argv[2]
os.makedirs(out, exist_ok=True)
meta = json.load(open(f"{SRC}/meta.json")); new = {}
for n, m in meta.items():
    t = np.memmap(f"{SRC}/{n}.u16", np.uint16, "r"); k = int(len(t) * frac)
    np.asarray(t[:k]).tofile(f"{out}/{n}.u16")
    np.asarray(np.memmap(f"{SRC}/{n}.m8", np.uint8, "r")[:k]).tofile(f"{out}/{n}.m8")
    new[n] = {"tokens": k}
json.dump(new, open(f"{out}/meta.json", "w"), indent=1)
for f in ("keep.npy", "split.npz"):
    shutil.copy(f"{SRC}/{f}", out)
print("tokens", sum(v["tokens"] for v in new.values()))
