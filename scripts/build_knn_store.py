"""Build a latent retrieval memory store from corpus sources with a frozen v4 Core checkpoint.

Each entry is (normalised final hidden state h_t, next token y_t). Saved as keys.npy (float16 [N,D]),
vals.npy (int32 [N]) and meta.json. Used by scripts/eval_skills.py --knn-store (and later by generation).

  V4_DATA=data/data/mix_v1_k64 PYTHONPATH=src python scripts/build_knn_store.py \
      --ckpt artifacts/v7/embkd_cont75b_ckpt.pt --out artifacts/v7/knn_store/cont75b \
      --sources ja_wikiqa,smoltalk --tokens-per-source 131072
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from iyafai.v4.core import Core, CoreConfig  # noqa: E402
from iyafai.v4.data import Mix  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", default="ja_wikiqa,smoltalk,openscience")
    ap.add_argument("--tokens-per-source", type=int, default=131072)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--r", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfgd = s["cfg"]
    if isinstance(cfgd.get("r_train"), list):
        cfgd["r_train"] = tuple(cfgd["r_train"])
    core = Core(CoreConfig(**cfgd))
    core.load_state_dict(s["core"], strict=False)
    core.eval()
    r = a.r if a.r is not None else cfgd.get("r_eval", 1)
    mix = Mix(os.environ.get("V4_DATA", "data/data/mix_v1_k64"))
    rng = np.random.default_rng(a.seed)
    all_keys, all_vals, meta = [], [], {"ckpt": a.ckpt, "sources": {}, "D": cfgd["d"]}
    t0 = time.time()
    for name in [x.strip() for x in a.sources.split(",") if x.strip()]:
        if name not in mix.src:
            print("skip missing source", name); continue
        si = mix.src.index(name)
        toks = mix.tok[si]
        n = len(toks)
        cut = int(n * (1 - mix.val_frac))
        nwin = max(1, a.tokens_per_source // a.seq)
        starts = rng.integers(0, max(1, cut - a.seq - 2), size=nwin)
        for j, st in enumerate(starts):
            x = torch.from_numpy(np.asarray(toks[st:st + a.seq + 1]).astype(np.int64))[None]
            h = core.hidden(x[:, :-1], r=r)[0].float()
            all_keys.append(F.normalize(h, dim=-1).half().numpy())
            all_vals.append(x[0, 1:].numpy().astype(np.int32))
            if (j + 1) % 64 == 0:
                print(f"{name} {j+1}/{nwin} {time.time()-t0:.0f}s", flush=True)
        meta["sources"][name] = a.tokens_per_source
    keys = np.concatenate(all_keys, 0)
    vals = np.concatenate(all_vals, 0)
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "keys.npy"), keys)
    np.save(os.path.join(a.out, "vals.npy"), vals)
    meta.update({"N": int(len(keys)), "dim": int(keys.shape[1])})
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print("saved", a.out, keys.shape, vals.shape, "in", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
