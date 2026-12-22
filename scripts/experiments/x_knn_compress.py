"""Evaluate compressed latent retrieval memory (PCA dimensions / int8) on a held-out corpus slice.

Uses an existing knn store (keys.npy/vals.npy) built by scripts/build_knn_store.py and a v4 ckpt; measures
model CE and kNN-interpolated CE with PCA-reduced keys of dims 512/256/128/64 (and int8-quantised keys).

  V4_DATA=data/data/mix_v1_k64 PYTHONPATH=src python scripts/x_knn_compress.py \
      --ckpt artifacts/v7/embkd_cont75b_ckpt.pt --store artifacts/v7/knn_store/cont75b_facts \
      --source ja_wikiqa --dims 512,256,128,64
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
    ap.add_argument("--store", required=True)
    ap.add_argument("--source", default="ja_wikiqa")
    ap.add_argument("--out", default="artifacts/v7/x_knn_compress.json")
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--val-windows", type=int, default=6)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--dims", default="512,256,128,64")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfgd = s["cfg"]
    if isinstance(cfgd.get("r_train"), list):
        cfgd["r_train"] = tuple(cfgd["r_train"])
    core = Core(CoreConfig(**cfgd)); core.load_state_dict(s["core"], strict=False); core.eval()
    r = cfgd.get("r_eval", 1)
    keys = torch.from_numpy(np.load(os.path.join(a.store, "keys.npy")).astype("float32"))
    vals = torch.from_numpy(np.load(os.path.join(a.store, "vals.npy")).astype("int64"))
    print("store", keys.shape, flush=True)
    # PCA on a subsample of keys
    sample = keys[torch.randperm(len(keys))[:min(65536, len(keys))]]
    mean = sample.mean(0)
    sc = sample - mean
    cov = (sc.t() @ sc) / len(sc)
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evecs = evecs[:, order]
    mix = Mix(os.environ.get("V4_DATA", "data/data/mix_v1_k64"))
    si = mix.src.index(a.source)
    toks = np.asarray(mix.tok[si]); n = len(toks); cut = int(n * (1 - mix.val_frac))
    rng = np.random.default_rng(0)
    starts = rng.integers(cut, max(cut + 1, n - a.seq - 2), size=a.val_windows)
    # gather val hidden states
    hs, ys = [], []
    for st in starts:
        x = torch.from_numpy(toks[st:st + a.seq + 1].astype(np.int64))[None]
        h = core.hidden(x[:, :-1], r=r)[0].float()
        hs.append(h); ys.append(x[0, 1:])
    H = torch.cat(hs, 0); Y = torch.cat(ys, 0)
    # model CE
    ces = []
    lp_model = []
    for i in range(0, len(H), 64):
        lg = core.logits(H[i:i + 64]).float()
        lp = F.log_softmax(lg, -1).gather(-1, Y[i:i + 64, None])[:, 0]
        lp_model.append(lp)
    lp_model = torch.cat(lp_model)
    model_ce = float(-lp_model.mean())
    out = {"store": a.store, "source": a.source, "model_ce": round(model_ce, 4), "dims": {}}
    for dim in [int(x) for x in a.dims.split(",")]:
        P = evecs[:, :dim]
        kproj = (keys - mean) @ P
        kproj = F.normalize(kproj, dim=-1)
        qproj = F.normalize((H - mean) @ P, dim=-1)
        t0 = time.time()
        sim = qproj @ kproj.t() if len(qproj) * len(kproj) * dim < 2e10 else None
        if sim is None:
            # chunked to avoid a huge intermediate
            chunks = []
            for i in range(0, len(qproj), 64):
                chunks.append(qproj[i:i + 64] @ kproj.t())
            sim = torch.cat(chunks, 0)
        top, idx = torch.topk(sim, a.topk, dim=-1)
        vv = vals[idx]
        retr_sec = time.time() - t0
        lams = [0.03, 0.05, 0.1, 0.2, 0.3]
        temps = [0.05, 0.1, 0.2]
        best = (None, 1e9)
        grid = {}
        for t in temps:
            w = torch.softmax(top / t, -1)
            hit = (vv == Y[:, None]).float()
            pk = (w * hit).sum(-1).clamp_min(1e-12)
            top1 = float(hit[:, 0].mean())
            for lam in lams:
                ce = float(-torch.log((1 - lam) * lp_model.exp() + lam * pk).mean())
                grid[f"lam{lam}_T{t}"] = round(ce, 4)
                if ce < best[1]: best = (f"lam{lam}_T{t}", ce)
        # int8 simulation of full 512 dims
        qi = (kproj * 127).round().clamp(-127, 127)
        kd = qi / 127
        simi = qproj @ kd.t() if len(qproj) * len(kd) * dim < 2e10 else torch.cat([qproj[i:i + 64] @ kd.t() for i in range(0, len(qproj), 64)], 0)
        topi, idxi = torch.topk(simi, a.topk, dim=-1)
        vvi = vals[idxi]
        best_i = (None, 1e9)
        for t in temps:
            w = torch.softmax(topi / t, -1)
            pk = (w * (vvi == Y[:, None]).float()).sum(-1).clamp_min(1e-12)
            for lam in lams:
                ce = float(-torch.log((1 - lam) * lp_model.exp() + lam * pk).mean())
                if ce < best_i[1]: best_i = (f"lam{lam}_T{t}", ce)
        out["dims"][dim] = {"best": {"cfg": best[0], "ce": round(best[1], 4), "delta": round(best[1] - model_ce, 4)},
                            "int8_sim_best": {"cfg": best_i[0], "ce": round(best_i[1], 4)},
                            "retrieval_sec_per_query_tok_ms": round(1000 * retr_sec / len(H), 3),
                            "grid": grid}
        print(dim, out["dims"][dim]["best"], "int8", out["dims"][dim]["int8_sim_best"],
              "ms/tok", out["dims"][dim]["retrieval_sec_per_query_tok_ms"], flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
