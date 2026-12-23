"""What does the Qwen4 Engram table know? Next-token CE on held-out tokens from
 (a) unigram, (b) interpolated bigram / trigram counted on the same 12M training tokens,
 (c) a linear / MLP softmax probe on the frozen Engram features (PCA256 of the value output),
 (d) the probe on Engram features + previous-token embedding (what a tiny LM sees anyway).
If (c) ≈ trigram, the table is mainly a local n-gram memory, and its gain to an LM shrinks as the LM learns n-grams itself.

  python scripts/v9/x_eng4_probe.py --data data/data/v7t_qwen --device cuda
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def ngram_ce(tr, va, V):
    """interpolated (Jelinek-Mercer, tuned on half of val) unigram/bigram/trigram CE in the compact vocab"""
    uni = np.bincount(tr, minlength=V).astype(np.float64) + 0.1; uni /= uni.sum()
    def keyb(a, b): return a.astype(np.int64) * V + b
    bk = keyb(tr[:-1], tr[1:]); ub, cb = np.unique(bk, return_counts=True)
    ctx1 = np.bincount(tr[:-1], minlength=V).astype(np.float64)
    tk = (tr[:-2].astype(np.int64) * V + tr[1:-1]) * V + tr[2:]; ut, ct = np.unique(tk, return_counts=True)
    c2k = tr[:-2].astype(np.int64) * V + tr[1:-1]; u2, c2 = np.unique(c2k, return_counts=True)

    def look(keys, ukeys, cnt):
        i = np.searchsorted(ukeys, keys); i = np.clip(i, 0, len(ukeys) - 1)
        return np.where(ukeys[i] == keys, cnt[i], 0).astype(np.float64)
    a, b, c = va[:-2], va[1:-1], va[2:]
    pu = uni[c]
    pb = look(keyb(b, c), ub, cb) / np.maximum(ctx1[b], 1)
    pt = look((a.astype(np.int64) * V + b) * V + c, ut, ct) / np.maximum(look(a.astype(np.int64) * V + b, u2, c2), 1)
    res = {"unigram": float(-np.log(pu).mean())}
    best = None
    for l2 in (0.3, 0.5, 0.7, 0.8):
        p = l2 * pb + (1 - l2) * pu
        ce = float(-np.log(p).mean()); best = min(best or 9e9, ce)
    res["bigram"] = best
    best = None
    for l3 in (0.2, 0.4, 0.6):
        for l2 in (0.3, 0.5, 0.7):
            p = l3 * pt + (1 - l3) * (l2 * pb + (1 - l2) * pu)
            ce = float(-np.log(p).mean()); best = min(best or 9e9, ce)
    res["trigram"] = best
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/data/v7t_qwen"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--max-train", type=int, default=0); ap.add_argument("--feat-train", default="eng4_train.npy")
    a = ap.parse_args()
    D = a.data
    vm = np.load(os.path.join(D, "q4emb768_vmap.npy")); E = np.load(os.path.join(D, "q4emb768.npy")).astype(np.float32); V = E.shape[0]
    tr = vm[np.memmap(os.path.join(D, "train.u32"), np.uint32, "r")[: a.max_train or None]]; va = vm[np.memmap(os.path.join(D, "val.u32"), np.uint32, "r")[:]]
    fva = np.load(os.path.join(D, "eng4_val.npy"), mmap_mode="r"); ftr = np.load(os.path.join(D, a.feat_train), mmap_mode="r")
    nv = min(len(va) - 1, 400_000)
    res = ngram_ce(tr, va[: nv + 1], V)
    print("counts", res, flush=True)
    dev = a.device; Et = torch.from_numpy(E).to(dev)
    rng = np.random.default_rng(0)
    for name, use_f, use_prev, hid in [("eng_linear", 1, 0, 0), ("eng_mlp", 1, 0, 1024), ("prev_mlp", 0, 1, 1024), ("eng+prev_mlp", 1, 1, 1024)]:
        din = 256 * use_f + 768 * use_prev
        net = (nn.Linear(din, V) if not hid else nn.Sequential(nn.Linear(din, hid), nn.GELU(), nn.Linear(hid, V))).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3)

        def feats(idx, f, toks):
            parts = []
            if use_f:
                parts.append(torch.from_numpy(np.asarray(f[idx], dtype=np.float32)).to(dev))
            if use_prev:
                parts.append(Et[torch.from_numpy(toks[idx].astype(np.int64)).to(dev)])
            return torch.cat(parts, -1)
        for step in range(a.steps):
            idx = np.sort(rng.integers(0, len(tr) - 1, a.batch))
            x = feats(idx, ftr, tr); y = torch.from_numpy(tr[idx + 1].astype(np.int64)).to(dev)
            loss = F.cross_entropy(net(x), y); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            tot = 0.0
            for s in range(0, nv, 8192):
                idx = np.arange(s, min(nv, s + 8192))
                tot += F.cross_entropy(net(feats(idx, fva, va)), torch.from_numpy(va[idx + 1].astype(np.int64)).to(dev), reduction="sum").item()
        res[name] = tot / nv; print(name, round(res[name], 4), flush=True)
    print("RESULT", res, flush=True)


if __name__ == "__main__":
    main()
