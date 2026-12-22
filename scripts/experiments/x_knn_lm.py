"""X-KNN-LM (2026-12-21): retrieval memory from our own model's hidden states (CWM M2-style latent memory, pilot).

Builds a datastore of (normalised hidden state h_t, next token y_t) from the training split of selected corpus
sources using a frozen v4 Core, then evaluates held-out windows with kNN interpolation:
    p(y) = (1 - lam) * p_model(y) + lam * sum_{i in top-k} softmax(cos(h, k_i)/temp) * [v_i == y]
Reports CE for several (lam, temp) with no retraining. Memory keys can live on SSD; retrieval is cosine over a
contiguous float32 matrix (later: int8/PQ or chunked prefetch).

  V4_DATA=data/data/mix_v1_k64 PYTHONPATH=src python scripts/x_knn_lm.py \
      --ckpt artifacts/v7/embkd_cont75b_ckpt.pt --sources ja_wikiqa,smoltalk --store-tokens 65536 --val-windows 8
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
    ap.add_argument("--out", default="artifacts/v7/x_knn_lm.json")
    ap.add_argument("--sources", default="ja_wikiqa,smoltalk,opencodeinstruct")
    ap.add_argument("--store-tokens", type=int, default=65536)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--val-windows", type=int, default=8)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfgd = s["cfg"]
    if isinstance(cfgd.get("r_train"), list):
        cfgd["r_train"] = tuple(cfgd["r_train"])
    core = Core(CoreConfig(**cfgd))
    core.load_state_dict(s["core"], strict=False)
    core.eval()
    r = cfgd.get("r_eval", 1)
    data_root = os.environ.get("V4_DATA", "data/data/mix_v1_k64")
    mix = Mix(data_root)
    res = {}
    lams = [0.0, 0.03, 0.05, 0.1, 0.2]
    temps = [0.05, 0.1, 0.2, 0.3]

    for src_name in [x for x in a.sources.split(",") if x]:
        if src_name not in mix.src:
            print("skip missing source", src_name); continue
        si = mix.src.index(src_name)
        toks = np.asarray(mix.tok[si])
        ms = np.asarray(mix.mask[si])
        n = len(toks)
        cut = int(n * (1 - mix.val_frac))
        rng = np.random.default_rng(0)
        # --- build datastore from training split
        nwin = max(1, a.store_tokens // a.seq)
        starts = rng.integers(0, max(1, cut - a.seq - 2), size=nwin)
        keys, vals = [], []
        t0 = time.time()
        for st in starts:
            x = torch.from_numpy(toks[st:st + a.seq + 1].astype(np.int64))[None]
            h = core.hidden(x[:, :-1], r=r)[0].float()
            keys.append(F.normalize(h, dim=-1))
            vals.append(x[0, 1:])
        keys = torch.cat(keys, 0)          # [N,D]
        vals = torch.cat(vals, 0)          # [N]
        print(f"[{src_name}] datastore N={len(keys)} D={keys.shape[1]} built in {time.time()-t0:.1f}s", flush=True)

        # --- eval windows from held-out tail (last val_frac of the source)
        vstarts = rng.integers(cut, max(cut + 1, n - a.seq - 2), size=a.val_windows)
        rows = []
        ce_model_all = 0.0
        ce_combo = {k: 0.0 for k in [(lam, t) for lam in lams for t in temps]}
        hit1 = 0
        ntok = 0
        for st in vstarts:
            x = torch.from_numpy(toks[st:st + a.seq + 1].astype(np.int64))[None]
            h = core.hidden(x[:, :-1], r=r)[0].float()      # [T,D]
            y = x[0, 1:]                                     # [T]
            T = h.shape[0]
            q = F.normalize(h, dim=-1)
            # model CE in chunks
            logp_model = []
            for i in range(0, T, 64):
                lg = core.logits(h[i:i + 64]).float()
                lp = F.log_softmax(lg, -1)
                logp_model.append(lp.gather(-1, y[i:i + 64, None])[:, 0])
            logp_model = torch.cat(logp_model)
            ce_model_all += float(-logp_model.mean()) * T
            # retrieval in chunks of queries
            knn_lp = {t: [] for t in temps}
            h1 = 0
            for i in range(0, T, 64):
                sim = q[i:i + 64] @ keys.t()                 # [c,N]
                top, idx = torch.topk(sim, a.topk, dim=-1)
                vv = vals[idx]                                # [c,k]
                yy = y[i:i + 64, None]
                hit = (vv[:, 0] == y[i:i + 64]).float().sum().item()
                h1 += hit
                for t in temps:
                    w = torch.softmax(top / t, -1)
                    pk = (w * (vv == yy).float()).sum(-1).clamp_min(0)
                    knn_lp[t].append(torch.log(pk.clamp_min(1e-12)))
            ntok += T
            hit1 += h1
            for t in temps:
                kl = torch.cat(knn_lp[t])
                for lam in lams:
                    if lam == 0:
                        ce_combo[(lam, t)] += float(-logp_model.sum())
                    else:
                        pm = logp_model.exp()
                        pk = kl.exp()
                        ce = -torch.log((1 - lam) * pm + lam * pk + 1e-12)
                        ce_combo[(lam, t)] += float(ce.sum())
        out = {"source": src_name, "store_tokens": len(keys), "val_tokens": ntok,
               "model_ce": round(ce_model_all / ntok, 4), "knn_top1_hit": round(hit1 / ntok, 4),
               "grid": {}}
        for (lam, t), v in ce_combo.items():
            if lam == 0: continue
            out["grid"][f"lam{lam}_T{t}"] = round(v / ntok, 4)
        best = min(out["grid"].items(), key=lambda kv: kv[1])
        out["best"] = {"cfg": best[0], "ce": best[1], "delta": round(best[1] - out["model_ce"], 4)}
        res[src_name] = out
        print(src_name, json.dumps({k: v for k, v in out.items() if k != "grid"}), "best", best, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
