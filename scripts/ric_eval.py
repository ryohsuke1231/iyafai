"""Evaluate a checkpoint on RIC val windows (scripts/ric_build.py): next-token loss on target positions >= Q
(after the retrieval query) in three input modes:
  plain : target window only (no retrieval)
  ric   : K retrieved chunks + target window
  shuf  : chunks retrieved for ANOTHER window + target window (format without relevance)
  prev  : the source's own preceding tokens (same length as the retrieved part) + target window
          (= "more context" without foreign knowledge)
Per source as well. Prints one JSON line.

  python3 scripts/ric_eval.py --ckpt runs/ric_N/ckpt.pt --ric work/ric [--n 1000]
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from iyafai.v4.core import Core, CoreConfig          # noqa: E402


def load(ck, dev):
    s = torch.load(ck, map_location="cpu", weights_only=False)
    cfg = CoreConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in s["cfg"].items()})
    core = Core(cfg)
    core.load_state_dict(s["core"], strict=False)
    ar = s.get("args", {}) or {}
    if cfg.ternary and ar.get("ternary_from", 0) > 0:      # lm.py trains full precision until ternary_from x total
        total = int(ar["tokens"] // (ar["batch"] * ar["seq"] * ar["accum"]))
        on = s["step"] >= int(ar["ternary_from"] * total)
        from iyafai.v4.layers import Lin
        for m in core.modules():
            if isinstance(m, Lin):
                m.ternary = m.ternary and on
    return core.to(dev).eval(), s.get("step")


@torch.no_grad()
def tok_loss(core, x, dev):
    """x (B, L) int64 -> per-token CE (B, L-1) for predicting x[:,1:]."""
    x = x.to(dev)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
        h = core.hidden(x[:, :-1])
    out = []
    for i in range(0, h.shape[1], 512):
        lg = core.logits(h[:, i:i + 512]).float()
        out.append(F.cross_entropy(lg.transpose(1, 2), x[:, 1 + i:1 + i + 512], reduction="none"))
    return torch.cat(out, 1).cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ric", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    X = np.load(os.path.join(a.ric, f"{a.split}_tok.npy"), mmap_mode="r")
    M = np.load(os.path.join(a.ric, f"{a.split}_mask.npy"), mmap_mode="r")
    info = json.load(open(os.path.join(a.ric, f"{a.split}_info.json")))
    ts, Q = info["tstart"], info["Q"]
    n = min(a.n, X.shape[0])
    core, step = load(a.ckpt, a.device)
    imeta = json.load(open(os.path.join(a.ric, "index.json")))
    srcs = {n: np.memmap(os.path.join(imeta["data"], f"{n}.u16"), np.uint16, "r") for n in set(info["src"])}
    sums = {m: defaultdict(float) for m in ("plain", "ric", "shuf", "prev")}
    cnts = defaultdict(float)
    for b in range(0, n, a.batch):
        idx = np.arange(b, min(n, b + a.batch))
        x = torch.from_numpy(X[idx].astype(np.int64))
        m = torch.from_numpy(M[idx].astype(np.float32))
        w = m[:, ts + Q + 1:]                                   # weights of predicted target positions >= Q
        xs = x.clone()
        xs[:, :ts] = torch.from_numpy(X[(idx + 1) % n][:, :ts].astype(np.int64))
        xp = x.clone()
        for i, r in enumerate(idx):
            st = info["start"][r]
            if st >= ts:
                xp[i, :ts] = torch.from_numpy(srcs[info["src"][r]][st - ts:st].astype(np.int64))
            else:
                xp[i, :ts] = x[i, :ts]                          # (rare) no preceding text: keep retrieval
        res = {"prev": tok_loss(core, xp, a.device)[:, ts + Q:],
               "ric": tok_loss(core, x, a.device)[:, ts + Q:],
               "shuf": tok_loss(core, xs, a.device)[:, ts + Q:],
               "plain": tok_loss(core, x[:, ts:], a.device)[:, Q:]}
        for i, r in enumerate(idx):
            src = info["src"][r]
            for k in ("all", src):
                cnts[k] += float(w[i].sum())
                for mo, L in res.items():
                    sums[mo][k] += float((L[i] * w[i]).sum())
    out = {"ckpt": a.ckpt, "step": step, "tag": a.tag, "n": n}
    for mo in sums:
        out[mo] = {k: round(sums[mo][k] / max(1, cnts[k]), 4) for k in sorted(cnts, key=lambda z: (z != "all", z))}
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
