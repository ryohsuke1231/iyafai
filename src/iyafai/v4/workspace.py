"""A7 global workspace + E-WS (long-horizon consistency).

Workspace: n slots (goal / plan / focus). After every segment the slots read the segment's hidden states
(cross-attention, gated update: kept until replaced) and are broadcast to every block as the apical input of the
dendritic MLPs for the next segment. Long inputs are processed in segments; across segments only the fast-weight
state and the workspace carry over (attention caches are dropped: bounded context, like the device setting).

E-WS task: "Goal code: <5 digits>." + many unrelated documents + "What is the goal code?" -> answer.
Compare: core alone (fast weights only) vs core + workspace, at growing filler length.

  PYTHONPATH=src .venv/bin/python -m iyafai.v4.workspace --out artifacts/v4/ws/r1 --minutes 60
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cart_data as cd
from .cart import Vocab
from .core import Core, CoreConfig, fast_state, count_params
from .layers import RMSNorm


class Workspace(nn.Module):
    def __init__(self, d: int, d_ap: int, n: int = 8, heads: int = 4):
        super().__init__()
        self.init = nn.Parameter(torch.randn(n, d) * 0.02)
        self.norm = RMSNorm(d)
        self.read = nn.MultiheadAttention(d, heads, batch_first=True)
        self.gate = nn.Linear(2 * d, d)
        self.out = nn.Linear(d, d_ap)

    def start(self, B):
        return self.init[None].expand(B, -1, -1)

    def update(self, slots, h):
        u = self.read(self.norm(slots), h, h, need_weights=False)[0]
        g = torch.sigmoid(self.gate(torch.cat([slots, u], -1)))
        return slots * (1 - g) + u * g

    def broadcast(self, slots):
        return self.out(slots.mean(1, keepdim=True))           # (B,1,d_ap)


def run_segments(core, ws, x, seg: int):
    """x: (B,T) -> hidden (B,T,d). Segments of length seg; carries fast state (+ workspace if ws)."""
    B, T = x.shape
    st, slots, hs = None, (ws.start(B) if ws is not None else None), []
    for i in range(0, T, seg):
        ap = ws.broadcast(slots) if ws is not None else None
        h, st = core.hidden(x[:, i:i + seg], state=st, apical=ap, return_state=True, drop_attn_cache=True)
        st = fast_state(st)
        if ws is not None:
            slots = ws.update(slots, h)
        hs.append(h)
    return torch.cat(hs, 1)


def make(rng, voc, n_fill):
    code = "".join(str(rng.randint(0, 9)) for _ in range(5))
    head = voc.enc(f"Goal code: {code}.\n")
    fill = []
    for _ in range(n_fill):
        s = cd.sample(rng, 1)
        fill += voc.enc(s["docs"][0] + "\n")
    q = voc.enc("What is the goal code?\nA:")
    a = voc.enc(" " + code + "\n")
    return head + fill + q, a


def batch(rng, voc, B, n_fill, seg):
    xs = [make(rng, voc, n_fill) for _ in range(B)]
    L = max(len(p) + len(a) for p, a in xs)
    L = (L + seg - 1) // seg * seg
    x = torch.zeros(B, L, dtype=torch.long)
    w = torch.zeros(B, L)
    for i, (p, a) in enumerate(xs):            # right-align so the answer ends the sequence; pad on the left
        s = p + a
        x[i, L - len(s):] = torch.tensor(s)
        w[i, L - len(a):] = 1.0
    return x, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ws", type=int, default=1, help="1 = with workspace, 0 = fast weights only")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--seg", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    r = random.Random(1)
    texts = [f"Goal code: {i}.\n" for i in range(10)] + ["What is the goal code?\nA:", "\n"] + \
        [str(i) for i in range(100)] + [" " + str(i) for i in range(10)]
    for _ in range(3000):
        texts += cd.sample(r, 1)["docs"]
    voc = Vocab().build(texts)
    d_ap = args.d if args.ws else 0
    core = Core(CoreConfig(vocab=len(voc), d=args.d, heads=4, prelude="DD", core="AD", coda="DD", d_ap=d_ap)).to(args.device)
    ws = Workspace(args.d, d_ap).to(args.device) if args.ws else None
    params = list(core.parameters()) + (list(ws.parameters()) if ws else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    print(f"params {sum(p.numel() for p in params)/1e6:.2f}M ws={args.ws}", flush=True)
    rng, t0, step, n_fill = random.Random(0), time.time(), 0, 1
    while time.time() - t0 < args.minutes * 60:
        x, w = batch(rng, voc, args.batch, rng.randint(0, n_fill), args.seg)
        x, w = x.to(args.device), w.to(args.device)
        core.new_step()
        h = run_segments(core, ws, x[:, :-1], args.seg)
        lg = core.logits(h).float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="none").view_as(w[:, 1:])
        loss = (ce * w[:, 1:]).sum() / w[:, 1:].sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        if step % 50 == 0:
            rec = {"step": step, "min": round((time.time() - t0) / 60, 1), "loss": round(loss.item(), 4), "n_fill": n_fill}
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if loss.item() < 0.3 and n_fill < 12:         # curriculum on distance
                n_fill += 1
        if step % 1000 == 0:
            core.eval()
            res = {}
            with torch.no_grad():
                for nf in (1, 4, 8, 12):
                    g = random.Random(99)
                    hits = []
                    for _ in range(4):
                        x, w = batch(g, voc, 25, nf, args.seg)
                        x, w = x.to(args.device), w.to(args.device)
                        h = run_segments(core, ws, x[:, :-1], args.seg)
                        pred = core.logits(h).argmax(-1)
                        ok = ((pred == x[:, 1:]) | (w[:, 1:] == 0)).all(1)
                        hits += ok.float().tolist()
                    res[f"fill{nf}"] = round(sum(hits) / len(hits), 3)
            core.train()
            print({"step": step, "eval": res}, flush=True)
            log.write(json.dumps({"step": step, "eval": res}) + "\n")
            log.flush()
    print("done", flush=True)


if __name__ == "__main__":
    main()
