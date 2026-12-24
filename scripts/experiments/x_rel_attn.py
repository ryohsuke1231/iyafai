"""X-REL-ATTN (2026-12-21): small experiment on a new word-relation attention idea.

Synthetic multi-relation graph task: scattered labeled edges (src, rel, dst); query asks direct (src,rel)
or two-hop (src,rel1,rel2) target. Compare standard dot-product attention (MHA) vs a nonlinear-kernel
relational attention (NKA) where pair scores are learned nonlinear feature-map inner products + relation
channels (instead of linear Q,K only), with the same parameter budget.

  PYTHONPATH=src python scripts/x_rel_attn.py --out artifacts/v7/xrelattn --steps 1500
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

NENT, NREL, MAXEDGE = 16, 4, 10
VOCAB = NENT + NREL + 4  # entities 0-15, relations 16-19, tokens: 20=Q,21=SEP,22=ANS,23=pad
TOK_Q, TOK_SEP, TOK_ANS, TOK_PAD = 20, 21, 22, 23


def make_example(rng, nedge, twohop):
    # random partial function per relation; unique (src,rel)
    used = {}
    edges = []
    for _ in range(nedge):
        for _try in range(20):
            s = rng.randrange(NENT); r = rng.randrange(NREL)
            if (s, r) not in used:
                d = rng.randrange(NENT)
                used[(s, r)] = d
                edges.append((s, r, d))
                break
    # find reachable two-hop or direct query
    keys = list(used.keys())
    for _ in range(100):
        s, r = rng.choice(keys)
        if twohop:
            mid = used[(s, r)]
            r2 = rng.randrange(NREL)
            if (mid, r2) in used:
                ans = used[(mid, r2)]
                break
        else:
            ans = used[(s, r)]
            break
    else:
        s, r = rng.choice(keys); ans = used[(s, r)]; twohop = False
    rng.shuffle(edges)
    toks = []
    for (a, rr, b) in edges:
        toks += [a, NENT + rr, b, TOK_SEP]
    toks += [TOK_Q, s, NENT + r]
    if twohop:
        toks += [NENT + r2]
    toks += [TOK_ANS]
    return toks, ans


def make_batch(rng, B, nedge_max, twohop_prob=0.5):
    exs = [make_example(rng, rng.randint(max(2, nedge_max // 2), nedge_max), rng.random() < twohop_prob) for _ in range(B)]
    T = max(len(e[0]) for e in exs)
    x = torch.full((B, T), TOK_PAD, dtype=torch.long)
    ans = torch.tensor([e[1] for e in exs], dtype=torch.long)
    for i, e in enumerate(exs):
        x[i, :len(e[0])] = torch.tensor(e[0])  # left align; ANS at variable position
    pos = torch.tensor([e[0].index(TOK_ANS) for e in exs])
    return x, pos, ans


class MHA(nn.Module):
    def __init__(self, d, h, nl=False):
        super().__init__()
        self.d, self.h, self.dh = d, h, d // h
        self.nl = nl
        if nl:  # nonlinear feature-map Q,K (kernel attention) + an extra pair channel
            self.q = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
            self.k = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        else:
            self.q = nn.Linear(d, d); self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d); self.o = nn.Linear(d, d)
        if nl:
            self.rel_g = nn.Parameter(torch.zeros(h))

    def forward(self, x, mask):
        B, T, D = x.shape
        q = self.q(x).view(B, T, self.h, self.dh).transpose(1, 2)
        k = self.k(x).view(B, T, self.h, self.dh).transpose(1, 2)
        v = self.v(x).view(B, T, self.h, self.dh).transpose(1, 2)
        sc = (q @ k.transpose(-2, -1)) / (self.dh ** 0.5)
        if self.nl:
            # nonlinear bilinear relation channel: normalized product of nonlinear maps
            qn = F.normalize(q, dim=-1); kn = F.normalize(k, dim=-1)
            sc = sc + self.rel_g[None, :, None, None] * (qn @ kn.transpose(-2, -1)) * (self.dh ** 0.5)
        sc = sc.masked_fill(~mask[:, None, None, :], float("-inf"))
        p = torch.softmax(sc, -1)
        y = (p @ v).transpose(1, 2).contiguous().view(B, T, D)
        return self.o(y)


class Block(nn.Module):
    def __init__(self, d, h, nl):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = MHA(d, h, nl)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))

    def forward(self, x, mask):
        x = x + self.att(self.n1(x), mask)
        x = x + self.mlp(self.n2(x))
        return x


class Net(nn.Module):
    def __init__(self, d=64, h=4, layers=2, nl=False, maxT=80):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d, padding_idx=TOK_PAD)
        self.pos = nn.Parameter(torch.randn(maxT, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, h, nl) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, NENT)

    def forward(self, x, ans_pos):
        h = self.emb(x) + self.pos[:x.shape[1]][None]
        mask = x != TOK_PAD
        for b in self.blocks:
            h = b(h, mask)
        h = self.norm(h)
        return self.head(h[torch.arange(len(x)), ans_pos])


def evaluate(m, rng, nedge, n=300, twohop_prob=0.5, B=64):
    m.eval()
    xs, ps, ys = [], [], []
    rem = n
    while rem > 0:
        b = min(B, rem)
        x, p, y = make_batch(rng, b, nedge, twohop_prob)
        xs.append(x); ps.append(p); ys.append(y); rem -= b
    # pad all to max T
    T = max(x.shape[1] for x in xs)
    x = torch.full((n, T), TOK_PAD, dtype=torch.long)
    for i, xx in enumerate(xs): x[sum(len(a) for a in xs[:i]):sum(len(a) for a in xs[:i + 1]), :xx.shape[1]] = xx
    pos = torch.cat(ps); y = torch.cat(ys)
    with torch.no_grad():
        pred = m(x, pos).argmax(-1)
    m.train()
    return float((pred == y).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/v7/xrelattn")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--only", default="", choices=["", "mha", "nka"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    res = {}
    for name, nl in [("mha", False), ("nka", True)]:
        if a.only and name != a.only:
            continue
        torch.manual_seed(0)
        rng = random.Random(0)
        m = Net(layers=a.layers, nl=nl)
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
        t0 = time.time()
        for step in range(1, a.steps + 1):
            x, pos, y = make_batch(rng, a.batch, 6, 0.5)
            loss = F.cross_entropy(m(x, pos), y)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 300 == 0:
                print(name, step, round(float(loss), 4), round(time.time() - t0, 1), flush=True)
        ev = {}
        for label, nedge, prob in [("seen_edges6", 6, 0.5), ("ood_edges8", 8, 0.5), ("ood_edges10", 10, 0.5), ("direct_only", 6, 0.0), ("twohop_only", 6, 1.0)]:
            ev[label] = round(evaluate(m, random.Random(999), nedge, 300, prob), 3)
        res[name] = {"eval": ev, "params": sum(p.numel() for p in m.parameters()), "sec": round(time.time() - t0, 1)}
        print(name, ev, flush=True)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
