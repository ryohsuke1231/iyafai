"""X-REL-PAIR-W (2026-12-21): windowed / non-adjacent PKRA extension.

Synthetic gapped relation task: edges are [src, SEP, rel, dst, SEP]; queries are [Q, src, SEP, rel, ANS].
Matching a query to an edge requires matching the NON-ADJACENT pair (src, rel) at distance 2 (adjacent pairs
(SEP,rel) are ambiguous across edges). Compare adjacent-pair PKRA (W=1), windowed PKRA (W=2), and MHA.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from x_rel_attn import NENT, NREL, Net, TOK_Q, TOK_SEP, TOK_ANS, TOK_PAD, VOCAB, evaluate as _old_eval

# reuse token ids; use SEP (21) as filler between src and rel


def make_example(rng, nedge, twohop):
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
    keys = list(used.keys())
    for _ in range(100):
        s, r = rng.choice(keys)
        if twohop:
            mid = used[(s, r)]; r2 = rng.randrange(NREL)
            if (mid, r2) in used:
                ans = used[(mid, r2)]; break
        else:
            ans = used[(s, r)]; break
    else:
        s, r = rng.choice(keys); ans = used[(s, r)]; twohop = False
    rng.shuffle(edges)
    toks = []
    for (a, rr, b) in edges:
        toks += [a, TOK_SEP, NENT + rr, b, TOK_SEP]
    toks += [TOK_Q, s, TOK_SEP, NENT + r]
    if twohop:
        toks += [TOK_SEP, NENT + r2]
    toks += [TOK_ANS]
    return toks, ans


def make_batch(rng, B, nedge_max, twohop_prob=0.5):
    exs = [make_example(rng, rng.randint(max(2, nedge_max // 2), nedge_max), rng.random() < twohop_prob) for _ in range(B)]
    T = max(len(e[0]) for e in exs)
    x = torch.full((B, T), TOK_PAD, dtype=torch.long)
    ans = torch.tensor([e[1] for e in exs], dtype=torch.long)
    pos = torch.tensor([e[0].index(TOK_ANS) for e in exs])
    for i, e in enumerate(exs):
        x[i, :len(e[0])] = torch.tensor(e[0])
    return x, pos, ans


class WPairBlock(nn.Module):
    def __init__(self, d, h, window=2):
        super().__init__()
        self.d, self.h, self.window = d, h, window
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
        self.pk = nn.ModuleList([nn.Sequential(nn.Linear(3 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d)) for _ in range(window)])
        self.po = nn.ModuleList([nn.Linear(d, d) for _ in range(window)])
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d); self.o = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.pg = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, mask):
        B, T, D = x.shape
        hn = self.n1(x)
        out = torch.zeros_like(x)
        for si, s in enumerate(range(1, self.window + 1)):
            if T <= s + 1:
                continue
            L = T - s
            valid = mask[:, :L] & mask[:, s:]
            pkey = self.pk[si](torch.cat([hn[:, :L], hn[:, s:], hn[:, :L] * hn[:, s:]], -1))
            pval = torch.zeros_like(pkey)
            if T >= s + 2:
                pval[:, :T - s - 1] = hn[:, s + 1:]
            sc = (pkey @ pkey.transpose(1, 2)) / (D ** 0.5)
            idx = torch.arange(L, device=x.device)
            causal = idx[:, None] >= (idx[None, :] + 1)
            vcols = causal[None] & valid[:, None, :]
            sc = sc.masked_fill(~vcols, -1e9)
            att = torch.softmax(sc, -1) * vcols.float()
            rel = (att @ pval) * valid[..., None]
            tmp = torch.zeros_like(x)
            tmp[:, s:] = self.po[si](rel)
            out = out + tmp
        x = x + self.pg * out
        hh = self.n2(x)
        q = self.q(hh).view(B, T, self.h, D // self.h).transpose(1, 2)
        k = self.k(hh).view(B, T, self.h, D // self.h).transpose(1, 2)
        v = self.v(hh).view(B, T, self.h, D // self.h).transpose(1, 2)
        sc2 = (q @ k.transpose(-2, -1)) / ((D // self.h) ** 0.5)
        cm = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        sc2 = sc2.masked_fill(~cm[None, None], float("-inf")).masked_fill(~mask[:, None, None, :], float("-inf"))
        p2 = torch.softmax(sc2, -1)
        y = (p2 @ v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o(y)
        return x + self.mlp(x)


class WNet(nn.Module):
    def __init__(self, d=64, h=4, layers=2, window=2, maxT=120):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d, padding_idx=TOK_PAD)
        self.pos = nn.Parameter(torch.randn(maxT, d) * 0.02)
        self.blocks = nn.ModuleList([WPairBlock(d, h, window) for _ in range(layers)])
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
    m.eval(); xs, ps, ys = [], [], []
    rem = n
    while rem > 0:
        b = min(B, rem)
        x, p, y = make_batch(rng, b, nedge, twohop_prob)
        xs.append(x); ps.append(p); ys.append(y); rem -= b
    T = max(x.shape[1] for x in xs)
    x = torch.full((n, T), TOK_PAD, dtype=torch.long)
    off = 0
    for xx in xs:
        x[off:off + len(xx), :xx.shape[1]] = xx; off += len(xx)
    pos = torch.cat(ps); y = torch.cat(ys)
    with torch.no_grad():
        pred = m(x, pos).argmax(-1)
    m.train()
    return float((pred == y).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/v7/xrelpairw")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    res = {}
    for name, kind, window in [("mha", "mha", 1), ("w1", "w", 1), ("w2", "w", 2)]:
        torch.manual_seed(0); rng = random.Random(0)
        m = Net() if kind == "mha" else WNet(window=window)
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
        t0 = time.time()
        for step in range(1, a.steps + 1):
            x, pos, y = make_batch(rng, a.batch, 6, 0.5)
            loss = F.cross_entropy(m(x, pos), y)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 2000 == 0:
                print(name, step, round(float(loss), 4), round(time.time() - t0, 1), flush=True)
        ev = {}
        for label, nedge, prob in [("seen6", 6, 0.5), ("ood8", 8, 0.5), ("ood10", 10, 0.5), ("direct", 6, 0.0), ("twohop", 6, 1.0)]:
            ev[label] = round(evaluate(m, random.Random(999), nedge, 200, prob), 3)
        res[name] = {"eval": ev, "params": sum(p.numel() for p in m.parameters()), "sec": round(time.time() - t0, 1)}
        print(name, ev, flush=True)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
