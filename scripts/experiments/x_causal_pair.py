"""X-CAUSAL-PAIR (2026-12-21): causal version of Pair-Key Relational Attention (PKRA) on a context-recall task.

Each example defines K random bigram mappings written as triples (a, b, c, SEP), followed by query triples
(a, b, c, SEP) that reuse some mappings. The model is caused (decoder-only) and must predict c at the query
triples from the earlier occurrence of the pair (a, b). Standard token attention has to learn a two-step
composite match; PKRA maintains pair keys (a,b) -> following hidden (c) and retrieves directly.

Compare causal MHA vs causal PKRA (same layers; PKRA adds a pair stream).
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

NTOK = 16
SEP, PAD = 16, 17
VOCAB = 18


def make_example(rng, K, nq=4):
    pairs = list({(rng.randrange(NTOK), rng.randrange(NTOK)) for _ in range(K * 2)})[:K]
    while len(pairs) < K:
        p = (rng.randrange(NTOK), rng.randrange(NTOK))
        if p not in pairs:
            pairs.append(p)
    maps = [(a, b, rng.randrange(NTOK)) for a, b in pairs]
    rng.shuffle(maps)
    toks = []
    for a, b, c in maps:
        toks += [a, b, c, SEP]
    qmaps = [rng.choice(maps) for _ in range(nq)]
    ans_pos = []
    for a, b, c in qmaps:
        base = len(toks)
        toks += [a, b, c, SEP]
        ans_pos.append(base + 2)  # token c position (predict from previous tokens at this spot)
    return toks, ans_pos


def make_batch(rng, B, K):
    exs = [make_example(rng, K) for _ in range(B)]
    T = max(len(e[0]) for e in exs)
    x = torch.full((B, T), PAD, dtype=torch.long)
    # right pad; gather answer targets and positions
    apos, ans = [], []
    for i, (toks, ap) in enumerate(exs):
        x[i, :len(toks)] = torch.tensor(toks)
        for p in ap:
            apos.append((i, p))
            ans.append(toks[p])
    return x, apos, torch.tensor(ans, dtype=torch.long)


def causal_mha(x, mask, d, h):
    B, T, D = x.shape
    q = x.view(B, T, h, D // h).transpose(1, 2)
    k = q; v = q  # placeholder replaced below
    return None


class StdBlock(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.d, self.h = d, h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d); self.o = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))

    def forward(self, x, valid):
        B, T, D = x.shape
        h = self.n1(x)
        q = self.q(h).view(B, T, self.h, D // self.h).transpose(1, 2)
        k = self.k(h).view(B, T, self.h, D // self.h).transpose(1, 2)
        v = self.v(h).view(B, T, self.h, D // self.h).transpose(1, 2)
        sc = (q @ k.transpose(-2, -1)) / ((D // self.h) ** 0.5)
        cm = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        sc = sc.masked_fill(~cm[None, None], float("-inf"))
        sc = sc.masked_fill(~valid[:, None, None, :], float("-inf"))
        p = torch.softmax(sc, -1)
        y = (p @ v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o(y)
        x = x + self.mlp(self.n2(x))
        return x


class PairCausalBlock(StdBlock):
    def __init__(self, d, h):
        super().__init__(d, h)
        self.pk = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.po = nn.Linear(d, d)
        self.pg = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, valid):
        B, T, D = x.shape
        # pair stream from current x (causal: pair i=(i,i+1), value=h_{i+2} only for keys j <= i-1)
        hn = self.n1(x)
        L = T - 1
        pair_valid = valid[:, :-1] & valid[:, 1:]
        pkey = self.pk(torch.cat([hn[:, :-1], hn[:, 1:], hn[:, :-1] * hn[:, 1:]], -1))
        pval = torch.zeros_like(pkey)
        if T >= 3:
            pval[:, :-1] = hn[:, 2:]
        sc = (pkey @ pkey.transpose(1, 2)) / (D ** 0.5)
        idx = torch.arange(L, device=x.device)
        # pair i (ending at token i+1) may query past pair j with j+2 <= i+1  => j <= i-1
        causal = idx[:, None] >= (idx[None, :] + 1)
        valid_cols = causal[None] & pair_valid[:, None, :]
        sc = sc.masked_fill(~valid_cols, -1e9)
        att = torch.softmax(sc, -1) * valid_cols.float()
        rel = (att @ pval) * pair_valid[..., None]
        out = torch.zeros(B, T, D, device=x.device, dtype=x.dtype)
        out[:, 1:] = self.po(rel)
        x = x + self.pg * out
        return super().forward(x, valid)


class Net(nn.Module):
    def __init__(self, d=64, h=4, layers=2, pair=False, maxT=96):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d, padding_idx=PAD)
        self.pos = nn.Parameter(torch.randn(maxT, d) * 0.02)
        self.blocks = nn.ModuleList([(PairCausalBlock if pair else StdBlock)(d, h) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB)

    def logits(self, x):
        h = self.emb(x) + self.pos[:x.shape[1]][None]
        valid = x != PAD
        for b in self.blocks:
            h = b(h, valid)
        return self.head(self.norm(h))


def eval_model(m, rng, K, n=300, B=64):
    m.eval(); correct = 0; tot = 0
    with torch.no_grad():
        for _ in range((n + B - 1) // B):
            b = min(B, n - tot) if False else B
            x, apos, ans = make_batch(rng, b, K)
            lg = m.logits(x)
            pred = torch.stack([lg[i, p] for i, p in apos]).argmax(-1)
            correct += int((pred == ans).sum()); tot += len(ans)
    m.train()
    return correct / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/v7/xcausalpair")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--only", default="", choices=["", "mha", "pair"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    res = {}
    for name, pair in [("mha", False), ("pair", True)]:
        if a.only and name != a.only:
            continue
        torch.manual_seed(0); rng = random.Random(0)
        m = Net(pair=pair)
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
        t0 = time.time()
        for step in range(1, a.steps + 1):
            x, apos, ans = make_batch(rng, a.batch, rng.randint(4, 8))
            lg = m.logits(x)
            pred_logits = torch.stack([lg[i, p] for i, p in apos])
            loss = F.cross_entropy(pred_logits, ans)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 1000 == 0:
                print(name, step, round(float(loss), 4), round(time.time() - t0, 1), flush=True)
        ev = {}
        for K in [6, 8, 12]:  # training K up to 8
            ev[f"K{K}"] = round(eval_model(m, random.Random(777), K, 300), 3)
        res[name] = {"eval": ev, "params": sum(p.numel() for p in m.parameters()), "sec": round(time.time() - t0, 1)}
        print(name, ev, flush=True)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
