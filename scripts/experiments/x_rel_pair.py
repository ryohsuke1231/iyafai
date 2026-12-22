"""X-REL-PAIR (2026-12-21): Pair-Key Relational Attention (PKRA) experiment on the synthetic multi-relation
graph task of x_rel_attn.

Idea beyond standard attention: in addition to token-level QK attention, build a *pair stream* of adjacent
token pairs (i, i+1): pair_key = MLP([h_i, h_{i+1}, h_i*h_{i+1}]) and pair_value = h_{i+2} (the token that
follows the pair). Pair-to-pair causal attention retrieves the value associated with a matching pair (a typed
word-pair relation) and writes it back to the second token; then a normal token MHA/MLP propagates it.

Compare with the standard MHA baseline from x_rel_attn at equal steps.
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
from x_rel_attn import Net, make_batch, evaluate, TOK_PAD, VOCAB, NENT


class PairBlock(nn.Module):
    def __init__(self, d, h, strict=False):
        super().__init__()
        self.d, self.h, self.strict = d, h, strict
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.pk = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.po = nn.Linear(d, d)
        # normal causal token attention
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d); self.o = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.pg = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, mask):
        B, T, D = x.shape
        h = self.n1(x)
        # pair stream over adjacent valid tokens
        valid = mask
        pvalid = valid[:, :-1] & valid[:, 1:]  # [B,T-1]
        # pair keys from token h
        pkey_in = torch.cat([h[:, :-1], h[:, 1:], h[:, :-1] * h[:, 1:]], -1)
        pk = self.pk(pkey_in)  # [B,T-1,D]
        # pair value = token after the pair (+2); last pair zero; mask invalid
        pv = torch.zeros_like(pk)
        if T >= 3:
            pv[:, :-1] = h[:, 2:]
        # pair-to-pair causal attention: pair i attends to pair j<=i
        L = T - 1
        sc = (pk @ pk.transpose(1, 2)) / (D ** 0.5)  # [B,L,L]
        idx = torch.arange(L, device=x.device)
        if self.strict:
            # strict causality: query pair i may only attend past pairs j < i, and only keys with a following token
            causal = idx[:, None] >= (idx[None, :] + 1)
            key_valid = pvalid & (idx[None, :] <= (T - 3))
            key_ok = causal[None] & key_valid[:, None, :]
            sc = sc.masked_fill(~key_ok, -1e9)
            att = torch.softmax(sc.float(), -1).to(x.dtype) * key_ok.to(x.dtype)
        else:
            causal = idx[:, None] >= idx[None, :]
            sc = sc.masked_fill(~causal[None], float("-inf"))
            sc = sc.masked_fill(~pvalid[:, None, :], float("-inf"))
            att = torch.softmax(sc, -1)
            key_valid = pvalid
        rel = att @ pv  # [B,L,D]
        rel = rel * pvalid[..., None]
        out = torch.zeros(B, T, D, device=x.device, dtype=x.dtype)
        out[:, 1:] = self.po(rel)
        x = x + self.pg * out
        # token causal self-attention
        hh = self.n2(x)
        q = self.q(hh).view(B, T, self.h, D // self.h).transpose(1, 2)
        k = self.k(hh).view(B, T, self.h, D // self.h).transpose(1, 2)
        v = self.v(hh).view(B, T, self.h, D // self.h).transpose(1, 2)
        sc2 = (q @ k.transpose(-2, -1)) / ((D // self.h) ** 0.5)
        cm = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        sc2 = sc2.masked_fill(~cm[None, None], float("-inf"))
        sc2 = sc2.masked_fill(~valid[:, None, None, :], float("-inf"))
        p2 = torch.softmax(sc2, -1)
        y = (p2 @ v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o(y)
        x = x + self.mlp(x)
        return x


class PairNet(nn.Module):
    def __init__(self, d=64, h=4, layers=2, maxT=80, strict=False):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d, padding_idx=TOK_PAD)
        self.pos = nn.Parameter(torch.randn(maxT, d) * 0.02)
        self.blocks = nn.ModuleList([PairBlock(d, h, strict=strict) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, NENT)

    def forward(self, x, ans_pos):
        h = self.emb(x) + self.pos[:x.shape[1]][None]
        mask = x != TOK_PAD
        for b in self.blocks:
            h = b(h, mask)
        h = self.norm(h)
        return self.head(h[torch.arange(len(x)), ans_pos])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="artifacts/v7/xrelpair")
    ap.add_argument("--strict", action="store_true", help="exclude self-pair and pairs without a valid following token")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    res = {}
    for name, cls in [("pair", PairNet)]:
        torch.manual_seed(0); rng = random.Random(0)
        m = cls(strict=a.strict)
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
        t0 = time.time()
        for step in range(1, a.steps + 1):
            x, pos, y = make_batch(rng, a.batch, 6, 0.5)
            loss = F.cross_entropy(m(x, pos), y)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 1000 == 0:
                print(name, step, round(float(loss), 4), round(time.time() - t0, 1), flush=True)
        ev = {}
        for label, nedge, prob in [("seen_edges6", 6, 0.5), ("ood_edges8", 8, 0.5), ("ood_edges10", 10, 0.5), ("direct_only", 6, 0.0), ("twohop_only", 6, 1.0)]:
            ev[label] = round(evaluate(m, random.Random(999), nedge, 300, prob), 3)
        res[name] = {"eval": ev, "params": sum(p.numel() for p in m.parameters()), "sec": round(time.time() - t0, 1), "strict": a.strict}
        print(name, ev, flush=True)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
