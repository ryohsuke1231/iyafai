"""X-WGM-1 (2026-12-24): Working Graph core vs MHA vs PKRA on an attribute / link / overwrite / multi-hop task.

Program: statements [name, attr, value, SEP] in random order (names are random entity tokens; value is a literal or
another name for link attrs 'owner'/'friend'); some statements are later overwritten (last write wins).
Query: [Q, name, a1, ..., ak, ANS] -> literal value of name.a1...ak (a1..a(k-1) are link attrs).

Name tokens use FROZEN random embeddings shared by all models (= surface identity code), so names never seen in
training (pool B) are still distinguishable. Splits: train-like, novel names, more objects, 3 hops, heavy overwrite.

WG (working graph): every position i proposes an edge key bind(e[i-2], e[i-1]) with value e[i] and a learned write
gate (it must learn which positions are statements); the query walks the graph hop by hop with the SAME bind
function, plus a learned recency bias (last write wins). Query parsing (which tokens are attrs) is given to WG by
the query layout; MHA/PKRA read the same token sequence.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))  # public repo layout
from x_rel_pair import PairBlock  # noqa: E402

PAD, SEP, Q, ANS = 0, 1, 2, 3
NLIT_ATTR, NLINK = 6, 2
A0 = 4
ATTRS = list(range(A0, A0 + NLIT_ATTR + NLINK))
LIT_ATTRS, LINK_ATTRS = ATTRS[:NLIT_ATTR], ATTRS[NLIT_ATTR:]
V0 = A0 + len(ATTRS)
NVAL = 32
VALS = list(range(V0, V0 + NVAL))
N0 = V0 + NVAL
NNAME = 400
NAMES_A, NAMES_B = list(range(N0, N0 + 300)), list(range(N0 + 300, N0 + NNAME))
VOCAB = N0 + NNAME


def gen(rng, split):
    nobj = rng.randint(4, 8) if split not in ("objs12",) else 12
    hops = rng.randint(1, 2) if split != "hop3" else 3
    pool = NAMES_B if split == "novel" else NAMES_A
    objs = rng.sample(pool, nobj)
    facts = {}
    stm = []
    for o in objs:
        for a in rng.sample(LIT_ATTRS, 3):
            facts[(o, a)] = rng.choice(VALS); stm.append((o, a))
        for a in LINK_ATTRS:
            facts[(o, a)] = rng.choice([x for x in objs if x != o]); stm.append((o, a))
    rng.shuffle(stm)
    seq = []
    for o, a in stm:
        seq += [o, a, facts[(o, a)], SEP]
    pov = 0.6 if split == "overwrite" else 0.2
    for _ in range(int(len(stm) * pov)):                     # overwrites appended later: last write wins
        o, a = rng.choice(stm)
        nv = rng.choice(VALS) if a in LIT_ATTRS else rng.choice([x for x in objs if x != o])
        facts[(o, a)] = nv
        seq += [o, a, nv, SEP]
    q0 = rng.choice(objs)
    path = [rng.choice(LINK_ATTRS) for _ in range(hops - 1)] + [rng.choice(LIT_ATTRS)]
    cur = q0
    for a in path:
        cur = facts.get((cur, a))
        if cur is None:
            return gen(rng, split)
    return seq, [Q, q0] + path + [ANS], cur, len(path)


def batch(rng, B, split):
    items = [gen(rng, split) for _ in range(B)]
    T = max(len(s) + len(q) for s, q, _, _ in items)
    x = torch.full((B, T), PAD, dtype=torch.long)
    qs = torch.zeros(B, dtype=torch.long); hop = torch.zeros(B, dtype=torch.long)
    for i, (s, q, ans, h) in enumerate(items):
        x[i, :len(s) + len(q)] = torch.tensor(s + q); qs[i] = len(s); hop[i] = h
    y = torch.tensor([ans - V0 for _, _, ans, _ in items])
    pos = torch.tensor([len(s) + len(q) - 1 for s, q, _, _ in items])
    return x, qs, hop, pos, y


class Emb(nn.Module):
    """Frozen random codes for names (surface identity), learned embeddings for the rest."""
    def __init__(self, d, seed=123):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("name_code", torch.randn(NNAME, d, generator=g))
        self.tok = nn.Embedding(N0, d)

    def forward(self, x):
        isn = x >= N0
        e = self.tok(x.clamp(max=N0 - 1))
        return torch.where(isn[..., None], self.name_code[(x - N0).clamp(min=0)], e)


class MHANet(nn.Module):
    def __init__(self, d=128, layers=4, h=4, maxT=512):
        super().__init__()
        self.emb = Emb(d); self.pos = nn.Parameter(torch.randn(maxT, d) * 0.02)
        L = nn.TransformerEncoderLayer(d, h, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(L, layers)
        self.norm = nn.LayerNorm(d); self.head = nn.Linear(d, NVAL)

    def forward(self, x, qs, hop, pos):
        T = x.shape[1]
        h = self.emb(x) + self.pos[:T][None]
        cm = torch.triu(torch.full((T, T), float("-inf")), 1)
        h = self.enc(h, mask=cm, src_key_padding_mask=(x == PAD))
        return self.head(self.norm(h)[torch.arange(len(x)), pos])


class PKRANet(nn.Module):
    def __init__(self, d=128, layers=3, h=4, maxT=512):
        super().__init__()
        self.emb = Emb(d); self.pos = nn.Parameter(torch.randn(maxT, d) * 0.02)
        self.blocks = nn.ModuleList([PairBlock(d, h, strict=True) for _ in range(layers)])
        self.norm = nn.LayerNorm(d); self.head = nn.Linear(d, NVAL)

    def forward(self, x, qs, hop, pos):
        h = self.emb(x) + self.pos[:x.shape[1]][None]
        m = x != PAD
        for b in self.blocks:
            h = b(h, m)
        return self.head(self.norm(h)[torch.arange(len(x)), pos])


class WGNet(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.d = d
        self.emb = Emb(d)
        self.bind = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.gate = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, 1))
        self.rec = nn.Parameter(torch.tensor(1.0))
        self.temp = nn.Parameter(torch.tensor(math.log(d ** 0.5)))
        self.out = nn.Linear(d, NVAL)

    def key(self, a, b):
        return self.bind(torch.cat([a, b, a * b], -1))

    def forward(self, x, qs, hop, pos):
        B, T = x.shape
        e = self.emb(x)
        z = torch.zeros(B, 2, self.d)
        ep = torch.cat([z, e], 1)                                 # ep[:, i+2] = e[:, i]
        k = self.key(ep[:, :T], ep[:, 1:T + 1])                   # key at i from (i-2, i-1)
        g = F.logsigmoid(self.gate(torch.cat([ep[:, :T], ep[:, 1:T + 1], e], -1))).squeeze(-1)
        idx = torch.arange(T)
        ok = (idx[None] >= 2) & (idx[None] < qs[:, None])         # only statement region
        recency = self.rec * idx[None].float() / T
        bias = (g + recency).masked_fill(~ok, -1e9)
        cur = e[torch.arange(B), qs + 1]                          # query subject identity
        H = int(hop.max())
        res = torch.zeros(B, self.d)
        for t in range(H):
            a = e[torch.arange(B), (qs + 2 + t).clamp(max=T - 1)]
            q = self.key(cur, a)
            sc = (k @ q[..., None]).squeeze(-1) / self.temp.exp() + bias
            v = torch.softmax(sc, -1)[..., None].mul(e).sum(1)
            done = (t == hop - 1)
            res = torch.where(done[:, None], v, res)
            cur = v
        return self.out(res)


class WGLNet(WGNet):
    """WG that also learns the query walk: reads the query tokens one by one (no given attr positions); per token a
    learned 'set' gate (start from this token's identity) and 'hop' gate (follow the edge bind(cur, token))."""
    def __init__(self, d=128):
        super().__init__(d)
        self.sg = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 2))

    def forward(self, x, qs, hop, pos):
        B, T = x.shape
        e = self.emb(x)
        z = torch.zeros(B, 2, self.d)
        ep = torch.cat([z, e], 1)
        k = self.key(ep[:, :T], ep[:, 1:T + 1])
        g = F.logsigmoid(self.gate(torch.cat([ep[:, :T], ep[:, 1:T + 1], e], -1))).squeeze(-1)
        idx = torch.arange(T)
        ok = (idx[None] >= 2) & (idx[None] < qs[:, None])
        bias = (g + self.rec * idx[None].float() / T).masked_fill(~ok, -1e9)
        cur = torch.zeros(B, self.d)
        L = int((pos - qs).max()) + 1
        ar = torch.arange(B)
        for t in range(L):
            ti = (qs + t).clamp(max=T - 1)
            et = e[ar, ti]
            live = (qs + t <= pos)[:, None].float()
            sh = torch.sigmoid(self.sg(torch.cat([et, cur], -1)))
            sset, shop = sh[:, :1], sh[:, 1:]
            q = self.key(cur, et)
            sc = (k @ q[..., None]).squeeze(-1) / self.temp.exp() + bias
            rd = torch.softmax(sc, -1)[..., None].mul(e).sum(1)
            new = sset * et + (1 - sset) * (shop * rd + (1 - shop) * cur)
            cur = live * new + (1 - live) * cur
        return self.out(cur)


@torch.no_grad()
def evaluate(m, n=256):
    m.eval(); r = {}
    for sp in ["train", "novel", "objs12", "hop3", "overwrite"]:
        rng = random.Random(1000 + hash(sp) % 1000); c = 0
        for _ in range(n // 64):
            x, qs, hop, pos, y = batch(rng, 64, sp)
            c += (m(x, qs, hop, pos).argmax(-1) == y).sum().item()
        r[sp] = round(c / (n // 64 * 64), 3)
    m.train(); return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mha", "pkra", "wg", "wgl"], required=True)
    ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--threads", type=int, default=3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    m = {"mha": MHANet, "pkra": PKRANet, "wg": WGNet, "wgl": WGLNet}[a.model]()
    npar = sum(p.numel() for p in m.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    rng = random.Random(a.seed); t0 = time.time(); log = open(os.path.join(a.out, "log.jsonl"), "w")
    print(a.model, "params", npar, flush=True)
    first90 = None
    for step in range(1, a.steps + 1):
        x, qs, hop, pos, y = batch(rng, a.batch, "train")
        loss = F.cross_entropy(m(x, qs, hop, pos), y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate(m)
            if first90 is None and r["train"] >= 0.9:
                first90 = step
            rec = {"step": step, "loss": round(loss.item(), 4), "sec": round(time.time() - t0), **r}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
    json.dump({"model": a.model, "params": npar, "first90": first90, "final": r}, open(os.path.join(a.out, "result.json"), "w"))
    print("first90", first90, flush=True)


if __name__ == "__main__":
    main()
