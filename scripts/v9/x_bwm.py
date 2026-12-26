"""X-BWM-1 (12-25 night): a general Bind-Walk Memory layer inside an ordinary causal LM (LATENT_THINK_DEEP §12).

User: "math-specific is fine for math, but make it general and flexible, not a hand-made algorithm".
Unlike WG/WGL (X-WGM) nothing about the task is given: no statement region, no "key = tokens i-2,i-1", no query layout.
The layer learns from the hidden state of every position:
  write  key_i = bind(subj_i, rel_i), value_i = token identity at i (+ state), gate_i      (subj/rel/gate are learned)
  read   q_t  = bind(cur_t, rel_t) -> attend over keys of earlier positions (+ learned recency) ; hop 2: cur <- read
  out    h_t += W_o [read1, read2]  (zero-init: the LM is unchanged until the layer proves useful)
bind() is ONE shared function for writing and reading - the WG inductive bias, now with learned arguments.
Optional provenance loss (self-supervised, any text): when the next token already occurred earlier, the read should
land on such an earlier occurrence (explicit induction supervision; law 2: added mechanisms die without an aux signal).

Training = plain next-token LM on a mixture of 3 surface-varied tasks (names are frozen random codes -> novel names):
  attr  : entity attributes and links in 3 phrasings, overwrites, multi-hop questions
  prog  : variable assignments "x = 3 . y = x plus 2 ." -> "x ? =" (values mod 10)
  dlg   : a conversation where people move/change things in different phrasings -> "where n ? ="
Eval: answer accuracy per task on train-like / novel names / longer / heavy overwrite / 3 hops.

  python scripts/v9/x_bwm.py --arm bwm_prov --steps 8000 --out artifacts/v9/xbwm_prov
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

WORDS = ["<pad>", ".", "?", "=", "of", "is", "has", "the", "as", "moved", "to", "now", "lives", "in", "where", "plus",
         "minus", "set", "says", "and", "then", "goes", "back", "who", "owns"]
W = {w: i for i, w in enumerate(WORDS)}
ATTRS = ["color", "size", "pet", "food", "job", "tool"]
LINKS = ["owner", "friend"]
A0 = len(WORDS); AT = {a: A0 + i for i, a in enumerate(ATTRS + LINKS)}
V0 = A0 + len(ATTRS) + len(LINKS); NVAL = 24                       # literal values
C0 = V0 + NVAL; NCITY = 12                                          # cities
D0 = C0 + NCITY                                                     # digits 0-9
N0 = D0 + 10; NNAME = 400
NAMES_A, NAMES_B = list(range(N0, N0 + 300)), list(range(N0 + 300, N0 + NNAME))
VOCAB = N0 + NNAME
PAD = 0


def attr_task(rng, split):
    pool = NAMES_B if split == "novel" else NAMES_A
    nobj = 10 if split == "long" else rng.randint(3, 6)
    hops = 3 if split == "hop3" else rng.randint(1, 2)
    objs = rng.sample(pool, nobj); facts = {}; stm = []
    for o in objs:
        for a in rng.sample(ATTRS, 2):
            facts[(o, a)] = V0 + rng.randrange(NVAL); stm.append((o, a))
        for a in LINKS:
            facts[(o, a)] = rng.choice([x for x in objs if x != o]); stm.append((o, a))
    rng.shuffle(stm)
    pov = 0.6 if split == "overwrite" else 0.2
    for _ in range(int(len(stm) * pov)):
        o, a = rng.choice(stm)
        facts[(o, a)] = V0 + rng.randrange(NVAL) if a in ATTRS else rng.choice([x for x in objs if x != o])
        stm.append((o, a))
    seq = []
    last = {}                                                       # the last statement of a key holds the final value
    for idx, (o, a) in enumerate(stm):
        last[(o, a)] = idx
    vals = {}
    for idx, (o, a) in enumerate(stm):
        v = facts[(o, a)] if last[(o, a)] == idx else (V0 + rng.randrange(NVAL) if a in ATTRS else rng.choice([x for x in objs if x != o]))
        t = rng.randrange(3)
        if t == 0:
            seq += [o, AT[a], v, W["."]]
        elif t == 1:
            seq += [W["the"], AT[a], W["of"], o, W["is"], v, W["."]]
        else:
            seq += [o, W["has"], v, W["as"], AT[a], W["."]]
    q0 = rng.choice(objs)
    path = [rng.choice(LINKS) for _ in range(hops - 1)] + [rng.choice(ATTRS)]
    cur = q0
    for a in path:
        cur = facts.get((cur, a))
        if cur is None:
            return attr_task(rng, split)
    # question: "the A of the L of n ? =" (outermost first)
    q = []
    for a in reversed(path):
        q += [W["the"], AT[a], W["of"]]
    q += [q0, W["?"], W["="]]
    return seq + q, cur


def prog_task(rng, split):
    pool = NAMES_B if split == "novel" else NAMES_A
    nv = 6 if split == "long" else rng.randint(2, 4)
    nst = 14 if split == "long" else (10 if split == "overwrite" else rng.randint(3, 7))
    vs = rng.sample(pool, nv); env = {}; seq = []
    for _ in range(nst):
        v = rng.choice(vs); known = [x for x in vs if x in env]
        if known and rng.random() < 0.6:
            src = rng.choice(known); k = rng.randrange(10); op = rng.choice(["plus", "minus"])
            env[v] = (env[src] + k) % 10 if op == "plus" else (env[src] - k) % 10
            seq += [v, W["="], src, W[op], D0 + k, W["."]] if rng.random() < 0.5 else [W["set"], v, W["to"], src, W[op], D0 + k, W["."]]
        else:
            k = rng.randrange(10); env[v] = k
            seq += [v, W["="], D0 + k, W["."]] if rng.random() < 0.5 else [W["set"], v, W["to"], D0 + k, W["."]]
    q = rng.choice(list(env))
    return seq + [q, W["?"], W["="]], D0 + env[q]


def dlg_task(rng, split):
    pool = NAMES_B if split == "novel" else NAMES_A
    npp = 5 if split == "long" else rng.randint(2, 3)
    nturn = 14 if split == "long" else (10 if split == "overwrite" else rng.randint(3, 6))
    ppl = rng.sample(pool, npp); where = {}; seq = []
    for _ in range(nturn):
        sp = rng.choice(ppl); who = rng.choice(ppl); c = C0 + rng.randrange(NCITY); t = rng.randrange(3)
        if t == 0:
            seq += [sp, W["says"], who, W["moved"], W["to"], c, W["."]]
        elif t == 1:
            seq += [sp, W["says"], who, W["now"], W["lives"], W["in"], c, W["."]]
        else:
            seq += [who, W["goes"], W["back"], W["to"], c, W["."]]
        where[who] = c
    q = rng.choice(list(where))
    return seq + [W["where"], W["is"], q, W["?"], W["="]], where[q]


TASKS = {"attr": attr_task, "prog": prog_task, "dlg": dlg_task}


def batch(rng, B, split="train", task=None):
    items = []
    for _ in range(B):
        tk = task or rng.choice(list(TASKS))
        s, a = TASKS[tk](rng, split)
        items.append(s + [a])
    T = max(len(s) for s in items)
    x = torch.full((B, T), PAD, dtype=torch.long)
    for i, s in enumerate(items):
        x[i, :len(s)] = torch.tensor(s)
    last = torch.tensor([len(s) - 1 for s in items])                  # index of the answer token
    return x, last


class Emb(nn.Module):
    def __init__(self, d, seed=123):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("name_code", torch.randn(NNAME, d, generator=g) / math.sqrt(d) * 4)
        self.tok = nn.Embedding(N0, d)

    def table(self):
        return torch.cat([self.tok.weight, self.name_code], 0)

    def forward(self, x):
        return F.embedding(x, self.table())


class BWM(nn.Module):
    def __init__(self, d, hops=2, plain=False):
        super().__init__()
        self.plain = plain                                              # control: ordinary q/k projections instead of shared bind
        self.subj, self.rel_w, self.cur, self.rel_r = (nn.Linear(d, d) for _ in range(4))
        self.bind = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.gate = nn.Linear(d, 1); self.val = nn.Linear(d, d)
        self.rel2 = nn.Linear(d, d); self.hop_cur = nn.Linear(d, d)
        self.rec = nn.Parameter(torch.tensor(1.0)); self.hops = hops
        self.out = nn.Linear(d * hops, d); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.d = d

    def b(self, a, r):
        if self.plain:
            return a + r
        return self.bind(torch.cat([a, r, a * r], -1))

    def forward(self, h, e):
        B, T, d = h.shape
        k = self.b(self.subj(h), self.rel_w(h))                         # [B,T,d]
        v = e + self.val(h)                                             # token identity + state
        idx = torch.arange(T, device=h.device)
        causal = idx[None, :] < idx[:, None]                            # read strictly earlier positions
        bias = F.logsigmoid(self.gate(h)).squeeze(-1)[:, None, :] + self.rec * idx[None, None, :].float() / T
        cur = self.cur(h); outs = []; atts = []
        for hop in range(self.hops):
            rel = self.rel_r(h) if hop == 0 else self.rel2(h)
            q = self.b(cur, rel)
            sc = torch.einsum("btd,bsd->bts", q, k) / math.sqrt(d) + bias
            att = torch.softmax(sc.masked_fill(~causal[None], -1e9), -1)
            rd = torch.einsum("bts,bsd->btd", att, v)
            outs.append(rd); atts.append(att)
            cur = self.hop_cur(rd)
        return h + self.out(torch.cat(outs, -1)), atts


class LM(nn.Module):
    def __init__(self, d=128, layers=4, heads=4, bwm_at=(), maxT=512, plain=False, copy=False):
        super().__init__()
        # copy=True: pointer-mixture output (no extra labels). p(y) = g*softmax(vocab) + (1-g)*sum_s a_s[x_s == y].
        # Trained only by the LM loss: pointing emerges where copying lowers the loss (user 12-26: learn it naturally).
        self.copy = copy
        if copy:
            self.cq = nn.Linear(d, d); self.ck = nn.Linear(d, d); self.cg = nn.Linear(d, 1)
        self.emb = Emb(d); self.pos = nn.Embedding(maxT, d)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.0, batch_first=True, norm_first=True)
                                    for _ in range(layers))
        self.bwm = nn.ModuleDict({str(i): BWM(d, plain=plain) for i in bwm_at})
        self.ln = nn.LayerNorm(d)

    def forward(self, x):
        T = x.shape[1]
        e = self.emb(x); h = e + self.pos.weight[:T][None]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), 1)
        atts = []
        for i, blk in enumerate(self.blocks):
            h = blk(h, src_mask=mask, is_causal=True)
            if str(i) in self.bwm:
                h, a = self.bwm[str(i)](h, e); atts += a
        hn = self.ln(h)
        lg = hn @ self.emb.table().T                                      # tied output: novel names can be produced
        if not self.copy:
            return lg, atts
        sc = self.cq(hn) @ self.ck(hn).transpose(1, 2) / hn.shape[-1] ** 0.5   # [B,T,T], row t may copy x[s], s <= t
        sc = sc + torch.triu(torch.full((T, T), float("-inf"), device=x.device), 1)
        a = sc.softmax(-1); atts = atts + [torch.cat([a[:, :1] * 0, a[:, :-1]], 1)]
        pc = torch.zeros(x.shape[0], T, lg.shape[-1], device=x.device).scatter_add_(2, x[:, None, :].expand(-1, T, -1), a)
        g = torch.sigmoid(self.cg(hn) + 2.0)                              # start mostly generating
        p = g * lg.softmax(-1) + (1 - g) * pc
        return (p + 1e-9).log(), atts


def prov_loss(x, atts):
    """position t predicts x[t+1]; reward read attention on earlier positions s<=t with x[s] == x[t+1] (non-pad, non-function)"""
    tgt = x[:, 1:]
    match = (x[:, None, :] == tgt[:, :, None])                         # [B, T-1, T]: x[s] == x[t+1]
    T = x.shape[1]
    s_le_t = torch.arange(T, device=x.device)[None, :] <= torch.arange(T - 1, device=x.device)[:, None]
    # attention reads strictly earlier positions (s < t) -> shift: att[t] covers s < t; also allow s == t via next row
    content = (tgt >= A0)[:, :, None]
    m = match & s_le_t[None] & content
    has = m.any(-1)
    if not has.any():
        return x.new_zeros(()).float()
    best = None
    for att in atts:
        a = att[:, 1:, :]                                               # row t+1 reads s < t+1, i.e. s <= t
        mass = (a * m.float()).sum(-1).clamp_min(1e-6).log()
        best = mass if best is None else torch.maximum(best, mass)
    return -(best * has.float()).sum() / has.float().sum()


@torch.no_grad()
def evaluate(m, n=200, dev="cpu"):
    m.eval(); r = {}
    for split in ("train", "novel", "long", "overwrite", "hop3"):
        for tk in TASKS:
            if split == "hop3" and tk != "attr":
                continue
            rng = random.Random(hash((split, tk)) % 10**6); ok = 0
            for _ in range(n // 50):
                x, last = batch(rng, 50, split, tk); x, last = x.to(dev), last.to(dev)
                lg, _ = m(x)
                ar = torch.arange(len(x), device=dev)
                pred = lg[ar, last - 1].argmax(-1)
                ok += (pred == x[ar, last]).sum().item()
            r[f"{tk}_{split}"] = round(ok / (n // 50 * 50), 3)
    m.train(); return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="bwm_prov", choices=["tf", "tf6", "bwm", "bwm_prov", "att_prov", "copy", "copy_prov"])
    ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--prov-w", type=float, default=0.3)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads); os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    # att_prov: same extra read layers + the same provenance loss, but plain attention (no shared bind) -> isolates bind vs aux
    m = LM(layers=6 if a.arm == "tf6" else 4, bwm_at=(1, 3) if a.arm in ("bwm", "bwm_prov", "att_prov") else (),
           plain=a.arm == "att_prov", copy=a.arm.startswith("copy")).to(dev)
    print(a.arm, "params", round(sum(p.numel() for p in m.parameters()) / 1e6, 3), "M", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    rng = random.Random(a.seed); log = open(os.path.join(a.out, "log.jsonl"), "a"); t0 = time.time()
    for step in range(1, a.steps + 1):
        x, last = batch(rng, a.batch); x = x.to(dev)
        lg, atts = m(x)
        lm = F.cross_entropy(lg[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1), ignore_index=PAD)
        loss = lm
        if a.arm in ("bwm_prov", "att_prov", "copy_prov"):
            loss = loss + a.prov_w * prov_loss(x, atts)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        if step % 200 == 0:
            print(f"step {step} lm {lm.item():.4f} {(time.time() - t0) / step:.3f}s/step", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            r = {"arm": a.arm, "step": step, **evaluate(m, dev=dev)}
            print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()


if __name__ == "__main__":
    main()
