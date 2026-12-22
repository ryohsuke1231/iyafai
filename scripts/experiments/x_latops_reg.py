"""X-LATOPS-REG (v8 AEW/register workbench prototype): learned neural register machine with an explicit line
pointer and fixed slots, instead of iterating a sequence transformer over the whole text.

For each line (segmented by ';'): encode the line body with a small char GRU -> e_l; a shared transition MLP
updates the 6 variable slots (distributions over 0..9+undefined) conditioned on e_l and the current slots.
1 line = 1 step, so the computation depth is the program length by construction.
Train only on L<=8 with per-line state supervision + final answer; evaluate on unseen L up to 64.

  PYTHONPATH=src python scripts/x_latops_reg.py --out artifacts/v7/xlatreg --steps 4000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from x_latops import VARS, NV, NVAL, CHARS, CH, gen_program  # noqa: E402
import x_latops  # noqa: E402
x_latops.LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!@"  # allow L up to 64

MAXLEN = 16


def make_batch(rng, B, L):
    exs = [gen_program(rng, L) for _ in range(B)]
    line_ids = []
    targets = []
    qvars = []
    ans = []
    for text, states, q, a in exs:
        parts = text.split(";")
        lines = parts[:-1]
        bodies = [ln.split(":", 1)[1] for ln in lines]
        qvars.append(VARS.index(q))
        ans.append(a)
        ids = []
        for body in bodies:
            toks = [CH[c] for c in body][:MAXLEN]
            toks += [0] * (MAXLEN - len(toks))
            ids.append(toks)
        line_ids.append(ids)
        ts = []
        for env in states:
            ts.append([env.get(v, 10) for v in VARS])
        targets.append(ts)
    return (torch.tensor(line_ids, dtype=torch.long), torch.tensor(targets, dtype=torch.long),
            torch.tensor(qvars, dtype=torch.long), torch.tensor(ans, dtype=torch.long))


class RegCore(nn.Module):
    def __init__(self, emb=32, enc=64, hid=128):
        super().__init__()
        self.emb = nn.Embedding(len(CHARS), emb, padding_idx=0)
        self.gru = nn.GRU(emb, enc, batch_first=True)
        self.var_emb = nn.Embedding(NV, 16)
        self.inp = nn.Sequential(nn.Linear(enc + 16 + NV * NVAL, hid), nn.SiLU(),
                                 nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, NVAL))

    def forward(self, line_ids, L):
        # line_ids [B,L,MAXLEN]
        B = line_ids.shape[0]
        flat = line_ids.reshape(B * L, MAXLEN)
        e = self.emb(flat)
        _, h = self.gru(e)
        e = h[-1].view(B, L, -1)  # [B,L,enc]
        state = torch.zeros(B, NV, NVAL, device=line_ids.device)
        state[:, :, 10] = 1.0  # undefined
        var_e = self.var_emb(torch.arange(NV, device=line_ids.device))  # [NV,16]
        outs = []
        for t in range(L):
            sflat = state.reshape(B, 1, -1).expand(B, NV, -1)
            vein = var_e[None].expand(B, -1, -1)
            et = e[:, t:t + 1].expand(B, NV, -1)
            inp = torch.cat([et, vein, sflat], -1)
            logits = self.inp(inp)
            state = F.softmax(logits, -1)
            outs.append(logits)
        return torch.stack(outs, 1)  # [B,L,NV,NVAL] logits


def evaluate(m, out_dir, n=200, seed=1234):
    m.eval()
    rng = random.Random(seed)
    res = {}
    with torch.no_grad():
        for L in [2, 4, 8, 12, 16, 24, 32, 48, 64]:
            lids, tg, qv, ans = make_batch(rng, n, L)
            st = m(lids, L)
            # state accuracy all vars / query answer
            st_pred = st.argmax(-1)  # [B,L,NV]
            state_acc = float((st_pred == tg).float().mean())
            final_slots = st[:, -1]  # [B,NV,NVAL]
            qpred = final_slots[torch.arange(n), qv].argmax(-1)
            ans_acc = float((qpred == ans).float().mean())
            res[str(L)] = {"ans": round(ans_acc, 4), "state": round(state_acc, 4)}
    m.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/v7/xlatreg")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lmax", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    m = RegCore(hid=a.hid)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    t0 = time.time()
    log = open(os.path.join(a.out, "log.jsonl"), "w")
    ck = os.path.join(a.out, "ckpt.pt")
    print(f"params {sum(p.numel() for p in m.parameters())/1e3:.1f}k", flush=True)
    for step in range(1, a.steps + 1):
        L = rng.randint(2, a.lmax)
        lids, tg, qv, ans = make_batch(rng, a.batch, L)
        st = m(lids, L)  # [B,L,NV,NVAL] logits
        # state loss per line + answer loss at every final state
        ls = F.cross_entropy(st.reshape(-1, NVAL), tg.reshape(-1))
        fin = st[:, -1]
        la = F.cross_entropy(fin[torch.arange(a.batch), qv], ans)
        loss = ls + la
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            rec = {"step": step, "min": round((time.time() - t0) / 60, 2), "loss": round(float(loss), 4),
                   "state_loss": round(float(ls), 4), "ans_loss": round(float(la), 4)}
            print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if step % a.eval_every == 0:
            ev = evaluate(m, a.out)
            rec = {"step": step, "eval": ev}
            print("EVAL", step, {k: v["ans"] for k, v in ev.items()}, flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            torch.save({"model": m.state_dict(), "args": vars(a), "step": step}, ck)
    ev = evaluate(m, a.out)
    final = {"step": a.steps, "final": ev, "params": sum(p.numel() for p in m.parameters()),
             "min": round((time.time() - t0) / 60, 2)}
    json.dump(final, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print(json.dumps(final, indent=1), flush=True)
    torch.save({"model": m.state_dict(), "args": vars(a), "step": a.steps}, ck)


if __name__ == "__main__":
    main()
