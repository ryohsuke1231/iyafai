"""X-NOTEPAD-DIALOGUE3 (gate depends on h only -> parallel-scan friendly)

Based on X-NOTEPAD-DIALOGUE2 (2026-12-21): improved latent Notepad with a recurrent working state carried across tokens
(GRU-style) + erasable addressed slots.

Each token: e_t = emb(x_t); h_t = tanh(W_e e_t + W_h h_{t-1} + b); read slots by attention(h_t -> slot keys);
write/overwrite addressed slots (gate); logits = head([h_t, read]). This lets a query (Q, key, ANS) be
assembled across the recurrent state, unlike the first version (which had no token-to-token state).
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
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from x_notepad_dialogue import make_batch, loss_acc, evaluate, BaseNet, VOCAB, PAD


class RecurrentNotepadNet(nn.Module):
    def __init__(self, d=96, S=8):
        super().__init__()
        self.d, self.S = d, S
        self.emb = nn.Embedding(VOCAB, d, padding_idx=PAD)
        self.we = nn.Linear(d, d)
        self.wh = nn.Linear(d, d)
        self.slot_keys = nn.Parameter(torch.randn(S, d) * 0.1)
        self.q = nn.Linear(d, d)
        self.kw = nn.Linear(d, d)
        self.prop = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.wgate = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        self.head = nn.Linear(2 * d, VOCAB)
        self.outn = nn.LayerNorm(2 * d)

    def logits(self, x):
        B, T = x.shape
        D = self.d
        dt = self.we.weight.dtype
        slots = torch.zeros(B, self.S, D, device=x.device, dtype=dt)
        h = torch.zeros(B, D, device=x.device, dtype=dt)
        outs = []
        keys = self.slot_keys[None]
        px = x.reshape(-1)
        e = self.emb(px).view(B, T, D)
        for t in range(T):
            et = e[:, t]
            h = torch.tanh(self.we(et) + self.wh(h))
            q = self.q(h)
            att = torch.softmax((q[:, None, :] * keys).sum(-1) / (D ** 0.5), -1)
            read = (att[..., None] * slots).sum(1)
            # write addressed slots
            wq = self.kw(h)
            watt = torch.softmax((wq[:, None, :] * keys).sum(-1) / (D ** 0.5), -1)
            gate = torch.sigmoid(self.wgate(h))
            prop = self.prop(h)
            g = watt * gate * (x[:, t] != PAD).float()[:, None]
            slots = slots * (1 - g[..., None]) + g[..., None] * prop[:, None, :]
            outs.append(self.head(self.outn(torch.cat([h, read], -1))))
            h = h * (x[:, t] != PAD).float()[:, None]
        return torch.stack(outs, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/v7/xnotepad4")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--only", default="", choices=["", "mha", "notepad"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    res = {}
    for name, builder in [("mha", lambda: BaseNet()), ("notepad", lambda: RecurrentNotepadNet())]:
        if a.only and name != a.only:
            continue
        torch.manual_seed(0); rng = random.Random(0)
        m = builder()
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
        t0 = time.time()
        for step in range(1, a.steps + 1):
            x = make_batch(rng, a.batch, 4, 10)
            loss, acc, cnt = loss_acc(m, x)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 1000 == 0:
                print(name, step, round(float(loss), 4), round(acc, 3), round(time.time() - t0, 1), flush=True)
        ev = {}
        lens = [("len_4_10", 4, 10), ("len_10_20", 10, 20), ("len_20_40", 20, 40), ("len_40_80", 40, 80)]
        if name == "notepad":
            lens.append(("len_80_160", 80, 160))
        for label, nmin, nmax in lens:
            ev[label] = round(evaluate(m, random.Random(999), nmin, nmax, 300), 3)
        res[name] = {"eval": ev, "params": sum(p.numel() for p in m.parameters()), "sec": round(time.time() - t0, 1)}
        torch.save(m.state_dict(), os.path.join(a.out, f"{name}.pt"))
        print(name, ev, flush=True)
    torch.save({name: {"state": m.state_dict()} for name, m in []}, os.path.join(a.out, "dummy.pt")) if False else None
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
