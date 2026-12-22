"""X-OURO-GATE (2026-12-21): entropy-regularized exit-depth allocation (Ouro / LoopLM idea).

Task: causal token stream of length T=32 over digits 0..9 and marker tokens m_k (k=1..8).
Filler digits are random. After a marker m_k at position p, the next token is x[p-k]
(the value k positions before the marker). The looped core applies a shared residual block with a
one-step causal shift per iteration: h_i^t = h_i^{t-1} + MLP(LN([h_i^{t-1}, h_{i-1}^{t-1}])).
Thus x[p-k] reaches position p only after k iterations. Easy/unpredictable tokens can exit early;
marker tokens need k iterations (1..8). Per-token exit gate lambda_t=sigma(g(h_t)), survival
S_t=prod_{j<=t}(1-lambda_j), p(t)=lambda_t S_{t-1} (last iteration residual). Objective:
E_p[CE_t] - beta * H(p) (uniform prior entropy bonus, Ouro arXiv:2510.25741).

Report: answer accuracy by fixed depth; with gate, expected exit depth by token type/k and accuracy.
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

T = 32
KMAX = 8
NV = 10
NTOK = NV + KMAX  # 0..9 digits, 10..17 markers m_1..m_8


class LoopCore(nn.Module):
    def __init__(self, d=64, hid=128, tmax=KMAX):
        super().__init__()
        self.emb = nn.Embedding(NTOK, d)
        self.ln = nn.LayerNorm(2 * d)
        self.mlp = nn.Sequential(nn.Linear(2 * d, hid), nn.SiLU(), nn.Linear(hid, d))
        self.head = nn.Linear(d, NTOK)
        self.tmax = tmax
        self.gate = nn.Sequential(nn.Linear(2 * d, 64), nn.SiLU(), nn.Linear(64, 1))

    def loop_h(self, x, tmax=None):
        """Return list of hidden states [h^1..h^tmax] (h^0 = emb)."""
        tmax = tmax or self.tmax
        h = self.emb(x)
        hs = []
        for _ in range(tmax):
            hs_prev = F.pad(h[:, :-1], (0, 0, 1, 0))  # h_{i-1}, zero at position 0
            z = torch.cat([h, hs_prev], -1)
            h = h + self.mlp(self.ln(z))
            hs.append(h)
        return hs

    def forward(self, x, tmax=None):
        tmax = tmax or self.tmax
        hs = self.loop_h(x, tmax)
        logits = [self.head(h) for h in hs]
        return logits, hs

    def exit_dist(self, x, hs):
        """p[b,i,t] over t=0..tmax-1 (last bucket = tmax). Uses gates at t=1..tmax-1."""
        B, L, D = hs[0].shape
        e = self.emb(x)
        Tmax = len(hs)
        probs = []
        S = torch.ones(B, L, device=x.device)
        for t in range(Tmax):
            if t == Tmax - 1:
                probs.append(S)
            else:
                lam = torch.sigmoid(self.gate(torch.cat([hs[t], e], -1)).squeeze(-1))
                probs.append(S * lam)
                S = S * (1 - lam)
        return torch.stack(probs, -1)  # [B,L,Tmax], sums to 1


def make_batch(rng, B, Tlen=T, kmax=KMAX, dev="cpu"):
    xs = torch.zeros(B, Tlen, dtype=torch.long)
    is_marker = torch.zeros(B, Tlen, dtype=torch.bool)
    ks = torch.zeros(B, Tlen, dtype=torch.long)
    for b in range(B):
        x = [rng.randrange(NV) for _ in range(Tlen)]
        i = 2
        while i < Tlen - 1:
            if rng.random() < 0.35:
                k = rng.randint(1, min(kmax, i))
                x[i] = NV + k - 1
                x[i + 1] = x[i - k]
                is_marker[b, i] = True
                ks[b, i] = k
                i += 2
            else:
                i += 1
        xs[b] = torch.tensor(x)
    return xs.to(dev), is_marker.to(dev), ks.to(dev)


@torch.no_grad()
def evaluate(m, seed=999, n=256, dev="cpu"):
    m.eval(); rng = random.Random(seed)
    x, is_marker, ks = make_batch(rng, n, dev=dev)
    y = torch.roll(x, -1, dims=1)
    logits, hs = m(x)
    Tmax = len(hs)
    # fixed-depth accuracy on marker positions
    fixed = {}
    for t in range(Tmax):
        pred = logits[t].argmax(-1)
        fixed[str(t + 1)] = round(float((pred[is_marker] == y[is_marker]).float().mean()), 4)
    p = m.exit_dist(x, hs)  # [B,L,Tmax]
    # per-token expected depth and argmax depth
    tgrid = torch.arange(1, Tmax + 1, device=dev).float()
    exp_depth = (p * tgrid).sum(-1)
    am = p.argmax(-1)  # 0..Tmax-1
    pred_am = torch.stack([logits[t] for t in range(Tmax)]).argmax(-2)  # dummy
    # gather logits at chosen depth
    logits_stack = torch.stack(logits, -2)  # [B,L,Tmax,V]
    chosen = logits_stack[torch.arange(n, device=dev)[:, None], torch.arange(Tlen := x.shape[1], device=dev)[None, :], am]
    acc_argmax = round(float((chosen.argmax(-1)[is_marker] == y[is_marker]).float().mean()), 4)
    acc_last = fixed[str(Tmax)]
    marker_depth = round(float(exp_depth[is_marker].mean()), 3)
    # filler tokens = not marker and not the answer token right after a marker
    after = torch.zeros_like(is_marker); after[:, 1:] = is_marker[:, :-1]
    filler = ~(is_marker | after)
    filler_depth = round(float(exp_depth[filler].mean()), 3)
    by_k = {}
    for k in range(1, KMAX + 1):
        mask = is_marker & (ks == k)
        if mask.any():
            by_k[str(k)] = {"depth": round(float(exp_depth[mask].mean()), 3),
                            "acc": round(float((chosen.argmax(-1)[mask] == y[mask]).float().mean()), 4)}
    return {"fixed_marker_acc": fixed, "gate_marker_depth": marker_depth, "gate_filler_depth": filler_depth,
            "gate_marker_acc_argmax": acc_argmax, "gate_marker_acc_last": acc_last, "by_k": by_k,
            "entropy_bits": round(float(-(p * p.clamp(min=1e-9).log()).sum(-1).mean() / math.log(2)), 3)}


def train_one(beta=0.05, steps=1200, B=64, lr=3e-3, seed=0, dev="cpu", threads=4, hid=128, d=64, tmax=KMAX):
    torch.set_num_threads(threads); torch.manual_seed(seed); rng = random.Random(seed)
    m = LoopCore(d=d, hid=hid, tmax=tmax).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    t0 = time.time()
    for step in range(1, steps + 1):
        x, is_marker, ks = make_batch(rng, B, dev=dev)
        y = torch.roll(x, -1, dims=1)
        logits, hs = m(x)
        ce = torch.stack([F.cross_entropy(l.view(-1, NTOK), y.reshape(-1), reduction="none").view_as(y) for l in logits], -1)
        if beta is None:
            # fixed-depth baseline: plain LM loss at the final iteration (gate ignored)
            loss = ce[..., -1].mean()
            exp_ce = ce[..., -1:]
            H = torch.zeros_like(exp_ce)
        else:
            p = m.exit_dist(x, hs)
            exp_ce = (p * ce).sum(-1)
            H = -(p * p.clamp(min=1e-9).log()).sum(-1)
            loss = (exp_ce - beta * H).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 300 == 0:
            print(f"beta={beta} step {step} loss {float(loss):.4f} ce {float(exp_ce.mean()):.4f} H {float(H.mean()):.3f} "
                  f"marker_ce {float(exp_ce[is_marker].mean() if exp_ce.shape[-1] == 1 else exp_ce[is_marker].mean()):.4f} min {((time.time()-t0)/60):.1f}", flush=True)
    res = evaluate(m, seed=999 + seed, dev=dev)
    res.update({"beta": beta, "steps": steps, "min": round((time.time() - t0) / 60, 2)})
    m.cpu()
    return res, {k: v.cpu() for k, v in m.state_dict().items()}


def eval_fixed_depth(seed=999, n=256, dev="cpu", d=64, hid=128, tmax=KMAX, trained=None):
    torch.set_num_threads(4); torch.manual_seed(0)
    m = LoopCore(d=d, hid=hid, tmax=tmax).to(dev)
    if trained is not None:
        m.load_state_dict(trained)
    # benchmark only when trained model provided; otherwise untrained baseline skipped
    return evaluate(m, seed=seed, n=n, dev=dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/v7/xouro")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--betas", default="0,0.02,0.05,0.1,0.2")
    ap.add_argument("--seeds", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    betas = [None if b.strip() == "fixed" else float(b) for b in a.betas.split(",") if b.strip()]
    # fixed depth / no-gate baseline: train the core with Tmax depth CE and gate ignored
    results = []
    for beta in betas:
        for seed in range(a.seeds):
            r, sd = train_one(beta=beta, steps=a.steps, B=a.batch, seed=seed, dev=a.device, threads=a.threads)
            tag = f"{'fixed' if beta is None else 'b' + str(beta)}_s{seed}"
            torch.save({"state": sd, "beta": beta, "seed": seed}, os.path.join(a.out, tag + ".pt"))
            print("RESULT", tag, json.dumps(r, ensure_ascii=False), flush=True)
            results.append({**r, "tag": tag})
            json.dump(results, open(os.path.join(a.out, "results.json"), "w"), ensure_ascii=False, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
