"""Waste 2 (docs/EFFICIENCY_PLAN.md): latent chunk reading. The big core reads one latent per K tokens instead of
every token (MegaByte-style), so its cost per token drops ~K x; small local modules encode / decode the chunks.

  enc : K token embeddings (d_l) concatenated -> Linear -> latent z_j (d)            (cheap, no attention)
  core: Core blocks (preset, d) over z_1..z_N (N = T/K), causal                       (the expensive part, /K)
  dec : for chunk j+1: [proj(c_j); emb(x_{j+1,1..K-1})] -> L_dec causal layers (d_l) over K positions -> logits
FLOPs/token are logged next to the loss so runs can be compared at equal compute with plain lm.py runs.

  python -m iyafai.v4.patchlm --out runs/patch_k8 --K 8 --tokens 9e8 --seq 1024 --batch 32
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import Core, CoreConfig, count_params
from .data import Mix, V64
from .layers import RMSNorm
from .lm import PRESETS


class DecLayer(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
        return x + self.down(F.gelu(self.up(self.n2(x))))


class PatchLM(nn.Module):
    def __init__(self, vocab, K, d, heads, preset, d_l=512, dec_layers=2):
        super().__init__()
        self.K, self.d_l = K, d_l
        self.emb = nn.Embedding(vocab, d_l, padding_idx=0)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.enc = nn.Linear(K * d_l, d, bias=False)
        self.core = Core(CoreConfig(vocab=8, d=d, heads=heads, **PRESETS[preset]))   # its own emb/head unused
        self.start = nn.Parameter(torch.zeros(1, 1, d))
        self.c2l = nn.Linear(d, d_l, bias=False)
        self.dec = nn.ModuleList(DecLayer(d_l, max(1, d_l // 64)) for _ in range(dec_layers))
        self.norm = RMSNorm(d_l)

    def forward(self, x):
        """x (B, T+1) ids, T % K == 0 -> per-token CE (B, T) for predicting x[:,1:] ... arranged by chunks."""
        B, T1 = x.shape
        T = T1 - 1
        K, N = self.K, T // self.K
        inp, tgt = x[:, :T], x[:, 1:]
        # chunk j covers target tokens tgt[jK:(j+1)K] = x[jK+1 : (j+1)K+1]; it may use x[0 : jK+1]
        # encoder latent for chunk j' = x[j'K+1 : (j'+1)K+1] (complete chunks of x after the first token)
        e = self.emb(x[:, 1:T1].reshape(B, N, K)).reshape(B, N, K * self.d_l)
        z = self.enc(e)                                                       # z_j summarises x[jK+1..(j+1)K]
        c = self.core.hidden(emb=torch.cat([self.start.expand(B, 1, -1), z[:, :-1]], 1))  # c_j sees chunks < j
        # decoder for chunk j: first position gets c_j (+ emb of x[jK], the last token before the chunk)
        prev = x[:, :T].reshape(B, N, K)                                      # x[jK .. jK+K-1]: input tokens
        h = self.emb(prev) + self.c2l(c).unsqueeze(2)                         # (B,N,K,d_l)
        h = h.reshape(B * N, K, self.d_l)
        for l in self.dec:
            h = l(h)
        h = self.norm(h).reshape(B, N * K, self.d_l)
        return h, tgt

    def logits(self, h):
        return F.linear(h, self.emb.weight)

    def flops_per_token(self, T):
        """Approximate forward FLOPs per token (2 x matmul params touched per token), core / K."""
        core_p = count_params(self.core, skip_emb=True)
        dec_p = sum(p.numel() for p in self.dec.parameters()) + self.c2l.weight.numel() / self.K
        return 2 * (core_p / self.K + self.enc.weight.numel() / self.K + dec_p + self.emb.weight.numel())


def ce(model, h, y, chunk=4096):
    h, y = h.reshape(-1, h.shape[-1]), y.reshape(-1)
    tot = h.new_zeros((), dtype=torch.float32)
    from torch.utils.checkpoint import checkpoint
    f = lambda a, b: F.cross_entropy(model.logits(a).float(), b, reduction="sum")
    for i in range(0, h.shape[0], chunk):
        tot = tot + checkpoint(f, h[i:i + chunk], y[i:i + chunk], use_reentrant=False)
    return tot / y.numel()


@torch.no_grad()
def val_loss(model, mix, dev, n_batches=20, B=8, T=512):
    g = np.random.default_rng(1)                     # same windows as evals.val_loss
    tot, cnt = 0.0, 0
    for _ in range(n_batches):
        x, _ = mix.batch(B, T, "val", rng=g)
        x = x.to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            h, y = model(x)
            tot += F.cross_entropy(model.logits(h).float().reshape(-1, model.emb.weight.shape[0]), y.reshape(-1),
                                   reduction="sum").item()
        cnt += y.numel()
    return tot / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--preset", default="H8")
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--d-l", type=int, default=512)
    ap.add_argument("--dec-layers", type=int, default=2)
    ap.add_argument("--tokens", type=float, default=3e8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--save-min", type=float, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = a.device
    mix, voc = Mix(), V64()
    model = PatchLM(voc.vocab, a.K, a.d, a.heads, a.preset, a.d_l, a.dec_layers).to(dev)
    from .optim import Combo
    opt = Combo(model, a.lr, fused=dev.startswith("cuda"))
    tps = a.batch * a.seq
    total = int(a.tokens // tps)
    step, ck = 0, os.path.join(a.out, "ckpt.pt")
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); step = s["step"]
        print(f"resumed at {step}", flush=True)
    mix.rng = np.random.default_rng(a.seed + step)
    fwd = torch.compile(model) if a.compile else model
    fpt = model.flops_per_token(a.seq)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    if step == 0:
        log.write(json.dumps({"args": vars(a), "params": count_params(model), "fwd_flops_per_token": fpt}) + "\n")
    print(f"PatchLM K={a.K}: {count_params(model)/1e6:.1f}M params, fwd {fpt/1e6:.1f} MFLOP/token, {total} steps", flush=True)
    t0, last = time.time(), time.time()
    tl, nl = 0.0, 0
    while step < total:
        sch = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total))
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, (step + 1) / a.warmup) * sch
        x, _ = mix.batch(a.batch, a.seq)
        x = x.to(dev, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            h, y = fwd(x)
            loss = ce(model, h, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            model.emb.weight[0].zero_()
        step += 1
        tl += loss.item(); nl += 1
        if step % 50 == 0:
            rec = {"step": step, "loss": round(tl / nl, 4), "tok_s": round(50 * tps / (time.time() - t0))}
            tl, nl, t0 = 0.0, 0, time.time()
            print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if step % a.eval_every == 0 or step == total:
            model.eval()
            vl = val_loss(model, mix, dev)
            model.train()
            rec = {"step": step, "tokens": step * tps, "eval": {"val_loss": round(vl, 4)},
                   "train_fwd_flops": step * tps * fpt}
            print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if time.time() - last > a.save_min * 60 or step == total:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            last = time.time()
    print("done", flush=True)


if __name__ == "__main__":
    main()
