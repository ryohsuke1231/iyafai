"""X-ENG4: does Qwen4-35B-A3B's frozen 20B n-gram table (Engram/PLE) give a small own core knowledge for free?

Arms (same tiny causal transformer over frozen Qwen4 token embeddings, PCA512):
  base : no n-gram path
  eng  : + Qwen4 Engram features (exact llama.cpp hash, value projection, PCA256; precomputed by scripts/v9/eng4.py)
         injected after block 0 with a Qwen4-style gate  h += sigmoid(<norm(K f), norm(h)>) * V f
  hash : + trainable hashed n-gram table with the same hashes (16 heads x 65536 rows x 32), same injection
         (control: n-gram identity without Qwen4's learned knowledge)

  python scripts/v9/x_eng4_lm.py --arm eng --data /path/v7t_qwen --emb emb.npy --out runs/eng
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1 = nn.RMSNorm(d); self.n2 = nn.RMSNorm(d); self.h = h
        self.qkv = nn.Linear(d, 3 * d, bias=False); self.o = nn.Linear(d, d, bias=False)
        self.f1 = nn.Linear(d, 4 * d, bias=False); self.f2 = nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.o(a)
        return x + self.f2(F.gelu(self.f1(self.n2(x))))


class Inject(nn.Module):
    def __init__(self, din, d):
        super().__init__()
        self.k = nn.Linear(din, d, bias=False); self.v = nn.Linear(din, d, bias=False)
        self.nk = nn.RMSNorm(d); self.nq = nn.RMSNorm(d)
        nn.init.zeros_(self.v.weight)

    def forward(self, h, f):
        s = (self.nk(self.k(f)) * self.nq(h)).sum(-1, keepdim=True) / math.sqrt(h.shape[-1])
        g = torch.sigmoid(torch.sign(s) * s.abs().clamp_min(1e-6).sqrt())
        return h + g * self.v(f), g


class LM(nn.Module):
    def __init__(self, emb, V, arm, d=512, L=6, heads=8, T=512, fdim=256, hash_rows=65536, hash_dim=32, nh=16, inject_at=(0,)):
        super().__init__()
        self.inject_at = tuple(inject_at)
        self.emb = nn.Embedding.from_pretrained(torch.from_numpy(emb), freeze=True)
        self.inp = nn.Linear(emb.shape[1], d, bias=False)
        self.pos = nn.Parameter(torch.zeros(T, d)); nn.init.normal_(self.pos, std=0.01)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(L))
        self.norm = nn.RMSNorm(d); self.head = nn.Linear(d, V, bias=False)
        self.arm = arm
        if arm in ("eng", "both"):
            self.inj = Inject(fdim, d)
            self.inj_more = nn.ModuleList(Inject(fdim, d) for _ in self.inject_at[1:])
        if arm in ("hash", "both"):
            self.htab = nn.Embedding(nh * hash_rows, hash_dim); nn.init.normal_(self.htab.weight, std=0.02)
            self.hash_rows = hash_rows; self.nh = nh
            self.inj2 = Inject(nh * hash_dim, d)

    def forward(self, x, feat=None, hid=None):
        h = self.inp(self.emb(x)) + self.pos[: x.shape[1]]
        g = None
        for i, b in enumerate(self.blocks):
            h = b(h)
            if i == self.inject_at[0] and self.arm in ("eng", "both"):
                h, g = self.inj(h, feat)
            elif i in self.inject_at[1:] and self.arm in ("eng", "both"):
                h, _ = self.inj_more[self.inject_at.index(i) - 1](h, feat)
            if i == 0 and self.arm in ("hash", "both"):
                off = torch.arange(self.nh, device=x.device) * self.hash_rows
                f = self.htab((hid % self.hash_rows) + off).flatten(-2)
                h, g = self.inj2(h, f)
        return self.head(self.norm(h)), g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["base", "eng", "hash", "both"], required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--emb", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    ap.add_argument("--seq", type=int, default=512); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1400); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--feat", default="eng4", choices=["eng4", "ds", "eng4+ds"], help="table features for the eng arm")
    ap.add_argument("--inject-at", default="0", help="block indices after which the table is injected (eng arms)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    E = np.load(a.emb)                                   # [Vused+1, 512] frozen
    vmap = np.load(a.emb.replace(".npy", "_vmap.npy"))   # full id -> local id (UNK = last)
    tr = np.memmap(os.path.join(a.data, "train.u32"), np.uint32, "r")
    va = np.memmap(os.path.join(a.data, "val.u32"), np.uint32, "r")
    ftr = fva = None
    if a.arm in ("eng", "both"):
        L = lambda n: np.load(os.path.join(a.data, n), mmap_mode="r")
        ftr = {}; fva = {}
        if "eng4" in a.feat:
            ftr["eng4"] = L("eng4_train.npy"); fva["eng4"] = L("eng4_val.npy")
        if "ds" in a.feat:
            ftr["ds"] = (L("ds_train.npy"), L("ds_train_s.npy")); fva["ds"] = (L("ds_val.npy"), L("ds_val_s.npy"))
    fdim = (256 if "eng4" in a.feat else 0) + (768 if "ds" in a.feat else 0)
    eng = None
    if a.arm in ("hash", "both"):
        from eng4 import Engram4
        eng = Engram4(with_value=False)
    V = E.shape[0]
    model = LM(E.astype(np.float32), V, a.arm, T=a.seq, fdim=fdim if a.arm in ("eng", "both") else 256, inject_at=[int(x) for x in a.inject_at.split(",")]).to(a.device)
    ntrain = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"arm {a.arm} trainable {ntrain/1e6:.1f}M vocab {V}", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))

    def get(arr, farr, starts):
        x = np.stack([arr[s: s + a.seq + 1] for s in starts]).astype(np.int64)
        xt = torch.from_numpy(vmap[x]).to(a.device)
        f = hid = None
        if farr is not None:
            fs = []
            if "eng4" in farr:
                fs.append(torch.from_numpy(np.stack([farr["eng4"][s: s + a.seq] for s in starts]).astype(np.float32)))
            if "ds" in farr:
                w = torch.from_numpy(np.stack([farr["ds"][0][s: s + a.seq] for s in starts])).view(torch.float8_e4m3fn).float()
                sc = torch.from_numpy(np.stack([farr["ds"][1][s: s + a.seq] for s in starts]).astype(np.float32))
                w = w.view(*w.shape[:3], 8, 32) * torch.exp2(sc - 127)[..., None]
                fs.append(w.reshape(w.shape[0], w.shape[1], 768) / 16.0)    # DS rows have norm ~15 -> ~1
            f = torch.cat(fs, -1).to(a.device)
        if eng is not None:
            hid = torch.from_numpy(np.stack([eng.row_ids(arr[max(0, s - 2): s + a.seq].astype(np.int64))[s - max(0, s - 2):]
                                             for s in starts])).to(a.device)
        return xt[:, :-1], xt[:, 1:], f, hid

    def evaluate():
        model.eval(); tot = 0.0; n = 0
        with torch.no_grad():
            for s0 in range(0, len(va) - a.seq - 1, a.seq * 8)[:40]:
                starts = [s0 + i * a.seq for i in range(8) if s0 + i * a.seq + a.seq + 1 < len(va)]
                x, y, f, hid = get(va, fva, starts)
                lg, _ = model(x, f, hid)
                tot += F.cross_entropy(lg.float().reshape(-1, V), y.reshape(-1), reduction="sum").item(); n += y.numel()
        model.train(); return tot / n

    log = []; t0 = time.time()
    for step in range(1, a.steps + 1):
        starts = rng.integers(0, len(tr) - a.seq - 2, a.batch)
        x, y, f, hid = get(tr, ftr, starts)
        with torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
            lg, g = model(x, f, hid)
        loss = F.cross_entropy(lg.float().reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 50 == 0:
            gm = float(g.mean()) if g is not None else 0
            print(f"step {step} loss {loss.item():.3f} gate {gm:.3f} {(time.time()-t0)/step:.2f}s/step", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            v = evaluate(); log.append({"step": step, "val_ce": v}); print(f"step {step} val_ce {v:.4f}", flush=True)
            os.makedirs(a.out, exist_ok=True)
            json.dump({"args": vars(a), "log": log}, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("emb.")}, os.path.join(a.out, "model.pt"))


if __name__ == "__main__":
    main()
