"""X-SEG: generation in "thought steps" (segments) instead of tokens. A big global causal transformer runs once per segment of S
tokens; a small local decoder (cache-sized, runs per token) renders the segment's tokens autoregressively conditioned on the
global state of the previous segments. Compare val CE with a plain token transformer at equal training tokens, and report the
DRAM bytes read per generated token on K6 (global params / S + local params), which sets decode speed (25.7 GB/s).

  python scripts/v9/x_seg_lm.py --arm seg --S 8 --out artifacts/v9/xseg_s8
  python scripts/v9/x_seg_lm.py --arm tok --out artifacts/v9/xseg_tok
"""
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
from x_eng4_lm import Block  # noqa: E402


class Stack(nn.Module):
    def __init__(self, d, L, h, T):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(T, d) * 0.01)
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(L)); self.norm = nn.RMSNorm(d)

    def forward(self, x):
        x = x + self.pos[: x.shape[1]]
        for b in self.blocks:
            x = b(x)
        return self.norm(x)


class TokLM(nn.Module):
    def __init__(self, E, V, d, L, h, T):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.from_numpy(E), freeze=True)
        self.inp = nn.Linear(E.shape[1], d, bias=False); self.st = Stack(d, L, h, T); self.head = nn.Linear(d, V, bias=False)

    def forward(self, x):
        return self.head(self.st(self.inp(self.emb(x))))

    def bytes_per_token(self, bpp):
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("emb.")) * bpp


class SegLM(nn.Module):
    """global over segments (input: concat of the segment's token embeddings), local decoder per segment"""
    def __init__(self, E, V, S, dg, Lg, hg, dl, Ll, hl, T):
        super().__init__()
        self.S = S; de = E.shape[1]
        self.emb = nn.Embedding.from_pretrained(torch.from_numpy(E), freeze=True)
        self.gin = nn.Linear(S * de, dg, bias=False); self.g = Stack(dg, Lg, hg, T // S + 1)
        self.g2l = nn.Linear(dg, dl * 2, bias=False)            # two prefix vectors for the local decoder
        self.lin = nn.Linear(de, dl, bias=False); self.l = Stack(dl, Ll, hl, S + 2); self.head = nn.Linear(dl, V, bias=False)

    def forward(self, x):                      # x [B, T] (T multiple of S); predicts x[:, 1:] style targets handled outside
        B, T = x.shape; S = self.S; ns = T // S
        e = self.emb(x)                                         # [B,T,de]
        seg = e.view(B, ns, S * e.shape[-1])
        g = self.g(self.gin(seg))                               # g_s summarises segments <= s
        g = torch.cat([torch.zeros_like(g[:, :1]), g[:, :-1]], 1)   # segment s is rendered from segments < s
        pre = self.g2l(g).view(B, ns, 2, -1)                    # [B,ns,2,dl]
        # local input for segment s: [pre0, pre1, tok_{s,0..S-2}] -> predicts tok_{s,0..S-1}
        tok = self.lin(e).view(B, ns, S, -1)
        loc = torch.cat([pre, tok[:, :, :-1]], 2).view(B * ns, S + 1, -1)
        h = self.l(loc)[:, 1:]                                  # outputs at pre1..tok_{S-2} -> S predictions
        return self.head(h).view(B, T, -1)

    def bytes_per_token(self, bpp):
        g = sum(p.numel() for n, p in self.named_parameters() if n.startswith(("gin", "g.", "g2l")))
        l = sum(p.numel() for n, p in self.named_parameters() if n.startswith(("lin", "l.", "head")))
        return (g / self.S + l) * bpp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["tok", "seg"], required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/data/v7t_qwen"); ap.add_argument("--emb", default="q4emb768.npy")
    ap.add_argument("--S", type=int, default=8); ap.add_argument("--seq", type=int, default=512); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tokens", type=float, default=12e6); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=512); ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--dg", type=int, default=1024); ap.add_argument("--Lg", type=int, default=8)
    ap.add_argument("--dl", type=int, default=384); ap.add_argument("--Ll", type=int, default=4)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--eval-every", type=int, default=500)
    a = ap.parse_args()
    torch.manual_seed(0); rng = np.random.default_rng(0)
    E = np.load(os.path.join(a.data, a.emb)).astype(np.float32); vm = np.load(os.path.join(a.data, a.emb.replace(".npy", "_vmap.npy")))
    V = E.shape[0]
    tr = np.memmap(os.path.join(a.data, "train.u32"), np.uint32, "r"); va = np.memmap(os.path.join(a.data, "val.u32"), np.uint32, "r")
    if a.arm == "tok":
        m = TokLM(E, V, a.d, a.L, a.d // 64, a.seq)
    else:
        m = SegLM(E, V, a.S, a.dg, a.Lg, a.dg // 64, a.dl, a.Ll, max(1, a.dl // 64), a.seq)
    m.to(a.device)
    params = [p for p in m.parameters() if p.requires_grad]
    info = {"trainable_M": sum(p.numel() for p in params) / 1e6, "MB_per_token_int8": m.bytes_per_token(1) / 1e6,
            "MB_per_token_4bit": m.bytes_per_token(0.5) / 1e6}
    info["k6_tok_s_4bit_bw_bound"] = 25.7e3 / info["MB_per_token_4bit"]
    print(json.dumps(info), flush=True)
    steps = int(a.tokens // (a.batch * a.seq))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    os.makedirs(a.out, exist_ok=True); log = []

    def batch(arr, starts):
        x = torch.from_numpy(vm[np.stack([arr[s: s + a.seq + 1] for s in starts]).astype(np.int64)]).to(a.device)
        return x

    def loss_of(x):
        with torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
            if a.arm == "tok":
                lg = m(x[:, :-1]); y = x[:, 1:]
            else:                                  # seg model predicts every token of x[:, :seq] from earlier tokens
                lg = m(x[:, :-1]); y = x[:, :-1]
        return F.cross_entropy(lg.float().reshape(-1, V), y.reshape(-1))

    def evaluate():
        m.eval(); tot = []
        with torch.no_grad():
            n = len(va) - a.seq - 2
            for s0 in range(0, n, n // 48)[:48]:
                tot.append(loss_of(batch(va, [s0])).item())
        m.train(); return float(np.mean(tot))

    t0 = time.time()
    for step in range(1, steps + 1):
        loss = loss_of(batch(tr, rng.integers(0, len(tr) - a.seq - 2, a.batch)))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        if step % 100 == 0:
            print(f"step {step}/{steps} loss {loss.item():.3f} {(time.time()-t0)/step:.2f}s/step", flush=True)
        if step % a.eval_every == 0 or step == steps:
            v = evaluate(); log.append({"step": step, "val_ce": v}); print(f"step {step} val_ce {v:.4f}", flush=True)
            json.dump({"args": vars(a), "info": info, "log": log}, open(os.path.join(a.out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
