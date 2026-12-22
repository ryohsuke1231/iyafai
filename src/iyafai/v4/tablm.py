"""X-TAB1: v4 core + collision-free n-gram table features (S1a, docs/V4_SSD_PLAN.md) vs the same core without them.

Data and features come from scripts/v4_tab_build.py (training subset with leave-one-out counts, val split). For each
order o and position t the table gives the top-4 next tokens after the o tokens ending at t, their counts and the
context total. The core sees, per order, the count-weighted mean of the candidates' embeddings (its own tied table)
plus log-count features, projected to d and added to the input embedding (--tab in) and optionally also to the final
hidden state (--tab inout). The projections start at zero, so step 0 equals the baseline. No fixed interpolation.

  python -m iyafai.v4.tablm --tabdir ~/tab/s1a --out runs/xtab1_base --tab none
  python -m iyafai.v4.tablm --tabdir ~/tab/s1a --out runs/xtab1_in --tab in --orders 2,3,4,6,8,12,16
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from .core import Core, CoreConfig, count_params, chunked_ce
from .lm import PRESETS

STOP = []
SAVE_SEC = int(os.environ.get("IYAFAI_SAVE_SEC", "300"))     # power cuts: lose at most 5 min


class TabData:
    def __init__(self, d, split, orders, T, block):
        self.x = np.load(os.path.join(d, f"{split}.npy"), mmap_mode="r")
        self.y = np.load(os.path.join(d, f"{split}_next.npy"), mmap_mode="r")
        self.blocks = np.load(os.path.join(d, f"{split}_blocks.npy"))
        self.starts = np.concatenate([[0], np.cumsum(self.blocks[:, 2])])[:-1]
        self.f = {o: [np.load(os.path.join(d, "feat", f"{split}_o{o}_{k}.npy"), mmap_mode="r") for k in ("tok", "cnt", "tot")]
                  for o in orders}
        self.orders, self.T = orders, T
        self.ok = np.nonzero(self.blocks[:, 2] >= T)[0]

    def window(self, s):
        T = self.T
        x = torch.from_numpy(np.asarray(self.x[s:s + T]).astype(np.int64))
        y = torch.from_numpy(np.asarray(self.y[s:s + T]).astype(np.int64))
        if not self.orders:                  # --tab none: don't read features it never uses (2026-12-16: the base run
            z = torch.zeros(T, 0, 4)         # was I/O-bound on the 91 GB feature mmaps, GPU 0-65% busy)
            return x, y, z.long(), z, torch.zeros(T, 0)
        tok = np.stack([np.asarray(self.f[o][0][s:s + T]) for o in self.orders], 1).astype(np.int64)    # (T,O,4)
        cnt = np.stack([np.asarray(self.f[o][1][s:s + T]) for o in self.orders], 1).astype(np.float32)
        tot = np.stack([np.asarray(self.f[o][2][s:s + T]) for o in self.orders], 1).astype(np.float32)  # (T,O)
        return x, y, torch.from_numpy(tok), torch.from_numpy(cnt), torch.from_numpy(tot)

    def batch(self, B, rng):
        bi = rng.choice(self.ok, size=B)
        offs = [int(self.starts[b] + rng.integers(0, self.blocks[b, 2] - self.T + 1)) for b in bi]
        return [torch.stack(z) for z in zip(*[self.window(s) for s in offs])]

    def fixed(self, n, seed=1):
        rng = np.random.default_rng(seed)
        bi = rng.choice(self.ok, size=n)
        offs = [int(self.starts[b] + rng.integers(0, self.blocks[b, 2] - self.T + 1)) for b in bi]
        return offs, self.blocks[bi, 0]


class TabLM(nn.Module):
    def __init__(self, cfg, n_orders, mode):
        super().__init__()
        self.core = Core(cfg)
        self.mode, self.O = mode, n_orders
        if mode != "none":
            fin = n_orders * (cfg.d + 3)
            self.tab_in = nn.Linear(fin, cfg.d, bias=False)
            nn.init.zeros_(self.tab_in.weight)
            if mode == "inout":
                self.tab_out = nn.Linear(fin, cfg.d, bias=False)
                nn.init.zeros_(self.tab_out.weight)

    def feats(self, tok, cnt, tot):
        """tok/cnt (B,T,O,4), tot (B,T,O) -> (B,T,O*(d+3))"""
        E = self.core.emb.weight
        p = cnt / tot.clamp(min=1)[..., None]                                   # counts of other occurrences
        v = torch.nn.functional.embedding_bag(tok.reshape(-1, 4), E, per_sample_weights=p.reshape(-1, 4).to(E.dtype),
                                              mode="sum").view(*tok.shape[:-1], E.shape[1])   # (B,T,O,d), no (..,4,d)
        v = v / E[1:].pow(2).mean().sqrt().clamp(min=1e-6)
        s = torch.stack([torch.log1p(tot) / 5, (tot > 0).float(), p[..., 0]], -1)
        return torch.cat([v, s], -1).flatten(2)

    def forward(self, x, tok=None, cnt=None, tot=None):
        e = self.core.emb(x)
        if self.mode == "none":
            return self.core.hidden(emb=e)
        f = self.feats(tok, cnt, tot).to(e.dtype)
        h = self.core.hidden(emb=e + self.tab_in(f))
        if self.mode == "inout":
            h = h + self.tab_out(f)
        return h


@torch.no_grad()
def evaluate(m, val, offs, srcs, names, dev, bs=8):
    m.eval()
    tot, cnt = {}, {}
    for i in range(0, len(offs), bs):
        ws = [val.window(s) for s in offs[i:i + bs]]
        x, y, tk, ct, tt = (torch.stack(z).to(dev) for z in zip(*ws))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            h = m(x, tk, ct, tt)
            for j in range(len(ws)):
                lg = m.core.logits(h[j]).float()
                l = torch.nn.functional.cross_entropy(lg, y[j], reduction="sum").item()
                n = names[int(srcs[i + j])]
                tot[n] = tot.get(n, 0.0) + l; cnt[n] = cnt.get(n, 0) + y.shape[1]
    m.train()
    out = {"val_loss": round(sum(tot.values()) / sum(cnt.values()), 4)}
    out.update({f"loss_{k}": round(tot[k] / cnt[k], 4) for k in sorted(tot)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tabdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tab", default="in", choices=["none", "in", "inout"])
    ap.add_argument("--orders", default="2,3,4,6,8,12,16")
    ap.add_argument("--preset", default="H8")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--tokens", type=float, default=2e8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-windows", type=int, default=256)
    ap.add_argument("--emb-init", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: STOP.append(1))
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = a.device
    sub = json.load(open(os.path.join(a.tabdir, "subset.json")))
    names = sub["sources"]
    orders = [int(o) for o in a.orders.split(",")]
    used = orders if a.tab != "none" else []
    tr = TabData(a.tabdir, "sub", used, a.seq, sub["block"])
    val = TabData(a.tabdir, "val", used, a.seq, sub["block"])
    voc_n = int(np.load(os.path.join(sub["data"], "keep.npy")).shape[0]) + 1
    cfg = CoreConfig(vocab=voc_n, d=a.d, heads=a.heads, **PRESETS[a.preset])
    m = TabLM(cfg, len(orders), a.tab)
    if a.emb_init:
        from .optim import emb_from_teacher
        with torch.no_grad():
            m.core.emb.weight.copy_(emb_from_teacher(a.emb_init, a.d))
    m = m.to(dev)
    from .optim import Combo
    opt = Combo(m, a.lr, fused=dev.startswith("cuda"))
    tok_step = a.batch * a.seq
    total = int(a.tokens // tok_step)
    step, t_used = 0, 0.0
    ck = os.path.join(a.out, "ckpt.pt")
    rng = np.random.default_rng(a.seed)
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        m.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        step, t_used = s["step"], s["t_used"]
        rng = np.random.default_rng(a.seed + step)
        print(f"resumed at step {step}", flush=True)
    offs, vsrc = val.fixed(a.eval_windows)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    if step == 0:
        log.write(json.dumps({"args": vars(a), "params": count_params(m), "params_core": count_params(m.core)}) + "\n")
    print(f"xtab1 tab={a.tab} orders={orders}: {count_params(m)/1e6:.1f}M params, {total} steps x {tok_step} tok", flush=True)

    def save():
        torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "step": step, "t_used": t_used,
                    "cfg": cfg.to_dict(), "args": vars(a)}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)

    # batches are read by background threads (2026-12-16: reading 7 orders of features from mmaps in the training
    # thread left the GPU idle half the time). Each batch draws its offsets from its own rng (seed, step), so the
    # data order is the same with any number of threads and after a resume.
    import threading
    nthr, ahead, lk = 4, 16, threading.Lock()
    nxt, cur, ready = [step], [step], {}

    def reader():
        while not STOP:
            with lk:
                i = nxt[0]
                if i >= total:
                    return
                if i >= cur[0] + ahead:                      # bounded read-ahead
                    i = None
                else:
                    nxt[0] += 1
            if i is None:
                time.sleep(0.005)
                continue
            b = tr.batch(a.batch, np.random.default_rng([a.seed, i]))
            with lk:
                ready[i] = b

    for _ in range(nthr):
        threading.Thread(target=reader, daemon=True).start()

    def get_batch(i):
        while True:
            with lk:
                if i in ready:
                    cur[0] = i + 1
                    return ready.pop(i)
            time.sleep(0.002)

    from iyafai.softstart import ramp; ramp(dev)                 # GPU load step from idle tripped the PSU (2026-12-14)
    t0, last, tl, nl = time.time(), time.time(), 0.0, 0
    while step < total:
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * (min(1.0, (total - step) / (0.2 * total)) * 0.9 + 0.1)   # WSD
        for g in opt.param_groups:
            g["lr"] = lr
        m.core.new_step()
        x, y, tk, ct, tt = (z.to(dev, non_blocking=True) for z in get_batch(step))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            h = m(x, tk, ct, tt)
            loss = chunked_ce(m.core, h, y, torch.ones_like(y, dtype=torch.float32))
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            m.core.emb.weight[0].zero_()
        step += 1
        tl += loss.item(); nl += 1
        if step % 50 == 0:
            el = time.time() - t0
            rec = {"step": step, "loss": round(tl / nl, 4), "lr": round(lr, 6), "gn": round(float(gn), 3),
                   "tok_s": round(50 * tok_step / el), "min": round((t_used + el) / 60, 1)}
            t_used += el; t0 = time.time(); tl, nl = 0.0, 0
            print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if step % a.eval_every == 0 or step == total:
            ev = evaluate(m, val, offs, vsrc, names, dev)
            rec = {"step": step, "tokens": step * tok_step, "eval": ev}
            print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            t0 = time.time()
        if time.time() - last > SAVE_SEC or step == total:
            save(); last = time.time()
        if STOP:
            save(); print("stopped by signal", flush=True); sys.exit(143)
    print("done", flush=True)


if __name__ == "__main__":
    main()
