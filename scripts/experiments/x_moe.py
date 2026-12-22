"""X-MOE: does sparse learned capacity (MoE experts, 'SSD MoE' in v7) improve language-model val loss at similar
active compute? Small byte/BPE LM on mix_v1 (V64), dense vs MoE (E experts, top-k) with the same DeltaNet mixers.

Measures: train/val bpb (unmasked tokens), time/tokens per s, active/total params, routing stats (expert usage, entropy),
and simulated expert paging (SSD bytes/token; LRU hit rate for a RAM cache holding C experts).

  V4_DATA=data/data/mix_v1_k64 PYTHONPATH=src .venv/bin/python scripts/x_moe.py \
      --moe 16 --topk 2 --hid 128 --minutes 10 --d 128 --layers 4 --batch 16 --seq 256 --threads 6 --out artifacts/v7/xmoe
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from iyafai.v4.data import Mix                          # noqa: E402
from iyafai.v4.layers import Block, RMSNorm, DeltaLayer, AttnLayer, Lin  # noqa: E402


class Expert(nn.Module):
    def __init__(self, d, hid):
        super().__init__()
        self.up = Lin(d, 2 * hid)
        self.down = Lin(hid, d)

    def forward(self, x):
        a, b = self.up(x).chunk(2, -1)
        return self.down(F.silu(a) * b)


class MoEBlock(nn.Module):
    def __init__(self, d, heads, E=8, topk=2, hid=None):
        super().__init__()
        hid = hid or d
        self.E, self.topk = E, topk
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.mix = DeltaLayer(d, heads)
        self.router = nn.Linear(d, E, bias=False)
        self.experts = nn.ModuleList(Expert(d, hid) for _ in range(E))
        self.aux = 0.0

    def forward(self, x, state=None, stats=None):
        B, T, D = x.shape
        y, st = self.mix(self.n1(x), state)
        x = x + y
        hn = self.n2(x)
        logits = self.router(hn)
        probs = F.softmax(logits, -1)
        topv, topi = probs.topk(self.topk, -1)
        w = topv / topv.sum(-1, keepdim=True)
        flat = hn.reshape(-1, D)
        out = torch.zeros_like(flat)
        usage = torch.zeros(self.E, device=x.device)
        for e in range(self.E):
            sel = (topi == e)                                  # (B,T,k)
            we = (w * sel).sum(-1).reshape(-1)
            idx = we.nonzero(as_tuple=False).squeeze(-1)
            if len(idx):
                out.index_add_(0, idx, self.experts[e](flat[idx]) * we[idx, None])
            usage[e] = float(sel.float().sum())
        out = out.view(B, T, D)
        if self.training:                                      # switch-style load-balance aux (scale small)
            frac = probs.mean(dim=(0, 1))
            imp = probs.reshape(-1, self.E).mean(0)
            self.aux = self.E * (frac * imp).sum()
        if stats is not None:
            stats["usage"] += usage.cpu()
            stats["entropy"] += float(-(probs * (probs.clamp_min(1e-9).log())).sum(-1).mean())
            stats["calls"] += B * T
            for b in range(B):
                stats["tok_experts"].append(tuple(sorted(set(topi[b].reshape(-1).tolist()))))
        return x + out, st


class LM(nn.Module):
    def __init__(self, V, d, heads, layers, moe=0, topk=2, hid=None, attn_every=0):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList()
        for i in range(layers):
            kind = "A" if (attn_every and (i + 1) % attn_every == 0) else "D"
            if moe:
                b = MoEBlock(d, heads, moe, topk, hid)
                b.kind = kind
                if kind == "A":
                    b.mix = AttnLayer(d, heads)
                self.blocks.append(b)
            else:
                self.blocks.append(Block(kind, d, heads))
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.emb.weight
        self.moe = moe

    def forward(self, x, stats=None):
        h = self.emb(x)
        for b in self.blocks:
            if self.moe and isinstance(b, MoEBlock):
                h, _ = b(h, stats=stats)
            else:
                h, _ = b(h)
        return self.head(self.norm(h))

    def aux(self):
        return sum(b.aux for b in self.blocks if isinstance(b, MoEBlock)) / max(1, len(self.blocks))


def n_active(m):
    if not getattr(m, "moe", 0):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)
    tot = 0
    for name, p in m.named_parameters():
        if ".experts." in name:
            continue
        tot += p.numel()
    # count one expert under topk
    exp_p = sum(p.numel() for n, p in m.named_parameters() if ".experts.0." in n)
    return tot + exp_p * 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/v7/xmoe")
    ap.add_argument("--moe", type=int, default=0, help="number of experts (0 = dense)")
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--hid", type=int, default=0, help="expert hidden size (0 = d)")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--tokens", type=float, default=0, help="stop after this many tokens (0 = minutes only)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=30)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--aux-w", type=float, default=0.01)
    ap.add_argument("--cache", type=float, default=0.25, help="simulated RAM cache fraction of experts (for paging stats)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--hard-frac", type=float, default=0.0, help="keep only the top fraction of loss tokens per batch (0=off)")
    ap.add_argument("--skip-easy", type=float, default=0.0, help="skip backward on batches below this recent-loss quantile (0=off)")
    ap.add_argument("--skip-warmup", type=int, default=30)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    mix = Mix(os.environ.get("V4_DATA", "data/data/mix_v1_k64"))
    V = 65536
    dev = a.device
    m = LM(V, a.d, a.heads, a.layers, a.moe, a.topk, a.hid or None).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    n_act, n_tot = n_active(m), sum(p.numel() for p in m.parameters())
    print(f"params total {n_tot/1e6:.2f}M active {n_act/1e6:.2f}M V={V} moe={a.moe} topk={a.topk} hid={a.hid or a.d}", flush=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    log.write(json.dumps({"args": vars(a), "params_total": n_tot, "params_active": n_act}) + "\n")
    rng = mix.rng

    @torch.no_grad()
    def evaluate():
        m.eval()
        ls, ns = 0.0, 0.0
        for _ in range(a.eval_batches):
            x, mask = mix.batch(a.batch, a.seq, "val", rng)
            x, mask = x.to(dev), mask.to(dev)
            lg = m(x[:, :-1])
            l = F.cross_entropy(lg.reshape(-1, V), x[:, 1:].reshape(-1), reduction="none", ignore_index=0)
            mm = mask[:, 1:].reshape(-1) * (x[:, 1:].reshape(-1) != 0)
            ls += float((l * mm).sum()); ns += float(mm.sum())
        m.train()
        return ls / max(1.0, ns) / math.log(2)

    def paging_stats(tok_experts):
        # LRU over expert ids; cost = loading a non-cached expert once per token (bytes = expert params * 2 bit? use bf16 2B?)
        cap = max(1, int(round(a.cache * a.moe)))
        cache, lru, hits, loads = set(), deque(), 0, 0
        for es in tok_experts:
            for e in es:
                if e in cache:
                    hits += 1
                    try: lru.remove(e)
                    except ValueError: pass
                else:
                    loads += 1
                    if len(cache) >= cap:
                        old = lru.popleft(); cache.discard(old)
                    cache.add(e)
                lru.append(e)
        return hits / max(1, hits + loads), loads

    t0 = time.time()
    step = tok = 0
    trained = skipped = 0
    rec_loss = []
    last_eval = time.time()
    best = 9.9
    while True:
        el = time.time() - t0
        if el > a.minutes * 60 or (a.tokens and tok >= a.tokens):
            break
        x, mask = mix.batch(a.batch, a.seq, "train", rng)
        x, mask = x.to(dev), mask.to(dev)
        stats = {"usage": torch.zeros(a.moe) if a.moe else None, "entropy": 0.0, "calls": 0, "tok_experts": []} if a.moe else None
        opt.zero_grad(set_to_none=True)
        lg = m(x[:, :-1], stats=stats)
        l = F.cross_entropy(lg.reshape(-1, V), x[:, 1:].reshape(-1), reduction="none", ignore_index=0)
        mm = mask[:, 1:].reshape(-1) * (x[:, 1:].reshape(-1) != 0)
        if a.hard_frac > 0:
            sel = mm > 0
            with torch.no_grad():
                q = torch.quantile(l.detach()[sel].float(), 1 - a.hard_frac) if sel.any() else 0.0
            mm = mm * (l.detach() >= q).float()
        loss = (l * mm).sum() / mm.sum().clamp_min(1)
        if a.moe:
            loss = loss + a.aux_w * m.aux()
        lv = float(loss.detach())
        skip = False
        if a.skip_easy > 0 and len(rec_loss) >= a.skip_warmup:
            sr = sorted(rec_loss)
            thr = sr[min(len(sr) - 1, int(a.skip_easy * len(sr)))]
            skip = lv < thr
        rec_loss.append(lv)
        if len(rec_loss) > a.skip_warmup * 4:
            rec_loss.pop(0)
        if skip:
            opt.zero_grad(set_to_none=True)
            skipped += 1
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            trained += 1
        step += 1; tok += a.batch * (a.seq - 1)
        if step % a.eval_every == 0:
            v = evaluate()
            rec = {"step": step, "tok": int(tok), "tok_s": round(tok / max(1e-9, time.time() - t0), 0),
                   "train_bpb": round(float(loss) / math.log(2), 4), "val_bpb": round(v, 4),
                   "trained": trained, "skipped": skipped}
            if a.moe and stats is not None:
                u = stats["usage"]
                rec["expert_frac"] = [round(float(x), 3) for x in (u / max(1.0, u.sum())).tolist()]
                rec["route_entropy"] = round(stats["entropy"] / max(1, a.batch * a.seq if False else 1), 3)
            print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if v < best:
                best = v
                torch.save({"model": m.state_dict(), "args": vars(a), "val_bpb": v}, os.path.join(a.out, "ckpt.pt"))
    v = evaluate()
    out = {"val_bpb": round(v, 4), "params_total": n_tot, "params_active": n_act, "tok": int(tok), "sec": round(time.time() - t0, 1),
           "trained": trained, "skipped": skipped}
    if a.moe:
        # paging stats on one training batch's routing
        _, _ = mix.batch(1, 2, "train", rng)
        stats = {"usage": torch.zeros(a.moe), "entropy": 0.0, "calls": 0, "tok_experts": []}
        with torch.no_grad():
            x, _ = mix.batch(8, a.seq, "train", rng); x = x.to(dev); m(x, stats=stats)
        hit, loads = paging_stats(stats["tok_experts"])
        exp_bytes = sum(p.numel() for n, p in m.named_parameters() if ".experts.0." in n) * 2 / 8  # int2 bytes
        out.update({"cache_hit": round(hit, 3), "ssd_loads_per_tok": round(loads / sum(len(e) for e in stats["tok_experts"]), 3),
                    "ssd_KB_per_tok": round(loads * exp_bytes / max(1, len(stats["tok_experts"])) / 1024, 1)})
    print(json.dumps(out), flush=True)
    log.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
