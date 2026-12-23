"""X-CORE-WB: latent think inside our own generator. A trained core0 reads a register program written in natural language
(EN/JA, several phrasings) and must *generate* the answer token. Arm `wb`: a workbench (registers updated once per line from
the core's own block-k states, as in X-THINK-PRE) is read back by every later token through a gated cross-attention after
block k. Arm `base`: the same core fine-tuned on the same data without the workbench. Train L 2..8, test L up to 32,
train / held-out / novel phrasings.

  python scripts/v9/x_core_wb.py --ckpt artifacts/v9/core0_igpu/ckpt.pt --arm wb --out artifacts/v9/xcorewb_wb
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x_think_pre as XT  # noqa: E402
from core0 import Core0, _softstart  # noqa: E402
from x_think_pre import NREG, NVAL, UNDEF, Workbench  # noqa: E402


class Reader(nn.Module):
    """tokens attend over the NREG register slots of the state they are allowed to see"""
    def __init__(self, d, heads=4):
        super().__init__()
        self.val = nn.Linear(NVAL, d); self.rid = nn.Parameter(torch.randn(NREG, d) * 0.02)
        self.q = nn.Linear(d, d, bias=False); self.k = nn.Linear(d, d, bias=False); self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False); nn.init.zeros_(self.o.weight)
        self.n = nn.RMSNorm(d); self.h = heads

    def forward(self, h, regs):                     # h [B,T,d], regs [B,T,NREG,NVAL] (state visible at each token)
        B, T, D = h.shape; H = self.h; dh = D // H
        R = self.val(regs) + self.rid                # [B,T,NREG,d]
        q = self.q(self.n(h)).view(B, T, H, dh)
        k = self.k(R).view(B, T, NREG, H, dh); v = self.v(R).view(B, T, NREG, H, dh)
        att = torch.einsum("bthd,btrhd->bthr", q, k) / math.sqrt(dh)
        out = torch.einsum("bthr,btrhd->bthd", att.softmax(-1), v).reshape(B, T, D)
        return h + self.o(out)


def build_batch(rng, tok, B, L, split, lmin=2, lmax=8):
    progs, tg, Ls, ans = XT.batch(rng, B, L, split, lmin, lmax)
    seqs, lidx, apos = [], [], []
    for b, lines in enumerate(progs):
        ids = tok.encode("Program:\n"); li = [-1] * len(ids)
        for j, line in enumerate(lines):
            t = tok.encode(line + "\n"); ids += t; li += [j] * len(t)
        q = tok.encode("Q: x = ?\nA: "); ids += q; li += [len(lines)] * len(q)
        apos.append(len(ids) - 1)                     # position whose next token is the answer
        ids += tok.encode(str(int(ans[b]))); li += [len(lines)]
        seqs.append(ids); lidx.append(li)
    T = max(len(s) for s in seqs)
    x = torch.full((B, T), 248044, dtype=torch.long); li = torch.full((B, T), -2, dtype=torch.long)
    for b, (s, l) in enumerate(zip(seqs, lidx)):
        x[b, :len(s)] = torch.tensor(s); li[b, :len(l)] = torch.tensor(l)
    return x, li, torch.tensor(apos), tg, Ls, ans


class Engf:
    """cached Engram features (PCA basis of the core's training data) for arbitrary token batches"""
    def __init__(self, meta, table, proj):
        from eng4 import Engram4
        self.E = Engram4(meta=meta, table=table); self.E.cache = {}
        self.WP = (self.E.W.T @ np.load(proj).astype(np.float32)).astype(np.float32)

    def __call__(self, x):
        out = np.zeros((*x.shape, self.WP.shape[1]), np.float32)
        for b in range(x.shape[0]):
            out[b] = self.E.emb(x[b].numpy()) @ self.WP
        return torch.from_numpy(out)


def forward(core, x, vm, feat, li, Ls, wb, reader, k, dev, probe=None):
    """core forward with the workbench read after block k; returns logits and per-line register logits"""
    xs = torch.from_numpy(vm[x.numpy()]).to(dev)
    h = core.inp(core.emb(xs)) + core.pos[: x.shape[1]]
    f = feat.to(dev) if feat is not None else None
    outs = None
    for i, blk in enumerate(core.blocks):
        h = blk(h)
        if core.inj is not None and i in core.inject_at:
            h, _ = core.inj[core.inject_at.index(i)](h, f)
        if probe is not None and i == k:          # same intermediate supervision as wb, but nothing is read back
            B, T, D = h.shape; Lm = int(Ls.max()); lid = li.to(dev)
            m = ((lid >= 0) & (lid < Lm)).float(); idx = lid.clamp(0, Lm - 1)
            pool = torch.zeros(B, Lm, D, device=dev, dtype=h.dtype).scatter_add_(1, idx[..., None].expand(-1, -1, D), h * m[..., None].to(h.dtype))
            cnt = torch.zeros(B, Lm, device=dev).scatter_add_(1, idx, m).clamp_min(1)
            # register state after line t from the core's states of lines <= t (causal prefix mean)
            cum = (pool.float().cumsum(1) / cnt.cumsum(1)[..., None])
            pl = probe(cum).view(B, Lm, NREG, NVAL)
            outs = [(None, pl[:, t]) for t in range(Lm)]
        if wb is not None and i == k:
            B, T, D = h.shape; Lm = int(Ls.max())
            lid = li.to(dev)
            m = ((lid >= 0) & (lid < Lm)).float()
            idx = lid.clamp(0, Lm - 1)
            pool = torch.zeros(B, Lm, D, device=dev, dtype=h.dtype).scatter_add_(1, idx[..., None].expand(-1, -1, D), h * m[..., None].to(h.dtype))
            cnt = torch.zeros(B, Lm, device=dev).scatter_add_(1, idx, m).clamp_min(1)
            outs = wb.run((pool.float() / cnt[..., None]), Lm)              # list of (state [B,NREG,NVAL], logits)
            init = torch.full((B, 1, NREG, NVAL), 1.0 / NVAL, device=dev)
            states = torch.cat([init] + [o[0][:, None] for o in outs], 1)   # [B, Lm+1, ...]: index s = lines completed
            done = lid.clamp(min=0)                                # tokens of line j see j completed lines; question sees all
            done = torch.minimum(done, Ls.to(dev)[:, None])
            regs = states[torch.arange(B, device=dev)[:, None], done]
            h = reader(h, regs.to(h.dtype) if h.dtype != regs.dtype else regs)
    return core.head(core.norm(h)), outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--arm", choices=["wb", "base", "probe"], default="wb")
    ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-core", type=float, default=1e-4); ap.add_argument("--lr-wb", type=float, default=1e-3)
    ap.add_argument("--aux-w", type=float, default=1.0); ap.add_argument("--k", type=int, default=-1, help="block after which the workbench is read (default L/2-1)")
    ap.add_argument("--templates", default="artifacts/v9/xtp_templates.json"); ap.add_argument("--train-tmpl", type=int, default=2)
    ap.add_argument("--tok", default=os.path.expanduser("~/hf/Qwen3.5-0.8B"))
    ap.add_argument("--meta", default="data/models/q4/eng4_meta.npz")
    ap.add_argument("--table", default="data/models/q4/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf")
    ap.add_argument("--proj", default="data/data/v7t_qwen/eng4_val.npy.proj.npy")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--eval-every", type=int, default=1000); ap.add_argument("--eval-n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lm-data", default="", help="dir with train.u32/val.u32 + eng4_train.npy/eng4_val.npy: mix plain LM loss in")
    ap.add_argument("--lm-w", type=float, default=0.0); ap.add_argument("--lm-seq", type=int, default=512); ap.add_argument("--lm-batch", type=int, default=8)
    ap.add_argument("--seg", type=int, default=32, help="workbench segment length (tokens) on plain text")
    a = ap.parse_args()
    _softstart(a.device)
    torch.manual_seed(a.seed); rng = random.Random(a.seed)
    XT.TRAIN_TMPL = a.train_tmpl
    if a.templates and os.path.exists(a.templates):
        XT.load_templates(a.templates)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False); ca = s["args"]
    E = np.load(os.path.join(ca["data"], ca["emb"])).astype(np.float32)
    vm = np.load(os.path.join(ca["data"], ca["emb"].replace(".npy", "_vmap.npy")))
    use_eng = not ca.get("no_eng", False)
    core = Core0(E, E.shape[0], ca["d"], ca["layers"], ca["heads"], ca["seq"], fdim=256 if use_eng else 0,
                 inject_at=[int(v) for v in ca["inject_at"].split(",")], hash_rows=0)
    print("load", core.load_state_dict(s["model"], strict=False), flush=True)
    core.to(a.device)
    feats = Engf(a.meta, a.table, a.proj) if use_eng else None
    k = a.k if a.k >= 0 else ca["layers"] // 2 - 1
    wb = rd = pr = None
    groups = [{"params": [p for p in core.parameters() if p.requires_grad], "lr": a.lr_core}]
    if a.arm == "wb":
        wb = Workbench(ca["d"]).to(a.device); rd = Reader(ca["d"]).to(a.device)
        groups.append({"params": list(wb.parameters()) + list(rd.parameters()), "lr": a.lr_wb})
    if a.arm == "probe":
        pr = nn.Linear(ca["d"], NREG * NVAL).to(a.device); groups.append({"params": list(pr.parameters()), "lr": a.lr_wb})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    os.makedirs(a.out, exist_ok=True); log = []

    def run(x, li, apos, tg, Ls):
        f = feats(x) if feats is not None else None
        with torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
            lg, outs = forward(core, x, vm, f, li, Ls, wb, rd, k, a.device, pr)
        la = lg[torch.arange(len(apos)), apos.to(a.device)].float()
        return la, outs

    ans_ids = torch.tensor([vm[tok.encode(str(v))[0]] for v in range(NVAL)], device=a.device)

    @torch.no_grad()
    def evaluate():
        core.eval(); res = {}
        for split in ("train", "held", "novel"):
            r2 = random.Random(1234)
            for L in (2, 4, 8, 12, 16, 24, 32):
                acc = 0; n = 0
                for _ in range(max(1, a.eval_n // 32)):
                    x, li, apos, tg, Ls, ans = build_batch(r2, tok, 32, L, split)
                    la, _ = run(x, li, apos, tg, Ls)
                    acc += int((la.argmax(-1) == ans_ids[ans.to(a.device)]).sum()); n += len(ans)
                res[f"{split}_L{L}"] = round(acc / n, 3)
        core.train(); return res

    lm = None
    if a.lm_data and a.lm_w > 0:
        lm = {sp: (np.memmap(os.path.join(a.lm_data, f"{sp}.u32"), np.uint32, "r"),
                   np.load(os.path.join(a.lm_data, f"eng4_{sp}.npy"), mmap_mode="r") if use_eng else None) for sp in ("train", "val")}
    nprng = np.random.default_rng(a.seed)

    def lm_loss(sp, starts):
        toks, ft = lm[sp]
        x = torch.from_numpy(np.stack([toks[s0: s0 + a.lm_seq + 1] for s0 in starts]).astype(np.int64))
        f = torch.from_numpy(np.stack([ft[s0: s0 + a.lm_seq] for s0 in starts]).astype(np.float32)) if ft is not None else None
        T = a.lm_seq; B = len(starts)
        li = (torch.arange(T) // a.seg)[None].expand(B, -1).contiguous()      # fixed segments on plain text
        Ls = torch.full((B,), T // a.seg)
        with torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
            lg, _ = forward(core, x[:, :-1], vm, f, li, Ls, wb, rd, k, a.device, pr)
        y = torch.from_numpy(vm[x[:, 1:].numpy()]).to(a.device)
        return F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1))

    @torch.no_grad()
    def lm_val():
        core.eval(); n = len(lm["val"][0]) - a.lm_seq - 2
        v = float(np.mean([lm_loss("val", [s0]).item() for s0 in range(0, n, n // 32)[:32]])); core.train(); return v

    if lm is not None:
        v0 = lm_val(); log.append({"step": 0, "lm_val": v0}); print(f"step 0 lm_val {v0:.4f}", flush=True)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        x, li, apos, tg, Ls, ans = build_batch(rng, tok, a.batch, 0, "train")
        la, outs = run(x, li, apos, tg, Ls)
        loss = F.cross_entropy(la, ans_ids[ans.to(a.device)])
        aux = torch.zeros((), device=a.device)
        if outs is not None and a.aux_w > 0:
            tgd = tg.to(a.device)
            for t, (_, rl) in enumerate(outs):
                aux = aux + F.cross_entropy(rl.float().reshape(-1, NVAL), tgd[:, t].reshape(-1), ignore_index=UNDEF)
            aux = aux / len(outs)
        tot = loss + a.aux_w * aux
        lml = torch.zeros(())
        if lm is not None:
            lml = lm_loss("train", nprng.integers(0, len(lm["train"][0]) - a.lm_seq - 2, a.lm_batch))
            tot = tot + a.lm_w * lml
        tot.backward()
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        if step % 100 == 0:
            print(f"step {step} ans {loss.item():.4f} aux {aux.item():.4f} lm {lml.item():.4f} {(time.time()-t0)/step:.2f}s/step", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate()
            if lm is not None:
                r["lm_val"] = round(lm_val(), 4)
            log.append({"step": step, **r}); print(f"step {step} {json.dumps(r)}", flush=True)
            json.dump({"args": vars(a), "log": log}, open(os.path.join(a.out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
