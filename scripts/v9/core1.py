"""core1: continue a core0 model on a MIXTURE of sources (pretraining text + published teacher outputs in chat form), with Qwen4
Engram features computed on the fly (`eng_online.py`, no precomputed feature files) and per-token loss masks (only assistant tokens of
chat data are targets). KD from teacher top-k only where a source has it (rows inside the top-k range).

  python scripts/v9/core1.py --init ~/runs/v9/core0_eng/ckpt.pt --out ~/runs/v9/core1 \
     --mix "~/data/v9_qmix/train.u32=0.4,~/data/t0_tok/ml2_math.u32:~/data/t0_tok/ml2_math.mask.u8=0.2,..." \
     --topk "0:~/data/v9_qmix/t4b_0_20M" --emb-dir ~/data/v9_qmix --meta ~/models/q4eng/eng4_meta.npz \
     --table ~/models/q4eng/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf --proj ~/models/q4eng/eng4_val.npy.proj.npy
Source spec: tokens[:mask]=weight (mask = uint8 per token, >0 = target). The last 1% of every source is held out for validation.
"""
import argparse
import collections
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core0 import Core0, _softstart  # noqa: E402
from eng_online import OnlineEng  # noqa: E402

X = os.path.expanduser


def masked_loss(head, temp, unk, h, y, m, ki=None, kl=None, km=None):
    """sums over target positions: CE (mask m), KD over teacher top-k (mask km)"""
    with torch.autocast(h.device.type, dtype=torch.bfloat16, enabled=h.device.type == "cuda"):
        lg = head(h)
    lsm = torch.log_softmax(lg.float(), -1)
    ce = -(lsm.gather(-1, y[:, None])[:, 0] * m).sum()
    if ki is None:
        return ce, torch.zeros((), device=h.device)
    pt = torch.softmax(kl / temp + torch.where(ki != unk, 0.0, -1e4), -1)
    return ce, -((pt * lsm.gather(-1, ki)).sum(-1) * km).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=""); ap.add_argument("--out", required=True); ap.add_argument("--mix", required=True)
    ap.add_argument("--topk", default="", help="srcidx:dir (top-k aligned with that source's tokens from position 0)")
    ap.add_argument("--emb-dir", required=True); ap.add_argument("--emb", default="q4emb768.npy")
    ap.add_argument("--meta", required=True); ap.add_argument("--table", required=True); ap.add_argument("--proj", required=True)
    ap.add_argument("--cache-rows", type=int, default=400_000); ap.add_argument("--workers", type=int, default=12); ap.add_argument("--prefetch", type=int, default=12)
    ap.add_argument("--d", type=int, default=768); ap.add_argument("--layers", type=int, default=12); ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--inject-at", default="0,4")
    ap.add_argument("--seq", type=int, default=1024); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--tokens", type=float, default=100e6); ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--kd-w", type=float, default=0.5); ap.add_argument("--kd-temp", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=1000); ap.add_argument("--eval-rows", type=int, default=24)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--ckpt", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    _softstart(a.device)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    E = np.load(os.path.join(X(a.emb_dir), a.emb)).astype(np.float32); vmap = np.load(os.path.join(X(a.emb_dir), a.emb.replace(".npy", "_vmap.npy")))
    V = E.shape[0]; UNK = V - 1
    srcs = []
    for spec in a.mix.split(","):
        path, w = spec.rsplit("=", 1); tp, mp = path.split(":", 1) if ":" in path else (path, "")
        tok = np.memmap(X(tp), np.uint32, "r"); msk = np.memmap(X(mp), np.uint8, "r") if mp else None
        n = len(tok); hold = max(a.seq * a.eval_rows * 2, n // 100)
        srcs.append({"name": os.path.basename(tp).split(".")[0], "tok": tok, "mask": msk, "w": float(w), "path": X(tp),
                     "ntr": n - hold - a.seq - 2, "va0": n - hold})
    W = np.array([s["w"] for s in srcs]); W = W / W.sum()
    topk = {}
    if a.topk:
        si, d = a.topk.split(":", 1)
        topk[int(si)] = (np.load(os.path.join(X(d), "topk_ids.npy"), mmap_mode="r"), np.load(os.path.join(X(d), "topk_lp.npy"), mmap_mode="r"))
    for i, s in enumerate(srcs):
        print(f"src {i} {s['name']} tokens {len(s['tok'])/1e6:.1f}M weight {W[i]:.3f} mask {s['mask'] is not None} kd {i in topk}", flush=True)
    eng = OnlineEng([s["path"] for s in srcs], X(a.meta), X(a.table), X(a.proj), a.workers, cache_rows=a.cache_rows)
    model = Core0(E, V, a.d, a.layers, a.heads, a.seq, fdim=256, inject_at=[int(x) for x in a.inject_at.split(",")]).to(a.device)
    if a.init:
        sd = torch.load(X(a.init), map_location="cpu", weights_only=False); sd = sd.get("model", sd)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print("init from", a.init, "missing", [k for k in missing if not k.startswith("emb.")], "unexpected", unexpected, flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    steps = int(a.tokens // (a.batch * a.seq))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    os.makedirs(X(a.out), exist_ok=True); ck = os.path.join(X(a.out), "ckpt.pt"); step0 = 0; log = []
    if a.resume and os.path.exists(ck):
        s = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"], strict=False); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        step0 = s["step"]; log = s["log"]; rng = np.random.default_rng(a.seed + step0); print("resumed", step0, flush=True)

    def draw():
        si = rng.choice(len(srcs), a.batch, p=W)
        st = np.array([rng.integers(0, srcs[i]["ntr"]) for i in si])
        return si, st, eng.submit(st, a.seq, si)

    def build(si, st, feat, with_kd=True):
        x = np.stack([srcs[i]["tok"][s: s + a.seq + 1] for i, s in zip(si, st)]).astype(np.int64)
        m = np.stack([(srcs[i]["mask"][s + 1: s + a.seq + 1] > 0) if srcs[i]["mask"] is not None else np.ones(a.seq, bool)
                      for i, s in zip(si, st)]).astype(np.float32)
        xt = torch.from_numpy(vmap[x]).to(a.device)
        kd = None
        if with_kd and topk:
            ki = np.full((len(si), a.seq, 32), UNK, np.int64); kl = np.zeros((len(si), a.seq, 32), np.float32); km = np.zeros((len(si), a.seq), np.float32)
            for r, (i, s) in enumerate(zip(si, st)):
                if i in topk and s + a.seq <= len(topk[i][0]):
                    kk = topk[i][0][s: s + a.seq]; ki[r, :, : kk.shape[1]] = vmap[kk.astype(np.int64)]
                    kl[r, :, : kk.shape[1]] = topk[i][1][s: s + a.seq]; km[r] = m[r]
            if km.any():
                kd = (torch.from_numpy(ki).to(a.device), torch.from_numpy(kl).to(a.device), torch.from_numpy(km).to(a.device))
        return xt[:, :-1], xt[:, 1:], torch.from_numpy(m).to(a.device), torch.from_numpy(feat).float().to(a.device), kd

    vrng = np.random.default_rng(1234)
    vsets = []
    for i, s in enumerate(srcs):           # fixed held-out rows per source (mask-aware CE)
        st = vrng.integers(s["va0"], len(s["tok"]) - a.seq - 2, a.eval_rows)
        vsets.append((np.full(a.eval_rows, i), st, eng.submit(st, a.seq, np.full(a.eval_rows, i)).result()))

    def evaluate():
        model.eval(); res = {}
        with torch.no_grad(), torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
            for si, st, fv in vsets:
                tot = 0.0; n = 0.0
                for r in range(0, len(st), 4):
                    x, y, m, f, _ = build(si[r:r + 4], st[r:r + 4], fv[r:r + 4], False)
                    h, _ = model(x, f)
                    ce = F.cross_entropy(model.head(h).float().reshape(-1, V), y.reshape(-1), reduction="none")
                    tot += float((ce * m.reshape(-1)).sum()); n += float(m.sum())
                res[srcs[si[0]]["name"]] = tot / max(n, 1)
        model.train(); return res

    q = collections.deque(draw() for _ in range(a.prefetch))
    t0 = time.time(); last_save = time.time(); wait = 0.0
    for step in range(step0 + 1, steps + 1):
        si, st, fut = q.popleft(); tw = time.time(); feat = fut.result(); wait += time.time() - tw; q.append(draw())
        x, y, m, f, kd = build(si, st, feat)
        with torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
            h, gates = model(x, f, ckpt=a.ckpt)
        hf = h.reshape(-1, h.shape[-1]); yf = y.reshape(-1); mf = m.reshape(-1)
        use_kd = kd is not None and a.kd_w > 0
        kif, klf, kmf = (kd[0].reshape(-1, 32), kd[1].reshape(-1, 32), kd[2].reshape(-1)) if use_kd else (None, None, None)
        ce = 0.0; kdl = torch.zeros((), device=h.device); CH = 1024
        for c in range(0, hf.shape[0], CH):
            args = (hf[c:c + CH], yf[c:c + CH], mf[c:c + CH]) + ((kif[c:c + CH], klf[c:c + CH], kmf[c:c + CH]) if use_kd else ())
            out = torch.utils.checkpoint.checkpoint(masked_loss, model.head, a.kd_temp, UNK, *args, use_reentrant=False)
            ce = ce + out[0]; kdl = kdl + out[1]
        ntgt = mf.sum().clamp_min(1); ce = ce / ntgt
        if use_kd:
            kdl = kdl / kmf.sum().clamp_min(1); frac = float(kmf.sum() / ntgt)
            loss = ce * (1 - a.kd_w * frac) + a.kd_w * frac * kdl
        else:
            loss = ce
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        if step % 50 == 0:
            gm = [round(float(g.detach()), 3) for g in gates]
            el = time.time() - t0
            print(f"step {step}/{steps} ce {ce.item():.3f} kd {kdl.item():.3f} gates {gm} {el/(step-step0):.2f}s/step "
                  f"(feature wait {wait/(step-step0):.2f}s)", flush=True)
        if step % a.eval_every == 0 or step == steps:
            v = evaluate(); log.append({"step": step, "tokens": step * a.batch * a.seq, **v})
            print(f"step {step} val " + " ".join(f"{k} {x:.4f}" for k, x in v.items()), flush=True)
            json.dump({"args": vars(a), "log": log}, open(os.path.join(X(a.out), "result.json"), "w"), indent=1)
        if time.time() - last_save > 300 or step == steps:
            torch.save({"model": {k: v for k, v in model.state_dict().items() if not k.startswith("emb.")}, "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step, "log": log, "args": vars(a)}, ck + ".tmp")
            os.replace(ck + ".tmp", ck); last_save = time.time()


if __name__ == "__main__":
    main()
