"""E-SLAT (2026-12-17): step-level latent thinking, converted from natural-language steps (StepJEPA-style, arXiv 2611.40377).

Why: CODI (one continuous vector per thought, aligned only at the answer position) collapsed (F3: 0.05 vs 0.82 written).
E-NOTE showed the core does no extra serial step inside a token: every step it does not write is lost. StepJEPA reports that
latent reasoning works even from 19M parameters when (1) the unit is one *step* = K vectors, (2) the next step is predicted in
representation space (JEPA, stop-grad targets), (3) the latent is grounded by a decoder back to the text step and kept from
collapsing, (4) the model is trained on its own rollouts (closed loop), (5) it halts by itself.

Sequence (one recurrent pass, the core's state carries everything):
    Q tokens  [S: K start slots]  [z_1: K vectors]  ...  [z_T: K vectors]  " </think>\\nA:" answer
    z_t = Enc(step_t text)  (teacher forced; Enc = the same core over the step text + attention pooling to K vectors)
    the core's outputs at the K slots of block t-1 predict z_t (Pred head);  halt head at block t: "was this the last step"
    Dec: the same core reads z_t as a K-vector prefix and must regenerate the step text (grounding, anti-collapse)
    rollout (p_roll of batches): blocks are fed the model's own predictions, loss = answer CE + JEPA vs the true z_t
Inference: Q -> S -> predict z_1, feed it, ... until halt > 0.5 (or tmax) -> answer greedily. No step tokens are produced;
Dec can show what a latent step "says" (debug view of the hidden notepad).

  PYTHONPATH=src python -m iyafai.v4.slat --lm runs/lm_H8em/ckpt.pt --out runs/slat --K 4 --minutes 120 --device cuda
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ptasks as pt
from . import cart as _cart
from .cart import lpad
from .core import Core, CoreConfig, count_params

SAVE_SEC = int(os.environ.get("IYAFAI_SAVE_SEC", "300"))


class Slat(nn.Module):
    def __init__(self, cfg: CoreConfig, K: int):
        super().__init__()
        self.core, d, self.K = Core(cfg), cfg.d, K
        self.q = nn.Parameter(torch.randn(K, d) * d ** -0.5)              # pooling queries (Enc)
        self.start = nn.Parameter(torch.randn(K, d) * 0.02)                # start slots S
        self.pred = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.halt = nn.Linear(d, 1)
        self.ln = nn.LayerNorm(d, elementwise_affine=False)
        self.scale = nn.Parameter(self.core.emb.weight.detach().pow(2).mean().sqrt().reshape(1))

    def enc(self, steps_ids):
        """list of token lists -> (N, K, d) unit-RMS latents."""
        x, _, v = lpad(steps_ids)
        h = self.core.hidden(x, valid=v)                                   # (N, L, d)
        att = torch.einsum("kd,nld->nkl", self.q, h) / h.shape[-1] ** 0.5
        att = att.masked_fill(~v[:, None, :], -1e4).softmax(-1)
        return self.ln(torch.einsum("nkl,nld->nkd", att, h))

    def emb(self, z):                                                      # latent -> input embedding scale
        return z * self.scale

    def predict(self, h):                                                  # (B, K, d) slot outputs -> next latent
        return self.ln(self.pred(h))


def fmt(voc, ex):
    q = voc.enc("Q: " + ex["q"] + "\n<think>")
    steps = [voc.enc(" " + s) for s in ex["steps"]]
    close = voc.enc(" </think>\nA:")
    ans = voc.enc(" " + ex["a"]) + voc.enc("\n")
    return q, steps, close, ans


def vicreg_var(z):
    """keep every latent dimension alive across the batch (std >= 1 hinge; z is unit-RMS per vector)."""
    z = z.reshape(-1, z.shape[-1]).float()
    return F.relu(1.0 - z.std(0)).mean()


def run_group(m, voc, group, roll: bool, w_dec: float):
    """group: examples with the same number of steps T. Returns loss parts and first-attempt exactness."""
    K = m.K
    enc = [fmt(voc, e) for e in group]
    B, T = len(group), len(enc[0][1])
    flat = [s for _, ss, _, _ in enc for s in ss]                         # B*T step texts
    z = m.enc(flat).view(B, T, K, -1)                                     # targets / teacher-forced inputs
    zt = z.detach()
    xq, _, vq = lpad([q for q, _, _, _ in enc])
    h, st = m.core.hidden(xq, valid=vq, return_state=True)
    hs, st = m.core.hidden(emb=m.start[None].expand(B, -1, -1), state=st, return_state=True)
    jepa, halt, preds = 0.0, 0.0, []
    for t in range(T):
        p = m.predict(hs)                                                 # prediction of z_t
        preds.append(p)
        jepa = jepa + F.mse_loss(p.float(), zt[:, t].float())
        inp = p if roll else z[:, t]
        hs, st = m.core.hidden(emb=m.emb(inp), state=st, return_state=True)
        hl = m.halt(hs.mean(1)).squeeze(-1)
        halt = halt + F.binary_cross_entropy_with_logits(hl.float(), torch.full_like(hl.float(), float(t == T - 1)))
    jepa, halt = jepa / T, halt / T
    # answer (teacher forced after the latent blocks)
    tails = [c + a for _, _, c, a in enc]
    L = max(len(x) for x in tails)
    x = torch.zeros(B, L, dtype=torch.long)
    w = torch.zeros(B, L)
    for i, (_, _, c, a) in enumerate(enc):
        x[i, :len(c) + len(a)] = torch.tensor(c + a)
        w[i, len(c):len(c) + len(a)] = 1.0
    x, w = x.to(_cart.DEV), w.to(_cart.DEV)
    ha = m.core.hidden(x[:, :-1], state=st)
    lg = m.core.logits(ha).float()
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="none").view_as(x[:, 1:])
    ans = (ce * w[:, 1:]).sum() / w[:, 1:].sum()
    exact = ((lg.argmax(-1) == x[:, 1:]) | (w[:, 1:] == 0)).all(1).tolist()
    # decoder: z_t prefix -> step text (grounding); on the teacher-forced latents (gradient into Enc)
    dec = torch.zeros((), device=ans.device)
    if w_dec > 0:
        zf = z.reshape(B * T, K, -1)
        _, sd = m.core.hidden(emb=m.emb(zf), return_state=True)
        L2 = max(len(s) for s in flat) + 1
        xs = torch.zeros(B * T, L2, dtype=torch.long)
        ws = torch.zeros(B * T, L2)
        bos = voc.enc(" ;")                                               # separator as the first input token
        for i, s in enumerate(flat):
            seq = (bos + s)[:L2]
            xs[i, :len(seq)] = torch.tensor(seq)
            ws[i, 1:len(seq)] = 1.0
        xs, ws = xs.to(_cart.DEV), ws.to(_cart.DEV)
        hd = m.core.hidden(xs[:, :-1], state=sd)
        lgd = m.core.logits(hd).float()
        ced = F.cross_entropy(lgd.reshape(-1, lgd.shape[-1]), xs[:, 1:].reshape(-1), reduction="none").view_as(xs[:, 1:])
        dec = (ced * ws[:, 1:]).sum() / ws[:, 1:].sum().clamp(min=1)
    var = vicreg_var(z)
    return dict(ans=ans, jepa=jepa, halt=halt, dec=dec, var=var), exact


@torch.no_grad()
def solve(m, voc, exs, tmax=16, nmax=10, fixed_T=None):
    """Latent rollout with self-halting (or fixed_T blocks), then greedy answer. Returns answers, steps used."""
    enc = [fmt(voc, e) for e in exs]
    B = len(exs)
    xq, _, vq = lpad([q for q, _, _, _ in enc])
    _, st = m.core.hidden(xq, valid=vq, return_state=True)
    hs, st = m.core.hidden(emb=m.start[None].expand(B, -1, -1), state=st, return_state=True)
    done = torch.zeros(B, dtype=torch.bool, device=hs.device)
    used = torch.zeros(B, dtype=torch.long, device=hs.device)
    states = [None] * B
    for t in range(fixed_T or tmax):
        p = m.predict(hs)
        hs, st = m.core.hidden(emb=m.emb(p), state=st, return_state=True)
        used += (~done).long()
        stop = torch.sigmoid(m.halt(hs.mean(1)).squeeze(-1)) > 0.5 if fixed_T is None else \
            torch.full_like(done, t == fixed_T - 1)
        newly = stop & ~done
        for i in newly.nonzero().flatten().tolist():                       # freeze each sample's state at its halt
            states[i] = {k: {kk: vv[i:i + 1].clone() for kk, vv in v.items()} if isinstance(v, dict) else v
                         for k, v in st.items()}
        done |= stop
        if bool(done.all()):
            break
    answers = []
    c = enc[0][2]
    for i in range(B):                                                    # answer per sample from its own state
        s = states[i] if states[i] is not None else {k: {kk: vv[i:i + 1] for kk, vv in v.items()} if isinstance(v, dict)
                                                    else v for k, v in st.items()}
        h, s = m.core.hidden(torch.tensor([c], device=_cart.DEV), state=s, return_state=True)
        nxt, out = m.core.logits(h[:, -1]).argmax(-1), []
        for _ in range(nmax):
            out.append(int(nxt))
            h, s = m.core.hidden(nxt[:, None], state=s, return_state=True)
            nxt = m.core.logits(h[:, -1]).argmax(-1)
        answers.append(voc.dec(out).split("\n")[0].strip())
    return answers, used.tolist()


@torch.no_grad()
def explain(m, voc, ex, tmax=16, n=12):
    """Debug view: decode each latent step of a rollout back to text."""
    enc = fmt(voc, ex)
    xq = torch.tensor([enc[0]], device=_cart.DEV)
    _, st = m.core.hidden(xq, return_state=True)
    hs, st = m.core.hidden(emb=m.start[None], state=st, return_state=True)
    out = []
    for t in range(tmax):
        p = m.predict(hs)
        _, sd = m.core.hidden(emb=m.emb(p), return_state=True)
        x = torch.tensor([voc.enc(" ;")], device=_cart.DEV)
        h, sd = m.core.hidden(x, state=sd, return_state=True)
        ids = []
        for _ in range(n):
            nx = m.core.logits(h[:, -1]).argmax(-1)
            ids.append(int(nx))
            h, sd = m.core.hidden(nx[:, None], state=sd, return_state=True)
        out.append(voc.dec(ids))
        hs, st = m.core.hidden(emb=m.emb(p), state=st, return_state=True)
        if torch.sigmoid(m.halt(hs.mean(1))).item() > 0.5:
            break
    return out


def evaluate(m, voc, fams, ds, n=40, seed=777):
    m.eval()
    rng = random.Random(seed)
    res, tot = {}, []
    for f in fams:
        for d in ds:
            exs = [pt.make(rng, f, d) for _ in range(n)]
            preds, used = solve(m, voc, exs)
            acc = sum(p == e["a"] for p, e in zip(preds, exs)) / n
            res[f"slat/{f}{d}"] = round(acc, 3)
            res[f"T/{f}{d}"] = round(sum(used) / n, 2)
            tot.append(acc)
    res["slat"] = round(sum(tot) / len(tot), 3)
    try:
        res["explain"] = explain(m, voc, pt.make(random.Random(1), fams[0], 4))
    except Exception as e:                                                # debug view only
        res["explain"] = repr(e)
    m.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lm", required=True, help="pre-trained v4 core (lm.py ckpt)")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--max-steps", type=int, default=10 ** 9)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--p-roll", type=float, default=0.3, help="fraction of groups trained on own rollouts")
    ap.add_argument("--roll-after", type=float, default=0.2, help="start rollouts after this fraction of the run")
    ap.add_argument("--w-jepa", type=float, default=1.0)
    ap.add_argument("--w-dec", type=float, default=0.5)
    ap.add_argument("--w-var", type=float, default=0.1)
    ap.add_argument("--fams", default="chain,track,arith,word")
    ap.add_argument("--eval-ds", default="2,4,6,8,10,12")
    ap.add_argument("--dmax", type=int, default=12)
    ap.add_argument("--d0", type=int, default=1)
    ap.add_argument("--track-start", action="store_true")
    ap.add_argument("--eval-every", type=int, default=100000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    _cart.DEV = args.device
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    pt.TRACK_START = args.track_start
    os.makedirs(args.out, exist_ok=True)
    from .data import V64
    voc = V64()
    lmck = torch.load(args.lm, map_location="cpu", weights_only=False)
    cfg = CoreConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in lmck["cfg"].items()})
    m = Slat(cfg, args.K).to(args.device)
    m.core.load_state_dict(lmck["core"], strict=False)
    with torch.no_grad():
        m.scale.fill_(float(m.core.emb.weight.pow(2).mean().sqrt()))
    if cfg.mem_keys:
        from .memlayer import MemTable
        tab = MemTable(cfg.mem_keys, cfg.mem_dv or cfg.d, device=args.device)
        tab.load(os.path.join(os.path.dirname(args.lm), "mem"))
        m.core.attach_table(tab)
    fams = args.fams.split(",")
    ds = tuple(int(x) for x in args.eval_ds.split(","))
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    cur = pt.Curriculum(fams=tuple(fams), d0=args.d0, dmax=args.dmax)
    rng = random.Random(args.seed)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    log.write(json.dumps({"args": vars(args), "params": count_params(m)}) + "\n")
    ckp = os.path.join(args.out, "ckpt.pt")
    step, elapsed = 0, 0.0
    if os.path.exists(ckp):
        ck = torch.load(ckp, map_location=args.device, weights_only=False)
        if ck.get("final"):
            print("already finished\ndone", flush=True)
            return
        m.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        step, elapsed, cur.d = ck["step"], ck["elapsed"], ck["cur"]
        rng = random.Random(args.seed + step)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))

    def save(final=False):
        torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "step": step, "elapsed": time.time() - t0,
                    "cur": cur.d, "final": final, "cfg": cfg.to_dict(), "args": vars(args)}, ckp + ".tmp")
        os.replace(ckp + ".tmp", ckp)

    from iyafai.softstart import ramp; ramp(args.device)
    t0 = time.time() - elapsed
    last_save = time.time()
    print(f"params {count_params(m)/1e6:.1f}M K={args.K}", flush=True)
    while time.time() - t0 < args.minutes * 60 and step < args.max_steps:
        frac = (time.time() - t0) / (args.minutes * 60)
        lr = args.lr * min(1.0, (step + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(frac, 1))))
        for g in opt.param_groups:
            g["lr"] = lr
        exs = [cur.sample(rng) for _ in range(args.batch)]
        groups = {}
        for e in exs:
            groups.setdefault(len(e["steps"]), []).append(e)
        m.core.new_step()
        tot, parts, allex = 0.0, {}, []
        for T, g in groups.items():
            roll = frac > args.roll_after and rng.random() < args.p_roll
            p, exact = run_group(m, voc, g, roll, args.w_dec)
            lo = p["ans"] + args.w_jepa * p["jepa"] + p["halt"] + args.w_dec * p["dec"] + args.w_var * p["var"]
            tot = tot + lo * len(g) / len(exs)
            for k, v in p.items():
                parts[k] = parts.get(k, 0.0) + float(v) * len(g) / len(exs)
            allex += [(e, ok) for e, ok in zip(g, exact) if not roll]
        opt.zero_grad(set_to_none=True)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if getattr(m.core, "table", None) is not None:
            m.core.table.pending.clear()
        step += 1
        for e, ok in allex:
            cur.update(e["fam"], ok)
        if step % 50 == 0:
            rec = {"step": step, "min": round((time.time() - t0) / 60, 1), **{k: round(v, 4) for k, v in parts.items()},
                   "d": dict(cur.d)}
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
        if step % args.eval_every == 0:
            ev = evaluate(m, voc, fams, ds)
            print({"step": step, "eval": ev}, flush=True)
            log.write(json.dumps({"step": step, "eval": ev}, ensure_ascii=False) + "\n"); log.flush()
            save()
        if time.time() - last_save > SAVE_SEC:
            save(); last_save = time.time()
        if stop:
            save(); print("stopped by signal", flush=True); sys.exit(143)
    ev = evaluate(m, voc, fams, ds)
    print({"step": step, "final": ev}, flush=True)
    log.write(json.dumps({"step": step, "final": ev}, ensure_ascii=False) + "\n")
    save(final=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
