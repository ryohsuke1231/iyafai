"""E-LOOP (candidate 1): does a two-timescale loop with deep supervision keep improving with more thinking, where a
plain recurrent core settles to a fixed point (E1)?

Task: procedural problems (ptasks: chain / track / arith / word, EN+JA), answer directly after "A:" (no written steps).
Every model reads the question with a shared encoder (prelude), then thinks in cycles over the whole sequence:

  flat   z = core(z + x)                                     (our current recurrent core; r random, loss at the end)
  flatds same, but deep supervision: loss after every cycle, state detached between cycles, 1-step gradient
  hrm    fast module L runs T steps with the slow state fixed: zL = L(zL + zH + x); then the slow module H takes one
         step: zH = H(zH + zL)  -> one cycle. Deep supervision after every cycle (HRM-style), 1-step gradient.
  trm    as hrm but L and H share weights (TRM-style)

The answer is read from the slow state (flat: z) through the tied head. Teacher-forced exact match over all answer
tokens = greedy-decoding exact match. Eval: accuracy vs number of cycles at test time (1..32), per difficulty
(trained on d <= dmax, tested beyond).

  PYTHONPATH=src .venv/bin/python -m iyafai.v4.loop --out artifacts/v4/loop/hrm --mode hrm --minutes 60
"""
from __future__ import annotations

SAVE_SEC = int(__import__("os").environ.get("IYAFAI_SAVE_SEC", "300"))
import argparse
import json
import math
import os
import random
import signal
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ptasks as pt
from .cart import Vocab
from .core import count_params
from .layers import Block, RMSNorm


class Looper(nn.Module):
    def __init__(self, vocab, d, heads, enc="DA", mod="DA", mode="hrm", T=2, xnorm=False, bcast=False):
        super().__init__()
        # bcast: every cycle, the state at the end of the question is broadcast to all positions (global workspace).
        # The layers are causal, so without it the context (statements, swaps) never learns what is asked, however many
        # cycles run; all work falls on attention from the answer position. Zero-init: starts identical to no broadcast.
        self.bc = None
        if bcast:
            self.bc = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.bc.weight)
        # xnorm: RMS-normalize the injected input. Without it the encoder output (RMS ~20) swamps the post-normed state
        # (RMS 1), the state is ignored and every cycle gives the same answer (found 2026-12-14).
        self.nX = RMSNorm(d) if xnorm else None
        self.mode, self.T = mode, T
        self.emb = nn.Embedding(vocab, d, padding_idx=0)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.enc = nn.ModuleList(Block(k, d, heads) for k in enc)
        self.L = nn.ModuleList(Block(k, d, heads) for k in mod)
        self.H = self.L if mode in ("trm", "flat", "flatds") else nn.ModuleList(Block(k, d, heads) for k in mod)
        self.zH0 = nn.Parameter(torch.randn(d) * 0.02)
        self.zL0 = nn.Parameter(torch.randn(d) * 0.02)
        self.norm = RMSNorm(d)
        self.nL, self.nH = RMSNorm(d), RMSNorm(d)          # post-norm on the states: bounded over many cycles

    @staticmethod
    def run(blocks, x, valid):
        for b in blocks:
            x, _ = b(x, valid=valid)
        return x

    def encode(self, ids, valid):
        h = self.run(self.enc, self.emb(ids), valid)
        return h if self.nX is None else self.nX(h)

    def init(self, x):
        return self.zH0.expand_as(x).clone(), self.zL0.expand_as(x).clone()

    def inject(self, x, zH, gpos):
        """Input for this cycle: x + broadcast of last cycle's state at the question's end (gpos: (B,) long)."""
        if self.bc is None or gpos is None:
            return x
        g = zH[torch.arange(zH.shape[0], device=zH.device), gpos]
        return x + self.bc(g)[:, None, :]

    def cycle(self, x, zH, zL, valid, gpos=None):
        x = self.inject(x, zH, gpos)
        if self.mode in ("flat", "flatds"):                 # same block budget as hrm: (T + 1) module calls
            for _ in range(self.T + 1):
                zH = self.stepH(zH + x, valid)
            return zH, zL
        for _ in range(self.T):
            zL = self.stepL(zL + zH + x, valid)
        zH = self.stepH(zH + zL, valid)
        return zH, zL

    def stepL(self, z, valid):
        return self.nL(self.run(self.L, z, valid))

    def stepH(self, z, valid):
        return self.nH(self.run(self.H, z, valid))

    def logits(self, z):
        return F.linear(self.norm(z), self.emb.weight)


def qend(y):
    """Position of the question's last token = the first position whose target is an answer token."""
    return (y != 0).int().argmax(1)


def batch(voc, exs, dev):
    seqs, tgt = [], []
    for e in exs:
        q = voc.enc("Q: " + e["q"] + "\nA:")
        a = voc.enc(" " + e["a"]) + voc.enc("\n")
        seqs.append(q + a)
        tgt.append([0] * len(q) + a)
    T = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), T, dtype=torch.long)
    y = torch.zeros(len(seqs), T, dtype=torch.long)
    v = torch.zeros(len(seqs), T, dtype=torch.bool)
    for i, (s, t) in enumerate(zip(seqs, tgt)):
        x[i, T - len(s):] = torch.tensor(s)
        y[i, T - len(s):] = torch.tensor(t)
        v[i, T - len(s):] = True
    # predict token t+1 at position t
    return x[:, :-1].to(dev), y[:, 1:].to(dev), v[:, :-1].to(dev)


def step_val(e, c):
    """Answer-format target after c steps (c >= d: the final answer). chain steps are 'x=12' -> '12'."""
    if c >= e["d"]:
        return e["a"]
    if e["fam"] == "track":                 # holder after swap c needs ordinal search; supervise the answer only
        return e["a"]
    return e["steps"][c - 1]                # chain: "s = 3" (name = the pointer for the next hop)


def batch_steps(voc, exs, n_cyc, dev, free=False):
    """One (x, y) per cycle, same shape: question left-padded to a common end, then an answer slot (right-padded) whose
    content is the intermediate value of that cycle (cycle c -> value after c steps). valid stays True on the right pad."""
    qs = [voc.enc("Q: " + e["q"] + "\nA:") for e in exs]
    # free: no intermediate targets; the slot holds the final answer in every cycle (causal, so the slot never shows a
    # position anything beyond its own prefix) and only the last cycle is supervised -> the model sets its own pace.
    ans = [[voc.enc(" " + (e["a"] if free else step_val(e, c))) + voc.enc("\n") for e in exs] for c in range(1, n_cyc + 1)]
    Q = max(len(q) for q in qs)
    A = max(len(a) for ac in ans for a in ac)
    L = Q + A
    v = torch.zeros(len(exs), L, dtype=torch.bool)
    for i, q in enumerate(qs):
        v[i, Q - len(q):] = True
    xs, ys = [], []
    for ac in ans:
        x = torch.zeros(len(exs), L, dtype=torch.long)
        y = torch.zeros(len(exs), L, dtype=torch.long)
        for i, (q, a) in enumerate(zip(qs, ac)):
            x[i, Q - len(q):Q] = torch.tensor(q)
            x[i, Q:Q + len(a)] = torch.tensor(a)
            y[i, Q:Q + len(a)] = torch.tensor(a)
        xs.append(x[:, :-1].to(dev)); ys.append(y[:, 1:].to(dev))
    if free:
        ys = [torch.zeros_like(y) for y in ys[:-1]] + ys[-1:]
    return xs, ys, v[:, :-1].to(dev)


def train_loss_steps(m, xs, ys, v, bptt=False, inner=False):
    """Step supervision: cycle c must hold the value after c steps (deep supervision, 1-step gradient per cycle), so one
    cycle = one step and more cycles at test time can mean more steps.
    bptt: backprop through all cycles (needed when only the last cycle has a target: free / faded supervision)."""
    if bptt:
        return train_loss_bptt(m, xs, ys, v)
    zH = zL = None
    tot = 0.0
    gp = qend(ys[0])
    for c, (x, y) in enumerate(zip(xs, ys)):
        xe = m.encode(x, v)
        if zH is None:
            zH, zL = m.init(xe)
        xe = m.inject(xe, zH, gp)
        with torch.set_grad_enabled(inner):
            if m.mode in ("flat", "flatds"):
                for _ in range(m.T):
                    zH = m.stepH(zH + (xe if inner else xe.detach()), v)
            else:
                for _ in range(m.T - 1):
                    zL = m.stepL(zL + zH + (xe if inner else xe.detach()), v)
        if m.mode in ("flat", "flatds"):
            zH = m.stepH(zH + xe, v)
        else:
            zL = m.stepL(zL + zH + xe, v)
            zH = m.stepH(zH + zL, v)
        lc = ce(m, zH, y) / len(xs)
        lc.backward()                                   # per cycle: memory stays one cycle deep
        tot += float(lc)
        zH, zL = zH.detach(), zL.detach()
    return tot


def train_loss_bptt(m, xs, ys, v):
    """Full backprop through the cycles with per-cycle recomputation (checkpoint): without it the graph costs ~1.2 GB
    per cycle (d256, batch 64) and spills out of an 8 GB GPU into slow shared memory (measured 2026-12-14)."""
    from torch.utils.checkpoint import checkpoint
    zH = zL = None
    gp = qend(ys[-1])
    tot, n = 0.0, 0
    same = all(x is xs[0] or torch.equal(x, xs[0]) for x in xs)    # free mode: every cycle reads the same input
    xe0 = m.encode(xs[0], v) if same else None
    for x, y in zip(xs, ys):
        xe = xe0 if same else m.encode(x, v)
        if zH is None:
            zH, zL = m.init(xe)
        zH, zL = checkpoint(m.cycle, xe, zH, zL, v, gp, use_reentrant=False)
        if bool((y != 0).any()):
            tot = tot + ce(m, zH, y); n += 1
    loss = tot / max(1, n)
    loss.backward()
    return float(loss)


def ce(m, z, y):
    lg = m.logits(z).float()
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), ignore_index=0)


def train_loss(m, x, y, v, n_cyc, ds):
    x0 = m.encode(x, v)
    zH, zL = m.init(x0)
    gp = qend(y)
    if not ds:                                              # flat: full backprop through all cycles, loss at end
        for _ in range(n_cyc):
            zH, zL = m.cycle(x0, zH, zL, v, gp)
        return ce(m, zH, y)
    tot = 0.0
    for c in range(n_cyc):                                  # deep supervision, 1-step gradient per cycle
        xe = m.inject(x0, zH, gp)
        with torch.no_grad():
            if m.mode in ("flat", "flatds"):
                for _ in range(m.T):
                    zH = m.stepH(zH + xe.detach(), v)
            else:
                for _ in range(m.T - 1):
                    zL = m.stepL(zL + zH + xe.detach(), v)
        if m.mode in ("flat", "flatds"):
            zH = m.stepH(zH + xe, v)
        else:
            zL = m.stepL(zL + zH + xe, v)
            zH = m.stepH(zH + zL, v)
        tot = tot + ce(m, zH, y)
        zH, zL = zH.detach(), zL.detach()
    return tot / n_cyc


@torch.no_grad()
def accuracy(m, voc, exs, cycles, dev, bs=64):
    hits = {c: 0 for c in cycles}
    for i in range(0, len(exs), bs):
        x, y, v = batch(voc, exs[i:i + bs], dev)
        xe = m.encode(x, v)
        zH, zL = m.init(xe)
        gp = qend(y)
        for c in range(1, max(cycles) + 1):
            zH, zL = m.cycle(xe, zH, zL, v, gp)
            if c in cycles:
                pred = m.logits(zH).argmax(-1)
                ok = ((pred == y) | (y == 0)).all(1)
                hits[c] += int(ok.sum())
    return {c: hits[c] / len(exs) for c in cycles}


def evaluate(m, voc, dev, ds=(2, 4, 6, 8, 10, 12), cycles=(1, 2, 4, 8, 12, 16, 32), n=48, seed=777, fams=None):
    m.eval()
    out = {}
    fams = fams or list(pt.FAMILIES)
    for fam in fams:
        for d in ds:
            r = random.Random(seed + d)
            exs = [pt.make(r, fam, d) for _ in range(n)]
            for c, a in accuracy(m, voc, exs, cycles, dev).items():
                out[f"{fam}{d}/c{c}"] = round(a, 3)
    for c in cycles:
        out[f"all/c{c}"] = round(sum(v for k, v in out.items() if k.endswith(f"/c{c}") and not k.startswith("all"))
                                 / (len(fams) * len(ds)), 3)
    m.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="hrm", choices=["flat", "flatds", "hrm", "trm"])
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--enc", default="DA")
    ap.add_argument("--mod", default="DA")
    ap.add_argument("--T", type=int, default=2)
    ap.add_argument("--cycles", type=int, default=4, help="training cycles (flat: random 1..cycles)")
    ap.add_argument("--dmax", type=int, default=8)
    ap.add_argument("--no-amp", action="store_true", help="CUDA: disable bf16 autocast")
    ap.add_argument("--fams", default="", help="comma list of task families to train/eval (default: all)")
    ap.add_argument("--inner-grad", action="store_true", help="stepsup: gradient through all T+1 steps of a cycle "
                    "(default: HRM-style 1-step gradient, the first T steps of each cycle run without grad)")
    ap.add_argument("--neg-eig", action="store_true", help="DeltaNet beta in [0,2] (state tracking / swaps)")
    ap.add_argument("--fade", default="", help="A,B: intermediate (step) targets kept with prob 1 before fraction A of "
                    "training, 0 after B, linear between; dropped batches use free supervision (last cycle only, BPTT)")
    ap.add_argument("--bcast", action="store_true", help="broadcast the question-end state to all positions each cycle")
    ap.add_argument("--xnorm", action="store_true", help="RMS-normalize the injected input (state not swamped)")
    ap.add_argument("--stepsup", action="store_true", help="cycle c is supervised with the value after c steps")
    ap.add_argument("--extra", type=int, default=2, help="stepsup: up to this many cycles past d (target = answer)")
    ap.add_argument("--steps", type=int, default=0, help="stop after this many steps (LR schedule by step; minutes stays a cap)")
    ap.add_argument("--style-mix", action="store_true", help="training: every sentence draws its own surface style")
    ap.add_argument("--filler", type=float, default=0.0, help="training: prob. of a content-free sentence inserted")
    ap.add_argument("--emb-init", default="", help="npz-free: .npy of teacher embedding rows for vocab.keep (PCA to d)")
    ap.add_argument("--novel", type=float, default=0.0, help="training: prob. of a made-up-word sample (arith/word)")
    ap.add_argument("--emb-freeze", action="store_true", help="keep the token embeddings fixed (unseen words keep their place)")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.neg_eig:                                  # must be set before the model is built
        from . import layers as _layers
        _layers.NEG_EIG = True
    fams = args.fams.split(",") if args.fams else list(pt.FAMILIES)
    pt.SURFACE.update(mix=args.style_mix, filler=args.filler, novel=args.novel)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    dev = args.device
    vp = os.path.join(args.out, "vocab.json")
    if os.path.exists(vp):
        voc = Vocab(json.load(open(vp)))
    else:
        r = random.Random(5)
        texts = ["Q: ", "\nA:", "\n"]
        vfams = list(pt.FAMILIES) + list(pt.TEST_FAMILIES)
        for _ in range(9000):                    # all styles incl. the held-out one: test words must not be <unk>
            e = pt.make(r, r.choice(vfams), r.randint(1, 14), style=r.choice([0, 1, pt.HELD_STYLE]))
            texts += [e["q"], " " + e["a"]] + [" " + st for st in e["steps"]]
        if args.novel > 0:                        # made-up words: training kinds and the held / real test kinds
            for _ in range(30000):
                e = pt.make(r, r.choice(["arith", "word"]), r.randint(1, 10), style=r.choice([pt.NOVEL_STYLE, pt.NOVEL_REAL, 0]))
                e2 = pt.novel(r, r.choice(["arith", "word"]), r.randint(1, 10), r.choice(["en", "ja"]))
                texts += [e["q"], e2[0]]
        voc = Vocab().build(texts)
        json.dump(voc.keep, open(vp, "w"))
    m = Looper(len(voc), args.d, args.heads, args.enc, args.mod, args.mode, args.T, args.xnorm, args.bcast).to(dev)
    if args.emb_init and not os.path.exists(os.path.join(args.out, "ckpt.pt")):
        # Teacher (Qwen3.5-0.8B) input embeddings of our kept tokens -> centered PCA to d -> scaled to the default init std.
        import numpy as np
        E = torch.tensor(np.load(args.emb_init), dtype=torch.float32)
        assert E.shape[0] == len(voc.keep), (E.shape, len(voc.keep))
        E = E - E.mean(0)
        U, S, Vt = torch.linalg.svd(E, full_matrices=False)
        P = E @ Vt[:args.d].T
        P = P / P.std() * 0.02
        with torch.no_grad():
            m.emb.weight[2:2 + len(voc.keep)] = P.to(dev)
        print(f"emb-init {args.emb_init}: PCA {E.shape[1]}->{args.d}, var kept {float((S[:args.d]**2).sum()/(S**2).sum()):.2f}", flush=True)
    if args.emb_freeze:
        m.emb.weight.requires_grad_(False)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    print(f"{args.mode}: params {count_params(m)/1e6:.2f}M vocab {len(voc)}", flush=True)
    ckp = os.path.join(args.out, "ckpt.pt")
    step, elapsed = 0, 0.0
    if os.path.exists(ckp):
        ck = torch.load(ckp, map_location=dev, weights_only=False)
        if ck.get("final"):
            print("already finished\ndone", flush=True)
            return
        m.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        step, elapsed = ck["step"], ck["elapsed"]
    else:
        log.write(json.dumps({"args": vars(args), "params": count_params(m)}) + "\n")
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    rng = random.Random(args.seed + step)
    from iyafai.softstart import ramp; ramp(dev)                 # GPU load step from idle tripped the PSU
    t0 = time.time() - elapsed

    def save(final=False):
        torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "step": step, "elapsed": time.time() - t0,
                    "final": final, "args": vars(args)}, ckp + ".tmp")
        os.replace(ckp + ".tmp", ckp)

    ds = args.mode != "flat"
    tl = 0.0
    amp = lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda") and not args.no_amp)
    last_save = time.time()
    while time.time() - t0 < args.minutes * 60 and not stop and not (args.steps and step >= args.steps):
        frac = step / args.steps if args.steps else (time.time() - t0) / (args.minutes * 60)
        lr = args.lr * min(1.0, (step + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(frac, 1))))
        for g in opt.param_groups:
            g["lr"] = lr
        exs = [pt.make(rng, rng.choice(fams), rng.randint(1, args.dmax)) for _ in range(args.batch)]
        if args.stepsup:
            n_cyc = max(e["d"] for e in exs) + rng.randint(0, args.extra)
            p_int = 1.0
            if args.fade:
                fa, fb = (float(t) for t in args.fade.split(","))
                p_int = 1.0 if frac < fa else 0.0 if frac > fb else 1.0 - (frac - fa) / (fb - fa)
            free = rng.random() >= p_int
            xs, ys, v = batch_steps(voc, exs, n_cyc, dev, free=free)
            opt.zero_grad(set_to_none=True)
            with amp():
                loss = torch.tensor(train_loss_steps(m, xs, ys, v, bptt=free, inner=args.inner_grad))
        else:
            x, y, v = batch(voc, exs, dev)
            n_cyc = rng.randint(1, args.cycles) if not ds else args.cycles
            with amp():
                loss = train_loss(m, x, y, v, n_cyc, ds)
        if not args.stepsup:
            opt.zero_grad(set_to_none=True)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        step += 1
        tl += loss.item()
        if step % 100 == 0:
            rec = {"step": step, "loss": round(tl / 100, 4), "min": round((time.time() - t0) / 60, 1)}
            tl = 0.0
            print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if step % args.eval_every == 0:
            with amp():
                ev = evaluate(m, voc, dev, fams=fams)
            rec = {"step": step, "eval": ev}
            print({"step": step, **{k: v for k, v in ev.items() if k.startswith("all")}}, flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            save()
        if time.time() - last_save > SAVE_SEC:         # power cuts (2026-12-14): lose at most SAVE_SEC (5 min since 12-15)
            save(); last_save = time.time()
    final = not stop
    with amp():
        ev = evaluate(m, voc, dev, fams=fams)
    log.write(json.dumps({"step": step, "final": ev}) + "\n"); log.flush()
    print({"step": step, "final": {k: v for k, v in ev.items() if k.startswith("all")}}, flush=True)
    save(final)
    print("done", flush=True)
    if stop:
        raise SystemExit(143)


if __name__ == "__main__":
    main()
