"""E-THINK: latent Think by CODI-style self-distillation (I1) on procedural tasks (A5).

One model plays two roles on each problem:
  teacher  Q <think> written steps </think> A: answer          (CE on steps + answer)
  student  Q <think> [K latent thoughts] </think> A: answer     (CE on answer)
           latent thought = proj(last hidden state) fed back as the next input embedding (no tokens)
  KD       L1 between the teacher's and the student's hidden states at every block, at the position of "A:"
           (teacher side stop-gradient), normalised by the teacher's scale.
Baselines (--mode): nocot (answer directly, K=0, no teacher), cot (teacher only; eval generates steps).
Eval: answer accuracy per family x difficulty, with K = 0..16 latents (test-time scaling).

  PYTHONPATH=src .venv/bin/python -m iyafai.v4.think --out artifacts/v4/think/codi --mode codi --minutes 120
"""
from __future__ import annotations

SAVE_SEC = int(__import__("os").environ.get("IYAFAI_SAVE_SEC", "300"))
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
from .cart import Vocab, lpad
from .core import Core, CoreConfig, count_params

FAMS, EVAL_DS, EVAL_FAMS = None, None, None


class MathSteps:
    """Real word problems with written steps (mix_v1 math_steps.jsonl: gsm8k + openmath2); last 500 held out."""

    def __init__(self, path, max_steps=8):
        rows = [json.loads(l) for l in open(path)]
        rows = [r for r in rows if 1 <= len(r["steps"]) <= max_steps and len(r["answer"]) <= 12]
        self.train, self.test = rows[:-500], rows[-500:]

    def ex(self, r):
        return {"fam": "math", "d": len(r["steps"]), "lang": "en", "q": r["q"], "steps": r["steps"], "a": r["answer"]}


class Thinker(nn.Module):
    def __init__(self, cfg: CoreConfig):
        super().__init__()
        self.core = Core(cfg)
        d = cfg.d
        self.proj = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d), nn.LayerNorm(d))
        # The LayerNorm output has RMS ~1 but token embeddings have RMS ~0.02 (init std), so latent thoughts entered
        # the core ~50x louder than any token (found 2026-12-14; latents gave no gain, more latents slightly worse).
        # Scale them to the token-embedding RMS (learnable, starts at the current table's RMS).
        self.lat_scale = nn.Parameter(self.core.emb.weight.detach().pow(2).mean().sqrt().reshape(1))
        self.meta = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))    # A3: P(answer correct | state)

    def latent(self, prefix, valid, K, taps_at_end=None):
        """Run prefix (B,T) then K latent steps. Returns state after the latents."""
        h, st = self.core.hidden(prefix, valid=valid, return_state=True)
        last = h[:, -1:]
        for _ in range(K):
            e = self.proj(last) * self.lat_scale
            last, st = self.core.hidden(emb=e, state=st, return_state=True)
        return st


def note_steps(steps, m):
    """E-NOTE (2026-12-17): write only every m-th step on the notepad (m=1: every step = cot, m=0: nothing = direct).
    The steps in between have to be done in the internal state."""
    if m == 0:
        return []
    return [s for i, s in enumerate(steps) if (i + 1) % m == 0]


def fmt(voc, ex):
    if ex.get("m") == "log":                            # note mode, linear log: one change per event (= plain CoT)
        q = voc.enc("Q: " + ex["q"] + "\n<think log>")
        st = ex["log"]
        steps = voc.enc(" " + " ; ".join(st)) if st else []
    elif "m" in ex:                                     # note mode: the stride is part of the prompt
        q = voc.enc("Q: " + ex["q"] + f"\n<think m={ex['m']}>")
        st = note_steps(ex["steps"], ex["m"])
        steps = voc.enc(" " + " ; ".join(st)) if st else []
    else:
        q = voc.enc("Q: " + ex["q"] + "\n<think>")
        steps = voc.enc(" " + " ; ".join(ex["steps"]))
    close = voc.enc(" </think>\nA:")
    ans = voc.enc(" " + ex["a"]) + voc.enc("\n")
    return q, steps, close, ans


def teacher_loss(m, enc, use_steps=True):
    """CE on steps(+close)+answer of the written version; returns loss, taps at the 'A:' position."""
    seqs, ws, pos = [], [], []
    for q, s, c, a in enc:
        body = (s if use_steps else []) + c
        seqs.append(q + body + a)
        ws.append([0.0] * len(q) + [1.0 if use_steps else 0.0] * len(body) + [1.0] * len(a))
    x, w, valid = lpad(seqs, ws)
    T = x.shape[1]
    taps = []
    h = m.core.hidden(x[:, :-1], valid=valid[:, :-1], taps=taps)
    lg = m.core.logits(h).float()
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="none").view_as(x[:, 1:])
    loss = (ce * w[:, 1:]).sum() / w[:, 1:].sum()
    # the 'A:' token is the last token before the answer: x index T-1-len(a) (= the same index in h)
    idx = torch.tensor([T - 1 - len(a) for _, _, _, a in enc], device=h.device)
    ar = torch.arange(len(enc), device=h.device)
    tap = torch.stack([t[ar, idx] for t in taps], 1)            # (B, n_blocks, d)
    # teacher-forced exactness of steps+answer = what greedy decoding would produce (all argmax right)
    ok = ((lg.argmax(-1) == x[:, 1:]) | (w[:, 1:] == 0)).all(1).tolist()
    return loss, tap, ok


def student_loss(m, enc, K):
    """Q <think> -> K latents -> ' </think>\\nA:' + answer (teacher-forced). Returns loss, taps at 'A:', exact."""
    xq, _, vq = lpad([q for q, _, _, _ in enc])
    st = m.latent(xq, vq, K)
    B = len(enc)
    tails = [c + a for _, _, c, a in enc]
    L = max(len(t) for t in tails)
    # right-pad the tails (all start right after the latents); pad tokens are ignored by the loss
    x = torch.zeros(B, L, dtype=torch.long)
    w = torch.zeros(B, L)
    for i, (_, _, c, a) in enumerate(enc):
        x[i, :len(c) + len(a)] = torch.tensor(c + a)
        w[i, len(c):len(c) + len(a)] = 1.0
    x, w = x.to(_cart.DEV), w.to(_cart.DEV)
    taps = []
    h = m.core.hidden(x[:, :-1], state=st, taps=taps)
    lg = m.core.logits(h).float()
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="none").view_as(x[:, 1:])
    loss = (ce * w[:, 1:]).sum() / w[:, 1:].sum()
    idx = torch.tensor([len(c) - 1 for _, _, c, _ in enc], device=h.device)
    ar = torch.arange(B, device=h.device)
    tap = torch.stack([t[ar, idx] for t in taps], 1)
    pred = lg.argmax(-1)
    exact = ((pred == x[:, 1:]) | (w[:, 1:] == 0)).all(1).tolist()       # one GPU->CPU sync, not B
    return loss, tap, exact


GEN_MAX = 160


@torch.no_grad()
def sample_traces(m, voc, exs, S, temp, nmax):
    """E-EXP: S sampled attempts per problem (prompt only, the notes are the model's own). Returns, per attempt,
    (problem index, prompt ids, generated ids up to the end of the answer line, answer correct?)."""
    enc = [fmt(voc, e) for e in exs]
    prompts = [q for q, _, _, _ in enc for _ in range(S)]
    x, _, v = lpad(prompts)
    h, st = m.core.hidden(x, valid=v, return_state=True)
    out = []
    for _ in range(nmax):
        p = torch.softmax(m.core.logits(h[:, -1]).float() / temp, -1)
        nxt = torch.multinomial(p, 1)[:, 0]
        out.append(nxt)
        h, st = m.core.hidden(nxt[:, None], state=st, return_state=True)
    out = torch.stack(out, 1).tolist()
    nl = voc.enc("\n")
    res = []
    for j, ids in enumerate(out):
        i = j // S
        txt = voc.dec(ids)
        ok = False
        if "A:" in txt:
            a = txt.split("A:")[1].split("\n")[0].strip()
            ok = a == exs[i]["a"] and "\n" in txt.split("A:")[1]
        if ok:                                              # cut after the answer's newline token
            for k in range(len(ids)):
                if voc.dec(ids[:k + 1]).count("A:") and voc.dec(ids[:k + 1]).split("A:", 1)[1].count("\n"):
                    ids = ids[:k + 1]
                    break
        res.append((i, prompts[j], ids, ok))
    return res


def exp_loss(m, traces):
    """CE on the model's own successful notes + answer (prompt masked)."""
    seqs = [p + g for _, p, g, _ in traces]
    ws = [[0.0] * len(p) + [1.0] * len(g) for _, p, g, _ in traces]
    x, w, valid = lpad(seqs, ws)
    h = m.core.hidden(x[:, :-1], valid=valid[:, :-1])
    lg = m.core.logits(h).float()
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="none").view_as(x[:, 1:])
    return (ce * w[:, 1:]).sum() / w[:, 1:].sum()


@torch.no_grad()
def answer(m, voc, exs, mode, K, nmax=8):
    """Greedy answers. mode: latent (K thoughts) | cot (generate steps, then answer) | direct."""
    enc = [fmt(voc, e) for e in exs]
    nl = voc.enc("\n")[0]
    if mode == "cot":
        x, _, v = lpad([q for q, _, _, _ in enc])
        out = m.core.generate(x, GEN_MAX, valid=v)
        res = []
        for i in range(len(exs)):
            txt = voc.dec(out[i].tolist())
            a = txt.split("A:")[1].split("\n")[0].strip() if "A:" in txt else ""     # first answer only
            res.append(a)
        return res
    xq, _, vq = lpad([q for q, _, _, _ in enc])
    if mode == "direct":
        st = m.latent(xq, vq, 0)
    else:
        st = m.latent(xq, vq, K)
    c = enc[0][2]
    xc = torch.tensor([c] * len(exs), device=_cart.DEV)
    h, st = m.core.hidden(xc, state=st, return_state=True)
    nxt = m.core.logits(h[:, -1]).argmax(-1)
    outs = []
    for _ in range(nmax):
        outs.append(nxt)
        h, st = m.core.hidden(nxt[:, None], state=st, return_state=True)
        nxt = m.core.logits(h[:, -1]).argmax(-1)
    out = torch.stack(outs, 1)
    return [voc.dec(out[i].tolist()).split("\n")[0].strip() for i in range(len(exs))]


@torch.no_grad()
def confidence(m, voc, exs, K):
    """Meta-head confidence read from the internal state at 'A:' after K latents (no answer generated)."""
    enc = [fmt(voc, e) for e in exs]
    xq, _, vq = lpad([q for q, _, _, _ in enc])
    st = m.latent(xq, vq, K)
    xc = torch.tensor([enc[0][2]] * len(exs), device=_cart.DEV)
    h = m.core.hidden(xc, state=st)
    return torch.sigmoid(m.meta(h[:, -1])).squeeze(-1)


def adaptive(m, voc, exs, Ks=(0, 2, 4, 6, 8, 12), tau=0.8):
    """Think until the meta-head is confident (or the budget ends). Returns answers and the K used."""
    preds, used = [None] * len(exs), [Ks[-1]] * len(exs)
    for K in Ks:
        todo = [i for i in range(len(exs)) if preds[i] is None]
        if not todo:
            break
        sub = [exs[i] for i in todo]
        conf = confidence(m, voc, sub, K)
        ans = answer(m, voc, sub, "latent", K)
        for j, i in enumerate(todo):
            if conf[j] > tau or K == Ks[-1]:
                preds[i], used[i] = ans[j], K
    return preds, used


def evaluate(m, voc, mode, Ks=(0, 2, 6, 12), ds=(2, 4, 6, 8), n=40, seed=777, math=None, note_ms=None):
    m.eval()
    rng = random.Random(seed)
    res = {}
    fams = EVAL_FAMS or FAMS or list(pt.FAMILIES)
    ds = EVAL_DS or ds
    sets = {(f, d): [pt.make(rng, f, d) for _ in range(n)] for f in fams for d in ds}
    if math is not None:
        sets[("math", 0)] = [math.ex(r) for r in math.test[:200]]
    modes = [("direct", 0)] if mode == "nocot" else [("cot", 0)] if mode == "cot" else \
        [("note", k) for k in note_ms] if mode in ("note", "exp") else [("latent", k) for k in Ks] + [("cot", 0)]
    for md, K in modes:
        name = md if md not in ("latent", "note") else f"{md}{K}"
        tot = []
        for (f, d), exs in sets.items():
            if md == "note":
                exs = [dict(e, m=K) for e in exs]
            preds = answer(m, voc, exs, "cot" if md == "note" else md, K)
            acc = sum(p == e["a"] for p, e in zip(preds, exs)) / len(exs)
            res[f"{name}/{f}{d}"] = round(acc, 3)
            tot.append(acc)
        res[name] = round(sum(tot) / len(tot), 3)
    if mode == "codi":
        tot, ks = [], []
        for (f, d), exs in sets.items():
            preds, used = adaptive(m, voc, exs)
            tot.append(sum(p == e["a"] for p, e in zip(preds, exs)) / len(exs))
            ks += used
            res[f"adaptive/{f}{d}_K"] = round(sum(used) / len(used), 2)
        res["adaptive"] = round(sum(tot) / len(tot), 3)
        res["adaptive_meanK"] = round(sum(ks) / len(ks), 2)
    m.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="codi", choices=["codi", "nocot", "cot", "note", "exp"])
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--prelude", default="DD")
    ap.add_argument("--core", default="AD")
    ap.add_argument("--coda", default="DD")
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--kd", type=float, default=1.0)
    ap.add_argument("--teacher-min", type=float, default=0.0, help="codi: train only the written teacher first")
    ap.add_argument("--kd-ok", action="store_true", help="codi: distil hidden states only where the teacher is right")
    ap.add_argument("--cur-teacher", action="store_true", help="codi: curriculum follows teacher exactness")
    ap.add_argument("--max-steps", type=int, default=10 ** 9, help="stop after this many steps (matched compute)")
    ap.add_argument("--rand-k", action="store_true", help="sample K in [0,K] per batch (enables adaptive K)")
    ap.add_argument("--dmax", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--lm", default=None, help="start from a pre-trained v4 core (lm.py ckpt); uses the 65k vocab")
    ap.add_argument("--math", default=None, help="math_steps.jsonl: mix real word problems into training/eval")
    ap.add_argument("--math-frac", type=float, default=0.5)
    ap.add_argument("--note-ms", default="1,2,3,4,0", help="note mode: strides sampled per example (0 = no notes)")
    ap.add_argument("--fams", default=None, help="task families (default: the 4 standard ones), e.g. inv")
    ap.add_argument("--eval-fams", default=None, help="eval families if different from training (e.g. proc,proc_pair,proc_long,proc_para)")
    ap.add_argument("--eval-ds", default=None, help="eval difficulties, e.g. 4,8,16,24")
    ap.add_argument("--gen-max", type=int, default=160)
    ap.add_argument("--d0", type=int, default=1)
    ap.add_argument("--init", default=None, help="start from this think.py checkpoint's weights (e.g. a note-mode run)")
    ap.add_argument("--mem-dir", default=None, help="value table of an --lm core with product-key memory (default: <lm dir>/mem)")
    ap.add_argument("--exp-S", type=int, default=4, help="exp: sampled attempts per problem")
    ap.add_argument("--exp-temp", type=float, default=0.8)
    ap.add_argument("--track-start", action="store_true", help="track: write the starting holder as the first step")
    args = ap.parse_args()
    note_ms = [x if x == "log" else int(x) for x in args.note_ms.split(",")]
    global FAMS, EVAL_DS, GEN_MAX, EVAL_FAMS
    EVAL_FAMS = args.eval_fams.split(",") if args.eval_fams else None
    FAMS = args.fams.split(",") if args.fams else None
    EVAL_DS = tuple(int(x) for x in args.eval_ds.split(",")) if args.eval_ds else None
    GEN_MAX = args.gen_max
    pt.TRACK_START = args.track_start
    _cart.DEV = args.device
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    vp = os.path.join(args.out, "vocab.json")
    lmck = None
    if args.lm:
        from .data import V64
        lmck = torch.load(args.lm, map_location="cpu", weights_only=False)
        voc = V64()
    elif os.path.exists(vp):
        voc = Vocab(json.load(open(vp)))
    else:
        r = random.Random(5)
        texts = ["Q: ", "\n<think>", " </think>\nA:", "\n", " ; "]
        for _ in range(6000):
            e = pt.make(r, r.choice(list(pt.FAMILIES)), r.randint(1, 14))
            texts += [e["q"], " " + " ; ".join(e["steps"]), " " + e["a"]]
        voc = Vocab().build(texts)
        json.dump(voc.keep, open(vp, "w"))
    if lmck is not None:
        cfg = CoreConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in lmck["cfg"].items()})
    else:
        cfg = CoreConfig(vocab=len(voc), d=args.d, heads=args.heads, prelude=args.prelude, core=args.core,
                         coda=args.coda)
    m = Thinker(cfg).to(args.device)
    if lmck is not None:
        m.core.load_state_dict(lmck["core"])
        with torch.no_grad():                            # latent scale = the loaded table's token RMS
            m.lat_scale.fill_(float(m.core.emb.weight.pow(2).mean().sqrt()))
    if cfg.mem_keys:                                    # M500 main-run core: frozen product-key value table (mem/ dir)
        from .memlayer import open_table
        tab = open_table(cfg.mem_keys, cfg.mem_dv or cfg.d, args.mem_dir or os.path.join(os.path.dirname(args.lm), "mem"),
                         device=args.device)
        m.core.attach_table(tab)
        print("memory table attached (frozen)", flush=True)
    if args.init:
        m.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=False)["model"])
        print(f"init from {args.init}", flush=True)
    mdata = MathSteps(args.math) if args.math else None
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    cur = pt.Curriculum(fams=tuple(FAMS or pt.FAMILIES), d0=args.d0, dmax=args.dmax)
    rng = random.Random(args.seed)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    log.write(json.dumps({"args": vars(args), "params": count_params(m)}) + "\n")
    print(f"vocab {len(voc)} params {count_params(m)/1e6:.2f}M mode {args.mode}", flush=True)
    ckp = os.path.join(args.out, "ckpt.pt")
    step, elapsed = 0, 0.0
    if os.path.exists(ckp):
        ck = torch.load(ckp, map_location=args.device, weights_only=False)
        if ck.get("final"):
            print("already finished\ndone", flush=True)
            return
        m.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        step, elapsed = ck.get("step", 0), ck.get("elapsed", 0.0)
        cur.d = ck.get("cur", cur.d)
        rng = random.Random(args.seed + step)
        print(f"resumed at step {step}", flush=True)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))

    def save(final=False):
        torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "step": step, "elapsed": time.time() - t0,
                    "cur": cur.d, "final": final, "cfg": cfg.to_dict(), "args": vars(args)}, ckp + ".tmp")
        os.replace(ckp + ".tmp", ckp)

    from iyafai.softstart import ramp; ramp(args.device)                 # GPU load step from idle tripped the PSU
    t0 = time.time() - elapsed
    last_save = time.time()
    while time.time() - t0 < args.minutes * 60:
        frac = (time.time() - t0) / (args.minutes * 60)
        lr = args.lr * min(1.0, (step + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(frac, 1))))
        for g in opt.param_groups:
            g["lr"] = lr
        teacher_phase = args.mode == "codi" and time.time() - t0 < args.teacher_min * 60
        if step >= args.max_steps:
            break
        exs = [mdata.ex(rng.choice(mdata.train)) if mdata and rng.random() < args.math_frac else cur.sample(rng)
               for _ in range(args.batch)]
        if args.mode in ("note", "exp"):
            exs = [dict(e, m=rng.choice(note_ms)) for e in exs]
        enc = [fmt(voc, e) for e in exs]
        parts = {}
        m.core.new_step()
        if args.mode == "nocot":
            ls, _, exact = student_loss(m, enc, 0)
            loss = ls
            parts["ans"] = ls.detach()
        elif args.mode == "exp":                    # learn from own successful attempts (verifier = answer check only)
            m.eval()
            tr = sample_traces(m, voc, exs, args.exp_S, args.exp_temp, GEN_MAX)
            m.train()
            exact = [tr[i * args.exp_S][3] for i in range(len(exs))]     # first attempt drives the curriculum
            good = [t for t in tr if t[3]]
            parts["solved"] = sum(any(tr[i * args.exp_S + k][3] for k in range(args.exp_S)) for i in range(len(exs))) / len(exs)
            if not good:
                step += 1
                continue
            loss = exp_loss(m, good)
            parts["exp"] = loss.detach()
        elif args.mode in ("cot", "note"):
            lt, _, exact = teacher_loss(m, enc)      # curriculum signal: teacher-forced exact steps+answer
            loss = lt
            parts["teacher"] = lt.detach()
        else:
            lt, tt, tok = teacher_loss(m, enc)
            if teacher_phase:                        # 2026-12-16: teacher first (in think2 the student-driven curriculum
                loss, exact = lt, tok                # kept d at 4-5, so the teacher never learnt hard cases: cot/arith6 0.1)
                parts["teacher"] = lt.detach()
            else:
                Kb = args.K if not args.rand_k else rng.randint(0, args.K)
                ls, ts, exact = student_loss(m, enc, Kb)
                ml = F.binary_cross_entropy_with_logits(m.meta(ts[:, -1].detach()).squeeze(-1),
                                                        torch.tensor(exact, dtype=torch.float, device=ts.device))
                parts["meta"] = ml.detach()
                tt = tt.detach()
                kdr = (ts - tt).abs().mean(-1) / tt.abs().mean(-1).clamp(min=1e-3)       # (B, n_blocks)
                if args.kd_ok:                       # distil only where the teacher itself is right
                    okm = torch.tensor(tok, dtype=torch.float, device=kdr.device)[:, None]
                    kd = (kdr * okm).sum() / (okm.sum() * kdr.shape[1]).clamp(min=1)
                else:
                    kd = kdr.mean()
                loss = lt + ls + args.kd * kd + ml
                parts.update(teacher=lt.detach(), student=ls.detach(), kd=kd.detach(),
                             tacc=sum(tok) / len(tok))
                if args.cur_teacher:                 # difficulty follows the teacher (the student catches up via KD)
                    exact = tok
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if getattr(m.core, "table", None) is not None:
            m.core.table.pending.clear()             # the value table stays frozen here
        step += 1
        if True:                                     # cot now has a real signal (teacher-forced exact), 2026-12-16
            for e, ok in zip(exs, exact):
                if e["fam"] in cur.d and e.get("m", 1) == note_ms[0]:  # note: difficulty follows the fully written stride
                    cur.update(e["fam"], ok)
        if step % 50 == 0:
            rec = {"step": step, "min": round((time.time() - t0) / 60, 1), **{k: round(float(v), 4) for k, v in parts.items()},
                   "d": dict(cur.d)}
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % args.eval_every == 0:
            ev = evaluate(m, voc, args.mode, math=mdata, note_ms=note_ms)
            print({"step": step, "eval": ev}, flush=True)
            log.write(json.dumps({"step": step, "eval": ev}) + "\n")
            log.flush()
            save()
        if time.time() - last_save > SAVE_SEC:         # power cuts (2026-12-14): lose at most SAVE_SEC (5 min since 12-15)
            save(); last_save = time.time()
        if stop:
            save()
            print("stopped by signal", flush=True)
            sys.exit(143)
    ev = evaluate(m, voc, args.mode, math=mdata, note_ms=note_ms)
    print({"step": step, "final": ev}, flush=True)
    log.write(json.dumps({"step": step, "final": ev}) + "\n")
    save(final=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
