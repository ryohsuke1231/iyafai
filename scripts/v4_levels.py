"""Thinking levels on an E-LOOP model (src/iyafai/v4/loop.py): which test-time knobs buy accuracy, at what cost?

Knobs (all on the same weights, greedy decoding of the answer):
  cycles   fixed number of core cycles per token (1, 2, 4, ...)
  adapt    stop cycling when the next-token argmax has been stable for `pat` cycles (cap = max cycles)
  branch   N parallel copies of the thinking state with noise on the initial state (fixed-size state -> cheap fork);
           pick the answer by majority vote or by confidence (sum of token log-probs)
  check    self-check: re-read "question + own answer" for more cycles and score each branch's answer by its
           log-prob under that re-read; pick the best
Levels (presets): low = adapt cap 4, 1 branch; medium = adapt cap 16, 4 branches vote; high = cap 32, 16 branches,
vote + check.

usage: PYTHONPATH=src .venv/bin/python scripts/v4_levels.py <run_dir> [--n 48] [--ds 2,4,6,8,10,12]
       -> <run_dir>/levels.json
"""
import argparse
import json
import math
import os
import random
import sys
from collections import Counter

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from iyafai.v4 import ptasks as pt
from iyafai.v4.cart import Vocab
from iyafai.v4.loop import Looper


def left_pad(seqs, dev):
    T = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), T, dtype=torch.long)
    v = torch.zeros(len(seqs), T, dtype=torch.bool)
    for i, s in enumerate(seqs):
        x[i, T - len(s):] = torch.tensor(s)
        v[i, T - len(s):] = True
    return x.to(dev), v.to(dev)


@torch.no_grad()
def think(m, x, v, cycles, sigma=0.0, adapt_pat=0, gen=None, gpos=None, halt="argmax", tol=0.05):
    """Run cycles over the sequence; return last-position log-probs, cycles used per row, and the final state.
    adapt_pat > 0: per row, stop when the argmax at the last position was unchanged for adapt_pat cycles."""
    xe = m.encode(x, v)
    zH, zL = m.init(xe)
    if sigma > 0:
        zH = zH + sigma * torch.randn(zH.shape, generator=gen, device=zH.device)
        zL = zL + sigma * torch.randn(zL.shape, generator=gen, device=zL.device)
    B = x.shape[0]
    done = torch.zeros(B, dtype=torch.bool, device=x.device)
    used = torch.full((B,), cycles, dtype=torch.long, device=x.device)
    lp_final = None
    prev, same = None, torch.zeros(B, dtype=torch.long, device=x.device)
    for c in range(1, cycles + 1):
        zH, zL = m.cycle(xe, zH, zL, v, gpos)
        lp = F.log_softmax(m.logits(zH[:, -1]).float(), -1)
        if lp_final is None:
            lp_final = lp.clone()
        lp_final[~done] = lp[~done]
        if adapt_pat:
            # argmax: first answer token unchanged (stops early when consecutive intermediate values share a first digit)
            # kl:     the whole next-token distribution stopped moving, KL(p_c || p_c-1) < tol
            # state:  the internal state at the answer position settled, |z_c - z_c-1| / |z_c| < tol (a fixed point)
            if halt == "argmax":
                a = lp.argmax(-1)
                ok = None if prev is None else a == prev
            elif halt == "kl":
                a = lp
                ok = None if prev is None else (lp.exp() * (lp - prev)).sum(-1) < tol
            else:
                a = zH[:, -1].float()
                ok = None if prev is None else (a - prev).norm(dim=-1) / a.norm(dim=-1).clamp(min=1e-6) < tol
            same = torch.zeros_like(same) if ok is None else torch.where(ok, same + 1, torch.zeros_like(same))
            prev = a
            newly = (~done) & (same >= adapt_pat)
            used[newly] = c
            done |= newly
            if bool(done.all()):
                break
    return lp_final, used


@torch.no_grad()
def generate(m, voc, qs, cycles, branches=1, sigma=0.0, adapt_pat=0, max_new=6, seed=0, dev="cpu", halt="argmax",
             tol=0.05):
    """Greedy answers for each question x each branch. Returns answers[q][b], logprob[q][b], mean cycles used."""
    nl = voc.enc("\n")[0]
    gen = torch.Generator(device=dev).manual_seed(seed)
    prompts = [voc.enc("Q: " + q + "\nA:") for q in qs for _ in range(branches)]
    outs = [[] for _ in prompts]
    lps = [0.0] * len(prompts)
    alive = list(range(len(prompts)))
    tot_used, n_used = 0, 0
    for _ in range(max_new):
        if not alive:
            break
        x, v = left_pad([prompts[i] + outs[i] for i in alive], dev)
        gp = torch.tensor([x.shape[1] - 1 - len(outs[i]) for i in alive], device=x.device)
        s = sigma if branches > 1 else 0.0
        lp, used = think(m, x, v, cycles, s, adapt_pat, gen, gp, halt, tol)
        tot_used += int(used.sum()); n_used += len(alive)
        tok = lp.argmax(-1)
        nxt = []
        for j, i in enumerate(alive):
            t = int(tok[j]); lps[i] += float(lp[j, t])
            if t == nl:
                continue
            outs[i].append(t)
            nxt.append(i)
        alive = nxt
    ans = [voc.dec(o).strip() for o in outs]
    A = [ans[k * branches:(k + 1) * branches] for k in range(len(qs))]
    L = [lps[k * branches:(k + 1) * branches] for k in range(len(qs))]
    return A, L, tot_used / max(1, n_used)


@torch.no_grad()
def check_scores(m, voc, qs, cands, cycles, dev="cpu"):
    """Self-check: log-prob of each candidate answer when the model re-reads question + answer for `cycles` cycles."""
    seqs, spans = [], []
    for q, cs in zip(qs, cands):
        for a in cs:
            p = voc.enc("Q: " + q + "\nA:")
            t = voc.enc(" " + a) + voc.enc("\n")
            seqs.append(p + t); spans.append(len(t))
    out = []
    for i in range(0, len(seqs), 64):
        x, v = left_pad(seqs[i:i + 64], dev)
        gp = torch.tensor([x.shape[1] - 1 - n for n in spans[i:i + 64]], device=x.device)
        xe = m.encode(x, v)
        zH, zL = m.init(xe)
        for _ in range(cycles):
            zH, zL = m.cycle(xe, zH, zL, v, gp)
        lp = F.log_softmax(m.logits(zH[:, :-1]).float(), -1)
        for j in range(x.shape[0]):
            n = spans[i + j]
            tgt = x[j, -n:]
            out.append(float(lp[j, -n:].gather(-1, tgt[:, None]).sum()))
    k, res = 0, []
    for cs in cands:
        res.append(out[k:k + len(cs)]); k += len(cs)
    return res


def pick(cands, lps, how, chk=None):
    if how == "conf":
        return cands[max(range(len(cands)), key=lambda i: lps[i])]
    if how == "check":
        return cands[max(range(len(cands)), key=lambda i: chk[i])]
    cnt = Counter(cands)                                       # vote, ties by confidence
    best = max(cnt.values())
    top = [i for i, c in enumerate(cands) if cnt[c] == best]
    return cands[max(top, key=lambda i: lps[i])]


CONFIGS = {
    "c1": dict(cycles=1), "c2": dict(cycles=2), "c4": dict(cycles=4), "c8": dict(cycles=8), "c16": dict(cycles=16),
    "adapt16": dict(cycles=16, adapt_pat=2),
    "kl16": dict(cycles=16, adapt_pat=2, halt="kl", tol=0.02),
    "kl16s": dict(cycles=16, adapt_pat=3, halt="kl", tol=0.005),
    "st16": dict(cycles=16, adapt_pat=2, halt="state", tol=0.05),
    "st16s": dict(cycles=16, adapt_pat=3, halt="state", tol=0.02),
    "b4_vote": dict(cycles=8, branches=4, sigma=0.5, how="vote"),
    "b16_vote": dict(cycles=8, branches=16, sigma=0.5, how="vote"),
    "b16_conf": dict(cycles=8, branches=16, sigma=0.5, how="conf"),
    "b16_check": dict(cycles=8, branches=16, sigma=0.5, how="check"),
    # levels
    # levels = budget cap + how settled the state must be (2026-12-14: state-change halting matches c16 at ~half the
    # cycles; branches / vote / self-check gave no gain, so the levels no longer spend compute on them)
    "LOW": dict(cycles=8, adapt_pat=2, halt="state", tol=0.1),
    "MEDIUM": dict(cycles=16, adapt_pat=2, halt="state", tol=0.05),
    "HIGH": dict(cycles=32, adapt_pat=3, halt="state", tol=0.02),
    # kept for larger models: parallel thoughts + vote need errors that differ between branches, which a small model
    # (systematic errors, noise on the start state collapses to the same fixed point) does not have yet
    "MAX": dict(cycles=32, adapt_pat=3, halt="state", tol=0.02, branches=8, sigma=0.5, how="vote"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--ds", default="2,4,6,8,10,12")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--sigma", type=float, default=None, help="override branch noise")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ck = torch.load(os.path.join(a.run, "ckpt.pt"), map_location=a.device, weights_only=False)
    ar = ck["args"]
    if ar.get("neg_eig"):
        import iyafai.v4.layers as _layers
        _layers.NEG_EIG = True
    voc = Vocab(json.load(open(os.path.join(a.run, "vocab.json"))))
    m = Looper(len(voc), ar["d"], ar["heads"], ar["enc"], ar["mod"], ar["mode"], ar["T"], ar.get("xnorm", False), ar.get("bcast", False)).to(a.device)
    m.load_state_dict(ck["model"]); m.eval()
    ds = [int(t) for t in a.ds.split(",")]
    out_p = os.path.join(a.run, "levels.json")
    res = json.load(open(out_p)) if os.path.exists(out_p) else {}
    for name in a.configs.split(","):
        cfg = dict(CONFIGS[name])
        if a.sigma is not None and "sigma" in cfg:
            cfg["sigma"] = a.sigma
        how = cfg.pop("how", "vote")
        row, cost = {}, []
        for fam in pt.FAMILIES:
            for d in ds:
                r = random.Random(777 + d)
                exs = [pt.make(r, fam, d) for _ in range(a.n)]
                qs = [e["q"] for e in exs]
                A, L, used = generate(m, voc, qs, dev=a.device, **cfg)
                chk = check_scores(m, voc, qs, A, cfg["cycles"], a.device) if how == "check" else [None] * len(qs)
                preds = [pick(c, l, how, k) for c, l, k in zip(A, L, chk)]
                row[f"{fam}{d}"] = round(sum(p == e["a"] for p, e in zip(preds, exs)) / len(exs), 3)
                cost.append(used * cfg.get("branches", 1))
        row["all"] = round(sum(row.values()) / len(row), 3)
        row["cost"] = round(sum(cost) / len(cost), 1)          # core cycles per generated token, all branches
        res[name] = row
        print(name, {k: row[k] for k in ("all", "cost")}, " ".join(f"{k}:{v}" for k, v in row.items()
                                                                  if k not in ("all", "cost")), flush=True)
        json.dump(res, open(out_p, "w"), indent=1)


if __name__ == "__main__":
    main()
