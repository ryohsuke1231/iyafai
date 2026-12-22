"""E-QUANTA (2026-12-17): does learning from a tutor change the *exponent* of the data cost, not just a constant?

Hypothesis (quantization model of scaling, Michaud et al. 2023): abilities are many discrete skills whose use frequency follows
a Zipf law p_i ~ i^-(1+alpha). Learning from the natural stream, skill i is seen only p_i * tokens times, so mastering the first
N skills costs ~ N^(1+alpha) samples; the long tail is what makes frontier training 10^25 FLOPs. A tutor who sees what the
student cannot do yet and teaches exactly that (owner: "humans learn by talking to people") needs ~ N x (samples per skill).
If that holds, the gap grows with N: ~N^alpha, i.e. orders of magnitude at frontier skill counts. Explanations from the tutor
(which primitives a skill is made of) may also cut the samples per skill.

World: strings over a-h; 12 primitive string operations; skill i = a fixed composition of 3 primitives under a made-up name.
Sample "nemo(bacdeh)=hedcab". Skills must be inferred from examples (rules, not lookups) and generalise to new inputs.
Primitives are shown on their own in every regime ("pr:rev(abc)=cba"), at the same rate.

Regimes (same number of training samples):
  zipf      natural stream: skill ~ Zipf(alpha)
  tutor     the tutor samples among the skills the student has *not* mastered yet (mastery = running exact match of the
            student's teacher-forced answers on its own recent samples, which the tutor observes) -- no extra information
  explain   tutor + the first time(s) a skill is taught the sample carries the decomposition "nemo=rev.rot1.dup:" before it
  interpret (knowledge compilation, ACT-R; 2026-12-17): the model never trains on the world's skills. Every training sample
            is a *fresh* made-up name with a random composition that is NOT one of the world's skills, always with its definition
            ("kupa=rev.inc.swp:kupa(...)="). It can only learn to execute definitions (a general interpreter). Eval: the world's
            skills, definition given (= read from documentation), zero gradient spent on any of them. Cost independent of N.
Eval: held-out inputs for every skill: fraction of skills mastered (>= 80% exact) and Zipf-weighted accuracy.

  PYTHONPATH=src python -m iyafai.v4.quanta --regime tutor --skills 500 --samples 3e6 --out runs/quanta/tutor_500
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .core import Core, CoreConfig, count_params

ALPHA = "abcdefgh"
PRIMS = {
    "rev": lambda s: s[::-1],
    "rot1": lambda s: s[1:] + s[:1],
    "rot2": lambda s: s[2:] + s[:2],
    "rotr": lambda s: s[-1:] + s[:-1],
    "inc": lambda s: "".join(ALPHA[(ALPHA.index(c) + 1) % 8] for c in s),
    "dec": lambda s: "".join(ALPHA[(ALPHA.index(c) - 1) % 8] for c in s),
    "swp": lambda s: "".join(s[i + 1] + s[i] for i in range(0, len(s) - 1, 2)) + (s[-1] if len(s) % 2 else ""),
    "dupf": lambda s: s[:1] + s,
    "drpf": lambda s: s[1:] if len(s) > 2 else s,
    "srt": lambda s: "".join(sorted(s)),
    "mir": lambda s: "".join(ALPHA[7 - ALPHA.index(c)] for c in s),
    "evn": lambda s: s[::2] + s[1::2],
}
PN = list(PRIMS)
CONS, VOW = "bdfgklmnprstvz", "aeiou"


def make_world(n, seed=0):
    rng = random.Random(seed)
    combos = [(a, b, c) for a in PN for b in PN for c in PN if len({a, b, c}) == 3]
    rng.shuffle(combos)
    names, seen = [], set()
    while len(names) < n:
        w = "".join(rng.choice(CONS) + rng.choice(VOW) for _ in range(2))
        if w not in seen:
            seen.add(w); names.append(w)
    return [(names[i], combos[i]) for i in range(n)]


def apply(combo, s):
    for p in combo:
        s = PRIMS[p](s)
    return s


def rand_input(rng):
    return "".join(rng.choice(ALPHA) for _ in range(rng.randint(4, 7)))


def held_input(rng):          # eval inputs start with 'h' and have length 6; training inputs never do (both)
    return "h" + "".join(rng.choice(ALPHA) for _ in range(5))


def train_input(rng):
    while True:
        s = rand_input(rng)
        if not (s[0] == "h" and len(s) == 6):
            return s


class Voc:
    def __init__(self):
        chars = sorted(set(ALPHA + CONS + VOW + "()=:.\n" + "".join(PN) + "pr"))
        self.itos = ["<pad>"] + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def enc(self, s):
        return [self.stoi[c] for c in s]

    def __len__(self):
        return len(self.itos)


def sample_text(world, i, rng, explain=False):
    name, combo = world[i]
    x = train_input(rng)
    pre = f"{name}={'.'.join(combo)}:" if explain else ""
    q = f"{pre}{name}({x})="
    return q, apply(combo, x) + "\n"


def fresh_text(rng, banned):
    while True:
        combo = tuple(rng.sample(PN, rng.choice([2, 3, 4])))     # 2/4-step programs add variety; 3-step world ones banned
        if combo not in banned:
            break
    name = "".join(rng.choice(CONS) + rng.choice(VOW) for _ in range(2))
    x = train_input(rng)
    return f"{name}={'.'.join(combo)}:{name}({x})=", apply(combo, x) + "\n"


def prim_text(rng):
    p = rng.choice(PN)
    x = train_input(rng)
    return f"pr:{p}({x})=", PRIMS[p](x) + "\n"


def batch_tensors(voc, pairs, dev):
    seqs = [voc.enc(q + a) for q, a in pairs]
    L = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), L, dtype=torch.long)
    w = torch.zeros(len(seqs), L)
    for j, ((q, a), s) in enumerate(zip(pairs, seqs)):
        x[j, :len(s)] = torch.tensor(s)
        w[j, len(q):len(s)] = 1.0
    return x.to(dev), w.to(dev)


def loss_and_exact(core, x, w):
    h = core.hidden(x[:, :-1])
    lg = core.logits(h).float()
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="none").view_as(x[:, 1:])
    loss = (ce * w[:, 1:]).sum() / w[:, 1:].sum()
    exact = ((lg.argmax(-1) == x[:, 1:]) | (w[:, 1:] == 0)).all(1)
    return loss, exact


@torch.no_grad()
def evaluate(core, voc, world, zipf_p, dev, per=10, seed=99, define=False):
    core.eval()
    rng = random.Random(seed)
    accs = []
    for i0 in range(0, len(world), 64):
        pairs, idx = [], []
        for i in range(i0, min(len(world), i0 + 64)):
            for _ in range(per):
                name, combo = world[i]
                x = held_input(rng)
                pre = f"{name}={'.'.join(combo)}:" if define else ""
                pairs.append((f"{pre}{name}({x})=", apply(combo, x) + "\n")); idx.append(i)
        x, w = batch_tensors(voc, pairs, dev)
        _, ex = loss_and_exact(core, x, w)
        ex = ex.float().view(-1, per).mean(1).tolist()
        accs += ex
    core.train()
    accs = np.array(accs)
    return {"mastered": float((accs >= 0.8).mean()), "zipf_acc": float((accs * zipf_p).sum()), "mean_acc": float(accs.mean()),
            "mastered_top10pct": float((accs[:max(1, len(accs) // 10)] >= 0.8).mean()),
            "mastered_tail50pct": float((accs[len(accs) // 2:] >= 0.8).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--regime", choices=["zipf", "tutor", "explain", "interpret"], required=True)
    ap.add_argument("--skills", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.5, help="Zipf exponent: p_i ~ (i+1)^-(1+alpha)")
    ap.add_argument("--samples", type=float, default=3e6)
    ap.add_argument("--prim-frac", type=float, default=0.1)
    ap.add_argument("--explain-n", type=int, default=3, help="explain: decomposition shown in this many first lessons")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", default="DADADA")
    ap.add_argument("--eval-every", type=float, default=2.5e5)
    ap.add_argument("--master-win", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    world = make_world(a.skills)
    world_combos = {c for _, c in make_world(1024)}           # never trained in interpret mode (any N up to 1024)
    zipf_p = np.array([(i + 1) ** -(1 + a.alpha) for i in range(a.skills)])
    zipf_p /= zipf_p.sum()
    voc = Voc()
    core = Core(CoreConfig(vocab=len(voc), d=a.d, heads=4, prelude=a.layers, core="", coda="")).to(a.device)
    opt = torch.optim.AdamW(core.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(a.seed)
    nrng = np.random.default_rng(a.seed)
    hist = [[] for _ in range(a.skills)]                      # tutor's view: recent exactness per skill
    taught = np.zeros(a.skills, dtype=np.int64)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    log.write(json.dumps({"args": vars(a), "params": count_params(core)}) + "\n")
    total = int(a.samples // a.batch)
    seen, next_eval, t0 = 0, 0.0, time.time()
    for step in range(total + 1):
        if seen >= next_eval:
            ev = evaluate(core, voc, world, zipf_p, a.device, define=a.regime == "interpret")
            rec = {"samples": seen, "min": round((time.time() - t0) / 60, 1), **{k: round(v, 4) for k, v in ev.items()},
                   "taught_skills": int((taught > 0).sum())}
            print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            next_eval += a.eval_every
        if step == total:
            break
        lr = a.lr * min(1, (step + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total)))
        for g in opt.param_groups:
            g["lr"] = lr
        n_prim = int(round(a.batch * a.prim_frac))
        n_sk = a.batch - n_prim
        if a.regime == "interpret":
            ids = np.zeros(n_sk, dtype=np.int64)
        elif a.regime == "zipf":
            ids = nrng.choice(a.skills, size=n_sk, p=zipf_p)
        else:
            mastered = np.array([len(h) >= a.master_win and np.mean(h[-a.master_win:]) >= 0.9 for h in hist])
            pool = np.nonzero(~mastered)[0]
            if len(pool) == 0:
                pool = np.arange(a.skills)
            # the tutor teaches unmastered skills in the order the world uses them (frequent first), a window at a time
            pool = pool[:max(32, n_sk // 2)]
            ids = nrng.choice(pool, size=n_sk)
            if mastered.any():                                # light review of mastered skills (avoid forgetting)
                rev = np.nonzero(mastered)[0]
                k = n_sk // 8
                ids[:k] = nrng.choice(rev, size=k)
        if a.regime == "interpret":
            pairs = [fresh_text(rng, world_combos) for _ in range(n_sk)]
        else:
            pairs = [sample_text(world, int(i), rng, explain=a.regime == "explain" and taught[i] < a.explain_n) for i in ids]
        for i in ids:
            taught[i] += 1
        pairs += [prim_text(rng) for _ in range(n_prim)]
        x, w = batch_tensors(voc, pairs, a.device)
        loss, ex = loss_and_exact(core, x, w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()
        exl = ex.tolist()
        for i, e in zip(ids, exl[:n_sk]):
            hist[int(i)].append(float(e))
            if len(hist[int(i)]) > 32:
                hist[int(i)].pop(0)
        seen += a.batch
    torch.save({"core": core.state_dict(), "args": vars(a)}, os.path.join(a.out, "ckpt.pt"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
