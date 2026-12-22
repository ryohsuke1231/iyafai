"""X-FLASH (v7, 2026-12-19): does human-like learning (active recall + error-driven review + spaced repetition)
learn facts with fewer gradient examples than uniform streaming training?

Task: M unique facts "Q: <entity> <attr>? A: <value>" (short character LM). Every item is graded by greedy exact answer.
Schedules (all on the same model/task, measuring gradient examples = items trained until >=90% mastery):
  uniform   sample items uniformly every step; train CE on the answer tokens (standard streaming epochs).
  error     quiz all items; train ONLY on items answered wrong; repeat (active recall / error-driven).
  spaced    Leitner-style: quiz item when due; correct -> longer interval; wrong -> reset & train; only train wrong items.
Counts include forward-only quiz passes as fraction of a training step (forward ~1/3 of train cost, configurable).
Optional --stream: add random fresh items over time and measure retention of old items.

  PYTHONPATH=src .venv/bin/python scripts/x_flash.py --schedule uniform --out artifacts/v7/xflash/u --threads 2
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import string
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from iyafai.v4.layers import Block, RMSNorm  # noqa: E402


def make_facts(n, seed=0):
    r = random.Random(seed)
    syl = ["ka", "to", "mi", "ra", "su", "ne", "ho", "yu", "shi", "ta", "no", "ki", "ma", "ri", "so", "chi"]
    attaches = ["cap", "sfx"]
    facts = []
    for i in range(n):
        e = "".join(r.choice(syl) for _ in range(3)) + f"{i}"
        attr = r.choice(attaches)
        v = "".join(r.choice(syl) for _ in range(2)) + str(r.randint(10, 99))
        facts.append((e, attr, v))
    return facts


class TinyLM(nn.Module):
    def __init__(self, vocab, d=96, heads=4, layers=4):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=0.05)
        self.blocks = nn.ModuleList(Block("D", d, heads) for _ in range(layers))
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, x):
        h = self.emb(x)
        for b in self.blocks:
            h, _ = b(h)
        return self.head(self.norm(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--schedule", choices=["uniform", "error", "spaced"], default="uniform")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quiz-every", type=int, default=200, help="uniform: quiz every N steps")
    ap.add_argument("--fwd-cost", type=float, default=1 / 3, help="relative cost of a forward-only quiz vs a train step")
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--max-interval", type=int, default=8)
    ap.add_argument("--full-quiz-every", type=int, default=5)
    ap.add_argument("--hard-frac", type=float, default=0.0, help="keep only the top loss fraction of answer tokens per batch")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); random.seed(a.seed)
    torch.set_num_threads(a.threads)

    facts = make_facts(a.n, a.seed)
    texts = [f"Q: {e} {at}? A: {v}\n" for e, at, v in facts]
    # character vocab
    chars = sorted(set("".join(texts)) | {"<p>"})
    stoi = {c: i for i, c in enumerate(chars)}
    ids = [[stoi[c] for c in t] for t in texts]
    ans_start = []
    for t in texts:
        ans_start.append(len(t) - len(facts[0][2]) - 2)  # index after "A: "
    T = max(len(x) for x in ids)
    X = torch.zeros(a.n, T, dtype=torch.long)
    M = torch.zeros(a.n, T, dtype=torch.float32)
    for i, seq in enumerate(ids):
        X[i, :len(seq)] = torch.tensor(seq)
        st = max(0, len(seq) - len(facts[i][2]) - 2)
        M[i, st:] = 1.0
    m = TinyLM(len(chars), a.d, a.heads, a.layers)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    log = open(os.path.join(a.out, "log.jsonl"), "a")

    @torch.no_grad()
    def accurate(idx):
        m.eval()
        ok = []
        for i in idx:
            x = X[i:i + 1]
            lg = m(x[:, :-1])
            st = max(0, int(M[i].sum().item()) - 1)
            pred = lg[0, -(st + 1):].argmax(-1).tolist() if False else None
            # find answer token span from generation greedy (simpler: teacher-forced argmax on masked positions)
            pos = (M[i] > 0).nonzero().flatten()
            pred = lg[0, pos - 1].argmax(-1)
            ok.append(float((pred == X[i, pos]).all().item()))
        m.train()
        return torch.tensor(ok)

    def train_batch(idx, steps=1):
        for _ in range(steps):
            x = X[idx]
            mm = M[idx][:, 1:].reshape(-1)
            lg = m(x[:, :-1])
            l = F.cross_entropy(lg.reshape(-1, len(chars)), x[:, 1:].reshape(-1), reduction="none")
            if a.hard_frac > 0:
                sel = mm > 0
                with torch.no_grad():
                    q = torch.quantile(l.detach()[sel], 1 - a.hard_frac) if sel.any() else 0.0
                mm = mm * (l.detach() >= q).float()
            loss = (l * mm).sum() / mm.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()

    t0 = time.time(); t_prev = t0; paused_shift = 0.0
    examples = 0          # gradient examples (items trained)
    fwd_examples = 0.0    # quiz items * fwd_cost
    steps = 0
    acc = torch.zeros(a.n)
    item_acc = torch.zeros(a.n)
    interval = torch.ones(a.n)
    since = torch.zeros(a.n)
    record = []
    rng = random.Random(a.seed + 1)

    def logrec(tag):
        done = float((item_acc >= 0.99).float().mean()) if tag != "uniform" else float(acc.mean())
        rec = {"tag": tag, "steps": steps, "examples": examples, "cost": round(examples + fwd_examples, 1),
               "sec": round(time.time() - t0, 1), "acc": round(done, 3)}
        record.append(rec)
        print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()

    def on_pause():
        nonlocal t_prev, paused_shift
        now = time.time()
        if now - t_prev > 120:            # SIGSTOP by gamewatch or system sleep: do not count it
            paused_shift += (now - t_prev) - 1
        t_prev = now

    if a.schedule == "uniform":
        while steps < a.max_steps and time.time() - t0 - paused_shift < a.minutes * 60:
            idx = torch.tensor(rng.sample(range(a.n), a.batch))
            train_batch(idx)
            steps += 1; examples += a.batch
            if steps % a.quiz_every == 0:
                acc = accurate(range(a.n)); fwd_examples += a.n * a.fwd_cost
                logrec("uniform")
                if float(acc.mean()) >= a.target:
                    break
            on_pause()
    else:
        # quiz due items, train ONLY items answered wrong in that quiz.
        # spaced (Leitner): correct twice in a row -> double the interval (capped); wrong -> interval 1, train now.
        streak = torch.zeros(a.n)
        rnd = 0
        while time.time() - t0 - paused_shift < a.minutes * 60:
            full = (a.schedule == "error") or (rnd == 0) or (rnd % a.full_quiz_every == 0)
            if full:
                due = torch.arange(a.n)
            else:
                due = (since >= interval).nonzero().flatten()
                if len(due) == 0:
                    due = torch.arange(a.n)
            ans = accurate(due.tolist()); fwd_examples += len(due) * a.fwd_cost
            if full:
                item_acc = ans.clone()
            else:
                item_acc[due] = ans
            for i, ok in zip(due.tolist(), ans.tolist()):
                since[i] = 0
                if ok:
                    streak[i] += 1
                    if streak[i] >= 2:
                        interval[i] = min(a.max_interval, interval[i] * 2)
                else:
                    streak[i] = 0
                    interval[i] = 1
            wrong = [i for i, ok in zip(due.tolist(), ans.tolist()) if not ok]
            mastery = float((item_acc >= 0.5).float().mean()) if full else None
            rec = {"tag": a.schedule, "round": rnd, "full": bool(full), "due": len(due), "wrong": len(wrong),
                   "steps": steps, "examples": examples, "cost": round(examples + fwd_examples, 1),
                   "sec": round(time.time() - t0, 1), "acc": round(mastery, 3) if mastery is not None else None}
            record.append(rec); print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if mastery is not None and mastery >= a.target:
                break
            if wrong:
                rng.shuffle(wrong)
                for j in range(0, len(wrong), a.batch):
                    idx = torch.tensor(wrong[j:j + a.batch])
                    train_batch(idx)
                    steps += 1; examples += len(idx)
            since += 1
            rnd += 1
            on_pause()
            if steps >= a.max_steps:
                break
    # final full quiz
    accf = accurate(range(a.n)); fwd_examples += a.n * a.fwd_cost
    final = {"schedule": a.schedule, "examples": examples, "quiz_examples": int(fwd_examples),
             "effective_cost": round(examples + fwd_examples, 1), "steps": steps,
             "final_acc": round(float(accf.mean()), 3), "sec": round(time.time() - t0, 1)}
    print(json.dumps(final), flush=True); log.write(json.dumps(final) + "\n")


if __name__ == "__main__":
    main()
