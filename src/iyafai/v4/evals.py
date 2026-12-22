"""Small-scale task accuracy for v4 cores (E-CORE): signals that move at 10^7-10^8 parameters, plus the real
benchmarks (near chance at this scale, reported anyway). All exact-match / choice accuracy; no bpb-only verdicts.

  recall   in-context key-value recall (associative memory, the weak point of fixed-state recurrent nets)
  bios     2-shot reading QA on fictional biographies (answer only in the context; EN/JA)
  add      2-3 digit addition, direct answer
  gsm8k / mgsm_ja   direct numeric answer
  mmlu / jcsqa      choice by length-normalised log-likelihood of each option
"""
from __future__ import annotations

import json
import os
import random
import re

import torch
import torch.nn.functional as F

from . import cart_data as cd

TE = os.path.join(os.path.dirname(__file__), "..", "..", "..", "artifacts", "taskeval", "data")
WORDS = ("apple river stone cloud tiger paper glass candle forest mirror engine garden violin rocket island "
         "pepper silver window ladder planet button camera dragon lemon marble needle orange pillow rabbit "
         "saddle tomato velvet wallet yogurt zipper anchor bottle castle donkey falcon guitar hammer jacket").split()


def lpad(seqs, device):
    T = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), T, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, T - len(s):] = torch.tensor(s, dtype=torch.long)
    x = x.to(device)
    return x, x > 0


@torch.no_grad()
def gen_acc(core, voc, items, max_new=12, bs=32, device="cpu", prefix=False):
    """items: (prompt_ids, gold_str). Greedy; answer = text up to newline / <|im_end|>."""
    hits = []
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        x, v = lpad([p for p, _ in chunk], device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            out = core.generate(x, max_new, valid=v)
        for j, (_, g) in enumerate(chunk):
            txt = voc.dec(out[j].tolist())
            txt = re.split(r"\n|<\|im_end\|>|<\|endoftext\|>", txt)[0].strip()
            txt = txt.replace(",", "")
            hits.append(float(txt == g or (prefix and txt.startswith(g) and (len(txt) == len(g) or not txt[len(g)].isalnum()))))
    return sum(hits) / max(1, len(hits))


@torch.no_grad()
def mc_acc(core, voc, items, device="cpu"):
    """items: (prompt_ids, [choice_ids...], gold_index)."""
    hits = []
    for p, chs, gold in items:
        seqs = [p + c for c in chs]
        x, v = lpad(seqs, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            lg = core.logits(core.hidden(x[:, :-1], valid=v[:, :-1])).float()
        lp = F.log_softmax(lg, -1).gather(-1, x[:, 1:, None])[..., 0]
        sc = [lp[j, -len(c):].mean().item() for j, c in enumerate(chs)]
        hits.append(float(max(range(len(sc)), key=sc.__getitem__) == gold))
    return sum(hits) / max(1, len(hits))


def recall_items(voc, n, rng, pairs=8):
    items = []
    for _ in range(n):
        ws = rng.sample(WORDS, pairs)
        vals = [str(rng.randint(10, 99)) for _ in ws]
        q = rng.randrange(pairs)
        ctx = ", ".join(f"{w}={v}" for w, v in zip(ws, vals))
        items.append((voc.chat(f"Memorize: {ctx}.\nWhat is the value of {ws[q]}? Answer with the number only."), vals[q]))
    return items


def recall_plain_items(voc, n, rng, pairs=6):
    """Plain-text associative recall (no chat format): 'k1: v1. k2: v2. ... kq:' -> vq (induction / fast-weight recall)."""
    items = []
    for _ in range(n):
        ws = rng.sample(WORDS, pairs)
        vals = [rng.choice(WORDS) for _ in ws]
        q = rng.randrange(pairs)
        ctx = " ".join(f"{w}: {v}." for w, v in zip(ws, vals))
        items.append((voc.enc(f"{ctx} {ws[q]}:"), vals[q]))
    return items


def copy_items(voc, n, rng, length=8):
    """Repeat a random word list: 'list: a b c ... . again: a b c' -> continuation."""
    items = []
    for _ in range(n):
        ws = [rng.choice(WORDS) for _ in range(length)]
        half = length // 2
        items.append((voc.enc("list: " + " ".join(ws) + ". again: " + " ".join(ws[:half])), " ".join(ws[half:])))
    return items


def bios_items(voc, n, rng):
    def one(s):
        return f"{s['docs'][0]}\nQ: {s['q']}\nA:", s["a"]
    items = []
    for _ in range(n):
        shots = [one(cd.sample(rng, 1, xling=0.0)) for _ in range(2)]
        t = cd.sample(rng, 1, xling=0.0)
        p, a = one(t)
        txt = "".join(f"{sp} {sa}\n\n" for sp, sa in shots) + p
        items.append((voc.enc(txt), a))
    return items


def add_items(voc, n, rng):
    items = []
    for _ in range(n):
        a, b = rng.randint(10, 999), rng.randint(10, 999)
        items.append((voc.chat(f"What is {a} + {b}? Answer with the number only."), str(a + b)))
    return items


def bench_items(voc, name, n):
    d = json.load(open(os.path.join(TE, f"{name}.json")))[:n]
    if name in ("gsm8k", "mgsm_ja"):
        suf = "\nAnswer with the number only." if name == "gsm8k" else "\n答えの数字だけを書いてください。"
        return [(voc.chat(r["q"] + suf), r["a"]) for r in d]
    out = []
    for r in d:
        opts = "\n".join(f"{i}. {c}" for i, c in enumerate(r["choices"]))
        out.append((voc.chat(f"{r['q']}\n{opts}"), [voc.enc(c) for c in r["choices"]], r["a"]))
    return out


@torch.no_grad()
def domain_loss(core, mix, n=6, T=512, device="cpu"):
    """Loss per source group (ja / en / code / math) on held-out windows."""
    import numpy as np
    groups = {"ja": ["fineweb2_ja", "ja_magpie", "ja_tanuki"], "en": ["fineweb_edu", "smoltalk"],
              "code": ["opc_edu", "opencodeinstruct"], "math": ["openmath2", "gsm8k"]}
    g = np.random.default_rng(2)
    out = {}
    for name, srcs in groups.items():
        tot, cnt = 0.0, 0
        for sname in srcs:
            if sname not in mix.src:
                continue
            si = mix.src.index(sname)
            t = mix.tok[si]
            cut = int(len(t) * (1 - mix.val_frac))
            for _ in range(n):
                j = int(g.integers(cut, max(cut + 1, len(t) - T - 1)))
                x = torch.from_numpy(np.asarray(t[j:j + T + 1]).astype(np.int64))[None].to(device)
                if x.shape[1] < T + 1:
                    continue
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                    lg = core.logits(core.hidden(x[:, :-1])[0]).float()
                tot += F.cross_entropy(lg, x[0, 1:], reduction="sum").item()
                cnt += T
        if cnt:
            out[f"loss_{name}"] = tot / cnt
    return out


@torch.no_grad()
def val_loss(core, mix, n_batches=20, B=8, T=512, device="cpu"):
    g = __import__("numpy").random.default_rng(1)
    tot, cnt = 0.0, 0
    for _ in range(n_batches):
        x, m = mix.batch(B, T, "val", rng=g)
        x, m = x.to(device), m.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            h = core.hidden(x[:, :-1])
            for i in range(B):
                lg = core.logits(h[i]).float()
                tot += F.cross_entropy(lg, x[i, 1:], reduction="sum").item()
        cnt += x[:, 1:].numel()
    return tot / cnt


def run_all(core, voc, mix=None, n=100, device="cpu", seed=0, quick=False):
    was = core.training
    core.eval()
    rng = random.Random(seed)
    r = {}
    r["recall"] = gen_acc(core, voc, recall_items(voc, n, rng), 4, device=device)
    r["recall_plain"] = gen_acc(core, voc, recall_plain_items(voc, n, rng), 4, device=device, prefix=True)
    r["copy"] = gen_acc(core, voc, copy_items(voc, n, rng), 12, device=device, prefix=True)
    r["bios"] = gen_acc(core, voc, bios_items(voc, n, rng), 10, device=device)
    r["add"] = gen_acc(core, voc, add_items(voc, n, rng), 6, device=device)
    if not quick:
        for name, f in (("gsm8k", lambda: gen_acc(core, voc, bench_items(voc, "gsm8k", n), 8, device=device)),
                        ("mgsm_ja", lambda: gen_acc(core, voc, bench_items(voc, "mgsm_ja", n), 8, device=device)),
                        ("mmlu", lambda: mc_acc(core, voc, bench_items(voc, "mmlu", n), device=device)),
                        ("jcsqa", lambda: mc_acc(core, voc, bench_items(voc, "jcsqa", n), device=device))):
            try:                                  # a missing benchmark file must not cost the val loss (2026-12-19)
                r[name] = f()
            except FileNotFoundError:
                pass
    if mix is not None:
        r["val_loss"] = round(val_loss(core, mix, device=device), 4)
        if not quick:
            r.update(domain_loss(core, mix, device=device))
    core.train(was)
    return {k: round(v, 4) for k, v in r.items()}
