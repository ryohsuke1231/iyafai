"""Self-decided retrieval (docs/EFFICIENCY_PLAN.md §6): Toolformer-style self-labelled training data.

label: for normal text windows (train mix) and JA wiki QA train pairs, compare the base model's loss on a continuation
       without retrieval (A) and with a search call inserted before it (B):
         A: prefix                                                         cont
         B: prefix <tool_call> query </tool_call> <res> d1 EOS d2 EOS d3 EOS </res> cont
       query = the last QL tokens of the prefix (text) or the question (QA); docs = dense retrieval (e5-small over
       Wikipedia), near-copies of the window dropped (8-gram overlap > 0.2). gain = CE_A(cont) - CE_B(cont).
score: same with another checkpoint. The base model has never seen the call format, so every call hurts it; label
       with a model warmed up on forced calls (pack --force) instead.
pack:  gain >= tau -> B (loss on the call and the query, not on the inserted results, loss on cont); a fraction of the
       B rows get another sample's results (distractor: learn to ignore); gain < tau -> A (learn not to call).
       Packed into windows of L tokens for lm.py --ric.

  python3 scripts/tool_build.py label --ckpt runs/base_400M/ckpt.pt --ric work/ric_wiki --dense work/dense_wiki \
      --out work/tool_lab --n-lm 60000 --n-qa 30000
  python3 scripts/tool_build.py pack --lab work/tool_lab --out work/tool_data --tau 0.1
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from iyafai.v4.data import V64, Mix                 # noqa: E402
from ric_build import Index, sources, ngrams8, EOS  # noqa: E402

CALL, CALL_END, RES, RES_END = 65528, 65529, 65517, 65518     # <tool_call> </tool_call> <|object_ref_start|> <|object_ref_end|>
IM_END = 65516


def docs_for(ix, srcs, cands, window, K=3, thr=0.2):
    gw = set(ngrams8(window).tolist())
    out = []
    for c in cands:
        ct = np.asarray(ix.chunk(srcs, int(c))[1]).astype(np.int64)
        g = ngrams8(ct)
        if gw and len(g) and np.mean([h in gw for h in g.tolist()]) > thr:
            continue
        out.append(ct.tolist())
        if len(out) == K:
            break
    return out


def with_call(prefix, query, docs, cont):
    mid = [CALL] + query + [CALL_END, RES]
    for d in docs:
        mid += d + [EOS]
    mid += [RES_END]
    return prefix + mid + cont, len(prefix) + len(mid)


@torch.no_grad()
def cont_ce(core, seqs, starts, ncont, dev):
    """Mean CE over the last ncont[i] tokens of each sequence (predicted from position start-1 on)."""
    L = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    x = x.to(dev)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
        h = core.hidden(x[:, :-1])
    out = []
    for i, (s, st, n) in enumerate(zip(seqs, starts, ncont)):
        lg = core.logits(h[i, st - 1:st - 1 + n]).float()
        out.append(F.cross_entropy(lg, x[i, st:st + n]).item())
    return out


def score(a, samples, ckpt):
    from ric_eval import load
    core, step = load(ckpt, a.device)
    core.eval()
    B, t0 = a.batch, time.time()
    for i in range(0, len(samples), B):
        ch = samples[i:i + B]
        seqA = [s["prefix"] + s["cont"] for s in ch]
        stA = [len(s["prefix"]) for s in ch]
        sb = [with_call(s["prefix"], s["query"], s["docs"], s["cont"]) for s in ch]
        nc = [len(s["cont"]) for s in ch]
        ca = cont_ce(core, seqA, stA, nc, a.device)
        cb = cont_ce(core, [q for q, _ in sb], [st for _, st in sb], nc, a.device)
        for s, x1, x2 in zip(ch, ca, cb):
            s["ce_a"], s["ce_b"], s["gain"] = x1, x2, x1 - x2
        if i % (B * 500) == 0:
            print(f"scored {i + B} {time.time() - t0:.0f}s", flush=True)
    for k in ("lm", "qa"):
        g = np.array([s["gain"] for s in samples if s["kind"] == k])
        q = np.quantile(g, [0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
        print(k, len(g), "mean %.3f" % g.mean(), "quantiles", np.round(q, 3).tolist(),
              "frac>0.1 %.3f >0.3 %.3f" % ((g > 0.1).mean(), (g > 0.3).mean()), flush=True)
    return step


def cmd_score(a):
    """Re-score labelled samples with another checkpoint (e.g. one that has learned the call format)."""
    samples = pickle.load(open(os.path.join(a.lab, "samples.pkl"), "rb"))
    step = score(a, samples, a.ckpt)
    pickle.dump(samples, open(os.path.join(a.out, "samples.pkl"), "wb"))
    json.dump({"ckpt": a.ckpt, "step": step, "n": len(samples)}, open(os.path.join(a.out, "info.json"), "w"))


def cmd_label(a):
    from ric_dense import Dense
    from ric_qa_build import train_pairs
    os.makedirs(a.out, exist_ok=True)
    ix = Index(a.ric)
    srcs = sources(ix.meta["data"], ix.meta.get("extra"))
    v = V64(ix.meta["data"])
    rng = np.random.default_rng(a.seed)
    samples = []                                     # dict(kind, prefix, query, cont, qtext)
    mix = Mix()
    mix.rng = np.random.default_rng(a.seed)
    P, M, QL = a.prefix, a.cont, a.qlen
    while len([s for s in samples if s["kind"] == "lm"]) < a.n_lm:
        x, _ = mix.batch(256, P + M - 1)
        for row in x.numpy().tolist():
            if EOS in row or 0 in row:              # keep single-document windows
                continue
            pre, cont = row[:P], row[P:P + M]
            samples.append(dict(kind="lm", prefix=pre, query=pre[-QL:], cont=cont, qtext=v.dec(pre[-QL:])))
    samples = samples[:a.n_lm]
    pairs = train_pairs(v, ix.meta["data"])
    rng.shuffle(pairs)
    for q, ans in pairs[:a.n_qa]:
        samples.append(dict(kind="qa", prefix=v.chat(q), query=v.enc(q), cont=v.enc(ans + "<|im_end|>\n"), qtext=q))
    print(f"{len(samples)} samples; retrieving", flush=True)
    t0 = time.time()
    D = Dense(a.dense, a.device)
    for i in range(0, len(samples), 1024):
        cands = D.search([s["qtext"] for s in samples[i:i + 1024]], 12)
        for s, c in zip(samples[i:i + 1024], cands):
            s["docs"] = docs_for(ix, srcs, c, s["prefix"] + s["cont"], a.K)
        if i % 10240 == 0:
            print(f"retrieved {i + 1024} {time.time() - t0:.0f}s", flush=True)
    del D
    torch.cuda.empty_cache()
    pickle.dump(samples, open(os.path.join(a.out, "samples.pkl"), "wb"))       # docs kept even if scoring fails
    step = score(a, samples, a.ckpt)
    pickle.dump(samples, open(os.path.join(a.out, "samples.pkl"), "wb"))
    json.dump({"ckpt": a.ckpt, "step": step, "n": len(samples)}, open(os.path.join(a.out, "info.json"), "w"))


def cmd_pack(a):
    samples = pickle.load(open(os.path.join(a.lab, "samples.pkl"), "rb"))
    rng = np.random.default_rng(a.seed)
    ex, npos = [], {"lm": [0, 0], "qa": [0, 0]}
    for s in samples:
        tau = a.tau if s["kind"] == "lm" else a.tau_qa
        pm = 1 if s["kind"] == "lm" else 0           # loss on the prefix for normal text, not on the chat prompt
        npos[s["kind"]][1] += 1
        if (a.force or s["gain"] >= tau) and s["docs"]:
            npos[s["kind"]][0] += 1
            docs = s["docs"]
            if rng.random() < a.distract:
                docs = samples[int(rng.integers(len(samples)))]["docs"]
            seq, st = with_call(s["prefix"], s["query"], docs, s["cont"])
            lp, lq = len(s["prefix"]), len(s["query"])
            mask = [pm] * lp + [1] * (lq + 2) + [0] * (st - lp - lq - 2) + [1] * len(s["cont"])
        else:
            seq = s["prefix"] + s["cont"]
            mask = [pm] * len(s["prefix"]) + [1] * len(s["cont"])
        ex.append((seq, mask))
    rng.shuffle(ex)
    rows_t, rows_m, cur_t, cur_m = [], [], [], []
    for t, m in ex:                                  # greedy packing; an example never straddles two windows
        if len(t) + 1 > a.L:
            continue
        if len(cur_t) + len(t) + 1 > a.L:
            rows_t.append(cur_t + [0] * (a.L - len(cur_t))); rows_m.append(cur_m + [0] * (a.L - len(cur_m)))
            cur_t, cur_m = [], []
        cur_t += t + [EOS]; cur_m += m + [0]
    X = np.array(rows_t, np.uint16); Mk = np.array(rows_m, np.uint8)
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "train_tok.npy"), X); np.save(os.path.join(a.out, "train_mask.npy"), Mk)
    info = {"windows": len(X), "loss_tokens": int(Mk.sum()), "tau": a.tau, "tau_qa": a.tau_qa, "distract": a.distract,
            "call_rate": {k: round(p / max(n, 1), 3) for k, (p, n) in npos.items()}}
    json.dump(info, open(os.path.join(a.out, "info.json"), "w"))
    print(info, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["label", "score", "pack"])
    ap.add_argument("--force", action="store_true", help="pack: call everywhere (format warm-up data)")
    ap.add_argument("--ckpt"); ap.add_argument("--ric"); ap.add_argument("--dense")
    ap.add_argument("--out", required=True); ap.add_argument("--lab")
    ap.add_argument("--n-lm", type=int, default=60000); ap.add_argument("--n-qa", type=int, default=30000)
    ap.add_argument("--prefix", type=int, default=384); ap.add_argument("--cont", type=int, default=64)
    ap.add_argument("--qlen", type=int, default=32); ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--device", default="cuda")
    ap.add_argument("--tau", type=float, default=0.1); ap.add_argument("--tau-qa", type=float, default=0.1)
    ap.add_argument("--distract", type=float, default=0.2); ap.add_argument("--L", type=int, default=1025)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"label": cmd_label, "score": cmd_score, "pack": cmd_pack}[a.cmd](a)


if __name__ == "__main__":
    main()
