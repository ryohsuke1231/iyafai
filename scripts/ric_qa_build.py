"""Open-book vs closed-book QA training windows (docs/EFFICIENCY_PLAN.md §3): Japanese Wikipedia QA pairs from the
TRAIN part of ja_wikiqa, packed into fixed windows of L tokens for lm.py --ric.
  open  : [K retrieved chunks][EOS][chat Q][A]<|im_end|>  ...   (retrieval from a RIC index; ja_wikiqa chunks excluded)
  closed: [chat Q][A]<|im_end|> ...                               (must memorise facts)
Loss only on answer tokens. Held-out questions (ric_qa.py) are from the val part.

  python3 scripts/ric_qa_build.py --ric work/ric_wiki --out work/ricqa_open --mode open --n 120000
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from iyafai.v4.data import V64                      # noqa: E402
from ric_build import Index, sources, EOS          # noqa: E402

G = {}


def train_pairs(v, data, val_frac=0.002):
    t = np.memmap(os.path.join(data, "ja_wikiqa.u16"), np.uint16, "r")
    txt = v.dec(t[:int(len(t) * (1 - val_frac))])
    out = []
    for sg in txt.split("\nuser\n")[1:]:
        if "\nassistant\n" not in sg:
            continue
        q, a = sg.split("\nassistant\n", 1)
        a, q = a.split("\n")[0].strip(), q.strip()
        if q and a and len(a) <= 40 and "\n" not in q:
            out.append((q, a))
    return out


def _init(ric, exclude):
    G["ix"] = Index(ric)
    G["srcs"] = sources(G["ix"].meta["data"], G["ix"].meta.get("extra"))
    G["v"] = V64(G["ix"].meta["data"])
    G["bad"] = {i for i, (n, _, _) in enumerate(G["srcs"]) if n in exclude}


def ctx_for(q_ids, K=4):
    ix, srcs = G["ix"], G["srcs"]
    cand, _ = ix.search(np.asarray(q_ids, np.int64), topn=32)
    out = []
    for c in cand:
        si, ct, _ = ix.chunk(srcs, int(c))
        if si in G["bad"]:
            continue
        out.append(np.asarray(ct).astype(np.int64))
        if len(out) == K:
            break
    toks = []
    for ct in out[::-1]:
        toks += ct.tolist() + [EOS]
    return toks


def _example(job):
    q, a, mode = job
    v = G["v"]
    qi = v.chat(q)
    ai = v.enc(a + "<|im_end|>\n")
    ctx = ctx_for(v.enc(q)) if mode == "open" else []
    toks = ctx + qi + ai
    mask = [0] * (len(ctx) + len(qi)) + [1] * len(ai)
    return toks, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ric", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["open", "closed"], required=True)
    ap.add_argument("--n", type=int, default=120000)
    ap.add_argument("--L", type=int, default=1541)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ix = Index(a.ric)
    v = V64(ix.meta["data"])
    pairs = train_pairs(v, ix.meta["data"])
    rng = np.random.default_rng(0)
    rng.shuffle(pairs)
    pairs = pairs[:a.n]
    print(f"{len(pairs)} train pairs", flush=True)
    with Pool(a.workers, initializer=_init, initargs=(a.ric, {"ja_wikiqa"})) as pool:
        ex = pool.map(_example, [(q, s, a.mode) for q, s in pairs], chunksize=64)
    rows_t, rows_m, cur_t, cur_m = [], [], [], []
    for t, m in ex:                                  # greedy packing; an example never straddles two windows
        if len(t) > a.L:
            continue
        if len(cur_t) + len(t) > a.L:
            rows_t.append(cur_t + [0] * (a.L - len(cur_t))); rows_m.append(cur_m + [0] * (a.L - len(cur_m)))
            cur_t, cur_m = [], []
        cur_t += t; cur_m += m
    X = np.array(rows_t, np.uint16); M = np.array(rows_m, np.uint8)
    np.save(os.path.join(a.out, "train_tok.npy"), X); np.save(os.path.join(a.out, "train_mask.npy"), M)
    json.dump({"pairs": len(pairs), "windows": len(X), "answer_tokens": int(M.sum()), "mode": a.mode},
              open(os.path.join(a.out, "info.json"), "w"))
    print(f"{a.mode}: {len(X)} windows, {int(M.sum())} answer tokens", flush=True)


if __name__ == "__main__":
    main()
