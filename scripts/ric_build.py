"""RIC (retrieval in context): BM25 index over the train part of mix_v1_k64 and training / eval windows whose
target text is preceded by K retrieved chunks from OTHER documents.

Hypothesis (docs/EFFICIENCY_PLAN.md): knowledge stored as text on SSD and read into context costs no gradient
exposures, so a core trained to read reaches a given loss with far less training compute.

Window layout (uint16, length K*(C+1) + T + 1):
    [chunk_1][EOS] ... [chunk_K][EOS] [target window of T+1 tokens]
chunk_K is the best hit (nearest to the target). The query is the first Q tokens of the target window, so loss on
target positions >= Q is causal w.r.t. retrieval. Neighbours never come from a document the target window touches,
and chunks sharing many 8-grams with the target window are dropped (near-duplicates; RETRO-style leak control).

  python3 scripts/ric_build.py index --out work/ric
  python3 scripts/ric_build.py windows --out work/ric --split train --n 70000 --workers 18
  python3 scripts/ric_build.py windows --out work/ric --split val --n 2000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

EOS = 65514
C = 128            # chunk length (tokens)
VOCAB = 65536
K1 = 1.2


def sources(root, extra=None):
    """Sources of root (train/val split) followed by those of extra (retrieval-only stores, no val part)."""
    if extra:
        return sources(root) + sources(extra)
    meta = json.load(open(os.path.join(root, "meta.json")))
    out = []
    for n in sorted(meta):
        p = os.path.join(root, f"{n}.u16")
        if os.path.exists(p):
            out.append((n, np.memmap(p, np.uint16, "r"), np.memmap(os.path.join(root, f"{n}.m8"), np.uint8, "r")))
    return out


def cmd_index(a):
    os.makedirs(a.out, exist_ok=True)
    srcs = sources(a.data, a.extra)
    nprim = len(sources(a.data))
    names, base, nch, docoff = [], [], [], []
    tot = 0
    doc_base = 0
    chunk_doc = []
    for i, (n, t, _) in enumerate(srcs):
        cut = int(len(t) * (1 - a.val_frac)) if i < nprim else len(t)
        k = cut // C
        names.append(n); base.append(tot); nch.append(k)
        # document id of every chunk = global doc counter at its first token
        eos = np.flatnonzero(np.asarray(t[:k * C]) == EOS)
        starts = np.arange(k, dtype=np.int64) * C
        chunk_doc.append((doc_base + np.searchsorted(eos, starts, side="right")).astype(np.int64))
        docoff.append(doc_base)
        doc_base += len(eos) + 1
        tot += k
    N = tot
    print(f"{N/1e6:.1f}M chunks of {C}", flush=True)
    np.save(os.path.join(a.out, "chunk_doc.npy"), np.concatenate(chunk_doc))
    json.dump({"names": names, "base": base, "nch": nch, "docoff": docoff, "N": N, "C": C,
               "val_frac": a.val_frac, "data": a.data, "extra": a.extra}, open(os.path.join(a.out, "index.json"), "w"))
    BLK = 1 << 18
    blocks = [(si, b, s, min(k, s + BLK)) for si, (b, k) in enumerate(zip(base, nch)) for s in range(0, k, BLK)]
    t0 = time.time()
    with Pool(a.workers, initializer=_init_ix, initargs=(a.data, None, a.keep_frac, a.extra)) as pool:
        bc = np.stack(pool.map(_df_block, blocks, chunksize=1))        # (blocks, VOCAB) postings per term per block
    df = bc.sum(0)
    print(f"df pass {time.time()-t0:.0f}s ({len(blocks)} blocks)", flush=True)
    dfmax = int(a.df_max * N)
    keep = (df >= 2) & (df <= dfmax)
    keep[0] = keep[EOS] = False
    idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
    cnt = np.where(keep, df, 0)
    off = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    P = int(off[-1])
    print(f"kept {keep.sum()} terms (df<={dfmax}), {P/1e6:.0f}M postings", flush=True)
    post = np.lib.format.open_memmap(os.path.join(a.out, "post_ids.npy"), "w+", np.int32, (P,))
    postw = np.lib.format.open_memmap(os.path.join(a.out, "post_w.npy"), "w+", np.float16, (P,))
    del post, postw
    bstart = off[:-1][None, :] + np.concatenate([np.zeros((1, VOCAB), np.int64), np.cumsum(bc, 0)[:-1]], 0)
    np.save(os.path.join(a.out, "_bstart.npy"), bstart)
    np.save(os.path.join(a.out, "_keep.npy"), keep)
    np.save(os.path.join(a.out, "_idf.npy"), idf)
    with Pool(a.workers, initializer=_init_ix, initargs=(a.data, a.out, a.keep_frac, a.extra)) as pool:
        for i, _ in enumerate(pool.imap_unordered(_post_block, list(enumerate(blocks)), chunksize=1)):
            if i % 10 == 0:
                print(f"post {i}/{len(blocks)} {time.time()-t0:.0f}s", flush=True)
    fill = cnt
    assert (fill == cnt).all()
    np.save(os.path.join(a.out, "off.npy"), off)
    np.save(os.path.join(a.out, "idf.npy"), np.where(keep, idf, 0).astype(np.float32))
    print("index done", flush=True)


GI = {}


def _init_ix(data, out=None, keep_frac=1.0, extra=None):
    GI["srcs"] = sources(data, extra)
    GI["keep_frac"] = keep_frac
    if out:
        GI["post"] = np.load(os.path.join(out, "post_ids.npy"), mmap_mode="r+")
        GI["postw"] = np.load(os.path.join(out, "post_w.npy"), mmap_mode="r+")
        GI["bstart"] = np.load(os.path.join(out, "_bstart.npy"), mmap_mode="r")
        GI["keep"] = np.load(os.path.join(out, "_keep.npy"))
        GI["idf"] = np.load(os.path.join(out, "_idf.npy"))


def _pairs(si, s, e, b=0):
    t = GI["srcs"][si][1]
    x = np.asarray(t[s * C:e * C]).reshape(-1, C).astype(np.int64)
    rows = np.arange(e - s, dtype=np.int64)
    kf = GI.get("keep_frac", 1.0)
    if kf < 1.0:                     # corpus-size ablation: keep a fixed pseudo-random subset of chunks
        sel = ((rows + b + s) * 2654435761 % 1000) < int(kf * 1000)
        x, rows = x[sel], rows[sel]
    return np.unique((rows[:, None] * VOCAB + x).ravel(), return_counts=True)


def _df_block(blk):
    si, b, s, e = blk
    key, _ = _pairs(si, s, e, b)
    return np.bincount(key % VOCAB, minlength=VOCAB)


def _post_block(job):
    bi, (si, b, s, e) = job
    key, tf = _pairs(si, s, e, b)
    term = key % VOCAB
    m = GI["keep"][term]
    key, tf, term = key[m], tf[m], term[m]
    cid = key // VOCAB + b + s
    o = np.argsort(term, kind="stable")
    term, cid, tf = term[o], cid[o], tf[o]
    first = np.searchsorted(term, term, side="left")
    pos = np.asarray(GI["bstart"][bi])[term] + (np.arange(len(term)) - first)
    GI["post"][pos] = cid
    GI["postw"][pos] = (GI["idf"][term] * tf * (K1 + 1) / (tf + K1)).astype(np.float16)
    GI["post"].flush(); GI["postw"].flush()
    return bi


class Index:
    def __init__(self, d):
        self.meta = json.load(open(os.path.join(d, "index.json")))
        self.off = np.load(os.path.join(d, "off.npy"))
        self.idf = np.load(os.path.join(d, "idf.npy"))
        self.post = np.load(os.path.join(d, "post_ids.npy"), mmap_mode="r")
        self.postw = np.load(os.path.join(d, "post_w.npy"), mmap_mode="r")
        self.doc = np.load(os.path.join(d, "chunk_doc.npy"), mmap_mode="r")
        self.base = np.array(self.meta["base"], np.int64)

    def search(self, q, topn=24, maxterms=32):
        u, c = np.unique(q, return_counts=True)
        w = self.idf[u]
        m = w > 0
        u, c, w = u[m], c[m], w[m]
        if len(u) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        o = np.argsort(-w)[:maxterms]
        ids, sc = [], []
        for t, qc in zip(u[o], c[o]):
            a, b = self.off[t], self.off[t + 1]
            ids.append(np.asarray(self.post[a:b]))
            sc.append(np.asarray(self.postw[a:b], np.float32) * min(qc, 3))
        ids = np.concatenate(ids); sc = np.concatenate(sc)
        uu, inv = np.unique(ids, return_inverse=True)
        s = np.bincount(inv, weights=sc)
        k = min(topn, len(uu))
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top])]
        return uu[top].astype(np.int64), s[top].astype(np.float32)

    def chunk(self, srcs, cid):
        si = int(np.searchsorted(self.base, cid, side="right") - 1)
        o = (cid - self.base[si]) * C
        return si, srcs[si][1][o:o + C], srcs[si][2][o:o + C]


def ngrams8(x):
    x = np.asarray(x, np.int64)
    if len(x) < 8:
        return np.zeros(0, np.int64)
    h = np.zeros(len(x) - 7, np.int64)
    for i in range(8):
        h = h * 1000003 + x[i:len(x) - 7 + i]
    return h


G = {}


def _init(d, data, dup_thr=0.2):
    G["dup_thr"] = dup_thr
    G["ix"] = Index(d)
    G["srcs"] = sources(data, G["ix"].meta.get("extra"))


def _one(job):
    """job: (row, src index, start offset, Q, T, K, split) -> (tokens, mask, info)."""
    row, si, j, Q, T, K = job
    ix, srcs = G["ix"], G["srcs"]
    t, msk = srcs[si][1], srcs[si][2]
    tgt = np.asarray(t[j:j + T + 1]).astype(np.int64)
    tm = np.asarray(msk[j:j + T + 1])
    # documents the target window touches (only meaningful for train windows; val text is not indexed)
    bad_docs = set()
    meta = ix.meta
    if j + T + 1 <= meta["nch"][si] * C:
        c0, c1 = j // C, (j + T) // C
        bad_docs = set(np.unique(ix.doc[meta["base"][si] + c0:meta["base"][si] + c1 + 1]).tolist())
    cand, _ = ix.search(tgt[:Q])
    g_t = set(ngrams8(tgt[Q:]).tolist())
    out_t, out_m, picked, dup = [], [], [], 0
    for cid in cand:
        if int(ix.doc[cid]) in bad_docs:
            continue
        _, ct, cm = ix.chunk(srcs, int(cid))
        ct = np.asarray(ct).astype(np.int64)
        g = ngrams8(ct)
        if len(g) and np.mean([h in g_t for h in g.tolist()]) > G.get("dup_thr", 0.2):
            dup += 1
            continue
        out_t.append(ct); out_m.append(np.asarray(cm)); picked.append(int(cid))
        if len(picked) == K:
            break
    while len(picked) < K:                      # pad with empty chunks (rare)
        out_t.append(np.zeros(C, np.int64)); out_m.append(np.zeros(C, np.uint8)); picked.append(-1)
    toks, ms = [], []
    for ct, cm in zip(out_t[::-1], out_m[::-1]):          # best hit last = nearest to the target
        toks += [ct, [EOS]]; ms += [cm, [1]]
    toks.append(tgt); ms.append(tm)
    return row, np.concatenate(toks).astype(np.uint16), np.concatenate(ms).astype(np.uint8), (picked, dup)


def cmd_windows(a):
    from iyafai.v4.data import WEIGHTS
    ix = Index(a.out)
    srcs = sources(ix.meta["data"])                  # targets come from the primary data only
    vf = ix.meta["val_frac"]
    rng = np.random.default_rng(a.seed + (0 if a.split == "train" else 1000))
    w = np.array([len(t) * WEIGHTS.get(n, 1.0) for n, t, _ in srcs])
    p = w / w.sum()
    T, Q, K = a.T, a.Q, a.K
    jobs = []
    for r in range(a.n):
        si = int(rng.choice(len(srcs), p=p))
        n = len(srcs[si][1])
        cut = int(n * (1 - vf))
        lo, hi = (0, cut - T - 1) if a.split == "train" else (cut, n - T - 1)
        hi = max(lo + 1, hi)
        jobs.append((r, si, min(int(rng.integers(lo, hi)), n - T - 1), Q, T, K))
    L = K * (C + 1) + T + 1
    pre = os.path.join(a.out, f"{a.split}{a.suffix}")
    X = np.lib.format.open_memmap(pre + "_tok.npy", "w+", np.uint16, (a.n, L))
    M = np.lib.format.open_memmap(pre + "_mask.npy", "w+", np.uint8, (a.n, L))
    info = {"src": [srcs[j[1]][0] for j in jobs], "start": [j[2] for j in jobs], "picked": [None] * a.n,
            "dup": [0] * a.n, "L": L, "T": T, "Q": Q, "K": K, "C": C, "tstart": K * (C + 1)}
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.out, ix.meta["data"], a.dup_thr)) as pool:
        for i, (r, tk, mk, (pk, dup)) in enumerate(pool.imap_unordered(_one, jobs, chunksize=16)):
            X[r] = tk; M[r] = mk
            info["picked"][r] = pk; info["dup"][r] = dup
            if i % 2000 == 0:
                print(f"{i}/{a.n} {time.time()-t0:.0f}s", flush=True)
    X.flush(); M.flush()
    json.dump(info, open(pre + "_info.json", "w"))
    print(f"done {a.split}: {a.n} windows of {L}, {time.time()-t0:.0f}s, "
          f"pad rate {np.mean([x == -1 for pk in info['picked'] for x in pk]):.3f}, "
          f"dup dropped/window {np.mean(info['dup']):.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["index", "windows"])
    ap.add_argument("--data", default=os.environ.get("V4_DATA", "data/mix_v1_k64"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.002)
    ap.add_argument("--extra", default=None, help="extra retrieval-only store (e.g. scripts/ric_wiki_prep.py output)")
    ap.add_argument("--keep-frac", type=float, default=1.0, help="index only this share of chunks (corpus-size ablation)")
    ap.add_argument("--df-max", type=float, default=0.002)
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--Q", type=int, default=128)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dup-thr", type=float, default=0.2, help="drop chunks sharing > this share of 8-grams (1.01 = off)")
    ap.add_argument("--suffix", default="", help="output name suffix, e.g. _nodup -> val_nodup_tok.npy")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"index": cmd_index, "windows": cmd_windows}[a.cmd](a)


if __name__ == "__main__":
    main()
