"""Knowledge QA with / without retrieval (docs/EFFICIENCY_PLAN.md §3): Japanese Wikipedia QA pairs from the held-out
part of ja_wikiqa. Query = the question; K chunks from a RIC index (train corpus, optionally + Wikipedia store) are
placed before the chat prompt. Metrics: answer-token loss and greedy exact match (answer string is a prefix of the
generated text), for modes none / ric / shuf (chunks of another question).

  python3 scripts/ric_qa.py --ckpt runs/ric_100M/ckpt.pt --ric work/ric --n 500 --tag ric_100M
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from iyafai.v4.data import V64                       # noqa: E402
from ric_build import Index, sources, ngrams8, EOS  # noqa: E402
from ric_eval import load                           # noqa: E402


def qa_pairs(v, data, n, val_frac=0.002):
    t = np.memmap(os.path.join(data, "ja_wikiqa.u16"), np.uint16, "r")
    s = int(len(t) * (1 - val_frac))
    txt = v.dec(t[s:])
    segs = txt.split("\nuser\n")
    out = []
    for sg in segs[1:]:
        if "\nassistant\n" not in sg:
            continue
        q, a = sg.split("\nassistant\n", 1)
        a = a.split("\n")[0].strip()
        q = q.strip()
        if q and a and len(a) <= 40 and "\n" not in q:
            out.append((q, a))
    rng = np.random.default_rng(0)
    rng.shuffle(out)
    return out[:n]


def retrieve(ix, srcs, q_ids, K, oracle=None, v=None, bad=(), cand=None):
    """oracle: answer string -> chunks containing it are taken first among the top-200 BM25 hits (upper bound of
    what reading can give with a better retriever)."""
    if cand is None:
        cand, _ = ix.search(np.asarray(q_ids, np.int64), topn=200 if oracle else 24)
    if oracle:
        has = [oracle in v.dec(ix.chunk(srcs, int(c))[1]) for c in cand]
        cand = [c for c, h in zip(cand, has) if h] + [c for c, h in zip(cand, has) if not h]
    gq = set(ngrams8(q_ids).tolist())
    out = []
    for cid in cand:
        si, ct, _ = ix.chunk(srcs, int(cid))
        if si in bad:
            continue
        ct = np.asarray(ct).astype(np.int64)
        g = ngrams8(ct)
        if gq and len(g) and np.mean([h in gq for h in g.tolist()]) > 0.05:
            continue                                  # chunk repeats the question itself (duplicate QA row)
        out.append(ct)
        if len(out) == K:
            break
    ctx = []
    for ct in out[::-1]:
        ctx += ct.tolist() + [EOS]
    return ctx


@torch.no_grad()
def score(core, v, ctx, q, a, dev, gen=12):
    p = ctx + v.chat(q)
    ai = v.enc(a)
    x = torch.tensor([p + ai], device=dev)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
        h = core.hidden(x[:, :-1])
    lg = core.logits(h[:, len(p) - 1:]).float()
    loss = F.cross_entropy(lg[0], x[0, len(p):]).item()
    cur = list(p)                                     # greedy (full recompute; short answers)
    for _ in range(gen):
        xx = torch.tensor([cur], device=dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            hh = core.hidden(xx)
        cur.append(int(core.logits(hh[:, -1]).argmax(-1)))
    out = v.dec(cur[len(p):])
    return loss, out.strip().startswith(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ric", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="")
    ap.add_argument("--exclude", default="", help="source names whose chunks are never retrieved, e.g. ja_wikiqa")
    ap.add_argument("--dense", default=None, help="dense retriever dir (ric_dense.py) instead of BM25")
    ap.add_argument("--oracle", action="store_true", help="prefer retrieved chunks that contain the answer")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ix = Index(a.ric)
    srcs = sources(ix.meta["data"], ix.meta.get("extra"))
    v = V64(ix.meta["data"])
    qa = qa_pairs(v, ix.meta["data"], a.n)
    bad = {i for i, (nm, _, _) in enumerate(srcs) if nm in a.exclude.split(",")}
    cands = [None] * len(qa)
    if a.dense:
        from ric_dense import Dense
        D = Dense(a.dense, a.device)
        for i in range(0, len(qa), 256):
            cands[i:i + 256] = D.search([q for q, _ in qa[i:i + 256]], 200 if a.oracle else 24)
        del D
        torch.cuda.empty_cache()
    ctxs = [retrieve(ix, srcs, v.enc(q), a.K, ans if a.oracle else None, v, bad, cands[i]) for i, (q, ans) in enumerate(qa)]
    hit = np.mean([ans in v.dec(c) for c, (_, ans) in zip(ctxs, qa)])
    core, step = load(a.ckpt, a.device)
    res = {m: [0.0, 0] for m in ("none", "ric", "shuf")}
    for i, (q, ans) in enumerate(qa):
        for m, ctx in (("none", []), ("ric", ctxs[i]), ("shuf", ctxs[(i + 1) % len(qa)])):
            lo, ok = score(core, v, ctx, q, ans, a.device)
            res[m][0] += lo
            res[m][1] += int(ok)
    n = len(qa)
    out = {"ckpt": a.ckpt, "step": step, "tag": a.tag, "store": a.ric, "dense": a.dense, "n": n, "answer_in_ctx": round(float(hit), 3),
           **{m: {"ans_loss": round(r[0] / n, 4), "em": round(r[1] / n, 4)} for m, r in res.items()}}
    print(json.dumps(out), flush=True)
    if a.out:
        open(a.out, "a").write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
