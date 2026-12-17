"""X-TAB1 / S1a: build the collision-free token n-gram table (next-token stats) from the train split of mix_v1 with an
external sort on disk, and in the same pass precompute the table features for a fixed training subset (leave-one-out)
and for the whole val split. See docs/V4_SSD_PLAN.md (S1, X-TAB0).

Per order o (context = the o tokens ending at position t, predicting token t+1):
  table/o{o}/b{bucket}.npz   keys (u64 ctx hash), total (u32), tok (n,4) u16, cnt (n,4) u32   -- contexts with total >= 2
  feat/{sub,val}_o{o}.{tok,cnt,tot}  aligned with sub.u16 / val.u16 positions: top-4 next tokens, their counts, total.
Leave-one-out for the training subset: its own occurrence is subtracted, and a feature is kept only if the count of the
OTHER occurrences is >= 2 (same rule as a val lookup into the pruned table), so training never sees its own answer.

  python scripts/v4_tab_build.py subset --out DIR --sub-tokens 3e8          # pick the training subset + val split
  python scripts/v4_tab_build.py order --out DIR --order 4 --tmp TMPDIR      # one order (run several in parallel)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import numpy as np

DATA = os.environ.get("V4_DATA", "data/mix_v1_k64")
VAL_FRAC = 0.002
BLOCK = 1 << 16
NB = 256                       # disk buckets (top 8 bits of the context hash)
NQ = 64                        # output ranges for the scatter back to position order
MUL = np.uint64(0x100000001B3)
GOLD = np.uint64(0x9E3779B97F4A7C15)
WEIGHTS = {"fineweb_edu": 0.6, "fineweb2_ja": 0.8, "openthoughts": 0.7, "smoltalk": 1.0, "openmath2": 1.0,
           "openscience": 0.6, "opencodeinstruct": 1.0, "opc_pkg": 1.0, "opc_evol": 1.5, "opc_edu": 2.0,
           "gsm8k": 4.0, "ja_logic_math_code": 1.2, "ja_magpie": 2.0, "ja_oasst2": 3.0, "ja_tanuki": 2.0,
           "ja_wikiqa": 2.0}                                  # = iyafai.v4.data.WEIGHTS
SREC = np.dtype([("h", "<u8"), ("y", "<u2")])
QREC = np.dtype([("h", "<u8"), ("y", "<u2"), ("q", "<u4"), ("s", "u1")])


def fmix(h):
    with np.errstate(over="ignore"):
        h = h ^ (h >> np.uint64(33)); h = h * np.uint64(0xFF51AFD7ED558CCD)
        h = h ^ (h >> np.uint64(33)); h = h * np.uint64(0xC4CEB9FE1A85EC53)
        return h ^ (h >> np.uint64(33))


def ctx_hash(c: np.ndarray, ends: np.ndarray, n: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        h = np.full(ends.shape, np.uint64(0xCBF29CE484222325) ^ (np.uint64(n) * GOLD), np.uint64)
        for j in range(n - 1, -1, -1):
            h = (h ^ c[ends - j].astype(np.uint64)) * MUL
        return fmix(h)


def sources():
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    return [n for n in sorted(meta) if os.path.exists(os.path.join(DATA, f"{n}.u16"))]


def tokens(s):
    return np.memmap(os.path.join(DATA, f"{s}.u16"), np.uint16, "r")


# ---------------------------------------------------------------------------------------------------------- subset
def cmd_subset(a):
    """sub: blocks of BLOCK tokens spread evenly over each source's train split, tokens per source ~ Mix weights.
    val: the whole val split of every source. Saves the tokens and (source, start) of every block."""
    srcs = sources()
    w = np.array([len(tokens(s)) * WEIGHTS.get(s, 1.0) for s in srcs]); w = w / w.sum()
    sub_blocks, val_blocks = [], []
    for si, s in enumerate(srcs):
        n = len(tokens(s)); cut = int(n * (1 - VAL_FRAC))
        nb = min(int(a.sub_tokens * w[si] / BLOCK) + 1, (cut - 1) // BLOCK)
        starts = np.linspace(0, cut - BLOCK - 1, nb).astype(np.int64)
        sub_blocks += [(si, int(p)) for p in starts]
        for p in range(cut, n - 1, BLOCK):
            val_blocks.append((si, p, min(BLOCK, n - 1 - p)))
    os.makedirs(a.out, exist_ok=True)
    for name, blocks in (("sub", [(si, p, BLOCK) for si, p in sub_blocks]), ("val", val_blocks)):
        arr = np.lib.format.open_memmap(os.path.join(a.out, f"{name}.npy"), "w+", np.uint16, (sum(b[2] for b in blocks),))
        nxt = np.lib.format.open_memmap(os.path.join(a.out, f"{name}_next.npy"), "w+", np.uint16, arr.shape)
        o = 0
        for si, p, L in blocks:
            t = tokens(srcs[si])
            arr[o:o + L] = t[p:p + L]; nxt[o:o + L] = t[p + 1:p + L + 1]; o += L
        arr.flush(); nxt.flush()
        np.save(os.path.join(a.out, f"{name}_blocks.npy"), np.array(blocks, np.int64))
        print(f"{name}: {len(blocks)} blocks, {o / 1e6:.1f}M tokens", flush=True)
    json.dump({"sources": srcs, "block": BLOCK, "val_frac": VAL_FRAC, "data": DATA}, open(os.path.join(a.out, "subset.json"), "w"))


# ----------------------------------------------------------------------------------------------------------- order
class Buckets:
    def __init__(self, d, dtype, n=NB):
        os.makedirs(d, exist_ok=True)
        self.d, self.dt, self.n = d, dtype, n
        self.f = [open(os.path.join(d, f"{i:03d}.bin"), "ab") for i in range(n)]

    def add(self, rec, b):
        o = np.argsort(b, kind="stable")
        rec, b = rec[o], b[o]
        cuts = np.searchsorted(b, np.arange(self.n + 1))
        for i in range(self.n):
            if cuts[i + 1] > cuts[i]:
                rec[cuts[i]:cuts[i + 1]].tofile(self.f[i])

    def close(self):
        for f in self.f:
            f.close()

    def load(self, i):
        return np.fromfile(os.path.join(self.d, f"{i:03d}.bin"), self.dt)


def cmd_order(a):
    o = a.order
    out = a.out
    sub = json.load(open(os.path.join(out, "subset.json")))
    srcs = sub["sources"]
    tmp = os.path.join(a.tmp, f"o{o}")
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    t0 = time.time()
    # 1) partition the source records (ctx hash, next) of every train position into NB buckets on disk
    sb = Buckets(os.path.join(tmp, "src"), SREC)
    ntot = 0
    for s in srcs:
        t = tokens(s); cut = int(len(t) * (1 - VAL_FRAC))
        for lo in range(o - 1, cut - 1, a.chunk):
            hi = min(cut - 1, lo + a.chunk)              # context ends e in [lo, hi), next = e+1 < cut
            c = np.asarray(t[max(0, lo - o + 1):hi + 1])
            base = max(0, lo - o + 1)
            ends = np.arange(lo, hi) - base
            h = ctx_hash(c, ends, o)
            rec = np.empty(len(h), SREC); rec["h"] = h; rec["y"] = c[ends + 1]
            sb.add(rec, (h >> np.uint64(56)).astype(np.int64))
            ntot += len(h)
        print(f"o{o} src {s}: {ntot / 1e9:.2f}B records {time.time() - t0:.0f}s", flush=True)
    sb.close()
    # 2) partition the queries (training subset with leave-one-out, val split)
    qb = Buckets(os.path.join(tmp, "q"), QREC)
    nq = {}
    for si, name in enumerate(("sub", "val")):
        blocks = np.load(os.path.join(out, f"{name}_blocks.npy"))
        q0 = 0
        for bsrc, p, L in blocks:
            t = tokens(srcs[bsrc])
            lo = max(p, o - 1)                           # positions whose full context exists in the source
            c = np.asarray(t[lo - o + 1:p + L + 1])
            ends = np.arange(lo, p + L) - (lo - o + 1)
            h = ctx_hash(c, ends, o)
            rec = np.empty(len(h), QREC); rec["h"] = h; rec["y"] = c[ends + 1]
            rec["q"] = q0 + (lo - p) + np.arange(len(h)); rec["s"] = si
            qb.add(rec, (h >> np.uint64(56)).astype(np.int64))
            q0 += L
        nq[name] = int(q0)
    qb.close()
    print(f"o{o} queries {nq} {time.time() - t0:.0f}s", flush=True)
    # 3) per bucket: aggregate, write the pruned table, answer the queries into NQ position ranges
    tdir = os.path.join(out, "table", f"o{o}"); os.makedirs(tdir, exist_ok=True)
    ob = {name: Buckets(os.path.join(tmp, f"out_{name}"), np.dtype([("q", "<u4"), ("tok", "<u2", (4,)), ("cnt", "<u4", (4,)), ("tot", "<u4")]), NQ)
          for name in nq}
    stats = {"contexts": 0, "kept": 0, "pairs": 0}
    for b in range(NB):
        r = sb.load(b)
        r = r[np.lexsort((r["y"], r["h"]))]
        h, y = r["h"], r["y"]
        newp = np.ones(len(r), bool); newp[1:] = (h[1:] != h[:-1]) | (y[1:] != y[:-1])
        ps = np.nonzero(newp)[0]
        pc = np.diff(np.append(ps, len(r))).astype(np.uint32)
        ph, py = h[ps], y[ps]
        newc = np.ones(len(ps), bool); newc[1:] = ph[1:] != ph[:-1]
        cs = np.nonzero(newc)[0]
        cid = np.cumsum(newc) - 1
        tot = np.add.reduceat(pc, cs).astype(np.uint32)
        keys = ph[cs]
        o2 = np.lexsort((-pc.astype(np.int64), cid))      # pairs by context, count desc
        rank = np.arange(len(o2)) - cs[cid[o2]]
        top = rank < 4
        tok = np.zeros((len(cs), 4), np.uint16); cnt = np.zeros((len(cs), 4), np.uint32)
        tok[cid[o2][top], rank[top]] = py[o2][top]; cnt[cid[o2][top], rank[top]] = pc[o2][top]
        keep = tot >= 2
        np.savez(os.path.join(tdir, f"b{b:03d}.npz"), keys=keys[keep], total=tot[keep], tok=tok[keep], cnt=cnt[keep])
        stats["contexts"] += len(cs); stats["kept"] += int(keep.sum()); stats["pairs"] += len(ps)
        q = qb.load(b)
        i = np.searchsorted(keys, q["h"]); i[i == len(keys)] = 0
        hit = keys[i] == q["h"]
        qt = np.where(hit, tot[i], 0).astype(np.int64)
        qk = np.where(hit[:, None], tok[i], 0); qc = np.where(hit[:, None], cnt[i], 0).astype(np.int64)
        own = (q["s"] == 0)                               # training subset: subtract its own occurrence
        qt = qt - own
        m = own[:, None] & (qk == q["y"][:, None]) & (qc > 0)
        qc = qc - m
        ok = qt >= 2
        qk = np.where(ok[:, None] & (qc > 0), qk, 0); qc = np.where(ok[:, None], qc, 0); qt = np.where(ok, qt, 0)
        for si, name in enumerate(("sub", "val")):
            sel = q["s"] == si
            rec = np.empty(int(sel.sum()), ob[name].dt)
            rec["q"] = q["q"][sel]; rec["tok"] = qk[sel]; rec["cnt"] = qc[sel]; rec["tot"] = qt[sel]
            ob[name].add(rec, (rec["q"].astype(np.int64) * NQ // nq[name]))
        os.remove(os.path.join(sb.d, f"{b:03d}.bin")); os.remove(os.path.join(qb.d, f"{b:03d}.bin"))
        if b % 16 == 15:
            print(f"o{o} bucket {b + 1}/{NB} {stats} {time.time() - t0:.0f}s", flush=True)
    for x in ob.values():
        x.close()
    # 4) back to position order
    fdir = os.path.join(out, "feat"); os.makedirs(fdir, exist_ok=True)
    for name, n in nq.items():
        tk = np.lib.format.open_memmap(os.path.join(fdir, f"{name}_o{o}_tok.npy"), "w+", np.uint16, (n, 4))
        ct = np.lib.format.open_memmap(os.path.join(fdir, f"{name}_o{o}_cnt.npy"), "w+", np.uint32, (n, 4))
        tt = np.lib.format.open_memmap(os.path.join(fdir, f"{name}_o{o}_tot.npy"), "w+", np.uint32, (n,))
        for j in range(NQ):
            r = ob[name].load(j)
            tk[r["q"]] = r["tok"]; ct[r["q"]] = r["cnt"]; tt[r["q"]] = r["tot"]
        tk.flush(); ct.flush(); tt.flush()
        print(f"o{o} {name}: features hit {float((tt[:] > 0).mean()):.3f}", flush=True)
    shutil.rmtree(tmp)
    stats["seconds"] = round(time.time() - t0)
    json.dump(stats, open(os.path.join(tdir, "stats.json"), "w"))
    print(f"o{o} done {stats}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["subset", "order"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmp", default=None)
    ap.add_argument("--order", type=int, default=4)
    ap.add_argument("--sub-tokens", type=float, default=3e8)
    ap.add_argument("--chunk", type=int, default=1 << 24)
    a = ap.parse_args()
    a.tmp = a.tmp or os.path.join(a.out, "tmp")
    {"subset": cmd_subset, "order": cmd_order}[a.cmd](a)
