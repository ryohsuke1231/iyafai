"""Analyse a moe_trace dump (tools/moe_trace): expert usage per category, coverage, locality, and cache simulations
for the K6 body design (ABSORB_DESIGN §2.1, §7-1).

  python scripts/v9/moe_stats.py artifacts/v9/moe_trace/trace.bin artifacts/v9/moe_trace/cats.json
"""
import json
import sys
from collections import OrderedDict, defaultdict

import numpy as np

E = 256
BYTES_PER_EXPERT_Q3 = (5.201 + 5.201 + 6.2) * 1e9 / (41 * 256)  # gate+up+down (down approx) per expert at Q3_K_XL


def load(path):
    docs = []
    with open(path, "rb") as f:
        while True:
            h = f.read(12)
            if len(h) < 12:
                break
            n, nl, k = np.frombuffer(h, np.int32)
            toks = np.frombuffer(f.read(4 * n), np.int32)
            ids = np.frombuffer(f.read(2 * n * nl * k), np.uint16).reshape(n, nl, k)
            docs.append((toks, ids))
    # llama.cpp skips non-output rows in the last layer -> drop layers that are mostly missing
    nl = docs[0][1].shape[1]
    good = [l for l in range(nl) if np.mean([(d[1][:, l] == 0xffff).mean() for d in docs]) < 0.5]
    docs = [(t, i[:, good]) for t, i in docs]
    return docs


def coverage(counts, q):
    c = np.sort(counts)[::-1]; cs = np.cumsum(c) / c.sum()
    return int(np.searchsorted(cs, q) + 1)


def lru_sim(docs, cap_experts, layers):
    """global LRU over (layer, expert); returns misses per token (experts read from SSD per token)"""
    cache = OrderedDict(); miss = 0; ntok = 0
    for toks, ids in docs:
        for t in range(ids.shape[0]):
            ntok += 1
            for l in range(layers):
                for e in ids[t, l]:
                    key = (l, int(e))
                    if key in cache:
                        cache.move_to_end(key)
                    else:
                        miss += 1; cache[key] = 1
                        if len(cache) > cap_experts:
                            cache.popitem(last=False)
    return miss / ntok


def main():
    docs = load(sys.argv[1]); cats = json.load(open(sys.argv[2]))
    cats = cats[:len(docs)]
    nl = docs[0][1].shape[1]; k = docs[0][1].shape[2]
    print(f"docs {len(docs)} tokens {sum(len(t) for t, _ in docs)} layers {nl} k {k} bytes/expert {BYTES_PER_EXPERT_Q3/1e6:.2f} MB")
    bycat = defaultdict(lambda: np.zeros((nl, E)))
    for (toks, ids), c in zip(docs, cats):
        for l in range(nl):
            np.add.at(bycat[c][l], ids[:, l].ravel(), 1)
    allc = sum(bycat.values())
    out = {}
    print("\n== experts needed to cover q of selections (mean over layers) ==")
    for c in sorted(bycat) + ["ALL"]:
        cnt = allc if c == "ALL" else bycat[c]
        cov = {q: np.mean([coverage(cnt[l], q) for l in range(nl)]) for q in (0.5, 0.9, 0.99)}
        unused = np.mean([(cnt[l] == 0).sum() for l in range(nl)])
        print(f"{c:8s} 50%:{cov[0.5]:6.1f} 90%:{cov[0.9]:6.1f} 99%:{cov[0.99]:6.1f} unused:{unused:6.1f}")
        out[c] = {"cov": cov, "unused": unused}
    print("\n== overlap of the top-90% expert sets between categories (Jaccard, mean over layers) ==")
    cs = sorted(bycat)
    def topset(cnt, l, q=0.9):
        o = np.argsort(cnt[l])[::-1]; n = coverage(cnt[l], q); return set(o[:n].tolist())
    print("        " + " ".join(f"{c[:7]:>7s}" for c in cs))
    for a in cs:
        row = []
        for b in cs:
            j = np.mean([len(topset(bycat[a], l) & topset(bycat[b], l)) / len(topset(bycat[a], l) | topset(bycat[b], l)) for l in range(nl)])
            row.append(f"{j:7.2f}")
        print(f"{a[:7]:7s} " + " ".join(row))
    print("\n== locality inside a document: fraction of selections whose expert was used by the previous W tokens (same layer) ==")
    for W in (1, 8, 64):
        hit = tot = 0
        for toks, ids in docs:
            n = ids.shape[0]
            for l in range(nl):
                for t in range(1, n):
                    prev = ids[max(0, t - W):t, l].ravel()
                    hit += np.isin(ids[t, l], prev).sum(); tot += k
        print(f"W={W:3d}: {hit / tot:.3f}")
    print("\n== global LRU cache (all layers): experts read from SSD per token, and MB/token ==")
    total_experts = nl * E
    for frac in (0.1, 0.2, 0.3, 0.5):
        cap = int(total_experts * frac)
        m = lru_sim(docs, cap, nl)
        print(f"cache {frac:.0%} = {cap} experts ({cap * BYTES_PER_EXPERT_Q3 / 1e9:.1f} GB at Q3, "
              f"{cap * BYTES_PER_EXPERT_Q3 / 1e9 * 2 / 3.5:.1f} GB at 2-bit): miss {m:.1f} experts/token = "
              f"{m * BYTES_PER_EXPERT_Q3 / 1e6:.0f} MB/token Q3")
    json.dump(out, open(sys.argv[1] + ".stats.json", "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
