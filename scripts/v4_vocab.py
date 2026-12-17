"""v4 vocabulary: prune the Qwen3.5 tokenizer (248k) to the 65,535 most frequent ids of mix_v1 (plus every
byte-level base token and every added/special token), so ids fit uint16 (0 = pad). Pruned tokens are split
along their BPE merges into kept tokens (decodes to identical text).

Outputs in data/mix_v1_k64/:
  keep.npy            sorted original ids; compact id = index + 1
  split.npz           flat table: for every original id, its compact-id expansion (offsets/lengths/flat)
  <src>.u16/<src>.m8  remapped token stream and loss mask (mask repeated over split pieces)
  meta.json
"""
import json, os, sys, time
import numpy as np

SRC = "data/mix_v1_tok"
OUT = "data/mix_v1_k64"
TOKP = os.path.join(os.path.dirname(__file__), "..", "artifacts", "c1", "data", "tokenizer.json")
KEEP = 65535
CH = 20_000_000


def names():
    return sorted(f[:-8] for f in os.listdir(SRC) if f.endswith(".tok.u32"))


def main():
    os.makedirs(OUT, exist_ok=True)
    tj = json.load(open(TOKP))
    vocab, merges = tj["model"]["vocab"], tj["model"]["merges"]
    added = [t["id"] for t in tj["added_tokens"]]
    V = max(max(vocab.values()), max(added)) + 1
    t0 = time.time()
    if not os.path.exists(f"{OUT}/keep.npy"):
        cnt = np.zeros(V, np.int64)
        for n in names():
            a = np.memmap(f"{SRC}/{n}.tok.u32", np.uint32, "r")
            for i in range(0, len(a), CH):
                cnt += np.bincount(np.asarray(a[i:i + CH]), minlength=V)
            print("count", n, len(a), f"{time.time()-t0:.0f}s", flush=True)
        base = [i for s, i in vocab.items() if len(s) == 1]
        keep = set(base) | set(added)
        for i in np.argsort(-cnt, kind="stable"):
            if len(keep) >= KEEP or cnt[i] == 0:
                break
            keep.add(int(i))
        keep = np.array(sorted(keep), np.int64)
        km = np.zeros(V, bool); km[keep] = True
        print(f"keep {len(keep)} coverage {cnt[km].sum()/cnt.sum():.5f}", flush=True)
        np.save(f"{OUT}/keep.npy", keep)
        np.save(f"{OUT}/counts.npy", cnt)
    keep = np.load(f"{OUT}/keep.npy")
    km = np.zeros(V, bool); km[keep] = True
    comp = np.zeros(V, np.int64); comp[keep] = np.arange(1, len(keep) + 1)
    parts = {}
    for m in merges:
        l, r = (m.split(" ", 1) if isinstance(m, str) else m)
        if l + r in vocab and l in vocab and r in vocab:
            parts.setdefault(vocab[l + r], (vocab[l], vocab[r]))
    memo = {}

    def split(t):
        if km[t]:
            return [int(comp[t])]
        if t in memo:
            return memo[t]
        if t not in parts:                    # unreachable id (never produced): map to nothing
            memo[t] = []
            return []
        l, r = parts[t]
        memo[t] = split(l) + split(r)
        return memo[t]

    sys.setrecursionlimit(100000)
    lens = np.zeros(V, np.int64); flat = []; offs = np.zeros(V, np.int64)
    for t in range(V):
        s = split(t)
        offs[t] = len(flat); lens[t] = len(s); flat += s
    flat = np.array(flat, np.uint16)
    np.savez(f"{OUT}/split.npz", offs=offs, lens=lens, flat=flat)
    meta = json.load(open(f"{OUT}/meta.json")) if os.path.exists(f"{OUT}/meta.json") else {}
    for n in names():
        if n in meta:
            continue
        a = np.memmap(f"{SRC}/{n}.tok.u32", np.uint32, "r")
        m = np.memmap(f"{SRC}/{n}.mask.u8", np.uint8, "r")
        ft, fm = open(f"{OUT}/{n}.u16", "wb"), open(f"{OUT}/{n}.m8", "wb")
        tot = 0
        for i in range(0, len(a), CH):
            x = np.asarray(a[i:i + CH]).astype(np.int64)
            L = lens[x]
            start = np.cumsum(L) - L
            idx = np.repeat(offs[x] - start, L) + np.arange(L.sum())
            ft.write(flat[idx].tobytes())
            fm.write(np.repeat(np.asarray(m[i:i + CH]), L).tobytes())
            tot += int(L.sum())
        ft.close(); fm.close()
        meta[n] = {"tokens_in": int(len(a)), "tokens": tot}
        json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)
        print("remap", n, len(a), "->", tot, f"{time.time()-t0:.0f}s", flush=True)
    # sanity: round trip decode on a sample
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOKP)
    n = names()[0]
    a = np.memmap(f"{SRC}/{n}.tok.u32", np.uint32, "r")[:2000]
    b = np.memmap(f"{OUT}/{n}.u16", np.uint16, "r")[:4000]
    da, db = tk.decode(a.tolist()), tk.decode(keep[b.astype(np.int64) - 1].tolist())
    assert db.startswith(da[:2000]), "round trip mismatch"
    print("ok", flush=True)


if __name__ == "__main__":
    main()
