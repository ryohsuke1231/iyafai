"""Qwen4-35B-A3B Engram (PLE n-gram hash table) reader: exact hash as llama.cpp qwen4exp, IQ4_NL row dequant from the
GGUF memmap, optional value projection. Used to give our own small core the 20B frozen n-gram table as features.

  python scripts/v9/eng4.py --test "東京は日本の首都です。"          # print row ids + first values
  python scripts/v9/eng4.py --featurize ~/data/v7t_qwen/train.u32 --out feats.f16 --dim 256 [--limit N]
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

D = "data/models/q4/"
P1 = D + "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
P2 = D + "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf"


class Engram4:
    def __init__(self, with_value=True):
        from gguf import GGUFReader
        r1 = GGUFReader(P1)
        f = r1.fields
        g = lambda k: [int(f[k].parts[i][0]) for i in f[k].data]
        self.mult = np.array(g("qwen4exp.ple.layer_multipliers"), dtype=np.uint64)
        self.off = np.array(g("qwen4exp.ple.head_offsets"), dtype=np.uint64)
        self.vs = np.array(g("qwen4exp.ple.head_vocab_sizes"), dtype=np.uint64)
        self.ngram = g("qwen4exp.ple.ngram_size")[0]
        self.per = g("qwen4exp.ple.heads_per_ngram")[0]
        self.eos = g("qwen4exp.ple.eos_token_id")[0]
        self.nh = (self.ngram - 1) * self.per
        r2 = GGUFReader(P2)
        t = r2.tensors[0]
        self.table = t.data                     # raw bytes [rows, 72] for IQ4_NL 128-wide rows
        self.row_bytes = int(self.table.shape[1])
        self.data_off = int(t.data_offset)
        self.fd = os.open(P2, os.O_RDONLY)
        self.ttype = t.tensor_type
        self.W = None
        if with_value:
            for tt in r1.tensors:
                if tt.name == "blk.1.ple_value.weight":
                    from gguf import quants
                    self.W = quants.dequantize(tt.data, tt.tensor_type).astype(np.float32)  # [out, in]
        self.kv = None

    def row_ids(self, toks):
        """toks: 1D int array (one sequence, no padding). returns [T, nh] int64 row ids (llama.cpp rule)."""
        toks = np.asarray(toks, dtype=np.int64)
        T = len(toks)
        ctx = np.full((T, self.ngram), self.eos, dtype=np.int64)
        ctx[:, 0] = toks
        cut = np.zeros(T, dtype=bool)
        for s in range(1, self.ngram):
            tk = np.full(T, -1, dtype=np.int64)
            tk[s:] = toks[:-s]
            cut = cut | (tk < 0) | (tk == self.eos)
            ctx[:, s] = np.where(cut, self.eos, tk)
        cu = ctx.astype(np.uint64)
        ids = np.empty((T, self.nh), dtype=np.int64)
        with np.errstate(over="ignore"):
            for n in range(2, self.ngram + 1):
                mixed = cu[:, 0] * self.mult[0]
                for j in range(1, n):
                    mixed ^= cu[:, j] * self.mult[j]
                base = (n - 2) * self.per
                for gi in range(self.per):
                    h = base + gi
                    ids[:, h] = (mixed % self.vs[h] + self.off[h]).astype(np.int64)
        return ids

    def gather(self, flat, threads=32):
        """parallel pread of unique rows (NVMe queue depth); returns raw bytes [len(flat), row_bytes]"""
        from concurrent.futures import ThreadPoolExecutor
        uniq, inv = np.unique(flat, return_inverse=True)
        rb = self.row_bytes; base = self.data_off; fd = self.fd
        out = np.empty((len(uniq), rb), dtype=np.uint8)
        parts = np.array_split(np.arange(len(uniq)), threads)

        def work(ix):
            pr = os.pread
            for i in ix:
                out[i] = np.frombuffer(pr(fd, rb, base + int(uniq[i]) * rb), dtype=np.uint8)
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(work, parts))
        return out[inv]

    def rows(self, ids):
        from gguf import quants
        flat = ids.reshape(-1)
        raw = self.gather(flat)
        return quants.dequantize(raw, self.ttype).reshape(*ids.shape, -1).astype(np.float32)  # [T, nh, 128]

    def emb(self, toks):
        ids = self.row_ids(toks)
        return self.rows(ids).reshape(len(toks), -1)        # [T, 2048] (head-major concat, as ggml reshape)

    def value(self, toks):
        e = self.emb(toks)
        return e @ self.W.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test")
    ap.add_argument("--featurize"); ap.add_argument("--out"); ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--chunk", type=int, default=65536)
    ap.add_argument("--proj", default="", help="npy [2048,dim] projection; computed by PCA on a sample if missing")
    a = ap.parse_args()
    E = Engram4(with_value=True)
    if a.test:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/hf/Qwen3.5-0.8B"))
        ids = tok.encode(a.test, add_special_tokens=False)
        print("tokens", ids)
        rid = E.row_ids(ids)
        print("row ids tok0", rid[0].tolist())
        e = E.emb(ids)
        print("emb shape", e.shape, "tok0[:8]", np.round(e[0, :8], 4).tolist(), "tok1[:8]", np.round(e[1, :8], 4).tolist())
        v = E.value(ids)
        print("value tok0[:8]", np.round(v[0, :8], 4).tolist())
        return
    if a.featurize:
        tr = np.memmap(a.featurize, np.uint32, "r")
        n = a.limit or len(tr)
        eos = E.eos
        if a.proj and os.path.exists(a.proj):
            Pm = np.load(a.proj)
        else:
            rng = np.random.default_rng(0)
            samp = []
            for s in rng.integers(0, n - 2048, 64):
                samp.append(E.value(tr[s:s + 512].astype(np.int64)))
            X = np.concatenate(samp)
            X = X - X.mean(0)
            U, S, Vt = np.linalg.svd(X, full_matrices=False)
            Pm = Vt[: a.dim].T.astype(np.float32)
            ev = (S[: a.dim] ** 2).sum() / (S ** 2).sum()
            print(f"PCA {a.dim}: explained {ev:.3f}", flush=True)
            np.save(a.out + ".proj.npy", Pm)
        out = np.lib.format.open_memmap(a.out, mode="w+", dtype=np.float16, shape=(n, a.dim))
        t0 = time.time()
        for s in range(0, n, a.chunk):
            e = min(n, s + a.chunk)
            st = max(0, s - 2)           # context of 2 previous tokens (EOS resets handled inside)
            toks = tr[st:e].astype(np.int64)
            v = E.value(toks)[s - st:]
            out[s:e] = (v @ Pm).astype(np.float16)
            if (s // a.chunk) % 16 == 0:
                print(f"{e}/{n} {(e)/(time.time()-t0):.0f} tok/s", flush=True)
        out.flush()


if __name__ == "__main__":
    main()
