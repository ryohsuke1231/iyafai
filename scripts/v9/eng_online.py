"""Qwen4 Engram features computed on the fly (no 512 B/token precomputed file): worker processes hash the 2/3-grams, pread the
IQ4_NL rows from the GGUF shard (with a per-worker row cache; n-gram rows are Zipf-distributed so hot rows stay cached), dequantise,
and apply the folded linear map M = W_value^T @ P_pca [2048, 256]. Identical to eng4.py --featurize output (value @ Pm).

  ol = OnlineEng(train_u32, meta_npz, table_gguf, proj_npy, workers=6)
  fut = ol.submit(starts, seq)   # -> concurrent.futures.Future of float16 [B, seq, 256]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_G = {}


def _init(arr_paths, meta, table, proj, cache_rows):
    from eng4 import Engram4
    E = Engram4(with_value=True, meta=meta, table=table)
    E.cache = {}
    if isinstance(arr_paths, str):
        arr_paths = [arr_paths]
    _G.update(E=E, arrs=[np.memmap(p, np.uint32, "r") for p in arr_paths], M=(E.W.T @ np.load(proj)).astype(np.float32), cap=cache_rows)


def _feats(starts, seq, srcs=None):
    E, M = _G["E"], _G["M"]
    if len(E.cache) > _G["cap"]:
        E.cache.clear()
    out = np.empty((len(starts), seq, M.shape[1]), np.float16)
    for i, s in enumerate(starts):
        arr = _G["arrs"][0 if srcs is None else int(srcs[i])]
        st = max(0, int(s) - 2)
        toks = np.asarray(arr[st: int(s) + seq]).astype(np.int64)
        e = E.emb(toks)[int(s) - st:]
        out[i] = (e @ M).astype(np.float16)
    return out


class OnlineEng:
    def __init__(self, arr_paths, meta, table, proj, workers=6, cache_rows=1_500_000):
        self.ex = ProcessPoolExecutor(workers, initializer=_init, initargs=(arr_paths, meta, table, proj, cache_rows))

    def submit(self, starts, seq, srcs=None):
        return self.ex.submit(_feats, np.asarray(starts), seq, None if srcs is None else np.asarray(srcs))


if __name__ == "__main__":       # check against precomputed features + throughput
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/data/v7t_qwen"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--meta", default="data/data/v9_qmix/eng4_meta.npz")
    ap.add_argument("--table", default="data/models/q4/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf")
    ap.add_argument("--proj", default="data/data/v7t_qwen/eng4_val.npy.proj.npy")
    a = ap.parse_args()
    ol = OnlineEng(os.path.join(a.data, "val.u32"), a.meta, a.table, a.proj, a.workers)
    ref = np.load(os.path.join(a.data, "eng4_val.npy"), mmap_mode="r")
    f = ol.submit([1000, 50000], 256).result()
    print("maxdiff vs precomputed", float(np.abs(f[0].astype(np.float32) - ref[1000:1256].astype(np.float32)).max()),
          float(np.abs(f[1].astype(np.float32) - ref[50000:50256].astype(np.float32)).max()), "ref absmax", float(np.abs(ref[1000:1256]).max()))
    rng = np.random.default_rng(0); n = len(np.memmap(os.path.join(a.data, "val.u32"), np.uint32, "r"))
    for rnd in range(3):
        t = time.time(); futs = [ol.submit(rng.integers(0, n - 1100, 4), 1024) for _ in range(16)]
        [x.result() for x in futs]
        print(f"round {rnd}: {16 * 4 * 1024 / (time.time() - t):.0f} tok/s with {a.workers} workers", flush=True)
