"""K6 decode-speed check for a core0-shaped generator: batch-1 incremental decoding with a KV cache on the CPU, plus the
per-token Engram read from the SSD (16 rows via pread, IQ4_NL dequant, composed value+PCA projection), the next token's rows
prefetched in a background thread while the core runs. Random weights (speed only).

  python scripts/v9/core0_speed.py --d 768 --layers 12 --n 256 --threads 8 [--int8] [--no-eng]
"""
import argparse
import os
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core0 import Core0  # noqa: E402


@torch.no_grad()
def step(model, x_emb, pos, cache, feat):
    """one token through the core; cache: list of (K, V) tensors [1, h, t, dh] per block"""
    h = model.inp(x_emb) + model.pos[pos]
    h = h[None, None]
    for i, b in enumerate(model.blocks):
        B, T, D = h.shape
        q, k, v = b.qkv(b.n1(h)).view(1, 1, 3, b.h, D // b.h).permute(2, 0, 3, 1, 4)
        K, V = cache[i]
        K = torch.cat([K, k], 2); V = torch.cat([V, v], 2); cache[i] = (K, V)
        a = F.scaled_dot_product_attention(q, K, V).transpose(1, 2).reshape(1, 1, D)
        h = h + b.o(a)
        h = h + b.f2(F.gelu(b.f1(b.n2(h))))
        if model.inj is not None and i in model.inject_at:
            h, _ = model.inj[model.inject_at.index(i)](h, feat)
    return model.head(model.norm(h))[0, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=768); ap.add_argument("--layers", type=int, default=12); ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--vocab", type=int, default=64979); ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--prompt", type=int, default=64); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--int8", action="store_true", help="dynamic int8 quantised Linear layers")
    ap.add_argument("--bf16", action="store_true"); ap.add_argument("--no-eng", action="store_true")
    ap.add_argument("--meta", default="data/models/q4/eng4_meta.npz")
    ap.add_argument("--table", default="data/models/q4/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf")
    ap.add_argument("--proj", default="data/data/v7t_qwen/eng4_val.npy.proj.npy")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    emb = np.random.randn(a.vocab, 768).astype(np.float32)
    model = Core0(emb, a.vocab, a.d, a.layers, a.heads, 4096, fdim=0 if a.no_eng else 256, inject_at=(0, 4)).eval()
    for m in model.inj or []:
        torch.nn.init.normal_(m.v.weight, std=0.02)
    if a.int8:
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    if a.bf16:
        model = model.to(torch.bfloat16)
    dt = torch.bfloat16 if a.bf16 else torch.float32
    E = None
    if not a.no_eng:
        from eng4 import Engram4
        E = Engram4(meta=a.meta, table=a.table)
        P = np.load(a.proj).astype(np.float32)                 # [2048, 256] PCA basis on value outputs
        WP = torch.from_numpy(E.W.astype(np.float32).T @ P)    # rows(2048) -> features(256) in one matmul
    toks = list(np.random.default_rng(0).integers(0, 248000, a.prompt + a.n))
    nh = a.d // a.heads
    cache = [(torch.zeros(1, a.heads, 0, nh, dtype=dt), torch.zeros(1, a.heads, 0, nh, dtype=dt)) for _ in range(a.layers)]

    def feat_for(i):
        if E is None:
            return None
        ctx = np.array(toks[max(0, i - 2): i + 1], dtype=np.int64)
        r = E.emb(ctx)[-1]                                      # [2048] concatenated rows of the last token
        return (torch.from_numpy(np.ascontiguousarray(r, dtype=np.float32)) @ WP).to(dt)[None, None]

    times = []; tf = []
    nxt = {}
    th = None
    for i in range(a.prompt + a.n):
        t0 = time.perf_counter()
        if th is not None:
            th.join()
        f = nxt.pop(i, None)
        if f is None:
            f = feat_for(i)
        if i + 1 < len(toks):                                   # prefetch next token's rows (depends only on known tokens)
            th = threading.Thread(target=lambda j=i + 1: nxt.__setitem__(j, feat_for(j))); th.start()
        t1 = time.perf_counter()
        x = model.emb.weight[min(int(toks[i]), a.vocab - 1)].to(dt)
        lg = step(model, x, i, cache, f)
        _ = int(lg.argmax())
        t2 = time.perf_counter()
        if i >= a.prompt:
            times.append(t2 - t0); tf.append(t1 - t0)
    if th is not None:
        th.join()
    t = np.array(times)
    print(f"d{a.d} L{a.layers} int8={a.int8} bf16={a.bf16} eng={not a.no_eng} threads={a.threads}: "
          f"{1/t.mean():.1f} tok/s (median {1/np.median(t):.1f}), wait for rows {np.mean(tf)*1e3:.2f} ms, "
          f"params {sum(p.numel() for p in model.parameters())/1e6:.0f}M", flush=True)


if __name__ == "__main__":
    main()
