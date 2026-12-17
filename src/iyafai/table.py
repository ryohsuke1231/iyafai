"""Plan C3: gradient-free consolidation of teacher knowledge into hashed context tables on SSD.

For each context length K, every byte position p of the teacher-extracted corpus writes the teacher's hidden
state (PCA'd, the token ending at or before p, i.e. causal) into row hash(bytes[p-K:p]) % R: the table keeps
the running mean and the count. No gradients: the table is written once, like a consolidation sweep.
The student reads, for each patch, the rows of its last K bytes (mean + log count per K) as an extra input.

Build:  python scripts/c3_build.py --src DIR[,DIR...] --out artifacts/iyafai/c3/t1 --ks 6,12,24 --rows-log2 21
The table must be built from data the student does not train on (else rare contexts leak the target's own
hidden state).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

MUL = np.uint64(0x100000001B3)


def ctx_hash(a: np.ndarray, pos: np.ndarray, K: int, R: int) -> np.ndarray:
    """a: byte array; pos: (...) int64 absolute positions (exclusive end). -> row ids (...) for bytes a[pos-K:pos]."""
    h = np.full(pos.shape, np.uint64(0xCBF29CE484222325) ^ np.uint64(K * 0x9E3779B1), dtype=np.uint64)
    p = np.maximum(pos, K)
    with np.errstate(over="ignore"):
        for j in range(K, 0, -1):
            h = (h ^ a[p - j].astype(np.uint64)) * MUL
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
    return (h % np.uint64(R)).astype(np.int64)


class HashTables:
    def __init__(self, root: str):
        r = Path(root)
        m = json.loads((r / "meta.json").read_text())
        self.ks, self.R, self.H = m["ks"], m["rows"], m["hdim"]
        self.tab = [np.memmap(r / f"tab_{k}.f16", dtype=np.float16, mode="r").reshape(self.R, self.H) for k in self.ks]
        self.cnt = [np.memmap(r / f"cnt_{k}.f32", dtype=np.float32, mode="r") for k in self.ks]
        self.dim = len(self.ks) * (self.H + 1)

    def lookup(self, a: np.ndarray, idx: np.ndarray, T: int, P: int) -> torch.Tensor:
        """Features for samples a[idx_i : idx_i+T]: patch n (n < T/P - 1) sees bytes up to idx+P*(n+1).
        -> (B, N, dim) float32."""
        pend = idx[:, None] + P * np.arange(1, T // P)[None]
        out = []
        for k, tab, cnt in zip(self.ks, self.tab, self.cnt):
            rows = ctx_hash(a, pend, k, self.R)
            flat = rows.reshape(-1)
            out.append(torch.from_numpy(tab[flat].astype(np.float32)).view(*rows.shape, self.H))
            out.append(torch.from_numpy(np.log1p(cnt[flat])).view(*rows.shape, 1) * 0.1)
        return torch.cat(out, -1)
