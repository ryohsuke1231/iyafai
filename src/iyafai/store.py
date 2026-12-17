"""Value tables for the product-key memory: RAM or SSD (np.memmap).

The memory's values are updated like synapses: only rows that were read are
touched, with a row-wise AdaGrad (one accumulator scalar per row, as in DLRM),
so optimizer state is 1/vdim of the table instead of the 2x of Adam.  This is
what lets the table grow on SSD far beyond RAM during training *and* inference.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch


class ValueStore:
    def __init__(self, slots: int, vdim: int, path: str | os.PathLike | None = None,
                 dtype: str = "float32", init_std: float = 0.02, seed: int = 0,
                 readonly: bool = False):
        self.slots, self.vdim = slots, vdim
        self.path = Path(path) if path else None
        np_dtype = np.dtype(dtype)
        if self.path is None:
            g = torch.Generator().manual_seed(seed)
            self.v = (torch.randn(slots, vdim, generator=g) * init_std).numpy().astype(np_dtype)
            self.acc = np.zeros(slots, dtype=np.float32)
        else:
            self.path.mkdir(parents=True, exist_ok=True)
            vf, af, mf = self.path / "values.bin", self.path / "acc.bin", self.path / "meta.json"
            fresh = not vf.exists()
            mode = "r" if readonly else ("w+" if fresh else "r+")
            self.v = np.memmap(vf, dtype=np_dtype, mode=mode, shape=(slots, vdim))
            if not readonly:
                self.acc = np.memmap(af, dtype=np.float32, mode=mode, shape=(slots,))
            else:
                self.acc = None
            if fresh:
                rng = np.random.default_rng(seed)
                step = max(1, (1 << 26) // vdim)          # init in ~256MB chunks
                for s in range(0, slots, step):
                    e = min(slots, s + step)
                    self.v[s:e] = (rng.standard_normal((e - s, vdim), dtype=np.float32) * init_std).astype(np_dtype)
                self.acc[:] = 0
                self.v.flush()
                mf.write_text(json.dumps({"slots": slots, "vdim": vdim, "dtype": dtype}))
        self.reads = 0

    def gather(self, idx: torch.Tensor) -> torch.Tensor:
        i = idx.cpu().numpy()
        self.reads += len(i)
        return torch.from_numpy(np.asarray(self.v[i], dtype=np.float32))

    def update(self, idx: torch.Tensor, grad: torch.Tensor, lr: float, eps: float = 1e-8,
               wd: float = 0.0):
        """Row-wise AdaGrad on unique rows idx with gradient grad (len(idx), vdim)."""
        i = idx.cpu().numpy()
        g = grad.detach().float().cpu().numpy()
        a = self.acc[i] + (g * g).mean(1)
        self.acc[i] = a
        rows = np.asarray(self.v[i], dtype=np.float32)
        if wd:
            rows *= (1.0 - lr * wd)
        rows -= lr * g / (np.sqrt(a)[:, None] + eps)
        self.v[i] = rows.astype(self.v.dtype)

    def flush(self):
        if isinstance(self.v, np.memmap):
            self.v.flush()
        if isinstance(self.acc, np.memmap):
            self.acc.flush()

    def nbytes(self) -> int:
        return self.slots * self.vdim * self.v.dtype.itemsize

    def state(self) -> dict:
        """For in-RAM stores, a checkpointable copy."""
        return {"v": torch.from_numpy(np.asarray(self.v)), "acc": torch.from_numpy(np.asarray(self.acc))}

    def load_state(self, st: dict):
        self.v[:] = st["v"].numpy().astype(self.v.dtype)
        self.acc[:] = st["acc"].numpy()


def export_fp16(src: ValueStore, dst_dir: str | os.PathLike) -> ValueStore:
    """Inference copy: fp16 values, no optimizer state (half the SSD bytes)."""
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    out = np.memmap(dst / "values.bin", dtype=np.float16, mode="w+", shape=(src.slots, src.vdim))
    step = max(1, (1 << 26) // src.vdim)
    for s in range(0, src.slots, step):
        e = min(src.slots, s + step)
        out[s:e] = np.asarray(src.v[s:e], dtype=np.float16)
    out.flush()
    (dst / "meta.json").write_text(json.dumps({"slots": src.slots, "vdim": src.vdim, "dtype": "float16"}))
    return ValueStore(src.slots, src.vdim, dst, dtype="float16", readonly=True)
