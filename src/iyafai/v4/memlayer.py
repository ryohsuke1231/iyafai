"""Large product-key memory layer for iyafai v4 ("knowledge in tables, reasoning in the core").

Memory+ style (Lample et al. 2019 PKM; Berges et al. 2024 "Memory Layers at Scale"):
  q = norm(Wq x) split into H heads, each head into two halves q1, q2;
  product keys: s1 = q1 K1^T, s2 = q2 K2^T (n keys each) -> top-k of each -> k*k candidate pairs -> top-k;
  row index = i1 * n + i2 (N = n^2 rows); out = sum_heads sum_k softmax(s) V[row];  y = Wo(out * silu(Wg x)).
One value table V (N, dv) is shared by every memory layer of the model (as in Berges et al.).

The table is NOT an nn.Parameter (tens of GB; dense grads / Adam states impossible). Training:
  forward  : embedding_bag (no (tokens, H*k, dv) tensor is materialised),
  backward : grad of the weights via a chunked gather; the value-gradient is only *recorded* (rows, weights,
             output grad: a few hundred MB per step),
  table.step(lr): applied after the optimizer step, chunk by chunk: rows are de-duplicated inside a chunk,
             summed, and updated with row-wise AdaGrad (one fp32 accumulator per row). Values are bf16 with stochastic
             rounding (a plain bf16 add would drop small updates).
The table is saved as a raw file (values.bf16 + acc.f32) so it can later be served from SSD (mmap) unchanged.
Wo is zero-initialised: adding memory to a trained checkpoint is a no-op at first.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _row_update_kernel(V, ACC, HITS, rows_u, seg, order, W, G, lr, eps, seed, K, DV,
                           BD: tl.constexpr):
        """One program per touched row: sum w*g over its entries (sorted), row-wise AdaGrad, stochastic bf16 write."""
        pid = tl.program_id(0)
        row = tl.load(rows_u + pid).to(tl.int64)
        s0 = tl.load(seg + pid)
        s1 = tl.load(seg + pid + 1)
        d = tl.arange(0, BD)
        dm = d < DV
        acc = tl.zeros([BD], dtype=tl.float32)
        for e in range(s0, s1):
            ent = tl.load(order + e).to(tl.int64)
            tok = ent // K
            wt = tl.load(W + ent)
            gv = tl.load(G + tok * DV + d, mask=dm, other=0.0).to(tl.float32)
            acc += wt * gv
        n2 = tl.sum(acc * acc, 0) / DV
        a = tl.load(ACC + row) + n2
        tl.store(ACC + row, a)
        tl.store(HITS + row, tl.load(HITS + row) + 1)
        v = tl.load(V + row * DV + d, mask=dm, other=0.0).to(tl.float32)
        v = v - lr * acc / (tl.sqrt(a) + eps)
        r = tl.randint(seed, row * DV + d).to(tl.uint32)
        bits = v.to(tl.uint32, bitcast=True) + (r & 0xFFFF)
        bits = bits & 0xFFFF0000
        v = bits.to(tl.float32, bitcast=True)
        tl.store(V + row * DV + d, v.to(tl.bfloat16), mask=dm)
    # ---- sort-free grouping of entries by row (no rocprim sort / unique / cumsum: their decoupled look-back
    # spin-waits deadlocked when several processes shared the MI300X, 2026-12-16): atomic counts, a 3-kernel
    # exclusive scan without inter-block waits, atomic slot fill, then one program per row (empty rows exit).
    @triton.jit
    def _count_kernel(flat, CNT, E, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < E
        r = tl.load(flat + i, mask=m, other=0)
        tl.atomic_add(CNT + r, 1, mask=m)

    @triton.jit
    def _blocksum_kernel(CNT, BS, N, BLOCK: tl.constexpr):
        b = tl.program_id(0)
        i = b * BLOCK + tl.arange(0, BLOCK)
        tl.store(BS + b, tl.sum(tl.load(CNT + i, mask=i < N, other=0), 0))

    @triton.jit
    def _scan_small_kernel(BS, NB, BB: tl.constexpr):
        i = tl.arange(0, BB)
        x = tl.load(BS + i, mask=i < NB, other=0)
        tl.store(BS + i, tl.cumsum(x, 0) - x, mask=i < NB)          # exclusive

    @triton.jit
    def _scan_block_kernel(CNT, BS, OFF, N, BLOCK: tl.constexpr):
        b = tl.program_id(0)
        i = b * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(CNT + i, mask=i < N, other=0)
        tl.store(OFF + i, tl.cumsum(x, 0) - x + tl.load(BS + b), mask=i < N)

    @triton.jit
    def _fill_kernel(flat, OFF, CUR, ORDER, E, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < E
        r = tl.load(flat + i, mask=m, other=0)
        pos = tl.atomic_add(CUR + r, 1, mask=m)
        tl.store(ORDER + tl.load(OFF + r, mask=m, other=0) + pos, i, mask=m)

    @triton.jit
    def _row_update_all_kernel(V, ACC, HITS, CNT, OFF, order, W, G, lr, eps, seed, K, DV, N, RP: tl.constexpr,
                               BD: tl.constexpr):
        """RP rows per program (a grid of N programs x 256 threads exceeded HIP's launch limit); empty rows skip."""
        d = tl.arange(0, BD)
        dm = d < DV
        for q in range(0, RP):
            row = tl.program_id(0).to(tl.int64) * RP + q
            n = tl.load(CNT + row, mask=row < N, other=0)
            if n > 0:
                s0 = tl.load(OFF + row)
                acc = tl.zeros([BD], dtype=tl.float32)
                for e in range(s0, s0 + n):
                    ent = tl.load(order + e).to(tl.int64)
                    tok = ent // K
                    acc += tl.load(W + ent) * tl.load(G + tok * DV + d, mask=dm, other=0.0).to(tl.float32)
                n2 = tl.sum(acc * acc, 0) / DV
                a = tl.load(ACC + row) + n2
                tl.store(ACC + row, a)
                tl.store(HITS + row, tl.load(HITS + row) + 1)
                v = tl.load(V + row * DV + d, mask=dm, other=0.0).to(tl.float32)
                v = v - lr * acc / (tl.sqrt(a) + eps)
                rr = tl.randint(seed, row * DV + d).to(tl.uint32)
                bits = (v.to(tl.uint32, bitcast=True) + (rr & 0xFFFF)) & 0xFFFF0000
                tl.store(V + row * DV + d, bits.to(tl.float32, bitcast=True).to(tl.bfloat16), mask=dm)

    @triton.jit
    def _bag_fwd_kernel(V, rows, W, OUT, K, DV, BD: tl.constexpr):
        """out[m] = sum_j W[m,j] V[rows[m,j]] (one program per token)."""
        m = tl.program_id(0).to(tl.int64)
        d = tl.arange(0, BD)
        dm = d < DV
        acc = tl.zeros([BD], dtype=tl.float32)
        for j in range(0, K):
            r = tl.load(rows + m * K + j).to(tl.int64)
            wt = tl.load(W + m * K + j)
            acc += wt * tl.load(V + r * DV + d, mask=dm, other=0.0).to(tl.float32)
        tl.store(OUT + m * DV + d, acc.to(tl.bfloat16), mask=dm)

    @triton.jit
    def _bag_bwd_kernel(V, rows, G, DW, K, DV, BD: tl.constexpr):
        """dW[m,j] = <V[rows[m,j]], g[m]>."""
        m = tl.program_id(0).to(tl.int64)
        d = tl.arange(0, BD)
        dm = d < DV
        gv = tl.load(G + m * DV + d, mask=dm, other=0.0).to(tl.float32)
        for j in range(0, K):
            r = tl.load(rows + m * K + j).to(tl.int64)
            v = tl.load(V + r * DV + d, mask=dm, other=0.0).to(tl.float32)
            tl.store(DW + m * K + j, tl.sum(v * gv, 0))
except Exception:                                      # pragma: no cover
    _row_update_kernel = _bag_fwd_kernel = _bag_bwd_kernel = None


def _sr_bf16(x: torch.Tensor) -> torch.Tensor:
    """fp32 -> bf16 with stochastic rounding (unbiased)."""
    b = x.contiguous().view(torch.int32)
    b = (b + torch.randint_like(b, 0, 1 << 16)) & -65536
    return b.view(torch.float32).to(torch.bfloat16)


class MemTable:
    """Shared value table V (N, dv) bf16 + row-wise AdaGrad accumulator (N,) fp32, on one device."""

    def __init__(self, n_keys: int, dv: int, device="cuda", std: float | None = None, seed: int = 0):
        self.n_keys, self.N, self.dv = n_keys, n_keys * n_keys, dv
        self.device = device
        std = dv ** -0.5 if std is None else std
        g = torch.Generator(device=device).manual_seed(seed)
        self.V = torch.empty(self.N, dv, dtype=torch.bfloat16, device=device)
        for i in range(0, self.N, 1 << 20):                   # fill in pieces (no fp32 copy of the whole table)
            j = min(self.N, i + (1 << 20))
            self.V[i:j] = (torch.randn(j - i, dv, generator=g, device=device) * std).to(torch.bfloat16)
        self.acc = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.pending: list = []                               # (rows (M,K) int64, w (M,K) fp32, g (M,dv)) per backward
        self.lr, self.eps = 1e-2, 1e-8
        self.hits = torch.zeros(self.N, dtype=torch.int32, device=device)   # usage statistics (rows read in training)

    def bytes(self):
        return self.V.numel() * 2 + self.acc.numel() * 4

    @torch.no_grad()
    def step(self, lr: float | None = None):
        lr = self.lr if lr is None else lr
        for rows, w, g in self.pending:
            if _row_update_kernel is not None and rows.is_cuda:
                self._step_triton(rows, w, g, lr)
            else:
                self._step_torch(rows, w, g, lr)
        self.pending.clear()

    def _step_triton(self, rows, w, g, lr):
        M, K = rows.shape
        flat = rows.reshape(-1).contiguous()
        E, N, dev = flat.numel(), self.N, flat.device
        BL = 4096
        cnt = torch.zeros(N, dtype=torch.int32, device=dev)
        _count_kernel[(triton.cdiv(E, BL),)](flat, cnt, E, BLOCK=BL)
        nb = triton.cdiv(N, BL)
        bs = torch.empty(nb, dtype=torch.int32, device=dev)
        _blocksum_kernel[(nb,)](cnt, bs, N, BLOCK=BL)
        _scan_small_kernel[(1,)](bs, nb, BB=triton.next_power_of_2(nb))
        off = torch.empty(N, dtype=torch.int32, device=dev)
        _scan_block_kernel[(nb,)](cnt, bs, off, N, BLOCK=BL)
        cur = torch.zeros(N, dtype=torch.int32, device=dev)
        order = torch.empty(E, dtype=torch.int32, device=dev)
        _fill_kernel[(triton.cdiv(E, BL),)](flat, off, cur, order, E, BLOCK=BL)
        seed = int(torch.randint(0, 2 ** 31 - 1, (1,)).item())
        RP = 16
        _row_update_all_kernel[(triton.cdiv(N, RP),)](self.V, self.acc, self.hits, cnt, off, order,
                                                      w.reshape(-1).contiguous(), g.contiguous(), float(lr),
                                                      float(self.eps), seed, K, self.dv, N, RP=RP,
                                                      BD=triton.next_power_of_2(self.dv))

    def _step_torch(self, rows, w, g, lr):
        M, K = rows.shape
        c = max(1, (1 << 26) // (K * self.dv))               # ~256 MB of fp32 contributions per chunk
        for i in range(0, M, c):
            r = rows[i:i + c].reshape(-1)
            contrib = (w[i:i + c, :, None] * g[i:i + c, None, :].float()).reshape(-1, self.dv)   # (c*K, dv)
            u, inv = torch.unique(r, return_inverse=True)
            G = torch.zeros(u.shape[0], self.dv, dtype=torch.float32, device=r.device).index_add_(0, inv, contrib)
            a = self.acc[u] + G.pow(2).mean(1)
            self.acc[u] = a
            newv = self.V[u].float() - lr * G / (a.sqrt()[:, None] + self.eps)
            self.V[u] = _sr_bf16(newv)
            self.hits.index_add_(0, u, torch.ones_like(u, dtype=torch.int32))

    def stats(self):
        h = self.hits
        return {"rows_used": round(float((h > 0).float().mean()), 4), "max_hits": int(h.max())}

    # ---- persistence: raw files, mmap-able (SSD serving later)
    @torch.no_grad()
    def save(self, d: str):
        os.makedirs(d, exist_ok=True)
        for name, t, dt in (("values.bf16", self.V, np.uint16), ("acc.f32", self.acc, np.float32)):
            p = os.path.join(d, name)
            mm = np.lib.format.open_memmap(p + ".tmp.npy", mode="w+", dtype=dt, shape=tuple(t.shape))
            step = 1 << 22
            for i in range(0, t.shape[0], step):
                x = t[i:i + step]
                mm[i:i + step] = (x.view(torch.int16) if x.dtype == torch.bfloat16 else x).cpu().numpy().view(dt)
            mm.flush()
            del mm
            os.replace(p + ".tmp.npy", p + ".npy")
        with open(os.path.join(d, "meta.txt"), "w") as f:
            f.write(f"n_keys={self.n_keys} dv={self.dv}\n")

    @torch.no_grad()
    def load(self, d: str):
        V = np.load(os.path.join(d, "values.bf16.npy"), mmap_mode="r")
        A = np.load(os.path.join(d, "acc.f32.npy"), mmap_mode="r")
        assert V.shape == tuple(self.V.shape), (V.shape, self.V.shape)
        step = 1 << 22
        for i in range(0, V.shape[0], step):
            self.V[i:i + step] = torch.from_numpy(np.ascontiguousarray(V[i:i + step]).view(np.int16)).to(
                self.device).view(torch.bfloat16)
            self.acc[i:i + step] = torch.from_numpy(np.ascontiguousarray(A[i:i + step])).to(self.device)


class _Gather(torch.autograd.Function):
    """out[m] = sum_j w[m,j] V[rows[m,j]]; backward returns dw and records the value gradient in the table."""

    @staticmethod
    def forward(ctx, w, rows, table_id):
        tab = _TABLES[table_id]
        ctx.save_for_backward(w, rows)
        ctx.tid = table_id
        M, K = rows.shape
        if _bag_fwd_kernel is not None and rows.is_cuda:
            out = torch.empty(M, tab.dv, dtype=torch.bfloat16, device=rows.device)
            _bag_fwd_kernel[(M,)](tab.V, rows.contiguous(), w.float().contiguous(), out, K, tab.dv,
                                  BD=triton.next_power_of_2(tab.dv))
            return out
        return F.embedding_bag(rows, tab.V, per_sample_weights=w.to(tab.V.dtype), mode="sum")

    @staticmethod
    def backward(ctx, g):
        w, rows = ctx.saved_tensors
        tab = _TABLES[ctx.tid]
        g = g.contiguous()
        M, K = rows.shape
        dw = torch.empty_like(w, dtype=torch.float32)
        if _bag_bwd_kernel is not None and rows.is_cuda:
            _bag_bwd_kernel[(M,)](tab.V, rows.contiguous(), g.to(torch.bfloat16).contiguous(), dw, K, tab.dv,
                                  BD=triton.next_power_of_2(tab.dv))
            tab.pending.append((rows, w.detach().float(), g.to(torch.bfloat16)))
            return dw.to(w.dtype), None, None
        c = max(1, (1 << 24) // (K * tab.dv))                # ~16M gathered elements per chunk
        for i in range(0, M, c):
            Vg = tab.V[rows[i:i + c]]                         # (c,K,dv) bf16
            dw[i:i + c] = torch.einsum("ckd,cd->ck", Vg.float(), g[i:i + c].float())
        tab.pending.append((rows, w.detach().float(), g.to(torch.bfloat16)))
        return dw.to(w.dtype), None, None


_TABLES: dict[int, MemTable] = {}


def register_table(tab: MemTable) -> int:
    tid = len(_TABLES)
    _TABLES[tid] = tab
    return tid


@torch.compiler.disable
def gather(w, rows, tid):
    return _Gather.apply(w, rows, tid)


class MemLayer(nn.Module):
    """Product-key lookup into a shared MemTable. Parameters here are small (query/gate/out projections, keys)."""

    def __init__(self, d: int, n_keys: int, dv: int, heads: int = 4, k: int = 32, dk: int = 256):
        super().__init__()
        self.h, self.k, self.dk, self.n = heads, k, dk, n_keys
        self.q = nn.Linear(d, heads * dk, bias=False)
        self.qn = nn.LayerNorm(dk // 2, elementwise_affine=False)
        self.keys = nn.Parameter(torch.randn(heads, 2, n_keys, dk // 2) * (dk // 2) ** -0.5)
        self.g = nn.Linear(d, dv, bias=False)
        self.o = nn.Linear(dv, d, bias=False)
        nn.init.zeros_(self.o.weight)
        self.tid = None                                       # set by attach()

    def attach(self, tid: int):
        self.tid = tid

    def lookup(self, x):
        """x: (M, d) -> rows (M, H*k) int64, weights (M, H*k) (softmax per head)."""
        M = x.shape[0]
        H, k, n = self.h, self.k, self.n
        q = self.q(x).view(M, H, 2, self.dk // 2)
        q = self.qn(q.float())
        s = torch.einsum("mhcd,hcnd->mhcn", q, self.keys.float())          # (M,H,2,n)
        s1, i1 = s[:, :, 0].topk(k, -1)
        s2, i2 = s[:, :, 1].topk(k, -1)
        cand = (s1[..., :, None] + s2[..., None, :]).flatten(-2)           # (M,H,k*k)
        sc, j = cand.topk(k, -1)
        rows = i1.gather(-1, j // k) * n + i2.gather(-1, j % k)            # (M,H,k)
        w = F.softmax(sc, -1)
        return rows.reshape(M, H * k), w.reshape(M, H * k)

    def forward(self, x):
        B, T, D = x.shape
        xf = x.reshape(B * T, D)
        rows, w = self.lookup(xf)
        out = gather(w, rows, self.tid)                                    # (M, dv) bf16
        y = self.o((out.to(x.dtype) * F.silu(self.g(xf))))
        return y.view(B, T, D)
