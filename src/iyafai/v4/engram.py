"""Engram-style conditional memory (DeepSeek, arXiv 2601.07372): hashed suffix n-gram embeddings, gated by the hidden
state, short causal conv, added to the residual stream of an early block.

Addresses depend only on the token ids, so at inference the rows can be prefetched from RAM / SSD before the forward
pass (the reason it suits K6). Contents are learned by gradient (unlike retrieval of raw text).

  e_t   = concat over orders n and hash heads k of  E[hash_{n,k}(x_{t-n+1..t})]
  a_t   = sigmoid( <RMSNorm(h_t), RMSNorm(W_k e_t)> / sqrt(d) )
  v_t   = a_t * W_v e_t                                  (W_v zero-init: a fresh layer is an exact no-op)
  y_t   = v_t + SiLU(CausalDepthwiseConv(RMSNorm(v)))_t
  h_t  <- h_t + y_t
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import RMSNorm

_MULT = [0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1, 0xD3A2646C, 0xFD7046C5, 0xB55A4F09]


class _Gather(torch.autograd.Function):
    """Row gather whose backward is an atomic index_add_ (nn.Embedding's backward sorts the indices with rocprim,
    which deadlocks when several processes share the MI300X; CLAUDE.md gotcha, froze all runs 2026-12-16)."""

    @staticmethod
    def forward(ctx, w, idx):
        ctx.save_for_backward(idx)
        ctx.n = w.shape[0]
        return w[idx]

    @staticmethod
    def backward(ctx, g):
        idx, = ctx.saved_tensors
        gw = torch.zeros(ctx.n, g.shape[-1], device=g.device, dtype=torch.float32)
        gw.index_add_(0, idx.reshape(-1), g.reshape(-1, g.shape[-1]).float())
        return gw, None


class _SparseGather(torch.autograd.Function):
    """Gather from a non-parameter table; backward only records (rows, grads) on the module for a row-wise update
    after the optimizer step (sparse: cost ~ touched rows, not the whole table; no sort -> no rocprim deadlock)."""

    @staticmethod
    def forward(ctx, dummy, table, idx, mod_id):
        ctx.save_for_backward(idx)
        ctx.mod_id = mod_id
        return table[idx]

    @staticmethod
    def backward(ctx, g):
        idx, = ctx.saved_tensors
        _MODS[ctx.mod_id].pending.append((idx.reshape(-1), g.reshape(-1, g.shape[-1]).float()))
        return torch.zeros(0, device=g.device), None, None, None


_MODS = {}


class Engram(nn.Module):
    def __init__(self, d: int, orders=(2, 3), heads: int = 4, rows: int = 1 << 19, de: int = 64, kernel: int = 4,
                 sparse: bool = False):
        super().__init__()
        self.orders, self.heads, self.rows, self.de = tuple(orders), heads, rows, de
        n_tab = len(self.orders) * heads
        self.sparse = sparse
        if sparse:                                           # table outside the optimizer: row-wise AdaGrad (sparse_step)
            self.register_buffer("table", torch.randn(n_tab * rows, de) * 0.02)
            self.register_buffer("acc", torch.zeros(n_tab * rows))
            self.dummy = nn.Parameter(torch.zeros(0))
            self.pending = []
            self.mod_id = id(self)
            _MODS[self.mod_id] = self
        else:
            self.emb = nn.Embedding(n_tab * rows, de)        # "emb" in the name: AdamW, no weight decay (optim.Combo)
            nn.init.normal_(self.emb.weight, std=0.02)
        dm = n_tab * de
        self.wk = nn.Linear(dm, d, bias=False)
        self.wv = nn.Linear(dm, d, bias=False)
        nn.init.zeros_(self.wv.weight)
        self.nh, self.nk, self.nv = RMSNorm(d), RMSNorm(d), RMSNorm(d)
        self.conv = nn.Conv1d(d, d, kernel, groups=d, bias=False)
        self.kernel = kernel
        self.register_buffer("off", torch.arange(n_tab, dtype=torch.long) * rows, persistent=False)

    def index(self, x):
        """x (B,T) ids -> (B,T,n_tab) row ids."""
        x = x.long() + 1                                      # 0 (pad / before start) stays distinct from id 0
        idx = []
        j = 0
        for n in self.orders:
            prev = [F.pad(x, (i, 0))[:, :x.shape[1]] for i in range(n)]     # x_{t-i}, zero-padded at the start
            for k in range(self.heads):
                h = torch.zeros_like(x)
                for i, p in enumerate(prev):
                    h = (h ^ (p * _MULT[(k + 3 * i) % 8])) * 0x01000193 % (1 << 61)
                idx.append(h % self.rows)
                j += 1
        return torch.stack(idx, -1) + self.off

    opt = "adagrad"           # "rmsprop": acc is a moving average (no 1/sqrt(t) decay of the step)

    @torch.no_grad()
    def sparse_step(self, lr: float, eps: float = 1e-8, beta: float = 0.99):
        """Row-wise AdaGrad / RMSprop on the rows touched since the last call (atomic adds, duplicates approximate).
        AdaGrad kept only ~20% of the dense AdamW gain (ab_engs 2.958 vs ab_eng 2.925 vs none 2.967): its step decays."""
        for idx, g in self.pending:
            g2 = g.square().mean(-1)
            if self.opt == "rmsprop":
                cur = self.acc[idx]
                self.acc.index_add_(0, idx, (1 - beta) * (g2 - cur))
                den = torch.maximum(self.acc[idx], g2 * (1 - beta)).sqrt() + eps
            else:
                self.acc.index_add_(0, idx, g2)
                den = self.acc[idx].sqrt() + eps
            self.table.index_add_(0, idx, g * (-lr / den).unsqueeze(-1))
        self.pending.clear()

    @torch.compiler.disable
    def _lookup(self, x):
        idx = self.index(x)
        if self.sparse:
            return _SparseGather.apply(self.dummy, self.table, idx, self.mod_id)
        return _Gather.apply(self.emb.weight, idx)

    def forward(self, h, x):
        e = self._lookup(x).flatten(-2).to(h.dtype)          # (B,T,n_tab*de)
        k = self.nk(self.wk(e))
        a = torch.sigmoid((self.nh(h) * k).sum(-1, keepdim=True) / h.shape[-1] ** 0.5)
        v = a * self.wv(e)
        c = F.pad(self.nv(v).transpose(1, 2), (self.kernel - 1, 0))
        y = v + F.silu(self.conv(c).transpose(1, 2))
        return h + y
