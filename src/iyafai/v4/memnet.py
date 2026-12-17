"""A2 memory-making net (Doc-to-LoRA / SHINE style): reads a document once (the core's hidden states) and emits
per-sample low-rank deltas (A, B) for chosen linear layers of the core. Several memories are merged by
concatenating their ranks (= summing the deltas), each scaled by its own strength.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import RMSNorm


class XBlock(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.n1, self.n2, self.n3 = RMSNorm(d), RMSNorm(d), RMSNorm(d)
        self.xa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, z, H, kpm):
        a = self.n1(z)
        z = z + self.xa(a, H, H, key_padding_mask=kpm, need_weights=False)[0]
        a = self.n2(z)
        z = z + self.sa(a, a, a, need_weights=False)[0]
        return z + self.ff(self.n3(z))


class MemNet(nn.Module):
    """targets: {module_name: (d_in, d_out)}; rank r per target."""

    def __init__(self, d: int, targets: dict, rank: int = 8, layers: int = 2, heads: int = 4):
        super().__init__()
        self.targets, self.rank = targets, rank
        self.names = list(targets)
        n = len(self.names) * rank
        self.lat = nn.Parameter(torch.randn(n, d) * 0.02)
        self.tid = nn.Parameter(torch.randn(len(self.names), 1, d) * 0.02)
        self.inp = RMSNorm(d)
        self.blocks = nn.ModuleList(XBlock(d, heads) for _ in range(layers))
        self.out = RMSNorm(d)
        self.hA = nn.ModuleList(nn.Linear(d, targets[t][0]) for t in self.names)
        self.hB = nn.ModuleList(nn.Linear(d, targets[t][1]) for t in self.names)
        for h in self.hB:                       # start as a no-op delta
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)
        self.strength = nn.Linear(d, 1)

    def forward(self, H, valid):
        """H: (B,T,d) document hidden states, valid: (B,T) bool. Returns memory = {name: (A (B,r,in), Bm (B,out,r))}
        and per-memory strength (B,)."""
        B = H.shape[0]
        z = (self.lat.view(len(self.names), self.rank, -1) + self.tid).reshape(1, -1, H.shape[-1]).expand(B, -1, -1)
        Hn = self.inp(H)
        for blk in self.blocks:
            z = blk(z, Hn, ~valid)
        z = self.out(z).view(B, len(self.names), self.rank, -1)
        mem = {}
        for i, n in enumerate(self.names):
            A = self.hA[i](z[:, i]) * self.targets[n][0] ** -0.5        # (B,r,in)
            Bm = self.hB[i](z[:, i]).transpose(1, 2)                     # (B,out,r)
            mem[n] = (A, Bm)
        s = torch.sigmoid(self.strength(z.mean((1, 2)))).squeeze(-1) * 2  # (B,)
        return mem, s


def merge_mems(mems: list[tuple[dict, torch.Tensor]]) -> dict:
    """Concatenate ranks of several memories (each (mem, strength)); strength scales B."""
    out = {}
    for n in mems[0][0]:
        As = torch.cat([m[n][0] for m, _ in mems], 1)
        Bs = torch.cat([m[n][1] * s[:, None, None] for m, s in mems], 2)
        out[n] = (As, Bs)
    return out


def mem_bytes(mem: dict, bytes_per=2) -> int:
    return sum((A.shape[1] * (A.shape[2] + Bm.shape[1])) for A, Bm in mem.values()) * bytes_per


class Gate(nn.Module):
    """A8 thalamic gate: scores each retrieved memory against the current context (question) and passes it with a
    weight in (0,1) (independent sigmoids: several memories may be relevant, irrelevant ones are suppressed)."""

    def __init__(self, d: int, dg: int = 128):
        super().__init__()
        self.q, self.k = nn.Linear(d, dg), nn.Linear(d, dg)
        self.b = nn.Parameter(torch.zeros(1))
        self.dg = dg

    def forward(self, hq, hm):
        """hq: (B,d) context summary, hm: (B,k,d) memory keys -> logits (B,k)."""
        return torch.einsum("bd,bkd->bk", self.q(hq), self.k(hm)) / self.dg ** 0.5 + self.b


class MemStateNet(nn.Module):
    """Memory net that writes fast-weight states directly (learned, fixed-size, low-rank snapshot): for every
    DeltaNet layer key and head it emits rank-r factors, S = sum_r u_r v_r^T. The core already knows how to read such
    states (state snapshots work zero-shot), so this only has to learn to *compress* a document into them."""

    def __init__(self, d: int, keys: list, heads: int, dk: int, rank: int = 4, layers: int = 2, xheads: int = 4):
        super().__init__()
        self.keys, self.h, self.dk, self.r = list(keys), heads, dk, rank
        n = len(self.keys) * heads * rank
        self.lat = nn.Parameter(torch.randn(n, d) * 0.02)
        self.inp = RMSNorm(d)
        self.blocks = nn.ModuleList(XBlock(d, xheads) for _ in range(layers))
        self.out = RMSNorm(d)
        self.u = nn.Linear(d, dk)
        self.v = nn.Linear(d, dk)

    def forward(self, H, valid):
        B = H.shape[0]
        z = self.lat[None].expand(B, -1, -1)
        Hn = self.inp(H)
        for blk in self.blocks:
            z = blk(z, Hn, ~valid)
        z = self.out(z).view(B, len(self.keys), self.h, self.r, -1)
        U, V = self.u(z), self.v(z)                                  # (B,L,H,r,dk)
        S = torch.einsum("blhrk,blhrv->blhkv", U, V) * self.r ** -0.5
        return {k: {"S": S[:, i].float()} for i, k in enumerate(self.keys)}

    def bytes(self, bytes_per=2):
        return len(self.keys) * self.h * self.r * 2 * self.dk * bytes_per
