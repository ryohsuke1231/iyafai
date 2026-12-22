"""Latent Think Slots (ThinkSlots): a per-token internal workspace that is iterated before predicting the next token.

For each hidden state h_t (in parallel across positions):
  - initialise S slots of dimension ds = d/2 from h_t (learned projection) + learned slot embeddings
  - repeat `steps` times a shared block: slot self-attention + residual, then FiLM-conditioned MLP (condition = h_t)
  - read from the slots by cross-attention from h_t, add gate * o(read) to h_t

The same weights are applied at every iteration (recurrent depth). Training uses cfg.think_steps; at inference the
number of iterations can be changed (core.think_steps_override) to test latent-think depth scaling. No token-state
is needed, so incremental decoding is unchanged.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from .layers import RMSNorm


class ThinkSlots(nn.Module):
    def __init__(self, d: int, slots: int = 6, steps: int = 2, slot_dim: int | None = None, hid: int | None = None):
        super().__init__()
        ds = slot_dim or max(64, d // 2)
        self.d, self.ds, self.S, self.steps = d, ds, slots, steps
        self.norm = RMSNorm(d)
        self.h_to_slots = nn.Linear(d, slots * ds)
        self.slot_emb = nn.Parameter(torch.randn(slots, ds) * 0.02)
        self.film = nn.Linear(d, 2 * ds)
        self.n1, self.n2 = RMSNorm(ds), RMSNorm(ds)
        self.qkv = nn.Linear(ds, 3 * ds)
        self.o = nn.Linear(ds, ds)
        self.mlp = nn.Sequential(nn.Linear(ds, 2 * ds), nn.SiLU(), nn.Linear(2 * ds, ds))
        self.rq = nn.Linear(d, ds)
        self.rk = nn.Linear(ds, ds)
        self.rv = nn.Linear(ds, ds)
        self.ro = nn.Linear(ds, d)
        self.gate = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor, steps: int | None = None, **kw):
        B, T, D = x.shape
        S, ds = self.S, self.ds
        nsteps = self.steps if steps is None else steps
        h = self.norm(x)
        slots = self.h_to_slots(h).view(B, T, S, ds) + self.slot_emb.to(h.dtype)[None, None]
        gamma, beta = self.film(h).view(B, T, 2, ds).unbind(2)       # [B,T,ds]
        for _ in range(nsteps):
            u = self.n1(slots)
            q, k, v = self.qkv(u).view(B, T, S, 3, ds).unbind(3)      # [B,T,S,ds]
            sc = (q @ k.transpose(-2, -1)) * (ds ** -0.5)
            att = torch.softmax(sc, -1)
            slots = slots + self.o(att @ v)
            z = self.n2(slots) * (1 + gamma[:, :, None, :]) + beta[:, :, None, :]
            slots = slots + self.mlp(z)
        q = self.rq(h)[:, :, None, :]                                  # [B,T,1,ds]
        kk = self.rk(slots)
        vv = self.rv(slots)
        att = torch.softmax((q @ kk.transpose(-2, -1)) * (ds ** -0.5), -1)   # [B,T,1,S]
        read = (att @ vv)[:, :, 0, :]                                  # [B,T,ds]
        return x + self.gate * self.ro(read)
