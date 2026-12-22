"""Working-memory slots (WMS): a neural notepad with a small fixed number of addressable, erasable slots,
updated online across the token sequence and read causally.

Each token h_t:
  read  r_t = sum_s att(h_t)_s * slots_{t-1}[s]                  (read before write; att = softmax(q(h_t) . slot_keys))
  write u_t = softmax(kw(h_t) . slot_keys) * sigmoid(gate(h_t))  (per-slot overwrite amount)
  slots_t  = slots_{t-1} * (1 - u_t) + u_t * prop(h_t)           (erase/addressed write)
  out_t    = h_t + gate_out * o(r_t)

The recurrence is linear in the slots once h_t is fixed (u_t depends on h_t only), so training uses a
chunked log-space parallel scan over T (O(T * chunk) per slot) and incremental decoding carries the slot state.
This is the parallel-scan-friendly form of the X-NOTEPAD-DIALOGUE3 architecture (which solved multi-turn
fact tracking with 100% length generalisation in the synthetic benchmark).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from .layers import RMSNorm


class SlotMemory(nn.Module):
    def __init__(self, d: int, slots: int = 16, hid: int | None = None, chunk: int = 16):
        super().__init__()
        hid = hid or 2 * d
        self.d = d
        self.S = slots
        self.chunk = chunk
        self.norm = RMSNorm(d)
        self.slot_keys = nn.Parameter(torch.randn(slots, d) * 0.1)
        self.q = nn.Linear(d, d)
        self.kw = nn.Linear(d, d)
        self.prop = nn.Sequential(nn.Linear(d, hid), nn.SiLU(), nn.Linear(hid, d))
        self.wgate = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        self.o = nn.Linear(d, d, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.1))

    def _prep(self, h):
        hn = self.norm(h)
        B, T, D = hn.shape
        sk = self.slot_keys.to(hn.dtype)
        att = torch.softmax((self.q(hn) @ sk.t()) * (D ** -0.5), -1)      # [B,T,S]
        watt = torch.softmax((self.kw(hn) @ sk.t()) * (D ** -0.5), -1)    # [B,T,S]
        ug = torch.sigmoid(self.wgate(hn))                                 # [B,T,1]
        u = watt * ug
        prop = self.prop(hn)                                               # [B,T,D]
        return att, u, prop

    def forward(self, x: torch.Tensor, state=None, return_state: bool = False, valid: torch.Tensor | None = None):
        """x: [B,T,D]. return_state (x_out, {"slots": c}); state=None fresh, state given incremental."""
        B, T, D = x.shape
        S = self.S

        if state is not None:
            # incremental path (T=1 decode; T>1 loops); internal math in float32 for stability
            c = state["slots"]
            ys = []
            for t in range(T):
                xt = x[:, t:t + 1]
                att, u, prop = self._prep(xt)
                att = att.float(); u = u.float(); prop = prop.float()
                if valid is not None:
                    u = u * valid[:, t:t + 1, None].float()
                att1 = att[:, 0]                                        # [B,S]
                read = (att1[..., None] * c).sum(1)                     # [B,D]
                out_t = self.o(read.to(x.dtype))
                ys.append(xt[:, 0] + self.gate * out_t)
                u1 = u[:, 0]
                c = c * (1 - u1[..., None]) + u1[..., None] * prop[:, 0, None, :]
            y = torch.stack(ys, 1)
            if return_state:
                return y, {"slots": c}
            return y

        att, u, prop = self._prep(x)
        att = att.float(); u = u.float(); prop = prop.float()
        if valid is not None:
            u = u * valid[:, :, None].float()
        # pad T to a multiple of chunk (padding with a=1, u=0, prop=0)
        Lc = self.chunk
        pad = (Lc - (T % Lc)) % Lc
        if pad:
            u = torch.cat([u, torch.zeros(B, pad, S, dtype=u.dtype, device=u.device)], 1)
            prop = torch.cat([prop, torch.zeros(B, pad, D, dtype=prop.dtype, device=prop.device)], 1)
            att = torch.cat([att, torch.zeros(B, pad, S, dtype=att.dtype, device=att.device)], 1)
        Tp = T + pad
        log_a = torch.log((1.0 - u).clamp_min(1e-6))                   # <=0, [B,Tp,S]
        c = torch.zeros(B, S, D, dtype=torch.float32, device=x.device)
        reads = []
        for st in range(0, Tp, Lc):
            en = st + Lc
            uc = u[:, st:en]                                           # [B,L,S]
            pc = prop[:, st:en]                                        # [B,L,D]
            la = log_a[:, st:en]
            lp = torch.cumsum(la, 1)                                   # inclusive [B,L,S]
            lp_excl = lp - la                                          # exclusive [B,L,S]
            # W[t,j,s] = exp(lp_excl[t,s] - lp[j,s]) for j<t else 0
            diff = lp_excl[:, :, None, :] - lp[:, None, :, :]          # [B,Lt,Lj,S]
            mask = torch.ones(Lc, Lc, dtype=torch.bool, device=x.device).tril(-1)   # j < t
            diff = diff.masked_fill(~mask[None, :, :, None], float("-inf"))
            W = torch.exp(diff)
            M = W * uc[:, None, :, :]                                  # [B,Lt,Lj,S]
            c_excl = torch.exp(lp_excl)[:, :, :, None] * c[:, None, :, :] + torch.einsum("btjs,bjd->btsd", M, pc)
            # read at each token t uses c_{t-1} (exclusive)
            ac = att[:, st:en]                                         # [B,L,S]
            rc = (ac[..., None] * c_excl).sum(2)                       # [B,L,D]
            reads.append(rc)
            # carry = c_{L-1}
            c = (1.0 - uc[:, -1])[..., None] * c_excl[:, -1] + uc[:, -1][..., None] * pc[:, -1, None, :]
        read = torch.cat(reads, 1)[:, :T]
        y = x + self.gate * self.o(read.to(x.dtype))
        if return_state:
            return y, {"slots": c}
        return y
