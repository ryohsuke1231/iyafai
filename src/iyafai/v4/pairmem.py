"""Pair-Key Relational Attention memory (PKRA) for the v4 Core (causal language-model version).
See docs/ARCH_V8_NEW_CORE.md §13.7/13.9 and docs/ARCH_ANALYSIS_2026-12-22_OPUS55_GAP.md.

Adjacent-pair (window=1) version:
  For each adjacent token pair (i, i+1), build pair key MLP([h_i, h_{i+1}, h_i*h_{i+1}]) and pair value h_{i+2}
  (hidden of the token following the pair). A query pair ending at t attends strictly to past pairs whose
  following token is already in the prefix, and its retrieved value is added to hidden position t.

Window extension (window>=2, 2026-12-22):
  For shift s in 1..window, pair (i, i+s) has value h_{i+s+1}. Query pair ending at position t (start t-s)
  attends pair starts j <= t-s-1 (strict past, following token <= t), with separate key MLP / output / gate
  per shift. This handles non-adjacent pairs (e.g. relation slots separated by a token), as motivated by
  scripts/x_rel_pair_w.py. window=1 keeps the original parameter names and exact behavior for old checkpoints.

Incremental decoding keeps a per-layer cache so single-token feeding matches the full-sequence forward.
`return_aux=True` (window>=1, full sequence only) additionally returns the pre-gate retrieved relativistic
vectors for auxiliary supervision (e.g. predicting the next token directly from the pair readout).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from .layers import RMSNorm


class PairMemory(nn.Module):
    def __init__(self, d: int, hid: int | None = None, window: int = 1):
        super().__init__()
        hid = hid or 2 * d
        self.d = d
        self.window = max(1, int(window))
        self.norm = RMSNorm(d)
        if self.window == 1:
            # original parameter names: keep checkpoint compatibility
            self.pk = nn.Sequential(nn.Linear(3 * d, hid), nn.SiLU(), nn.Linear(hid, d))
            self.o = nn.Linear(d, d, bias=False)
            self.gate = nn.Parameter(torch.tensor(0.5))
        else:
            self.pk_s = nn.ModuleList([
                nn.Sequential(nn.Linear(3 * d, hid), nn.SiLU(), nn.Linear(hid, d))
                for _ in range(self.window)
            ])
            self.o_s = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(self.window)])
            self.gates = nn.Parameter(torch.full((self.window,), 0.5))

    def _pair_key(self, ha, hb):
        return self.pk(torch.cat([ha, hb, ha * hb], -1))

    def _pair_key_s(self, si, ha, hb):
        return self.pk_s[si](torch.cat([ha, hb, ha * hb], -1))

    def _forward_full_window1(self, x, return_aux=False):
        B, T, D = x.shape
        if T < 3:
            y = x
            aux = [{"shift": 1, "rel": x.new_zeros(B, max(0, T - 1), D)}] if return_aux else None
            hn = self.norm(x)
            pending = self._pair_key(hn[:, 0], hn[:, 1]) if T >= 2 else None
            ns = {"prev": hn[:, -1].clone(), "pending": pending,
                  "K": hn.new_zeros(B, 0, D), "V": hn.new_zeros(B, 0, D)}
            return y, aux, ns
        hn = self.norm(x)
        L = T - 1
        pkey = self._pair_key(hn[:, :-1], hn[:, 1:])  # [B,L,D]
        pval = torch.zeros_like(pkey)
        pval[:, :T - 2] = hn[:, 2:]  # pair j -> hidden of token j+2
        sc = (pkey @ pkey.transpose(1, 2)) * (D ** -0.5)  # [B,L,L]
        idx = torch.arange(L, device=x.device)
        valid_cols = idx[:, None] >= (idx[None, :] + 1)
        sc = sc.masked_fill(~valid_cols[None], -1e9)
        att = torch.softmax(sc.float(), -1).to(x.dtype) * valid_cols[None].to(x.dtype)
        rel = att @ pval  # [B,L,D]
        out = torch.zeros_like(x)
        out[:, 1:] = self.o(rel)
        y = x + self.gate * out
        ns = {"prev": hn[:, -1].clone(), "pending": pkey[:, T - 2].clone(),
              "K": pkey[:, :T - 2].clone(), "V": hn[:, 2:].clone()}
        return y, ([{"shift": 1, "rel": rel}] if return_aux else None), ns

    def _forward_full_windowN(self, x, return_aux=False):
        """window>=2 full sequence forward; returns (y, aux, state)."""
        B, T, D = x.shape
        hn = self.norm(x)
        y = x
        aux = []
        K_list, V_list, pend_list = [], [], []
        for si in range(self.window):
            s = si + 1
            out_s = x.new_zeros(B, T, D)
            if T > s:
                L = T - s
                pkey = self._pair_key_s(si, hn[:, :L], hn[:, s:])
                pval = x.new_zeros(B, L, D)
                if T >= s + 2:
                    pval[:, :T - s - 1] = hn[:, s + 1:]
                sc = (pkey @ pkey.transpose(1, 2)) * (D ** -0.5)
                idx = torch.arange(L, device=x.device)
                causal = idx[:, None] >= (idx[None, :] + 1)
                key_ok = causal[None] & (idx[None, :] <= (L - 2))
                sc = sc.masked_fill(~key_ok, -1e9)
                att = torch.softmax(sc.float(), -1).to(x.dtype) * key_ok.to(x.dtype)
                rel = att @ pval
                out_s[:, s:] = self.o_s[si](rel)
                if return_aux:
                    aux.append({"shift": s, "rel": rel})
                # full-sequence cache: pairs j=0..L-2 have known values; pending = pair start L-1
                K_list.append(pkey[:, :L - 1].clone())
                V_list.append(hn[:, s + 1:].clone())
                pend_list.append(pkey[:, L - 1].clone() if L - 1 >= 0 else None)
            else:
                if return_aux:
                    aux.append({"shift": s, "rel": x.new_zeros(B, 0, D)})
                K_list.append(x.new_zeros(B, 0, D))
                V_list.append(x.new_zeros(B, 0, D))
                pend_list.append(None)
            y = y + self.gates[si] * out_s
        # hist lag 0 = last hidden, lag s-1 = hidden needed for query start T-s
        hist = [hn[:, T - 1 - k].clone() for k in range(min(self.window, T))]
        ns = {"hist": hist, "K_s": K_list, "V_s": V_list, "pending_s": pend_list}
        return y, aux, ns

    def forward(self, x: torch.Tensor, state=None, return_state: bool = False, return_aux: bool = False):
        """x: [B,T,D].
        - state None + return_state=False: full sequence; return y (or (y, aux) with return_aux)
        - state None + return_state=True: return (y, new_state) (return_aux unsupported together in window>=2)
        - state given: incremental continuation; T=1 is decode path (T>1 loops token by token)
        """
        if self.window == 1:
            if state is None:
                y, aux, ns = self._forward_full_window1(x, return_aux=return_aux or return_state)
                if return_aux and return_state:
                    return y, ns, aux
                if return_aux:
                    return y, aux
                if return_state:
                    return y, ns
                return y
            if return_aux:
                raise ValueError("return_aux is only supported for full-sequence forward")
            prev = state["prev"]
            pending = state["pending"]
            K, V = state["K"], state["V"]
            ys = []
            for t in range(x.shape[1]):
                xt = x[:, t]
                hn_t = self.norm(xt)
                out_t = torch.zeros_like(xt)
                if pending is not None:
                    K = torch.cat([K, pending[:, None]], 1) if K.shape[1] else pending[:, None]
                    V = torch.cat([V, hn_t[:, None]], 1) if V.shape[1] else hn_t[:, None]
                    q = self._pair_key(prev, hn_t) if prev is not None else None
                    if q is not None:
                        sc = (q[:, None] @ K.transpose(1, 2)) * (self.d ** -0.5)
                        att = torch.softmax(sc.float(), -1).to(x.dtype)
                        rel = (att @ V)[:, 0]
                        out_t = self.o(rel)
                    new_pending = q
                else:
                    new_pending = self._pair_key(prev, hn_t) if prev is not None else None
                ys.append(xt + self.gate * out_t)
                prev = hn_t
                pending = new_pending
            y = torch.stack(ys, 1)
            if return_state:
                return y, {"prev": prev, "pending": pending, "K": K, "V": V}
            return y

        # window >= 2
        if state is None:
            y, aux, ns = self._forward_full_windowN(x, return_aux=True)
            if return_aux and return_state:
                return y, ns, aux
            if return_aux:
                return y, aux
            if return_state:
                return y, ns
            return y
        if return_aux:
            raise ValueError("return_aux is only supported for full-sequence forward")
        hist = list(state["hist"])
        K_list = [z for z in state["K_s"]]
        V_list = [z for z in state["V_s"]]
        pend_list = list(state["pending_s"])
        ys = []
        for t in range(x.shape[1]):
            xt = x[:, t]
            hn_t = self.norm(xt)
            out_t = torch.zeros_like(xt)
            for si in range(self.window):
                s = si + 1
                pending = pend_list[si]
                K, V = K_list[si], V_list[si]
                # append the pending pair key (pair start t-s-1) with value = current hidden hn_t
                if pending is not None:
                    K = torch.cat([K, pending[:, None]], 1) if K.shape[1] else pending[:, None]
                    V = torch.cat([V, hn_t[:, None]], 1) if V.shape[1] else hn_t[:, None]
                # query pair start t-s needs hist hidden at lag s-1 (oldest among last s hiddens)
                q = None
                if s - 1 < len(hist):
                    anchor = hist[s - 1]
                    q = self._pair_key_s(si, anchor, hn_t)
                    if K.shape[1]:
                        sc = (q[:, None] @ K.transpose(1, 2)) * (self.d ** -0.5)
                        att = torch.softmax(sc.float(), -1).to(xt.dtype)
                        rel = (att @ V)[:, 0]
                        out_t = out_t + self.gates[si] * self.o_s[si](rel)
                K_list[si], V_list[si] = K, V
                pend_list[si] = q
                if K.shape[1] == 0:
                    pass
            ys.append(xt + out_t)
            # update hist: newest hidden at lag 0
            hist = [hn_t] + hist
            if len(hist) > self.window:
                hist = hist[:self.window]
        y = torch.stack(ys, 1)
        if return_state:
            return y, {"hist": hist, "K_s": K_list, "V_s": V_list, "pending_s": pend_list}
        return y
