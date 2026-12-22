"""iyafai v4 building blocks (docs/V4_SPEC.md §4.1).

- gated_delta_chunk / gated_delta_step: Gated DeltaNet fast-weight recurrence (pure PyTorch, chunkwise
  parallel form for training, single step for decoding). The state S (B,H,Dk,Dv) is the "synaptic"
  fast weight; it can be exported and loaded (state snapshot memories, E-CART).
- Lin: linear layer with optional ternary weights (BitNet b1.58, straight-through) and per-sample
  LoRA deltas (memory-net generated, E-CART (b)).
- DeltaLayer / AttnLayer / MLP (with apical dendritic gate).
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

try:                                    # Triton kernels on CUDA (optional)
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk
except Exception:                       # pragma: no cover
    _fla_chunk = None

USE_FLA = os.environ.get("V4_FLA", "1") == "1"
# Fused DeltaNet layer path (owner request 4, 2026-12-16): bf16 q/k/v in fla's (B,T,H,D) layout (no transposes, no fp32
# copies), l2-norm / decay gate / beta sigmoid inside the fla chunk kernel, fla's Triton causal conv (+silu) and fused
# RMSNorm*silu(gate). Same parameters and math as the reference path (checked by scripts/amd/test_fused.py).
USE_FUSED = os.environ.get("V4_FUSED", "0") == "1"
try:
    from fla.modules.causal_conv1d.ops import causal_conv1d as _fla_conv
    from fla.modules.norm.fused_norm_gate import rms_norm_gated as _fla_rmsgate
except Exception:                       # pragma: no cover
    _fla_conv = _fla_rmsgate = None
# Negative eigenvalues (Grazzi et al. 2024, "Unlocking state-tracking in linear RNNs through negative eigenvalues"):
# with beta in [0, 1] the transition I - beta k k^T has eigenvalues in [0, 1], so the layer cannot represent a reflection,
# i.e. it cannot track a swap / permutation / parity however it is trained. beta in [0, 2] allows I - 2 k k^T (a swap
# of two slots is exactly such a reflection). Read when a DeltaLayer is built; saved models record it in their args.
NEG_EIG = os.environ.get("V4_NEG_EIG", "0") == "1"
# Erase/write decoupling (Gated DeltaNet-2 idea, cheap form): the delta rule erases with beta k k^T S and writes beta k v^T.
# A per-value-channel write gate v' = 2 sigmoid(W x) * v changes how much is written without changing what is erased
# (same key, so the stock fla kernel still applies). Zero-init: identical to the plain layer at step 0.
WGATE = os.environ.get("V4_WGATE", "0") == "1"


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.w.to(x.dtype), self.eps)


# ---------------------------------------------------------------- ternary / LoRA linear
class Lin(nn.Module):
    """y = x W^T (+ LoRA). ternary=True: W is quantized to {-s,0,+s} (s = mean|W|) in the forward pass with a
    straight-through gradient, so the model is trained ternary from the start (A4). Activations stay fp."""

    def __init__(self, d_in: int, d_out: int, ternary: bool = False, bias: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        nn.init.normal_(self.weight, std=d_in ** -0.5)
        self.bias = nn.Parameter(torch.zeros(d_out)) if bias else None
        self.ternary = ternary
        self.lora = None                # set per forward: (A (B,r,d_in), Bm (B,d_out,r)) or None

    def qweight(self):
        w = self.weight
        if not self.ternary:
            return w
        if not self.training and not torch.is_grad_enabled():        # inference: quantize once, reuse every token
            c = getattr(self, "_qcache", None)
            if c is not None and c[0] is w and c[1] == w._version and c[2] == w.device:
                return c[3]
            s = w.abs().mean().clamp(min=1e-5)
            wq = (w / s).round().clamp(-1, 1) * s
            self._qcache = (w, w._version, w.device, wq)
            return wq
        s = w.abs().mean().clamp(min=1e-5)
        wq = (w / s).round().clamp(-1, 1) * s
        return w + (wq - w).detach()

    def forward(self, x):
        if torch.is_autocast_enabled(x.device.type):     # autocast casts (and caches) the weight once per forward;
            y = F.linear(x, self.qweight(), self.bias)    # an explicit .to() recast it on every call (2026-12-16)
        else:
            y = F.linear(x, self.qweight().to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))
        if self.lora is not None:
            A, Bm = self.lora           # x: (B,T,d_in)
            y = y + torch.einsum("btr,bor->bto", torch.einsum("bti,bri->btr", x, A.to(x.dtype)), Bm.to(x.dtype))
        return y


# ---------------------------------------------------------------- RoPE
_ROPE: dict = {}


def rope(x: torch.Tensor, pos0: int = 0) -> torch.Tensor:
    """x: (B,H,T,Dh)."""
    dh, T = x.shape[-1], x.shape[-2]
    key = (dh, pos0, T, x.device, x.dtype)
    t = _ROPE.get(key)
    if t is None:
        if len(_ROPE) > 256:
            _ROPE.clear()
        half = dh // 2
        freq = 1.0 / (10000 ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
        ang = torch.arange(pos0, pos0 + T, device=x.device, dtype=torch.float32)[:, None] * freq[None]
        t = _ROPE[key] = (torch.cat([ang.cos(), ang.cos()], -1).to(x.dtype),
                          torch.cat([-ang.sin(), ang.sin()], -1).to(x.dtype))
    cos, sin = t
    half = dh // 2
    return x * cos + torch.cat([x[..., half:], x[..., :half]], -1) * sin


# ---------------------------------------------------------------- gated delta rule
def gated_delta_step(q, k, v, g, beta, S):
    """One step. q,k: (B,H,Dk) (normalized), v: (B,H,Dv), g: (B,H) log decay <= 0, beta: (B,H), S: (B,H,Dk,Dv).
    S <- e^g S;  S <- S + beta k (v - S^T k)^T;  o = S^T q."""
    S = S * g.exp()[..., None, None]
    pred = torch.einsum("bhkv,bhk->bhv", S, k)
    S = S + torch.einsum("bhk,bhv->bhkv", k * beta[..., None], v - pred)
    return torch.einsum("bhkv,bhk->bhv", S, q), S


def gated_delta_recurrent(q, k, v, g, beta, S=None):
    """Reference: (B,H,T,D) inputs, loop over T. Returns o (B,H,T,Dv), S."""
    B, H, T, Dk = q.shape
    if S is None:
        S = q.new_zeros(B, H, Dk, v.shape[-1])
    os = []
    for t in range(T):
        o, S = gated_delta_step(q[:, :, t], k[:, :, t], v[:, :, t], g[:, :, t], beta[:, :, t], S)
        os.append(o)
    return torch.stack(os, 2), S


def gated_delta_chunk(q, k, v, g, beta, S=None, C: int = 64):
    """Chunkwise-parallel gated delta rule (same result as gated_delta_recurrent). fp32 inside.
    q,k: (B,H,T,Dk) L2-normalized, v: (B,H,T,Dv), g,beta: (B,H,T). Returns o (B,H,T,Dv), final S."""
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    dt = q.dtype
    q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))
    pad = (-T) % C
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        g, beta = F.pad(g, (0, pad)), F.pad(beta, (0, pad))      # padded steps: no decay, no write
    N = (T + pad) // C
    q, k, v = (t.reshape(B, H, N, C, -1) for t in (q, k, v))
    g, beta = g.reshape(B, H, N, C), beta.reshape(B, H, N, C)
    g = g.cumsum(-1)                                              # gamma_i within chunk
    kb = k * beta[..., None]
    Dm = (g[..., :, None] - g[..., None, :]).tril().exp().tril()  # exp(gamma_i - gamma_j), i>=j
    eye = torch.eye(C, device=q.device)
    L = (kb @ k.transpose(-1, -2) * Dm).tril(-1)                  # strictly lower
    Tm = torch.linalg.solve_triangular(L + eye, eye.expand_as(L), upper=False)   # (I+L)^-1
    value = Tm @ (v * beta[..., None])
    kcum = Tm @ (kb * g.exp()[..., None])
    if S is None:
        S = q.new_zeros(B, H, Dk, Dv)
    else:
        S = S.float()
    causal = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    qk = (q @ k.transpose(-1, -2) * Dm).masked_fill(~causal, 0)
    gl = g[..., -1]                                               # (B,H,N)
    kdec = k * (gl[..., None] - g).exp()[..., None]
    qdec = q * g.exp()[..., None]
    os = []
    for i in range(N):
        vn = value[:, :, i] - kcum[:, :, i] @ S
        os.append(qdec[:, :, i] @ S + qk[:, :, i] @ vn)
        S = S * gl[:, :, i, None, None].exp() + kdec[:, :, i].transpose(-1, -2) @ vn
    o = torch.stack(os, 2).reshape(B, H, N * C, Dv)[:, :, :T]
    return o.to(dt), S


def delta_rule(q, k, v, g, beta, S=None):
    """Dispatch: fla Triton kernel on CUDA when available, else the PyTorch chunk form."""
    if USE_FLA and _fla_chunk is not None and q.is_cuda:
        # fla layout: (B,T,H,D); returns o, final_state (B,H,Dk,Dv)
        tr = lambda t: t.transpose(1, 2).contiguous()
        o, Sf = _fla_chunk(tr(q), tr(k), tr(v), g.transpose(1, 2).contiguous().float(),
                           beta.transpose(1, 2).contiguous(), scale=1.0,
                           initial_state=None if S is None else S.float(), output_final_state=True)
        return o.transpose(1, 2), Sf
    return gated_delta_chunk(q, k, v, g, beta, S)


# ---------------------------------------------------------------- layers
class ShortConv(nn.Module):
    """Causal depthwise conv (kernel K) with a carry of the last K-1 inputs for decoding."""

    def __init__(self, d: int, K: int = 4):
        super().__init__()
        self.K = K
        self.w = nn.Parameter(torch.randn(d, K) * K ** -0.5)

    def forward(self, x, carry=None):                    # x: (B,T,d)
        B, T, d = x.shape
        prev = carry if carry is not None else x.new_zeros(B, self.K - 1, d)
        xx = torch.cat([prev.to(x.dtype), x], 1)          # (B,T+K-1,d)
        w = self.w.to(x.dtype)
        y = sum(xx[:, j:j + T] * w[:, j] for j in range(self.K))   # shifts (CPU conv1d depthwise is very slow)
        return F.silu(y), xx[:, -(self.K - 1):]


class DeltaLayer(nn.Module):
    """Gated DeltaNet token mixer (fast weights). state = {"S": (B,H,Dk,Dk), "conv": (B,K-1,3d)}."""

    def __init__(self, d: int, heads: int, ternary: bool = False, role: bool = False):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.role = role
        self.beta_max = 2.0 if NEG_EIG else 1.0
        if role:                                         # candidate 2: slow "role" state binds keys/queries
            self.r_in = nn.Linear(d, self.dk + 1)        # u_t (role proposal) and a_t (switch gate)
            nn.init.constant_(self.r_in.bias[-1:], -3.0)
            self.r_q = nn.Linear(self.dk, d, bias=False)
            self.r_k = nn.Linear(self.dk, d, bias=False)
            nn.init.zeros_(self.r_q.weight)
            nn.init.zeros_(self.r_k.weight)
        self.qkv = Lin(d, 3 * d, ternary)
        self.conv = ShortConv(3 * d)
        self.ab = nn.Linear(d, 2 * heads)
        self.A_log = nn.Parameter(torch.log(torch.empty(heads).uniform_(1, 16)))
        self.dt_bias = nn.Parameter(torch.log(torch.expm1(torch.empty(heads).uniform_(1e-3, 0.1))))
        self.gate = Lin(d, d, ternary)
        self.onorm = RMSNorm(self.dk)
        self.o = Lin(d, d, ternary)
        if WGATE:
            self.wg = nn.Linear(d, d)
            nn.init.zeros_(self.wg.weight); nn.init.zeros_(self.wg.bias)

    def _wscale(self, x):
        return 2 * torch.sigmoid(self.wg(x).float())

    def _fused_ok(self, x, state, valid):
        return (USE_FUSED and _fla_chunk is not None and _fla_conv is not None and x.is_cuda and not self.role
                and valid is None and x.shape[1] >= self.conv.K and (state is None or state.get("conv") is None))

    def _forward_fused(self, x, state):
        B, T, D = x.shape
        H, dk = self.h, self.dk
        u = self.qkv(x)                                                    # (B,T,3d) bf16 under autocast
        y, _ = _fla_conv(u, self.conv.w.to(u.dtype), activation="silu")
        q, k, v = (t.reshape(B, T, H, dk) for t in y.split(D, -1))          # views; fla handles strides or copies
        if WGATE:
            v = (v.float() * self._wscale(x).view(B, T, H, dk)).to(v.dtype)
        a, b = self.ab(x).float().split(H, -1)                             # (B,T,H) raw gate / beta logits
        S0 = None if state is None else state.get("S")
        o, S = _fla_chunk(q.contiguous(), k.contiguous(), v.contiguous(), a.contiguous(), b.contiguous(),
                          scale=dk ** -0.5, initial_state=None if S0 is None else S0.float(), output_final_state=True,
                          use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, A_log=self.A_log, dt_bias=self.dt_bias,
                          use_beta_sigmoid_in_kernel=True, allow_neg_eigval=self.beta_max == 2.0)
        gt = self.gate(x).view(B, T, H, dk)
        o = _fla_rmsgate(o.to(gt.dtype), gt, self.onorm.w.to(gt.dtype), None, activation="swish", eps=self.onorm.eps)
        st = {"S": S, "conv": u[:, -(self.conv.K - 1):]}
        return self.o(o.reshape(B, T, D)), st

    def forward(self, x, state=None, valid=None):
        if self._fused_ok(x, state, valid):
            return self._forward_fused(x, state)
        B, T, D = x.shape
        H, dk = self.h, self.dk
        if valid is not None:                            # padded positions: zero input, no decay, no write
            x = x * valid[..., None].to(x.dtype)
        qkv, conv = self.conv(self.qkv(x), None if state is None else state.get("conv"))
        q, k, v = qkv.view(B, T, 3, H, dk).permute(2, 0, 3, 1, 4)        # (B,H,T,dk) each
        if WGATE:
            v = v * self._wscale(x).view(B, T, H, dk).transpose(1, 2).to(v.dtype)
        z = None
        if self.role:
            z = self._role(x, valid, None if state is None else state.get("z"))       # (B,T,dk)
            mq = (1 + torch.tanh(self.r_q(z.to(x.dtype)))).view(B, T, H, dk).transpose(1, 2)
            mk = (1 + torch.tanh(self.r_k(z.to(x.dtype)))).view(B, T, H, dk).transpose(1, 2)
            q, k = q * mq, k * mk
        q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
        a, b = self.ab(x).float().view(B, T, 2, H).permute(2, 0, 3, 1)   # (B,H,T)
        g = -self.A_log.exp()[:, None] * F.softplus(a + self.dt_bias[:, None])
        beta = self.beta_max * torch.sigmoid(b)
        if valid is not None:
            vm = valid[:, None, :].float()
            g, beta = g * vm, beta * vm
        S0 = None if state is None else state.get("S")
        if T == 1 and S0 is not None:
            o, S = gated_delta_step(q[:, :, 0] * dk ** -0.5, k[:, :, 0], v[:, :, 0].float(), g[:, :, 0], beta[:, :, 0], S0)
            o = o[:, :, None]
        else:
            o, S = delta_rule(q * dk ** -0.5, k, v.float(), g, beta, S0)
        o = self.onorm(o.transpose(1, 2).to(x.dtype)).reshape(B, T, D) * F.silu(self.gate(x))
        st = {"S": S, "conv": conv}
        if z is not None:
            st["z"] = z[:, -1]
        return self.o(o), st

    def _role(self, x, valid, z0):
        """z_t = (1 - a_t) z_{t-1} + a_t u_t  (a_t: learned 'new entity' switch, slow by default)."""
        ra = self.r_in(x).float()
        u, a = ra[..., :-1], torch.sigmoid(ra[..., -1])                   # (B,T,dk), (B,T)
        if valid is not None:
            a = a * valid.float()
        la = torch.log1p(-a.clamp(max=1 - 1e-6)).cumsum(1)                # L_t = sum log(1 - a)
        T = x.shape[1]
        diff = la[:, :, None] - la[:, None, :]                            # L_t - L_s
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        W = torch.exp(diff.masked_fill(~mask, float("-inf"))) * a[:, None, :]
        z = W @ u
        if z0 is not None:
            z = z + torch.exp(la)[..., None] * z0[:, None].float()
        return z


class AttnLayer(nn.Module):
    """Causal softmax attention with RoPE ("hippocampal" layer, A1). state = {"k","v"} cache (B,H,T,dh).
    extra_kv: optional (k, v) of memory/card tokens prepended (no positions)."""

    def __init__(self, d: int, heads: int, ternary: bool = False):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.qkv = Lin(d, 3 * d, ternary)
        self.o = Lin(d, d, ternary)
        self.qn, self.kn = RMSNorm(self.dh), RMSNorm(self.dh)

    def forward(self, x, state=None, valid=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.qn(q), self.kn(k)
        pos0 = 0 if state is None or "k" not in state else state["k"].shape[2]
        q, k = rope(q, pos0), rope(k, pos0)
        if state is not None and "k" in state:
            k = torch.cat([state["k"], k], 2)
            v = torch.cat([state["v"], v], 2)
        Tk = k.shape[2]
        kv_valid = valid
        if state is not None and "valid" in state:
            kv_valid = torch.cat([state["valid"], valid if valid is not None else
                                  torch.ones(B, T, dtype=torch.bool, device=x.device)], 1)
        if T == Tk and kv_valid is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:                                              # queries are the last T of Tk positions
            m = torch.ones(T, Tk, dtype=torch.bool, device=x.device).tril(Tk - T)
            if kv_valid is not None:
                m = m[None, None] & kv_valid[:, None, None, :]
                ar = torch.arange(T, device=x.device)
                diag = torch.zeros(T, Tk, dtype=torch.bool, device=x.device)
                diag[ar, ar + Tk - T] = True
                m = m | diag                               # pad rows attend to themselves only (no NaN)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        ns = {"k": k, "v": v}
        if kv_valid is not None:
            ns["valid"] = kv_valid
        return self.o(o.transpose(1, 2).reshape(B, T, D)), ns


class MLP(nn.Module):
    """SwiGLU. apical: optional (B,1,d_ap) context from the plan/workspace that multiplicatively gates the
    hidden units (dendritic unit: basal = input x, apical = top-down)."""

    def __init__(self, d: int, mult: float = 8 / 3, ternary: bool = False, d_ap: int = 0):
        super().__init__()
        hid = int(d * mult)
        self.up = Lin(d, 2 * hid, ternary)
        self.down = Lin(hid, d, ternary)
        self.ap = nn.Linear(d_ap, hid) if d_ap else None
        if self.ap is not None:
            nn.init.zeros_(self.ap.weight)
            nn.init.zeros_(self.ap.bias)

    def forward(self, x, apical=None):
        a, b = self.up(x).chunk(2, -1)
        h = F.silu(a) * b
        if self.ap is not None and apical is not None:
            h = h * (1 + torch.tanh(self.ap(apical)))
        return self.down(h)


class Block(nn.Module):
    def __init__(self, kind: str, d: int, heads: int, ternary: bool = False, d_ap: int = 0, mem=None):
        super().__init__()
        self.kind = kind
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.mix = (DeltaLayer(d, heads, ternary, role=kind == "R") if kind in "DR" else AttnLayer(d, heads, ternary))
        self.mlp = MLP(d, ternary=ternary, d_ap=d_ap)
        self.mem = mem                                   # optional memlayer.MemLayer, in parallel with the MLP

    def forward(self, x, state=None, apical=None, valid=None):
        y, st = self.mix(self.n1(x), state, valid)
        x = x + y
        hn = self.n2(x)
        out = x + self.mlp(hn, apical)
        if self.mem is not None:
            out = out + self.mem(hn)
        return out, st
