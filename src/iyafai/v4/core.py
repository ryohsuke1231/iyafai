"""iyafai v4 core: token embedding -> prelude blocks -> shared core blocks iterated r times -> coda -> head.

Layer kinds: "D" = Gated DeltaNet (fast weights), "A" = softmax attention (hippocampal, A1, keep < 1/4).
State (for snapshots / incremental decode) is a dict {(block_index, iteration): layer_state}.

Memory hooks used by E-CART:
  forward(..., state=S)            start from a stored fast-weight state (state snapshot memory)
  forward(..., lora={name: (A,B)}) add per-sample low-rank deltas (memory-net memory)
  forward(..., drop_attn_cache=True) on a loaded state: attention layers start empty (only fast weights carry memory)
"""
from __future__ import annotations

import random
from dataclasses import dataclass, asdict, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import Block, RMSNorm, Lin


@dataclass
class CoreConfig:
    vocab: int = 4096
    d: int = 256
    heads: int = 4
    prelude: str = "DD"
    core: str = "DA"           # shared, iterated
    coda: str = "D"
    r_train: tuple = (1, 1)   # iterations sampled uniformly in [lo, hi] during training
    r_eval: int = 1
    ternary: bool = False
    d_ap: int = 0             # apical (top-down) context dim for dendritic gating; 0 = off
    tie: bool = True
    mem_keys: int = 0         # product-key memory: N = mem_keys^2 rows (shared table, memlayer.py); 0 = off
    mem_dv: int = 0           # value dim (0 = d)
    mem_blocks: str = ""      # blocks with a memory layer, e.g. "p3,c1"
    mem_heads: int = 4
    mem_k: int = 32
    eng_blocks: str = ""      # Engram-style hashed n-gram memory after these blocks, e.g. "p1,p4" (engram.py); "" = off
    eng_rows: int = 1 << 19   # rows per (order, hash head) table
    eng_heads: int = 4
    eng_de: int = 64
    eng_orders: str = "2,3"
    eng_sparse: bool = False  # tables outside the optimizer, row-wise AdaGrad on touched rows (Engram.sparse_step)

    def to_dict(self):
        return asdict(self)


class Core(nn.Module):
    def __init__(self, cfg: CoreConfig):
        super().__init__()
        self.cfg = cfg
        mb = set(x for x in cfg.mem_blocks.split(",") if x) if cfg.mem_keys else set()
        dv = cfg.mem_dv or cfg.d

        def mem(name):
            if name not in mb:
                return None
            from .memlayer import MemLayer
            return MemLayer(cfg.d, cfg.mem_keys, dv, cfg.mem_heads, cfg.mem_k)
        mk = lambda kinds, pre: nn.ModuleList(Block(k, cfg.d, cfg.heads, cfg.ternary, cfg.d_ap, mem(f"{pre}{i}"))
                                              for i, k in enumerate(kinds))
        self.emb = nn.Embedding(cfg.vocab, cfg.d, padding_idx=0)     # id 0 = pad (zero vector)
        nn.init.normal_(self.emb.weight, std=0.02)
        with torch.no_grad():
            self.emb.weight[0].zero_()
        self.pre, self.mid, self.post = mk(cfg.prelude, "p"), mk(cfg.core, "m"), mk(cfg.coda, "c")
        self.table = None
        self.inj = nn.Linear(2 * cfg.d, cfg.d, bias=False)      # re-inject prelude output at each iteration
        with torch.no_grad():
            self.inj.weight.zero_()
            self.inj.weight[:, :cfg.d].copy_(torch.eye(cfg.d))
        self.norm = RMSNorm(cfg.d)
        self.head = None if cfg.tie else Lin(cfg.d, cfg.vocab)
        self.eng = nn.ModuleDict()
        if cfg.eng_blocks:
            from .engram import Engram
            orders = tuple(int(o) for o in cfg.eng_orders.split(","))
            for nme in cfg.eng_blocks.split(","):
                self.eng[nme] = Engram(cfg.d, orders, cfg.eng_heads, cfg.eng_rows, cfg.eng_de, sparse=cfg.eng_sparse)

    def attach_table(self, tab):
        """Give every memory layer the shared value table (memlayer.MemTable; kept outside the state_dict)."""
        from .memlayer import register_table, MemLayer
        tid = register_table(tab)
        self.table = tab
        for m in self.modules():
            if isinstance(m, MemLayer):
                m.attach(tid)

    def mem_layers(self):
        from .memlayer import MemLayer
        return [m for m in self.modules() if isinstance(m, MemLayer)]

    # block names used for state keys and LoRA targets
    def blocks(self):
        for i, b in enumerate(self.pre):
            yield f"p{i}", b, 1
        for i, b in enumerate(self.mid):
            yield f"m{i}", b, None
        for i, b in enumerate(self.post):
            yield f"c{i}", b, 1

    r_fixed = None            # set per training step (new_step) so every call within one step uses the same r

    def new_step(self):
        """Sample the iteration count once for a training step (reading a memory and using it must agree)."""
        lo, hi = self.cfg.r_train
        self.r_fixed = random.randint(lo, hi)

    def sample_r(self):
        if not self.training:
            return self.cfg.r_eval
        if self.r_fixed is not None:
            return self.r_fixed
        lo, hi = self.cfg.r_train
        return random.randint(lo, hi)

    def set_lora(self, lora: dict | None):
        """lora: {"<block>.<mlp.up|mlp.down|...>": (A (B,r,in), Bm (B,out,r))}; None clears."""
        for name, m in self.named_modules():
            if isinstance(m, Lin):
                m.lora = None
        if lora:
            mods = dict(self.named_modules())
            for k, ab in lora.items():
                mods[k].lora = ab

    def hidden(self, x=None, state=None, r=None, apical=None, emb=None, drop_attn_cache=False,
               return_state=False, collect_iters=False, valid=None, taps=None):
        """x: (B,T) ids (or emb: (B,T,d) input embeddings, e.g. latent thoughts). Returns final hidden (B,T,d)
        [, new_state]. state: dict from a previous call (continuation) or a snapshot."""
        h = self.emb(x) if emb is None else emb
        r = self.sample_r() if r is None else r
        new = {} if return_state else None
        st = state or {}

        def run(b, key, h):
            s = st.get(key)
            if drop_attn_cache and b.kind == "A":
                s = None
            h, ns = b(h, s, apical, valid)
            if new is not None:
                new[key] = ns
            if taps is not None:
                taps.append(h)
            return h

        for i, b in enumerate(self.pre):
            h = run(b, (f"p{i}", 0), h)
            if f"p{i}" in self.eng and x is not None:
                h = self.eng[f"p{i}"](h, x)
        e = h
        iters = []
        for it in range(r):
            if it > 0:
                h = self.inj(torch.cat([h, e], -1))
            for i, b in enumerate(self.mid):
                h = run(b, (f"m{i}", it), h)
            if collect_iters:
                iters.append(h)
        for i, b in enumerate(self.post):
            h = run(b, (f"c{i}", 0), h)
            if f"c{i}" in self.eng and x is not None:
                h = self.eng[f"c{i}"](h, x)
        h = self.norm(h)
        out = (h,)
        if return_state:
            out += (new,)
        if collect_iters:
            out += (iters,)
        return out if len(out) > 1 else h

    def logits(self, h):
        return F.linear(h, self.emb.weight) if self.head is None else self.head(h)

    def loss(self, x, mask=None, **kw):
        """Next-token CE on x[:,1:] (mask: (B,T) float/bool weights on target positions)."""
        h = self.hidden(x[:, :-1], **kw)
        lg = self.logits(h).float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="none").view_as(x[:, 1:])
        if mask is None:
            return ce.mean()
        m = mask[:, 1:].float()
        return (ce * m).sum() / m.sum().clamp(min=1)

    @torch.no_grad()
    def generate(self, prompt, n: int, state=None, r=None, drop_attn_cache=False, valid=None):
        """Greedy continuation of prompt (B,T) (left-padded; valid marks real tokens). Returns (B,n) ids."""
        h, st = self.hidden(prompt, state=state, r=r, return_state=True, drop_attn_cache=drop_attn_cache, valid=valid)
        out = []
        nxt = self.logits(h[:, -1]).argmax(-1)
        for _ in range(n):
            out.append(nxt)
            h, st = self.hidden(nxt[:, None], state=st, r=r, return_state=True)
            nxt = self.logits(h[:, -1]).argmax(-1)
        return torch.stack(out, 1)


def _ce_chunk(core, h, y, m):
    lg = core.logits(h).float()
    return (F.cross_entropy(lg, y, reduction="none") * m).sum()


def chunked_ce(core, h, y, m, chunk: int = 1024):
    """Masked mean CE without materialising all logits: (B,T,d) hidden, (B,T) targets/weights. Each chunk of
    rows is recomputed in backward (activation checkpointing), so peak memory ~ chunk x vocab."""
    from torch.utils.checkpoint import checkpoint
    h, y, m = h.reshape(-1, h.shape[-1]), y.reshape(-1), m.reshape(-1).float()
    tot = h.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], chunk):
        tot = tot + checkpoint(_ce_chunk, core, h[i:i + chunk], y[i:i + chunk], m[i:i + chunk], use_reentrant=False)
    return tot / m.sum().clamp(min=1)


def fast_state(state: dict) -> dict:
    """Keep only the fast-weight matrices S of DeltaNet layers (the snapshot memory)."""
    return {k: {"S": v["S"]} for k, v in state.items() if "S" in v}


def merge_states(states: list[dict], mode: str = "sum") -> dict:
    out = {}
    for k in states[0]:
        Ss = torch.stack([s[k]["S"] for s in states])
        out[k] = {"S": Ss.sum(0) if mode == "sum" else Ss.mean(0)}
    return out


def lowrank_state(state: dict, rank: int) -> dict:
    """Truncated SVD of every S (B,H,Dk,Dv) -> rank r reconstruction (storage: H*(Dk+Dv)*r per layer)."""
    out = {}
    for k, v in state.items():
        S = v["S"].float()
        # many small (Dk x Dv) matrices: rocSOLVER's batched SVD on the MI300X took >10 min per eval (2026-12-16),
        # the CPU does them in well under a second -> SVD on the CPU, reconstruction back on the device
        # single-threaded: with the CPU oversubscribed (several training processes) the OpenMP threads of the batched
        # LAPACK call spun and one cart eval took 2.7 h (fix_cart_named, 2026-12-16); 1 thread does it in about a second
        nt = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            U, s, Vh = torch.linalg.svd(S.cpu(), full_matrices=False)
        finally:
            torch.set_num_threads(nt)
        out[k] = {"S": ((U[..., :rank] * s[..., None, :rank]) @ Vh[..., :rank, :]).to(S.device)}
    return out


def state_bytes(state: dict, rank: int | None = None, bytes_per=2) -> int:
    n = 0
    for v in state.values():
        S = v["S"]
        H, Dk, Dv = S.shape[-3:]
        n += H * (Dk * Dv if rank is None else (Dk + Dv) * rank)
    return n * bytes_per


def count_params(m: nn.Module, skip_emb=False) -> int:
    return sum(p.numel() for n, p in m.named_parameters() if not (skip_emb and "emb" in n))
