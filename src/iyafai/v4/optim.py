"""Muon (momentum + Newton-Schulz orthogonalisation) for 2-D weight matrices, AdamW for the rest.
Update scaled as in Moonlight (0.2 * sqrt(max(m, n))) so it shares AdamW's learning rate and weight decay."""
from __future__ import annotations

import numpy as np
import torch


def _ns(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.is_cuda else G.float()
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return (X.T if tr else X).to(G.dtype)


def _ns_batched(G, steps=5):
    """_ns for a stack (n, m, k) of same-shape matrices: one bmm per iteration instead of n small launches."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.is_cuda else G.float()
    tr = X.shape[1] > X.shape[2]
    if tr:
        X = X.transpose(1, 2)
    X = X / (X.flatten(1).norm(dim=1)[:, None, None] + 1e-7)
    for _ in range(steps):
        A = X @ X.transpose(1, 2)
        X = a * X + (b * A + c * A @ A) @ X
    return (X.transpose(1, 2) if tr else X).to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, momentum=0.95, weight_decay=0.1):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        # 2026-12-16 (MI300X): same math as the per-matrix loop, but momentum/decay/update with foreach ops and the
        # Newton-Schulz iterations batched over same-shape matrices (the loop launched ~100 tiny kernels per matrix).
        for g in self.param_groups:
            ps = [p for p in g["params"] if p.grad is not None]
            if not ps:
                continue
            grads = [p.grad for p in ps]
            bufs = [self.state[p].setdefault("m", torch.zeros_like(p.grad)) for p in ps]
            torch._foreach_mul_(bufs, g["momentum"])
            torch._foreach_add_(bufs, grads)
            nest = torch._foreach_add(grads, bufs, alpha=g["momentum"])          # Nesterov
            groups = {}
            for i, p in enumerate(ps):
                groups.setdefault(tuple(p.shape), []).append(i)
            us = [None] * len(ps)
            for shape, idx in groups.items():
                U = _ns_batched(torch.stack([nest[i] for i in idx]))
                U.mul_(0.2 * max(shape) ** 0.5)
                for j, i in enumerate(idx):
                    us[i] = U[j]
            torch._foreach_mul_(ps, 1 - g["lr"] * g["weight_decay"])
            torch._foreach_add_(ps, us, alpha=-g["lr"])


class Combo:
    """Muon on 2-D block matrices, AdamW on embeddings / norms / gates / biases. Same lr schedule for both."""

    def __init__(self, model, lr, wd=0.1, fused=False, extra=(), eng_lr_mult=1.0):
        mu, dec, nod, eng = [], [], [], []
        for n, p in model.named_parameters():
            if n.startswith("eng.") and n.endswith("emb.weight"):
                eng.append(p)                        # Engram tables: AdamW, no decay, own lr multiplier
            elif p.ndim == 2 and "emb" not in n and "head" not in n:
                mu.append(p)
            elif p.ndim < 2 or "emb" in n:
                nod.append(p)
            else:
                dec.append(p)
        self.opts = [Muon(mu, lr=lr, weight_decay=wd),
                     torch.optim.AdamW([{"params": dec + list(extra), "weight_decay": wd},
                                        {"params": nod, "weight_decay": 0.0}]
                                       + ([{"params": eng, "weight_decay": 0.0, "lr_mult": eng_lr_mult}] if eng else []),
                                       lr=lr, betas=(0.9, 0.95), fused=fused)]

    @property
    def param_groups(self):
        # read live: Optimizer.load_state_dict replaces the group dicts, so a list cached in __init__ went stale after
        # a resume and LR writes no longer reached the optimizers (LR frozen after every resume; found 2026-12-14)
        return [g for o in self.opts for g in o.param_groups]

    def step(self):
        for o in self.opts:
            o.step()

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return [o.state_dict() for o in self.opts]

    def load_state_dict(self, sd):
        for o, s in zip(self.opts, sd):
            o.load_state_dict(s)


def emb_from_teacher(path, d, std=0.02, seed=0):
    """Teacher embedding rows (V, D) for our vocab -> PCA to d dims, scaled to the given std. Row 0 (pad) = 0."""
    E = torch.from_numpy(np.load(path).astype(np.float32))
    mu = E[1:].mean(0, keepdim=True)
    X = E[1:] - mu
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(X.shape[0], generator=g)[:20000]
    _, _, V = torch.linalg.svd(X[idx], full_matrices=False)
    P = X @ V[:min(d, V.shape[0])].T
    if P.shape[1] < d:
        P = torch.cat([P, torch.randn(P.shape[0], d - P.shape[1], generator=g) * P.std()], 1)
    P = P * (std / P.std())
    return torch.cat([torch.zeros(1, d), P], 0)
