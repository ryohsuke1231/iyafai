"""Muon (momentum + Newton-Schulz orthogonalised updates) for hidden 2-D weights, AdamW for the rest.
Update scale follows Moonshot's "Muon is scalable" (0.2 * sqrt(max(m, n))) so AdamW learning rates carry over."""
import torch


def _ns5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16) if (G.is_cuda and torch.cuda.is_bf16_supported(including_emulation=False)) else G.float()
    X = X / (X.norm() + 1e-7)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return (X.T if tr else X).to(G.dtype)


def _ns5_batched(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """_ns5 on a stack of same-shape matrices (n, a, b): one bmm chain instead of n small ones."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16) if (G.is_cuda and torch.cuda.is_bf16_supported(including_emulation=False)) else G.float()
    X = X / (X.flatten(1).norm(dim=1)[:, None, None] + 1e-7)
    tr = X.shape[1] > X.shape[2]
    if tr:
        X = X.mT
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return (X.mT if tr else X).to(G.dtype)


BATCHED = True   # foreach / same-shape batched updates (same math and state layout as the per-parameter loop)


class MuonAdamW(torch.optim.Optimizer):
    def __init__(self, muon_params, adam_params, lr=1e-3, wd=0.1, momentum=0.95, betas=(0.9, 0.95), eps=1e-8):
        groups = [dict(params=list(muon_params), muon=True), dict(params=list(adam_params), muon=False)]
        super().__init__(groups, dict(lr=lr, wd=wd, momentum=momentum, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        if BATCHED:
            return self._step_batched()
        for g in self.param_groups:
            lr, wd = g["lr"], g["wd"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if g["muon"]:
                    buf = st.setdefault("buf", torch.zeros_like(p))
                    buf.mul_(g["momentum"]).add_(p.grad)
                    u = _ns5(p.grad.add(buf, alpha=g["momentum"]))
                    p.mul_(1 - lr * wd).add_(u, alpha=-lr * 0.2 * max(p.shape) ** 0.5)
                else:
                    if not st:
                        st["t"], st["m"], st["v"] = 0, torch.zeros_like(p), torch.zeros_like(p)
                    st["t"] += 1
                    b1, b2 = g["betas"]
                    st["m"].lerp_(p.grad, 1 - b1)
                    st["v"].lerp_(p.grad.square(), 1 - b2)
                    mh = st["m"] / (1 - b1 ** st["t"])
                    vh = st["v"] / (1 - b2 ** st["t"])
                    p.mul_(1 - lr * wd).addcdiv_(mh, vh.sqrt().add_(g["eps"]), value=-lr)


    def _step_batched(self):
        for g in self.param_groups:
            lr, wd = g["lr"], g["wd"]
            ps = [p for p in g["params"] if p.grad is not None]
            if not ps:
                continue
            gs = [p.grad for p in ps]
            if g["muon"]:
                bufs = []
                for p in ps:
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p)
                    bufs.append(st["buf"])
                torch._foreach_mul_(bufs, g["momentum"])
                torch._foreach_add_(bufs, gs)
                us = torch._foreach_add(gs, bufs, alpha=g["momentum"])
                torch._foreach_mul_(ps, 1 - lr * wd)
                by_shape: dict = {}
                for i, p in enumerate(ps):
                    by_shape.setdefault(tuple(p.shape), []).append(i)
                for shp, ix in by_shape.items():
                    o = _ns5_batched(torch.stack([us[i] for i in ix]))
                    torch._foreach_add_([ps[i] for i in ix], list(o.unbind(0)), alpha=-lr * 0.2 * max(shp) ** 0.5)
            else:
                ms, vs, ts = [], [], []
                for p in ps:
                    st = self.state[p]
                    if not st:
                        st["t"], st["m"], st["v"] = 0, torch.zeros_like(p), torch.zeros_like(p)
                    st["t"] += 1
                    ms.append(st["m"]); vs.append(st["v"]); ts.append(st["t"])
                b1, b2 = g["betas"]
                torch._foreach_lerp_(ms, gs, 1 - b1)
                torch._foreach_mul_(vs, b2)
                torch._foreach_addcmul_(vs, gs, gs, value=1 - b2)
                den = torch._foreach_sqrt(vs)
                torch._foreach_div_(den, [(1 - b2 ** t) ** 0.5 for t in ts])
                torch._foreach_add_(den, g["eps"])
                torch._foreach_mul_(ps, 1 - lr * wd)
                torch._foreach_addcdiv_(ps, ms, den, [-lr / (1 - b1 ** t) for t in ts])


def split_params(model):
    """Muon for 2-D weights inside blocks; AdamW for embeddings, output head, vectors and free parameters."""
    muon, adam = [], []
    skip = ("byte_emb", "head.", "silent_e", "ws_init", "ctx_pos", "step_e", "mem.")
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (muon if p.ndim == 2 and not any(s in n for s in skip) else adam).append(p)
    return muon, adam
