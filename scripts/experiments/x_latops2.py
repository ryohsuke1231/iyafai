"""X-LATOPS step 2 (v6 stage D-14/15, ARCH_V6 §3.4.4 (a)(b)): latent multi-step execution with a recurrent core.

Task (stage 3-4 of §3.4.4: bind many variables, execute a procedure): a tiny straight-line program over variables a-f with
values mod 10, each line labelled A, B, C, ...:   "A:a=3;B:b=a+4;C:c=b*a;D:if c>b:a=c;E:b,a=a,b;?a"
The model must output the final value of the queried variable with NO written steps: all execution happens inside the
iterated core. Ground-truth states after every line come for free (exec), so per-iteration supervision needs no teacher.

Conditions (--cond):
  small    r ~ U{1,3} (as M500), answer loss only, full backprop
  deep     r = L + extra (extra ~ geometric, mean 2; L = program lines), answer loss only, truncated backprop (window --win)
  deep_ds  as deep + per-iteration supervision: iteration i reads out the whole variable state after line min(i, L)
           from the query position (iterations past L must hold the final state = fixed point)
  stack    no recurrence: prelude+core+coda once with the core repeated --stack times as distinct layers (same compute
           as r=stack, more parameters) — the "plain deep stack" control
Eval: programs of L = 2..14 (training L <= --lmax), accuracy at fixed r in {1,2,4,8,16,24} and at r = L, plus
adaptive r (stop when the query state changes less than --tol, max 32).

  PYTHONPATH=src python scripts/x_latops.py --cond deep_ds --out artifacts/v6/latops --minutes 60 --device cpu --threads 4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from iyafai.v4.layers import Block, RMSNorm  # noqa: E402

VARS = "abcdef"
LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHARS = ["<pad>"] + list(dict.fromkeys("0123456789abcdef=+-*;:?>,if ")) + list(LABELS)   # unique chars (f used as var and in "if")
CH = {c: i for i, c in enumerate(CHARS)}
NV, NVAL = len(VARS), 11            # value 10 = undefined


def gen_program(rng, L, nvar=None):
    """-> (text, states[L] (list of dict), query var, answer). Values mod 10."""
    nvar = nvar or rng.randint(3, 5)
    vs = list(VARS[:nvar])
    env, lines, states = {}, [], []
    for t in range(L):
        defined = [v for v in vs if v in env]
        kinds = ["const"] if len(defined) < 2 and (t < 2 or not defined) else \
            ["const", "addc", "add", "mulc", "mul", "sub", "if", "swap", "copy"]
        if t < min(2, L) or len(defined) < 1:
            kinds = ["const"]
        k = rng.choice(kinds)
        x = rng.choice(vs)
        if k == "const":
            c = rng.randint(0, 9); s = f"{x}={c}"; env[x] = c
        elif k == "addc":
            y, c = rng.choice(defined), rng.randint(1, 9); s = f"{x}={y}+{c}"; env[x] = (env[y] + c) % 10
        elif k == "add":
            y, z = rng.choice(defined), rng.choice(defined); s = f"{x}={y}+{z}"; env[x] = (env[y] + env[z]) % 10
        elif k == "mulc":
            y, c = rng.choice(defined), rng.randint(2, 9); s = f"{x}={y}*{c}"; env[x] = (env[y] * c) % 10
        elif k == "mul":
            y, z = rng.choice(defined), rng.choice(defined); s = f"{x}={y}*{z}"; env[x] = (env[y] * env[z]) % 10
        elif k == "sub":
            y, z = rng.choice(defined), rng.choice(defined); s = f"{x}={y}-{z}"; env[x] = (env[y] - env[z]) % 10
        elif k == "copy":
            y = rng.choice(defined); s = f"{x}={y}"; env[x] = env[y]
        elif k == "if":
            y, z = rng.choice(defined), rng.choice(defined); w = rng.choice(defined)
            s = f"if {y}>{z}:{x}={w}"
            if env[y] > env[z]:
                env[x] = env[w]
        else:  # swap two defined vars
            if len(defined) < 2:
                c = rng.randint(0, 9); s = f"{x}={c}"; env[x] = c
            else:
                y, z = rng.sample(defined, 2); s = f"{y},{z}={z},{y}"; env[y], env[z] = env[z], env[y]
        lines.append(f"{LABELS[t % len(LABELS)]}:{s}")
        states.append(dict(env))
    q = rng.choice([v for v in vs if v in env])
    return ";".join(lines) + f";?{q}", states, q, env[q]


def gen_graph(rng, L, n=None):
    """(g) search world (ARCH_V6 §3.4.4, Zhu et al. 2025): directed edges "A>B" in random order, query "?S>T": is T reachable
    from S? Shortest distance of the positive target = L hops. States[i] = set reachable within i+1 hops (the BFS frontier
    held in superposition), as {node: 0/1}. Negatives: T sits on a separate chain of the same length (no local cue)."""
    n = n or min(26, 2 * L + 6)
    nodes = rng.sample(LABELS, n)
    L = max(1, min(L, (n - 4) // 2))
    path = nodes[:L + 1]
    other = nodes[L + 1:]
    k = min(L + 1, len(other))
    chain2 = other[:k]
    rest = other[k:]
    edges = set((path[i], path[i + 1]) for i in range(L)) | set((chain2[i], chain2[i + 1]) for i in range(k - 1))
    for _ in range(rng.randint(2, 4)):                          # dead ends hanging off the path (branching, no shortcut)
        if rest:
            edges.add((rng.choice(path[:-1]), rng.choice(rest)))
    for _ in range(rng.randint(1, 3)):                          # edges inside the second chain's region / dead ends
        if rest:
            edges.add((rng.choice(chain2), rng.choice(rest)))
    src = path[0]
    pos = rng.random() < 0.5
    tgt = path[-1] if pos else chain2[-1]
    adj = {}
    for a_, b_ in edges:
        adj.setdefault(a_, []).append(b_)
    reach, frontier, states = {src}, {src}, []
    for i in range(L):
        frontier = {b_ for a_ in frontier for b_ in adj.get(a_, [])} - reach
        reach |= frontier
        states.append({v: int(v in reach) for v in nodes})
    if not pos and tgt in reach:                                # (cannot happen by construction, keep it honest)
        pos = True
    el = list(edges); rng.shuffle(el)
    text = ";".join(f"{a_}>{b_}" for a_, b_ in el) + f";?{src}>{tgt}"
    return text, states, tgt, int(tgt in reach)


WORLD = "prog"


def encode(text):
    return [CH[c] for c in text]


def batch(rng, B, lmin, lmax, L=None):
    gen = gen_graph if WORLD == "graph" else gen_program
    exs = [gen(rng, L or rng.randint(lmin, lmax)) for _ in range(B)]
    T = max(len(e[0]) for e in exs)
    x = torch.zeros(B, T, dtype=torch.long)
    for i, e in enumerate(exs):
        ids = encode(e[0])
        x[i, T - len(ids):] = torch.tensor(ids)            # left pad: the query is always the last position
    Ls = [len(e[1]) for e in exs]
    st = torch.full((B, max(Ls), NV), 10 if WORLD == "prog" else 0, dtype=torch.long)
    for i, e in enumerate(exs):
        for t, env in enumerate(e[1]):
            for v, val in env.items():
                st[i, t, VARS.index(v) if WORLD == "prog" else LABELS.index(v)] = val
    ans = torch.tensor([e[3] for e in exs])
    return x, st, torch.tensor(Ls), ans


class Model(nn.Module):
    def __init__(self, d, heads, prelude, core, coda, stack=0, slots=0, draft=False, experts=0, tie_ans=False,
                 step_enc=False, halt=False, line_enc=False, clock=False, anytime_w=0.0):
        super().__init__()
        self.tie_ans = tie_ans
        self.qbase = CH['a'] if WORLD == 'prog' else CH['A']
        self.step_enc = step_enc
        self.halt = halt
        self.line_enc = line_enc
        self.clock = clock
        self.anytime_w = anytime_w
        if clock:                          # input-derived clock: remaining lines (Lcnt - it) and it
            self.clock_w = nn.Linear(6, d, bias=False)
            nn.init.zeros_(self.clock_w.weight)
        if line_enc:                       # sinusoidal line/statement index (from ';' count) added to token embeddings
            lpe = torch.zeros(128, d)
            for i in range(128):
                for j in range(0, d - 1, 2):
                    a = i / (10000 ** (j / d))
                    lpe[i, j], lpe[i, j + 1] = math.sin(a), math.cos(a)
            self.register_buffer("line_pe", lpe)
            self.line_scale = nn.Parameter(torch.tensor(0.1))
        if step_enc:                       # sinusoidal iteration index (position) added at the query position
            pe = torch.zeros(64, d)
            for i in range(64):
                for j in range(0, d - 1, 2):
                    a = i / (10000 ** (j / d))
                    pe[i, j], pe[i, j + 1] = math.sin(a), math.cos(a)
            self.register_buffer("pe", pe)
            self.pe_scale = nn.Parameter(torch.tensor(0.1))
        if halt:                           # learned stop head: 1 = state is final, can stop
            self.halt_head = nn.Linear(d, 1)
        # (e) operation selection: E alternative core blocks; each iteration a router on the query state mixes them
        # (top-2 of a softmax, renormalised), so different iterations can apply different learned operations
        self.experts = experts
        if experts:
            self.mids = nn.ModuleList(nn.ModuleList(Block(k, d, heads) for k in core) for _ in range(experts))
            self.router = nn.Linear(d, experts)
            self.rnorm = RMSNorm(d)
        # (d) work slots (PBWM-like, ARCH_V6 §3.4.4): K vectors beside the sequence; each iteration the tokens read them
        # (attention) before the core, and after the core the slots are rewritten from the tokens through a learned gate
        self.nslots = slots
        if slots:
            self.slot0 = nn.Parameter(torch.randn(slots, d) * 0.02)
            self.sread = nn.MultiheadAttention(d, heads, batch_first=True)
            self.swrite = nn.MultiheadAttention(d, heads, batch_first=True)
            self.sgate = nn.Linear(2 * d, d)
            self.snorm, self.snorm2 = RMSNorm(d), RMSNorm(d)
            with torch.no_grad():
                self.sread.out_proj.weight.zero_()
        # (c) draft answer y beside the thinking state z = h (TRM-like): after every window the coda's answer distribution
        # is embedded and added at the query position before the next iterations; every window gets its answer loss
        self.draft = draft
        if draft:
            self.yemb = nn.Linear(10, d, bias=False)
            nn.init.zeros_(self.yemb.weight)
        self.emb = nn.Embedding(len(CHARS), d, padding_idx=0)
        mk = lambda kinds: nn.ModuleList(Block(k, d, heads) for k in kinds)
        self.pre, self.post = mk(prelude), mk(coda)
        self.mid = mk(core * stack) if stack else mk(core)
        self.stack = stack
        self.inj = nn.Linear(2 * d, d, bias=False)
        with torch.no_grad():
            self.inj.weight.zero_(); self.inj.weight[:, :d].copy_(torch.eye(d))
        self.norm = RMSNorm(d)
        self.ans = nn.Linear(d, 10)
        self.ds = nn.Linear(d, NV * NVAL)                   # read-out of the whole variable state (probe + training signal)

    def run(self, blocks, h):
        for b in blocks:
            h, _ = b(h)
        return h

    def init_slots(self, B):
        return self.slot0[None].expand(B, -1, -1) if self.nslots else None

    def step(self, h, e, S, y, it):
        """one core iteration with optional work slots S (B,K,d) and draft y (B,10 probabilities)."""
        if it > 0:
            h = self.inj(torch.cat([h, e], -1))
        if y is not None:
            h = torch.cat([h[:, :-1], h[:, -1:] + self.yemb(y)[:, None]], 1)
        if S is not None:
            hn = self.snorm(h)
            h = h + self.sread(hn, S, S, need_weights=False)[0]
        if self.step_enc:
            v = self.pe[min(it, self.pe.shape[0] - 1)] * self.pe_scale
            h = torch.cat([h[:, :-1], h[:, -1:] + v], 1)
        if self.clock and getattr(self, "_lcount", None) is not None:
            L = (self._lcount.to(h.device) - 1).clamp_min(1).float()   # number of lines
            p = float(it + 1) / L                                      # progress: 1/L after line 1, 1 at final line
            pc = torch.clamp(p, 0.0, 2.0)
            fe = torch.stack([torch.sin(math.pi * pc), torch.cos(math.pi * pc), p,
                              torch.clamp(p - 1.0, -1.0, 1.0), (p >= 1.0).float(),
                              torch.clamp(p, 0.0, 4.0) / 4.0], -1)
            v = self.clock_w(fe).to(h.dtype)
            h = torch.cat([h[:, :-1], h[:, -1:] + v[:, None, :]], 1)
        if self.experts:
            w = F.softmax(self.router(self.rnorm(h[:, -1])), -1)              # (B,E)
            top, idx = w.topk(2, -1)
            wm = torch.zeros_like(w).scatter(-1, idx, top / top.sum(-1, keepdim=True))
            h = sum(wm[:, i, None, None] * self.run(self.mids[i], h) for i in range(self.experts))
        else:
            h = self.run(self.mid, h)
        if S is not None:
            hn = self.snorm2(h)
            u = self.swrite(S, hn, hn, need_weights=False)[0]
            g = torch.sigmoid(self.sgate(torch.cat([S, u], -1)))
            S = (1 - g) * S + g * u
        return h, S

    def query_index(self, x):
        return (x[:, -1] - self.qbase).clamp(0, NV - 1)
    def answer(self, h, x):
        if self.tie_ans:   # read the answer from the same per-step state head (pointer to the queried slot)
            sl = self.ds(self.norm(h[:, -1])).view(len(h), NV, NVAL)
            q = self.query_index(x)
            return sl[torch.arange(len(h)), q][:, :10]
        return self.ans(self.norm(self.run(self.post, h))[:, -1])
    def answer_state(self, h, x):
        sl = self.ds(self.norm(h[:, -1])).view(len(h), NV, NVAL)
        q = self.query_index(x)
        return sl[torch.arange(len(h)), q][:, :10]

    def _set_clock(self, x):
        if self.clock:
            self._lcount = (x == CH[';']).sum(-1) + 1

    def embed(self, x):
        h = self.emb(x)
        if self.line_enc:
            li = (x == CH[';']).cumsum(-1).clamp(max=self.line_pe.shape[0] - 1)
            h = h + self.line_pe[li] * self.line_scale
        return h

    def forward(self, x, r, win=0, ds_targets=None, ds_w=0.0, collect=False):
        """Returns answer logits (B,10), ds loss (scalar or 0), list of per-iteration query states (if collect).
        win > 0: gradient flows only through the last `win` iterations (earlier ones under no_grad); with ds the
        per-iteration losses of all iterations inside the window are used."""
        self._set_clock(x)
        e = self.run(self.pre, self.embed(x))
        if self.stack:
            h = self.run(self.post, self.run(self.mid, e))
            return self.ans(self.norm(h)[:, -1]), torch.zeros(()), []
        h, ds_loss, qs, nds = e, 0.0, [], 0
        S, y = self.init_slots(len(x)), None
        first_grad = max(0, r - win) if win else 0
        dwin = win or 4
        for it in range(r):
            ctx = torch.enable_grad() if (it >= first_grad and torch.is_grad_enabled()) else torch.no_grad()
            with ctx:
                if it == first_grad and it > 0:
                    h = h.detach()
                    S = S.detach() if S is not None else None
                if self.draft and it > 0 and it % dwin == 0:
                    y = F.softmax(self.answer(h, x), -1)
                h, S = self.step(h, e, S, y, it)
                if collect:
                    qs.append(h[:, -1].detach())
                if ds_targets is not None and ds_w > 0 and it >= first_grad:
                    tgt, Ls = ds_targets
                    tg = tgt[torch.arange(len(x)), torch.minimum(torch.full_like(Ls, it), Ls - 1)]
                    lg = self.ds(self.norm(h[:, -1])).view(-1, NV, NVAL)
                    ds_loss = ds_loss + F.cross_entropy(lg.reshape(-1, NVAL), tg.reshape(-1))
                    nds += 1
        out = self.answer(h, x)
        return out, (ds_loss / nds if nds else torch.zeros(())), qs

    def train_ds(self, x, r, win, st, Ls, ans, ds_w):
        """deep_ds training step with constant memory: iterations are cut into windows of `win`; each window's
        per-iteration state losses are back-propagated at once and h is detached between windows, so EVERY iteration
        gets its own teacher signal (not only the last window). The prelude output is shared through a detached leaf
        whose gradient is accumulated and pushed into the prelude at the end. Returns (answer logits, loss value)."""
        self._set_clock(x)
        Lval = int(Ls[0].item()) if len(Ls) else 0
        eligible = max(1, r - (Lval - 1))
        e = self.run(self.pre, self.embed(x))
        el = e.detach().requires_grad_(True)
        h, tot = el, 0.0
        B = len(x)
        S, y = self.init_slots(B), None
        nwin = (r + win - 1) // win
        for w0 in range(0, r, win):
            loss = 0.0
            for it in range(w0, min(r, w0 + win)):
                h, S = self.step(h, el, S, y, it)
                tg = st[torch.arange(B), torch.minimum(torch.full_like(Ls, it), Ls - 1)]
                lg = self.ds(self.norm(h[:, -1])).view(-1, NV, NVAL)
                loss = loss + ds_w * F.cross_entropy(lg.reshape(-1, NVAL), tg.reshape(-1)) / r
                if self.anytime_w > 0 and it >= Lval - 1:
                    loss = loss + self.anytime_w * F.cross_entropy(self.answer_state(h, x), ans) / eligible
                if self.halt:
                    hl = self.halt_head(self.norm(h[:, -1])).squeeze(-1)
                    loss = loss + 0.5 * F.binary_cross_entropy_with_logits(hl, (it >= Ls - 1).float()) / r
            if w0 + win >= r:                                 # last window: also the answer through the coda
                out = self.answer(h, x)
                loss = loss + F.cross_entropy(out, ans)
            elif self.draft:                                  # (c) every window drafts an answer (deep supervision on y)
                o = self.answer(h, x)
                loss = loss + F.cross_entropy(o, ans) / nwin
                y = F.softmax(o, -1).detach()
            loss.backward()
            tot += float(loss)
            h = h.detach()
            S = S.detach() if S is not None else None
        e.backward(el.grad)
        return out.detach(), tot

    @torch.no_grad()
    def forward_halt(self, x, max_r=32, thr=0.5):
        """adaptive stop: run until the learned halt head says the state is final (all samples), max max_r."""
        self._set_clock(x)
        e = self.run(self.pre, self.embed(x))
        h, S = e, self.init_slots(len(x))
        used = max_r
        for it in range(max_r):
            h, S = self.step(h, e, S, None, it)
            p = torch.sigmoid(self.halt_head(self.norm(h[:, -1]))).squeeze(-1)
            if bool((p > thr).all()):
                used = it + 1
                break
        return self.answer(h, x), used

    @torch.no_grad()
    def probe_states(self, x, r):
        """per-iteration read-out of the variable state at the query position: (r, B, NV) predicted values."""
        self._set_clock(x)
        _, _, qs = self.forward(x, r, collect=True)
        return torch.stack([self.ds(self.norm(q)).view(-1, NV, NVAL).argmax(-1) for q in qs])


EXTRA_MAX = 12
EXTRA_P = 2 / 3
EXTRA_DIST = "geom"


def sample_r(rng, cond, L):
    if cond == "small":
        return rng.randint(1, 3)
    if EXTRA_DIST == "uniform":
        extra = rng.randint(0, EXTRA_MAX)
    elif EXTRA_DIST == "mix":
        if rng.random() < 0.5:
            extra = rng.randint(0, EXTRA_MAX)
        else:
            extra = 0
            while rng.random() < EXTRA_P and extra < EXTRA_MAX:
                extra += 1
    else:
        extra = 0
        while rng.random() < EXTRA_P and extra < EXTRA_MAX:
            extra += 1
    return L + extra


@torch.no_grad()
def evaluate(m, cond, args, dev):
    m.eval()
    rng = random.Random(4321)
    res = {}
    stepL = 1 if args.leval <= 16 else 2
    for L in range(2, args.leval + 1, stepL):
        x, st, Ls, ans = (t.to(dev) for t in batch(rng, args.eval_n, L, L, L))
        extra_rs = [int(v) for v in (args.eval_rs.split(",") if args.eval_rs else [])]
        rs = [1] if cond == "stack" else sorted({1, 2, 4, 8, 16, 24, L, L + 2} | {v for v in extra_rs if v <= args.max_r_eval})
        for r in rs:
            if r > args.max_r_eval:
                continue
            out, _, _ = m(x, r)
            res[f"L{L}_r{r}"] = round(float((out.argmax(-1) == ans).float().mean()), 3)
        if cond != "stack":
            mr = args.max_r_eval
            _, _, qs = m(x, mr, collect=True)
            dq = [float(((qs[i] - qs[i - 1]).norm(dim=-1) / qs[i].norm(dim=-1).clamp_min(1e-6)).mean()) for i in range(1, mr)]
            stop = next((i + 1 for i, v in enumerate(dq) if v < args.tol), mr)
            out, _, _ = m(x, stop)
            res[f"L{L}_adapt"] = round(float((out.argmax(-1) == ans).float().mean()), 3)
            res[f"L{L}_adapt_r"] = stop
            if args.halt:
                oh, used = m.forward_halt(x, mr, 0.5)
                res[f"L{L}_halt"] = round(float((oh.argmax(-1) == ans).float().mean()), 3)
                res[f"L{L}_halt_r"] = used
            if (cond == "deep_ds" or args.probe) and L <= args.probe_max_l:
                ps = m.probe_states(x, max(L, 1))           # iteration i vs ground truth after line i
                acc = [round(float((ps[i] == st[:, min(i, L - 1)]).float().mean()), 3) for i in range(L)]
                res[f"L{L}_probe"] = acc
    m.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=["small", "deep", "deep_ds", "stack"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--max-steps", type=int, default=10 ** 9)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--prelude", default="DA")
    ap.add_argument("--core", default="DA")
    ap.add_argument("--coda", default="D")
    ap.add_argument("--stack", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lmin", type=int, default=2)
    ap.add_argument("--lmax", type=int, default=8)
    ap.add_argument("--leval", type=int, default=14)
    ap.add_argument("--win", type=int, default=4)
    ap.add_argument("--ds-w", type=float, default=1.0)
    ap.add_argument("--curriculum", action="store_true", help="start at L<=3, raise lmax when train acc > --cur-thr")
    ap.add_argument("--cur-thr", type=float, default=0.9)
    ap.add_argument("--tie-ans", action="store_true", help="answer is read from the per-step state head at the queried slot")
    ap.add_argument("--err-curric", action="store_true", help="sample program length L by current error rate (error-driven curriculum)")
    ap.add_argument("--extra-max", type=int, default=12, help="max extra iterations beyond L (fixed-point training length)")
    ap.add_argument("--extra-dist", default="geom", choices=["geom", "uniform", "mix"], help="distribution of extra iterations beyond L")
    ap.add_argument("--anytime-w", type=float, default=0.0, help="weight of anytime answer loss at iterations >= L-1")
    ap.add_argument("--clock", action="store_true", help="add input-derived clock (remaining lines = Lcnt - it) to query state")
    ap.add_argument("--max-r-eval", type=int, default=64, help="max iteration count used in evaluation")
    ap.add_argument("--eval-rs", default="", help="extra fixed r values for eval, e.g. 32,48")
    ap.add_argument("--probe-max-l", type=int, default=16)
    ap.add_argument("--eval-only", action="store_true", help="load checkpoint and evaluate only (no training)")
    ap.add_argument("--step-enc", action="store_true", help="sinusoidal iteration index added at the query position")
    ap.add_argument("--halt", action="store_true", help="learned stop head (trained when it >= L-1); adaptive eval")
    ap.add_argument("--line-enc", action="store_true", help="sinusoidal line-index embedding from ';' count (length generalization)")
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--slots", type=int, default=0, help="(d) work slots: number of slot vectors (0 = off)")
    ap.add_argument("--draft", action="store_true", help="(c) draft answer fed back each window (TRM-like)")
    ap.add_argument("--world", default="prog", choices=["prog", "graph"], help="graph = (g) reachability search")
    ap.add_argument("--experts", type=int, default=0, help="(e) number of alternative core blocks chosen per iteration")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    global WORLD, NV, NVAL, EXTRA_MAX, EXTRA_DIST
    EXTRA_MAX = args.extra_max
    EXTRA_DIST = args.extra_dist
    if args.world == "graph":                   # node states: 20 possible labels x reachable 0/1
        WORLD, NV, NVAL = "graph", 26, 2
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    dev = args.device
    out = os.path.join(args.out, args.cond + (f"_k{args.slots}" if args.slots else "") + ("_draft" if args.draft else "") + (f"_e{args.experts}" if args.experts else "")
                       + ("_graph" if args.world == "graph" else "")
                       + (f"_s{args.seed}" if args.seed else ""))
    os.makedirs(out, exist_ok=True)
    m = Model(args.d, args.heads, args.prelude, args.core, args.coda, args.stack if args.cond == "stack" else 0,
              args.slots, args.draft, args.experts, args.tie_ans, args.step_enc, args.halt, args.line_enc,
              args.clock, args.anytime_w).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    ck = os.path.join(out, "ckpt.pt")
    step, elapsed, lmax = 0, 0.0, (3 if args.curriculum else args.lmax)
    acc_ema = torch.full((65,), 0.5)
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        if s.get("final"):
            print("already finished"); return
        m.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        step, elapsed, lmax = s["step"], s["elapsed"], s.get("lmax", lmax)
        if "acc_ema" in s:
            acc_ema = torch.tensor(s["acc_ema"])
        print(f"resumed at {step}", flush=True)
    if args.eval_only:
        ev = evaluate(m, args.cond, args, dev)
        print(json.dumps({"eval_only": ev}), flush=True)
        return
    rng = random.Random(args.seed * 1000 + step)
    log = open(os.path.join(out, "log.jsonl"), "a")
    if step == 0:
        log.write(json.dumps({"args": vars(args), "params": sum(p.numel() for p in m.parameters())}) + "\n")
    print(f"{args.cond}: {sum(p.numel() for p in m.parameters())/1e6:.2f}M params", flush=True)
    stop = []
    import signal
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    if dev.startswith("cuda"):
        from iyafai.softstart import ramp
        ramp(dev)

    def save(final=False):
        torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "step": step, "elapsed": time.time() - t0 - paused_shift,
                    "lmax": lmax, "acc_ema": acc_ema.tolist(), "final": final}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)

    t0, last_save, accs, losses = time.time() - elapsed, time.time(), [], []
    paused_shift, t_prev = 0.0, time.time()
    while time.time() - t0 - paused_shift < args.minutes * 60 and step < args.max_steps and not stop:
        frac = (time.time() - t0) / (args.minutes * 60)
        lr = args.lr * min(1.0, (step + 1) / 300) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(frac, 1))))
        for g in opt.param_groups:
            g["lr"] = lr
        if args.err_curric:                                  # human-like: spend more batches on lengths we still fail
            cand = list(range(args.lmin, lmax + 1))
            ws = [max(0.05, 1.0 - float(acc_ema[L])) for L in cand]
            L = rng.choices(cand, weights=ws)[0]
        else:
            L = rng.randint(args.lmin, lmax)                 # one L per batch: r follows it
        x, st, Ls, ans = (t.to(dev) for t in batch(rng, args.batch, L, L, L))
        r = sample_r(rng, args.cond, L)
        win = 0 if args.cond in ("small", "stack") else args.win
        opt.zero_grad(set_to_none=True)
        if args.cond == "deep_ds":
            out_, lv = m.train_ds(x, r, args.win, st, Ls, ans, args.ds_w)
        else:
            out_, _, _ = m(x, r, win=win)
            loss = F.cross_entropy(out_, ans)
            loss.backward()
            lv = float(loss)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        step += 1
        bacc = float((out_.argmax(-1) == ans).float().mean())
        acc_ema[L] = 0.9 * acc_ema[L] + 0.1 * bacc
        accs.append(bacc); losses.append(lv)
        if step % 100 == 0:
            a = sum(accs[-100:]) / len(accs[-100:])
            rec = {"step": step, "min": round((time.time() - t0) / 60, 1), "loss": round(sum(losses[-100:]) / 100, 4),
                   "acc": round(a, 3), "lmax": lmax, "lr": round(lr, 6)}
            if args.curriculum and a > args.cur_thr and lmax < args.lmax:
                lmax += 1
            print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if step % args.eval_every == 0:
            ev = evaluate(m, args.cond, args, dev)
            log.write(json.dumps({"step": step, "eval": ev}) + "\n"); log.flush()
            print({k: v for k, v in ev.items() if "probe" not in k}, flush=True)
        if time.time() - last_save > 300:
            save(); last_save = time.time()
        now = time.time()
        if now - t_prev > 120:               # SIGSTOP (gamewatch) / sleep: do not count the pause
            paused_shift += (now - t_prev) - 1
        t_prev = now
    if stop:
        save(); print("stopped by signal"); sys.exit(143)
    ev = evaluate(m, args.cond, args, dev)
    log.write(json.dumps({"step": step, "final": ev}) + "\n"); log.flush()
    print(json.dumps({"final": ev}), flush=True)
    save(final=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
