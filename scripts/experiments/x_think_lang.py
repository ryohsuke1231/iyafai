"""X-THINK-LANG (2026-12-21): latent-think register workbench for natural-language instruction sequences.

Input: lines of English or Japanese arithmetic instructions, e.g.
  EN: "set x to 3; add 4 to x; copy x to y; add y to x; multiply x by 2; ..."
  JA: "xを3にする; xに4を足す; xをyにコピーする; xにyを足す; xを2倍する; ..."
Working state: two registers x,y with probability distributions over 0..9 (mod 10). A shared gated residual
transition reads the next line from a char-GRU-encoded line memory (pointer advances one line per think step; END
sentinel after the last line), attends to both registers, and updates them. Trace supervision on both registers at
every step, answer loss on register x after program end, and a halt head supervised to fire when END is read.
Train only on L<=8; evaluate L up to 64, r-scaling, and adaptive halt.

  PYTHONPATH=src python scripts/x_think_lang.py --out artifacts/v7/xthinklang --steps 6000 --batch 256 --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TEMPLATES = {
    "en": {
        "set": lambda r, c: f"set {r} to {c}",
        "add": lambda r, c: f"add {c} to {r}",
        "sub": lambda r, c: f"subtract {c} from {r}",
        "mul": lambda r, c: f"multiply {r} by {c}",
        "copy": lambda r, d: f"copy {r} to {d}",
        "addv": lambda r, d: f"add {d} to {r}",
    },
    "ja": {
        "set": lambda r, c: f"{r}を{c}にする",
        "add": lambda r, c: f"{r}に{c}を足す",
        "sub": lambda r, c: f"{r}から{c}を引く",
        "mul": lambda r, c: f"{r}を{c}倍する",
        "copy": lambda r, d: f"{r}を{d}にコピーする",
        "addv": lambda r, d: f"{r}に{d}を足す",
    },
}
REGS = ["x", "y"]
MAXLEN = 32


def build_char_vocab():
    chars = set()
    for lang in TEMPLATES.values():
        for f in lang.values():
            for r in REGS:
                for c in list(map(str, range(10))) + REGS:
                    try:
                        s = f(r, c)
                    except Exception:
                        s = f(c, r)
                    chars |= set(s)
    chars |= set("0123456789 xy")
    return {c: i + 1 for i, c in enumerate(sorted(chars))}


CHV = build_char_vocab()


def enc_line(s, maxlen=MAXLEN):
    ids = [CHV[c] for c in s][:maxlen]
    return ids + [0] * (maxlen - len(ids))


def gen_program(rng, L, lang=None):
    lang = lang or rng.choice(["en", "ja"])
    T = TEMPLATES[lang]
    states, lines = [], []
    c = rng.randrange(10)
    x, y = c, None
    lines.append(T["set"]("x", c)); states.append((x, y))
    for t in range(1, L):
        defined = ["x"] + (["y"] if y is not None else [])
        kinds = ["set"] + (["add", "sub", "mul"] if defined else [])
        if y is not None:
            kinds += ["copy", "addv"]
        k = rng.choice(kinds)
        c = rng.randrange(10)
        if k == "set":
            r = rng.choice(REGS)
            if r == "x": x = c
            else: y = c
            lines.append(T["set"](r, c))
        elif k in ("add", "sub", "mul"):
            r = rng.choice(defined)
            cur = x if r == "x" else y
            if k == "add": nv = (cur + c) % 10
            elif k == "sub": nv = (cur - c) % 10
            else: nv = (cur * c) % 10
            if r == "x": x = nv
            else: y = nv
            lines.append(T[k](r, c))
        elif k == "copy":
            s_ = rng.choice(defined); d = "y" if s_ == "x" else "x"
            val = x if s_ == "x" else y
            if d == "x": x = val
            else: y = val
            lines.append(T["copy"](s_, d))
        else:  # addv (y is defined)
            r = rng.choice(REGS); d = "y" if r == "x" else "x"
            vr = x if r == "x" else y; vd = x if d == "x" else y
            nv = (vr + vd) % 10
            if r == "x": x = nv
            else: y = nv
            lines.append(T["addv"](r, d))
        states.append((x, y))
    return lines, states, lang

def make_batch(rng, B, L=None, lmin=2, lmax=8):
    exs = [gen_program(rng, L if L is not None else rng.randint(lmin, lmax)) for _ in range(B)]
    maxL = max(len(e[0]) for e in exs)
    line_ids = torch.zeros(B, maxL, MAXLEN, dtype=torch.long)
    tg = torch.full((B, maxL, 2), 10, dtype=torch.long)
    Ls = torch.tensor([len(e[0]) for e in exs], dtype=torch.long)
    for i, (lines, states, lang) in enumerate(exs):
        for t, ln in enumerate(lines):
            line_ids[i, t] = torch.tensor(enc_line(ln))
            for r in range(2):
                tg[i, t, r] = 10 if states[t][r] is None else states[t][r]
        # pad targets with final state (x) / undefined y
        if len(lines) < maxL:
            tg[i, len(lines):] = tg[i, len(lines) - 1]
    ans = tg[torch.arange(B), Ls - 1, 0].clone()
    return line_ids, tg, Ls, ans


class ThinkLang(nn.Module):
    def __init__(self, emb=32, enc=64, hid=256, nval=10):
        super().__init__()
        self.emb = nn.Embedding(len(CHV) + 1, emb, padding_idx=0)
        self.gru = nn.GRU(emb, enc, batch_first=True)
        self.end_emb = nn.Parameter(torch.randn(enc) * 0.02)
        self.reg_emb = nn.Embedding(2, 16)
        self.hid = hid; self.nval = nval
        self.update = nn.Sequential(
            nn.Linear(enc + 16 + 2 * nval, hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.SiLU(),
            nn.Linear(hid, nval + 1),  # nval value logits + 1 gate logit
        )
        self.halt = nn.Sequential(nn.Linear(enc + 2 * nval, hid // 2), nn.SiLU(), nn.Linear(hid // 2, 1))

    def encode(self, line_ids):
        B, L, M = line_ids.shape
        e = self.emb(line_ids.reshape(B * L, M))
        _, h = self.gru(e)
        return h[-1].view(B, L, -1)

    def init_state(self, B, dev):
        s = torch.zeros(B, 2, self.nval, device=dev)
        s[:, :, 10 % self.nval] = 1.0  # uniform? use undefined=10 not available; use uniform-ish one-hot 0
        s.fill_(1.0 / self.nval)
        return s

    def step(self, E, state, t):
        B, L, enc = E.shape
        et = E[:, t] if t < L else self.end_emb.to(E.dtype)[None].expand(B, -1)
        re = self.reg_emb(torch.arange(2, device=E.device))[None].expand(B, -1, -1).to(state.dtype)
        sflat = state.reshape(B, 1, -1).expand(B, 2, -1)
        inp = torch.cat([et[:, None].expand(B, 2, -1).to(state.dtype), re, sflat], -1)
        raw = self.update(inp)                             # [B,2,nval+1]
        logits = raw[..., :self.nval]
        gate = torch.sigmoid(raw[..., self.nval:])         # [B,2,1]
        cand = F.softmax(logits, -1)
        new_state = gate * cand + (1 - gate) * state
        return new_state, logits, et

    def forward_train(self, line_ids, tg, Ls):
        B = line_ids.shape[0]
        E = self.encode(line_ids)
        Lmax = int(Ls.max().item())
        rmax = Lmax + 1
        state = self.init_state(B, line_ids.device)
        steps = []
        for t in range(rmax):
            state, logits, et = self.step(E, state, t)
            steps.append((state, logits, et))
        return steps, E

    @torch.no_grad()
    def forward_eval(self, line_ids, r):
        B = line_ids.shape[0]
        E = self.encode(line_ids)
        state = self.init_state(B, line_ids.device)
        for t in range(r):
            state, logits, et = self.step(E, state, t)
        return state[:, 0]                                  # x distribution

    @torch.no_grad()
    def forward_halt(self, line_ids, max_r=80, thr=0.5):
        B = line_ids.shape[0]
        E = self.encode(line_ids)
        state = self.init_state(B, line_ids.device)
        done = torch.zeros(B, dtype=torch.bool, device=line_ids.device)
        out = torch.zeros(B, self.nval, device=line_ids.device)
        for t in range(max_r):
            state, logits, et = self.step(E, state, t)
            ph = torch.sigmoid(self.halt(torch.cat([et.to(state.dtype), state.reshape(B, -1)], -1))).squeeze(-1)
            newly = (~done) & (ph > thr)
            if newly.any():
                out[newly] = state[newly, 0]
                done |= newly
            if done.all():
                return out, t + 1
        out[~done] = state[~done, 0]
        return out, max_r


@torch.no_grad()
def evaluate(m, n=200, seed=1234):
    m.eval(); dev = next(m.parameters()).device; rng = random.Random(seed)
    res = {}
    for L in [2, 4, 8, 12, 16, 24, 32, 48, 64]:
        lids, tg, Ls, ans = [t.to(dev) for t in make_batch(rng, n, L=L)]
        d = m.forward_eval(lids, L)
        acc = float((d.argmax(-1) == ans).float().mean())
        dh, used = m.forward_halt(lids, max_r=min(80, L + 8))
        acch = float((dh.argmax(-1) == ans).float().mean())
        res[str(L)] = {"ans": round(acc, 4), "ans_halt": round(acch, 4), "halt_r": int(used)}
    m.train()
    return res


@torch.no_grad()
def eval_r_scaling(m, L, n=200, seed=1234):
    m.eval(); dev = next(m.parameters()).device; rng = random.Random(seed)
    lids, tg, Ls, ans = [t.to(dev) for t in make_batch(rng, n, L=L)]
    out = {}
    for r in [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]:
        d = m.forward_eval(lids, r)
        out[str(r)] = round(float((d.argmax(-1) == ans).float().mean()), 4)
    m.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/v7/xthinklang")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lmax", type=int, default=8)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--enc", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=1500)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    dev = torch.device(a.device); rng = random.Random(a.seed)
    m = ThinkLang(enc=a.enc, hid=a.hid).to(dev)
    print("params", sum(p.numel() for p in m.parameters()) / 1e3, flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    t0 = time.time(); log = open(os.path.join(a.out, "log.jsonl"), "w"); ck = os.path.join(a.out, "ckpt.pt")
    for step in range(1, a.steps + 1):
        lids, tg, Ls, ans = [t.to(dev) for t in make_batch(rng, a.batch, lmin=2, lmax=a.lmax)]
        steps, E = m.forward_train(lids, tg, Ls)
        B = lids.shape[0]
        st_loss = 0.0; nst = 0; ans_loss = 0.0; nans = 0; halt_loss = 0.0; nh = 0
        for t, (state, logits, et) in enumerate(steps):
            valid = (t < Ls)
            if valid.any():
                tgt = tg[valid, t]
                mask = tgt < 10
                if mask.any():
                    ce = F.cross_entropy(logits[valid].reshape(-1, 10), tgt.clamp(max=9).reshape(-1), reduction="none")
                    st_loss = st_loss + (ce * mask.reshape(-1).float()).sum()
                    nst += int(mask.sum())
            reg = Ls <= t
            if reg.any():
                ans_loss = ans_loss + F.cross_entropy(state[reg, 0], ans[reg], reduction="sum"); nans += int(reg.sum())
                # keep the final register state fixed after END
                fidx = (Ls[reg] - 1)
                tgt = tg[reg, fidx]
                mask = tgt < 10
                if mask.any():
                    ce = F.cross_entropy(logits[reg].reshape(-1, 10), tgt.clamp(max=9).reshape(-1), reduction="none")
                    st_loss = st_loss + 0.5 * (ce * mask.reshape(-1).float()).sum()
                    nst += int(mask.sum()) * 0.5
            target = (t >= Ls).float()
            ph = m.halt(torch.cat([et.to(state.dtype), state.reshape(B, -1)], -1)).squeeze(-1)
            halt_loss = halt_loss + F.binary_cross_entropy_with_logits(ph, target, reduction="sum"); nh += B
        loss = st_loss / max(nst, 1) + ans_loss / max(nans, 1) + 0.3 * halt_loss / max(nh, 1)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            rec = {"step": step, "min": round((time.time() - t0) / 60, 2), "loss": round(float(loss), 4),
                   "st": round(float(st_loss) / max(nst, 1), 4), "ans": round(float(ans_loss) / max(nans, 1), 4),
                   "halt": round(float(halt_loss) / max(nh, 1), 4)}
            print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if step % a.eval_every == 0:
            ev = evaluate(m)
            rec = {"step": step, "eval": ev}
            print("EVAL", step, {k: (v["ans"], v["ans_halt"], v["halt_r"]) for k, v in ev.items()}, flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            torch.save({"model": m.state_dict(), "args": vars(a), "step": step}, ck)
    ev = evaluate(m)
    rs = {str(L): eval_r_scaling(m, L) for L in [8, 16, 32, 64]}
    final = {"step": a.steps, "final": ev, "r_scaling": rs, "params": sum(p.numel() for p in m.parameters()),
             "min": round((time.time() - t0) / 60, 2)}
    json.dump(final, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print(json.dumps(final, indent=1), flush=True)
    torch.save({"model": m.state_dict(), "args": vars(a), "step": a.steps}, ck)


if __name__ == "__main__":
    main()
