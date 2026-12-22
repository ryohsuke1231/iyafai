"""X-THINK-LANG2 (2026-12-21): harder latent-think register workbench.

3 registers (x,y,z), mod 10, English/Japanese paraphrases randomly mixed *within* a program.
Learns only L=2..8; evaluates L up to 64, r-scaling, halt-at-end, and per-language/pure-vs-mixed splits.

  PYTHONPATH=src python scripts/x_think_lang2.py --out artifacts/v7/xthinklang_B --steps 6000 --batch 256 --device cuda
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

REGS = ["x", "y", "z"]
NREG = 3
NVAL = 10
UNDEF = NVAL  # target index 10 = undefined (masked from loss)

TEMPLATES = {
    "en": {
        "set": [lambda r, c: f"set {r} to {c}", lambda r, c: f"let {r} be {c}", lambda r, c: f"{r} becomes {c}"],
        "add": [lambda r, c: f"add {c} to {r}", lambda r, c: f"increase {r} by {c}", lambda r, c: f"{r} plus {c}"],
        "sub": [lambda r, c: f"subtract {c} from {r}", lambda r, c: f"decrease {r} by {c}", lambda r, c: f"{r} minus {c}"],
        "mul": [lambda r, c: f"multiply {r} by {c}", lambda r, c: f"times {r} by {c}", lambda r, c: f"{r} times {c}"],
        "copy": [lambda r, d: f"copy {r} to {d}", lambda r, d: f"set {d} to {r}", lambda r, d: f"{d} becomes {r}"],
        "addv": [lambda r, d: f"add {d} to {r}", lambda r, d: f"increase {r} by {d}", lambda r, d: f"{r} plus {d}"],
    },
    "ja": {
        "set": [lambda r, c: f"{r}を{c}にする", lambda r, c: f"{r}は{c}にする", lambda r, c: f"{r}を{c}に設定"],
        "add": [lambda r, c: f"{r}に{c}を足す", lambda r, c: f"{r}に{c}を加える", lambda r, c: f"{r}を{c}増やす"],
        "sub": [lambda r, c: f"{r}から{c}を引く", lambda r, c: f"{r}を{c}減らす", lambda r, c: f"{r}から{c}を除く"],
        "mul": [lambda r, c: f"{r}を{c}倍する", lambda r, c: f"{r}に{c}を掛ける", lambda r, c: f"{r}を{c}倍"],
        "copy": [lambda r, d: f"{r}を{d}にコピーする", lambda r, d: f"{d}を{r}にする", lambda r, d: f"{d}を{r}と同じにする"],
        "addv": [lambda r, d: f"{r}に{d}を足す", lambda r, d: f"{r}に{d}を加える", lambda r, d: f"{r}を{d}だけ増やす"],
    },
}
MAXLEN = 36


def build_char_vocab():
    chars = set("0123456789 xyz")
    for lang in TEMPLATES.values():
        for fs in lang.values():
            f = fs[0]
            for r in REGS:
                for c in list(map(str, range(10))) + REGS:
                    for fn in fs:
                        chars |= set(fn(r, c))
    return {c: i + 1 for i, c in enumerate(sorted(chars))}


CHV = build_char_vocab()


def enc_line(s, maxlen=MAXLEN):
    ids = [CHV[c] for c in s][:maxlen]
    return ids + [0] * (maxlen - len(ids))


def gen_program(rng, L, lang_mode="mixed"):
    lines, states = [], []
    vals = {"x": None, "y": None, "z": None}
    c = rng.randrange(NVAL)
    vals["x"] = c
    l = "en" if lang_mode == "en" else "ja" if lang_mode == "ja" else rng.choice(["en", "ja"])
    lines.append(rng.choice(TEMPLATES[l]["set"])("x", c)); states.append(tuple(vals[r] for r in REGS))
    for t in range(1, L):
        defined = [r for r in REGS if vals[r] is not None]
        kinds = ["set"] + (["add", "sub", "mul"] if defined else [])
        if len(defined) >= 2:
            kinds += ["copy", "addv", "addv"]
        k = rng.choice(kinds)
        c = rng.randrange(NVAL)
        if k == "set":
            r = rng.choice(REGS)
            vals[r] = c
            line = rng.choice(TEMPLATES[rng.choice(["en", "ja"])]["set"])(r, c)
        elif k in ("add", "sub", "mul"):
            r = rng.choice(defined)
            cur = vals[r]
            nv = (cur + c) % NVAL if k == "add" else (cur - c) % NVAL if k == "sub" else (cur * c) % NVAL
            vals[r] = nv
            l = "en" if lang_mode == "en" else "ja" if lang_mode == "ja" else rng.choice(["en", "ja"])
            line = rng.choice(TEMPLATES[l][k])(r, c)
        elif k == "copy":
            s_ = rng.choice(defined); d = rng.choice([r for r in REGS if r != s_])
            vals[d] = vals[s_]
            l = "en" if lang_mode == "en" else "ja" if lang_mode == "ja" else rng.choice(["en", "ja"])
            line = rng.choice(TEMPLATES[l]["copy"])(s_, d)
        else:  # addv
            r = rng.choice(defined); d = rng.choice([q for q in defined if q != r])
            vals[r] = (vals[r] + vals[d]) % NVAL
            l = "en" if lang_mode == "en" else "ja" if lang_mode == "ja" else rng.choice(["en", "ja"])
            line = rng.choice(TEMPLATES[l]["addv"])(r, d)
        lines.append(line); states.append(tuple(vals[r] for r in REGS))
    return lines, states


def make_batch(rng, B, L=None, lmin=2, lmax=8, lang_mode="mixed"):
    exs = [gen_program(rng, L if L is not None else rng.randint(lmin, lmax), lang_mode) for _ in range(B)]
    maxL = max(len(e[0]) for e in exs)
    line_ids = torch.zeros(B, maxL, MAXLEN, dtype=torch.long)
    tg = torch.full((B, maxL, NREG), UNDEF, dtype=torch.long)
    Ls = torch.tensor([len(e[0]) for e in exs], dtype=torch.long)
    for i, (lines, states) in enumerate(exs):
        for t, ln in enumerate(lines):
            line_ids[i, t] = torch.tensor(enc_line(ln))
            for r in range(NREG):
                tg[i, t, r] = UNDEF if states[t][r] is None else states[t][r]
        if len(lines) < maxL:
            tg[i, len(lines):] = tg[i, len(lines) - 1]
    ans = tg[torch.arange(B), Ls - 1, 0].clone()
    return line_ids, tg, Ls, ans


class ThinkLang2(nn.Module):
    def __init__(self, emb=32, enc=64, hid=256):
        super().__init__()
        self.emb = nn.Embedding(len(CHV) + 1, emb, padding_idx=0)
        self.gru = nn.GRU(emb, enc, batch_first=True)
        self.end_emb = nn.Parameter(torch.randn(enc) * 0.02)
        self.reg_emb = nn.Embedding(NREG, 16)
        self.hid = hid
        # shared transition sees the full register vector (coupling copies / addv)
        self.update = nn.Sequential(
            nn.Linear(enc + 16 + NREG * NVAL, hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.SiLU(),
            nn.Linear(hid, NVAL + 1),
        )
        self.halt = nn.Sequential(nn.Linear(enc + NREG * NVAL, hid // 2), nn.SiLU(), nn.Linear(hid // 2, 1))

    def encode(self, line_ids):
        B, L, M = line_ids.shape
        e = self.emb(line_ids.reshape(B * L, M))
        _, h = self.gru(e)
        return h[-1].view(B, L, -1)

    def init_state(self, B, dev):
        s = torch.empty(B, NREG, NVAL, device=dev)
        s.fill_(1.0 / NVAL)
        return s

    def step(self, E, state, t):
        B, L, enc = E.shape
        et = E[:, t] if t < L else self.end_emb.to(E.dtype)[None].expand(B, -1)
        re = self.reg_emb(torch.arange(NREG, device=E.device))[None].expand(B, -1, -1).to(state.dtype)
        sflat = state.reshape(B, 1, -1).expand(B, NREG, -1)
        inp = torch.cat([et[:, None].expand(B, NREG, -1).to(state.dtype), re, sflat], -1)
        raw = self.update(inp)
        logits = raw[..., :NVAL]
        gate = torch.sigmoid(raw[..., NVAL:])
        cand = F.softmax(logits, -1)
        return gate * cand + (1 - gate) * state, logits, et

    def forward_train(self, line_ids, tg, Ls):
        B = line_ids.shape[0]
        E = self.encode(line_ids)
        Lmax = int(Ls.max().item())
        state = self.init_state(B, line_ids.device)
        steps = []
        for t in range(Lmax + 1):
            state, logits, et = self.step(E, state, t)
            steps.append((state, logits, et))
        return steps

    @torch.no_grad()
    def forward_eval(self, line_ids, r):
        B = line_ids.shape[0]
        E = self.encode(line_ids)
        state = self.init_state(B, line_ids.device)
        for t in range(r):
            state, logits, et = self.step(E, state, t)
        return state[:, 0]

    @torch.no_grad()
    def forward_halt(self, line_ids, max_r=80, thr=0.5):
        B = line_ids.shape[0]
        E = self.encode(line_ids)
        state = self.init_state(B, line_ids.device)
        done = torch.zeros(B, dtype=torch.bool, device=line_ids.device)
        out = torch.zeros(B, NVAL, device=line_ids.device)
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
def evaluate(m, n=160, seed=1234, lang_mode="mixed"):
    m.eval(); dev = next(m.parameters()).device; rng = random.Random(seed)
    res = {}
    for L in [2, 4, 8, 12, 16, 24, 32, 48, 64]:
        lids, tg, Ls, ans = [t.to(dev) for t in make_batch(rng, n, L=L, lang_mode=lang_mode)]
        d = m.forward_eval(lids, L)
        acc = float((d.argmax(-1) == ans).float().mean())
        dh, used = m.forward_halt(lids, max_r=min(80, L + 8))
        acch = float((dh.argmax(-1) == ans).float().mean())
        res[str(L)] = {"ans": round(acc, 4), "ans_halt": round(acch, 4), "halt_r": int(used)}
    m.train()
    return res


@torch.no_grad()
def eval_r_scaling(m, L, n=160, seed=1234):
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
    ap.add_argument("--out", default="artifacts/v7/xthinklang_B")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lmax", type=int, default=8)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--enc", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    dev = torch.device(a.device); rng = random.Random(a.seed)
    m = ThinkLang2(enc=a.enc, hid=a.hid).to(dev)
    print("params", sum(p.numel() for p in m.parameters()) / 1e3, flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    t0 = time.time(); log = open(os.path.join(a.out, "log.jsonl"), "w"); ck = os.path.join(a.out, "ckpt.pt")
    for step in range(1, a.steps + 1):
        lids, tg, Ls, ans = [t.to(dev) for t in make_batch(rng, a.batch, lmin=2, lmax=a.lmax)]
        steps = m.forward_train(lids, tg, Ls)
        B = lids.shape[0]
        st_loss = 0.0; nst = 0.0; ans_loss = 0.0; nans = 0; halt_loss = 0.0; nh = 0
        for t, (state, logits, et) in enumerate(steps):
            valid = (t < Ls)
            if valid.any():
                tgt = tg[valid, t]
                mask = tgt < NVAL
                if mask.any():
                    ce = F.cross_entropy(logits[valid].reshape(-1, NVAL), tgt.clamp(max=NVAL - 1).reshape(-1), reduction="none")
                    st_loss = st_loss + (ce * mask.reshape(-1).float()).sum()
                    nst += float(mask.sum())
            reg = Ls <= t
            if reg.any():
                ans_loss = ans_loss + F.cross_entropy(state[reg, 0], ans[reg], reduction="sum"); nans += int(reg.sum())
                fidx = Ls[reg] - 1
                tgt = tg[reg, fidx]
                mask = tgt < NVAL
                if mask.any():
                    ce = F.cross_entropy(logits[reg].reshape(-1, NVAL), tgt.clamp(max=NVAL - 1).reshape(-1), reduction="none")
                    st_loss = st_loss + 0.5 * (ce * mask.reshape(-1).float()).sum()
                    nst += 0.5 * float(mask.sum())
            target = (t >= Ls).float()
            ph = m.halt(torch.cat([et.to(state.dtype), state.reshape(B, -1)], -1)).squeeze(-1)
            halt_loss = halt_loss + F.binary_cross_entropy_with_logits(ph, target, reduction="sum"); nh += B
        loss = st_loss / max(nst, 1.0) + ans_loss / max(nans, 1) + 0.3 * halt_loss / max(nh, 1)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            rec = {"step": step, "min": round((time.time() - t0) / 60, 2), "loss": round(float(loss), 4),
                   "st": round(float(st_loss) / max(nst, 1.0), 4), "ans": round(float(ans_loss) / max(nans, 1), 4),
                   "halt": round(float(halt_loss) / max(nh, 1), 4)}
            print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if step % a.eval_every == 0:
            ev = evaluate(m)
            rec = {"step": step, "eval": ev}
            print("EVAL", step, {k: (v["ans"], v["ans_halt"], v["halt_r"]) for k, v in ev.items()}, flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            torch.save({"model": m.state_dict(), "args": vars(a), "step": step}, ck)
    ev = evaluate(m)
    ev_ja = evaluate(m, seed=77, lang_mode="ja")
    ev_en = evaluate(m, seed=78, lang_mode="en")
    rs = {str(L): eval_r_scaling(m, L) for L in [8, 16, 32, 64]}
    final = {"step": a.steps, "final": ev, "final_ja": ev_ja, "final_en": ev_en, "r_scaling": rs,
             "params": sum(p.numel() for p in m.parameters()), "min": round((time.time() - t0) / 60, 2)}
    json.dump(final, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print(json.dumps(final, indent=1), flush=True)
    torch.save({"model": m.state_dict(), "args": vars(a), "step": a.steps}, ck)


if __name__ == "__main__":
    main()
