"""X-TRACE v3 (12-23): latent interpreter with a program counter, for Python with for-loops (THINK_MECHANISMS §4.2, §14).

Programs: straight-line statements plus `for i in range(k):` blocks (k = 1..4, 1-2 indented body lines). The workbench runs one
latent step per EXECUTED statement: a pointer (attention over the line encodings) chooses the line to execute, the ALU (generic
char-position values, as in x_trace.py) updates the slots, and a pointer head predicts the next line. Supervision per executed
step: the line index (pointer) and all slot values (trace). The loop variable is an extra slot. Halts on the END row.

  python scripts/v9/x_trace_loop.py --reader char --device cpu --out runs/v9/xtl_char
  python scripts/v9/x_trace_loop.py --reader body --model ~/hf/Qwen3.5-0.8B --out runs/v9/xtl_body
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x_trace as XT  # noqa: E402

NV = 3                      # user variables
NSLOT = NV + 1              # + loop variable slot
NPOS, NCH, MAXV = XT.NPOS, XT.NCH, XT.MAXV
MAXSTEPS = 40
CTL = False                 # X-TRACE-CTL (12-25): extra supervised countdown slot '@rem' read by the pointer


def gen_program(rng, nstmt, split):
    """returns names (NSLOT, last = loop var), lines, exec list of (line_idx, state after), query"""
    if split == "train" and XT.RAND_NAMES:
        names = []
        while len(names) < NV:
            n = XT.rand_name(rng)
            if n not in names:
                names.append(n)
    else:
        pool = XT.POOL_B if split == "novel" else XT.POOL_A
        names = rng.sample(pool, NV)
    lv = rng.choice(["i", "j", "k"]) if split != "novel" else rng.choice(["t", "idx", "step"])
    while lv in names:
        lv = lv + "1"
    allnames = names + [lv] + (['@rem'] if CTL else [])
    for _ in range(200):
        lines, blocks = [], []
        init = {}
        for v in names:                                    # all variables initialised first
            c = rng.randint(0, 9); lines.append((f"{v} = {c}", 0, ("set", v, c)))
        while len(lines) < nstmt:
            if rng.random() < 0.35 and len(lines) <= nstmt - 2:
                k = rng.randint(1, 4); lines.append((f"for {lv} in range({k}):", 0, ("for", k)))
                for _ in range(rng.randint(1, 2)):
                    v = rng.choice(names); w = rng.choice(names + [lv])
                    op = rng.choice(["addv", "addc", "addlv"])
                    if op == "addv":
                        lines.append((f"    {v} += {w}", 1, ("addv", v, w)))
                    elif op == "addc":
                        c = rng.randint(1, 9); lines.append((f"    {v} += {c}", 1, ("addc", v, c)))
                    else:
                        lines.append((f"    {v} += {lv}", 1, ("addv", v, lv)))
            else:
                v = rng.choice(names); w = rng.choice(names); c = rng.randint(1, 9)
                op = rng.choice(["addc", "addv", "copy", "mod", "subc"])
                if op == "addc":
                    lines.append((f"{v} += {c}", 0, ("addc", v, c)))
                elif op == "addv":
                    lines.append((f"{v} += {w}", 0, ("addv", v, w)))
                elif op == "copy":
                    lines.append((f"{v} = {w}", 0, ("copy", v, w)))
                elif op == "mod":
                    lines.append((f"{v} = {w} % {c + 1}", 0, ("mod", v, w, c + 1)))
                else:
                    lines.append((f"{v} -= {c}", 0, ("subc", v, c)))
        # execute (statement-level trace; a for header is a step too: it sets the loop variable or exits)
        vals = {n: 0 for n in allnames}; ex = []; ok = True
        pc = 0; loopstate = {}
        while pc < len(lines) and len(ex) < MAXSTEPS:
            text, ind, op = lines[pc]
            if op[0] == "for":
                body_end = pc + 1
                while body_end < len(lines) and lines[body_end][1] == 1:
                    body_end += 1
                it = loopstate.get(pc, -1) + 1
                if it < op[1]:
                    loopstate[pc] = it; vals[lv] = it
                    if CTL: vals['@rem'] = op[1] - it       # iterations left incl. this one
                    ex.append((pc, dict(vals))); pc += 1
                else:
                    if CTL: vals['@rem'] = 0                 # zero -> leave the loop
                    loopstate.pop(pc, None); ex.append((pc, dict(vals))); pc = body_end
                continue
            kind = op[0]
            if kind == "set":
                vals[op[1]] = op[2]
            elif kind == "addc":
                vals[op[1]] += op[2]
            elif kind == "subc":
                vals[op[1]] -= op[2]
            elif kind == "addv":
                vals[op[1]] += vals[op[2]]
            elif kind == "copy":
                vals[op[1]] = vals[op[2]]
            elif kind == "mod":
                vals[op[1]] = vals[op[2]] % op[3]
            if any(not (0 <= x <= MAXV) for x in vals.values()):
                ok = False; break
            ex.append((pc, dict(vals)))
            # end of a loop body -> jump back to the header
            if ind == 1 and (pc + 1 >= len(lines) or lines[pc + 1][1] == 0):
                h = pc
                while lines[h][1] == 1:
                    h -= 1
                pc = h
            else:
                pc += 1
        if ok and len(ex) < MAXSTEPS:
            q = rng.choice(names)
            return allnames, [l[0] for l in lines], [(i, [s[n] for n in allnames]) for i, s in ex], q
    raise RuntimeError("generation failed")


def make_batch(rng, B, n, split, nmin=4, nmax=8):
    exs = [gen_program(rng, n or rng.randint(nmin, nmax), split) for _ in range(B)]
    Lm = max(len(e[1]) for e in exs); Sm = max(len(e[2]) for e in exs)
    ptr = torch.full((B, Sm), Lm, dtype=torch.long)            # Lm = END row
    tg = torch.zeros(B, Sm, NSLOT, NPOS, dtype=torch.long)
    nst = torch.tensor([len(e[2]) for e in exs])
    for b, (names, lines, ex, q) in enumerate(exs):
        for t in range(Sm):
            i, s = ex[min(t, len(ex) - 1)]
            if t < len(ex):
                ptr[b, t] = i
            for j, v in enumerate(s):
                tg[b, t, j] = torch.tensor(XT.digits(v))
    qi = torch.tensor([e[0].index(e[3]) for e in exs])
    ans = torch.stack([tg[b, nst[b] - 1, qi[b]] for b in range(B)])
    progs = [(e[0], e[1], e[3]) for e in exs]
    return progs, ptr, tg, nst, qi, ans


class CharReader(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.emb = nn.Embedding(128, 32, padding_idx=0); self.gru = nn.GRU(32, dim, batch_first=True); self.dim = dim

    def enc(self, strs, M=36):
        ids = torch.zeros(len(strs), M, dtype=torch.long)
        for i, s in enumerate(strs):
            x = [min(ord(ch), 127) or 1 for ch in s][:M]; ids[i, :len(x)] = torch.tensor(x)
        _, h = self.gru(self.emb(ids.to(self.emb.weight.device)))
        return h[-1]

    def forward(self, progs):
        B = len(progs); Lm = max(len(p[1]) for p in progs)
        E = self.enc([p[1][i] if i < len(p[1]) else "" for p in progs for i in range(Lm)]).view(B, Lm, -1)
        K = self.enc([n for p in progs for n in p[0]]).view(B, NSLOT, -1)
        return E, K


class PCWorkbench(nn.Module):
    """pointer over lines (+END row) and slots with generic char values"""

    def __init__(self, din, d=192, hid=256, ptr="abs"):
        super().__init__()
        self.ptr = ptr
        self.lp = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d)); self.kp = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d))
        self.adv = nn.Linear(2 * d, 1)                          # ptr=shift: gate between "advance one line" and "jump by content"
        self.endv = nn.Parameter(torch.randn(d) * 0.02)
        self.pos_line = nn.Embedding(64, d)
        self.q_write = nn.Linear(d, d); self.q_read = nn.Linear(d, 2 * d)
        self.cell = nn.GRUCell(d + 3 * NCH + NPOS + d, hid); self.pos = nn.Embedding(NPOS, NPOS)
        self.h0 = nn.Linear(2 * d, hid); self.out = nn.Linear(hid, NCH + 1)
        self.ctrl = nn.GRUCell(d + NSLOT * NPOS * NCH, d)      # control state: carries "where am I" (loop counters live in slots)
        self.q_ptr = nn.Linear(d, d)
        self.d = d
        if CTL:
            self.remnet = nn.Sequential(nn.Linear(d + NPOS * NCH, hid), nn.SiLU(), nn.Linear(hid, NPOS * NCH + 1))
            self.remp = nn.Linear(NPOS * NCH, d)

    def run(self, E, K, steps, ptr_teacher=None):
        B, L, _ = E.shape; d = self.d; dev = E.device
        Lines = self.lp(E) + (self.pos_line.weight[:L][None] if self.ptr == "abs" else 0)
        Lines = torch.cat([Lines, self.endv[None, None].expand(B, 1, d)], 1)        # [B, L+1, d]
        K = self.kp(K)
        st = torch.zeros(B, NSLOT, NPOS, NCH, device=dev); st[..., 0] = 1.0
        p = torch.zeros(B, L + 1, device=dev); p[:, 0] = 1.0                        # start at line 0
        c = torch.zeros(B, d, device=dev)
        outs, plogs = [], []
        for t in range(steps):
            e = torch.einsum("bl,bld->bd", p, Lines)
            sw = torch.einsum("bd,bsd->bs", self.q_write(e), K) / d ** .5
            if CTL:
                sw = sw.clone(); sw[:, -1] = -1e4                  # generic write never touches the countdown slot
            aw = F.softmax(sw, -1)
            ar = F.softmax(torch.einsum("brd,bsd->brs", self.q_read(e).view(B, 2, d), K) / d ** .5, -1)
            rd = torch.einsum("brs,bspc->brpc", ar, st); own = torch.einsum("bs,bspc->bpc", aw, st)
            kw = torch.einsum("bs,bsd->bd", aw, K)
            h = torch.tanh(self.h0(torch.cat([e, kw], -1))); newv, gates = [], []
            for q in range(NPOS):
                h = self.cell(torch.cat([e, own[:, q], rd[:, 0, q], rd[:, 1, q], self.pos.weight[q][None].expand(B, -1), kw], -1), h)
                o = self.out(h); newv.append(F.softmax(o[:, :NCH], -1)); gates.append(o[:, NCH])
            newv = torch.stack(newv, 1)
            g = torch.sigmoid(torch.stack(gates, 1).mean(1))[:, None, None, None] * aw[:, :, None, None]
            st = g * newv[:, None] + (1 - g) * st
            if CTL:
                ro = st[:, -1]
                o2 = self.remnet(torch.cat([e, ro.reshape(B, -1)], -1))
                cand = F.softmax(o2[:, :-1].view(B, NPOS, NCH), -1); g2 = torch.sigmoid(o2[:, -1])[:, None, None]
                st = torch.cat([st[:, :-1], (g2 * cand + (1 - g2) * ro)[:, None]], 1)
            c = self.ctrl(torch.cat([e, st.reshape(B, -1)], -1), c)
            qp = c + e + (self.remp(st[:, -1].reshape(B, -1)) if CTL else 0)
            logits = torch.einsum("bd,bld->bl", self.q_ptr(qp), Lines) / d ** .5   # next line (or END)
            if self.ptr == "shift":
                # length-generic pointer: mix "advance by one" (shift of the current pointer) with a content jump
                a = torch.sigmoid(self.adv(torch.cat([c, e], -1)))                        # [B,1]
                shifted = torch.cat([torch.zeros(B, 1, device=dev), p[:, :-1]], 1)
                shifted[:, -1] = shifted[:, -1] + p[:, -1]                               # END stays END
                mix = a * shifted + (1 - a) * F.softmax(logits, -1)
                logits = torch.log(mix + 1e-6)
            plogs.append(logits); outs.append(st)
            if ptr_teacher is not None and t + 1 < ptr_teacher.shape[1]:
                p = F.one_hot(ptr_teacher[:, t + 1].clamp(max=L), L + 1).float()      # teacher forcing on the pointer
            else:
                p = F.softmax(logits, -1)
        return outs, plogs


@torch.no_grad()
def evaluate(reader, net, n=128, Ns=(4, 6, 8, 12, 16), tf=False):
    net.eval(); reader.eval(); res = {}
    for split in ("held", "novel"):
        rng = random.Random(777)
        for N in Ns:
            acc = tot = 0; pacc = 0
            for _ in range(n // 32):
                progs, ptr, tg, nst, qi, ans = make_batch(rng, 32, N, split)
                E, K = reader(progs)
                outs, plogs = net.run(E, K, MAXSTEPS, ptr.to(E.device) if tf else None)
                # read the answer at the step where the pointer says END (first time), else at the last step
                P = torch.stack([pl.argmax(-1) for pl in plogs], 1).cpu()            # predicted next-line per step
                Lm = E.shape[1]
                for b in range(len(progs)):
                    ends = (P[b] >= len(progs[b][1])).nonzero().flatten()
                    tstop = int(ends[0]) if len(ends) else MAXSTEPS - 1
                    pv = outs[tstop][b, qi[b]].argmax(-1).cpu()
                    acc += int((pv == ans[b]).all()); tot += 1
                    pacc += int(tstop + 1 == int(nst[b]))
            res[f"{split}_N{N}"] = round(acc / tot, 3); res[f"{split}_N{N}_halt"] = round(pacc / tot, 3)
    net.train(); reader.train(); return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", choices=["char", "body"], default="char")
    ap.add_argument("--model", default=os.path.expanduser("~/hf/Qwen3.5-0.8B"))
    ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True); ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--rand-names", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ptr", choices=["abs", "shift"], default="abs")
    ap.add_argument("--nmax", type=int, default=8)
    ap.add_argument("--ctl", action="store_true", help="X-TRACE-CTL: supervised countdown slot read by the pointer")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); XT.RAND_NAMES = a.rand_names
    global CTL, NSLOT
    if a.ctl:
        CTL = True; NSLOT = NV + 2
    if a.reader == "char":
        reader = CharReader().to(a.device)
    else:
        body = XT.Body(a.model, a.device)
        class R(nn.Module):
            def __init__(s): super().__init__(); s.dim = body.dim
            def forward(s, progs):
                E, K, _ = body([(p[0][:XT.NSLOT], p[1], p[2]) for p in progs]); return E, K
        raise SystemExit("body reader: TODO (name slots differ: NSLOT here = NV+1)")
    net = PCWorkbench(reader.dim, ptr=a.ptr).to(a.device)
    params = list(net.parameters()) + list(reader.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    rng = random.Random(a.seed); t0 = time.time(); log = open(os.path.join(a.out, "log.jsonl"), "a")
    for step in range(1, a.steps + 1):
        progs, ptr, tg, nst, qi, ans = make_batch(rng, a.batch, None, "train", nmax=a.nmax)
        E, K = reader(progs); ptr = ptr.to(a.device); tg = tg.to(a.device)
        S = ptr.shape[1]
        outs, plogs = net.run(E, K, S, ptr)
        Lm = E.shape[1]
        live = (torch.arange(S)[None] < nst[:, None]).to(a.device).float()       # [B,S]
        lv = 0; lp = 0
        for t in range(S):
            nll = F.nll_loss(torch.log(outs[t] + 1e-6).reshape(-1, NCH), tg[:, t].reshape(-1), reduction="none").view(len(progs), -1).mean(1)
            lv = lv + (nll * live[:, t]).sum() / live[:, t].sum().clamp(min=1)
            nxt = ptr[:, t + 1] if t + 1 < S else torch.full_like(ptr[:, 0], Lm)
            nxt = torch.where(torch.arange(len(progs), device=a.device) >= 0, nxt.clamp(max=Lm), nxt)
            nxt = torch.where(t + 1 >= nst.to(a.device), torch.full_like(nxt, Lm), nxt)  # after the last step -> END
            lp = lp + (F.cross_entropy(plogs[t], nxt, reduction="none") * live[:, t]).sum() / live[:, t].sum().clamp(min=1)
        loss = (lv + lp) / S
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        if step % 200 == 0:
            print(f"step {step} loss {loss.item():.4f} {(time.time() - t0) / step:.3f}s/step", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate(reader, net); print("step", step, json.dumps(r), flush=True)
            log.write(json.dumps({"step": step, **r}) + "\n"); log.flush()
            torch.save({"net": net.state_dict(), "reader": reader.state_dict()}, os.path.join(a.out, "ckpt.pt"))


if __name__ == "__main__":
    main()
