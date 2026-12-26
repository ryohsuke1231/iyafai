"""X-THINK-REG (2026-12-21): latent-think register workbench with input memory, pointered line reads,
per-iteration trace supervision, anytime answers and a learned halt head.

Input: a straight-line mod-10 program (same X-LATOPS generator: lines 'A:a=3;...;?a') split into line strings.
Architecture:
  - a small char GRU encodes every line body once into a line memory E[L, enc] (plus learned END embedding)
  - working state: NV register distributions (0..9, undefined=10)
  - think step t (0..r-1): read line t from memory (END once t >= L), update all registers with one shared MLP;
    after step t>=L-1 the state is supervised to equal the final program state (fixed-point hold)
  - a learned query readout reads the query line embedding '?x' and attends over the NV register slots to predict
    the final value distribution; answer loss is applied at all iterations >= L-1 (anytime)
  - a halt head sees the current line embedding + register state and is supervised to fire at t>=L-1
Train only on L<=lmax (default 8); evaluate L up to 64, r-scaling, and adaptive halt.

  PYTHONPATH=src python scripts/x_think_reg.py --out artifacts/v7/xthinkreg --steps 20000 --lmax 8 --hid 256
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from x_latops import VARS, NV, NVAL, CHARS, CH, gen_program  # noqa: E402
import x_latops  # noqa: E402
x_latops.LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!@"  # allow L up to 64

MAXLEN = 16


def enc_lines(exs):
    """exs: [(text, states, q, ans)] -> line ids [B,Lmax,MAXLEN], query ids [B,MAXLEN], targets, qvars, ans, Ls."""
    maxL = max(len(e[1]) for e in exs)
    line_ids = torch.zeros(len(exs), maxL, MAXLEN, dtype=torch.long)
    q_ids = torch.zeros(len(exs), MAXLEN, dtype=torch.long)
    tg = torch.zeros(len(exs), maxL, NV, dtype=torch.long)
    qvs, ans, Ls = [], [], []
    for i, (text, states, q, a) in enumerate(exs):
        lines = text.split(";")
        prog = lines[:-1]
        qbody = lines[-1]
        for t, ln in enumerate(prog):
            body = ln.split(":", 1)[1]
            toks = [CH[c] for c in body][:MAXLEN]
            line_ids[i, t, :len(toks)] = torch.tensor(toks)
        qt = [CH[c] for c in qbody][:MAXLEN]
        q_ids[i, :len(qt)] = torch.tensor(qt)
        for t in range(len(states)):
            env = states[t]
            for v in range(NV):
                tg[i, t, v] = env.get(VARS[v], 10)
        # pad targets: after program end hold final state
        if len(states) < maxL:
            tg[i, len(states):] = tg[i, len(states) - 1]
        qvs.append(VARS.index(q)); ans.append(a); Ls.append(len(states))
    return line_ids, q_ids, tg, torch.tensor(qvs), torch.tensor(ans), torch.tensor(Ls)


def make_batch(rng, B, L=None, lmin=2, lmax=8):
    exs = [gen_program(rng, L if L is not None else rng.randint(lmin, lmax)) for _ in range(B)]
    return enc_lines(exs)


class ThinkReg(nn.Module):
    def __init__(self, emb=32, enc=64, hid=256, n_slots=NV, nval=NVAL, read_w=1.0, gated=False):
        super().__init__()
        self.emb = nn.Embedding(len(CHARS), emb, padding_idx=0)
        self.gru = nn.GRU(emb, enc, batch_first=True)
        self.end_emb = nn.Parameter(torch.randn(enc) * 0.02)
        self.var_emb = nn.Embedding(n_slots, 16)
        self.hid = hid
        self.gated = gated
        self.update = nn.Sequential(
            nn.Linear(enc + 16 + n_slots * nval, hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.SiLU(),
            nn.Linear(hid, nval + (1 if gated else 0)),
        )
        self.slot_keys = nn.Parameter(torch.randn(n_slots, enc) * 0.1)
        self.q_proj = nn.Linear(enc, enc)
        self.read_o = nn.Linear(enc, nval)
        self.halt = nn.Sequential(nn.Linear(enc + n_slots * nval, hid // 2), nn.SiLU(), nn.Linear(hid // 2, 1))
        self.register_buffer("var_idx", torch.arange(n_slots))
        self.read_w = read_w
        self.snap = 'none'      # X-ERR: 'st' = straight-through one-hot state in training
        self.snap_eval = False  # X-ERR: hard one-hot state at eval
        self.noise = 0.0        # X-ERR: log-prob noise on the incoming state during training

    def encode(self, line_ids, q_ids):
        B, L, M = line_ids.shape
        flat = line_ids.reshape(B * L, M)
        e = self.emb(flat)
        _, h = self.gru(e)
        E = h[-1].view(B, L, -1)                      # [B,L,enc]
        eq = self.emb(q_ids)
        _, hq = self.gru(eq)                           # same GRU for query text
        q = hq[-1]                                     # [B,enc]
        return E, q

    def init_state(self, B, device):
        s = torch.zeros(B, NV, NVAL, device=device)
        s[:, :, 10] = 1.0
        return s

    def step(self, E, q, state, t):
        """line read at pointer t (or END embedding), one shared think transition."""
        B, L, enc = E.shape
        if self.training and self.noise > 0:
            state = F.softmax(torch.log(state.clamp_min(1e-9)) + self.noise * torch.randn_like(state), -1)
        if t < L:
            et = E[:, t]
        else:
            et = self.end_emb.to(E.dtype)[None].expand(B, -1)
        self.var_idx = self.var_idx.to(E.device)
        ve = self.var_emb(self.var_idx)[None].expand(B, -1, -1)       # [B,NV,16]
        sflat = state.reshape(B, 1, -1).expand(B, NV, -1)
        inp = torch.cat([et[:, None].expand(B, NV, -1).to(state.dtype), ve.to(state.dtype), sflat], -1)
        raw = self.update(inp)                                         # [B,NV,NVAL(+1)]
        if self.gated:
            logits = raw[..., :NVAL]
            gate = torch.sigmoid(raw[..., NVAL:])                      # [B,NV,1]
            cand = F.softmax(logits, -1)
            new_state = gate * cand + (1 - gate) * state
            logits = torch.log(new_state.clamp_min(1e-9))              # probe as log-probs
        else:
            logits = raw
            new_state = F.softmax(logits, -1)
        if (self.training and self.snap == 'st') or (not self.training and self.snap_eval):
            hard = F.one_hot(new_state.argmax(-1), NVAL).to(new_state.dtype)
            new_state = hard + new_state - new_state.detach() if self.training else hard
        return new_state, logits, et

    def answer_dist(self, q, state):
        # q [B,enc], slot_keys [NV,enc] -> attention over slots, mix their value distributions
        qq = self.q_proj(q)                                            # [B,enc]
        scores = (qq[:, None, :] * self.slot_keys[None].to(qq.dtype)).sum(-1) / (qq.shape[-1] ** 0.5)
        att = torch.softmax(scores, -1)                                # [B,NV]
        dist = (att[..., None] * state).sum(1)                         # [B,NVAL]
        return dist, att, scores

    def forward_train(self, line_ids, q_ids, Ls, r_max=None):
        """runs r_t = L_i + extra (0..3) per sample using max length; returns per-step logits etc."""
        B = line_ids.shape[0]
        E, q = self.encode(line_ids, q_ids)
        Lmax = int(Ls.max().item())
        extra = 3
        rmax = Lmax + extra if r_max is None else r_max
        state = self.init_state(B, line_ids.device)
        steps = []
        for t in range(rmax):
            state, logits, et = self.step(E, q, state, t)
            steps.append((state, logits, et))
        return E, q, steps, Lmax

    @torch.no_grad()
    def forward_eval(self, line_ids, q_ids, r):
        B = line_ids.shape[0]
        E, q = self.encode(line_ids, q_ids)
        state = self.init_state(B, line_ids.device)
        for t in range(r):
            state, logits, et = self.step(E, q, state, t)
        dist, att, _ = self.answer_dist(q, state)
        return dist, state, att

    @torch.no_grad()
    def forward_halt(self, line_ids, q_ids, max_r=80, thr=0.5):
        B = line_ids.shape[0]
        E, q = self.encode(line_ids, q_ids)
        state = self.init_state(B, line_ids.device)
        done = torch.zeros(B, dtype=torch.bool, device=line_ids.device)
        ans = torch.zeros(B, dtype=torch.long, device=line_ids.device)
        out = torch.zeros(B, NVAL, device=line_ids.device)
        used = []
        for t in range(max_r):
            state, logits, et = self.step(E, q, state, t)
            sflat = state.reshape(B, -1)
            ph = torch.sigmoid(self.halt(torch.cat([et.to(state.dtype), sflat], -1))).squeeze(-1)
            newly = (~done) & (ph > thr)
            if newly.any():
                dist, _, _ = self.answer_dist(q, state)
                out[newly] = dist[newly]
                done |= newly
            if done.all():
                used.append(t + 1)
                break
        if not done.all():
            dist, _, _ = self.answer_dist(q, state)
            out[~done] = dist[~done]
        return out, t + 1


def evaluate(m, n=200, seed=1234):
    m.eval()
    dev = next(m.parameters()).device
    rng = random.Random(seed)
    res = {}
    with torch.no_grad():
        for L in [2, 4, 8, 12, 16, 24, 32, 48, 64]:
            lids, qids, tg, qv, ans, Ls = [t.to(dev) for t in make_batch(rng, n, L=L)]
            # fixed r = L (oracle depth) and r = L+4
            d, st, att = m.forward_eval(lids, qids, L)
            acc = float((d.argmax(-1) == ans).float().mean())
            state_acc = float((st.argmax(-1) == tg[:, L - 1]).float().mean())
            dh, used = m.forward_halt(lids, qids, max_r=min(80, max(12, L + 8)))
            acc_h = float((dh.argmax(-1) == ans).float().mean())
            m.snap_eval = True
            ds, _, _ = m.forward_eval(lids, qids, L)
            m.snap_eval = False
            acc_s = float((ds.argmax(-1) == ans).float().mean())
            res[str(L)] = {"ans": round(acc, 4), "ans_snap": round(acc_s, 4), "ans_halt": round(acc_h, 4), "halt_r": int(used),
                           "state": round(state_acc, 4) if state_acc is not None else None}
    m.train()
    return res


def eval_r_scaling(m, L, n=200, seed=1234):
    m.eval(); rng = random.Random(seed)
    dev = next(m.parameters()).device
    lids, qids, tg, qv, ans, Ls = [t.to(dev) for t in make_batch(rng, n, L=L)]
    out = {}
    with torch.no_grad():
        for r in [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]:
            d, st, _ = m.forward_eval(lids, qids, r)
            out[str(r)] = round(float((d.argmax(-1) == ans).float().mean()), 4)
    m.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/v7/xthinkreg")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lmax", type=int, default=8)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--enc", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=3000)
    ap.add_argument("--state-w", type=float, default=1.0)
    ap.add_argument("--ans-w", type=float, default=1.0)
    ap.add_argument("--halt-w", type=float, default=0.3)
    ap.add_argument("--gated", action="store_true", help="gated residual register update (preserve untouched slots)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--snap", default="none", choices=["none", "st"], help="X-ERR: straight-through one-hot register state")
    ap.add_argument("--snap-start", type=float, default=0.5, help="X-ERR: fraction of steps before straight-through snapping starts")
    ap.add_argument("--noise", type=float, default=0.0, help="X-ERR: log-prob noise on the state during training")
    ap.add_argument("--halt-at-end", action="store_true", help="supervise halt to fire when the END sentinel is read (t>=L)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = torch.device(a.device)
    m = ThinkReg(enc=a.enc, hid=a.hid, gated=a.gated).to(dev)
    m.snap, m.noise = a.snap, a.noise
    m.halt_at_end = a.halt_at_end
    print("params", sum(p.numel() for p in m.parameters()) / 1e3, flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    t0 = time.time(); log = open(os.path.join(a.out, "log.jsonl"), "w")
    ck = os.path.join(a.out, "ckpt.pt")
    for step in range(1, a.steps + 1):
        m.snap = a.snap if step > a.snap_start * a.steps else 'none'   # hard state from step 1 collapses (12-25)
        lids, qids, tg, qv, ans, Ls = [t.to(dev) for t in make_batch(rng, a.batch, lmin=2, lmax=a.lmax)]
        B = lids.shape[0]
        E, q, steps, Lmax = m.forward_train(lids, qids, Ls)
        st_loss = 0.0; nst = 0
        ans_loss = 0.0; nans = 0
        read_loss = 0.0; nread = 0
        halt_loss = 0.0; nh = 0
        for t, (state, logits, et) in enumerate(steps):
            valid = (t < Ls)
            if valid.any():
                st_loss = st_loss + F.cross_entropy(logits[valid].reshape(-1, NVAL), tg[valid, t].reshape(-1), reduction="sum")
                nst += int(valid.sum()) * NV
            # answer/state fixed point for t >= L-1
            reg = Ls <= t + 1
            if reg.any():
                dist, _, scores = m.answer_dist(q[reg], state[reg])
                ans_loss = ans_loss + F.cross_entropy(dist, ans[reg], reduction="sum")
                read_loss = read_loss + F.cross_entropy(scores, qv[reg], reduction="sum")
                nans += int(reg.sum()); nread += int(reg.sum())
                if t < tg.shape[1]:
                    tgt_reg = tg[:, t]
                else:
                    tgt_reg = tg[torch.arange(B), Ls - 1]
                st_loss = st_loss + 0.5 * F.cross_entropy(logits[reg].reshape(-1, NVAL), tgt_reg[reg].reshape(-1), reduction="sum")
                nst += int(reg.sum()) * NV * 0.5
            # halt target: fire when t >= L-1 (i.e., program is fully consumed)
            target = (t >= (Ls if getattr(m, "halt_at_end", False) else (Ls - 1))).float()
            ph = m.halt(torch.cat([et.to(state.dtype), state.reshape(B, -1)], -1)).squeeze(-1)
            halt_loss = halt_loss + F.binary_cross_entropy_with_logits(ph, target, reduction="sum")
            nh += B
        loss = (a.state_w * st_loss / max(nst, 1) + a.ans_w * ans_loss / max(nans, 1)
                + m.read_w * read_loss / max(nread, 1) + a.halt_w * halt_loss / max(nh, 1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            rec = {"step": step, "min": round((time.time() - t0) / 60, 2), "loss": round(float(loss), 4),
                   "st": round(float(st_loss) / max(nst, 1), 4), "ans": round(float(ans_loss) / max(nans, 1), 4),
                   "read": round(float(read_loss) / max(nread, 1), 4), "halt": round(float(halt_loss) / max(nh, 1), 4)}
            print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if step % a.eval_every == 0:
            ev = evaluate(m)
            rec = {"step": step, "eval": ev}
            print("EVAL", step, {k: (v["ans"], v["ans_halt"]) for k, v in ev.items()}, flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            torch.save({"model": m.state_dict(), "args": vars(a), "step": step}, ck)
    ev = evaluate(m)
    rs = {str(L): eval_r_scaling(m, L) for L in [4, 8, 16, 32, 64]}
    final = {"step": a.steps, "final": ev, "r_scaling": rs,
             "params": sum(p.numel() for p in m.parameters()), "min": round((time.time() - t0) / 60, 2)}
    json.dump(final, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print(json.dumps(final, indent=1), flush=True)
    torch.save({"model": m.state_dict(), "args": vars(a), "step": a.steps}, ck)


if __name__ == "__main__":
    main()
