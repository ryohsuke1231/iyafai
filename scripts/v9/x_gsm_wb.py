"""X-GSM-WB (12-25): latent think on a natural task. GSM8K word problems, frozen body reader, latent workbench that executes the
solution step by step, exact calculator as a native tool.

The GSM8K solutions carry calculator annotations (<<48/2=24>>). Each expression is decomposed (python ast) into binary steps
(op, operand A, operand B). An operand is a pointer to one of: a number written in the question, an earlier step result, or a
small constant (2, 12, 60, 100, 0.5 ... = "half", "dozen", "hour", "percent"). The workbench never writes text: per latent step a
controller picks op + two pointers, the exact ALU computes the value, the value is stored as a new result slot. END stops.
Supervision = the annotated steps (teacher forcing on the pointers); evaluation = free rollout, final value == '#### answer'.

  python scripts/v9/x_gsm_wb.py --body ~/hf/Qwen3.5-0.8B --device cuda --steps 20000 --out runs/v9/xgsm_08b
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import re
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

OPS = ["+", "-", "*", "/", "END"]
CONSTS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 24, 30, 52, 60, 100, 1000, 0.5, 0.25]
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
MAXSTEP = 10
STOP = {"the", "and", "for", "are", "was", "were", "has", "have", "had", "his", "her", "she", "they", "them", "their", "this", "that",
        "with", "from", "each", "every", "total", "how", "many", "much", "will", "does", "did", "than", "then", "there", "which",
        "who", "what", "all", "per", "into", "out", "also", "after", "before", "more", "less", "times", "half", "twice"}


def fnum(s):
    return float(s.replace(",", ""))


# X-LENS 12-27: 20% of first errors were number words matched to the constant table ("five members" -> 4).
# With --wordnums they become question slots (pointed at through their own hidden state), like digits.
WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
           "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "hundred": 100,
           "half": 0.5, "twice": 2, "double": 2, "triple": 3, "dozen": 12, "quarter": 0.25, "thrice": 3}
WORD_RE = re.compile(r"\b(" + "|".join(WORDNUM) + r")\b", re.I)
USE_WORDNUM = False


def find_nums(q):
    """[(value, start, end)] of digit numbers (and number words with --wordnums), in text order"""
    out = [(fnum(m.group()), m.start(), m.end()) for m in NUM_RE.finditer(q)]
    if USE_WORDNUM:
        out += [(float(WORDNUM[m.group().lower()]), m.start(), m.end()) for m in WORD_RE.finditer(q)]
    return sorted(out, key=lambda x: x[1])


def same(a, b):
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


def decompose(expr):
    """'3*4+2' -> [(op, a_value_or_('r',k), b...)] binary steps in evaluation order; None if not pure arithmetic"""
    try:
        tree = ast.parse(expr.replace(",", "").strip(), mode="eval").body
    except SyntaxError:
        return None
    steps = []

    def walk(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return ("v", float(n.value))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub) and isinstance(n.operand, ast.Constant):
            return ("v", -float(n.operand.value))
        if isinstance(n, ast.BinOp) and type(n.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div):
            a, b = walk(n.left), walk(n.right)
            if a is None or b is None:
                return None
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}[type(n.op)]
            steps.append((op, a, b))
            return ("s", len(steps) - 1)
        return None
    r = walk(tree)
    return steps if r is not None and steps else None


def alu(op, a, b):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return a / b if b != 0 else float("nan")
    raise ValueError(op)


def parse_example(x):
    """-> dict(question, qnums[(value, char_end)], steps[(op, Aset, Bset)], answer) or None.
    A/B sets: candidate sources as ('q', i) / ('r', j) / ('c', k) that hold the operand value."""
    q = x["question"]
    fn = find_nums(q); qnums = [(v, e) for v, _, e in fn]; qspans = [(b, e) for _, b, e in fn]
    ans = fnum(x["answer"].split("####")[-1].strip().split()[0])
    res, steps, words = [], [], []
    ann = []
    for line in x["answer"].split("\n"):
        lw = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", re.sub(r"<<[^>]*>>", " ", line))} - STOP
        for m in re.finditer(r"<<([^=>]+)=([^>]*)>>", line):
            ann.append((m.group(1), lw))
    for expr, lw in ann:
        sub = decompose(expr)
        if sub is None:
            return None
        base = len(res)
        for op, a, b in sub:
            sets = []
            for o in (a, b):
                if o[0] == "s":
                    sets.append({("r", base + o[1])})
                    continue
                v = o[1]; cand = set()
                cand |= {("q", i) for i, (qv, _) in enumerate(qnums) if same(qv, v)}
                cand |= {("r", j) for j, rv in enumerate(res) if same(rv, v)}
                cand |= {("c", k) for k, c in enumerate(CONSTS) if same(c, v)}
                if not cand:
                    return None
                sets.append(cand)
            va = None
            steps.append((op, sets[0], sets[1])); words.append(lw)
            # value of this step computed from a representative operand of each set
            def val(sset):
                kind, i = rep_src(sset)
                return qnums[i][0] if kind == "q" else res[i] if kind == "r" else CONSTS[i]
            res.append(alu(op, val(sets[0]), val(sets[1])))
    if not steps or len(steps) > MAXSTEP or not same(res[-1], ans):
        return None
    return {"question": q, "qnums": qnums, "qspans": qspans, "steps": steps, "answer": ans, "words": words}


def rep_src(sset):
    """representative source of an operand: earlier result > question number > constant"""
    for kind in ("r", "q", "c"):
        c = sorted(i for k, i in sset if k == kind)
        if c:
            return kind, c[0]


def augment(ex, rng, tries=6):
    """counterfactual copy: new values for the question numbers, the same solution graph re-executed, step sources re-derived.
    The workbench cannot memorise answers or values; it has to point at the right quantities (12-25: train .90 vs test .13)."""
    q = ex["question"]
    orig = []
    for op, sa, sb in ex["steps"]:
        vv = []
        for sset in (sa, sb):
            kind, i = rep_src(sset)
            vv.append(ex["qnums"][i][0] if kind == "q" else orig[i] if kind == "r" else CONSTS[i])
        orig.append(alu(op, *vv))
    for _ in range(tries * 3):
        newq = []
        for (v, _), (s0, s1) in zip(ex["qnums"], ex["qspans"]):
            frac = (s0 > 0 and q[s0 - 1] == "/") or (s1 < len(q) and q[s1] == "/")
            year = v.is_integer() and 1900 <= v <= 2100
            if not v.is_integer() or frac or year or rng.random() < 0.2:
                newq.append(v)
            else:
                iv = int(v); newq.append(float(rng.randint(max(1, iv // 2), max(2, iv * 2))))
        res, ok = [], True
        for op, sa, sb in ex["steps"]:
            vals = []
            for sset in (sa, sb):
                kind, i = rep_src(sset)
                vals.append(newq[i] if kind == "q" else res[i] if kind == "r" else CONSTS[i])
            r = alu(op, *vals)
            want_int = abs(orig[len(res)] - round(orig[len(res)])) < 1e-9
            if not math.isfinite(r) or r < 0 or abs(r) > 1e9 or (want_int and abs(r - round(r)) > 1e-9) or \
                    (abs(r * 100 - round(r * 100)) > 1e-6):
                ok = False; break
            res.append(r)
        if not ok:
            continue
        steps = []
        for t, (op, sa, sb) in enumerate(ex["steps"]):
            sets = []
            for sset in (sa, sb):
                kind, i = rep_src(sset)
                v = newq[i] if kind == "q" else res[i] if kind == "r" else CONSTS[i]
                cand = {("q", k) for k, qv in enumerate(newq) if same(qv, v)} | {("r", j) for j in range(t) if same(res[j], v)} | \
                       {("c", k) for k, c in enumerate(CONSTS) if same(c, v)}
                sets.append(cand)
            steps.append((op, sets[0], sets[1]))
        txt = q
        for (s0, s1), v, (ov, _) in sorted(zip(ex["qspans"], newq, ex["qnums"]), reverse=True):
            if v != ov:
                txt = txt[:s0] + (str(int(v)) if v.is_integer() else str(v)) + txt[s1:]
        fn = find_nums(txt); qn = [(v, e) for v, _, e in fn]
        if len(qn) != len(newq):
            continue
        return dict(ex, question=txt, qnums=qn, qspans=[(b, e) for _, b, e in fn], steps=steps, answer=res[-1])
    return ex


class Body(nn.Module):
    def __init__(self, path, device, layer_frac=0.6, load4bit=False):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        if load4bit:
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
            self.m = AutoModelForCausalLM.from_pretrained(path, quantization_config=q, device_map={"": device}).eval()
        else:
            self.m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        cfg = self.m.config.get_text_config() if hasattr(self.m.config, "get_text_config") else self.m.config
        self.dim = cfg.hidden_size; self.layer = max(1, int(cfg.num_hidden_layers * layer_frac)); self.device = device

    @torch.no_grad()
    def forward(self, exs):
        enc = self.tok([e["question"] for e in exs], return_tensors="pt", padding=True, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping")
        # base model only: the LM head over a ~250k vocab for every position ran the 8 GB GPU out of memory (12-25)
        base = getattr(self.m, "model", self.m)
        out = base(**{k: v.to(self.device) for k, v in enc.items()}, output_hidden_states=True)
        H = out.hidden_states[self.layer].float()                             # [B,T,d]
        mask = enc["attention_mask"].to(self.device).bool()
        # state at the last token of every question number
        K = max(len(e["qnums"]) for e in exs) or 1
        N = torch.zeros(len(exs), K, H.shape[-1], device=self.device); Nm = torch.zeros(len(exs), K, dtype=torch.bool, device=self.device)
        for b, e in enumerate(exs):
            for i, (_, cend) in enumerate(e["qnums"]):
                idx = [t for t in range(offs.shape[1]) if offs[b, t, 1] <= cend and offs[b, t, 1] > 0 and mask[b, t]]
                if idx:
                    N[b, i] = H[b, idx[-1]]; Nm[b, i] = True
        self.offs = offs
        return H, mask, N, Nm


def bind_targets(exs, offs, steps, T, dev):
    """[B, steps, T] bool: question tokens whose word appears in the solution line of that step (the quantity's description)"""
    tg = torch.zeros(len(exs), steps, T, dtype=torch.bool)
    for b, e in enumerate(exs):
        q = e["question"]
        tokw = []
        for t in range(min(T, offs.shape[1])):
            s0, s1 = int(offs[b, t, 0]), int(offs[b, t, 1])
            seg = q[s0:s1]
            m = re.search(r"[A-Za-z]+", seg)
            if m is None:
                tokw.append(None); continue
            # the whole word around this token
            i0 = s0 + m.start(); i1 = s0 + m.end()
            while i0 > 0 and q[i0 - 1].isalpha():
                i0 -= 1
            while i1 < len(q) and q[i1].isalpha():
                i1 += 1
            tokw.append(q[i0:i1].lower())
        for k, lw in enumerate(e["words"][:steps]):
            for t, w in enumerate(tokw):
                if w and w in lw:
                    tg[b, k, t] = True
    return tg.to(dev)


class Workbench(nn.Module):
    def __init__(self, din, d=256):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d))
        self.cemb = nn.Parameter(torch.randn(len(CONSTS), d) * 0.02)
        self.opemb = nn.Embedding(len(OPS) + 1, d)
        self.cell = nn.GRUCell(3 * d, d)
        self.h0 = nn.Linear(d, d)
        self.q_att = nn.Linear(d, d); self.op_head = nn.Linear(2 * d, len(OPS))
        self.qa = nn.Linear(2 * d, d); self.qb = nn.Linear(3 * d, d)
        self.res_w = nn.Linear(2 * d + 16, d)                                 # result slot = controller state + op + value features
        self.bind_k = nn.Linear(d, d)                                         # result slot -> key over question tokens (binding)
        self.pair = False
        self.pa, self.pb, self.pc, self.ph = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(2 * d, d)
        self.pw = nn.Linear(d, 1)
        self.d = d

    @staticmethod
    def valfeat(v):
        v = torch.nan_to_num(v, nan=0.0, posinf=1e6, neginf=-1e6)
        s = torch.sign(v); l = torch.log10(v.abs() + 1e-6)
        fr = (v - v.floor()).clamp(0, 1)
        return torch.stack([s, l / 6, fr, (v.abs() < 1).float()] + [torch.sin(l * k) for k in range(1, 7)] +
                           [torch.cos(l * k) for k in range(1, 7)], -1)

    def run(self, H, mask, N, Nm, qvals, teacher=None, steps=MAXSTEP):
        """teacher: list per step of (op_idx[B], A target mask[B,S], B target mask[B,S]) where S = K + steps + C sources"""
        B = H.shape[0]; d = self.d; dev = H.device
        Hq = self.inp(H); Nq = self.inp(N)
        pooled = (Hq * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        h = torch.tanh(self.h0(pooled))
        K = N.shape[1]; C = len(CONSTS)
        R = torch.zeros(B, steps, d, device=dev); Rv = torch.zeros(B, steps, device=dev)
        prev_op = torch.full((B,), len(OPS), dtype=torch.long, device=dev)
        logs = []; vals = []; binds = []
        for t in range(steps):
            att = torch.softmax((torch.einsum("bd,btd->bt", self.q_att(h), Hq) / d ** .5).masked_fill(~mask, -1e4), -1)
            ctx = torch.einsum("bt,btd->bd", att, Hq)
            h = self.cell(torch.cat([ctx, self.opemb(prev_op), pooled], -1), h)
            op_logit = self.op_head(torch.cat([h, ctx], -1))
            src = torch.cat([Nq, R, self.cemb[None].expand(B, -1, -1)], 1)      # [B, K+steps+C, d]
            smask = torch.cat([Nm, torch.arange(steps, device=dev)[None].expand(B, -1) < t, torch.ones(B, C, dtype=torch.bool, device=dev)], 1)
            la = (torch.einsum("bd,bsd->bs", self.qa(torch.cat([h, ctx], -1)), src) / d ** .5).masked_fill(~smask, -1e4)
            if teacher is not None:
                op_t, A_t, B_t = teacher[t]
                a_vec = torch.einsum("bs,bsd->bd", (A_t.float() / A_t.float().sum(1, keepdim=True).clamp(min=1)), src)
            else:
                op_t = op_logit.argmax(-1); a_vec = src[torch.arange(B), la.argmax(-1)]
            lb = (torch.einsum("bd,bsd->bs", self.qb(torch.cat([h, ctx, a_vec], -1)), src) / d ** .5).masked_fill(~smask, -1e4)
            lp = None
            if self.pair:
                # joint choice of the operand pair from pair features [s_i, s_j, s_i*s_j] + controller (relational attention)
                hh = self.ph(torch.cat([h, ctx], -1))[:, None, None]
                pf = torch.tanh(self.pa(src)[:, :, None] + self.pb(src)[:, None] + self.pc(src[:, :, None] * src[:, None]) + hh)
                lp = self.pw(pf).squeeze(-1)                                  # [B,S,S]
                pm = smask[:, :, None] & smask[:, None]
                lp = lp.masked_fill(~pm, -1e4)
                if teacher is None:
                    flat = lp.flatten(1).argmax(-1); Sn = src.shape[1]
                    la = F.one_hot(flat // Sn, Sn).float() * 1e4 - 1e4 + la * 0
                    lb = F.one_hot(flat % Sn, Sn).float() * 1e4 - 1e4 + lb * 0
            # values of the chosen operands (teacher: first allowed source; free: argmax) -> exact ALU
            allv = torch.cat([qvals, Rv, torch.tensor(CONSTS, device=dev)[None].expand(B, -1)], 1)
            if teacher is not None:
                ia = A_t.float().argmax(1); ib = B_t.float().argmax(1)
            else:
                ia = la.argmax(-1); ib = lb.argmax(-1)
            va, vb = allv[torch.arange(B), ia], allv[torch.arange(B), ib]
            v = torch.stack([torch.tensor(alu(OPS[int(o)], float(x), float(y)) if int(o) < 4 else 0.0) for o, x, y in zip(op_t, va, vb)]).to(dev)
            rt = self.res_w(torch.cat([h, self.opemb(op_t), self.valfeat(v)], -1))
            R = R.clone(); R[:, t] = rt
            binds.append((torch.einsum("bd,btd->bt", self.bind_k(rt), Hq) / d ** .5).masked_fill(~mask, -1e4))
            Rv = Rv.clone(); Rv[:, t] = v
            prev_op = op_t
            logs.append((op_logit, la, lb, lp, binds[-1])); vals.append(v)
        return logs, torch.stack(vals, 1)


def make_teacher(exs, K, steps, dev):
    B = len(exs); C = len(CONSTS); S = K + steps + C
    out = []
    for t in range(steps):
        op = torch.full((B,), OPS.index("END"), dtype=torch.long); A = torch.zeros(B, S, dtype=torch.bool); Bm = torch.zeros(B, S, dtype=torch.bool)
        live = torch.zeros(B, dtype=torch.bool)
        for b, e in enumerate(exs):
            if t < len(e["steps"]):
                o, sa, sb = e["steps"][t]; op[b] = OPS.index(o); live[b] = True
                for m, sset in ((A, sa), (Bm, sb)):
                    for kind, i in sset:
                        m[b, i if kind == "q" else K + i if kind == "r" else K + steps + i] = True
            elif t == len(e["steps"]):
                pass                                                        # END step: op only
        out.append((op.to(dev), A.to(dev), Bm.to(dev), live.to(dev)))
    return out


def loss_fn(logs, teacher, exs, bind_tg=None, bind_w=0.0):
    tot = 0.0; n = 0
    for t, ((ol, la, lb, lp, lbind), (op, A, Bm, live)) in enumerate(zip(logs, teacher)):
        active = torch.tensor([t <= len(e["steps"]) for e in exs], device=ol.device)
        tot = tot + (F.cross_entropy(ol, op, reduction="none") * active).sum()
        if live.any():
            pa = torch.logsumexp(la.masked_fill(~A, -1e4), -1) - torch.logsumexp(la, -1)
            pb = torch.logsumexp(lb.masked_fill(~Bm, -1e4), -1) - torch.logsumexp(lb, -1)
            tot = tot - ((pa + pb) * live).sum()
            if lp is not None:
                comm = torch.tensor([OPS[int(o)] in "+*" for o in op], device=ol.device)
                pm = (A[:, :, None] & Bm[:, None]) | ((Bm[:, :, None] & A[:, None]) & comm[:, None, None])
                pp = torch.logsumexp(lp.flatten(1).masked_fill(~pm.flatten(1), -1e4), -1) - torch.logsumexp(lp.flatten(1), -1)
                tot = tot - (pp * live).sum()
            if bind_tg is not None and bind_w > 0 and t < bind_tg.shape[1]:
                tg = bind_tg[:, t, :lbind.shape[1]]
                has = tg.any(-1) & live
                if has.any():
                    pbd = torch.logsumexp(lbind.masked_fill(~tg, -1e4), -1) - torch.logsumexp(lbind, -1)
                    tot = tot - bind_w * (pbd * has).sum()
        n += int(active.sum())
    return tot / max(n, 1)


@torch.no_grad()
def evaluate(body, wb, data, bs=32):
    wb.eval(); ok = 0; n = 0
    for i in range(0, len(data), bs):
        exs = data[i:i + bs]
        H, mask, N, Nm = body(exs)
        qv = torch.zeros(len(exs), N.shape[1], device=H.device)
        for b, e in enumerate(exs):
            for k, (v, _) in enumerate(e["qnums"]):
                qv[b, k] = v
        logs, vals = wb.run(H, mask, N, Nm, qv, None)
        for b, e in enumerate(exs):
            ops = [int(l[0][b].argmax()) for l in logs]
            stop = ops.index(4) if 4 in ops else MAXSTEP
            pred = float(vals[b, stop - 1]) if stop > 0 else float("nan")
            ok += same(pred, e["answer"]); n += 1
    wb.train(); return round(ok / max(n, 1), 4)


@torch.no_grad()
def diagnose(body, wb, data, bs=32):
    """teacher-forced per-step accuracy on held-out problems: where does it fail - choosing the operation, the first operand,
    the second operand, or stopping? (12-25: test 13% vs train 90% even with number swaps -> reading/structure generalisation)"""
    wb.eval(); c = {"op": 0, "a": 0, "b": 0, "end": 0, "steps": 0, "probs": 0, "allstep": 0}
    for i in range(0, len(data), bs):
        exs = data[i:i + bs]
        H, mask, N, Nm = body(exs)
        qv = torch.zeros(len(exs), N.shape[1], device=H.device)
        for b, e in enumerate(exs):
            for k, (v, _) in enumerate(e["qnums"]):
                qv[b, k] = v
        S = max(len(e["steps"]) for e in exs) + 1
        tch = make_teacher(exs, N.shape[1], S, H.device)
        logs, _ = wb.run(H, mask, N, Nm, qv, [(o, A, Bm) for o, A, Bm, _ in tch], steps=S)
        for b, e in enumerate(exs):
            good = True
            for t in range(len(e["steps"]) + 1):
                ol, la, lb = logs[t][0][b], logs[t][1][b], logs[t][2][b]
                op, A, Bm, live = tch[t][0][b], tch[t][1][b], tch[t][2][b], tch[t][3][b]
                if not live:
                    ok = int(ol.argmax()) == 4; c["end"] += ok; good &= ok; continue
                o1 = int(ol.argmax()) == int(op); a1 = bool(A[la.argmax()]); b1 = bool(Bm[lb.argmax()])
                if OPS[int(op)] in "+*":                                       # commutative: either order
                    a1, b1 = (a1 and b1) or (bool(Bm[la.argmax()]) and bool(A[lb.argmax()])), None
                c["op"] += o1; c["a"] += a1; c["b"] += (a1 if b1 is None else b1); c["steps"] += 1; good &= o1 and a1 and (b1 is None or b1)
            c["probs"] += 1; c["allstep"] += good
    wb.train()
    n = max(c["steps"], 1); m = max(c["probs"], 1)
    return {"tf_op": round(c["op"] / n, 3), "tf_a": round(c["a"] / n, 3), "tf_b": round(c["b"] / n, 3),
            "tf_end": round(c["end"] / m, 3), "tf_all_steps": round(c["allstep"] / m, 3)}


def load(path):
    raw = json.load(open(path)); out = []
    for x in raw:
        p = parse_example(x)
        if p is not None:
            out.append(p)
    return raw, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", default=os.path.expanduser("~/hf/Qwen3.5-0.8B"))
    ap.add_argument("--train", default="artifacts/latent/gsm8k_train.json"); ap.add_argument("--test", default="artifacts/latent/gsm8k_test.json")
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-every", type=int, default=2500); ap.add_argument("--out", required=True)
    ap.add_argument("--layer-frac", type=float, default=0.6); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--parse-only", action="store_true"); ap.add_argument("--eval-n", type=int, default=0, help="0 = full test set")
    ap.add_argument("--load4bit", action="store_true")
    ap.add_argument("--extra", default="", help="jsonl of surface rewrites (gsm_rewrite.py) added to training")
    ap.add_argument("--aug", type=float, default=0.0, help="fraction of training examples replaced by counterfactual number swaps")
    ap.add_argument("--pair", action="store_true", help="joint operand-pair choice from pair features (relational attention)")
    ap.add_argument("--bind-w", type=float, default=0.0, help="weight of the binding loss: result slot keys -> the question words it describes")
    ap.add_argument("--wordnums", action="store_true", help="number words become question slots (X-LENS 12-27)")
    a = ap.parse_args()
    global USE_WORDNUM
    USE_WORDNUM = a.wordnums
    raw_tr, tr = load(a.train); raw_te, te = load(a.test)
    if a.extra:
        ex = [json.loads(l) for f in a.extra.split(",") for l in open(f)]
        ex = [p for p in (parse_example(x) for x in ex if x.get("ok")) if p is not None]
        test_q = {x["question"] for x in raw_te}
        ex = [p for p in ex if p["question"] not in test_q]
        print(f"extra rewrites {len(ex)}", flush=True); tr = tr + ex
    print(f"parsed train {len(tr)}/{len(raw_tr)}  test {len(te)}/{len(raw_te)}", flush=True)
    if a.parse_only:
        return
    os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); rng = random.Random(a.seed)
    body = Body(a.body, a.device, a.layer_frac, a.load4bit); wb = Workbench(body.dim).to(a.device); wb.pair = a.pair
    opt = torch.optim.AdamW(wb.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    log = open(os.path.join(a.out, "log.jsonl"), "a"); t0 = time.time()
    for step in range(1, a.steps + 1):
        exs = [augment(e, rng) if rng.random() < a.aug else e for e in rng.sample(tr, a.batch)]
        H, mask, N, Nm = body(exs)
        qv = torch.zeros(len(exs), N.shape[1], device=H.device)
        for b, e in enumerate(exs):
            for k, (v, _) in enumerate(e["qnums"]):
                qv[b, k] = v
        S = max(len(e["steps"]) for e in exs) + 1
        teacher = make_teacher(exs, N.shape[1], S, H.device)
        logs, _ = wb.run(H, mask, N, Nm, qv, [(o, A, Bm) for o, A, Bm, _ in teacher], steps=S)
        btg = bind_targets(exs, body.offs, S, H.shape[1], H.device) if a.bind_w > 0 else None
        loss = loss_fn(logs, teacher, exs, btg, a.bind_w)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(wb.parameters(), 1.0); opt.step(); sched.step()
        if step % 200 == 0 or step <= 3:
            print(f"step {step} loss {loss.item():.4f} {(time.time() - t0) / step:.3f}s/step", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            tev = te[:a.eval_n] if a.eval_n else te
            acc = evaluate(body, wb, tev)
            r = {"step": step, **{"test_" + k: v for k, v in diagnose(body, wb, tev).items()}, "test_parsed_acc": acc, "train_acc": evaluate(body, wb, tr[:a.eval_n or 500]),
                 "test_all_acc_est": round(acc * len(te) / len(raw_te), 4)}
            print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()
            torch.save(wb.state_dict(), os.path.join(a.out, "wb.pt"))


if __name__ == "__main__":
    main()
