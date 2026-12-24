"""X-TRACE (12-23): workbench as a latent interpreter of real Python, trained on execution traces (THINK_MECHANISMS §5, §8-2).

Question: reading Python lines through a frozen pretrained LM (body), can a small workbench execute the program in latent steps
(one step per line, per-line supervision = the real execution trace) and answer "what is the final value of v" without CoT,
better than (a) a probe reading the body's states directly and (b) the body answering directly?

- Programs: straight-line Python over up to NSLOT variables (names from a pool), values kept in 0..999.
  ops: v = c | v = w | v += c | v -= c | v += w | v *= c | v = w + c | v = w - u | v = max(w, c) | v = min(w, u) | v = w % c |
       v = w // c | if w > c: v += d | if w == u: v = c   (if-lines execute conditionally)
- Generic symbol values (user decision 12-23): a slot value is a sequence of NPOS character positions (digits here, LSB first),
  each a distribution over the alphabet. Updates are done by a small recurrent unit that walks the positions (carry-like state);
  no number-specific arithmetic is built in.
- Slots are bound to variables by first appearance; the slot key = body encoding of the variable name.
- Splits: train names pool A, L=2..8; eval: held (pool A, new programs), novel (pool B names unseen in training), L up to 16.

  python scripts/v9/x_trace.py --arm wb --out runs/v9/xtrace_wb --device cuda
  arms: wb (workbench), probe (MLP on body states of the program + query), lm (body answers directly, eval only)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

NSLOT = 4; NPOS = 3; NCH = 10; MAXV = 999
POOL_A = ["a", "b", "c", "x", "y", "z", "n", "m", "total", "count", "s", "k"]
POOL_B = ["p", "q", "r", "u", "w", "acc", "val", "num", "res", "t", "d", "h"]


RAND_NAMES = False
RAND_FRAC = 1.0
EVAL_B = 32
KW = {"if", "in", "is", "or", "and", "not", "def", "for", "max", "min", "print", "as", "del", "pass"}


def rand_name(rng):
    while True:
        n = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(1, 6)))
        if rng.random() < 0.3:
            n += rng.choice(["_", ""]) + rng.choice(["1", "2", "x", "val", "sum"])
        if n not in KW and n not in POOL_B:
            return n


def gen_program(rng, L, split):
    if split == "train" and RAND_NAMES and rng.random() < RAND_FRAC:
        names = []
        while len(names) < NSLOT:
            n = rand_name(rng)
            if n not in names:
                names.append(n)
    else:
        pool = POOL_B if split == "novel" else POOL_A
        names = rng.sample(pool, NSLOT)
    vals = {}
    lines, states = [], []
    tries = 0
    while len(lines) < L and tries < 400:
        tries += 1
        known = [v for v in names if v in vals]
        v = rng.choice(names) if known else rng.choice(names)
        c = rng.randint(0, 20)
        op = rng.choice(["set", "copy", "addc", "subc", "addv", "mulc", "wplus", "wminu", "max", "min", "mod", "div", "ifgt", "ifeq"])
        if not known:
            op = "set"
        w = rng.choice(known) if known else None
        u = rng.choice(known) if known else None
        new = dict(vals)
        try:
            if op == "set":
                ln = f"{v} = {c}"; new[v] = c
            elif op == "copy":
                ln = f"{v} = {w}"; new[v] = vals[w]
            elif op == "addc":
                if v not in vals: continue
                ln = f"{v} += {c}"; new[v] = vals[v] + c
            elif op == "subc":
                if v not in vals: continue
                ln = f"{v} -= {c}"; new[v] = vals[v] - c
            elif op == "addv":
                if v not in vals: continue
                ln = f"{v} += {w}"; new[v] = vals[v] + vals[w]
            elif op == "mulc":
                if v not in vals: continue
                c = rng.randint(2, 5); ln = f"{v} *= {c}"; new[v] = vals[v] * c
            elif op == "wplus":
                ln = f"{v} = {w} + {c}"; new[v] = vals[w] + c
            elif op == "wminu":
                ln = f"{v} = {w} - {u}"; new[v] = vals[w] - vals[u]
            elif op == "max":
                ln = f"{v} = max({w}, {c})"; new[v] = max(vals[w], c)
            elif op == "min":
                ln = f"{v} = min({w}, {u})"; new[v] = min(vals[w], vals[u])
            elif op == "mod":
                c = rng.randint(2, 9); ln = f"{v} = {w} % {c}"; new[v] = vals[w] % c
            elif op == "div":
                c = rng.randint(2, 9); ln = f"{v} = {w} // {c}"; new[v] = vals[w] // c
            elif op == "ifgt":
                if v not in vals: continue
                d = rng.randint(1, 20); ln = f"if {w} > {c}: {v} += {d}"
                if vals[w] > c: new[v] = vals[v] + d
            elif op == "ifeq":
                ln = f"if {w} == {u}: {v} = {c}"
                if vals[w] == vals[u]: new[v] = c
        except KeyError:
            continue
        if any(not (0 <= x <= MAXV) for x in new.values()):
            continue
        vals = new; lines.append(ln); states.append([vals.get(n) for n in names])
    q = rng.choice([n for n in names if n in vals])
    return names, lines, states, q


def digits(x):
    return [(x // 10 ** i) % 10 for i in range(NPOS)]  # LSB first


class Body(nn.Module):
    """frozen LM: per-line mean pool (layers), name encodings, and the program+query last-token state for the probe"""

    def __init__(self, path, device, layers=(8, 16), load4bit=False):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "right"
        if load4bit:
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
            self.lm = AutoModelForCausalLM.from_pretrained(path, quantization_config=q, device_map=device).eval()
        else:
            self.lm = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()
        for p in self.lm.parameters():
            p.requires_grad_(False)
        self.layers = layers; self.dev = device
        self.dim = self.lm.config.get_text_config().hidden_size * len(layers)

    @torch.no_grad()
    def states(self, texts):
        enc = self.tok(texts, return_offsets_mapping=True, padding=True, return_tensors="pt")
        off = enc.pop("offset_mapping")
        hs = self.lm(**{k: v.to(self.dev) for k, v in enc.items()}, output_hidden_states=True, logits_to_keep=1).hidden_states
        return torch.cat([hs[l] for l in self.layers], -1).float(), off, enc["attention_mask"]

    @torch.no_grad()
    def forward(self, progs, tok=False, TT=16):
        """progs: list of (names, lines, query). returns line enc [B,L,D], name enc [B,NSLOT,D], last-token enc [B,D]
        tok=True: also per-line token states [B,L,TT,D] + mask, and name keys taken in context (first occurrence)"""
        texts, spans, nspans = [], [], []
        for names, lines, q in progs:
            text = ""; sp = []
            for ln in lines:
                st = len(text); text += ln; sp.append((st, len(text))); text += "\n"
            text += f"print({q})\n# output:"
            texts.append(text); spans.append(sp)
        H, off, am = self.states(texts)
        B = len(progs); Lm = max(len(p[1]) for p in progs)
        out = torch.zeros(B, Lm, H.shape[-1], device=self.dev)
        last = torch.zeros(B, H.shape[-1], device=self.dev)
        for b in range(B):
            o = off[b]; valid = am[b].bool()
            for i, (s, e) in enumerate(spans[b]):
                m = valid & (o[:, 0] >= s) & (o[:, 1] <= e) & (o[:, 1] > o[:, 0])
                if m.any():
                    out[b, i] = H[b, m.to(self.dev)].mean(0)
            last[b] = H[b, int(am[b].sum()) - 1]
        # name encodings (each name alone)
        allnames = [n for p in progs for n in p[0]]
        Hn, offn, amn = self.states(allnames)
        ne = torch.stack([Hn[i, :int(amn[i].sum())].mean(0) for i in range(len(allnames))]).view(B, NSLOT, -1)
        if not tok:
            return out, ne, last
        import re
        tk = torch.zeros(B, Lm, TT, H.shape[-1], device=self.dev); tm = torch.zeros(B, Lm, TT, dtype=torch.bool, device=self.dev)
        kin = ne.clone()
        for b in range(B):
            o = off[b]; valid = am[b].bool()
            for i, (s0, e0) in enumerate(spans[b]):
                m = (valid & (o[:, 0] >= s0) & (o[:, 1] <= e0) & (o[:, 1] > o[:, 0])).nonzero().flatten()[:TT]
                if len(m):
                    tk[b, i, :len(m)] = H[b, m.to(self.dev)]; tm[b, i, :len(m)] = True
            for j, nm in enumerate(progs[b][0]):
                mt = re.search(r"\b%s\b" % re.escape(nm), texts[b])
                if mt:
                    m = valid & (o[:, 1] > mt.start()) & (o[:, 0] < mt.end())
                    if m.any():
                        kin[b, j] = H[b, m.to(self.dev)].mean(0)
        return out, kin, last, tk, tm


class CharBody(nn.Module):
    """baseline reader without pretraining: trainable char GRU over each line and each name"""

    def __init__(self, dim=128):
        super().__init__()
        self.emb = nn.Embedding(128, 32, padding_idx=0); self.gru = nn.GRU(32, dim, batch_first=True); self.dim = dim

    def enc(self, strs, M=32):
        ids = torch.zeros(len(strs), M, dtype=torch.long)
        for i, s in enumerate(strs):
            x = [min(ord(ch), 127) or 1 for ch in s][:M]; ids[i, :len(x)] = torch.tensor(x)
        _, h = self.gru(self.emb(ids.to(self.emb.weight.device)))
        return h[-1]

    def forward(self, progs):
        B = len(progs); Lm = max(len(p[1]) for p in progs)
        lines = [p[1][i] if i < len(p[1]) else "" for p in progs for i in range(Lm)]
        E = self.enc(lines).view(B, Lm, -1)
        K = self.enc([n for p in progs for n in p[0]]).view(B, NSLOT, -1)
        return E, K, E[:, -1]


class Workbench(nn.Module):
    """slots with generic char-sequence values; per line: select write slot + read slots by attention over name keys,
    then a recurrent unit walks the NPOS positions (LSB first) producing the new value; gated write."""

    def __init__(self, din, d=192, hid=256):
        super().__init__()
        self.lp = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d))
        self.kp = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d))
        self.q_write = nn.Linear(d, d); self.q_read = nn.Linear(d, 2 * d)
        self.cell = nn.GRUCell(d + 3 * NCH + 3 * NPOS + d, hid)
        self.pos = nn.Embedding(NPOS, NPOS)
        self.h0 = nn.Linear(d + d, hid)
        self.out = nn.Linear(hid, NCH + 1)  # char dist + gate logit (per position)
        self.d = d

    def run(self, E, K, Ls):
        B, L, _ = E.shape
        E = self.lp(E); K = self.kp(K)                                         # [B,L,d], [B,S,d]
        st = torch.zeros(B, NSLOT, NPOS, NCH, device=E.device); st[..., 0] = 1.0  # undefined -> 0
        outs = []
        for t in range(L):
            e = E[:, t]
            aw = F.softmax(torch.einsum("bd,bsd->bs", self.q_write(e), K) / self.d ** .5, -1)   # write slot
            qr = self.q_read(e).view(B, 2, self.d)
            ar = F.softmax(torch.einsum("brd,bsd->brs", qr, K) / self.d ** .5, -1)             # 2 read slots
            rd = torch.einsum("brs,bspc->brpc", ar, st)                                        # [B,2,P,C]
            own = torch.einsum("bs,bspc->bpc", aw, st)
            kw = torch.einsum("bs,bsd->bd", aw, K)
            h = torch.tanh(self.h0(torch.cat([e, kw], -1)))
            newv, gates = [], []
            for p in range(NPOS):
                x = torch.cat([e, own[:, p], rd[:, 0, p], rd[:, 1, p], self.pos.weight[p][None].expand(B, -1),
                               torch.zeros(B, NPOS * 2, device=E.device), kw], -1)
                h = self.cell(x, h)
                o = self.out(h)
                newv.append(F.softmax(o[:, :NCH], -1)); gates.append(o[:, NCH])
            newv = torch.stack(newv, 1)                                            # [B,P,C]
            g = torch.sigmoid(torch.stack(gates, 1).mean(1))[:, None, None, None] * aw[:, :, None, None]
            st_new = g * newv[:, None] + (1 - g) * st
            live = (t < Ls).float().to(E.device)[:, None, None, None]
            st = live * st_new + (1 - live) * st
            outs.append(st)
        return outs


class Workbench2(nn.Module):
    """v2: reads token states of each line (attention picks the write target / read sources / constants),
    slot keys = in-context name states, bidirectional walk over the character positions."""

    def __init__(self, din, d=192, hid=256):
        super().__init__()
        self.lp = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d))
        self.tp = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d))
        self.kp = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d))
        self.qs = nn.Linear(d, 4 * d)          # 4 token-pooling queries: write, read1, read2, const
        self.bwd = nn.GRUCell(d + 3 * NCH + NPOS, hid)
        self.fwd = nn.GRUCell(d + 3 * NCH + NPOS + hid, hid)
        self.pos = nn.Embedding(NPOS, NPOS)
        self.h0 = nn.Linear(2 * d, hid)
        self.out = nn.Linear(hid, NCH + 1)
        self.d = d

    def run(self, E, K, Ls, TK, TM):
        B, L, _ = E.shape; d = self.d
        E = self.lp(E); K = self.kp(K); TK = self.tp(TK)                      # TK [B,L,T,d]
        st = torch.zeros(B, NSLOT, NPOS, NCH, device=E.device); st[..., 0] = 1.0
        outs = []
        for t in range(L):
            e = E[:, t]; tk = TK[:, t]; tm = TM[:, t]
            q = self.qs(e).view(B, 4, d)
            sc = torch.einsum("bqd,btd->bqt", q, tk) / d ** .5
            sc = sc.masked_fill(~tm[:, None], -1e4)
            pv = torch.einsum("bqt,btd->bqd", F.softmax(sc, -1), tk)           # pooled vectors [B,4,d]
            att = F.softmax(torch.einsum("bqd,bsd->bqs", pv[:, :3], K) / d ** .5, -1)  # write, read1, read2 over slots
            aw, ar = att[:, 0], att[:, 1:]
            rd = torch.einsum("brs,bspc->brpc", ar, st)
            own = torch.einsum("bs,bspc->bpc", aw, st)
            ctx = pv[:, 3] + e
            hb = torch.tanh(self.h0(torch.cat([ctx, pv[:, 0]], -1)))
            back = [None] * NPOS
            for p in reversed(range(NPOS)):                                     # MSB -> LSB context pass
                hb = self.bwd(torch.cat([ctx, own[:, p], rd[:, 0, p], rd[:, 1, p], self.pos.weight[p][None].expand(B, -1)], -1), hb)
                back[p] = hb
            h = hb; newv, gates = [], []
            for p in range(NPOS):                                               # LSB -> MSB output pass
                h = self.fwd(torch.cat([ctx, own[:, p], rd[:, 0, p], rd[:, 1, p], self.pos.weight[p][None].expand(B, -1), back[p]], -1), h)
                o = self.out(h); newv.append(F.softmax(o[:, :NCH], -1)); gates.append(o[:, NCH])
            newv = torch.stack(newv, 1)
            g = torch.sigmoid(torch.stack(gates, 1).mean(1))[:, None, None, None] * aw[:, :, None, None]
            st_new = g * newv[:, None] + (1 - g) * st
            live = (t < Ls).float().to(E.device)[:, None, None, None]
            st = live * st_new + (1 - live) * st
            outs.append(st)
        return outs


class Probe(nn.Module):
    def __init__(self, din, hid=512):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(),
                                 nn.Linear(hid, NPOS * NCH))

    def forward(self, last):
        return F.softmax(self.net(last).view(-1, NPOS, NCH), -1)


def make_batch(rng, B, L, split, lmin=2, lmax=8):
    ex = [gen_program(rng, L or rng.randint(lmin, lmax), split) for _ in range(B)]
    Lm = max(len(e[1]) for e in ex)
    tg = torch.zeros(B, Lm, NSLOT, NPOS, dtype=torch.long)
    for b, (names, lines, states, q) in enumerate(ex):
        for t in range(Lm):
            s = states[min(t, len(states) - 1)]
            for i, v in enumerate(s):
                tg[b, t, i] = torch.tensor(digits(v or 0))
    Ls = torch.tensor([len(e[1]) for e in ex])
    qi = torch.tensor([e[0].index(e[3]) for e in ex])
    ans = torch.stack([tg[b, Ls[b] - 1, qi[b]] for b in range(B)])            # [B,P]
    progs = [(e[0], e[1], e[3]) for e in ex]
    return progs, tg, Ls, qi, ans


@torch.no_grad()
def lm_direct(body, progs):
    """the body answers directly (no CoT): greedy digits after '# output:'"""
    tok = body.tok; tok.padding_side = "left"
    texts = ["\n".join(l) + f"\nprint({q})\n# output: " for _, l, q in progs]
    enc = tok(texts, padding=True, return_tensors="pt").to(body.dev)
    out = body.lm.generate(**enc, max_new_tokens=5, do_sample=False)
    tok.padding_side = "right"
    res = []
    for o in out[:, enc["input_ids"].shape[1]:]:
        s = tok.decode(o, skip_special_tokens=True).strip().split()
        res.append(s[0] if s else "")
    return res


COT_SHOT = ("a = 4\nb = a + 3\nif b > 5: a += 2\nc = max(a, b)\nprint(c)\n"
            "# trace: a=4 | b=7 | a=6 | c=7\n# output: 7\n\n")


@torch.no_grad()
def lm_cot(body, progs):
    """the body writes a token trace (one value per line) before answering: the explicit-CoT reference"""
    tok = body.tok; tok.padding_side = "left"
    texts = [COT_SHOT + "\n".join(l) + f"\nprint({q})\n# trace:" for _, l, q in progs]
    enc = tok(texts, padding=True, return_tensors="pt").to(body.dev)
    L = max(len(l) for _, l, _ in progs)
    out = body.lm.generate(**enc, max_new_tokens=10 * L + 12, do_sample=False)
    tok.padding_side = "right"
    res = []
    for o in out[:, enc["input_ids"].shape[1]:]:
        s = tok.decode(o, skip_special_tokens=True)
        i = s.find("# output:")
        res.append(s[i + 9:].strip().split()[0] if i >= 0 and s[i + 9:].strip() else "")
    return res


@torch.no_grad()
def evaluate(arm, body, net, n=128, Ls=(2, 4, 8, 12, 16)):
    if net is not None:
        net.eval()
    if isinstance(body, CharBody):
        body.eval()
    res = {}
    for split in ("held", "novel"):
        rng = random.Random(4321)
        for L in Ls:
            acc = 0; tot = 0
            for _ in range(n // EVAL_B):
                progs, tg, Lv, qi, ans = make_batch(rng, EVAL_B, L, split)
                if arm in ("lm", "lmcot"):
                    pred = lm_direct(body, progs) if arm == "lm" else lm_cot(body, progs)
                    gold = [str(int(sum(int(d) * 10 ** i for i, d in enumerate(a.tolist())))) for a in ans]
                    acc += sum(p == g for p, g in zip(pred, gold)); tot += len(gold); continue
                if arm == "wb2":
                    E, K, last, TK, TM = body(progs, tok=True)
                    st = net.run(E, K, Lv, TK, TM)[-1]
                    pv = st[torch.arange(len(progs)), qi.to(st.device)].argmax(-1).cpu()
                elif arm in ("wb", "wbchar"):
                    E, K, last = body(progs)
                    st = net.run(E, K, Lv)[-1]
                    pv = st[torch.arange(len(progs)), qi.to(st.device)].argmax(-1).cpu()
                else:
                    E, K, last = body(progs)
                    pv = net(last).argmax(-1).cpu()
                acc += int((pv == ans).all(-1).sum()); tot += len(progs)
            res[f"{split}_L{L}"] = round(acc / tot, 3)
    if net is not None:
        net.train()
    if isinstance(body, CharBody):
        body.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["wb", "wb2", "probe", "lm", "lmcot", "wbchar"], default="wb")
    ap.add_argument("--model", default=os.path.expanduser("~/hf/Qwen3.5-0.8B"))
    ap.add_argument("--layers", default="8,16")
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True); ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-n", type=int, default=128); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-trace", action="store_true", help="ablation: only the final answer is supervised")
    ap.add_argument("--lmax", type=int, default=8)
    ap.add_argument("--rand-names", action="store_true", help="train on random identifiers (novel = pool B still unseen)")
    ap.add_argument("--load4bit", action="store_true")
    ap.add_argument("--grokfast", type=float, default=0.0, help="Grokfast-EMA lambda (0 = off): amplify the slow gradient component")
    ap.add_argument("--grokfast-alpha", type=float, default=0.98)
    ap.add_argument("--stop-at", type=int, default=0, help="end early at this step (schedule still uses --steps)")
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--rand-frac", type=float, default=1.0, help="share of training programs with random names")
    ap.add_argument("--init", default="", help="dir with net.pt (+ body.pt for wbchar) to start from")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    global RAND_NAMES, RAND_FRAC, EVAL_B
    RAND_NAMES = a.rand_names; RAND_FRAC = a.rand_frac; EVAL_B = a.eval_batch
    torch.manual_seed(a.seed)
    if a.device == "cuda":
        try:
            from iyafai.softstart import ramp
            ramp(a.device)
        except ImportError:
            pass
    if a.arm == "wbchar":
        body = CharBody().to(a.device)
    else:
        body = Body(a.model, a.device, tuple(int(x) for x in a.layers.split(",")), a.load4bit)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    if a.arm in ("lm", "lmcot"):
        r = evaluate(a.arm, body, None, n=a.eval_n); print(a.arm, r); log.write(json.dumps({"step": 0, **r}) + "\n"); return
    net = (Workbench2(body.dim) if a.arm == "wb2" else Workbench(body.dim) if a.arm in ("wb", "wbchar") else Probe(body.dim)).to(a.device)
    if a.init:
        net.load_state_dict(torch.load(os.path.join(a.init, "net.pt"), map_location=a.device))
        bp = os.path.join(a.init, "body.pt")
        if a.arm == "wbchar" and os.path.exists(bp):
            body.load_state_dict(torch.load(bp, map_location=a.device))
    params = list(net.parameters()) + (list(body.parameters()) if a.arm == "wbchar" else [])
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    rng = random.Random(a.seed); t0 = time.time(); gf_ema = {}
    for step in range(1, a.steps + 1):
        progs, tg, Ls, qi, ans = make_batch(rng, a.batch, None, "train", lmax=a.lmax)
        if a.arm == "wb2":
            E, K, last, TK, TM = body(progs, tok=True)
        else:
            E, K, last = body(progs)
        tg = tg.to(a.device); ans = ans.to(a.device)
        if a.arm in ("wb", "wbchar", "wb2"):
            outs = net.run(E, K, Ls, TK, TM) if a.arm == "wb2" else net.run(E, K, Ls)
            loss = 0
            for t, st in enumerate(outs):                                   # per-line trace supervision, all slots
                loss = loss + F.nll_loss(torch.log(st + 1e-6).reshape(-1, NCH), tg[:, t].reshape(-1))
            loss = loss / len(outs)
            if a.no_trace:
                loss = 0.0 * loss
            fin = outs[-1][torch.arange(len(progs)), qi.to(a.device)]
            loss = loss + F.nll_loss(torch.log(fin + 1e-6).reshape(-1, NCH), ans.reshape(-1))
        else:
            pv = net(last)
            loss = F.nll_loss(torch.log(pv + 1e-6).reshape(-1, NCH), ans.reshape(-1))
        opt.zero_grad(); loss.backward()
        if a.grokfast > 0:                                                  # Grokfast-EMA (Lee et al. 2024)
            for p_ in params:
                if p_.grad is None:
                    continue
                st_ = gf_ema.get(p_)
                gf_ema[p_] = p_.grad.detach().clone() if st_ is None else st_.mul_(a.grokfast_alpha).add_(p_.grad.detach(), alpha=1 - a.grokfast_alpha)
                p_.grad.add_(gf_ema[p_], alpha=a.grokfast)
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        if step % 200 == 0:
            print(f"step {step} loss {loss.item():.4f} {(time.time() - t0) / step:.3f}s/step", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate(a.arm, body, net, n=a.eval_n); print("step", step, json.dumps(r), flush=True)
            log.write(json.dumps({"step": step, **r}) + "\n"); log.flush()
            torch.save(net.state_dict(), os.path.join(a.out, "net.pt"))
            if a.arm == "wbchar":
                torch.save(body.state_dict(), os.path.join(a.out, "body.pt"))
            if a.stop_at and step >= a.stop_at:
                break


if __name__ == "__main__":
    main()
