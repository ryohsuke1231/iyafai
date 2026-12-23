"""X-THINK-PRE (12-22): latent-think register workbench on top of a frozen pretrained LM's hidden states.

Question: does reading program lines through pretrained hidden states make the latent interpreter robust to phrasings it
never saw in training (the v4/v5 interpreter failed on new phrasings)?

- Programs: 3 registers mod 10 (same ops as x_think_lang2), EN/JA mixed.
- Train phrasings: templates 0,1 of each op. Test: template 2 (held-out) and NOVEL phrasings written separately.
- Encoder "pre": frozen Qwen3.5 (0.8B) hidden states of the whole program, mean-pooled per line at two layers -> linear.
  Encoder "char": the original char GRU (baseline).
- Workbench: per-register update MLP over [line enc, reg emb, full register distribution] with a write gate; one latent step per
  line (+1 end step); answer = register x after the last line. Trained on L=2..8, evaluated on L up to 32.

  python scripts/v9/x_think_pre.py --enc pre --model ~/hf/Qwen3.5-0.8B --out runs/v9/xthinkpre_pre --device cuda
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

REGS = ["x", "y", "z"]; NREG = 3; NVAL = 10; UNDEF = NVAL

T = {  # op -> lang -> list of templates; index 0,1 train, 2 held-out
    "set": {"en": [lambda r, c: f"set {r} to {c}", lambda r, c: f"let {r} be {c}", lambda r, c: f"{r} becomes {c}"],
            "ja": [lambda r, c: f"{r}を{c}にする", lambda r, c: f"{r}は{c}にする", lambda r, c: f"{r}を{c}に設定"]},
    "add": {"en": [lambda r, c: f"add {c} to {r}", lambda r, c: f"increase {r} by {c}", lambda r, c: f"{r} plus {c}"],
            "ja": [lambda r, c: f"{r}に{c}を足す", lambda r, c: f"{r}に{c}を加える", lambda r, c: f"{r}を{c}増やす"]},
    "sub": {"en": [lambda r, c: f"subtract {c} from {r}", lambda r, c: f"decrease {r} by {c}", lambda r, c: f"{r} minus {c}"],
            "ja": [lambda r, c: f"{r}から{c}を引く", lambda r, c: f"{r}を{c}減らす", lambda r, c: f"{r}から{c}を除く"]},
    "mul": {"en": [lambda r, c: f"multiply {r} by {c}", lambda r, c: f"times {r} by {c}", lambda r, c: f"{r} times {c}"],
            "ja": [lambda r, c: f"{r}を{c}倍する", lambda r, c: f"{r}に{c}を掛ける", lambda r, c: f"{r}を{c}倍"]},
    "copy": {"en": [lambda s, d: f"copy {s} to {d}", lambda s, d: f"set {d} to {s}", lambda s, d: f"{d} becomes {s}"],
             "ja": [lambda s, d: f"{s}を{d}にコピーする", lambda s, d: f"{d}を{s}にする", lambda s, d: f"{d}を{s}と同じにする"]},
    "addv": {"en": [lambda r, d: f"add {d} to {r}", lambda r, d: f"increase {r} by {d}", lambda r, d: f"{r} plus {d}"],
             "ja": [lambda r, d: f"{r}に{d}を足す", lambda r, d: f"{r}に{d}を加える", lambda r, d: f"{r}を{d}だけ増やす"]},
}
NOVEL = {  # never used in training; written to differ in wording and word order
    "set": {"en": [lambda r, c: f"put {c} into {r}", lambda r, c: f"{r} is now {c}", lambda r, c: f"assign the value {c} to {r}"],
            "ja": [lambda r, c: f"{r}に{c}を入れる", lambda r, c: f"{r}の値を{c}に変える", lambda r, c: f"{c}を{r}に代入"]},
    "add": {"en": [lambda r, c: f"bump {r} up by {c}", lambda r, c: f"raise {r} by {c}", lambda r, c: f"{r} gets {c} more"],
            "ja": [lambda r, c: f"{r}を{c}だけ大きくする", lambda r, c: f"{r}に{c}をプラス", lambda r, c: f"{r}へ{c}を加算"]},
    "sub": {"en": [lambda r, c: f"take {c} away from {r}", lambda r, c: f"lower {r} by {c}", lambda r, c: f"reduce {r} by {c}"],
            "ja": [lambda r, c: f"{r}を{c}だけ小さくする", lambda r, c: f"{r}から{c}をマイナス", lambda r, c: f"{r}より{c}を減算"]},
    "mul": {"en": [lambda r, c: f"scale {r} by {c}", lambda r, c: f"make {r} {c} times bigger", lambda r, c: f"{r} multiplied by {c}"],
            "ja": [lambda r, c: f"{r}に{c}を乗じる", lambda r, c: f"{r}を{c}倍にする", lambda r, c: f"{r}へ{c}を乗算"]},
    "copy": {"en": [lambda s, d: f"make {d} equal to {s}", lambda s, d: f"duplicate {s} into {d}", lambda s, d: f"{d} takes the value of {s}"],
             "ja": [lambda s, d: f"{s}の値を{d}に写す", lambda s, d: f"{d}に{s}を代入", lambda s, d: f"{d}を{s}と等しくする"]},
    "addv": {"en": [lambda r, d: f"add the value of {d} to {r}", lambda r, d: f"{r} grows by {d}", lambda r, d: f"raise {r} by {d}"],
             "ja": [lambda r, d: f"{r}に{d}の値を足す", lambda r, d: f"{r}を{d}の分だけ増やす", lambda r, d: f"{r}へ{d}を加算"]},
}


TRAIN_TMPL = 2
EXTRA = {}   # op -> lang -> list of callables (generated phrasings, train only)
PH = {"set": ("r", "c"), "add": ("r", "c"), "sub": ("r", "c"), "mul": ("r", "c"), "copy": ("s", "d"), "addv": ("r", "d")}


# key words of the NOVEL test phrasings: generated training phrasings containing any of them are dropped (keeps the test novel)
NOVEL_KEYS = ["put", "is now", "assign", "bump", "raise", "gets", "more", "take", "away", "lower", "reduce", "scale", "bigger",
              "multiplied", "equal", "duplicate", "takes the value", "grows", "value of",
              "入れ", "値を", "変え", "代入", "大きく", "プラス", "加算", "小さく", "マイナス", "減算", "乗じ", "乗算", "写", "等し", "分だけ", "へ"]


def load_templates(path):
    d = json.load(open(path, encoding="utf-8"))
    for op, langs in d.items():
        a1, a2 = PH[op]
        for lang, ts in langs.items():
            ts = [t for t in ts if not any(k in t.lower() for k in NOVEL_KEYS)]
            print(f"templates {op} {lang}: {len(ts)} kept", flush=True)
            EXTRA.setdefault(op, {})[lang] = [
                (lambda t, a1=a1, a2=a2: (lambda u, v: t.replace("{" + a1 + "}", str(u)).replace("{" + a2 + "}", str(v))))(t) for t in ts]


def pick(rng, op, lang, split):
    if split == "train":
        pool = T[op][lang][:TRAIN_TMPL] + EXTRA.get(op, {}).get(lang, [])
        return pool[rng.randrange(len(pool))]
    if split == "held":
        return T[op][lang][2]
    return rng.choice(NOVEL[op][lang])


def gen_program(rng, L, split):
    lines, states = [], []
    vals = {r: None for r in REGS}
    lang = lambda: rng.choice(["en", "ja"])
    c = rng.randrange(NVAL); vals["x"] = c
    lines.append(pick(rng, "set", lang(), split)("x", c)); states.append(tuple(vals[r] for r in REGS))
    for _ in range(1, L):
        defined = [r for r in REGS if vals[r] is not None]
        kinds = ["set", "add", "sub", "mul"] + (["copy", "addv", "addv"] if len(defined) >= 2 else [])
        k = rng.choice(kinds); c = rng.randrange(NVAL)
        if k == "set":
            r = rng.choice(REGS); vals[r] = c; line = pick(rng, k, lang(), split)(r, c)
        elif k in ("add", "sub", "mul"):
            r = rng.choice(defined); v = vals[r]
            vals[r] = (v + c) % NVAL if k == "add" else (v - c) % NVAL if k == "sub" else (v * c) % NVAL
            line = pick(rng, k, lang(), split)(r, c)
        elif k == "copy":
            s = rng.choice(defined); d = rng.choice([q for q in REGS if q != s]); vals[d] = vals[s]
            line = pick(rng, k, lang(), split)(s, d)
        else:
            r = rng.choice(defined); d = rng.choice([q for q in defined if q != r]); vals[r] = (vals[r] + vals[d]) % NVAL
            line = pick(rng, k, lang(), split)(r, d)
        lines.append(line); states.append(tuple(vals[r] for r in REGS))
    return lines, states


class PreEncoder(nn.Module):
    """frozen LM; per-line mean pool of layers la, lb over the line's tokens (in program context)"""

    def __init__(self, path, device, layers=(8, 16), load4bit=False):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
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
    def forward(self, programs):
        texts, spans = [], []
        for lines in programs:
            text = ""; sp = []
            for ln in lines:
                st = len(text); text += ln; sp.append((st, len(text))); text += "\n"
            texts.append(text); spans.append(sp)
        enc = self.tok(texts, return_offsets_mapping=True, padding=True, return_tensors="pt")
        off = enc.pop("offset_mapping")
        hs = self.lm(**{k: v.to(self.dev) for k, v in enc.items()}, output_hidden_states=True, logits_to_keep=1).hidden_states  # no full-vocab logits
        H = torch.cat([hs[l] for l in self.layers], -1).float()             # [B, Tt, dim]
        B = len(programs); Lm = max(len(p) for p in programs)
        out = torch.zeros(B, Lm, H.shape[-1], device=self.dev)
        am = enc["attention_mask"]
        for b in range(B):
            o = off[b]; valid = am[b].bool()
            for i, (s, e) in enumerate(spans[b]):
                m = valid & (o[:, 0] >= s) & (o[:, 1] <= e) & (o[:, 1] > o[:, 0])
                if m.any():
                    out[b, i] = H[b, m.to(self.dev)].mean(0)
        return out


class CharEncoder(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        chars = set()
        for op in T.values():
            for fs in op.values():
                for f in fs[:2]:
                    for r in REGS:
                        for c in [str(i) for i in range(10)] + REGS:
                            chars |= set(f(r, c))
        self.chv = {c: i + 1 for i, c in enumerate(sorted(chars))}
        self.emb = nn.Embedding(len(self.chv) + 2, 32, padding_idx=0); self.gru = nn.GRU(32, dim, batch_first=True)
        self.dim = dim; self.dev = None

    def forward(self, programs):
        dev = self.emb.weight.device
        B = len(programs); Lm = max(len(p) for p in programs); M = 40
        ids = torch.zeros(B, Lm, M, dtype=torch.long)
        for b, p in enumerate(programs):
            for i, ln in enumerate(p):
                x = [self.chv.get(ch, len(self.chv) + 1) for ch in ln][:M]
                ids[b, i, :len(x)] = torch.tensor(x)
        _, h = self.gru(self.emb(ids.to(dev).view(B * Lm, M)))
        return h[-1].view(B, Lm, -1)


class Workbench(nn.Module):
    def __init__(self, din, enc=128, hid=256):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, enc))
        self.end = nn.Parameter(torch.randn(enc) * 0.02)
        self.reg = nn.Embedding(NREG, 16)
        self.update = nn.Sequential(nn.Linear(enc + 16 + NREG * NVAL, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(),
                                    nn.Linear(hid, NVAL + 1))

    def run(self, E, r):
        B, L, _ = E.shape
        E = self.proj(E)
        st = torch.full((B, NREG, NVAL), 1.0 / NVAL, device=E.device)
        re = self.reg.weight[None].expand(B, -1, -1)
        outs = []
        for t in range(r):
            et = E[:, t] if t < L else self.end[None].expand(B, -1)
            inp = torch.cat([et[:, None].expand(B, NREG, -1), re, st.reshape(B, 1, -1).expand(B, NREG, -1)], -1)
            raw = self.update(inp)
            g = torch.sigmoid(raw[..., NVAL:])
            st = g * F.softmax(raw[..., :NVAL], -1) + (1 - g) * st
            outs.append((st, raw[..., :NVAL]))
        return outs


def batch(rng, B, L, split, lmin=2, lmax=8):
    ex = [gen_program(rng, L or rng.randint(lmin, lmax), split) for _ in range(B)]
    Lm = max(len(e[0]) for e in ex)
    tg = torch.full((B, Lm, NREG), UNDEF, dtype=torch.long)
    Ls = torch.tensor([len(e[0]) for e in ex])
    for b, (lines, states) in enumerate(ex):
        for t, s in enumerate(states):
            tg[b, t] = torch.tensor([UNDEF if v is None else v for v in s])
        tg[b, len(lines):] = tg[b, len(lines) - 1]
    ans = tg[torch.arange(B), Ls - 1, 0]
    return [e[0] for e in ex], tg, Ls, ans


@torch.no_grad()
def evaluate(enc, wb, dev, n=128, Ls=(2, 4, 8, 12, 16, 24, 32)):
    wb.eval(); res = {}
    for split in ("train", "held", "novel"):
        rng = random.Random(1234)
        for L in Ls:
            acc = 0
            for _ in range(n // 32):
                progs, tg, Lv, ans = batch(rng, 32, L, split)
                st = wb.run(enc(progs), L)[-1][0]
                acc += int((st[:, 0].argmax(-1).cpu() == ans).sum())
            res[f"{split}_L{L}"] = round(acc / (n // 32 * 32), 3)
    wb.train(); return res


def _softstart(device):
    """PSU rule on the sub machine: ramp the GPU load from idle (shiki.softstart, needs PYTHONPATH=src)"""
    try:
        from iyafai.softstart import ramp
    except ImportError:
        return
    ramp(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", choices=["pre", "char"], default="pre")
    ap.add_argument("--model", default=os.path.expanduser("~/hf/Qwen3.5-0.8B"))
    ap.add_argument("--layers", default="8,16")
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True); ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--eval-n", type=int, default=128)
    ap.add_argument("--train-tmpl", type=int, default=2, help="templates per op used in training (3 = also the held-out one)")
    ap.add_argument("--load4bit", action="store_true")
    ap.add_argument("--templates", default="", help="json of generated phrasings added to training")
    a = ap.parse_args()
    global TRAIN_TMPL
    TRAIN_TMPL = a.train_tmpl
    if a.templates:
        load_templates(a.templates)
    _softstart(a.device)
    torch.manual_seed(a.seed); rng = random.Random(a.seed)
    if a.enc == "pre":
        enc = PreEncoder(a.model, a.device, tuple(int(x) for x in a.layers.split(",")), a.load4bit)
        params = []
    else:
        enc = CharEncoder().to(a.device); params = list(enc.parameters())
    wb = Workbench(enc.dim).to(a.device)
    params += list(wb.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr)
    log = []; t0 = time.time()
    for step in range(1, a.steps + 1):
        progs, tg, Ls, ans = batch(rng, a.batch, None, "train")
        tg = tg.to(a.device)
        outs = wb.run(enc(progs), int(Ls.max()))
        loss = 0
        for t, (_, lg) in enumerate(outs):     # supervise every step's register values (intermediate state = latent think trace)
            loss = loss + F.cross_entropy(lg.reshape(-1, NVAL), tg[:, t].reshape(-1), ignore_index=UNDEF)
        loss = loss / len(outs)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if step % 200 == 0:
            print(f"step {step} loss {loss.item():.4f} {(time.time()-t0)/step:.3f}s/step", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            res = evaluate(enc, wb, a.device, n=a.eval_n); log.append({"step": step, **res})
            print(f"step {step}", json.dumps(res), flush=True)
            os.makedirs(a.out, exist_ok=True)
            json.dump({"args": vars(a), "log": log}, open(os.path.join(a.out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
