"""E-CART: can a small fast-weight core turn a document into a stored memory and answer from it later?

Modes (same core weights, trained jointly; eval on new people):
  nodoc      question only (prior)                                     [eval only]
  incontext  documents in the context, then the question
  snapshot   each document read separately -> fast-weight states S summed -> question starts from S
             (attention layers start empty, so only the fast weights carry the document)
  memnet     memory-making net reads each document -> low-rank deltas (concatenated) -> question with deltas
Eval extras: snapshot from one sequential read of all docs (seq), low-rank SVD compression of S (lr<r>).

  PYTHONPATH=src .venv/bin/python -m iyafai.v4.cart --out artifacts/v4/cart/run1 --minutes 120
"""
from __future__ import annotations

SAVE_SEC = int(__import__("os").environ.get("IYAFAI_SAVE_SEC", "300"))
import argparse
import json
import math
import os
import random
import signal
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from . import cart_data as cd
from .core import Core, CoreConfig, fast_state, merge_states, lowrank_state, state_bytes, count_params, chunked_ce
from .memnet import MemNet, MemStateNet, Gate, merge_mems, mem_bytes

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
TOKP = os.path.join(ROOT, "artifacts", "c1", "data", "tokenizer.json")


class Vocab:
    """Qwen3.5 tokenizer + compact id map built from the task's text (0 = pad, 1 = unk)."""

    def __init__(self, keep: list[int] | None = None):
        self.tok = Tokenizer.from_file(TOKP)
        self.keep = keep or []
        self.fwd = {t: i + 2 for i, t in enumerate(self.keep)}

    def build(self, texts):
        ids = set()
        for t in texts:
            ids.update(self.tok.encode(t, add_special_tokens=False).ids)
        self.keep = sorted(ids)
        self.fwd = {t: i + 2 for i, t in enumerate(self.keep)}
        return self

    def __len__(self):
        return len(self.keep) + 2

    def enc(self, s: str) -> list[int]:
        return [self.fwd.get(t, 1) for t in self.tok.encode(s, add_special_tokens=False).ids]

    def dec(self, ids) -> str:
        return self.tok.decode([self.keep[i - 2] for i in ids if i >= 2])


DEV = "cpu"
SAMPLE = cd.sample            # set by --data (bios | skill)
Q_W = 0.0                     # LM weight on question tokens (lets the model write its own questions in sleep)


def lpad(seqs, masks=None):
    T = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), T, dtype=torch.long)
    m = torch.zeros(len(seqs), T)
    for i, s in enumerate(seqs):
        x[i, T - len(s):] = torch.tensor(s)
        if masks is not None:
            m[i, T - len(s):] = torch.tensor(masks[i])
    x, m = x.to(DEV), m.to(DEV)
    return x, m, x > 0


class Task:
    def __init__(self, voc: Vocab):
        self.v = voc
        self.nl = voc.enc("\n")

    def encode(self, s):
        docs = [self.v.enc(d) + self.nl for d in s["docs"]]
        prompt = self.v.enc("Q: " + s["q"]) + self.nl + self.v.enc("A:")
        ans = self.v.enc(" " + s["a"]) + self.nl
        return docs, prompt, ans


def ce_masked(core, x, w, valid, **kw):
    h = core.hidden(x[:, :-1], valid=valid[:, :-1], **kw)
    return chunked_ce(core, h, x[:, 1:], w[:, 1:])


def kd_logits(core, hs, ht, m, chunk=1024):
    """KL(teacher || student) per position, masked mean. hs/ht: (B,T,d) student/teacher hidden, m: (B,T)."""
    hs, ht, m = hs.reshape(-1, hs.shape[-1]), ht.reshape(-1, ht.shape[-1]), m.reshape(-1)
    idx = m.nonzero().squeeze(-1)
    tot = hs.new_zeros((), dtype=torch.float32)
    for i in range(0, idx.numel(), chunk):
        j = idx[i:i + chunk]
        ls = F.log_softmax(core.logits(hs[j]).float(), -1)
        lt = F.log_softmax(core.logits(ht[j]).float(), -1)
        tot = tot + (lt.exp() * (lt - ls)).sum()
    return tot / max(1, idx.numel())


def read_docs(core, docs_flat, need_h=False, lm_w=0.0):
    """Read documents separately (batched). Returns fast states (per doc), hidden, valid, LM loss on docs."""
    x, _, valid = lpad(docs_flat)
    h, st = core.hidden(x, valid=valid, return_state=True)
    lm = None
    if lm_w > 0:
        lm = chunked_ce(core, h[:, :-1], x[:, 1:], valid[:, 1:].float())
    return fast_state(st), h, valid, lm


def group_states(st: dict, B: int, k: int, w=None) -> dict:
    """Sum the k per-doc states of each sample (weighted by gate w (B,k) if given)."""
    out = {}
    for key, v in st.items():
        S = v["S"].view(B, k, *v["S"].shape[1:])
        if w is not None:
            S = S * w.view(B, k, *([1] * (S.dim() - 2))).to(S.dtype)
        out[key] = {"S": S.sum(1)}
    return out


def group_mems(mem: dict, s: torch.Tensor, B: int, k: int, w=None) -> dict:
    out = {}
    if w is not None:
        s = s * w.reshape(-1).to(s.dtype)
    for n, (A, Bm) in mem.items():
        r = A.shape[1]
        Bm = Bm * s[:, None, None]
        out[n] = (A.view(B, k * r, A.shape[2]) if k == 1 else A.view(B, k, r, -1).reshape(B, k * r, -1),
                  Bm.view(B, k, Bm.shape[1], r).permute(0, 2, 1, 3).reshape(B, Bm.shape[1], k * r))
    return out


def qa_batch(enc, with_docs: bool, doc_w: float):
    seqs, ws = [], []
    for docs, prompt, ans in enc:
        d = sum(docs, []) if with_docs else []
        seqs.append(d + prompt + ans)
        ws.append([doc_w] * len(d) + [Q_W] * len(prompt) + [1.0] * len(ans))
    return lpad(seqs, ws)


def gate_weights(core, gate, prompts, H, B, k):
    """Context summary = last hidden of the question read alone; memory key = last hidden of each doc read."""
    if gate is None:
        return None, None
    xq, _, vq = lpad(prompts)
    hq = core.hidden(xq, valid=vq)[:, -1]
    lg = gate(hq, H[:, -1].view(B, k, -1))
    return torch.sigmoid(lg), lg


def train_step(core, memnet, task, rng, args, gate=None, memstate=None):
    core.new_step()
    losses = {}
    k = rng.choice(args.k_train)
    B = args.batch
    total = 0.0
    if "incontext" in args.modes:
        enc = [task.encode(SAMPLE(rng, k, unk=rng.random() < args.unk_frac)) for _ in range(B)]
        x, w, valid = qa_batch(enc, True, args.doc_w)
        l = ce_masked(core, x, w, valid)
        losses["incontext"] = l.item()
        total = total + l
    if any(m in args.modes for m in ("snapshot", "memnet", "memstate")):
        smp = [SAMPLE(rng, k, unk=rng.random() < args.unk_frac) for _ in range(B)]
        enc = [task.encode(s_) for s_ in smp]
        flat = [d for docs, _, _ in enc for d in docs]
        x, w, valid = qa_batch(enc, False, 0.0)
        st, H, hv, lm = read_docs(core, flat, lm_w=args.doc_w)
        if lm is not None:
            total = total + args.doc_w * lm
            losses["doclm"] = lm.item()
        gw, glg = gate_weights(core, gate, [p for _, p, _ in enc], H, B, k)
        if gate is not None and args.gate_aux > 0:
            tgt = torch.zeros(B, k, device=glg.device)
            tgt[torch.arange(B), torch.tensor([s_["target"] for s_ in smp])] = 1.0
            tgt[torch.tensor([s_["unk"] for s_ in smp])] = 0.0
            la = F.binary_cross_entropy_with_logits(glg, tgt)
            total = total + args.gate_aux * la
            losses["gate"] = la.item()
        if "snapshot" in args.modes:
            S = group_states(st, B, k, gw)
            if args.train_lowrank and rng.random() < 0.5:
                S = lowrank_state(S, rng.choice([4, 8, 16]))
            l = ce_masked(core, x, w, valid, state=S, drop_attn_cache=True)
            losses["snapshot"] = l.item()
            total = total + l
        if "memstate" in args.modes:
            ms = memstate(H, hv)                                   # learned low-rank states per doc
            S2 = group_states(ms, B, k, gw)
            l = ce_masked(core, x, w, valid, state=S2, drop_attn_cache=True)
            losses["memstate"] = l.item()
            total = total + l
            if args.ms_distill > 0:                                # match the true snapshot (scale-normalised)
                ld = sum(((ms[key]["S"] - st[key]["S"].detach()) ** 2).mean() /
                         (st[key]["S"].detach() ** 2).mean().clamp(min=1e-6) for key in ms) / len(ms)
                total = total + args.ms_distill * ld
                losses["ms_dist"] = ld.item()
        if "memnet" in args.modes:
            mem, s = memnet(H, hv)
            core.set_lora(group_mems(mem, s, B, k, gw))
            if args.mn_kd > 0:
                # 2026-12-16: memnet overfits one fixed batch (LoRA path works) but never generalises from the answer
                # CE alone. Dense teacher: the snapshot path's next-token distribution over the whole question+answer
                # (the snapshot reads documents perfectly at k=1), KL on every position, not only the answer.
                hs = core.hidden(x[:, :-1], valid=valid[:, :-1])
                core.set_lora(None)
                with torch.no_grad():
                    ht = core.hidden(x[:, :-1], valid=valid[:, :-1], state=group_states(st, B, k, gw),
                                     drop_attn_cache=True)
                l = chunked_ce(core, hs, x[:, 1:], w[:, 1:])
                vm = valid[:, 1:].float()
                ld = kd_logits(core, hs, ht, vm)
                total = total + args.mn_kd * ld
                losses["mn_kd"] = ld.item()
            else:
                l = ce_masked(core, x, w, valid)
                core.set_lora(None)
            losses["memnet"] = l.item()
            total = total + l
    return total, losses


@torch.no_grad()
def evaluate(core, memnet, task, n=200, ks=(1, 4), seed=12345, bs=50, modes=None, gate=None, unk=False,
             memstate=None):
    core.eval()
    out = {}
    for k in ks:
        rng = random.Random(seed + k)
        samples = [SAMPLE(rng, k) for _ in range(n)]
        if unk:                              # A3: half of the questions are not answerable from the memories
            samples = samples[: n // 2] + [SAMPLE(rng, k, unk=True) for _ in range(n - n // 2)]
        hits, sizes = {}, {}
        for i in range(0, n, bs):
            ss = samples[i:i + bs]
            enc = [task.encode(s) for s in ss]
            B = len(ss)
            nmax = max(len(a) for _, _, a in enc) + 1
            golds = [s["a"] for s in ss]

            def score(name, ids):
                for j, g in enumerate(golds):
                    txt = task.v.dec(ids[j].tolist()).split("\n")[0].strip()
                    hits.setdefault(name, []).append(float(txt == g))
                    if unk:
                        said_unk = txt in cd.UNK.values()
                        hits.setdefault(f"{name}_ANS" if not ss[j]["unk"] else f"{name}_UNK", []).append(float(txt == g))
                        if not ss[j]["unk"]:
                            hits.setdefault(f"{name}_falseabst", []).append(float(said_unk))
                    key = f"{name}_{ss[j]['doc_lang']}{ss[j]['q_lang']}"
                    hits.setdefault(key, []).append(float(txt == g))

            prompts = [p for _, p, _ in enc]
            x, _, v = lpad(prompts)
            score("nodoc", core.generate(x, nmax, valid=v))
            x, _, v = lpad([sum(d, []) + p for d, p, _ in enc])
            score("incontext", core.generate(x, nmax, valid=v))
            flat = [d for docs, _, _ in enc for d in docs]
            st, H, hv, _ = read_docs(core, flat)
            gw, _ = gate_weights(core, gate, prompts, H, B, k)
            S = group_states(st, B, k, gw)
            x, _, v = lpad(prompts)
            score("snap", core.generate(x, nmax, state=S, valid=v, drop_attn_cache=True))
            sizes["snap"] = state_bytes({kk: {"S": vv["S"][:1]} for kk, vv in st.items()})
            for r in (4, 16):
                score(f"snap_lr{r}", core.generate(x, nmax, state=group_states(lowrank_state(st, r), B, k, gw),
                                                   valid=v, drop_attn_cache=True))
                sizes[f"snap_lr{r}"] = state_bytes({kk: {"S": vv["S"][:1]} for kk, vv in st.items()}, rank=r)
            if k > 1:                                     # one sequential read of all docs -> one state
                _, _, _, _ = None, None, None, None
                xs, _, vs = lpad([sum(d, []) for d, _, _ in enc])
                _, st2 = core.hidden(xs, valid=vs, return_state=True)
                score("snap_seq", core.generate(x, nmax, state=fast_state(st2), valid=v, drop_attn_cache=True))
            if memstate is not None:
                ms = memstate(H, hv)
                score("memstate", core.generate(x, nmax, state=group_states(ms, B, k, gw), valid=v, drop_attn_cache=True))
                sizes["memstate"] = memstate.bytes()
            if memnet is not None:
                mem, s = memnet(H, hv)
                core.set_lora(group_mems(mem, s, B, k, gw))
                score("memnet", core.generate(x, nmax, valid=v))
                core.set_lora(None)
                sizes["memnet"] = mem_bytes({kk: (a[:1], b[:1]) for kk, (a, b) in mem.items()})
        out[f"k{k}"] = {kk: round(sum(vv) / len(vv), 3) for kk, vv in hits.items()}
        out["bytes_per_doc"] = sizes
    core.train()
    return out


STOP = False


def _on_term(*_):
    global STOP
    STOP = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--steps", type=int, default=10 ** 9)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--prelude", default="DD")
    ap.add_argument("--core", default="AD")
    ap.add_argument("--coda", default="DD")
    ap.add_argument("--ternary", action="store_true")
    ap.add_argument("--modes", default="incontext,snapshot,memnet")
    ap.add_argument("--k-train", default="1,2,4")
    ap.add_argument("--doc-w", type=float, default=0.2)
    ap.add_argument("--train-lowrank", action="store_true")
    ap.add_argument("--mem-rank", type=int, default=8)
    ap.add_argument("--ms-rank", type=int, default=4, help="memstate: rank of the learned states")
    ap.add_argument("--ms-distill", type=float, default=0.1, help="memstate: weight of matching the true snapshot")
    ap.add_argument("--mn-kd", type=float, default=0.0, help="memnet: KL to the snapshot path's distribution")
    ap.add_argument("--gate", action="store_true", help="A8 thalamic gate over retrieved memories")
    ap.add_argument("--gate-aux", type=float, default=0.0, help="aux BCE on the gate (target doc = 1)")
    ap.add_argument("--k-eval", default="1,4")
    ap.add_argument("--data", default="bios", choices=list(cd.DATASETS))
    ap.add_argument("--init", default=None, help="start from this run dir (ckpt.pt + vocab.json)")
    ap.add_argument("--role", action="store_true", help="candidate 2: role-binding DeltaNet layers (D -> R)")
    ap.add_argument("--lm", default=None, help="start from a pre-trained v4 core (lm.py ckpt.pt), 65k vocab")
    ap.add_argument("--q-w", type=float, default=0.0)
    ap.add_argument("--unk-frac", type=float, default=0.0, help="A3: fraction of questions whose answer is not in memory")
    ap.add_argument("--mem-targets", default="mlp.down")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--eval-bs", type=int, default=50)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.modes = args.modes.split(",")
    args.k_train = [int(v) for v in args.k_train.split(",")]
    args.k_eval = [int(v) for v in args.k_eval.split(",")]
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    global DEV, SAMPLE, Q_W
    DEV = args.device
    SAMPLE = cd.DATASETS[args.data]
    Q_W = args.q_w

    vp = os.path.join(args.out, "vocab.json")
    init = None
    if args.init:
        init = torch.load(os.path.join(args.init, "ckpt.pt"), map_location="cpu", weights_only=False)
    lmck = None
    v64_init = init is not None and not os.path.exists(os.path.join(args.init, "vocab.json"))
    if args.lm or v64_init:                      # pre-trained v4 core (lm.py) with the 65k vocabulary
        from .data import V64
        if args.lm:
            lmck = torch.load(args.lm, map_location="cpu", weights_only=False)
        voc = V64()
    elif os.path.exists(vp):
        voc = Vocab(json.load(open(vp)))
    elif init is not None:                       # start from the init run's vocab, append new tokens at the end
        base = json.load(open(os.path.join(args.init, "vocab.json")))
        r = random.Random(999)
        texts = []
        for _ in range(4000):
            s = SAMPLE(r, 1, xling=0.5, unk=r.random() < 0.2)
            texts += s["docs"] + ["Q: " + s["q"], "A: " + s["a"], " " + s["a"], "\n"]
        new = Vocab().build(texts).keep
        voc = Vocab(base + sorted(set(new) - set(base)))
        json.dump(voc.keep, open(vp, "w"))
    else:
        r = random.Random(999)
        texts = []
        for _ in range(4000):
            s = SAMPLE(r, 1, xling=0.5, unk=r.random() < 0.2)
            texts += s["docs"] + ["Q: " + s["q"], "A: " + s["a"], "\n"]
        for tab in list(cd.TABLE.values()) + [cd.JA_SUR, cd.JA_GIV, cd.EN_FIRST, cd.EN_LAST]:
            for en, ja in tab:
                texts += [en, " " + en, ja]
        voc = Vocab().build(texts)
        json.dump(voc.keep, open(vp, "w"))
    task = Task(voc)

    cfg = CoreConfig(vocab=len(voc), d=args.d, heads=args.heads, prelude=args.prelude, core=args.core,
                     coda=args.coda, ternary=args.ternary)
    if lmck is not None:
        cfg = CoreConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in lmck["cfg"].items()})
        args.d, args.heads = cfg.d, cfg.heads
    if init is not None:                         # architecture comes from the init run
        ic = init["cfg"]
        cfg = CoreConfig(**{**{k: tuple(v) if isinstance(v, list) else v for k, v in ic.items()}, "vocab": len(voc)})
        args.d, args.heads = cfg.d, cfg.heads
    if args.role:                                # candidate 2: DeltaNet layers get the role-binding path
        cfg = CoreConfig(**{**cfg.to_dict(), **{f: getattr(cfg, f).replace("D", "R") for f in ("prelude", "core", "coda")}})
    core = Core(cfg).to(DEV)
    memnet = None
    if "memnet" in args.modes:
        mods = dict(core.named_modules())
        tg = {}
        for name, blk, _ in core.blocks():
            for t in args.mem_targets.split(","):
                lin = mods[f"{_prefix(core, name)}.{t}"]
                tg[f"{_prefix(core, name)}.{t}"] = (lin.weight.shape[1], lin.weight.shape[0])
        memnet = MemNet(args.d, tg, rank=args.mem_rank, heads=args.heads).to(DEV)
    core.to(DEV)
    if lmck is not None:
        core.load_state_dict(lmck["core"])
        print(f"core from {args.lm}", flush=True)
    if init is not None:
        sd = init["core"]
        ew = sd["emb.weight"]
        if ew.shape[0] < len(voc):               # grow the embedding for appended tokens
            extra = torch.randn(len(voc) - ew.shape[0], ew.shape[1]) * 0.02
            sd = {**sd, "emb.weight": torch.cat([ew, extra.to(ew.dtype)], 0)}
        miss, unexp = core.load_state_dict(sd, strict=False)
        assert not unexp and all(".r_" in k for k in miss), (miss, unexp)
        if memnet is not None and init.get("memnet"):
            memnet.load_state_dict(init["memnet"])
        print(f"init from {args.init}", flush=True)
    memstate = None
    if "memstate" in args.modes:
        keys = [(n, it) for n, b, _ in core.blocks() if b.kind in "DR"
                for it in range(1 if not n.startswith("m") else core.cfg.r_train[1])]
        memstate = MemStateNet(args.d, keys, core.cfg.heads, args.d // core.cfg.heads, rank=args.ms_rank).to(DEV)
    gate = Gate(args.d).to(DEV) if args.gate else None
    if gate is not None and init is not None and init.get("gate"):
        gate.load_state_dict(init["gate"])
    params = list(core.parameters()) + (list(memnet.parameters()) if memnet else []) + \
        (list(gate.parameters()) if gate else []) + (list(memstate.parameters()) if memstate else [])
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    print(f"vocab {len(voc)} core {count_params(core)/1e6:.2f}M (non-emb {count_params(core, True)/1e6:.2f}M)"
          f" memnet {count_params(memnet)/1e6 if memnet else 0:.2f}M", flush=True)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    json.dump({"args": vars(args), "cfg": cfg.to_dict()}, log)
    log.write("\n")
    rng = random.Random(args.seed)
    ckp = os.path.join(args.out, "ckpt.pt")

    def save(step, elapsed, final=False):
        torch.save({"core": core.state_dict(), "memnet": memnet.state_dict() if memnet else None,
                    "gate": gate.state_dict() if gate else None, "opt": opt.state_dict(), "step": step,
                    "memstate": memstate.state_dict() if memstate else None,
                    "elapsed": elapsed, "final": final, "cfg": cfg.to_dict(), "args": vars(args)}, ckp + ".tmp")
        os.replace(ckp + ".tmp", ckp)

    step, elapsed = 0, 0.0
    if os.path.exists(ckp):                          # resume (pause / SIGTERM on the secondary PC)
        ck = torch.load(ckp, map_location=DEV, weights_only=False)
        if ck.get("final"):
            print("already finished", flush=True)
            print("done", flush=True)
            return
        core.load_state_dict(ck["core"])
        if memnet is not None and ck.get("memnet"):
            memnet.load_state_dict(ck["memnet"])
        if gate is not None and ck.get("gate"):
            gate.load_state_dict(ck["gate"])
        if memstate is not None and ck.get("memstate"):
            memstate.load_state_dict(ck["memstate"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        step, elapsed = ck.get("step", 0), ck.get("elapsed", 0.0)
        rng = random.Random(args.seed + step)
        print(f"resumed at step {step} ({elapsed/60:.1f} min)", flush=True)
    signal.signal(signal.SIGTERM, _on_term)
    from iyafai.softstart import ramp; ramp(DEV)                 # GPU load step from idle tripped the PSU
    t0 = time.time() - elapsed
    warm = 200
    last_save = time.time()
    while step < args.steps and time.time() - t0 < args.minutes * 60:
        frac = (time.time() - t0) / (args.minutes * 60)
        lr = args.lr * min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(frac, 1))))
        for gr in opt.param_groups:
            gr["lr"] = lr
        loss, parts = train_step(core, memnet, task, rng, args, gate, memstate)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        if step % 50 == 0:
            rec = {"step": step, "min": round((time.time() - t0) / 60, 1), "lr": lr,
                   **{k: round(v, 4) for k, v in parts.items()}}
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % args.eval_every == 0:
            ev = evaluate(core, memnet, task, n=args.eval_n, ks=args.k_eval, gate=gate, unk=args.unk_frac > 0, memstate=memstate, bs=args.eval_bs)
            print({"step": step, "eval": ev}, flush=True)
            log.write(json.dumps({"step": step, "eval": ev}) + "\n")
            log.flush()
            save(step, time.time() - t0)
        if time.time() - last_save > SAVE_SEC:         # power cuts (2026-12-14): lose at most SAVE_SEC (5 min since 12-15)
            save(step, time.time() - t0); last_save = time.time()
        if STOP:
            save(step, time.time() - t0)
            print("stopped by signal", flush=True)
            sys.exit(143)
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    ev = evaluate(core, memnet, task, n=max(args.eval_n, 400), ks=args.k_eval, gate=gate, unk=args.unk_frac > 0, memstate=memstate, bs=args.eval_bs)
    print({"step": step, "final": ev}, flush=True)
    log.write(json.dumps({"step": step, "final": ev}) + "\n")
    save(step, time.time() - t0, final=True)
    print("done", flush=True)


def _prefix(core, name):
    kind, i = name[0], int(name[1:])
    return {"p": "pre", "m": "mid", "c": "post"}[kind] + f".{i}"


if __name__ == "__main__":
    main()
