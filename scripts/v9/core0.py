"""v9 core v0: own small causal core + Qwen4 codec (frozen token embeddings, PCA768) + frozen Qwen4 Engram table
(precomputed PCA256 features, injected at several blocks) + optional trainable hashed table + KD from teacher top-k
(Qwen3.5-4B, same 248k vocab). Generator size is chosen for >=100 tok/s on K6 later (<= ~0.2B active).

  python scripts/v9/core0.py --data ~/data/v9_qmix --feat eng4_0_40M.npy --topk t4b_0_40M --out ~/runs/v9/core0 \
      --d 768 --layers 12 --heads 12 --seq 1024 --batch 8 --tokens 40e6
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from x_eng4_lm import Block, Inject  # noqa: E402


class Core0(nn.Module):
    def __init__(self, emb, V, d, L, heads, T, fdim=256, inject_at=(0, 4), hash_rows=0, nh=16, hash_dim=32, copy=False, loop_top=0, loop_r=1, loop_gate_init=0.0, loop_inject=False, loop_core=None, loop_step=False):
        super().__init__()
        # X-LOOPC (12-24 proposal): re-run the top K blocks (shared weights) r-1 more times, each extra pass gated by a
        # zero-init scalar -> r=1 is the plain model; depth grows without more weights or more bytes read per token.
        self.loop_top, self.loop_r, self.cur_r = loop_top, loop_r, loop_r
        # X-LOOPC v3 (12-28): Huginn/Ouro layout prelude blocks[:a] -> core blocks[a:b] x r -> coda blocks[b:] (the coda is the
        # only readout, so the core never doubles as the last layer), optional per-pass step embedding (clock).
        self.loop_core = loop_core
        if loop_core:
            self.loop_top = 0
            self.lgate = nn.Parameter(torch.full((max(loop_r - 1, 1), d), float(loop_gate_init)))
            self.loop_inject = loop_inject
            if loop_inject:
                self.linj = nn.Linear(d, d, bias=False); nn.init.zeros_(self.linj.weight)
            self.lstep = nn.Parameter(torch.zeros(loop_r, d)) if loop_step else None
        if loop_top:
            # 12-28 fix: v1 had zero-init gates under weight decay -> |g| ended at .02-.03, so the extra passes were barely used.
            # v2 options: start the gate open (loop_gate_init) and re-inject the input embedding each pass (Huginn/Ouro-style)
            self.lgate = nn.Parameter(torch.full((max(loop_r - 1, 1), d), float(loop_gate_init)))
            self.loop_inject = loop_inject
            if loop_inject:
                self.linj = nn.Linear(d, d, bias=False); nn.init.zeros_(self.linj.weight)
        # X-COPY (12-26): output = g * softmax(head) + (1-g) * attention over earlier input tokens (copy x_s as the next token).
        # No extra labels: the mixture is trained by the ordinary LM loss, so pointing is learned where copying helps.
        self.copy = copy
        if copy:
            self.cq = nn.Linear(d, 128, bias=False); self.ck = nn.Linear(d, 128, bias=False); self.cg = nn.Linear(d, 1)
            nn.init.constant_(self.cg.bias, 2.0)
        self.emb = nn.Embedding.from_pretrained(torch.from_numpy(emb), freeze=True)
        self.inp = nn.Linear(emb.shape[1], d, bias=False)
        self.pos = nn.Parameter(torch.randn(T, d) * 0.01)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(L))
        self.norm = nn.RMSNorm(d); self.head = nn.Linear(d, V, bias=False)
        self.inject_at = tuple(inject_at)
        self.inj = nn.ModuleList(Inject(fdim, d) for _ in self.inject_at) if fdim else None
        self.hash_rows = hash_rows; self.nh = nh
        if hash_rows:
            self.htab = nn.Embedding(nh * hash_rows, hash_dim); nn.init.normal_(self.htab.weight, std=0.02)
            self.hinj = Inject(nh * hash_dim, d)

    def forward(self, x, feat=None, hid=None, ckpt=False):
        h = self.inp(self.emb(x)) + self.pos[: x.shape[1]]
        x0 = h
        gates = []
        if self.loop_core:
            assert not self.hash_rows, "loop_core: no hash table"
            run = lambda b, h: torch.utils.checkpoint.checkpoint(b, h, use_reentrant=False) if ckpt else b(h)
            a, bb = self.loop_core
            # 12-31 (B, all proven parts in one core): Engram features may be injected after prelude/coda blocks (never inside the
            # shared core, which runs r times)
            assert self.inj is None or all(i < a or i >= bb for i in self.inject_at), "inject_at must avoid the looped core blocks"
            def inject(i, h):
                if self.inj is not None and i in self.inject_at:
                    h, g = self.inj[self.inject_at.index(i)](h, feat); gates.append(g.mean())
                return h
            for i, blk in enumerate(self.blocks[:a]):
                h = inject(i, run(blk, h))
            for it in range(self.cur_r):
                h0 = h
                if self.lstep is not None:
                    h = h + self.lstep[it]
                if it > 0 and self.loop_inject:
                    h = h + self.linj(x0)
                for blk in self.blocks[a:bb]:
                    h = run(blk, h)
                if it > 0:
                    h = h0 + self.lgate[it - 1] * (h - h0)
                if self.training and getattr(self, "deep_it", None) == it + 1:
                    # 2027-01-01 deep supervision: one sampled intermediate depth also goes through the coda and gets the LM loss,
                    # so early exit stays usable while training at the full depth (random-depth training cost 0.14 at r3)
                    hi = h
                    for i, blk in enumerate(self.blocks[bb:], start=bb):
                        hi = inject(i, run(blk, hi))
                    self.inter = self.norm(hi)
            for i, blk in enumerate(self.blocks[bb:], start=bb):
                h = inject(i, run(blk, h))
            return self.norm(h), gates
        for i, b in enumerate(self.blocks):
            h = torch.utils.checkpoint.checkpoint(b, h, use_reentrant=False) if ckpt else b(h)
            if self.inj is not None and i in self.inject_at:
                h, g = self.inj[self.inject_at.index(i)](h, feat); gates.append(g.mean())
            if self.hash_rows and i == self.inject_at[0]:
                off = torch.arange(self.nh, device=x.device) * self.hash_rows
                h, _ = self.hinj(h, self.htab((hid % self.hash_rows) + off).flatten(-2))
        for it in range(1, self.cur_r if self.loop_top else 1):
            h0 = h
            if self.loop_inject:
                h = h + self.linj(x0)
            for b in self.blocks[-self.loop_top:]:
                h = torch.utils.checkpoint.checkpoint(b, h, use_reentrant=False) if ckpt else b(h)
            h = h0 + self.lgate[it - 1] * (h - h0)
        return self.norm(h), gates


def copy_mix_nll(model, h, x, y, nll_gen):
    """per-position NLL of the copy mixture. h [B,T,d], x/y [B,T], nll_gen [B,T] = -log p_gen(y)"""
    with torch.autocast(h.device.type, enabled=False):   # 12-31: fp32 always (a bf16 Linear with 1 output segfaults in rocBLAS on the 780M; training already ran it in fp32)
        return _copy_mix_nll(model, h.float(), x, y, nll_gen)


def _copy_mix_nll(model, h, x, y, nll_gen):
    T = x.shape[1]
    q, k = model.cq(h).float(), model.ck(h).float()
    sc = q @ k.transpose(1, 2) / q.shape[-1] ** 0.5
    sc = sc.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1), float("-inf"))
    a = sc.softmax(-1)                                                   # row t reads x_s for s <= t
    pc = (a * (x[:, None, :] == y[:, :, None])).sum(-1)                  # prob. of copying the true next token
    lg = F.logsigmoid(model.cg(h).float().squeeze(-1)); l1g = F.logsigmoid(-model.cg(h).float().squeeze(-1))
    return -torch.logaddexp(lg - nll_gen, l1g + torch.log(pc + 1e-12)), l1g.exp().mean()


def chunk_loss(head, temp, unk, h, y, ki=None, kl=None):
    """per-position CE vector (and summed KD over the teacher's top-k, mapped to the student vocab) for one chunk"""
    with torch.autocast(h.device.type, dtype=torch.bfloat16, enabled=h.device.type == "cuda"):
        lg = head(h)
    lsm = torch.log_softmax(lg.float(), -1)
    ce = -lsm.gather(-1, y[:, None]).squeeze(-1)
    if ki is None:
        return ce, torch.zeros((), device=h.device)
    pt = torch.softmax(kl / temp + torch.where(ki != unk, 0.0, -1e4), -1)
    return ce, -(pt * lsm.gather(-1, ki)).sum()


def _softstart(device):
    try:
        from iyafai.softstart import ramp
    except ImportError:
        return
    ramp(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--feat", default="eng4_0_40M.npy"); ap.add_argument("--val-feat", default="eng4_val.npy")
    ap.add_argument("--topk", default="", help="dir with topk_ids.npy / topk_lp.npy aligned with train tokens")
    ap.add_argument("--emb", default="q4emb768.npy")
    ap.add_argument("--no-eng", action="store_true"); ap.add_argument("--hash-rows", type=int, default=0)
    ap.add_argument("--inject-at", default="0,4")
    ap.add_argument("--d", type=int, default=768); ap.add_argument("--layers", type=int, default=12); ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--seq", type=int, default=1024); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tokens", type=float, default=40e6); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--kd-w", type=float, default=0.5); ap.add_argument("--kd-temp", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=500); ap.add_argument("--device", default="cuda")
    ap.add_argument("--ckpt", action="store_true", help="gradient checkpointing"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--max-train", type=float, default=0)
    ap.add_argument("--copy", action="store_true", help="X-COPY pointer-mixture output")
    ap.add_argument("--init", default="", help="12-28: start from another run's ckpt.pt (model weights only, strict=False)")
    ap.add_argument("--loop-core", default="", help="X-LOOPC v3 'a:b': blocks[a:b] repeated --loop-r times between prelude and coda")
    ap.add_argument("--loop-step", action="store_true"); ap.add_argument("--loop-fixed", action="store_true", help="train at r = --loop-r always"); ap.add_argument("--loop-deep", type=float, default=0.0, help="weight of one sampled intermediate-depth readout loss")
    ap.add_argument("--loop-top", type=int, default=0); ap.add_argument("--loop-r", type=int, default=1)
    ap.add_argument("--loop-gate-init", type=float, default=0.0); ap.add_argument("--loop-inject", action="store_true")
    a = ap.parse_args()
    _softstart(a.device)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    D = a.data
    E = np.load(os.path.join(D, a.emb)).astype(np.float32); vmap = np.load(os.path.join(D, a.emb.replace(".npy", "_vmap.npy")))
    V = E.shape[0]; UNK = V - 1
    tr = np.memmap(os.path.join(D, "train.u32"), np.uint32, "r"); va = np.memmap(os.path.join(D, "val.u32"), np.uint32, "r")
    ftr = None if a.no_eng else np.load(os.path.join(D, a.feat), mmap_mode="r")
    fva = None if a.no_eng else np.load(os.path.join(D, a.val_feat), mmap_mode="r")
    ntr = len(ftr) if ftr is not None else len(tr)
    tki = tkl = None
    if a.topk:
        tki = np.load(os.path.join(D, a.topk, "topk_ids.npy"), mmap_mode="r"); tkl = np.load(os.path.join(D, a.topk, "topk_lp.npy"), mmap_mode="r")
        ntr = min(ntr, len(tki))
    if a.max_train:
        ntr = min(ntr, int(a.max_train))
    eng = None
    if a.hash_rows:
        from eng4 import Engram4
        eng = Engram4.__new__(Engram4)      # hashing only (no table needed)
        m = np.load(os.path.join(D, "eng4_meta.npz")) if os.path.exists(os.path.join(D, "eng4_meta.npz")) else None
        assert m is not None, "copy eng4_meta.npz into --data for --hash-rows"
        eng.mult, eng.off, eng.vs = m["mult"], m["off"], m["vs"]; eng.ngram, eng.per, eng.eos = int(m["ngram"]), int(m["per"]), int(m["eos"])
        eng.nh = (eng.ngram - 1) * eng.per
    model = Core0(E, V, a.d, a.layers, a.heads, a.seq, fdim=0 if a.no_eng else 256,
                  inject_at=[int(x) for x in a.inject_at.split(",")], hash_rows=a.hash_rows, copy=a.copy,
                  loop_top=a.loop_top, loop_r=a.loop_r, loop_gate_init=a.loop_gate_init, loop_inject=a.loop_inject,
                  loop_core=tuple(int(v) for v in a.loop_core.split(':')) if a.loop_core else None, loop_step=a.loop_step).to(a.device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable {sum(p.numel() for p in params)/1e6:.1f}M  vocab {V}  train tokens avail {ntr/1e6:.1f}M", flush=True)
    steps = int(a.tokens // (a.batch * a.seq))
    nowd = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("lgate")]
    wd = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("lgate")]
    opt = torch.optim.AdamW([{"params": wd, "weight_decay": 0.01}, {"params": nowd, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    os.makedirs(a.out, exist_ok=True); ck = os.path.join(a.out, "ckpt.pt"); step0 = 0; log = []
    if a.init and not (a.resume and os.path.exists(ck)):
        r_ = model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"], strict=False)
        print("init from", a.init, "missing", [k for k in r_.missing_keys if not k.startswith("emb.")], flush=True)
    if a.resume and os.path.exists(ck):
        s = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"], strict=False)
        if len(s["opt"]["param_groups"]) == 1 and not nowd:   # ckpts from before the no-decay group (12-28) had one group
            s["opt"]["param_groups"].append(dict(s["opt"]["param_groups"][0], params=[], weight_decay=0.0))
        opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        ng = len(opt.param_groups)
        sched.base_lrs = (list(sched.base_lrs) * ng)[:ng]; sched._last_lr = (list(sched._last_lr) * ng)[:ng]
        step0 = s["step"]; log = s["log"]; rng = np.random.default_rng(a.seed + step0); print("resumed", step0, flush=True)

    def get(arr, farr, starts, with_kd):
        x = np.stack([arr[s: s + a.seq + 1] for s in starts]).astype(np.int64)
        xt = torch.from_numpy(vmap[x]).to(a.device)
        f = hid = kd = None
        if farr is not None:
            f = torch.from_numpy(np.stack([farr[s: s + a.seq] for s in starts]).astype(np.float32)).to(a.device)
        if eng is not None:
            hid = torch.from_numpy(np.stack([eng.row_ids(arr[max(0, s - 2): s + a.seq].astype(np.int64))[s - max(0, s - 2):]
                                             for s in starts])).to(a.device)
        if with_kd and tki is not None:
            ki = vmap[np.stack([tki[s: s + a.seq] for s in starts]).astype(np.int64)]
            kl = np.stack([tkl[s: s + a.seq] for s in starts]).astype(np.float32)
            kd = (torch.from_numpy(ki).to(a.device), torch.from_numpy(kl).to(a.device))
        return xt[:, :-1], xt[:, 1:], f, hid, kd

    def evaluate():
        model.eval(); tot = 0.0; n = 0
        with torch.no_grad(), torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
            win = list(range(0, len(va) - a.seq - 1, (len(va) - a.seq - 1) // 48)[:48])
            for b0 in range(0, len(win), 8):     # 12-31: same 48 windows, 8 per batch (B=1 + copy mixture segfaulted in rocBLAS on the iGPU at every eval)
                x, y, f, hid, _ = get(va, fva, win[b0:b0 + 8], False)
                h, _ = model(x, f, hid)
                nll = F.cross_entropy(model.head(h).float().reshape(-1, V), y.reshape(-1), reduction="none").reshape(y.shape)
                if model.copy:
                    nll, _ = copy_mix_nll(model, h, x, y, nll)
                tot += nll.sum().item(); n += y.numel()
        model.train(); return tot / n

    t0 = time.time(); last_save = time.time()
    import signal; stop = []      # 12-28: SIGTERM (gamewatch ending an iGPU job) -> save a checkpoint after this step, then exit
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    for step in range(step0 + 1, steps + 1):
        starts = rng.integers(0, ntr - a.seq - 2, a.batch)
        x, y, f, hid, kd = get(tr, ftr, starts, True)
        if a.loop_top or a.loop_core:
            model.cur_r = a.loop_r if a.loop_fixed else int(rng.integers(1, a.loop_r + 1))     # random depth in training: every r stays a valid readout
            model.deep_it = int(rng.integers(1, model.cur_r)) if a.loop_deep > 0 and model.cur_r > 1 else None; model.inter = None
        with torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
            h, gates = model(x, f, hid, ckpt=a.ckpt)
        use_kd = kd is not None and a.kd_w > 0
        hf = h.reshape(-1, h.shape[-1]); yf = y.reshape(-1)
        kif, klf = (kd[0].reshape(-1, kd[0].shape[-1]), kd[1].reshape(-1, kd[1].shape[-1])) if use_kd else (None, None)
        ce = []; kdl = torch.zeros((), device=h.device); CH = 1024
        for c in range(0, hf.shape[0], CH):          # logits per chunk under checkpoint: only one chunk of [CH, V] is alive
            args = (hf[c:c + CH], yf[c:c + CH]) + ((kif[c:c + CH], klf[c:c + CH]) if use_kd else ())
            out = torch.utils.checkpoint.checkpoint(chunk_loss, model.head, a.kd_temp, UNK, *args, use_reentrant=False)
            ce.append(out[0]); kdl = kdl + out[1]
        nll = torch.cat(ce).reshape(y.shape); cg = None
        if model.copy:
            nll, cg = copy_mix_nll(model, h, x, y, nll)
        ce = nll.mean(); kdl = kdl / hf.shape[0]
        if a.loop_deep > 0 and getattr(model, "inter", None) is not None:      # intermediate readout loss (same chunked CE; + copy mixture)
            hi = model.inter.reshape(-1, h.shape[-1]); cei = []
            for c in range(0, hi.shape[0], CH):
                cei.append(torch.utils.checkpoint.checkpoint(chunk_loss, model.head, a.kd_temp, UNK, hi[c:c + CH], yf[c:c + CH], use_reentrant=False)[0])
            nlli = torch.cat(cei).reshape(y.shape)
            if model.copy: nlli, _ = copy_mix_nll(model, model.inter, x, y, nlli)
            deep_l = nlli.mean()
        else:
            deep_l = None
        loss = (1 - a.kd_w) * ce + a.kd_w * kdl if use_kd else ce
        if deep_l is not None: loss = loss + a.loop_deep * deep_l
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        if step % 50 == 0:
            gm = [round(float(g.detach()), 3) for g in gates] + ([f"copy{float(cg):.3f}"] if cg is not None else [])
            print(f"step {step}/{steps} ce {ce.item():.3f} kd {kdl.item():.3f} gates {gm} {(time.time()-t0)/(step-step0):.2f}s/step", flush=True)
        if step % a.eval_every == 0 or step == steps:
            v = evaluate(); rec = {"step": step, "val_ce": v, "tokens": step * a.batch * a.seq}
            if a.loop_top or a.loop_core:
                for r in range(1, a.loop_r + 1):
                    model.cur_r = r; rec[f"val_r{r}"] = evaluate()
                model.cur_r = a.loop_r
            if a.loop_top or a.loop_core:
                rec["gate_abs"] = [round(float(g.abs().mean()), 4) for g in model.lgate]
            log.append(rec); print(f"step {step} val_ce {v:.4f}", json.dumps(rec), flush=True)
            json.dump({"args": vars(a), "log": log}, open(os.path.join(a.out, "result.json"), "w"), indent=1)
        if time.time() - last_save > 300 or step == steps or stop:
            torch.save({"model": {k: v for k, v in model.state_dict().items() if not k.startswith("emb.")}, "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step, "log": log, "args": vars(a)}, ck + ".tmp")
            os.replace(ck + ".tmp", ck); last_save = time.time()
            if stop:
                print(f"SIGTERM: saved step {step}, exiting", flush=True); sys.exit(143)


if __name__ == "__main__":
    main()
