"""v4 core pre-training on mix_v1 (E-CORE and the main run). Resumable (SIGTERM saves and exits 143).

  python -m iyafai.v4.lm --out runs/ecore_T --preset T8 --tokens 4e8 --device cuda
Presets (same width/MLP; only the token mixer / sharing differs):
  T8  8 attention layers (Transformer baseline)      D8  8 Gated DeltaNet layers
  H8  DeltaNet + 2 attention layers (A1)              H8t same, ternary weights (A4)
  R8  prelude DD, shared core DDDA x r (r~U[1,3], eval 2), coda DA (recurrent depth)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from .core import Core, CoreConfig, count_params, chunked_ce, fast_state
from .data import Mix, V64
from . import evals

PRESETS = {
    "T8": dict(prelude="AAAAAAAA", core="", coda=""),
    "D8": dict(prelude="DDDDDDDD", core="", coda=""),
    "H8": dict(prelude="DDDADDDA", core="", coda=""),
    "H8t": dict(prelude="DDDADDDA", core="", coda="", ternary=True),
    "R8": dict(prelude="DD", core="DDDA", coda="DA", r_train=(1, 3), r_eval=2),
    "T12": dict(prelude="A" * 12, core="", coda=""),
    "H12": dict(prelude="DDDADDDADDDA", core="", coda=""),
    # main-run candidates (~1B class): prelude + shared recurrent core + coda, 1/4 attention, ternary
    "M1B": dict(prelude="DDDA", core="DDDA", coda="DDDA", r_train=(1, 3), r_eval=2, ternary=True),
    "M500": dict(prelude="DDDA", core="DDDA", coda="DDDA", r_train=(1, 3), r_eval=2, ternary=True),
}

STOP = False


class MTP(torch.nn.Module):
    """v6 (ARCH_V6 §11.2-5): one extra depth that predicts token t+2 from the main hidden state at t and the embedding of
    token t+1 (DeepSeek-V3 MTP, shared tied head). Training signal only; at inference it can draft for speculative decoding."""

    def __init__(self, d, emb):
        super().__init__()
        from .layers import RMSNorm, MLP
        self.emb = emb                                   # shared with the core (not a separate parameter)
        self.nh, self.ne = RMSNorm(d), RMSNorm(d)
        self.proj = torch.nn.Linear(2 * d, d, bias=False)
        self.n1 = RMSNorm(d)
        self.mlp = MLP(d)
        self.out = RMSNorm(d)

    def loss(self, core, h, x, m):
        """h (B,T,d) main hidden for inputs x[:, :T]; x (B,T+1) window; m (B,T+1) target weights."""
        T = h.shape[1]
        z = self.proj(torch.cat([self.nh(h[:, :T - 1]), self.ne(self.emb(x[:, 1:T]))], -1))
        z = self.out(z + self.mlp(self.n1(z)))
        return chunked_ce(core, z, x[:, 2:T + 1], m[:, 2:T + 1], chunk=128)


class KDData:
    """Offline teacher top-K (scripts/v4_teacher_topk.py): windows x (N,T+1), ids/lp (N,T,K)."""

    def __init__(self, root):
        m = json.load(open(os.path.join(root, "meta.json")))
        self.T, self.K = m["seq"], m["k"]
        self.x = np.memmap(os.path.join(root, "x.u16"), np.uint16, "r").reshape(-1, self.T + 1)
        n = len(self.x)
        self.ids = np.memmap(os.path.join(root, "ids.u16"), np.uint16, "r")[:n * self.T * self.K].reshape(n, self.T, self.K)
        self.lp = np.memmap(os.path.join(root, "lp.f16"), np.float16, "r")[:n * self.T * self.K].reshape(n, self.T, self.K)
        self.n = min(len(self.x), len(self.ids), len(self.lp))

    def batch(self, B, rng):
        j = np.sort(rng.choice(self.n, size=B, replace=False))
        return (torch.from_numpy(self.x[j].astype(np.int64)), torch.from_numpy(self.ids[j].astype(np.int64)),
                torch.from_numpy(self.lp[j].astype(np.float32)))


class HSDataset:
    """Teacher hidden-state targets for a subset of KD windows (scripts/x_depth_extract_kd.py)."""

    def __init__(self, root, kdd):
        meta = json.load(open(os.path.join(root, "meta.json")))
        self.seq, self.layers, self.dim, self.n = meta["seq"], meta["layers"], meta["dim"], meta["windows"]
        self.idx = np.load(os.path.join(root, "indices.npy")).astype(np.int64)
        self.x, self.ids, self.lp = kdd.x, kdd.ids, kdd.lp
        stats = json.load(open(os.path.join(root, "stats.json")))
        self.mean = {l: torch.tensor(stats[str(l)]["mean"], dtype=torch.float32) for l in self.layers}
        self.std = {l: torch.tensor(stats[str(l)]["std"], dtype=torch.float32).clamp_min(1e-4) for l in self.layers}
        self.tgt = {l: np.load(os.path.join(root, f"layer{l}.npy"), mmap_mode="r") for l in self.layers}

    def batch(self, B, rng):
        loc = np.sort(rng.choice(self.n, size=B, replace=False))
        glob = self.idx[loc]
        return (torch.from_numpy(self.x[glob].astype(np.int64)), torch.from_numpy(self.ids[glob].astype(np.int64)),
                torch.from_numpy(self.lp[glob].astype(np.float32)),
                {l: torch.from_numpy(self.tgt[l][loc].astype(np.float32)) for l in self.layers})


def _kd_chunk(h, w, y, ids, lp):
    lg = F.linear(h, w).float()
    V = lg.shape[-1]
    ce_i = F.cross_entropy(lg.reshape(-1, V), y.reshape(-1), reduction="none").view(y.shape)   # fused CE
    lse = ce_i + lg.gather(-1, y[..., None]).squeeze(-1)                                        # lse = CE_i + logit_y
    kd = -(lp.exp() * (lg.gather(-1, ids) - lse[..., None])).sum()
    return ce_i.sum(), kd


def kd_loss(core, h, y, ids, lp, chunk=64):
    """CE on the data + cross-entropy to the teacher's top-K distribution (tied head), chunked + checkpointed."""
    from torch.utils.checkpoint import checkpoint
    hn = h                    # core.hidden already applies the final RMSNorm (normalising twice was a bug, fixed 2026-12-14)
    w = core.emb.weight if core.head is None else core.head.weight
    ce, kd = 0.0, 0.0
    for i in range(0, h.shape[1], chunk):
        c, k = checkpoint(_kd_chunk, hn[:, i:i + chunk], w, y[:, i:i + chunk], ids[:, i:i + chunk], lp[:, i:i + chunk],
                          use_reentrant=False)
        ce, kd = ce + c, kd + k
    n = y.numel()
    return ce / n, kd / n


def _sig(*_):
    global STOP
    STOP = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="H8")
    ap.add_argument("--r-heavy", type=float, default=0.0, help="v6 (a): heavy-tailed iteration count, median (0 = preset r_train)")
    ap.add_argument("--r-win", type=int, default=0, help="v6 (a): backprop through the last N iterations only (0 = all)")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--tokens", type=float, default=4e8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-n", type=int, default=100)
    ap.add_argument("--save-min", type=float, default=15)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=None)
    ap.add_argument("--opt", default="adamw", choices=["adamw", "muon"])
    ap.add_argument("--emb-init", default=None, help="teacher embedding rows .npy (V, D) for our vocab -> PCA init")
    ap.add_argument("--untie", action="store_true", help="untie output head (separate trainable head)")
    ap.add_argument("--freeze-emb", action="store_true", help="freeze token embedding table")
    ap.add_argument("--freeze-head", action="store_true", help="freeze output head (only with --untie)")
    ap.add_argument("--ternary-from", type=float, default=0.0,
                    help="ternary presets: train full-precision until this fraction of steps, then ternary QAT (0 = ternary from the start)")
    ap.add_argument("--sched", default="cos", choices=["cos", "wsd"], help="wsd: constant LR, linear decay over the last 20%%")
    ap.add_argument("--jepa", type=float, default=0.0, help="weight of the future-state prediction loss (candidate 3)")
    ap.add_argument("--jepa-k", type=int, default=16, help="target = mean hidden state of the next K positions")
    ap.add_argument("--kd", default=None, help="dir of offline teacher top-K windows (scripts/v4_teacher_topk.py)")
    ap.add_argument("--extra-data", default=None, help="extra data root (Mix format) sampled for non-KD batches, e.g. skill data")
    ap.add_argument("--extra-frac", type=float, default=0.0, help="among non-KD batches, probability of using --extra-data")
    ap.add_argument("--kd-frac", type=float, default=0.5, help="fraction of micro-batches taken from the KD windows")
    ap.add_argument("--kd-w", type=float, default=0.5, help="loss = (1-w) CE + w teacher cross-entropy")
    ap.add_argument("--hs-dir", default=None, help="teacher hidden-state target dir (scripts/x_depth_extract_kd.py)")
    ap.add_argument("--hs-w", type=float, default=0.0, help="weight of hidden-state MSE loss")
    ap.add_argument("--hs-frac", type=float, default=0.5, help="fraction of KD micro-batches using the hidden-state subset")
    ap.add_argument("--mem-frac", type=float, default=0.0, help="fraction of batches trained as snapshot-memory LM")
    ap.add_argument("--mem-keys", type=int, default=0, help="product-key memory: N = mem_keys^2 rows in HBM (memlayer.py)")
    ap.add_argument("--mem-blocks", default="", help="blocks with a memory layer, e.g. p3,c1")
    ap.add_argument("--mem-dv", type=int, default=0)
    ap.add_argument("--mem-heads", type=int, default=4)
    ap.add_argument("--mem-k", type=int, default=32)
    ap.add_argument("--mem-lr", type=float, default=1e-2, help="row-wise AdaGrad lr of the value table")
    ap.add_argument("--mem-init", default=None, help="with --init-from: load this value-table dir (mem/)")
    ap.add_argument("--mem-save-min", type=float, default=30, help="minutes between value-table saves (it is large)")
    ap.add_argument("--long-frac", type=float, default=0.0, help="share of rows taken inside one long document (data.Mix)")
    ap.add_argument("--mem-cap", type=float, default=0.0, help="cap this process at this fraction of GPU memory "
                                                              "(the caching allocator frees cache before hitting it)")
    ap.add_argument("--init-from", default=None, help="start from this checkpoint's weights (non-strict: new layers stay "
                                                       "fresh), its step (schedule/ternary/data position) and a new optimizer")
    ap.add_argument("--eng-blocks", default="", help="Engram-style n-gram memory after these blocks, e.g. p1,p4")
    ap.add_argument("--pair-blocks", default="", help="PKRA pair-key relational memory after these blocks, e.g. p3,p7")
    ap.add_argument("--pair-window", type=int, default=1, help="PKRA pair window (1=adjacent, 2=also distance-2 pairs)")
    ap.add_argument("--slot-blocks", default="", help="working-memory slots (neural notepad) after these blocks, e.g. p3,p7")
    ap.add_argument("--slots", type=int, default=16, help="number of notepad slots")
    ap.add_argument("--think-slots", type=int, default=0, help="latent ThinkSlots: number of slots (0 = off)")
    ap.add_argument("--think-steps", type=int, default=2, help="iterations of the shared ThinkSlots block")
    ap.add_argument("--eng-rows", type=int, default=1 << 19)
    ap.add_argument("--eng-heads", type=int, default=4)
    ap.add_argument("--eng-de", type=int, default=64)
    ap.add_argument("--eng-orders", default="2,3")
    ap.add_argument("--eng-sparse", action="store_true", help="row-wise sparse AdaGrad for the Engram tables")
    ap.add_argument("--eng-opt", default="adagrad", choices=["adagrad", "rmsprop"])
    ap.add_argument("--eng-lr", type=float, default=1e-2, help="row-wise AdaGrad lr of sparse Engram tables")
    ap.add_argument("--eng-lr-mult", type=float, default=5.0, help="lr multiplier of the Engram tables")
    ap.add_argument("--ric", default=None, help="dir of retrieval-in-context windows (scripts/ric_build.py)")
    ap.add_argument("--ric-frac", type=float, default=1.0, help="fraction of micro-batches taken from the RIC windows")
    ap.add_argument("--nograd-frac", type=float, default=0.0,
                    help="waste 3: read the first share of each window forward-only (state carried, no grad), learn on the rest")
    ap.add_argument("--rho-ref", default=None, help="waste 1 (Rho-1): reference checkpoint; learn only tokens with high "
                    "excess loss (current - reference)")
    ap.add_argument("--rho-keep", type=float, default=0.6, help="share of tokens kept per batch by excess loss")
    ap.add_argument("--fresh", action="store_true", help="with --init-from: start the step counter / schedule at 0")
    ap.add_argument("--mtp", type=float, default=0.0, help="v6: weight of the 2nd-next-token head (DeepSeek-V3 style MTP)")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, _sig)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    dev = args.device
    if args.mem_cap and dev.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(args.mem_cap)
    mix = Mix(args.data) if args.data else Mix()
    voc = V64(args.data) if args.data else V64()
    cfg = CoreConfig(vocab=voc.vocab, d=args.d, heads=args.heads, **PRESETS[args.preset],
                     tie=not args.untie,
                     mem_keys=args.mem_keys, mem_dv=args.mem_dv, mem_blocks=args.mem_blocks, mem_heads=args.mem_heads,
                     mem_k=args.mem_k, eng_blocks=args.eng_blocks, eng_rows=args.eng_rows, eng_heads=args.eng_heads,
                     eng_de=args.eng_de, eng_orders=args.eng_orders, eng_sparse=args.eng_sparse,
                     pair_blocks=args.pair_blocks, pair_window=args.pair_window,
                     slot_blocks=args.slot_blocks, slots=args.slots,
                     think_slots=args.think_slots, think_steps=args.think_steps,
                     r_heavy=args.r_heavy, r_win=args.r_win)
    core = Core(cfg)
    if args.emb_init:                            # embedding table from the teacher's (same pruned vocab), PCA to d
        from .optim import emb_from_teacher
        with torch.no_grad():
            core.emb.weight.copy_(emb_from_teacher(args.emb_init, args.d))
        print(f"embedding from {args.emb_init}", flush=True)
    core = core.to(dev)
    tab = None
    if args.mem_keys:
        from .memlayer import MemTable
        tab = MemTable(args.mem_keys, args.mem_dv or args.d, device=dev, seed=args.seed)
        tab.lr = args.mem_lr
        core.attach_table(tab)
        print(f"memory table: {tab.N/1e6:.1f}M rows x {tab.dv} = {tab.bytes()/1e9:.1f} GB, layers {args.mem_blocks}", flush=True)
    init_step = 0
    if args.init_from and not os.path.exists(os.path.join(args.out, "ckpt.pt")):
        s0 = torch.load(args.init_from, map_location=dev, weights_only=False)
        miss, unexp = core.load_state_dict(s0["core"], strict=False)
        init_step = 0 if args.fresh else s0["step"]
        print(f"init from {args.init_from} step {init_step}; new params: {len(miss)}, unused: {len(unexp)}", flush=True)
        if tab is not None and args.mem_init:              # value table of the init checkpoint (e.g. runs/main_pkm/mem)
            tab.load(args.mem_init)
            print(f"memory table from {args.mem_init}", flush=True)
        del s0
    mtp = MTP(args.d, core.emb).to(dev) if args.mtp > 0 else None
    jepa = None
    if args.jepa > 0:                            # candidate 3: predict the model's own future state (latent target)
        jepa = torch.nn.Sequential(torch.nn.Linear(args.d, args.d), torch.nn.GELU(), torch.nn.Linear(args.d, args.d)).to(dev)
    projs = None
    if args.hs_dir and args.hs_w > 0:
        hs_meta = json.load(open(os.path.join(args.hs_dir, "meta.json")))
        projs = torch.nn.ModuleList([torch.nn.Linear(args.d, hs_meta["dim"]) for _ in hs_meta["layers"]]).to(dev)
    if args.opt == "muon":
        from .optim import Combo
        opt = Combo(core, args.lr, fused=dev.startswith("cuda"),
                    extra=(list(jepa.parameters()) if jepa else []) + (list(projs.parameters()) if projs is not None else []) + ([p for n, p in mtp.named_parameters() if not n.startswith("emb.")] if mtp else []),
                    eng_lr_mult=args.eng_lr_mult)
    else:
        decay, no_decay = [], []
        for n, p in core.named_parameters():
            (no_decay if p.ndim < 2 or "emb" in n else decay).append(p)
        decay += list(jepa.parameters()) if jepa else []
        decay += list(projs.parameters()) if projs is not None else []
        decay += [p for n, p in mtp.named_parameters() if not n.startswith("emb.")] if mtp else []
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                                lr=args.lr, betas=(0.9, 0.95), fused=dev.startswith("cuda"))
    tok_per_step = args.batch * args.seq * args.accum
    total = int(args.tokens // tok_per_step)
    step, t_used = init_step, 0.0
    if init_step:
        mix.rng = np.random.default_rng(args.seed + init_step + 7)
    ck = os.path.join(args.out, "ckpt.pt")
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        core.load_state_dict(s["core"])
        opt.load_state_dict(s["opt"])
        if jepa is not None and s.get("jepa"):
            jepa.load_state_dict(s["jepa"])
        if projs is not None and s.get("hs_proj"):
            projs.load_state_dict(s["hs_proj"])
        if mtp is not None and s.get("mtp"):
            mtp.load_state_dict(s["mtp"], strict=False)
        step, t_used = s["step"], s.get("t_used", 0.0)
        mix.rng = np.random.default_rng(args.seed + step)
        if tab is not None and os.path.exists(os.path.join(args.out, "mem", "values.bf16.npy")):
            tab.load(os.path.join(args.out, "mem"))
            print("memory table loaded", flush=True)
        print(f"resumed at step {step}", flush=True)
    if args.compile:                             # r varies per step and the memory path has its own graphs
        import torch._dynamo as _dyn
        # hidden()'s inner run() is guarded on the block key: (blocks x iterations x call variants) frames; at 64 the
        # rest silently fell back to eager (found 2026-12-16 in the main log) -> room for all of them
        _dyn.config.cache_size_limit = 512
        _dyn.config.accumulated_cache_size_limit = 4096
    fwd = torch.compile(core.hidden) if args.compile else core.hidden   # MI300X: +22% tok/s (2026-12-16)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    if step == 0:
        log.write(json.dumps({"args": vars(args), "cfg": cfg.to_dict(), "params": count_params(core),
                              "params_nonemb": count_params(core, True)}) + "\n")
    print(f"{args.preset}: {count_params(core)/1e6:.1f}M params ({count_params(core, True)/1e6:.1f}M non-emb), "
          f"{total} steps x {tok_per_step} tok", flush=True)

    last_mem_save = time.time()

    def save(final=False):
        nonlocal last_mem_save
        if tab is not None and (final or time.time() - last_mem_save > args.mem_save_min * 60):
            tab.save(os.path.join(args.out, "mem"))       # table first: a checkpoint never refers to an older table
            last_mem_save = time.time()
        torch.save({"core": core.state_dict(), "opt": opt.state_dict(), "step": step, "t_used": t_used,
                    "jepa": jepa.state_dict() if jepa is not None else None,
                    "hs_proj": projs.state_dict() if projs is not None else None,
                    "mtp": {k: v for k, v in mtp.state_dict().items() if not k.startswith("emb.")} if mtp is not None else None,
                    "cfg": cfg.to_dict(), "args": vars(args)}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)

    for em in core.eng.values():
        em.opt = args.eng_opt
    t0, last_save, tl, nl = time.time(), time.time(), 0.0, 0
    mloss, mn, jloss, kloss, kn = 0.0, 0, 0.0, 0.0, 0
    mtl, mtn = 0.0, 0
    hloss_v, hn = 0.0, 0
    kdd = KDData(args.kd) if args.kd else None
    extra_mix = Mix(args.extra_data, seed=args.seed + 777) if args.extra_data else None
    if extra_mix is not None:
        print(f"extra data: {list(zip(extra_mix.src, [len(t) for t in extra_mix.tok]))} frac {args.extra_frac}", flush=True)
    hs = HSDataset(args.hs_dir, kdd) if (kdd is not None and args.hs_dir and args.hs_w > 0) else None
    if hs is not None:
        hs.mean = {l: v.to(dev) for l, v in hs.mean.items()}
        hs.std = {l: v.to(dev) for l, v in hs.std.items()}
        for l in hs.layers:
            hs.tgt[l] = np.asarray(hs.tgt[l]) if False else hs.tgt[l]
    rho = None
    if args.rho_ref:
        sr = torch.load(args.rho_ref, map_location="cpu", weights_only=False)
        rho = Core(CoreConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in sr["cfg"].items()}))
        rho.load_state_dict(sr["core"], strict=False)
        rho = rho.to(dev).eval().requires_grad_(False)
        del sr
        print(f"Rho-1 reference {args.rho_ref}, keep {args.rho_keep}", flush=True)

    @torch.no_grad()
    def tok_ce(model, h, y):
        out = []
        for i in range(0, h.shape[1], 512):
            out.append(F.cross_entropy(model.logits(h[:, i:i + 512]).float().transpose(1, 2), y[:, i:i + 512], reduction="none"))
        return torch.cat(out, 1)
    ric = None
    if args.ric:
        ric = (np.load(os.path.join(args.ric, "train_tok.npy"), mmap_mode="r"),
               np.load(os.path.join(args.ric, "train_mask.npy"), mmap_mode="r"))
        assert ric[0].shape[1] == args.seq + 1, f"RIC windows are {ric[0].shape[1]} tokens; use --seq {ric[0].shape[1]-1}"
        print(f"RIC data: {ric[0].shape[0]} windows x {ric[0].shape[1]}", flush=True)
    if kdd is not None:
        assert kdd.T == args.seq, f"KD windows are {kdd.T} tokens; use --seq {kdd.T}"
        print(f"KD data: {kdd.n} windows x {kdd.T}", flush=True)
    from .layers import Lin
    lins = [m for m in core.modules() if isinstance(m, Lin) and m.ternary]
    tern_step = int(args.ternary_from * total)

    def set_ternary(on):
        for m in lins:
            m.ternary = on
    if lins and tern_step > 0:
        set_ternary(step >= tern_step)
        print(f"full precision until step {tern_step}, then ternary ({len(lins)} layers)", flush=True)
    while step < total:
        if lins and tern_step > 0 and step == tern_step:
            set_ternary(True)
            print(f"step {step}: switched to ternary", flush=True)
        if args.sched == "wsd":
            sch = min(1.0, (total - step) / (0.2 * total)) * 0.9 + 0.1
        else:
            sch = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total))
        lr = args.lr * min(1.0, (step + 1) / args.warmup) * sch
        if init_step:                            # fresh optimizer after --init-from: short re-warmup (300 steps)
            lr *= min(1.0, (step - init_step + 1) / 300)
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)
        for _ in range(args.accum):
            core.new_step()
            if ric is not None and mix.rng.random() < args.ric_frac:
                rows = np.sort(mix.rng.integers(0, ric[0].shape[0], args.batch))
                x = torch.from_numpy(ric[0][rows].astype(np.int64))
                m = torch.from_numpy(ric[1][rows].astype(np.float32))
            else:
                if extra_mix is not None and mix.rng.random() < args.extra_frac:
                    x, m = extra_mix.batch(args.batch, args.seq)
                else:
                    x, m = mix.batch(args.batch, args.seq, long_frac=args.long_frac)
            x, m = x.to(dev, non_blocking=True), m.to(dev, non_blocking=True)
            use_mem = args.mem_frac > 0 and mix.rng.random() < args.mem_frac
            use_kd = kdd is not None and not use_mem and mix.rng.random() < args.kd_frac
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
                if use_kd:
                    use_hs = hs is not None and mix.rng.random() < args.hs_frac
                    if use_hs:
                        xk, ik, lk, hst = hs.batch(args.batch, mix.rng)
                        xk, ik, lk = xk.to(dev, non_blocking=True), ik.to(dev, non_blocking=True), lk.to(dev, non_blocking=True)
                        hst = {l: v.to(dev, non_blocking=True) for l, v in hst.items()}
                    else:
                        xk, ik, lk = (t.to(dev, non_blocking=True) for t in kdd.batch(args.batch, mix.rng))
                    h = fwd(xk[:, :-1])
                    if args.kd_w <= 0:                      # CE only on KD windows: skip the expensive teacher-KL head
                        loss = chunked_ce(core, h, xk[:, 1:], torch.ones_like(xk[:, 1:], dtype=torch.float32))
                    else:
                        ce_, kd_ = kd_loss(core, h, xk[:, 1:], ik, lk)
                        loss = (1 - args.kd_w) * ce_ + args.kd_w * kd_
                        kloss += kd_.item()
                        kn += 1
                    if use_hs:
                        hloss = 0.0
                        hf = h.float()
                        for j, l in enumerate(hs.layers):
                            tgt = (hst[l] - hs.mean[l]) / hs.std[l]
                            pr = projs[j](hf)
                            hloss = hloss + (pr - tgt).pow(2).mean()
                        loss = loss + args.hs_w * hloss
                        hloss_v += float(hloss.item()); hn += 1
                    if mtp is not None:
                        ml = mtp.loss(core, h, xk, torch.ones_like(xk, dtype=torch.float32))
                        loss = loss + args.mtp * ml
                        mtl += ml.item(); mtn += 1
                elif use_mem:
                    # memory from reading: segment A is passed only as fast-weight state (attention starts empty),
                    # the model predicts segment B from that memory (E-CART objective on natural text)
                    cut = args.seq // 2
                    _, st = fwd(x[:, :cut], return_state=True)
                    h = fwd(x[:, cut:-1], state=fast_state(st), drop_attn_cache=True)
                    loss = chunked_ce(core, h, x[:, cut + 1:], m[:, cut + 1:])
                    mloss += loss.item()
                    mn += 1
                elif args.nograd_frac > 0:
                    cut = int(args.seq * args.nograd_frac)
                    with torch.no_grad():                # reading: forward only, no activations kept
                        _, st = fwd(x[:, :cut], return_state=True)
                    st = {k: {kk: vv.detach() for kk, vv in v.items()} for k, v in st.items()}
                    h = fwd(x[:, cut:-1], state=st)
                    loss = chunked_ce(core, h, x[:, cut + 1:], m[:, cut + 1:])
                else:
                    h = fwd(x[:, :-1])
                    mm = m[:, 1:]
                    if rho is not None:                  # Rho-1: keep tokens the reference already predicts better
                        ex = tok_ce(core, h.detach(), x[:, 1:]) - tok_ce(rho, rho.hidden(x[:, :-1]), x[:, 1:])
                        sel = mm > 0
                        q = torch.quantile(ex[sel].float()[:1 << 24], 1 - args.rho_keep) if sel.any() else 0.0
                        mm = mm * (ex >= q).float()
                    loss = chunked_ce(core, h, x[:, 1:], mm)
                    if mtp is not None:
                        ml = mtp.loss(core, h, x, m)
                        loss = loss + args.mtp * ml
                        mtl += ml.item(); mtn += 1
                    if jepa is not None:
                        K = args.jepa_k
                        hf = h.float()
                        c = F.pad(hf.detach().cumsum(1), (0, 0, 1, 0))           # (B,T+1,d)
                        tgt = (c[:, K + 1:] - c[:, 1:-K]) / K                    # mean of h[t+1..t+K]
                        pred = jepa(hf[:, :-K])
                        jl = (1 - F.cosine_similarity(pred, tgt, dim=-1)).mean()
                        loss = loss + args.jepa * jl
                        jloss += jl.item()
            (loss / args.accum).backward()
            tl += loss.item()
            nl += 1
        gn = torch.nn.utils.clip_grad_norm_(list(core.parameters()) + (list(projs.parameters()) if projs is not None else []), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if tab is not None:
            tab.step(args.mem_lr * lr / args.lr)
        for em in core.eng.values():
            if em.sparse:
                em.sparse_step(args.eng_lr * lr / args.lr)
        with torch.no_grad():                    # tied head sends gradient to the pad row; keep id 0 a zero vector
            core.emb.weight[0].zero_()
        step += 1
        if step % 50 == 0:
            el = time.time() - t0
            rec = {"step": step, "loss": round(tl / nl, 4), "lr": round(lr, 6), "gn": round(float(gn), 3),
                   "tok_s": round(50 * tok_per_step / el), "min": round((t_used + time.time() - t0) / 60, 1)}
            if dev.startswith("cuda") and step % 1000 == 0:
                rec["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
            if jepa is not None:
                rec["jepa"] = round(jloss / max(1, nl - mn), 4)
                jloss = 0.0
            if mtn:
                rec["mtp"] = round(mtl / mtn, 4)
                mtl, mtn = 0.0, 0
            if kn:
                rec["kd"] = round(kloss / kn, 4)
                kloss, kn = 0.0, 0
            if hn:
                rec["hs"] = round(hloss_v / hn, 4)
                hloss_v, hn = 0.0, 0
            if tab is not None and step % 1000 == 0:
                rec.update(tab.stats())
            if mn:
                rec["mem_loss"] = round(mloss / mn, 4)
                mloss, mn = 0.0, 0
            t_used += el
            t0 = time.time()
            tl, nl = 0.0, 0
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % args.eval_every == 0 or step == total:
            if step == total:
                save(final=True)                 # the final eval must not be able to lose the last checkpoint
            try:
                ev = evals.run_all(core, voc, mix, n=args.eval_n, device=dev, quick=step != total)
            except Exception as e:               # e.g. benchmark files missing on a remote box (ab_none, 2026-12-16)
                ev = {"error": repr(e)[:200]}
            rec = {"step": step, "tokens": step * tok_per_step, "eval": ev}
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t0 = time.time()
        if time.time() - last_save > args.save_min * 60 or step == total:
            save(final=step == total)
            last_save = time.time()
        if STOP:
            save(final=True)
            print("stopped by signal", flush=True)
            sys.exit(143)
    print("done", flush=True)


if __name__ == "__main__":
    main()
