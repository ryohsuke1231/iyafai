"""Trainer for iyafai on a byte corpus or the synthetic chain task.

    python -m iyafai.train --data artifacts/iyafai --out artifacts/iyafai/run1 \
        --minutes 120 --threads 8
    python -m iyafai.train --task chain --out artifacts/iyafai/chain_R --r-mean 4
"""
from __future__ import annotations

import argparse
import json
import math
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch

from .model import IyafaiConfig, IyafaiModel, count_params
from .store import ValueStore
from . import tasks


class ByteData:
    def __init__(self, root: str, split: str = "train"):
        self.a = np.memmap(Path(root) / f"{split}.u8", dtype=np.uint8, mode="r")
        mp = Path(root) / "meta.json"
        meta = json.loads(mp.read_text()) if mp.exists() else {}
        self.codec = meta.get("codec")          # None = raw UTF-8
        self.ratio = meta.get("ratio") or 1.0   # encoded / original UTF-8 bytes
        self.align = self.codec["patch"] if self.codec and self.codec.get("name") != "utf8" else 1

    def batch(self, b: int, T: int, rng: np.random.Generator) -> torch.Tensor:
        idx = rng.integers(0, (len(self.a) - T - 1) // self.align, size=b) * self.align
        self.last_idx = idx
        t = torch.from_numpy(np.stack([self.a[i: i + T] for i in idx]).astype(np.int64))
        # pinned: a pageable host->device copy synchronises the stream, so the CPU could never run ahead
        return t.pin_memory() if torch.cuda.is_available() else t


class DistillData(ByteData):
    """Corpus written by scripts/teacher_extract.py: bytes + byte-level teacher targets + teacher hidden states."""
    def __init__(self, root: str):
        super().__init__(root, "train")
        r = Path(root)
        n = len(self.a)
        self.sb = np.memmap(r / "soft_b.u8", dtype=np.uint8, mode="r").reshape(-1, 4)[:n]
        self.sp = np.memmap(r / "soft_p.f16", dtype=np.float16, mode="r").reshape(-1, 4)[:n]
        self.te = np.fromfile(r / "tok_end.i64", dtype=np.int64)
        H = (r / "hid.f16").stat().st_size // 2 // max(1, len(self.te))
        self.hid = np.memmap(r / "hid.f16", dtype=np.float16, mode="r").reshape(-1, H)[: len(self.te)]
        self.hdim = H

    def batch(self, b, T, rng, P=8):
        idx = rng.integers(0, len(self.a) - T - 1, size=b)
        self.last_idx = idx
        x = torch.from_numpy(np.stack([self.a[i: i + T] for i in idx]).astype(np.int64))
        sb = torch.from_numpy(np.stack([self.sb[i + P: i + T] for i in idx]).astype(np.int64))
        sp = torch.from_numpy(np.stack([self.sp[i + P: i + T] for i in idx]).astype(np.float32))
        pend = idx[:, None] + P * np.arange(1, T // P)[None]               # (b, N) byte end of patch n
        tix = np.searchsorted(self.te, pend, side="right") - 1
        ok = (tix >= 0) & (self.te[np.maximum(tix, 0)] > idx[:, None])
        hid = torch.from_numpy(self.hid[np.maximum(tix, 0).reshape(-1)].astype(np.float32)).view(b, -1, self.hdim)
        out = [x, sb, sp, hid, torch.from_numpy(ok)]
        return [t.pin_memory() for t in out] if torch.cuda.is_available() else out


def distill_losses(model, logits, sb, sp, hid, hok):
    """Soft byte targets (teacher next-byte distribution) and patch-state -> teacher hidden (cosine)."""
    B, N, P, _ = logits.shape
    lsm = torch.log_softmax(logits.float(), -1)
    g = lsm.gather(-1, sb.view(B, N, P, 4))
    w = sp.view(B, N, P, 4)
    m = (w.sum(-1) > 0).float()
    kd = -(w * g).sum(-1)
    kd = (kd * m).sum() / m.sum().clamp(min=1)
    pred = model.hid_head(model._g.float())
    cos = torch.nn.functional.cosine_similarity(pred, hid, dim=-1)
    hl = ((1 - cos) * hok).sum() / hok.sum().clamp(min=1)
    return kd, hl


def halt_loss(model, logits, deep, tgt, mask=None):
    """Train the halting head: at iteration t, 'halt' is correct when the readout is already
    about as good as the final one (per patch CE within 0.05 nats)."""
    raw = getattr(model, "_raw", None)
    if getattr(model, "halt_head", None) is None or not deep or raw is None or len(raw) != len(deep) + 1:
        return 0.0
    def pce(lg):
        return torch.nn.functional.cross_entropy(lg.float().reshape(-1, 256), tgt.reshape(-1),
                                                 reduction="none").view(tgt.shape).mean(-1)   # (B,N)
    with torch.no_grad():
        fin = pce(logits)
        tg = [(pce(l) - fin < 0.05).float() for l in deep] + [torch.ones_like(fin)]
    pm = None if mask is None else mask.view(tgt.shape).float().amax(-1)
    tot = 0.0
    for h, t in zip(raw, tg):
        z = model.halt_logit(h.detach())
        l = torch.nn.functional.binary_cross_entropy_with_logits(z, t, reduction="none")
        tot = tot + (l.mean() if pm is None else (l * pm).sum() / pm.sum().clamp(min=1))
    return tot / len(raw)


def attach_memory(model: IyafaiModel, path: str | None, seed: int = 0):
    if model.mem is None:
        return None
    m = model.mem
    store = ValueStore(m.slots, m.rdim, path, seed=seed)
    m.store = store
    return store


def build(cfg: IyafaiConfig, mem_path: str | None = None, arch: str = "iyafai", plan_kw: dict | None = None):
    if arch == "iyafai":
        model = IyafaiModel(cfg)
        return model, attach_memory(model, mem_path)
    from .plan import PlanModel
    model = PlanModel(cfg, mode=arch, **(plan_kw or {}))
    return model, attach_memory(model.base, mem_path)


@torch.no_grad()
def eval_bytes(model: IyafaiModel, data: ByteData, T: int, batches: int = 20, r: int | None = None,
               seed: int = 123, dtype=torch.float16, tabs=None) -> float:
    model.eval()
    rng = np.random.default_rng(seed)
    tot = 0.0
    for _ in range(batches):
        x = data.batch(8, T, rng).to(next(model.parameters()).device)
        tab = tabs.lookup(data.a, data.last_idx, T, model.cfg.patch).to(x.device) if tabs is not None else None
        with torch.autocast(x.device.type, dtype, enabled=x.device.type == "cuda"):
            tot += float(model.loss(x, r, tab=tab))
    model.train()
    return tot / batches / math.log(2)          # bits per byte


@torch.no_grad()
def answer_patches(m: torch.Tensor, P: int) -> list[int]:
    """Patch indices (input coordinates) whose next patch holds an answer: where silent steps go."""
    return torch.nonzero(m[:, P:].reshape(m.shape[0], -1, P).any(-1).any(0)).flatten().tolist()


def eval_chain(model: IyafaiModel, depths, rs, n: int = 400, seed: int = 7) -> dict:
    model.eval()
    out = {}
    for d in depths:
        rng = random.Random(seed + d)
        x, m, _ = tasks.make_batch(n, [d], model.cfg.patch, rng)
        dev = next(model.parameters()).device
        x, m = x.to(dev), m.to(dev)
        out[d] = {}
        for r in rs:
            with torch.autocast(dev.type, torch.float16, enabled=dev.type == "cuda"):
                logits, tgt = model(x, r, silent_pos=answer_patches(m, model.cfg.patch))
            P = model.cfg.patch
            pred = logits.argmax(-1).reshape(n, -1)
            tg = tgt.reshape(n, -1)
            mm = m[:, P:]
            acc = float((pred[mm] == tg[mm]).float().mean())
            out[d][r] = round(acc, 3)
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--task", default=None, choices=[None, "chain"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--depth-warm", type=float, default=0.0,
                    help="progressive depth: ramp r_mean/r_max linearly from 1 to target over this fraction of the run")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=1024, help="bytes per sample (multiple of patch)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mem-lr", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--mem-path", default=None, help="directory for SSD value table (memmap)")
    ap.add_argument("--train-depths", default="1-6")
    ap.add_argument("--curriculum", action="store_true", help="grow max depth when train acc at max depth > 0.8")
    ap.add_argument("--short-names", action="store_true", help="one-letter variable names")
    ap.add_argument("--aligned", action="store_true", help="one chain statement per patch")
    ap.add_argument("--arith", action="store_true", help="chain hops also do mod-10 arithmetic")
    ap.add_argument("--queries", type=int, default=6, help="supervised queries per chain sample")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deep", type=float, default=0.0, help="weight of deep supervision on intermediate iterations")
    ap.add_argument("--eval-depths", default="0,1,2,4,6,8")
    ap.add_argument("--eval-rs", default="1,4,12")
    ap.add_argument("--compile", action="store_true", help="torch.compile every block (CUDA)")
    ap.add_argument("--opt", default="adamw", choices=["adamw", "muon"])
    ap.add_argument("--amp-dtype", default="fp16", choices=["fp16", "bf16"])
    ap.add_argument("--arch", default="iyafai", choices=["iyafai", "refine", "energy", "hybrid"])
    ap.add_argument("--block", type=int, default=1, help="plan models: patches decided jointly")
    ap.add_argument("--plan-steps", type=int, default=4)
    ap.add_argument("--plan-layers", type=int, default=2)
    ap.add_argument("--distill", default=None, help="teacher_extract.py output dir (train on it with teacher targets)")
    ap.add_argument("--kd-w", type=float, default=1.0, help="weight of soft byte targets")
    ap.add_argument("--hid-w", type=float, default=0.0, help="weight of teacher hidden-state cosine loss")
    ap.add_argument("--val-data", default=None, help="corpus dir whose val.u8 is used for eval (default: --data)")
    ap.add_argument("--tables", default=None, help="C3 hashed teacher tables dir (scripts/c3_build.py)")
    ap.add_argument("--sleep-every", type=int, default=0, help="E-SLEEP: after this many wake steps run --sleep-steps sleep steps")
    ap.add_argument("--sleep-steps", type=int, default=100)
    ap.add_argument("--sleep-ce", type=float, default=0.0, help="weight of plain CE (no table) during sleep")
    ap.add_argument("--replay-size", type=int, default=20000)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/ckpt.pt incl. optimizer and clock")
    # config overrides
    for k, v in IyafaiConfig().to_dict().items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=None)
        elif isinstance(v, str):
            ap.add_argument(f"--{k.replace('_', '-')}", type=str, default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    start_step = 0
    resumed = a.resume and (out / "ckpt.pt").exists()
    if resumed:
        a.init = str(out / "ckpt.pt")
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        cfg = IyafaiConfig(**ck["cfg"])
    else:
        ck = None
        cfg = IyafaiConfig()
    for k in cfg.to_dict():
        v = getattr(a, k, None)
        if v is not None:
            setattr(cfg, k, v)
    tabs = None
    replay = []
    if a.tables:
        from .table import HashTables
        tabs = HashTables(a.tables)
        cfg.tab_dim = tabs.dim
    if a.init and ck and "arch" in ck:
        a.arch, a.block, a.plan_steps, a.plan_layers = ck["arch"], ck["block"], ck["plan_steps"], ck["plan_layers"]
    model, store = build(cfg, a.mem_path, a.arch, dict(block=a.block, steps=a.plan_steps, layers=a.plan_layers))
    dd = DistillData(a.distill) if a.distill else None
    if dd is not None:
        model.hid_head = torch.nn.Linear(cfg.d, dd.hdim)
    if ck:
        model.load_state_dict(ck["model"], strict=False)
        if store is not None and "store" in ck and a.mem_path is None:
            store.load_state(ck["store"])
    model.to(a.device)
    dense = [p for p in model.parameters()]
    cuda = a.device.startswith("cuda")
    adt = torch.bfloat16 if a.amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler(enabled=cuda and adt == torch.float16)
    amp = lambda: torch.autocast("cuda", adt, enabled=cuda)
    if a.opt == "muon":
        from .optim import MuonAdamW, split_params
        mu, ad = split_params(model)
        opt = MuonAdamW(mu, ad, lr=a.lr, wd=0.1)
        print(f"muon on {sum(p.numel() for p in mu)/1e6:.2f}M params, adamw on {sum(p.numel() for p in ad)/1e6:.2f}M", flush=True)
    else:
        opt = torch.optim.AdamW(dense, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    if a.compile:
        import torch._dynamo as dynamo   # (a bare `import torch._dynamo` here would make `torch` local)
        dynamo.config.cache_size_limit = 64     # all blocks share one forward code object
        for mod in model.modules():
            if type(mod).__name__ in ("Block", "XBlock"):
                mod.compile(dynamic=False)   # r varies but block shapes do not; one graph per shape
    n_params = count_params(model)
    mem_info = f" mem={store.slots:,}x{store.vdim} ({store.nbytes()/1e9:.2f}GB {'SSD' if a.mem_path else 'RAM'})" if store else ""
    print(f"params={n_params/1e6:.2f}M{mem_info} cfg={cfg.to_dict()}", flush=True)
    (out / "config.json").write_text(json.dumps({"cfg": cfg.to_dict(), "args": vars(a), "params": n_params}, indent=1))

    tasks.ARITH = a.arith
    tasks.ALIGNED = a.aligned
    if a.short_names:
        tasks.NAMES = list(tasks.string.ascii_lowercase)
    data = dd if dd is not None else (ByteData(a.data) if a.data else None)
    vroot = a.val_data or a.data or a.distill
    val = ByteData(vroot, "val") if vroot else None
    rng = np.random.default_rng(a.seed)
    prng = random.Random(a.seed)
    lo, hi_max = (int(s) for s in a.train_depths.split("-"))
    hi = min(hi_max, lo + 1) if a.curriculum else hi_max
    cur_acc = 0.0
    log = open(out / "log.jsonl", "a")
    t0 = time.monotonic()
    seen = 0
    ema = None
    if resumed and ck and "opt" in ck:
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_step, seen, ema = ck["step"], ck["seen"], ck["ema"]
        hi, cur_acc = ck.get("hi", hi), ck.get("cur_acc", cur_acc)
        t0 -= ck["elapsed"]
        rng = np.random.default_rng(a.seed + start_step)
        prng = random.Random(a.seed + start_step)
        print(f"resumed at step {start_step}, {ck['elapsed']/60:.1f} min", flush=True)
    ema_t = None if ema is None else torch.tensor(float(ema), device=a.device)
    stop = []  # SIGTERM/SIGINT -> save a checkpoint at the end of the current step and exit (pause for --resume)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.append(1))
    step = start_step
    r_mean0, r_max0 = model.cfg.r_mean, model.cfg.r_max
    for step in range(start_step, a.steps):
        lr = a.lr * min(1.0, (step + 1) / a.warmup)
        frac = (time.monotonic() - t0) / (a.minutes * 60)
        lr *= 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, max(frac, step / a.steps))))
        for g in opt.param_groups:
            g["lr"] = lr
        if a.depth_warm > 0:
            w = min(1.0, max(frac, step / a.steps) / a.depth_warm)
            model.cfg.r_mean = 1.0 + (r_mean0 - 1.0) * w
            model.cfg.r_max = max(1, round(1 + (r_max0 - 1) * w))
        cyc = a.sleep_every + a.sleep_steps
        sleeping = a.sleep_every > 0 and tabs is not None and step % cyc >= a.sleep_every and len(replay) >= a.batch
        if dd is not None and sleeping:
            # sleep: replay surprising windows; the table-free model imitates the table-using model (consolidation)
            pr = np.array([c for _, c in replay]) ** 2
            pick = rng.choice(len(replay), size=a.batch, replace=False, p=pr / pr.sum())
            idx = np.array([replay[i][0] for i in pick])
            x = torch.from_numpy(np.stack([dd.a[i: i + a.seq] for i in idx]).astype(np.int64)).to(a.device)
            tab = tabs.lookup(dd.a, idx, a.seq, cfg.patch).to(a.device)
            with torch.no_grad(), amp():
                lt, _ = model(x, tab=tab)
            with amp():
                logits, tgt = model(x)
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 256).float(), tgt.reshape(-1))
                pt = torch.softmax(lt.float(), -1)
                kl = (pt * (torch.log(pt + 1e-9) - torch.log_softmax(logits.float(), -1))).sum(-1).mean()
                loss_total = kl + a.sleep_ce * loss
            if step % 50 == 0:
                print(f"  sleep kl {float(kl):.4f} ce_notab {float(loss):.4f}", flush=True)
        elif dd is not None:
            x, sb, sp, hid, hok = (t.to(a.device, non_blocking=True) for t in dd.batch(a.batch, a.seq, rng, cfg.patch))
            tab = tabs.lookup(dd.a, dd.last_idx, a.seq, cfg.patch).to(a.device) if tabs is not None else None
            with amp():
                logits, tgt = model(x, tab=tab)
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 256).float(), tgt.reshape(-1))
                kd, hl = distill_losses(model, logits, sb, sp, hid, hok.float())
                loss_total = loss + a.kd_w * kd + a.hid_w * hl
            if a.sleep_every > 0:   # tag windows by surprise (per-sample CE) for replay
                with torch.no_grad():
                    ps = torch.nn.functional.cross_entropy(logits.detach().reshape(-1, 256).float(), tgt.reshape(-1),
                                                           reduction="none").view(x.shape[0], -1).mean(1).cpu().numpy()
                replay.extend(zip(dd.last_idx.tolist(), ps.tolist()))
                if len(replay) > a.replay_size:
                    del replay[: len(replay) - a.replay_size]
            if step % 50 == 0:
                print(f"  distill kd {float(kd):.4f} hid {float(hl):.4f}", flush=True)
        elif data is not None:
            x = data.batch(a.batch, a.seq, rng).to(a.device, non_blocking=True)
            tab = tabs.lookup(data.a, data.last_idx, a.seq, cfg.patch).to(a.device) if tabs is not None else None
            with amp():
                deep = [] if a.deep > 0 else None
                logits, tgt = model(x, deep=deep, tab=tab)
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 256).float(), tgt.reshape(-1))
                if deep:
                    dl = sum(torch.nn.functional.cross_entropy(l.reshape(-1, 256).float(), tgt.reshape(-1))
                             for l in deep) / len(deep)
                    loss_total = loss + a.deep * dl + halt_loss(model, logits, deep, tgt)
                else:
                    loss_total = loss
                if hasattr(model, "extra_loss"):
                    loss_total = loss_total + model.extra_loss()
        else:
            if a.curriculum and hi > lo:   # half the batch at the current max depth
                depths = [hi] * hi + list(range(lo, hi))
            else:
                depths = list(range(lo, hi + 1))
            x, m, ds = tasks.make_batch(a.batch, depths, cfg.patch, prng, queries=a.queries)
            x, m = x.to(a.device), m.to(a.device)
            B = x.shape[0]
            mm = m[:, cfg.patch:].reshape(B, -1)
            def mce(lg):
                ce = torch.nn.functional.cross_entropy(lg.reshape(-1, 256).float(), tgt.reshape(-1),
                                                       reduction="none").view(B, -1)
                return (ce * mm).sum() / mm.sum()
            with amp():
                deep = [] if a.deep > 0 else None
                logits, tgt = model(x, deep=deep, silent_pos=answer_patches(m, cfg.patch))
                loss = mce(logits)
                loss_total = loss + (a.deep * sum(mce(l) for l in deep) / len(deep) if deep else 0.0)
                loss_total = loss_total + halt_loss(model, logits, deep, tgt, mm)
            if a.curriculum:
                with torch.no_grad():
                    first = mm.float().argmax(1)
                    ar = torch.arange(B, device=x.device)
                    ok = (logits.argmax(-1).view(B, -1)[ar, first] == tgt.view(B, -1)[ar, first]).float()
                    at = torch.tensor([d == hi for d in ds], device=x.device)
                    if at.any():
                        cur_acc = 0.95 * cur_acc + 0.05 * float(ok[at].mean())
                    if cur_acc > 0.8 and hi < hi_max:
                        hi += 1
                        cur_acc = 0.0
                        print(f"CURRICULUM step {step}: max depth -> {hi}", flush=True)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss_total).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(dense, 1.0)
        scaler.step(opt)
        scaler.update()
        mem = model.mem if hasattr(model, "mem") else model.base.mem
        if store is not None and mem.last is not None:
            idx, rows = mem.last
            if rows.grad is not None:
                store.update(idx, rows.grad, a.mem_lr * lr / a.lr)
            mem.last = None
        seen += x.numel()
        # loss stays on the GPU (no per-step host sync); read back only when logging
        lt = loss.detach().float()
        ema_t = lt if ema_t is None else 0.98 * ema_t + 0.02 * lt
        el = time.monotonic() - t0
        if step % 50 == 0 or stop or el > a.minutes * 60 or (step + 1) % a.eval_every == 0:
            lv, ema = float(lt), float(ema_t)
        if step % 50 == 0:
            cur = f" depth<={hi} acc@max {cur_acc:.2f}" if data is None else ""
            print(f"step {step} loss {lv:.4f} ema {ema:.4f} ({ema/math.log(2):.3f} bits) lr {lr:.2e}{cur} "
                  f"{seen/el:,.0f} B/s {el/60:.1f}m", flush=True)
        do_eval = (step + 1) % a.eval_every == 0 or el > a.minutes * 60
        if do_eval or stop:
          if do_eval:
            rec = {"step": step + 1, "time_min": round(el / 60, 2), "train_ema_bits": ema / math.log(2), "bytes": seen}
            if data is None:
                rec["max_depth"] = hi
            if val is not None:
                rec["val_bpb"] = round(eval_bytes(model, val, min(a.seq, 1024), dtype=torch.bfloat16 if a.amp_dtype == "bf16" else torch.float16, tabs=tabs), 4)
                rec["val_bpub"] = round(rec["val_bpb"] * val.ratio, 4)   # bits per original UTF-8 byte
                if tabs is not None:
                    rec["val_bpb_notab"] = round(eval_bytes(model, val, min(a.seq, 1024), dtype=torch.bfloat16 if a.amp_dtype == "bf16" else torch.float16), 4)
            else:
                rec["chain"] = eval_chain(model, [int(v) for v in a.eval_depths.split(",")], [int(v) for v in a.eval_rs.split(",")], n=200)
            print("EVAL", json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
          save = {"codec": data.codec if data is not None else None,
                  "cfg": {**cfg.to_dict(), "r_mean": r_mean0, "r_max": r_max0}, "model": model.state_dict(), "step": step + 1,
                  "opt": opt.state_dict(), "scaler": scaler.state_dict(), "seen": seen, "ema": ema,
                  "hi": hi, "cur_acc": cur_acc, "elapsed": time.monotonic() - t0,
                  "arch": a.arch, "block": a.block, "plan_steps": a.plan_steps, "plan_layers": a.plan_layers}
          if store is not None:
              if a.mem_path:
                  store.flush()
                  save["mem_path"] = a.mem_path
              else:
                  save["store"] = store.state()
          torch.save(save, out / "ckpt.tmp")
          (out / "ckpt.tmp").replace(out / "ckpt.pt")
        if stop:
            print(f"stopped by signal at step {step + 1}; checkpoint saved", flush=True)
            raise SystemExit(143)  # nonzero: the worker must not treat a pause as "finished"
        if el > a.minutes * 60:
            break
    print("done", step + 1, flush=True)


if __name__ == "__main__":
    main()
