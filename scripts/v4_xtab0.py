"""X-TAB0 (docs/V4_SSD_PLAN.md S1): how much do token n-gram next-token tables add to a trained v4 core, and does it
grow with table size / source size (exact fingerprinted keys vs C3-style hashed rows)?  Teacher-free (S1a).

  model : H8em on held-out windows of mix_v1 (val split) -> log p_model(y), model entropy      (out/win.npz)
  count : one pass over the train split of mix_v1 (3.0B tokens), counting only the contexts / (context, next) pairs
          that occur in the eval windows (exact result for those lookups, tiny memory). Snapshots after the first
          1/27, 1/9, 1/3, 1 of every source (~0.11B, 0.33B, 1.0B, 3.0B tokens).                (out/cnt_<variant>.npz)
  fit   : p = g0 p_model + sum_n g_n p_n(y) with p_n = C(ctx,y)/C(ctx), gate = small MLP on [model entropy,
          log1p C(ctx_n)], trained on half of the windows, loss on the other half.          (out/fit.json)
The final design adds table features to the core's input with a learned gate (no fixed interpolation); the mixture
here is only a cheap upper-bound-style probe of the information the table carries beyond the model.

  python scripts/v4_xtab0.py model --out artifacts/v4/xtab0 --ckpt artifacts/v4/loop2/vast/ecore_H8em/ckpt.pt
  python scripts/v4_xtab0.py count --out artifacts/v4/xtab0 --variant exact --orders 1,2,3
  python scripts/v4_xtab0.py count --out artifacts/v4/xtab0 --variant r22 --orders 2,3,4,6
  python scripts/v4_xtab0.py fit --out artifacts/v4/xtab0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
DATA = os.environ.get("V4_DATA", "data/mix_v1_k64")
FRACS = [1 / 27, 1 / 9, 1 / 3, 1.0]
VAL_FRAC = 0.002
MUL = np.uint64(0x100000001B3)
GOLD = np.uint64(0x9E3779B97F4A7C15)


def fmix(h):
    with np.errstate(over="ignore"):
        h = h ^ (h >> np.uint64(33)); h = h * np.uint64(0xFF51AFD7ED558CCD)
        h = h ^ (h >> np.uint64(33)); h = h * np.uint64(0xC4CEB9FE1A85EC53)
        return h ^ (h >> np.uint64(33))


def ctx_keys(c: np.ndarray, ends: np.ndarray, n: int, R: int) -> np.ndarray:
    """c: uint64 tokens; ends: positions of the last context token (>= n-1). -> ctx id (exact 64-bit, or row < R)."""
    with np.errstate(over="ignore"):
        h = np.full(ends.shape, np.uint64(0xCBF29CE484222325) ^ (np.uint64(n) * GOLD), np.uint64)
        for j in range(n - 1, -1, -1):
            h = (h ^ c[ends - j]) * MUL
        h = fmix(h)
    return h % np.uint64(R) if R else h


def pair_keys(ctx: np.ndarray, nxt: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return fmix(ctx * np.uint64(0x2545F4914F6CDD1D) ^ (nxt.astype(np.uint64) + np.uint64(1)) * GOLD)


def sources():
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    return [n for n in sorted(meta) if os.path.exists(os.path.join(DATA, f"{n}.u16"))]


# ----------------------------------------------------------------------------------------------------------- model
def cmd_model(a):
    import torch
    import torch.nn.functional as F
    from iyafai.v4.core import Core, CoreConfig
    from iyafai.v4.data import Mix
    torch.set_num_threads(a.threads)
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = CoreConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in s["cfg"].items()})
    core = Core(cfg); core.load_state_dict(s["core"]); core.eval()
    mix = Mix(DATA)
    g = np.random.default_rng(7)
    X, S, LP, HM = [], [], [], []
    t0 = time.time()
    for b in range(a.windows // a.batch):
        srcs = g.choice(len(mix.src), size=a.batch, p=mix.p)
        x = np.zeros((a.batch, a.T + 1), np.int64)
        for i, si in enumerate(srcs):
            n = len(mix.tok[si]); cut = int(n * (1 - VAL_FRAC))
            j = int(g.integers(cut, max(cut + 1, n - a.T - 1)))
            x[i] = mix.tok[si][j:j + a.T + 1]
        xt = torch.from_numpy(x)
        with torch.no_grad():
            h = core.hidden(xt[:, :-1])
            for i in range(a.batch):
                lg = F.log_softmax(core.logits(h[i]).float(), -1)
                LP.append(lg.gather(1, xt[i, 1:, None])[:, 0].numpy())
                HM.append(-(lg.exp() * lg).sum(-1).numpy())
        X.append(x); S.append(srcs)
        print(f"model {b + 1}/{a.windows // a.batch} loss so far {-np.concatenate(LP).mean():.4f} {time.time() - t0:.0f}s", flush=True)
    np.savez(os.path.join(a.out, "win.npz"), x=np.concatenate(X).astype(np.int32), src=np.concatenate(S),
             lp=np.stack(LP).astype(np.float32), hm=np.stack(HM).astype(np.float32), names=np.array(mix.src))


# ----------------------------------------------------------------------------------------------------------- count
def eval_keys(x: np.ndarray, n: int, R: int):
    """x (W, T+1) -> ctx ids and pair ids (W, T) for predicting x[:, t+1] from x[:, t-n+1..t]; valid mask."""
    W, T1 = x.shape
    T = T1 - 1
    c = x.astype(np.uint64)
    ends = np.arange(T)
    valid = np.broadcast_to(ends >= n - 1, (W, T)).copy()
    e = np.maximum(ends, n - 1)
    ctx = np.stack([ctx_keys(c[w], e, n, R) for w in range(W)])
    pair = pair_keys(ctx, x[:, 1:])
    return ctx, pair, valid


class Member:
    """Membership + index of uint64 keys in a fixed sorted set, with a 2^27-bit prefilter."""

    def __init__(self, keys: np.ndarray):
        self.u = np.unique(keys)
        self.bits = np.zeros(1 << 24, np.uint8)  # 2^27 bits
        lo = (fmix(self.u) & np.uint64((1 << 27) - 1)).astype(np.int64)
        np.bitwise_or.at(self.bits, lo >> 3, (1 << (lo & 7)).astype(np.uint8))

    def index(self, k: np.ndarray):
        lo = (fmix(k) & np.uint64((1 << 27) - 1)).astype(np.int64)
        m = (self.bits[lo >> 3] >> (lo & 7).astype(np.uint8)) & 1
        sel = np.nonzero(m)[0]
        ks = k[sel]
        i = np.searchsorted(self.u, ks)
        i[i == len(self.u)] = 0
        ok = self.u[i] == ks
        return i[ok]


def cmd_count(a):
    w = np.load(os.path.join(a.out, "win.npz"))
    x = w["x"].astype(np.int64)
    R = {"exact": 0, "r22": 1 << 22, "r24": 1 << 24, "r26": 1 << 26}[a.variant]
    orders = [int(o) for o in a.orders.split(",")]
    nmax = max(orders)
    mem = {}
    for n in orders:
        ctx, pair, valid = eval_keys(x, n, R)
        mem[n] = (Member(ctx[valid]), Member(pair[valid]))
    cc = {n: np.zeros(len(mem[n][0].u), np.int64) for n in orders}
    pc = {n: np.zeros(len(mem[n][1].u), np.int64) for n in orders}
    snaps = []
    srcs = sources()
    toks = {s: np.memmap(os.path.join(DATA, f"{s}.u16"), np.uint16, "r") for s in srcs}
    t0 = time.time(); done = 0
    prev = 0.0
    for st, f in enumerate(FRACS):
        for s in srcs:
            arr = toks[s]; cut = int(len(arr) * (1 - VAL_FRAC))
            lo_all, hi_all = int(prev * a.scale * cut), int(f * a.scale * cut)
            for lo in range(lo_all, hi_all, a.chunk):
                hi = min(hi_all, lo + a.chunk)           # count pairs whose NEXT token index is in [lo, hi)
                s0 = max(0, lo - nmax)
                c = np.asarray(arr[s0:hi]).astype(np.uint64)
                for n in orders:
                    first = max(lo - 1, s0 + n - 1)
                    ends = np.arange(first, hi - 1) - s0
                    if len(ends) == 0:
                        continue
                    k = ctx_keys(c, ends, n, R)
                    cc[n] += np.bincount(mem[n][0].index(k), minlength=len(cc[n]))
                    pc[n] += np.bincount(mem[n][1].index(pair_keys(k, c[ends + 1])), minlength=len(pc[n]))
                done += hi - lo
                if (done // a.chunk) % 20 == 0:
                    print(f"{a.variant} stage {st} {s} {done / 1e9:.2f}B tok {time.time() - t0:.0f}s", flush=True)
        prev = f
        snaps.append({n: (cc[n].copy(), pc[n].copy()) for n in orders})
        print(f"{a.variant} stage {st} done: {done / 1e9:.2f}B tokens {time.time() - t0:.0f}s", flush=True)
    out = {}
    for n in orders:
        ctx, pair, valid = eval_keys(x, n, R)
        ic = np.searchsorted(mem[n][0].u, ctx); ic[ic == len(mem[n][0].u)] = 0
        ip = np.searchsorted(mem[n][1].u, pair); ip[ip == len(mem[n][1].u)] = 0
        for st, sn in enumerate(snaps):
            out[f"c{n}_{st}"] = np.where(valid, sn[n][0][ic], 0).astype(np.int64)   # (W, T) C(ctx)
            out[f"p{n}_{st}"] = np.where(valid, sn[n][1][ip], 0).astype(np.int64)   # (W, T) C(ctx, y)
    tok_stage = []
    for f in FRACS:
        tok_stage.append(sum(int(f * a.scale * int(len(toks[s]) * (1 - VAL_FRAC))) for s in srcs))
    np.savez(os.path.join(a.out, f"cnt_{a.variant}_{a.orders.replace(',', '-')}.npz"), orders=np.array(orders),
             tokens=np.array(tok_stage), **out)
    print("saved", flush=True)


# ------------------------------------------------------------------------------------------------------------- fit
def cmd_fit(a):
    import glob

    import torch
    torch.manual_seed(0)
    w = np.load(os.path.join(a.out, "win.npz"))
    lp, hm, src, names = w["lp"], w["hm"], w["src"], w["names"]
    W, T = lp.shape
    tr = np.arange(W) < W // 2
    cnt = {}
    for f in sorted(glob.glob(os.path.join(a.out, "cnt_*.npz"))):
        z = np.load(f)
        var = os.path.basename(f).split("_")[1]
        for n in z["orders"]:
            for st in range(len(FRACS)):
                cnt[(var, int(n), st)] = (z[f"c{n}_{st}"], z[f"p{n}_{st}"])
        tokens = z["tokens"]
    if a.dedup < 1.0:   # drop windows that are largely copies of the source (share of 16-token contexts found at 3B)
        f16 = (cnt[("exact", 16, len(FRACS) - 1)][0] > 0).mean(1)
        keep = f16 < a.dedup
        print(f"dedup: keep {keep.sum()}/{W} windows (16-gram hit share < {a.dedup}); dropped by source:",
              {str(names[i]): int(((src == i) & ~keep).sum()) for i in range(len(names)) if ((src == i) & ~keep).any()}, flush=True)
        lp, hm, src, tr = lp[keep], hm[keep], src[keep], tr[keep]
        cnt = {k: (c[keep], p[keep]) for k, (c, p) in cnt.items()}
    base_te = float(-lp[~tr].mean())

    def run(keys, minc=1):
        feats = [hm[..., None] / 5.0]
        comps = [np.exp(lp)[..., None]]
        for k in keys:
            c, p = cnt[k]
            c = np.where(c >= minc, c, 0)
            feats.append(np.log1p(c)[..., None] / 5.0)
            feats.append((c > 0)[..., None].astype(np.float32))
            comps.append(np.where(c > 0, p / np.maximum(c, 1), 0.0)[..., None])
        Fx = torch.tensor(np.concatenate(feats, -1), dtype=torch.float32)
        Pc = torch.tensor(np.concatenate(comps, -1), dtype=torch.float32)
        net = torch.nn.Sequential(torch.nn.Linear(Fx.shape[-1], 64), torch.nn.GELU(), torch.nn.Linear(64, Pc.shape[-1]))
        with torch.no_grad():
            net[2].bias.zero_(); net[2].bias[0] = 4.0
        opt = torch.optim.Adam(net.parameters(), 3e-3)
        ftr, ptr = Fx[torch.from_numpy(tr)].reshape(-1, Fx.shape[-1]), Pc[torch.from_numpy(tr)].reshape(-1, Pc.shape[-1])
        g = torch.Generator().manual_seed(0)
        for step in range(a.steps):
            i = torch.randint(0, len(ftr), (65536,), generator=g)
            gate = torch.softmax(net(ftr[i]), -1)
            loss = -torch.log((gate * ptr[i]).sum(-1) + 1e-9).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            te = ~torch.from_numpy(tr)
            nll = -torch.log((torch.softmax(net(Fx[te]), -1) * Pc[te]).sum(-1) + 1e-9)
        nll = nll.numpy()
        per = {}
        for si, nm in enumerate(names):
            m = src[~tr] == si
            if m.sum():
                per[str(nm)] = round(float(nll[m].mean() - (-lp[~tr][m]).mean()), 4)
        return float(nll.mean()), per

    res = {"model_loss_test": base_te, "tokens": [int(t) for t in tokens], "runs": {}}
    print(f"model alone (test half): {base_te:.4f} nats/token", flush=True)
    if a.specs:                                   # e.g. "exact:2,3,4,6;exact:1,2,3,4,5,6" -> all stages, minc=1
        for spec in a.specs.split(";"):
            var, ords = spec.split(":")
            orders = [int(o) for o in ords.split(",")]
            for st in range(len(FRACS)):
                loss, per = run([(var, n, st) for n in orders], 1)
                name = f"{var} orders={orders} src={tokens[st] / 1e9:.2f}B minc=1"
                res["runs"][name] = {"loss": round(loss, 4), "gain": round(base_te - loss, 4), "per_source_delta": per}
                print(f"{name}: {loss:.4f} (gain {base_te - loss:+.4f}) per-source {per}", flush=True)
        json.dump(res, open(os.path.join(a.out, f"fit_specs_dedup{a.dedup}.json"), "w"), indent=1)
        return
    variants = sorted({k[0] for k in cnt})
    for var in variants:
        orders = sorted({k[1] for k in cnt if k[0] == var})
        for st in range(len(FRACS)):
            for minc in (1, 2):
                keys = [(var, n, st) for n in orders]
                loss, per = run(keys, minc)
                hit = {n: round(float((cnt[(var, n, st)][0][~tr] >= minc).mean()), 3) for n in orders}
                name = f"{var} orders={orders} src={tokens[st] / 1e9:.2f}B minc={minc}"
                res["runs"][name] = {"loss": round(loss, 4), "gain": round(base_te - loss, 4), "per_source_delta": per, "hit": hit}
                print(f"{name}: {loss:.4f} (gain {base_te - loss:+.4f}) hit {hit}", flush=True)
                json.dump(res, open(os.path.join(a.out, "fit.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["model", "count", "fit"])
    ap.add_argument("--out", default="artifacts/v4/xtab0")
    ap.add_argument("--ckpt", default="artifacts/v4/loop2/vast/ecore_H8em/ckpt.pt")
    ap.add_argument("--windows", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--variant", default="exact")
    ap.add_argument("--orders", default="1,2,3")
    ap.add_argument("--chunk", type=int, default=1 << 23)
    ap.add_argument("--scale", type=float, default=1.0, help="test: use only this fraction of the source")
    ap.add_argument("--specs", default="")
    ap.add_argument("--dedup", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=600)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"model": cmd_model, "count": cmd_count, "fit": cmd_fit}[a.cmd](a)
