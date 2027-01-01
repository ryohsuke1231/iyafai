"""X-MEMO: can stored examples (SSD capacity) stand in for a teacher's compute? Replace a block of layers [a, b) of a frozen
LM by a function memo built from N recorded (h_a -> h_b - h_a) pairs, splice it back, and measure the LM's CE.
Methods: skip (identity), ridge (linear), knn (top-K neighbours over PCA keys), ridge+knn (kNN on the ridge residual).
The curve CE(N) says how fast memory replaces compute on the data manifold.

  collect: python scripts/v9/x_memo.py collect --n 1000000 --layers 4,8,12,16,20 --out data/data/xmemo
  eval:    python scripts/v9/x_memo.py eval --a 8 --b 16 --out data/data/xmemo
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

MODEL = os.environ.get("XMEMO_MODEL", os.path.expanduser("~/hf/Qwen3.5-0.8B"))
DATA = os.environ.get("XMEMO_DATA", "data/data/v7t_qwen")
DEV = os.environ.get("XMEMO_DEVICE", "cpu")   # 12-28: collect on the sub GPU (CPU was 9 tok/s)


def load():
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(8)
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).eval().to(DEV)


def collect(a):
    m = load(); L = [int(x) for x in a.layers.split(",")]
    tr = np.memmap(os.path.join(DATA, "train.u32"), np.uint32, "r")
    os.makedirs(a.out, exist_ok=True)
    S = 512; nwin = a.n // S
    outs = {l: np.lib.format.open_memmap(os.path.join(a.out, f"h{l}.npy"), mode="w+", dtype=np.float16, shape=(nwin * S, 1024)) for l in L}
    rng = np.random.default_rng(0); starts = np.sort(rng.integers(0, len(tr) - S - 1, nwin))
    np.save(os.path.join(a.out, "starts.npy"), starts)
    t0 = time.time()
    for i in range(0, nwin, 4):
        st = starts[i: i + 4]
        x = torch.from_numpy(np.stack([tr[s: s + S] for s in st]).astype(np.int64)).to(DEV)
        with torch.no_grad():
            hs = m.model(input_ids=x, output_hidden_states=True).hidden_states
        for l in L:
            outs[l][i * S: (i + len(st)) * S] = hs[l].float().reshape(-1, 1024).cpu().numpy().astype(np.float16)
        if i % 100 == 0:
            print(f"{(i + len(st)) * S} tokens {(i + len(st)) * S / (time.time() - t0):.0f} tok/s", flush=True)
    for o in outs.values():
        o.flush()
    print("done", flush=True)


class AttnCorr(torch.nn.Module):
    """small causal attention corrector: mixes positions (what a pointwise memo cannot do)"""
    def __init__(self, D, d=256, h=4):
        super().__init__()
        self.n = torch.nn.LayerNorm(D); self.qkv = torch.nn.Linear(D, 3 * d); self.o = torch.nn.Linear(d, D); self.h = h
        torch.nn.init.zeros_(self.o.weight); torch.nn.init.zeros_(self.o.bias)

    def forward(self, x):                       # [B,T,D]
        B, T, _ = x.shape
        q, k, v = self.qkv(self.n(x)).view(B, T, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, -1)
        return self.o(a)


class Memo:
    """built in chunks (RAM < ~3 GB at N=600k): ridge on [h_a,1] -> h_b-h_a, then kNN over PCA keys on the remaining residual"""
    def __init__(self, Ha, Hb, kind, pdim=128, K=16, lam=10.0, chunk=50000, mlp_n=200000, mlp_hid=512):
        self.kind = kind; self.K = K; N = len(Ha); D = Ha.shape[1]
        f = lambda A, s: torch.from_numpy(np.asarray(A[s: s + chunk], dtype=np.float32))
        self.mu = sum(f(Ha, s).sum(0) for s in range(0, N, chunk)) / N
        self.W = None
        if "ridge" in kind:
            XtX = torch.zeros(D + 1, D + 1); XtR = torch.zeros(D + 1, D)
            for s in range(0, N, chunk):
                ha = f(Ha, s); X = torch.cat([ha - self.mu, torch.ones(len(ha), 1)], 1)
                XtX += X.T @ X; XtR += X.T @ (f(Hb, s) - ha)
            self.W = torch.linalg.solve(XtX + lam * torch.eye(D + 1), XtR)
        if "knn" in kind:
            idx = np.sort(np.random.default_rng(0).choice(N, min(N, 50000), replace=False))
            sub = torch.from_numpy(np.asarray(Ha[idx], dtype=np.float32)) - self.mu
            self.P = torch.linalg.svd(sub, full_matrices=False)[2][:pdim].T
            keys, vals = [], []
            for s in range(0, N, chunk):
                ha = f(Ha, s); r = f(Hb, s) - ha
                if self.W is not None:
                    r = r - torch.cat([ha - self.mu, torch.ones(len(ha), 1)], 1) @ self.W
                k = (ha - self.mu) @ self.P; keys.append(k / k.norm(dim=1, keepdim=True).clamp_min(1e-6)); vals.append(r.half())
            self.keys = torch.cat(keys); self.vals = torch.cat(vals); self.tau = 0.05
        self.mlp = None
        self.corr = None
        if "mlp" in kind or "attn" in kind:   # small trained corrector on what ridge(+kNN) leaves (kNN leave-one-out on its train set)
            torch.manual_seed(0)
            if "attn" in kind:                 # whole 512-token windows (rows are stored window by window)
                nw = N // 512; wsel = np.sort(np.random.default_rng(1).choice(nw, min(nw, mlp_n // 512), replace=False))
                idx = (wsel[:, None] * 512 + np.arange(512)[None]).reshape(-1)
            else:
                idx = np.sort(np.random.default_rng(1).choice(N, min(N, mlp_n), replace=False))
            X = torch.from_numpy(np.asarray(Ha[idx], dtype=np.float32)); Y = torch.from_numpy(np.asarray(Hb[idx], dtype=np.float32)) - X
            base = torch.cat([X - self.mu, torch.ones(len(X), 1)], 1) @ self.W if self.W is not None else 0
            if "knn" in kind:
                kn = []
                for s0 in range(0, len(X), 256):
                    q = (X[s0:s0 + 256] - self.mu) @ self.P; q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-6)
                    v, ix = (q @ self.keys.T).topk(self.K + 1, dim=1)
                    self_hit = ix == torch.from_numpy(idx[s0:s0 + 256])[:, None]
                    v = v.masked_fill(self_hit, -1e9)
                    w = torch.softmax(v / self.tau, 1); kn.append((w[..., None] * self.vals[ix].float()).sum(1))
                base = base + torch.cat(kn)
            T = Y - base; del Y, base
            if "attn" in kind:
                self.corr = AttnCorr(D); opt = torch.optim.AdamW(self.corr.parameters(), lr=1e-3)
                Xw = X.view(-1, 512, D); Tw = T.view(-1, 512, D); g = torch.Generator().manual_seed(0)
                for ep in range(6):
                    for b in torch.randperm(len(Xw), generator=g).split(4):
                        loss = ((self.corr(Xw[b]) - Tw[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
                self.corr.eval()
                with torch.no_grad():
                    print(f"  attn residual mse {float(((self.corr(Xw[:8]) - Tw[:8])**2).mean()):.4f} vs {float((Tw[:8]**2).mean()):.4f}", flush=True)
                kind = kind.replace("attn", "")
            if "mlp" not in kind:
                self.mlp = None
                return
            self.mlp = torch.nn.Sequential(torch.nn.LayerNorm(D), torch.nn.Linear(D, mlp_hid), torch.nn.GELU(), torch.nn.Linear(mlp_hid, D))
            torch.nn.init.zeros_(self.mlp[-1].weight); torch.nn.init.zeros_(self.mlp[-1].bias)
            opt = torch.optim.AdamW(self.mlp.parameters(), lr=1e-3)
            n = len(X); g = torch.Generator().manual_seed(0)
            for ep in range(4):
                perm = torch.randperm(n, generator=g)
                for s0 in range(0, n, 1024):
                    b = perm[s0:s0 + 1024]; loss = ((self.mlp(X[b]) - T[b]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            self.mlp.eval()
            with torch.no_grad():
                print(f"  mlp residual mse {float(((self.mlp(X[:20000]) - T[:20000])**2).mean()):.4f} vs {float((T[:20000]**2).mean()):.4f}", flush=True)

    def __call__(self, h):                       # h [T, D] float -> h_b estimate
        out = h.clone()
        if self.W is not None:
            out = out + torch.cat([h - self.mu, torch.ones(len(h), 1)], 1) @ self.W
        if "knn" in self.kind:
            q = (h - self.mu) @ self.P; q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-6)
            v, ix = (q @ self.keys.T).topk(self.K, dim=1)
            w = torch.softmax(v / self.tau, 1)
            out = out + (w[..., None] * self.vals[ix].float()).sum(1)
        if self.mlp is not None:
            with torch.no_grad():
                out = out + self.mlp(h)
        return out


def evaluate(a):
    m = load(); layers = m.model.layers
    va = np.memmap(os.path.join(DATA, "val.u32"), np.uint32, "r")
    S = 512; starts = list(range(0, len(va) - S - 1, (len(va) - S - 1) // a.eval_win))[: a.eval_win]
    Ha_all = np.load(os.path.join(a.out, f"h{a.a}.npy"), mmap_mode="r"); Hb_all = np.load(os.path.join(a.out, f"h{a.b}.npy"), mmap_mode="r")
    state = {}

    def cap(mod, inp, out):
        state["ha"] = (out[0] if isinstance(out, tuple) else out).detach()

    def rep(mod, inp, out):
        if state.get("memo") is None:
            return None
        h = state["ha"]; B, T, D = h.shape
        est = state["memo"](h.float().reshape(-1, D)).reshape(B, T, D)
        corr = getattr(state["memo"], "corr", None)
        if corr is not None:
            with torch.no_grad():
                est = est + corr(h.float())
        est = est.to(h.dtype)
        return (est,) + tuple(out[1:]) if isinstance(out, tuple) else est
    h1 = layers[a.a - 1].register_forward_hook(cap); h2 = layers[a.b - 1].register_forward_hook(rep)

    def ce():
        tot = 0.0; n = 0
        for s in starts:
            x = torch.from_numpy(va[s: s + S + 1].astype(np.int64))[None]
            with torch.no_grad():
                lg = m(input_ids=x[:, :-1]).logits.float()
            tot += F.cross_entropy(lg[0], x[0, 1:], reduction="sum").item(); n += S
        return tot / n
    res = {"a": a.a, "b": a.b}
    state["memo"] = None; res["full"] = ce(); print("full", res["full"], flush=True)
    state["memo"] = lambda h: h; res["skip"] = ce(); print("skip", res["skip"], flush=True)
    for N in [int(x) for x in a.ns.split(",")]:
        N = min(N, len(Ha_all))
        for kind in a.kinds.split(","):
            t = time.time()
            state["memo"] = Memo(Ha_all[:N], Hb_all[:N], kind, pdim=a.pdim, K=a.k, mlp_n=a.mlp_n, mlp_hid=a.mlp_hid)
            c = ce(); res[f"{kind}_{N}"] = c
            print(f"{kind} N={N} CE {c:.4f} gap-closed {(res['skip']-c)/(res['skip']-res['full']):.3f} ({time.time()-t:.0f}s)", flush=True)
            json.dump(res, open(os.path.join(a.out, f"eval_{a.a}_{a.b}{a.tag}.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "eval"]); ap.add_argument("--out", default="data/data/xmemo")
    ap.add_argument("--n", type=int, default=1_000_000); ap.add_argument("--layers", default="4,8,12,16,20")
    ap.add_argument("--a", type=int, default=8); ap.add_argument("--b", type=int, default=16)
    ap.add_argument("--ns", default="30000,100000,300000,1000000"); ap.add_argument("--kinds", default="ridge,knn,ridge+knn")
    ap.add_argument("--pdim", type=int, default=128); ap.add_argument("--k", type=int, default=16); ap.add_argument("--eval-win", type=int, default=24)
    ap.add_argument("--mlp-n", type=int, default=200000); ap.add_argument("--mlp-hid", type=int, default=512)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    collect(a) if a.cmd == "collect" else evaluate(a)


if __name__ == "__main__":
    main()
