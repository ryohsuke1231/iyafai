"""X-DEPTH-SS (v8 closed-form distillation, 12-20): fit a shared closed-form latent state-space /
random-feature transition operator to teacher hidden-state layer trajectories, without SGD/BPTT.

Input: npz from the 4B hidden-state extraction (tokens + layer{L} arrays [W,T,2560]).
Evaluates:
  - per-layer linear ridge baseline (closed form)
  - shared linear operator across depth (ridge)
  - shared nonlinear random-feature operator: x -> [x, tanh(x W + b)], ridge (all closed form)
  - depth rollout on held-out windows incl. transitions/layers held out from fitting (when >=4 layers)
All fits are one linear solve (seconds on CPU). Reports centered R2 / cos and fit seconds.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np
import torch


def ridge_fit(X, Y, lam):
    # X [N,D], Y [N,D2]; centers automatically; returns (mx,my,W)
    mx = X.mean(0, keepdim=True); my = Y.mean(0, keepdim=True)
    Xc = X - mx; Yc = Y - my
    G = Xc.T @ Xc
    G.diagonal().add_(lam * G.diagonal().mean().clamp_min(1e-12))
    W = torch.linalg.solve(G, Xc.T @ Yc)
    return mx, my, W


def centered_metrics(pred, true, true_mean=None):
    # pred, true [N,D]; use mean of true's own dataset? consistently use training-set-independent mean of true
    tc = true - true.mean(0, keepdim=True)
    pc = pred - pred.mean(0, keepdim=True)
    r2 = float(1 - (tc - pc).pow(2).sum() / tc.pow(2).sum().clamp_min(1e-12))
    cos = float((pc * tc).sum() / (pc.norm() * tc.norm()).clamp_min(1e-12))
    rel = float((tc - pc).norm() / tc.norm().clamp_min(1e-12))
    return {"R2": round(r2, 4), "cos": round(cos, 4), "centered_rel_err": round(rel, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="artifacts/v7/depth4b_subset.npz")
    ap.add_argument("--out", default="artifacts/v7/xdepthss")
    ap.add_argument("--train-windows", type=int, default=32)
    ap.add_argument("--rf", type=int, default=512, help="number of random nonlinear features")
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    z = np.load(a.data)
    layers = sorted([int(m.group(1)) for k in z.files if (m := re.match(r"layer(\d+)$", k))])
    Wn, T, D = z[f"layer{layers[0]}"].shape
    ntr = min(a.train_windows, Wn - 1) * T
    N = Wn * T
    H = {l: torch.from_numpy(z[f"layer{l}"].astype(np.float32)).reshape(N, D) for l in layers}
    tr = slice(0, ntr); te = slice(ntr, N)
    print({"layers": layers, "W": Wn, "T": T, "train_tok": ntr, "test_tok": N - ntr}, flush=True)
    res = {"layers": layers, "train_tokens": int(ntr), "test_tokens": int(N - ntr), "rf": a.rf, "lam": a.lam}

    # per-transition linear and nonlinear closed-form fits
    trans = {}
    for la, lb in zip(layers[:-1], layers[1:]):
        Xtr, Ytr = H[la][tr], H[lb][tr]
        Xte, Yte = H[la][te], H[lb][te]
        t1 = time.time()
        mx, my, W = ridge_fit(Xtr, Ytr, a.lam)
        pred = (Xte - mx) @ W + my
        lin = centered_metrics(pred, Yte)
        lin["fit_s"] = round(time.time() - t1, 2)
        # random-feature nonlinear residual: features from X
        g = torch.Generator().manual_seed(a.seed)
        R = torch.randn(D, a.rf, generator=g) / np.sqrt(D)
        b = torch.randn(a.rf, generator=g) * 0.1
        def feat(X):
            return torch.cat([X, torch.tanh(X @ R + b)], 1)
        t2 = time.time()
        mx2, my2, W2 = ridge_fit(feat(Xtr), Ytr, a.lam)
        pred2 = (feat(Xte) - mx2) @ W2 + my2
        nlf = centered_metrics(pred2, Yte)
        nlf["fit_s"] = round(time.time() - t2, 2)
        trans[f"{la}->{lb}"] = {"linear": lin, "rf": nlf}
        print(la, lb, "lin", lin, "rf", nlf, flush=True)
    res["per_transition"] = trans

    # shared operator: fit on held-out first part of transitions (when >=4 layers, hold out deeper transitions)
    if len(layers) >= 4:
        ktrain = max(1, len(layers) - 3)      # e.g. 8 layers -> train on first 4 transitions, hold 3
        train_pairs = list(zip(layers[:ktrain + 1][:-1], layers[:ktrain + 1][1:]))
        held_pairs = list(zip(layers[ktrain:][:-1], layers[ktrain:][1:])) if False else list(zip(layers[ktrain:-1], layers[ktrain + 1:]))
        # transitions ending at layers > ktrain are unseen: pairs (layer[k], layer[k+1]) for k >= ktrain
        held_pairs = [(layers[k], layers[k + 1]) for k in range(ktrain, len(layers) - 1)]
        # actually keep first transition after cut as held: layers[:ktrain] includes indices 0..ktrain-1 ; choose cut at index ktrain-? simpler:
        # train on transitions i=0..cut-1, hold i=cut..end
        cut = max(1, (len(layers) - 1) // 2)
        train_pairs = [(layers[i], layers[i + 1]) for i in range(cut)]
        held_pairs = [(layers[i], layers[i + 1]) for i in range(cut, len(layers) - 1)]
    else:
        cut = None
        train_pairs = list(zip(layers[:-1], layers[1:]))
        held_pairs = []
    Xa = torch.cat([H[la][tr] for la, lb in train_pairs], 0)
    Ya = torch.cat([H[lb][tr] for la, lb in train_pairs], 0)
    t1 = time.time()
    mx, my, Wl = ridge_fit(Xa, Ya, a.lam)
    shared_lin_s = round(time.time() - t1, 2)
    g = torch.Generator().manual_seed(a.seed)
    R = torch.randn(D, a.rf, generator=g) / np.sqrt(D)
    b = torch.randn(a.rf, generator=g) * 0.1
    def feat(X):
        return torch.cat([X, torch.tanh(X @ R + b)], 1)
    t2 = time.time()
    mx2, my2, W2 = ridge_fit(feat(Xa), Ya, a.lam)
    shared_rf_s = round(time.time() - t2, 2)
    res["shared_fit"] = {"train_pairs": train_pairs, "held_pairs": held_pairs, "linear_fit_s": shared_lin_s, "rf_fit_s": shared_rf_s}
    # evaluate one-step on all transitions (seen and held)
    one = {}
    for la, lb in zip(layers[:-1], layers[1:]):
        Xte, Yte = H[la][te], H[lb][te]
        one[f"{la}->{lb}"] = {
            "linear": centered_metrics((Xte - mx) @ Wl + my, Yte),
            "rf": centered_metrics((feat(Xte) - mx2) @ W2 + my2, Yte),
        }
    res["shared_one_step"] = one
    # rollout from layer4 (if present) through all layers using predicted states (depth extrapolation proxy)
    roll = {}
    if 4 in H:
        for mode in ("linear", "rf"):
            cur = H[4][te]
            steps = []
            for la, lb in zip(layers[:-1], layers[1:]):
                if mode == "linear":
                    cur = (cur - mx) @ Wl + my
                else:
                    cur = (feat(cur) - mx2) @ W2 + my2
                steps.append((lb, centered_metrics(cur, H[lb][te])))
            roll[mode] = {str(lb): m for lb, m in steps}
        res["rollout_from_layer4"] = roll
    res["timing_s"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print("DONE", res["timing_s"])


if __name__ == "__main__":
    main()
