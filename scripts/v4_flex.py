"""Is the loop model's thinking mechanical (template-bound) or a flexible internal representation?

On an E-LOOP run (src/iyafai/v4/loop.py) this measures, at test-time cycles 4/8/16/32 (teacher-forced exact match):
  seen     training styles (0, 1), EN+JA
  para     held-out paraphrase style 2 (same problems, wording never trained)
  ja/en    per language
  combo    held-out composition: a chain defines the starting amount of a word problem
and probes the thinking state (the state at the question's end, cycle by cycle):
  probe_var    chain: can a linear read-out tell which variable the model is on after c cycles? (chance ~1/23)
  probe_val    arith: linear read-out of the running value after c cycles (R^2)
A flexible model keeps most of its accuracy on para / combo and carries the variable / value in its state.

usage: PYTHONPATH=src python scripts/v4_flex.py <run_dir> [--device cuda] [--n 48] -> <run_dir>/flex.json
"""
import argparse
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from iyafai.v4 import ptasks as pt
from iyafai.v4.cart import Vocab
from iyafai.v4.loop import Looper, accuracy, batch, qend

CYC = (4, 8, 16, 32)


def acc_set(m, voc, dev, fams, ds, style, lang, n, seed):
    out = {}
    for fam in fams:
        for d in ds:
            r = random.Random(seed + 31 * d + sum(map(ord, fam)))
            exs = [pt.make(r, fam, d, lang=lang if lang else None, style=style if style is not None else None)
                   for _ in range(n)]
            for c, a in accuracy(m, voc, exs, CYC, dev).items():
                out[f"{fam}{d}/c{c}"] = round(a, 3)
    for c in CYC:
        vals = [v for k, v in out.items() if k.endswith(f"/c{c}")]
        out[f"all/c{c}"] = round(sum(vals) / len(vals), 3)
    return out


@torch.no_grad()
def states(m, voc, exs, cycles, dev, bs=64):
    """Thinking state at the question's end after each cycle: list over cycles of (N, d)."""
    outs = [[] for _ in range(cycles)]
    for i in range(0, len(exs), bs):
        x, y, v = batch(voc, exs[i:i + bs], dev)
        xe = m.encode(x, v)
        zH, zL = m.init(xe)
        gp = qend(y)
        ar = torch.arange(x.shape[0], device=x.device)
        for c in range(cycles):
            zH, zL = m.cycle(xe, zH, zL, v, gp)
            outs[c].append(zH[ar, gp].float().cpu())
    return [torch.cat(o) for o in outs]


def fit_probe(X, y, classes=None, steps=300):
    """Linear probe, 2/3 train 1/3 test. classes -> accuracy (softmax regression), else R^2 (ridge)."""
    n = len(X); k = (2 * n) // 3
    X = (X - X[:k].mean(0)) / (X[:k].std(0) + 1e-5)
    if classes is None:
        Xa = torch.cat([X, torch.ones(n, 1)], 1)
        A = Xa[:k]; w = torch.linalg.solve(A.T @ A + 10.0 * torch.eye(A.shape[1]), A.T @ y[:k])
        pred = Xa[k:] @ w
        ss = ((y[k:] - y[k:].mean()) ** 2).sum()
        return round(float(1 - ((pred - y[k:]) ** 2).sum() / ss), 3)
    W = torch.zeros(X.shape[1], classes, requires_grad=True); b = torch.zeros(classes, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05, weight_decay=1e-3)
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(X[:k] @ W + b, y[:k])
        opt.zero_grad(); loss.backward(); opt.step()
    return round(float(((X[k:] @ W + b).argmax(1) == y[k:]).float().mean()), 3)


def probes(m, voc, dev, n=900, d=6, cycles=5):
    # only cycles < d: at c >= d the target is the asked variable, which the question itself names (trivial)
    res = {}
    r = random.Random(4242)
    exs = [pt.make(r, "chain", d) for _ in range(n)]
    S = states(m, voc, exs, cycles, dev)
    for c in range(1, cycles + 1):
        j = min(c, d) - 1                                   # variable reached after c steps (capped at the answer)
        y = torch.tensor([pt.VARS.index(e["steps"][j].split(" = ")[0]) for e in exs])
        res[f"probe_var/c{c}"] = fit_probe(S[c - 1], y, classes=len(pt.VARS))
    exs = [pt.make(r, "arith", d) for _ in range(n)]
    S = states(m, voc, exs, cycles, dev)
    for c in range(1, cycles + 1):
        j = min(c, d) - 1
        y = torch.tensor([float(e["steps"][j]) for e in exs])
        y = (y - y.mean()) / (y.std() + 1e-5)
        res[f"probe_val/c{c}"] = fit_probe(S[c - 1], y)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--only-para2", action="store_true", help="add the para2 set to an existing flex.json and stop")
    ap.add_argument("--novel", action="store_true", help="with --only-para2: also the made-up-word sets (held / real words)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ck = torch.load(os.path.join(a.run, "ckpt.pt"), map_location=a.device, weights_only=False)
    ar = ck["args"]
    if ar.get("neg_eig"):
        import iyafai.v4.layers as _layers
        _layers.NEG_EIG = True
    voc = Vocab(json.load(open(os.path.join(a.run, "vocab.json"))))
    m = Looper(len(voc), ar["d"], ar["heads"], ar["enc"], ar["mod"], ar["mode"], ar["T"], ar.get("xnorm", False),
               ar.get("bcast", False)).to(a.device)
    m.load_state_dict(ck["model"]); m.eval()
    fams, ds = list(pt.FAMILIES), (2, 4, 6, 8, 10)
    res = {}
    fp = os.path.join(a.run, "flex.json")
    if a.only_para2:
        res = json.load(open(fp)) if os.path.exists(fp) else {}
        tf = ar.get("fams").split(",") if ar.get("fams") else fams
        sets = [("para2", pt.PARA2_STYLE), ("seen_tf", None)]
        if a.novel:
            sets += [("novel_held", pt.NOVEL_STYLE), ("novel_real", pt.NOVEL_REAL)]
        for name, st in sets:     # seen_tf = same families/seed, training styles
            res[name] = acc_set(m, voc, a.device, [f for f in tf if st not in (pt.NOVEL_STYLE, pt.NOVEL_REAL)
                                                  or f in ("arith", "word")], ds, style=st, lang=None, n=a.n, seed=900)
            print(name, {k: v for k, v in res[name].items() if k.startswith("all")}, flush=True)
        json.dump(res, open(fp, "w"), indent=1)
        return
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=a.device.startswith("cuda")):
        for name, kw in [("seen", dict(style=None, lang=None)), ("para", dict(style=pt.HELD_STYLE, lang=None)),
                         ("en", dict(style=None, lang="en")), ("ja", dict(style=None, lang="ja"))]:
            r = acc_set(m, voc, a.device, fams, ds, n=a.n, seed=900, **kw)
            res[name] = r
            print(name, {k: v for k, v in r.items() if k.startswith("all")}, flush=True)
        for name, st in [("combo_seen", None), ("combo_para", pt.HELD_STYLE)]:
            r = acc_set(m, voc, a.device, ["combo"], (2, 4, 6, 8), style=st, lang=None, n=a.n, seed=950)
            res[name] = r
            print(name, {k: v for k, v in r.items() if k.startswith("all")}, flush=True)
    p = probes(m, voc, a.device)
    res["probe"] = p
    print("probe", p, flush=True)
    json.dump(res, open(os.path.join(a.run, "flex.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
