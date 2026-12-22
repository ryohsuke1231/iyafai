"""X-REG-MACHINE (v8 new-core idea, 12-20): a weightless neural interpreter on the X-LATOPS synthetic programs.

Zero gradient training:
  - fixed random character n-gram features (count-sketch of char bigrams/trigrams, F=2048)
  - closed-form ridge linear decoders for each line's instruction fields (op, lhs, v1, v2, v3, const)
  - analytic discrete register-file executor (mod-10 variable updates), no neural weights in the loop

The executor runs an arbitrary number of lines L (no learned depth limit) -> measures depth extrapolation
on held-out lengths up to L=64. Run:

  PYTHONPATH=src python scripts/x_reg_machine.py --out artifacts/v7/xreg
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from x_latops import VARS, gen_program  # noqa: E402
import x_latops  # noqa: E402
x_latops.LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!@"  # allow L up to 64

OPS = ["const", "addc", "add", "mulc", "mul", "sub", "copy", "if", "swap"]
OP2I = {o: i for i, o in enumerate(OPS)}


def parse_line_to_fields(line: str) -> dict:
    """Teacher parsing of a line like 'A:a=3' (use for supervision only; inference uses only features+decoder)."""
    body = line.split(":", 1)[1]
    if body.startswith("if "):
        m = re.match(r"if (\w)>(\w):(\w)=(\w)", body)
        y, z, x, w = m.groups()
        return {"op": OP2I["if"], "lhs": VARS.index(x), "v1": VARS.index(y), "v2": VARS.index(z),
                "v3": VARS.index(w), "const": 0}
    if "=" in body and "," in body.split("=")[0]:
        left = body.split("=")[0]
        y, z = left.split(",")
        return {"op": OP2I["swap"], "lhs": VARS.index(y), "v1": VARS.index(z), "v2": 0, "v3": 0, "const": 0}
    lhs, rhs = body.split("=", 1)
    x = VARS.index(lhs)
    if rhs.isdigit():
        return {"op": OP2I["const"], "lhs": x, "v1": 0, "v2": 0, "v3": 0, "const": int(rhs)}
    if "+" in rhs:
        y, c = rhs.split("+")
        if y.isdigit() and c.isdigit():
            pass
        if y in VARS and c.isdigit():
            return {"op": OP2I["addc"], "lhs": x, "v1": VARS.index(y), "v2": 0, "v3": 0, "const": int(c)}
        return {"op": OP2I["add"], "lhs": x, "v1": VARS.index(y), "v2": VARS.index(c), "v3": 0, "const": 0}
    if "*" in rhs:
        y, c = rhs.split("*")
        if y in VARS and c.isdigit():
            return {"op": OP2I["mulc"], "lhs": x, "v1": VARS.index(y), "v2": 0, "v3": 0, "const": int(c)}
        return {"op": OP2I["mul"], "lhs": x, "v1": VARS.index(y), "v2": VARS.index(c), "v3": 0, "const": 0}
    if "-" in rhs:
        y, z = rhs.split("-")
        return {"op": OP2I["sub"], "lhs": x, "v1": VARS.index(y), "v2": VARS.index(z), "v3": 0, "const": 0}
    if rhs in VARS:
        return {"op": OP2I["copy"], "lhs": x, "v1": VARS.index(rhs), "v2": 0, "v3": 0, "const": 0}
    raise ValueError(body)


F_DIM = 1024


def feats(line: str, F=F_DIM) -> np.ndarray:
    """Fixed deterministic count-sketch features of a line body (chars, bigrams, trigrams)."""
    s = line
    v = np.zeros(F, dtype=np.float32)
    def h(tok: str) -> int:
        x = 2166136261
        for ch in tok:
            x = ((x ^ ord(ch)) * 16777619) & 0xFFFFFFFF
        return x
    toks = [f"c{c}" for c in s]
    toks += [f"b{s[i:i+2]}" for i in range(len(s) - 1)]
    toks += [f"t{s[i:i+3]}" for i in range(len(s) - 2)]
    for t in toks:
        hv = h(t)
        v[hv % F] += 1.0 if (hv >> 20) & 1 else -1.0
    n = np.linalg.norm(v)
    if n > 0:
        v /= n
    return v


FIELD_SIZES = {"op": len(OPS), "lhs": len(VARS), "v1": len(VARS), "v2": len(VARS), "v3": len(VARS), "const": 10}


def relevant_mask(field, op):
    # which fields are meaningful for each op
    if field == "op":
        return True
    op = OPS[op] if isinstance(op, int) else op
    if field == "const":
        return op in ("const", "addc", "mulc")
    if field == "v1":
        return op not in ("const",)
    if field == "v2":
        return op in ("add", "mul", "sub", "swap", "if")
    if field == "v3":
        return op == "if"
    if field == "lhs":
        return True
    return True


def fit_ridge(X, Y, lam):
    F = X.shape[1]
    G = X.T @ X
    G[np.diag_indices_from(G)] += lam
    C = X.T @ Y
    return np.linalg.solve(G, C)


def make_dataset(rng, nprog, lmin, lmax):
    rows, parsed = [], []
    for _ in range(nprog):
        L = rng.randint(lmin, lmax)
        text, states, q, ans = gen_program(rng, L)
        lines = text.split(";")
        prog = lines[:-1]
        query = lines[-1]        # "?a"
        for i, line in enumerate(prog):
            # keep label out of features? line has label "A:"; use full line incl label? labels shift with L position; better strip label!
            body = line.split(":", 1)[1]
            rows.append({"feat": feats(body), "fields": parse_line_to_fields(line), "body": body})
    return rows


def predict_program(text, decoders, Xfeat):
    lines = text.split(";")
    prog = lines[:-1]
    q = lines[-1][1:]
    env = {}
    for i, line in enumerate(prog):
        body = line.split(":", 1)[1]
        f = feats(body)[None, :]
        op = OPS[int(np.argmax(f @ decoders["op"]))]
        pred = {}
        for fld in ("lhs", "v1", "v2", "v3", "const"):
            pred[fld] = int(np.argmax(f @ decoders[fld]))
        # analytic register operations (mod 10, undefined = absent)
        if op == "const":
            env[VARS[pred["lhs"]]] = pred["const"]
        elif op in ("addc", "add", "mulc", "mul", "sub", "copy"):
            def getv(vi):
                v = VARS[vi]
                return env[v] if v in env else None
            x = VARS[pred["lhs"]]
            if op == "copy":
                y = getv(pred["v1"])
                if y is not None: env[x] = y
                continue
            if op in ("addc", "mulc"):
                y = getv(pred["v1"])
                if y is None: continue
                c = pred["const"]
                env[x] = (y + c) % 10 if op == "addc" else (y * c) % 10
            else:
                y, z = getv(pred["v1"]), getv(pred["v2"])
                if y is None or z is None: continue
                if op == "add": env[x] = (y + z) % 10
                elif op == "mul": env[x] = (y * z) % 10
                elif op == "sub": env[x] = (y - z) % 10
        elif op == "if":
            y, z, w = VARS[pred["v1"]], VARS[pred["v2"]], VARS[pred["v3"]]
            x = VARS[pred["lhs"]]
            if y in env and z in env and w in env and env[y] > env[z]:
                env[x] = env[w]
        elif op == "swap":
            y, z = VARS[pred["lhs"]], VARS[pred["v1"]]
            if y in env and z in env:
                env[y], env[z] = env[z], env[y]
    return env.get(q, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/v7/xreg")
    ap.add_argument("--train-progs", type=int, default=800)
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rng = random.Random(a.seed)
    rows = make_dataset(rng, a.train_progs, 2, 12)
    X = np.stack([r["feat"] for r in rows])
    res = {"n_train_lines": len(rows), "n_train_progs": a.train_progs}
    decoders = {}
    for fld, K in FIELD_SIZES.items():
        idx = [i for i, r in enumerate(rows) if relevant_mask(fld, r["fields"]["op"])]
        Xi = X[idx]
        Yi = np.zeros((len(idx), K), dtype=np.float32)
        for j, i in enumerate(idx):
            Yi[j, rows[i]["fields"][fld]] = 1.0
        W = fit_ridge(Xi, Yi, a.lam)
        decoders[fld] = W
        pred = np.argmax(Xi @ W, 1) == np.array([rows[i]["fields"][fld] for i in idx])
        res[f"field_acc_{fld}"] = round(float(pred.mean()), 4)
        print("fit", fld, len(idx), res[f"field_acc_{fld}"], round(time.time() - t0, 1), flush=True)
    # held-out line parse accuracy
    test_rows = make_dataset(rng, 300, 2, 20)
    Xt = np.stack([r["feat"] for r in test_rows])
    parse = {}
    for fld in FIELD_SIZES:
        K = FIELD_SIZES[fld]
        idx = [i for i, r in enumerate(test_rows) if relevant_mask(fld, r["fields"]["op"])]
        pr = np.argmax(Xt[idx] @ decoders[fld], 1)
        gt = np.array([test_rows[i]["fields"][fld] for i in idx])
        parse[fld] = round(float((pr == gt).mean()), 4)
    res["heldout_line_field_acc"] = parse
    res["line_exact_acc"] = round(float(np.mean([
        np.argmax(Xt[i] @ decoders["op"]) == r["fields"]["op"] and
        all(np.argmax(Xt[i] @ decoders[f]) == r["fields"][f] for f in ("lhs", "v1") if relevant_mask(f, r["fields"]["op"]))
        for i, r in enumerate(test_rows)
    ])), 4)
    print({k: v for k, v in res.items() if isinstance(v, (int, float, dict))}, "fit_s", round(time.time() - t0, 1), flush=True)
    # end-to-end by length (extrapolation: trained lines from L<=12/20, test L up to 64)
    ev = {}
    for L in [2, 4, 8, 12, 16, 24, 32, 48, 64]:
        correct = []
        for _ in range(a.eval_n):
            text, states, q, ans = gen_program(rng, L)
            pred = predict_program(text, decoders, None)
            correct.append(pred == ans)
        ev[str(L)] = round(float(np.mean(correct)), 3)
        print("L", L, ev[str(L)], flush=True)
    res["e2e_acc_by_L"] = ev
    res["timing_s"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print("DONE", res["timing_s"])


if __name__ == "__main__":
    main()
