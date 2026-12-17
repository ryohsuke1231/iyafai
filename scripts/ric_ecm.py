"""Effective compute multiplier from ric_eval.jsonl: base_* runs give loss(tokens) (log-linear interpolation, H8em
excluded since its schedule differs); for each ric_* run, ECM = tokens base needs to reach the RIC loss / RIC tokens.
Baseline mode = best of the base model's own modes (plain / prev / ric), per key (all or one source).

  python3 scripts/ric_ecm.py artifacts/v4/amd/ric_eval.jsonl [--keys all,fineweb_edu,...]
"""
import argparse
import json
import math

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--keys", default="all,fineweb_edu,fineweb2_ja,ja_wikiqa,openthoughts,smoltalk,openmath2,opc_pkg")
    a = ap.parse_args()
    R = {}
    for l in open(a.jsonl):
        d = json.loads(l)
        R[d["tag"]] = d
    tok = lambda t: float(t.split("_")[1].rstrip("M")) * 1e6
    bases = sorted([t for t in R if t.startswith("base_")], key=tok)
    rics = sorted([t for t in R if t.startswith("ric_")], key=tok)
    for k in a.keys.split(","):
        bx = [math.log(tok(t)) for t in bases]
        by = [min(R[t][m].get(k, 9) for m in ("plain", "prev", "ric")) for t in bases]
        print(f"[{k}] base best-mode: " + ", ".join(f"{t}={y:.4f}" for t, y in zip(bases, by)))
        for t in rics:
            for m in ("ric", "plain"):
                y = R[t][m].get(k)
                if y is None:
                    continue
                # loss decreases with tokens: interpolate / extrapolate log(tokens) at loss y
                if len(bx) >= 2:
                    sl, ic = np.polyfit(bx, by, 1)
                    need = math.exp((y - ic) / sl)
                    print(f"   {t} [{m}] {y:.4f} -> base needs {need/1e6:.0f}M tokens, ECM {need/tok(t):.2f}"
                          + ("  (extrapolated)" if y < min(by) or y > max(by) else ""))
                else:
                    print(f"   {t} [{m}] {y:.4f}")


if __name__ == "__main__":
    main()
