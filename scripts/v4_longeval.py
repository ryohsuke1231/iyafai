"""Long-context use (owner request 2): next-token loss by position inside long held-out documents. If the model uses
long-range context, the loss keeps falling at late positions (8k-32k); a model that forgets stays flat after its
training length. Documents: val split (last 0.2%) of every source with docs >= T tokens (pg19 / aozora / openthoughts ...).

  python3 scripts/v4_longeval.py --ckpt runs/main_lm/ckpt.pt --T 16384 --n 16 [--mem runs/main_pkm/mem]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from iyafai.v4.core import Core, CoreConfig          # noqa: E402
from iyafai.v4.data import Mix                        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mem", default=None, help="memory table dir (memlayer) if the model has one")
    ap.add_argument("--T", type=int, default=16384)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=4096, help="feed in chunks carrying the state (decode-style)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = CoreConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in s["cfg"].items()})
    core = Core(cfg)
    core.load_state_dict(s["core"])
    core = core.to(a.device).eval()
    ar = s.get("args", {})
    if cfg.ternary and ar.get("ternary_from", 0) > 0:      # lm.py trains full precision until ternary_from x total steps
        total = int(ar["tokens"] // (ar["batch"] * ar["seq"] * ar["accum"]))
        on = s["step"] >= int(ar["ternary_from"] * total)
        from iyafai.v4.layers import Lin
        for m in core.modules():
            if isinstance(m, Lin):
                m.ternary = on
        print("ternary", on, flush=True)
    if cfg.mem_keys:
        from iyafai.v4.memlayer import MemTable
        tab = MemTable(cfg.mem_keys, cfg.mem_dv or cfg.d, device=a.device)
        tab.load(a.mem or os.path.join(os.path.dirname(a.ckpt), "mem"))
        core.attach_table(tab)
    mix = Mix()
    S, St, L, _ = mix.long_docs(a.T + 1)
    rng = np.random.default_rng(0)
    cand = []
    for j in rng.permutation(len(S)):
        s_, st, ln = S[j], St[j], L[j]
        n = len(mix.tok[s_])
        if st >= int(n * (1 - mix.val_frac)):           # held-out part only
            cand.append((s_, st))
        if len(cand) >= a.n:
            break
    edges = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
    edges = [e for e in edges if e < a.T] + [a.T]
    tot = np.zeros(len(edges) - 1)
    per_src = {}
    for s_, st in cand:
        x = torch.from_numpy(mix.tok[s_][st:st + a.T + 1].astype(np.int64))[None].to(a.device)
        ce = []
        state = None
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.device.startswith("cuda")):
            for i in range(0, a.T, a.chunk):
                h, state = core.hidden(x[:, i:min(a.T, i + a.chunk)], state=state, return_state=True)
                lg = core.logits(h).float()
                ce.append(F.cross_entropy(lg[0], x[0, i + 1:min(a.T, i + a.chunk) + 1], reduction="none").cpu())
        ce = torch.cat(ce).numpy()
        b = np.array([ce[edges[k]:edges[k + 1]].mean() for k in range(len(edges) - 1)])
        tot += b
        per_src.setdefault(mix.src[s_], []).append(b)
    res = {"ckpt": a.ckpt, "T": a.T, "n": len(cand),
           "loss_by_pos": {f"{edges[k]}-{edges[k + 1]}": round(float(tot[k] / len(cand)), 4) for k in range(len(edges) - 1)},
           "per_source": {k: [round(float(z), 3) for z in np.mean(v, 0)] for k, v in per_src.items()}}
    print(json.dumps(res, ensure_ascii=False), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
