"""Build a Qwen-token mixed corpus (u32) from mix_v1_k64 by the exact id map keep[k64-1] (special tokens included).
Sources are interleaved in 64k-token chunks so that any prefix has the same mix (featurisation can stop anywhere).

  python scripts/v9/make_qwen_mix.py --src data/data/mix_v1_k64 --out data/data/v9_qmix --total 200e6
"""
import argparse
import json
import os

import numpy as np

MIX = {  # share of the corpus
    "fineweb_edu": .19, "fineweb2_ja": .19, "smoltalk": .09, "openthoughts": .07, "opencodeinstruct": .07,
    "ja_logic_math_code": .07, "opc_pkg": .05, "openmath2": .05, "openscience": .05, "ja_magpie": .04, "ja_tanuki": .04,
    "opc_evol": .025, "opc_edu": .02, "ja_oasst2": .02, "ja_wikiqa": .02, "gsm8k": .005,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--total", type=float, default=200e6); ap.add_argument("--chunk", type=int, default=65536)
    ap.add_argument("--val-per-src", type=int, default=65536)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    keep = np.load(os.path.join(a.src, "keep.npy")).astype(np.int64)
    lut = np.concatenate([[248044], keep]).astype(np.uint32)          # k64 0 -> EOS
    srcs = {k: np.memmap(os.path.join(a.src, k + ".u16"), np.uint16, "r") for k in MIX}
    pos = {k: 0 for k in MIX}; need = {k: int(v * a.total) for k, v in MIX.items()}
    got = {k: 0 for k in MIX}
    with open(os.path.join(a.out, "train.u32"), "wb") as ft:
        while any(got[k] < need[k] for k in MIX):
            for k in MIX:                    # weighted round robin: each source advances in proportion to its share
                if got[k] >= need[k]:
                    continue
                n = max(1, int(round(a.chunk * MIX[k] / max(MIX.values()))))
                arr = srcs[k]; lim = len(arr) - a.val_per_src
                if pos[k] + n > lim:
                    pos[k] = 0
                ft.write(lut[arr[pos[k]: pos[k] + n].astype(np.int64)].tobytes())
                pos[k] += n; got[k] += n
    with open(os.path.join(a.out, "val.u32"), "wb") as fv:
        for k, arr in srcs.items():
            fv.write(lut[arr[len(arr) - a.val_per_src:].astype(np.int64)].tobytes())
    json.dump({"mix": MIX, "tokens": got, "val_per_src": a.val_per_src}, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print("train", sum(got.values()), "val", a.val_per_src * len(MIX))


if __name__ == "__main__":
    main()
