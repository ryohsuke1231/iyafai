"""Sample text from a core0 checkpoint on the CPU (Engram rows read from the local Qwen4 table, cached).
Full recompute per token (short demos only).

  python scripts/v9/core0_gen.py --ckpt artifacts/v9/core0_eng/model_only.pt --prompt "日本の首都は" --n 60
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core0 import Core0  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--prompt", action="append", default=[])
    ap.add_argument("--prompts-file", default="", help="jsonl with 'input' per line (benchmarks)"); ap.add_argument("--out-jsonl", default="")
    ap.add_argument("--n", type=int, default=60); ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9); ap.add_argument("--rep", type=float, default=1.2)
    ap.add_argument("--data", default="data/data/v9_qmix"); ap.add_argument("--tok", default=os.path.expanduser("~/hf/Qwen3.5-0.8B"))
    ap.add_argument("--meta", default="data/models/q4/eng4_meta.npz")
    ap.add_argument("--table", default="data/models/q4/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf")
    ap.add_argument("--proj", default="data/data/v7t_qwen/eng4_val.npy.proj.npy"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chat", action="store_true", help="wrap each prompt as a user turn (core1 chat format)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); torch.set_num_threads(8)
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ca = s.get("args") or dict(emb="q4emb768.npy", d=768, layers=12, heads=12, seq=1024, inject_at="0,4",
                               no_eng=not any(k.startswith("inj.") for k in s["model"]))
    s["model"] = {k: v.float() if v.is_floating_point() else v for k, v in s["model"].items()}
    use_copy = "cq.weight" in s["model"]
    E = np.load(os.path.join(a.data, ca["emb"])).astype(np.float32); vm = np.load(os.path.join(a.data, ca["emb"].replace(".npy", "_vmap.npy")))
    inv = np.zeros(E.shape[0], dtype=np.int64); used = np.where(vm < E.shape[0] - 1)[0]; inv[vm[used]] = used
    use_eng = not ca.get("no_eng", False)
    core = Core0(E, E.shape[0], ca["d"], ca["layers"], ca["heads"], ca["seq"], fdim=256 if use_eng else 0,
                 inject_at=[int(v) for v in ca["inject_at"].split(",")], copy=use_copy).eval()
    core.load_state_dict(s["model"], strict=False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    if use_eng:
        from eng4 import Engram4
        Eg = Engram4(meta=a.meta, table=a.table); Eg.cache = {}
        WP = (Eg.W.T @ np.load(a.proj).astype(np.float32)).astype(np.float32)
    allrep = []
    if a.prompts_file:
        a.prompt += [json.loads(l)["input"] for l in open(a.prompts_file)]
    done = set()
    if a.out_jsonl and os.path.exists(a.out_jsonl):
        done = {json.loads(l)["input"] for l in open(a.out_jsonl)}
    fo = open(a.out_jsonl, "a") if a.out_jsonl else None
    for p in a.prompt:
        if p in done:
            continue
        gs = []
        ids = tok.encode(f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n" if a.chat else p)
        for _ in range(a.n):
            x = torch.from_numpy(vm[np.array(ids[-ca["seq"]:])])[None]
            f = torch.from_numpy(Eg.emb(np.array(ids[-ca["seq"]:], dtype=np.int64)) @ WP)[None] if use_eng else None
            with torch.no_grad():
                h, _ = core(x, f)
                lg = core.head(h[0, -1]).float()
            for t in set(ids[-64:]):                     # repetition penalty (in student vocab)
                j = vm[t]
                lg[j] = lg[j] / a.rep if lg[j] > 0 else lg[j] * a.rep
            lg[E.shape[0] - 1] = -1e9                    # never emit UNK
            pr = torch.softmax(lg / max(a.temp, 1e-6), -1)
            if use_copy:                                  # X-COPY mixture: g * p_gen + (1-g) * attention over earlier tokens
                hq = h[0]; att = (core.cq(hq[-1:]) @ core.ck(hq).T / 128 ** 0.5).softmax(-1)[0]
                pc = torch.zeros_like(pr).scatter_add_(0, x[0], att); pc[E.shape[0] - 1] = 0
                g = torch.sigmoid(core.cg(hq[-1])); pr = g * pr + (1 - g) * pc; gs.append(float(g))
            if a.temp <= 0:
                nxt = int(pr.argmax()); t = int(inv[nxt]); ids.append(t)
                if t in (248044, 248046):
                    break
                continue
            sp, si = pr.sort(descending=True); keep = sp.cumsum(0) - sp < a.top_p
            nxt = int(si[keep][torch.multinomial(sp[keep] / sp[keep].sum(), 1)])
            t = int(inv[nxt]); ids.append(t)
            if t in (248044, 248046):
                break
        n0 = len(tok.encode(f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n" if a.chat else p))
        gen = ids[n0:]; g4 = [tuple(gen[i:i + 4]) for i in range(len(gen) - 3)]
        rep4 = 1 - len(set(g4)) / max(len(g4), 1); allrep.append(rep4)
        if fo:
            fo.write(json.dumps({"input": p, "output": tok.decode(gen).replace("<|im_end|>", "").strip()}, ensure_ascii=False) + "\n"); fo.flush()
        print("=" * 60); print(f"[rep4 {rep4:.2f}" + (f" mean_g {np.mean(gs):.2f}]" if gs else "]")); print(tok.decode(ids), flush=True)
    print("MEAN_REP4", round(float(np.mean(allrep)), 3))


if __name__ == "__main__":
    main()
