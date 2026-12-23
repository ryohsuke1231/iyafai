"""Precompute teacher top-k next-token distributions on a Qwen-token corpus (Qwen3.5 shares Qwen4's 248k vocab).
Output: <out>/topk_ids.npy int32 [N, k], <out>/topk_lp.npy fp16 [N, k] (log-probs, renormalised over the top-k is NOT done),
aligned with tokens [start, start+N): row i = teacher distribution for the token after position i. Resumable by window.

  python scripts/v9/teacher_topk.py --model ~/hf/Qwen3.5-4B-Base --data ~/data/v9_qmix/train.u32 --start 0 --n 40000000 \
      --out ~/data/v9_qmix/t4b_0_40M --k 32 --seq 1024 --batch 8 --load4bit
"""
import argparse
import os
import time

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--k", type=int, default=32); ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--ctx", type=int, default=128, help="extra left context tokens per window (not written)")
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--load4bit", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM
    kw = {"dtype": torch.bfloat16 if a.device != "cpu" else torch.float32}
    if a.load4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
        kw["device_map"] = a.device
    lm = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    if not a.load4bit:
        lm.to(a.device)
    lm.eval()
    from iyafai.softstart import ramp
    ramp(a.device)               # PSU rule on the sub machine: soft GPU load step
    tok = np.memmap(a.data, np.uint32, "r")
    os.makedirs(a.out, exist_ok=True)
    pi, pl = os.path.join(a.out, "topk_ids.npy"), os.path.join(a.out, "topk_lp.npy")
    mode = "r+" if os.path.exists(pi) else "w+"
    ids = np.lib.format.open_memmap(pi, mode=mode, dtype=np.int32, shape=(a.n, a.k))
    lps = np.lib.format.open_memmap(pl, mode=mode, dtype=np.float16, shape=(a.n, a.k))
    nwin = (a.n + a.seq - 1) // a.seq
    done = 0
    if mode == "r+":         # resume: windows whose last row is filled (lp != 0)
        while done < nwin and lps[min(a.n, (done + 1) * a.seq) - 1, 0] != 0:
            done += 1
        print("resume at window", done, flush=True)
    t0 = time.time(); ntok = 0
    head = lm.get_output_embeddings()
    for w0 in range(done, nwin, a.batch):
        ws = list(range(w0, min(nwin, w0 + a.batch)))
        X = []; L = []
        for w in ws:
            s = a.start + w * a.seq; e = min(a.start + a.n, s + a.seq); c0 = max(0, s - a.ctx)
            x = tok[c0:e].astype(np.int64); L.append((s - c0, e - s)); X.append(x)
        T = max(len(x) for x in X)
        inp = torch.full((len(X), T), 248044, dtype=torch.long)
        for i, x in enumerate(X):
            inp[i, T - len(x):] = torch.from_numpy(x)            # left pad
        with torch.no_grad():
            hs = lm.model(input_ids=inp.to(a.device)).last_hidden_state if hasattr(lm, "model") else None
            for i, (w, (c, n)) in enumerate(zip(ws, L)):
                off = T - len(X[i]) + c
                r0 = w * a.seq
                for c in range(0, n, 256):          # full-vocab logits in chunks (248k vocab; 8 GB GPU)
                    m = min(256, n - c)
                    lg = head(hs[i, off + c: off + c + m]).float().log_softmax(-1)
                    v, ix = lg.topk(a.k, -1); del lg
                    ids[r0 + c: r0 + c + m] = ix.cpu().numpy().astype(np.int32)
                    lps[r0 + c: r0 + c + m] = v.cpu().numpy().astype(np.float16)
                ntok += n
            del hs
        if (w0 // a.batch) % 50 == 0:
            ids.flush(); lps.flush()
            print(f"win {w0}/{nwin} {ntok/(time.time()-t0):.0f} tok/s", flush=True)
    ids.flush(); lps.flush(); print("done", flush=True)


if __name__ == "__main__":
    main()
