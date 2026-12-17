"""Offline teacher distributions for v4 KD (plan A): run Qwen3.5 (same tokenizer; our 65k vocab is a pruned subset)
over windows of mix_v1_k64 and store, per position, the teacher's top-K next tokens restricted to our vocabulary.

Output dir (appendable, resumable):  x.u16 (N, T+1) input windows in OUR ids,  ids.u16 (N, T, K) our ids,
lp.f16 (N, T, K) teacher log-probs (renormalised over the kept top-K),  src.u8 (N,) source index,  meta.json.
Our ids map to Qwen ids by keep[id-1]; every our-id sequence is a valid Qwen token sequence.

usage (secondary GPU): python scripts/v4_teacher_topk.py --model models/Qwen3.5-4B-Base --data data/mix_v1_k64 \
        --out data/kd_q4b --tokens 3e8 --seq 1024 --batch 8 [--sources fineweb_edu,smoltalk,...] [--bits 4]
"""
import argparse, json, os, signal, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=float, default=3e8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--bits", type=int, default=4, choices=[4, 8, 16])
    ap.add_argument("--sources", default=None, help="comma list; default = all with mix weights")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    os.environ.setdefault("V4_DATA", args.data)
    from iyafai.v4.data import Mix
    from transformers import AutoModelForCausalLM
    mix = Mix(args.data, seed=args.seed)
    if args.sources:
        keep_src = set(args.sources.split(","))
        p = np.array([pp if s in keep_src else 0.0 for s, pp in zip(mix.src, mix.p)])
        mix.p = p / p.sum()
    keep = np.load(os.path.join(args.data, "keep.npy")).astype(np.int64)          # our id-1 -> qwen id
    kmap = torch.from_numpy(keep)
    inv = torch.full((262144,), 0, dtype=torch.long)
    inv[kmap] = torch.arange(1, len(keep) + 1)                                      # qwen id -> our id (0 = absent)
    kw = {}
    if args.bits == 4:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                                       bnb_4bit_quant_type="nf4")
    elif args.bits == 8:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    os.makedirs(args.out, exist_ok=True)
    T, K, B = args.seq, args.k, args.batch
    names = {"x.u16": (T + 1) * 2, "ids.u16": T * K * 2, "lp.f16": T * K * 2, "src.u8": 1}   # bytes per window
    paths = {n: os.path.join(args.out, n) for n in names}
    done = min((os.path.getsize(p) // names[n]) if os.path.exists(p) else 0 for n, p in paths.items())
    for n, p in paths.items():                                  # crash-safe resume: cut to whole, common windows
        if os.path.exists(p):
            os.truncate(p, done * names[n])
    fx, fi, fl, fs = (open(paths[n], "ab") for n in names)
    mix.rng = np.random.default_rng(args.seed + done)
    target = int(args.tokens // T)
    json.dump({"seq": T, "k": K, "model": args.model, "sources": args.sources, "target_windows": target},
              open(os.path.join(args.out, "meta.json"), "w"))
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    t0, n0 = time.time(), done
    big = torch.finfo(torch.float32).min
    V = model.get_output_embeddings().weight.shape[0]
    invc = inv[:V].cuda()
    absent = invc == 0
    from iyafai.softstart import ramp; ramp("cuda")             # GPU load step from idle tripped the PSU (2026-12-14)
    while done < target and not stop:
        x, _ = mix.batch(B, T)
        srcs = mix.rng.integers(0, 1, B)                       # placeholder (Mix.batch hides the source)
        q = kmap[(x - 1).clamp(min=0)].cuda()                   # qwen ids
        with torch.no_grad():                                   # full logits (B,T,248k) do not fit: head in chunks
            out = model(input_ids=q[:, :-1], output_hidden_states=True, logits_to_keep=1)
            hs = out.hidden_states[-1]
            head = model.get_output_embeddings()
            tops, tis = [], []
            for i in range(0, hs.shape[1], 128):
                lg = head(hs[:, i:i + 128]).float()
                lg = lg.masked_fill(absent, big)                # only tokens in our vocab
                tp, ti = lg.topk(K, dim=-1)
                tops.append(tp); tis.append(ti)
            top, ti = torch.cat(tops, 1), torch.cat(tis, 1)
            if done == n0:                                      # self-check: hidden_states[-1] must be the final-normed
                ref = out.logits[:, -1].float()                 # state, i.e. head(hs) == the model's own logits
                mine = head(hs[:, -1:]).float()[:, 0]
                err = float((ref - mine).abs().max() / ref.abs().max())
                print(f"head(hidden) vs logits rel err {err:.4f}", flush=True)
                assert err < 0.02, "hidden_states[-1] is not the final-normed state: apply model.model.norm first"
        lp = torch.log_softmax(top, -1)
        oid = invc[ti]
        fx.write(x.numpy().astype(np.uint16).tobytes())
        fi.write(oid.cpu().numpy().astype(np.uint16).tobytes())
        fl.write(lp.cpu().numpy().astype(np.float16).tobytes())
        fs.write(srcs.astype(np.uint8).tobytes())
        done += B
        if done % (B * 50) == 0:
            for f in (fx, fi, fl, fs):
                f.flush()
            el = time.time() - t0
            print(json.dumps({"windows": done, "tokens": done * T, "tok_s": round((done - n0) * T / el)}), flush=True)
    for f in (fx, fi, fl, fs):
        f.close()
    print("stopped" if stop else "done", flush=True)
    if stop:
        sys.exit(143)


if __name__ == "__main__":
    main()
