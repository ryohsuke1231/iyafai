"""Knowledge map from weights only (ABSORB_NO_RUN §2.1): read each layer's router rows against token directions
(input embedding for early layers, output head for late layers), take every expert's top tokens, classify them by script/kind,
and count experts per domain per layer. Works for Qwen4 (GGUF) and DeepSeek-V4.1-Flash (selected safetensors).

  python scripts/v9/knowledge_map.py qwen4 --gguf data/models/q4/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf --out artifacts/v9/kmap_qwen4.json
  python scripts/v9/knowledge_map.py ds --dir ~/data/ds_map --tok ~/hf/deepseek_v4_flash/tokenizer.json --out artifacts/v9/kmap_ds.json
"""
import argparse
import glob
import json
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np

CODE_KW = set("def return import class self for while if else elif try except lambda function var let const int void public static "
              "include print printf std null None True False async await yield struct fn impl".split())


def tok_kind(s):
    s = s.replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n")
    t = s.strip()
    if not t:
        return "space"
    if any(ch in "{}();=<>[]#:/*&|+-%^~\\$@!?\"'`.,_" for ch in t) and not any(ch.isalpha() for ch in t):
        return "punct_code"
    if t in CODE_KW or re.fullmatch(r"[a-z]+_[a-z_]+|[a-z]+[A-Z][A-Za-z]+", t):
        return "code_ident"
    if t.isdigit():
        return "digit"
    kinds = Counter()
    for ch in t:
        n = unicodedata.name(ch, "")
        if "HIRAGANA" in n or "KATAKANA" in n:
            kinds["ja_kana"] += 1
        elif "CJK" in n:
            kinds["cjk"] += 1
        elif "HANGUL" in n:
            kinds["ko"] += 1
        elif "CYRILLIC" in n:
            kinds["cyrillic"] += 1
        elif "LATIN" in n:
            kinds["latin"] += 1
        elif "ARABIC" in n or "HEBREW" in n or "DEVANAGARI" in n or "THAI" in n:
            kinds["other_script"] += 1
        elif ch.isdigit():
            kinds["digit"] += 1
        else:
            kinds["sym"] += 1
    return kinds.most_common(1)[0][0] if kinds else "sym"


def expert_domains(R, X, kinds, top=50, vocab=None, base=None):
    """R [E,d] router rows, X [V,d] token directions (fp16), kinds [V] -> per expert dominant kind and its share"""
    # center both sides: the router rows share a common component and the token directions a common mean,
    # which otherwise make every expert pick the same token cluster (digits / latin)
    Rc = R.astype(np.float32) - R.astype(np.float32).mean(0, keepdims=True)
    S = np.concatenate([Rc @ X[i:i + 32768].astype(np.float32).T for i in range(0, X.shape[0], 32768)], 1)  # X pre-centred/normalised
    idx = np.argpartition(-S, top, axis=1)[:, :top]
    out = []
    for e in range(R.shape[0]):
        c = Counter(kinds[i] for i in idx[e])
        lifts = {k: (n / top) / base[k] for k, n in c.items() if n >= 5}
        k = max(lifts, key=lifts.get) if lifts else "mixed"
        if lifts and lifts[k] < 2.0:
            k = "mixed"
        order = idx[e][np.argsort(-S[e, idx[e]])][:20]
        out.append((k, round(lifts.get(k, 0.0), 2), [vocab[i] for i in order] if vocab else []))
    return out


def summarize(per_layer, nl):
    agg = defaultdict(lambda: np.zeros(nl))
    for l, doms in per_layer.items():
        for x in doms:
            agg[x[0]][l] += 1
    return {k: v.tolist() for k, v in agg.items()}


def prep(X, chunk=32768):
    """centre and L2-normalise token directions once (fp16, chunked to keep memory low)"""
    mu = np.zeros(X.shape[1], np.float64)
    for i in range(0, X.shape[0], chunk):
        mu += X[i:i + chunk].astype(np.float64).sum(0)
    mu = (mu / X.shape[0]).astype(np.float32)
    for i in range(0, X.shape[0], chunk):
        c = X[i:i + chunk].astype(np.float32) - mu
        X[i:i + chunk] = (c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-6)).astype(np.float16)
    return X


def run(routers, emb, head, kinds, out, top=50, vocab=None):
    nl = max(routers) + 1
    emb = prep(emb); head = prep(head)
    vk0 = Counter(kinds); base = {k: v / len(kinds) for k, v in vk0.items()}
    per_layer = {}
    for l in sorted(routers):
        X = emb if l < nl // 2 else head
        per_layer[l] = expert_domains(routers[l], X, kinds, top, vocab, base)
        c = Counter(x[0] for x in per_layer[l])
        print(f"layer {l:2d} ({'emb ' if l < nl // 2 else 'head'}): " + " ".join(f"{k}:{n}" for k, n in c.most_common(8)), flush=True)
    s = summarize(per_layer, nl)
    tot = {k: int(sum(v)) for k, v in s.items()}
    print("TOTAL experts by dominant kind:", dict(sorted(tot.items(), key=lambda x: -x[1])))
    vk = Counter(kinds)
    print("vocab share:", {k: round(v / len(kinds), 3) for k, v in vk.most_common(10)})
    json.dump({"per_layer": {l: per_layer[l] for l in per_layer}, "summary": s, "total": tot,
               "vocab": dict(vk)}, open(out, "w"), default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["qwen4", "ds"])
    ap.add_argument("--gguf"); ap.add_argument("--dir"); ap.add_argument("--tok"); ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=50)
    a = ap.parse_args()
    if a.model == "qwen4":
        from gguf import GGUFReader
        from gguf.quants import dequantize
        r = GGUFReader(a.gguf)
        f = r.fields["tokenizer.ggml.tokens"]
        vocab = [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
        T = {t.name: t for t in r.tensors}
        def get(n):
            t = T[n]; return dequantize(t.data, t.tensor_type).reshape(list(reversed([int(x) for x in t.shape]))).astype(np.float16)
        emb = get("token_embd.weight"); head = get("output.weight")
        routers = {int(n.split(".")[1]): get(n) for n in T if n.endswith("ffn_gate_inp.weight") and "nextn" not in n}
        routers = {l: v for l, v in routers.items() if l < 40}
    else:
        from safetensors.numpy import load_file
        import torch
        from safetensors.torch import load_file as tload
        W = {}
        for p in sorted(glob.glob(a.dir + "/*.sel.safetensors")):
            for k, v in tload(p).items():
                W[k] = v.float().numpy().astype(np.float16) if v.dtype in (torch.bfloat16, torch.float32, torch.float16) else None
        tj = json.load(open(a.tok))
        vmap = tj["model"]["vocab"]; vocab = [""] * (max(vmap.values()) + 1)
        for s, i in vmap.items():
            vocab[i] = s
        emb = W["embed.weight"]; head = W["head.weight"]
        routers = {int(k.split(".")[1]): v for k, v in W.items() if k.endswith("ffn.gate.weight") and v is not None}
    V = min(len(vocab), emb.shape[0], head.shape[0])
    kinds = [tok_kind(vocab[i]) for i in range(V)]
    print(a.model, "vocab", V, "emb", emb.shape, "routers", len(routers), next(iter(routers.values())).shape)
    run(routers, emb[:V], head[:V], kinds, a.out, a.top, [vocab[i] for i in range(V)])


if __name__ == "__main__":
    main()
