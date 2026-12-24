"""Compare two weight-only knowledge maps (knowledge_map.py outputs) in a shared meaning space (ABSORB_NO_RUN §2.1).

Each expert = its top tokens (router row read through the output head, late layers). Tokens are decoded from byte-level BPE
and embedded with multilingual-e5-small; an expert vector = mean of its top-token vectors. For every expert of model B we find
the most similar expert of model A (any late layer). B experts with no close A counterpart = candidate knowledge A lacks.

  python scripts/v9/compare_kmaps.py artifacts/v9/kmap_qwen4.json artifacts/v9/kmap_ds.json --out artifacts/v9/kmap_compare.json
"""
import argparse
import json

import numpy as np


def b2u():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


U2B = b2u()


def decode(t):
    try:
        return bytes(U2B[ch] for ch in t).decode("utf-8", "replace").strip()
    except KeyError:
        return t.replace("▁", " ").strip()


def experts(path, late_frac=0.5, k=12):
    d = json.load(open(path))["per_layer"]
    nl = max(int(l) for l in d) + 1
    out = []
    for l, exps in d.items():
        if int(l) < nl * late_frac:
            continue
        for e, x in enumerate(exps):
            toks = [decode(t) for t in x[2][:k]]
            toks = [t for t in toks if t and "\ufffd" not in t]
            if len(toks) >= 4:
                out.append((int(l), e, toks))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoModel, AutoTokenizer
    import torch
    name = "intfloat/multilingual-e5-small"
    tok = AutoTokenizer.from_pretrained(name); m = AutoModel.from_pretrained(name).eval()

    def emb(words):
        vs = []
        for i in range(0, len(words), 512):
            enc = tok(["query: " + w for w in words[i:i + 512]], padding=True, truncation=True, max_length=16, return_tensors="pt")
            with torch.no_grad():
                h = m(**enc).last_hidden_state
            mask = enc["attention_mask"][..., None]
            v = (h * mask).sum(1) / mask.sum(1)
            vs.append(torch.nn.functional.normalize(v, dim=-1).numpy())
        return np.concatenate(vs)

    EA, EB = experts(a.a), experts(a.b)
    vocab = sorted({t for _, _, ts in EA + EB for t in ts})
    print("experts", len(EA), len(EB), "unique tokens", len(vocab), flush=True)
    V = emb(vocab); vi = {w: i for i, w in enumerate(vocab)}

    def ev(E):
        X = np.stack([V[[vi[t] for t in ts]].mean(0) for _, _, ts in E])
        return X / np.linalg.norm(X, axis=1, keepdims=True)

    XA, XB = ev(EA), ev(EB)
    S = XB @ XA.T
    best = S.max(1); arg = S.argmax(1)
    selfA = XA @ XA.T; np.fill_diagonal(selfA, -1); ref = selfA.max(1)
    print(f"B->A best-match cosine: mean {best.mean():.3f}, p10 {np.percentile(best, 10):.3f}; A->A (other expert) mean {ref.mean():.3f}")
    order = np.argsort(best)
    res = {"b_to_a_mean": float(best.mean()), "a_self_mean": float(ref.mean()), "least_covered": []}
    print("\nB experts least covered by A (candidate missing knowledge):")
    for i in order[:40]:
        l, e, ts = EB[i]; la, ea, tsa = EA[arg[i]]
        print(f"  B L{l} e{e} cos {best[i]:.3f}: {' | '.join(ts[:8])}   <- A L{la} e{ea}: {' | '.join(tsa[:5])}")
        res["least_covered"].append({"l": l, "e": e, "cos": float(best[i]), "toks": ts, "a_toks": tsa})
    print("\nB experts best covered:")
    for i in order[-8:]:
        l, e, ts = EB[i]; la, ea, tsa = EA[arg[i]]
        print(f"  B L{l} e{e} cos {best[i]:.3f}: {' | '.join(ts[:8])}   <- A L{la} e{ea}: {' | '.join(tsa[:5])}")
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
