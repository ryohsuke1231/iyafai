"""DeepSeek-V4.1-Flash Engram (layer 1, head 0 of orders 2/3/4) features aligned to a Qwen-token stream.
For each Qwen token i we take the DeepSeek token position j = last DS token whose bytes end at or before the end of Qwen token i,
hash the 2/3/4-grams ending at j exactly like the reference (`engram.py`, MIT), and store the raw fp8 rows + e8m0 scales:
  <out>_ds.u8 [N,3,256] and <out>_ds_s.u8 [N,3,8]  (zero rows where no DS token has ended yet)
  python scripts/v9/ds_featurize.py --data data/data/v7t_qwen --split val
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, "artifacts/v7/deepseek_ref")
import engram as en  # noqa: E402

D = "data/ds_engram"
HF = "~/hf/deepseek_v4_flash"
EOS = 248044


def qwen_byte_lens(qtok, ids_vocab):
    """byte length of every Qwen vocab id (byte-level BPE)"""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    dec = {chr(c): b for b, c in zip(bs, cs)}
    inv = {i: t for t, i in qtok.get_vocab().items()}
    out = np.zeros(ids_vocab, np.int32)
    for i in range(ids_vocab):
        t = inv.get(i)
        if t is None:
            continue
        if t in qtok.all_special_tokens or t.startswith("<|"):
            out[i] = len(t.encode()); continue
        out[i] = sum(1 for ch in t if ch in dec) if all(ch in dec for ch in t) else len(t.encode())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--wid", type=int, default=-1)
    ap.add_argument("--data", required=True); ap.add_argument("--split", default="val"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    qtok = AutoTokenizer.from_pretrained(os.path.expanduser("~/hf/Qwen3.5-0.8B"))
    dtok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(HF, "tokenizer.json"))
    tmap, cv = en.build_compressed_token_map(dtok); tmap = np.asarray(tmap, np.int64); assert cv == 99092, cv
    pad = int(tmap[2])
    mult = en.compute_hash_multipliers((1, 14), 4, cv).numpy()[0].astype(np.int64)      # layer 1
    lay = json.load(open(os.path.join(D, "layout.json"))); primes = [lay["primes_l1"][ng][0] for ng in range(3)]
    W = [np.memmap(os.path.join(D, f"ng{ng+2}_h0.w"), np.uint8, "r").reshape(-1, 256) for ng in range(3)]
    S = [np.memmap(os.path.join(D, f"ng{ng+2}_h0.scale"), np.uint8, "r").reshape(-1, 8) for ng in range(3)]
    for ng in range(3):
        assert W[ng].shape[0] == primes[ng] and S[ng].shape[0] == primes[ng], (W[ng].shape, primes[ng])
    blen = qwen_byte_lens(qtok, 248320)
    arr = np.memmap(os.path.join(a.data, f"{a.split}.u32"), np.uint32, "r")
    N = len(arr) if not a.limit else a.limit
    pw = os.path.join(a.data, f"ds_{a.split}.npy"); ps = os.path.join(a.data, f"ds_{a.split}_s.npy")
    if a.wid <= 0 and not (os.path.exists(pw) and os.path.getsize(pw) >= N * 768):
        np.lib.format.open_memmap(pw, "w+", np.uint8, (N, 3, 256)).flush(); np.lib.format.open_memmap(ps, "w+", np.uint8, (N, 3, 8)).flush()
    if a.workers > 1 and a.wid < 0:                     # launcher: spawn workers on interleaved doc chunks
        import subprocess
        procs = [subprocess.Popen([sys.executable, __file__, "--data", a.data, "--split", a.split, "--workers", str(a.workers),
                                   "--wid", str(w)] + (["--limit", str(a.limit)] if a.limit else [])) for w in range(a.workers)]
        rc = [p.wait() for p in procs]; print("done", N, "workers rc", rc, flush=True); return
    fw = np.load(pw, mmap_mode="r+"); fs = np.load(ps, mmap_mode="r+")
    ends = np.where(np.asarray(arr[:N]) == EOS)[0]
    bounds = [0] + [int(e) + 1 for e in ends] + ([N] if (len(ends) == 0 or ends[-1] + 1 < N) else [])
    nodoc = 0
    for bi in range(len(bounds) - 1):
        if a.workers > 1 and (bi // 500) % a.workers != a.wid:
            continue
        s0, s1 = bounds[bi], bounds[bi + 1]
        if a.workers > 1 and fs[s1 - 1].any() and fs[s0].any():   # resume: already written
            continue
        ids = np.asarray(arr[s0:s1]).astype(np.int64)
        body = ids[ids != EOS]
        if len(body) == 0:
            continue
        text_b = qtok.decode(body.tolist()).encode("utf-8", "surrogatepass")
        qend = np.cumsum(blen[ids] * (ids != EOS))                     # byte end of each Qwen token in this doc
        text = text_b.decode("utf-8", "replace")
        enc = dtok(text, return_offsets_mapping=True, add_special_tokens=False)
        dids = np.asarray(enc["input_ids"], np.int64)
        if len(dids) == 0:
            nodoc += 1; continue
        cb = np.concatenate([[0], np.cumsum([len(ch.encode("utf-8")) for ch in text])])   # char -> byte offset
        dend = cb[np.asarray([e for _, e in enc["offset_mapping"]])]
        comp = tmap[dids]; T = len(comp)
        toks = [np.where(np.arange(T) - s >= 0, comp[np.clip(np.arange(T) - s, 0, None)], pad) for s in range(4)]
        prod = [toks[s] * mult[s] for s in range(4)]
        roll = prod[0]; rows = []
        for i in range(1, 4):
            roll = roll ^ prod[i]; rows.append(roll % primes[i - 1])
        rows = np.stack(rows, 1)                                       # [T,3] local row in head-0 file
        j = np.searchsorted(dend, qend, side="right") - 1             # last DS token ending <= Qwen end
        ok = j >= 0
        for ng in range(3):
            rr = rows[np.clip(j, 0, None), ng]
            order = np.argsort(rr)
            w = np.empty((len(rr), 256), np.uint8); sc = np.empty((len(rr), 8), np.uint8)
            w[order] = W[ng][rr[order]]; sc[order] = S[ng][rr[order]]
            w[~ok] = 0; sc[~ok] = 0
            fw[s0:s1, ng] = w; fs[s0:s1, ng] = sc
        if bi % 200 == 0:
            print(f"doc {bi}/{len(bounds)-1} tok {s1}/{N}", flush=True)
    fw.flush(); fs.flush(); print("done" if a.wid < 0 else f"worker {a.wid} finished", N, "docs without DS tokens", nodoc, flush=True)


if __name__ == "__main__":
    main()
