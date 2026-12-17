"""Long documents for long-context training (owner request 2, 2026-12-16): books in English (PG19, Apache-2.0 mirror
emozilla/pg19, public-domain texts) and Japanese (Aozora Bunko, globis-university/aozorabunko-clean, CC BY 4.0).
Writes <out>/<name>.u16 / .m8 (v4 vocabulary, docs separated by <|endoftext|>, mask 1) and <out>/meta.json, the same
format as mix_v1_k64; data.Mix loads <data>/long/ as long-document-only sources.

  python3 scripts/v4_long_prep.py --out data/mix_v1_k64/long --pg19-shards 8 --workers 16
"""
import argparse
import gzip
import io
import json
import os
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
HF = "https://huggingface.co/datasets"
EOS = 65514
_V = None


def _v():
    global _V
    if _V is None:
        from iyafai.v4.data import V64
        _V = V64()
    return _V


def encode(texts):
    """Qwen tokenizer (batched, Rust threads) -> v4 compact ids, vectorised split mapping. Returns uint16 array."""
    v = _v()
    out = []
    for e in v.tok.encode_batch(texts, add_special_tokens=False):
        t = np.asarray(e.ids, np.int64)
        ln = v.lens[t]
        st = np.repeat(v.offs[t] - np.concatenate([[0], np.cumsum(ln)[:-1]]), ln) + np.arange(ln.sum())
        out.append(v.flat[st].astype(np.uint16))
        out.append(np.array([EOS], np.uint16))
    return np.concatenate(out) if out else np.zeros(0, np.uint16)


def fetch(url, dst):
    if not os.path.exists(dst):
        urllib.request.urlretrieve(url, dst + ".part")
        os.replace(dst + ".part", dst)
    return dst


def pg19_shard(args):
    i, n, raw, min_chars = args
    import pyarrow.parquet as pq
    files = json.load(open(os.path.join(raw, "pg19_files.json")))
    p = fetch(f"{HF}/emozilla/pg19/resolve/main/{files[i]}", os.path.join(raw, os.path.basename(files[i])))
    tab = pq.read_table(p, columns=["text"])
    texts = [t for t in tab.column("text").to_pylist() if len(t) >= min_chars]
    parts = [encode(texts[j:j + 16]) for j in range(0, len(texts), 16)]
    return np.concatenate(parts)


def aozora_part(args):
    texts, = args
    return encode(texts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", default="data/raw_long")
    ap.add_argument("--pg19-shards", type=int, default=8)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--min-chars", type=int, default=20000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.raw, exist_ok=True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    meta = json.load(open(os.path.join(a.out, "meta.json"))) if os.path.exists(os.path.join(a.out, "meta.json")) else {}

    def write(name, arr):
        arr.tofile(os.path.join(a.out, f"{name}.u16"))
        np.ones(len(arr), np.uint8).tofile(os.path.join(a.out, f"{name}.m8"))
        meta[name] = {"tokens": int(len(arr)), "docs": int((arr == EOS).sum())}
        json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
        print(name, meta[name], flush=True)

    if "aozora" not in meta:
        p = fetch(f"{HF}/globis-university/aozorabunko-clean/resolve/main/aozorabunko-dedupe-clean.jsonl.gz",
                  os.path.join(a.raw, "aozora.jsonl.gz"))
        texts = []
        with gzip.open(p, "rt") as f:
            for line in f:
                t = json.loads(line).get("text", "")
                if len(t) >= a.min_chars // 4:            # Japanese: ~1 token per 1-2 chars
                    texts.append(t)
        print("aozora docs", len(texts), flush=True)
        with ProcessPoolExecutor(a.workers) as ex:
            parts = list(ex.map(aozora_part, [(texts[j:j + 64],) for j in range(0, len(texts), 64)]))
        write("aozora", np.concatenate(parts))
    if "pg19" not in meta:
        tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/emozilla/pg19/tree/main/data"))
        files = sorted(x["path"] for x in tree if x["path"].split("/")[-1].startswith("train-"))
        json.dump(files, open(os.path.join(a.raw, "pg19_files.json"), "w"))
        n = min(a.pg19_shards, len(files))
        with ProcessPoolExecutor(min(a.workers, n)) as ex:
            parts = list(ex.map(pg19_shard, [(i, n, a.raw, a.min_chars) for i in range(n)]))
        write("pg19", np.concatenate(parts))


if __name__ == "__main__":
    main()
