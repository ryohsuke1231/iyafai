"""Wikipedia (wikimedia/wikipedia 20231101, CC BY-SA 4.0) in the v4 vocabulary, as an EXTRA retrieval store for RIC
(never trained on directly): <out>/wiki_ja.u16, wiki_en.u16 (+ .m8, meta.json), same format as mix_v1_k64.
Article = "title\\n\\ntext", docs separated by <|endoftext|>.

  python3 scripts/ric_wiki_prep.py --out data/wiki_k64 --en-files 14 --workers 16
"""
import argparse
import json
import os
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from v4_long_prep import encode, EOS      # noqa: E402,F401

HF = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main"


def shard(args):
    lang, i, n, raw = args
    import pyarrow.parquet as pq
    name = f"train-{i:05d}-of-{n:05d}.parquet"
    dst = os.path.join(raw, f"{lang}_{name}")
    if not os.path.exists(dst):
        urllib.request.urlretrieve(f"{HF}/20231101.{lang}/{name}", dst + ".part")
        os.replace(dst + ".part", dst)
    tab = pq.read_table(dst, columns=["title", "text"])
    texts = [f"{t}\n\n{x}" for t, x in zip(tab.column("title").to_pylist(), tab.column("text").to_pylist()) if len(x) > 200]
    return np.concatenate([encode(texts[j:j + 64]) for j in range(0, len(texts), 64)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", default="data/raw_wiki")
    ap.add_argument("--en-files", type=int, default=14)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.raw, exist_ok=True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    meta = {}
    for lang, n, use in (("ja", 15, 15), ("en", 41, a.en_files)):
        with ProcessPoolExecutor(a.workers) as ex:
            parts = list(ex.map(shard, [(lang, i, n, a.raw) for i in range(use)]))
        arr = np.concatenate(parts)
        arr.tofile(os.path.join(a.out, f"wiki_{lang}.u16"))
        np.ones(len(arr), np.uint8).tofile(os.path.join(a.out, f"wiki_{lang}.m8"))
        meta[f"wiki_{lang}"] = {"tokens": int(len(arr)), "docs": int((arr == EOS).sum())}
        json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
        print(lang, meta[f"wiki_{lang}"], flush=True)


if __name__ == "__main__":
    main()
