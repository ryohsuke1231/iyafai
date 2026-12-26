"""Select first-turn user prompts from LMSYS-Chat-1M for E2 (answers by our own open teacher, run on K6 only).

The data stays on K6 (license agreement accepted 2026-12-24). Only the user's first turn is kept; the original
assistant replies (from closed models) are dropped: they must not be training data.
Filters: language ja/en, not flagged by the dataset's OpenAI moderation fields, not redacted, length 15..1500 chars,
exact-duplicate removal (normalised), and a cap on near-template prompts (same first 40 chars).

  .venv/bin/python scripts/v9/lmsys_select.py --out data/data/lmsys_prompts.jsonl
"""
import argparse, glob, json, re, collections
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/data/lmsys_chat_1m/data")
ap.add_argument("--out", required=True)
ap.add_argument("--max-ja", type=int, default=20000); ap.add_argument("--max-en", type=int, default=40000)
a = ap.parse_args()

seen, prefix = set(), collections.Counter()
cnt = collections.Counter(); out = open(a.out, "w")
for f in sorted(glob.glob(a.src + "/*.parquet")):
    t = pq.read_table(f, columns=["conversation", "language", "openai_moderation", "redacted"])
    for conv, lang, mod, red in zip(*[t.column(c).to_pylist() for c in t.column_names]):
        lk = {"Japanese": "ja", "English": "en"}.get(lang)
        if lk is None or red:
            continue
        if cnt[lk] >= (a.max_ja if lk == "ja" else a.max_en):
            continue
        if any(m.get("flagged") for m in (mod or [])):
            continue
        if not conv or conv[0].get("role") != "user":
            continue
        q = conv[0]["content"].strip()
        if not 15 <= len(q) <= 1500:
            continue
        key = re.sub(r"\s+", " ", q.lower())
        if key in seen or prefix[key[:40]] >= 3:
            continue
        seen.add(key); prefix[key[:40]] += 1; cnt[lk] += 1
        out.write(json.dumps({"lang": lk, "prompt": q}, ensure_ascii=False) + "\n")
print(dict(cnt))
