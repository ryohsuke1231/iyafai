"""Fetch a selected slice of large open reasoning datasets into jsonl (parquet shards via huggingface_hub + pyarrow;
no `datasets` dependency). Shards are downloaded one at a time, filtered, then deleted, so disk use stays small.

Licences checked (DATA_SOURCES_V10): OpenMathReasoning CC-BY-4.0, OpenThoughts3 Apache-2.0. Their solutions come from
open-weight models (DeepSeek-R1 / QwQ), which allow distillation. OpenCodeReasoning-2 dropped: its rows carry no question text.
Selection: OMR cot rows with an extracted answer and a known pass rate; drop traces longer than --max-chars; cap per dataset.
Rows: {"src", "problem", "solution"}. Resumable (finished shards are listed in <out>/<name>.shards).

  python scripts/v9/fetch_reason.py --out ~/data/reason_v1 --per 150000
"""
import argparse, json, os
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--per", type=int, default=150000)
ap.add_argument("--max-chars", type=int, default=12000)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
tmp = os.path.join(a.out, "_tmp"); os.makedirs(tmp, exist_ok=True)


def omr_rows(t):
    d = t.to_pydict()
    for pt, pr, p, s in zip(d["problem_type"], d["pass_rate_72b_tir"], d["problem"], d["generated_solution"]):
        if pt == "has_answer_extracted" and pr not in (None, "n/a"):
            yield p, s


def ot3_rows(t):
    for conv in t.column("conversations").to_pylist():
        if conv and len(conv) >= 2:
            yield conv[0]["value"], conv[1]["value"]


SPECS = [("omr", "nvidia/OpenMathReasoning", "data/cot-", ["problem_type", "pass_rate_72b_tir", "problem", "generated_solution"], omr_rows),
         ("ot3", "open-thoughts/OpenThoughts3-1.2M", "data/train-", ["conversations"], ot3_rows)]

for name, repo, prefix, cols, rows in SPECS:
    path = os.path.join(a.out, name + ".jsonl"); sp = os.path.join(a.out, name + ".shards")
    n = sum(1 for _ in open(path)) if os.path.exists(path) else 0
    done = set(open(sp).read().split()) if os.path.exists(sp) else set()
    shards = sorted(f for f in list_repo_files(repo, repo_type="dataset") if f.startswith(prefix) and f.endswith(".parquet"))
    out = open(path, "a")
    for sh in shards:
        if n >= a.per:
            break
        if sh in done:
            continue
        lp = hf_hub_download(repo, sh, repo_type="dataset", local_dir=tmp)
        t = pq.read_table(lp, columns=cols)
        for p, s in rows(t):
            if p and s and len(s) <= a.max_chars:
                out.write(json.dumps({"src": name, "problem": p, "solution": s}, ensure_ascii=False) + "\n"); n += 1
                if n >= a.per:
                    break
        out.flush(); os.remove(lp)
        open(sp, "a").write(sh + "\n")
        print(name, sh, n, flush=True)
    print(name, "final", n, flush=True)
