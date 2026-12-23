"""Tier-0 teacher-output corpus (other teams' runs of big models, CC-BY): jsonl/parquet chats -> Qwen-token u32 stream in the
chat template, documents separated by <|endoftext|>. Also writes a parallel u8 mask: 1 on assistant tokens (loss targets),
2 on the first token of each reasoning step ("**ステップN", "Step N", blank-line paragraph starts) for latent-step supervision later.
Attribution: NVIDIA Nemotron-SFT-Multilingual-v2 (CC-BY-4.0/CC-BY-SA-4.0), Nemotron-Post-Training-Dataset-v1 (CC-BY-4.0).

  python scripts/v9/make_t0.py --out data/data/t0_tok --src data/data/t0
"""
import argparse
import glob
import json
import os
import re

import numpy as np

STEP = re.compile(r"(?m)^(\*\*ステップ\s*\d+|\*\*Step\s*\d+|Step\s*\d+[:.]|ステップ\s*\d+)")


def chats(path, limit):
    n = 0
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    j = json.loads(line); yield j.get("messages") or j.get("conversations")
                except Exception:
                    continue
                n += 1
                if limit and n >= limit:
                    return
    else:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            for row in pf.read_row_group(rg, columns=["messages"]).to_pylist():
                m = row["messages"]
                yield json.loads(m) if isinstance(m, str) else m
                n += 1
                if limit and n >= limit:
                    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/data/t0"); ap.add_argument("--out", required=True)
    ap.add_argument("--tok", default=os.path.expanduser("~/hf/Qwen3.5-0.8B")); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=6000, help="skip conversations longer than this")
    ap.add_argument("--globs", default="ml2_*.jsonl,v1_*.parquet")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    os.makedirs(a.out, exist_ok=True)
    EOS = 248044
    stats = {}
    paths = sorted(p for g in a.globs.split(",") for p in glob.glob(os.path.join(a.src, g)))
    for path in paths:
        name = os.path.basename(path).split(".")[0]
        ft = open(os.path.join(a.out, name + ".u32"), "wb"); fm = open(os.path.join(a.out, name + ".mask.u8"), "wb")
        ndoc = ntok = nskip = 0
        for msgs in chats(path, a.limit):
            ids, mask = [], []
            for m in msgs:
                role = m.get("role"); content = m.get("content") or ""
                if not isinstance(content, str):
                    content = json.dumps(content, ensure_ascii=False)
                if role not in ("user", "assistant", "system"):
                    continue
                head = tok.encode(f"<|im_start|>{role}\n")
                ids += head; mask += [0] * len(head)
                if role == "assistant":
                    enc = tok(content, return_offsets_mapping=True, add_special_tokens=False)
                    starts = {mt.start() for mt in STEP.finditer(content)}
                    mk = []
                    for (s, e) in enc["offset_mapping"]:
                        mk.append(2 if any(s <= st < max(e, s + 1) for st in starts) else 1)
                    ids += enc["input_ids"]; mask += mk
                    tail = tok.encode("<|im_end|>\n"); ids += tail; mask += [1] + [0] * (len(tail) - 1)
                else:
                    t = tok.encode(content + "<|im_end|>\n"); ids += t; mask += [0] * len(t)
            if len(ids) > a.max_tokens or not any(mask):
                nskip += 1; continue
            ids.append(EOS); mask.append(0)
            ft.write(np.array(ids, np.uint32).tobytes()); fm.write(np.array(mask, np.uint8).tobytes())
            ndoc += 1; ntok += len(ids)
            if ndoc % 20000 == 0:
                print(name, ndoc, ntok, flush=True)
        ft.close(); fm.close(); stats[name] = {"docs": ndoc, "tokens": ntok, "skipped": nskip}
        print(name, stats[name], flush=True)
        json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
