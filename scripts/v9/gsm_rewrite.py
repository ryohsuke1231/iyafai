"""Surface rewrites of GSM8K train problems by an open-weight teacher we run ourselves (Qwen3.5-4B-Base, few-shot):
new story, names and objects, SAME numbers and SAME arithmetic. The original annotated solution is kept; a rewrite is accepted
only if it holds exactly the same multiset of numbers and x_gsm_wb.parse_example still parses it with the original solution.
Purpose: the workbench overfits 5.5k question->plan pairs (test 13% / train 90%, number swaps did not help) -> many surfaces
per plan force it to read the quantities instead of recognising the text.
  python scripts/v9/gsm_rewrite.py --body ~/hf/Qwen3.5-4B-Base --per 4 --out runs/v9/gsm_rewrites.jsonl
"""
import argparse
import json
import os
import random
import sys
from collections import Counter

import torch

sys.path.insert(0, os.path.dirname(__file__))
import x_gsm_wb as G  # noqa: E402

SHOTS = [
    ("Tom has 3 boxes with 12 pencils in each box. He gives 5 pencils to his sister. How many pencils does he have left?",
     "A baker fills 3 trays with 12 muffins on each tray. She sells 5 muffins before noon. How many muffins are left on the trays?"),
    ("A train travels 60 miles per hour for 4 hours. How far does it travel?",
     "Maria cycles at 60 kilometers per hour on an electric bike for 4 hours. What distance does she cover?"),
    ("Lisa earns $15 an hour. She works 8 hours on Monday and half as many hours on Tuesday. How much does she earn in total?",
     "A gardener is paid $15 for every hour of work. He works 8 hours on Saturday and half as many hours on Sunday. What is his total pay?"),
]


def nums(q):
    return Counter(round(G.fnum(m.group()), 6) for m in G.NUM_RE.finditer(q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--per", type=int, default=4); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(a.body); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    q4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
    m = AutoModelForCausalLM.from_pretrained(a.body, quantization_config=q4, device_map={"": "cuda"}).eval()
    raw = json.load(open("artifacts/latent/gsm8k_train.json"))
    items = [x for x in raw if G.parse_example(x) is not None]
    rng = random.Random(a.seed); rng.shuffle(items)
    if a.limit:
        items = items[:a.limit]
    head = "Rewrite each math word problem with a completely different story, names and objects. Keep every number and the " \
           "arithmetic exactly the same.\n\n" + "".join(f"Original: {o}\nRewrite: {r}\n\n" for o, r in SHOTS)
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            done.add(json.loads(l)["src"])
    f = open(a.out, "a"); acc = tot = 0
    jobs = [(x, k) for x in items for k in range(a.per) if f"{x['question'][:80]}|{k}" not in done]
    for i in range(0, len(jobs), a.batch):
        bj = jobs[i:i + a.batch]
        enc = tok([head + f"Original: {x['question']}\nRewrite:" for x, _ in bj], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = m.generate(**enc, max_new_tokens=160, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tok.pad_token_id)
        for (x, k), o in zip(bj, out):
            txt = tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).split("\n")[0].strip()
            tot += 1
            ok = bool(txt) and txt != x["question"] and nums(txt) == nums(x["question"]) and \
                G.parse_example({"question": txt, "answer": x["answer"]}) is not None
            rec = {"src": f"{x['question'][:80]}|{k}", "ok": ok}
            if ok:
                acc += 1; rec.update(question=txt, answer=x["answer"])
            f.write(json.dumps(rec) + "\n")
        f.flush()
        print(f"{i + len(bj)}/{len(jobs)} accepted {acc}/{tot}", flush=True)


if __name__ == "__main__":
    main()
