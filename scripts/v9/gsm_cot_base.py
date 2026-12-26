"""Baseline for X-GSM-WB: the frozen body itself solving GSM8K with written chain-of-thought (4-shot, greedy).
Reports accuracy on all test problems and on the subset X-GSM-WB can parse (same 968).
  python scripts/v9/gsm_cot_base.py --body ~/hf/Qwen3.5-0.8B --out runs/v9/gsm_cot_08b.json
"""
import argparse
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import x_gsm_wb as G  # noqa: E402


def extract(text):
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text.split("Question:")[0])
    return G.fnum(m[-1]) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--load4bit", action="store_true"); ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--max-new", type=int, default=256)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.body); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if a.load4bit:
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
        m = AutoModelForCausalLM.from_pretrained(a.body, quantization_config=q, device_map={"": "cuda"}).eval()
    else:
        m = AutoModelForCausalLM.from_pretrained(a.body, dtype=torch.bfloat16).cuda().eval()
    train = json.load(open("artifacts/latent/gsm8k_train.json")); test = json.load(open("artifacts/latent/gsm8k_test.json"))
    shots = "".join(f"Question: {x['question']}\nAnswer: {re.sub(r'<<[^>]*>>', '', x['answer']).replace('####', 'The answer is')}\n\n"
                    for x in train[:4])
    test = test[:a.n] if a.n else test
    parsed = {x["question"] for x in test if G.parse_example(x) is not None}
    ok = okp = np_ = 0
    for i in range(0, len(test), a.batch):
        xs = test[i:i + a.batch]
        enc = tok([shots + f"Question: {x['question']}\nAnswer:" for x in xs], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = m.generate(**enc, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for x, o in zip(xs, out):
            txt = tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            gold = G.fnum(x["answer"].split("####")[-1].strip().split()[0])
            p = extract(txt); g = p is not None and G.same(p, gold)
            ok += g
            if x["question"] in parsed:
                okp += g; np_ += 1
        print(i + len(xs), round(ok / (i + len(xs)), 4), flush=True)
    r = {"body": a.body, "all_acc": round(ok / len(test), 4), "parsed_acc": round(okp / max(np_, 1), 4), "n": len(test), "n_parsed": np_}
    print(json.dumps(r)); json.dump(r, open(a.out, "w"))


if __name__ == "__main__":
    main()
