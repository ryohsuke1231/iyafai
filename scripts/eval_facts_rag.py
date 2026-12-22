"""Open-book fact QA: retrieve top passages with TF-IDF over tokenised corpus chunks, put them in the prompt,
and evaluate the v4 Core's ability to answer from the provided context (before/after passage-QA skill training).

  V4_DATA=data/data/mix_v1_k64 PYTHONPATH=src python scripts/eval_facts_rag.py \
      --ckpt artifacts/v7/embkd_cont75b_ckpt.pt --out artifacts/v7/eval_facts_rag_cont75b.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from iyafai.v4.core import Core, CoreConfig  # noqa: E402
from iyafai.v4.data import V64  # noqa: E402
from eval_skills import gen, EVAL_DIR  # noqa: E402


def build_index(voc, sizes, root):
    from sklearn.feature_extraction.text import TfidfVectorizer
    docs = []
    for src, n_tok in sizes:
        p = os.path.join(root, src + ".u16")
        if not os.path.exists(p):
            continue
        t = np.memmap(p, np.uint16, "r")[:n_tok]
        for i in range(0, len(t), 200):
            txt = voc.dec(t[i:i + 200])
            txt = re.sub(r"\s+", " ", txt).strip()
            if len(txt) > 80:
                docs.append(txt)
    vec = TfidfVectorizer(analyzer=lambda s: voc.enc(s), token_pattern=None, max_features=200000, sublinear_tf=True)
    X = vec.fit_transform(docs)
    return docs, vec, X


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-n", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--corpus", default="ja_wikiqa:2000000,smoltalk:1500000,openscience:1500000,fineweb_edu:1500000")
    ap.add_argument("--temperature", type=float, default=0.0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfgd = s["cfg"]
    if isinstance(cfgd.get("r_train"), list):
        cfgd["r_train"] = tuple(cfgd["r_train"])
    core = Core(CoreConfig(**cfgd)); core.load_state_dict(s["core"], strict=False); core.eval()
    voc = V64(os.environ.get("V4_DATA", "data/data/mix_v1_k64"))
    r = cfgd.get("r_eval", 1)
    sizes = [(x.split(":")[0], int(x.split(":")[1])) for x in a.corpus.split(",")]
    t0 = time.time()
    docs, vec, X = build_index(voc, sizes, os.environ.get("V4_DATA", "data/data/mix_v1_k64"))
    print("index docs", len(docs), "in", round(time.time() - t0, 1), "s", flush=True)
    items = json.load(open(os.path.join(EVAL_DIR, "facts_eval.json")))
    Q = vec.transform([it["q"] for it in items])
    S = (Q @ X.T).toarray()
    top = S.argsort(1)[:, ::-1][:, :a.top_n]
    rows = []
    recall = 0
    for i, it in enumerate(items):
        passages = [docs[j] for j in top[i]]
        # limit context length
        passages = [p[:1200] for p in passages]
        if it["ja"]:
            user = "次の資料を読んでください。「" + "」「".join(passages) + "」\n" + it["q"]
        else:
            user = 'Read this passage: "' + " ".join(passages) + '"\n' + it["q"]
        ans = [x.lower() for x in it["ans"]]
        hit = any(any(x in p.lower() for x in ans) for p in passages)
        recall += int(hit)
        prompt = voc.chat(user)
        out = gen(core, voc, prompt, a.max_new, a.temperature, 40, 0.9, 1.0, r)
        ok = any(x in out.lower() for x in ans)
        rows.append({"ja": it["ja"], "q": it["q"], "ans": it["ans"], "retrieval_hit": hit,
                     "out": out, "ok": ok, "n_prompt_tokens": len(prompt)})
        print(f"[{i+1}/{len(items)}] hit={hit} ok={ok} | {it['q'][:30]} -> {out[:80]!r}", flush=True)
    res = {"ckpt": a.ckpt, "top_n": a.top_n, "retrieval_recall": round(recall / len(items), 3),
           "acc": round(sum(x["ok"] for x in rows) / len(items), 3),
           "acc_given_hit": round(sum(x["ok"] for x in rows if x["retrieval_hit"]) / max(1, sum(x["retrieval_hit"] for x in rows)), 3),
           "rows": rows, "sec": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print({k: v for k, v in res.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    main()
