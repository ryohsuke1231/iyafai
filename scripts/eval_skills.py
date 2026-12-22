"""Evaluate skill benchmarks on a v4 Core checkpoint: multi-turn dialogue consistency, arithmetic, world facts.
Runs greedy/sampled generation from chat prompts and reports per-category scores.

  V4_DATA=data/data/mix_v1_k64 PYTHONPATH=src python scripts/eval_skills.py \
      --ckpt artifacts/v7/embkd_cont75b_ckpt.pt --out artifacts/v7/eval_skills_cont75b.json --max-per-cat 8
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from iyafai.v4.core import Core, CoreConfig  # noqa: E402
from iyafai.v4.data import V64  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(HERE, "..", "artifacts", "v7", "eval_skills")


def enc_messages(voc, msgs):
    ids = []
    for m in msgs:
        ids += voc.enc(f"<|im_start|>{m['role']}\n")
        ids += voc.enc(m["content"] + "<|im_end|>\n")
    ids += voc.enc("<|im_start|>assistant\n")
    return ids


def sample_next(lg, temp, topk, topp, rep_pen, seen):
    lg = lg.clone()
    if rep_pen and rep_pen > 1.0 and seen:
        ids = torch.tensor(sorted(set(seen)), dtype=torch.long, device=lg.device)
        vals = lg[0, ids]
        lg[0, ids] = torch.where(vals > 0, vals / rep_pen, vals * rep_pen)
    if temp <= 0:
        return lg.argmax(-1)
    lg = lg / temp
    if topk > 0:
        v, i = lg.topk(min(topk, lg.shape[-1]))
        p = torch.softmax(v, -1)
        return i.gather(-1, torch.multinomial(p, 1)).squeeze(-1)
    return torch.multinomial(torch.softmax(lg, -1), 1).squeeze(-1)


@torch.no_grad()
def pick_with_knn(lg, hq, knn, temp, topk, rep_pen, seen, V):
    lg2 = lg.clone()
    if rep_pen and rep_pen > 1.0 and seen:
        ids = torch.tensor(sorted(set(seen)), dtype=torch.long, device=lg.device)
        vals = lg2[0, ids]
        lg2[0, ids] = torch.where(vals > 0, vals / rep_pen, vals * rep_pen)
    if temp > 0:
        pm = torch.softmax(lg2 / temp, -1)[0]
    else:
        pm = torch.softmax(lg2, -1)[0]
    keys, kvals, lam, ktemp, K = knn
    sim = torch.nn.functional.normalize(hq.float(), dim=-1) @ keys.t()      # [1,N]
    top, idx = torch.topk(sim, min(K, keys.shape[0]), dim=-1)
    w = torch.softmax(top / ktemp, -1)[0]
    knn_p = torch.zeros(V, dtype=torch.float32)
    knn_p.scatter_add_(0, kvals[idx][0], w)
    p = (1 - lam) * pm.cpu() + lam * knn_p
    if temp <= 0:
        return p.argmax().view(1)
    p = p.clamp_min(1e-12)
    if topk > 0:
        v, i = torch.topk(p, min(topk, p.shape[0]))
        nxt = i[torch.multinomial(v / v.sum(), 1)]
    else:
        nxt = torch.multinomial(p, 1)
    return nxt


@torch.no_grad()
def gen(core, voc, prompt, max_new, temp, topk, topp, rep_pen, r, knn=None):
    ids = prompt
    out = list(ids)
    x = torch.tensor([ids], dtype=torch.long)
    h, st = core.hidden(x, r=r, return_state=True)
    hq = h[:, -1]
    lg = core.logits(hq).float()
    V = lg.shape[-1]
    for _ in range(max_new):
        if knn is None:
            nxt = sample_next(lg, temp, topk, topp, rep_pen, out)
        else:
            nxt = pick_with_knn(lg, hq, knn, temp, topk, rep_pen, out, V).to(lg.device)
        tid = int(nxt.item())
        if tid in (0, 65514, 65516):
            break
        out.append(tid)
        h, st = core.hidden(nxt[:, None], state=st, r=r, return_state=True)
        hq = h[:, -1]
        lg = core.logits(hq).float()
    return voc.dec(out[len(ids):])


def norm(s):
    return s.lower().replace(" ", "").replace("　", "")


def score_dialog(item, out):
    o = norm(out)
    cat = item["cat"]
    exp = [norm(x) for x in item.get("expect_any", [])]
    forbid = [norm(x) for x in item.get("forbid", [])]
    if cat == "list":
        if item.get("negative"):
            cues = ["いいえ", "入っていません", "含まれていません", "含みません", "含まない", "入っていない",
                    "no", "noton", "isnot", "isn't", "notin", "doesn't", "notincluded", "notinclude"]
            ok = any(c in o for c in cues)
        else:
            item_tok = exp[0] if exp else ""
            cues = ["はい", "入って", "含ま", "yes", "onyourlist", "isnot", "is on", "ison", "included", "inyourlist", "in your list"]
            ok = (item_tok in o) and any(c in o for c in cues)
            if not ok and item_tok in o:
                # tolerate a bare item answer like "お米です" only if no negation
                ok = not any(c in o for c in ["いいえ", "入っていません", "not on", "is not", "no,"])
    elif cat == "unknown":
        ok = any(x in o for x in exp)
    else:
        ok = all(x in o for x in exp) if exp else False
        if any(x in o for x in forbid):
            ok = False
    return bool(ok)


def extract_math_answer(txt):
    t = txt.replace(",", "")
    # prefer the content after the last '答え' / 'Answer'
    m = list(re.finditer(r"(?:答え|Answer)\s*[:：]?\s*([\-]?\d+)", t))
    if m:
        return m[-1].group(1)
    nums = re.findall(r"-?\d+", t)
    return nums[-1] if nums else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", choices=["", "dialog", "math", "facts"])
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-per-cat", type=int, default=8, help="max probes per (category, language)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--r", type=int, default=None)
    ap.add_argument("--knn-store", default=None, help="dir with keys.npy/vals.npy from scripts/build_knn_store.py")
    ap.add_argument("--knn-lam", type=float, default=0.1)
    ap.add_argument("--knn-temp", type=float, default=0.1)
    ap.add_argument("--knn-k", type=int, default=32)
    ap.add_argument("--dialog-file", default=None, help="override dialog eval JSON (default dialog_eval.json)")
    ap.add_argument("--math-file", default=None, help="override math eval JSON (default math_eval.json)")
    ap.add_argument("--facts-file", default=None, help="override facts eval JSON (default facts_eval.json)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfgd = s["cfg"]
    if isinstance(cfgd.get("r_train"), list):
        cfgd["r_train"] = tuple(cfgd["r_train"])
    core = Core(CoreConfig(**cfgd))
    core.load_state_dict({k: v for k, v in s["core"].items()}, strict=False)
    core.eval()
    voc = V64(os.environ.get("V4_DATA", "data/data/mix_v1_k64"))
    r = a.r if a.r is not None else cfgd.get("r_eval", 1)
    res = {"ckpt": a.ckpt, "decode": {"temperature": a.temperature, "top_k": a.top_k, "top_p": a.top_p,
                                      "repetition_penalty": a.repetition_penalty}, "r": r}
    knn = None
    if a.knn_store:
        import numpy as np
        keys = torch.from_numpy(np.load(os.path.join(a.knn_store, "keys.npy")).astype("float32"))
        kvals = torch.from_numpy(np.load(os.path.join(a.knn_store, "vals.npy")).astype("int64"))
        knn = (keys, kvals, a.knn_lam, a.knn_temp, a.knn_k)
        res["knn"] = {"store": a.knn_store, "N": int(len(keys)), "lam": a.knn_lam, "temp": a.knn_temp, "k": a.knn_k}
        print("knn store", a.knn_store, len(keys), flush=True)
    t0 = time.time()

    if a.only in ("", "dialog"):
        items = json.load(open(a.dialog_file or os.path.join(EVAL_DIR, "dialog_eval.json")))
        # balance: up to max_per_cat per (cat, language), deterministic order
        seen = {}
        sel = []
        for it in items:
            key = (it["cat"], it["ja"])
            if seen.get(key, 0) >= a.max_per_cat:
                continue
            seen[key] = seen.get(key, 0) + 1
            sel.append(it)
        if a.limit:
            sel = sel[:a.limit]
        rows = []
        for it in sel:
            prompt = enc_messages(voc, it["messages"])
            out = gen(core, voc, prompt, a.max_new, a.temperature, a.top_k, a.top_p, a.repetition_penalty, r, knn)
            ok = score_dialog(it, out)
            rows.append({"id": it["id"], "cat": it["cat"], "ja": it["ja"], "user": it["user"],
                         "gold": it["gold_assistant"], "out": out, "ok": ok,
                         "expect": it.get("expect_any"), "forbid": it.get("forbid")})
            print(f"[{len(rows)}/{len(sel)}] {it['cat']} ja={it['ja']} ok={ok} | {it['user'][:40]} -> {out[:80]!r}", flush=True)
        cats = {}
        for row in rows:
            c = row["cat"] + (":ja" if row["ja"] else ":en")
            cats.setdefault(c, [0, 0])
            cats[c][0] += int(row["ok"]); cats[c][1] += 1
        res["dialog"] = {"n": len(rows), "acc": round(sum(r["ok"] for r in rows) / max(1, len(rows)), 3),
                         "by_cat": {k: round(v[0] / v[1], 3) for k, v in sorted(cats.items())},
                         "rows": rows}
        print("DIALOG", res["dialog"]["acc"], res["dialog"]["by_cat"], flush=True)

    if a.only in ("", "math"):
        items = json.load(open(a.math_file or os.path.join(EVAL_DIR, "math_eval.json")))
        if a.limit:
            items = items[:a.limit]
        rows = []
        for it in items:
            prompt = voc.chat(it["user"])
            out = gen(core, voc, prompt, max(a.max_new, 96), a.temperature, a.top_k, a.top_p, a.repetition_penalty, r, knn)
            pred = extract_math_answer(out)
            ok = pred == str(it["answer"])
            rows.append({"id": it["id"], "kind": it["kind"], "ja": it["ja"], "user": it["user"],
                         "answer": it["answer"], "out": out, "pred": pred, "ok": ok})
            print(f"[M {len(rows)}/{len(items)}] {it['kind']} ok={ok} pred={pred} ans={it['answer']} | {out[:90]!r}", flush=True)
        kinds = {}
        for row in rows:
            kinds.setdefault(row["kind"], [0, 0])
            kinds[row["kind"]][0] += int(row["ok"]); kinds[row["kind"]][1] += 1
        res["math"] = {"n": len(rows), "acc": round(sum(r["ok"] for r in rows) / max(1, len(rows)), 3),
                       "by_kind": {k: round(v[0] / v[1], 3) for k, v in sorted(kinds.items())}, "rows": rows}
        print("MATH", res["math"]["acc"], res["math"]["by_kind"], flush=True)

    if a.only in ("", "facts"):
        items = json.load(open(a.facts_file or os.path.join(EVAL_DIR, "facts_eval.json")))
        if a.limit:
            items = items[:a.limit]
        rows = []
        for it in items:
            prompt = voc.chat(it["q"])
            out = gen(core, voc, prompt, max(a.max_new, 64), a.temperature, a.top_k, a.top_p, a.repetition_penalty, r, knn)
            ok = any(x.lower() in out.lower() for x in it["ans"])
            rows.append({"ja": it["ja"], "q": it["q"], "ans": it["ans"], "out": out, "ok": ok})
            print(f"[F {len(rows)}/{len(items)}] ok={ok} | {it['q'][:40]} -> {out[:80]!r}", flush=True)
        res["facts"] = {"n": len(rows), "acc": round(sum(r["ok"] for r in rows) / max(1, len(rows)), 3),
                        "ja": round(sum(r["ok"] for r in rows if r["ja"]) / max(1, sum(1 for r in rows if r["ja"])), 3),
                        "en": round(sum(r["ok"] for r in rows if not r["ja"]) / max(1, sum(1 for r in rows if not r["ja"])), 3),
                        "rows": rows}
        print("FACTS", res["facts"]["acc"], "ja", res["facts"]["ja"], "en", res["facts"]["en"], flush=True)

    res["sec"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("saved", a.out, "in", res["sec"], "s", flush=True)


if __name__ == "__main__":
    main()
