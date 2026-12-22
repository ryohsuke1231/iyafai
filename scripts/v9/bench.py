"""Unified benchmark: same items, same prompts for (a) an OpenAI-compatible server (llama-server with Qwen) and
(b) our own v4 checkpoints. Deterministic (temperature 0) for scored suites.

  # server: llama-server -m model.gguf --port 8081 --jinja -c 8192 -t 8
  python scripts/v9/bench.py --backend openai --url http://127.0.0.1:8081 --suite mgsm_ja,gsm8k,humaneval --n 40 --out r.jsonl
  V4_DATA=data/data/mix_v1_k64 PYTHONPATH=src .venv/bin/python scripts/v9/bench.py --backend v4 \
      --ckpt artifacts/v7/interp_long_a0.75_ckpt.pt --suite all --n 40 --out a75.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
EVAL = os.path.join(ROOT, "artifacts", "v7", "eval_skills")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def _sub(items, n, seed=0):
    items = list(items)
    random.Random(seed).shuffle(items)
    return items[:n] if n else items


def _hf(name, cfg, split):
    from datasets import load_dataset
    return load_dataset(name, cfg, split=split)


def last_number(s):
    s = s.replace(",", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return m[-1] if m else None


def num_eq(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return False


def run_code(code, timeout=10):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code); p = f.name
    try:
        r = subprocess.run([sys.executable, p], capture_output=True, timeout=timeout)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(p)


def extract_code(out):
    m = re.findall(r"```(?:python|py)?\n(.*?)```", out, re.S)
    if m:
        return max(m, key=len)
    m = re.search(r"```(?:python|py)?\n(.*)", out, re.S)   # unterminated block
    return m.group(1) if m else out


# ---------------------------------------------------------------- suites

def s_mgsm_ja(n):
    ds = _hf("juletxara/mgsm", "ja", "test")
    return [dict(id=f"mgsm{i}", q=r["question"], a=r["answer_number"]) for i, r in _sub(enumerate(ds), n)]


def m_mgsm_ja(it):
    return [{"role": "user", "content": f"次の問題を解き、最後の行に「答え: 数値」と書いてください。\n{it['q']}"}]


def sc_num(it, out):
    m = re.findall(r"(?:答え|Answer)\s*[:：]\s*\$?(-?[\d,]+(?:\.\d+)?)", out)
    return num_eq((m[-1] if m else last_number(out) or "").replace(",", ""), it["a"])


def s_gsm8k(n):
    ds = _hf("openai/gsm8k", "main", "test")
    return [dict(id=f"gsm{i}", q=r["question"], a=r["answer"].split("####")[-1].strip().replace(",", ""))
            for i, r in _sub(enumerate(ds), n)]


def m_gsm8k(it):
    return [{"role": "user", "content": f"Solve the problem. Finish with a line 'Answer: <number>'.\n{it['q']}"}]


def s_humaneval(n):
    import pandas as pd
    df = pd.read_parquet("data/data/bench/humaneval.parquet")
    return [dict(id=r.task_id, prompt=r.prompt, test=r.test, entry=r.entry_point) for r in _sub(df.itertuples(), n)]


def m_humaneval(it):
    return [{"role": "user", "content": "Complete the following Python function. Return the full function in one "
             f"```python code block.\n```python\n{it['prompt']}```"}]


def sc_humaneval(it, out):
    code = extract_code(out)
    if f"def {it['entry']}" not in code:
        code = it["prompt"] + code
    imports = "import math\nimport re\nimport string\nfrom typing import *\n"
    return run_code(imports + code + "\n\n" + it["test"] + f"\ncheck({it['entry']})\n")


def s_mbpp(n):
    import pandas as pd
    df = pd.read_parquet("data/data/bench/mbpp_test.parquet")
    return [dict(id=f"mbpp{r.task_id}", text=r.text, tests=list(r.test_list)) for r in _sub(df.itertuples(), n)]


def m_mbpp(it):
    return [{"role": "user", "content": f"{it['text']}\nYour code should pass this test:\n{it['tests'][0]}\n"
             "Write the Python function in one ```python code block."}]


def sc_mbpp(it, out):
    return run_code("import math\nimport re\n" + extract_code(out) + "\n\n" + "\n".join(it["tests"]) + "\n")


def s_mmlu(n):
    ds = _hf("cais/mmlu", "all", "test")
    return [dict(id=f"mmlu{i}", q=r["question"], ch=list(r["choices"]), a="ABCD"[r["answer"]])
            for i, r in _sub(enumerate(ds), n)]


def m_mmlu(it):
    opts = "\n".join(f"{l}. {c}" for l, c in zip("ABCD", it["ch"]))
    return [{"role": "user", "content": f"{it['q']}\n{opts}\nAnswer with only the letter (A, B, C or D)."}]


def sc_mmlu(it, out):
    m = re.search(r"\b([ABCD])\b", out.strip())
    return bool(m) and m.group(1) == it["a"]


def s_jcqa(n):
    ds = _hf("sbintuitions/JCommonsenseQA", None, "validation")
    return [dict(id=f"jcqa{r['q_id']}", q=r["question"], ch=[r[f"choice{k}"] for k in range(5)], a=r["label"])
            for r in _sub(ds, n)]


def m_jcqa(it):
    opts = "\n".join(f"{k}. {c}" for k, c in enumerate(it["ch"]))
    return [{"role": "user", "content": f"{it['q']}\n{opts}\n番号（0〜4）だけで答えてください。"}]


def sc_jcqa(it, out):
    m = re.search(r"[0-4]", out)
    if m:
        return int(m.group(0)) == it["a"]
    return it["ch"][it["a"]] in out


def s_facts2(n):
    d = json.load(open(os.path.join(EVAL, "facts_eval2.json")))
    return [dict(id=f"facts{i}", q=x["q"], ans=x["ans"]) for i, x in _sub(enumerate(d), n)]


def m_facts2(it):
    return [{"role": "user", "content": it["q"]}]


def sc_facts2(it, out):
    o = out.lower().replace(" ", "")
    return any(a.lower().replace(" ", "") in o for a in it["ans"])


def s_longdlg(n):
    d = json.load(open(os.path.join(EVAL, "dialog_eval_long3.json")))
    return [dict(id=x["id"], item=x) for x in _sub(d, n)]


def m_longdlg(it):
    return it["item"]["messages"]


def sc_longdlg(it, out):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from eval_skills import score_dialog
    return score_dialog(it["item"], out)


CHAT = ["こんにちは！今日はちょっと疲れています。何か元気が出る話をしてください。",
        "量子コンピュータとは何か、中学生にも分かるように説明してください。",
        "来週、初めて海外旅行に行きます。準備で気をつけることを教えて。",
        "猫と月をテーマにした短いお話を書いてください。",
        "次の文章を一文で要約してください：日本の多くの都市では、少子高齢化に伴い公共交通の利用者が減少しており、"
        "路線の維持が難しくなっている。自治体はデマンド交通や自動運転バスの実証実験を進めている。",
        "Pythonのリスト内包表記とは何ですか？例を交えて説明して。",
        "Hi! Can you recommend a good way to start learning to cook?",
        "Explain why the sky is blue in simple terms.",
        "Write a short poem about autumn rain.",
        "What are the pros and cons of working from home?",
        "Summarize in one sentence: Electric vehicles are growing quickly, but charging infrastructure and battery "
        "costs remain key obstacles in many countries.",
        "I feel nervous about a job interview tomorrow. Any advice?"]


def s_chat(n):
    return [dict(id=f"chat{i}", q=q) for i, q in enumerate(CHAT[: n or None])]


def m_chat(it):
    return [{"role": "user", "content": it["q"]}]


SUITES = {
    "mgsm_ja": (s_mgsm_ja, m_mgsm_ja, sc_num),
    "gsm8k": (s_gsm8k, m_gsm8k, sc_num),
    "humaneval": (s_humaneval, m_humaneval, sc_humaneval),
    "mbpp": (s_mbpp, m_mbpp, sc_mbpp),
    "mmlu": (s_mmlu, m_mmlu, sc_mmlu),
    "jcqa": (s_jcqa, m_jcqa, sc_jcqa),
    "facts2": (s_facts2, m_facts2, sc_facts2),
    "longdlg": (s_longdlg, m_longdlg, sc_longdlg),
    "chat": (s_chat, m_chat, lambda it, out: None),
}


# ---------------------------------------------------------------- backends

class OpenAIBackend:
    def __init__(self, url, think, max_new):
        self.url = url.rstrip("/") + "/v1/chat/completions"; self.think = think; self.max_new = max_new

    def __call__(self, msgs, max_new=None):
        body = {"messages": msgs, "temperature": 0, "max_tokens": max_new or self.max_new,
                "chat_template_kwargs": {"enable_thinking": self.think}}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as r:
            d = json.load(r)
        out = d["choices"][0]["message"].get("content") or ""
        out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
        return out, d.get("usage", {}).get("completion_tokens")


class V4Backend:
    def __init__(self, ckpt, max_new, threads):
        import torch
        sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from iyafai.v4.core import Core, CoreConfig
        from iyafai.v4.data import V64
        import eval_skills as es
        torch.set_num_threads(threads)
        s = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfgd = s["cfg"]
        if isinstance(cfgd.get("r_train"), list):
            cfgd["r_train"] = tuple(cfgd["r_train"])
        self.core = Core(CoreConfig(**cfgd)); self.core.load_state_dict(s["core"], strict=False); self.core.eval()
        self.voc = V64(os.environ.get("V4_DATA", "data/data/mix_v1_k64"))
        self.r = cfgd.get("r_eval", 1); self.es = es; self.max_new = max_new; self.torch = torch

    def __call__(self, msgs, max_new=None):
        ids = self.es.enc_messages(self.voc, msgs)[-2000:]
        with self.torch.no_grad():
            out = self.es.gen(self.core, self.voc, ids, max_new or self.max_new, 0.0, 40, 0.9, 1.0, self.r)
        return out, None


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["openai", "v4"], required=False)
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--ckpt"); ap.add_argument("--think", action="store_true")
    ap.add_argument("--suite", default="all"); ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-new", type=int, default=512); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out"); ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    names = list(SUITES) if a.suite == "all" else a.suite.split(",")
    if a.list:
        for s in names:
            print(s, len(SUITES[s][0](a.n)))
        return
    be = OpenAIBackend(a.url, a.think, a.max_new) if a.backend == "openai" else V4Backend(a.ckpt, a.max_new, a.threads)
    done = set()
    if a.out and os.path.exists(a.out):
        done = {(j["suite"], j["id"]) for j in map(json.loads, open(a.out))}
    f = open(a.out, "a") if a.out else None
    summ = {}
    for s in names:
        load, mk, sc = SUITES[s]
        items = load(a.n)
        for it in items:
            if (s, it["id"]) in done:
                continue
            t0 = time.time()
            # short answers need fewer tokens (choice / facts)
            mx = 64 if s in ("mmlu", "jcqa", "facts2", "longdlg") and not a.think else None
            try:
                out, ntok = be(mk(it), mx)
            except Exception as e:  # noqa: BLE001
                out, ntok = f"<error {e}>", None
            ok = sc(it, out)
            rec = dict(suite=s, id=it["id"], output=out, correct=ok, latency_s=round(time.time() - t0, 2), n_out=ntok)
            if f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            print(f"[{s}] {it['id']} {ok} {rec['latency_s']}s", flush=True)
    if a.out:
        for j in map(json.loads, open(a.out)):
            c = summ.setdefault(j["suite"], [0, 0])
            if j["correct"] is not None:
                c[0] += int(j["correct"]); c[1] += 1
        print(json.dumps({k: f"{v[0]}/{v[1]}" for k, v in summ.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
