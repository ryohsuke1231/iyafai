"""ELYZA-tasks-100 (CC-BY-SA 4.0): Japanese instruction following, judged 1-5 against the reference answer + eval_aspect.

  gen   : answers from a llama-server (yardsticks such as Qwen3.5-4B); our own models use core0_gen.py --prompts-file/--out-jsonl
  judge : DeepSeek through opencode (evaluation only — never used as training data), the official-style rubric
  report: mean score (and on the baseline preds shipped with the dataset, to anchor the judge)

  python scripts/v9/bench_elyza.py gen --port 8091 --out artifacts/v9/bench_elyza/qwen35_4b.jsonl
  python scripts/v9/bench_elyza.py judge --inp artifacts/v9/bench_elyza/core1.jsonl
"""
import argparse, csv, json, os, re, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor

TASKS = "data/data/bench_dl/elyza/tasks.jsonl"
JUDGE_MODEL = "tokenrouter/deepseek/deepseek-v4.1-flash-1214-free"
RUBRIC = """あなたは採点者です。問題、正解例、採点基準、そして採点対象の回答を読み、回答を 1〜5 の整数で採点してください。
基本の基準: 1=誤り・指示に従えていない、2=誤りがあるが部分的に正しい、3=おおむね正しいが不足や不自然さがある、4=正しく十分、5=非常に良い。
日本語として不自然・別言語で答えた・意味をなさない回答は 1 にしてください。採点基準（eval_aspect）があればそれを優先してください。
出力は最後の行に「SCORE: <整数>」とだけ書いてください。

# 問題
{input}

# 正解例
{output}

# 採点基準
{aspect}

# 採点対象の回答
{answer}
"""


def tasks():
    return [json.loads(l) for l in open(TASKS)]


def gen(a):
    done = {json.loads(l)["input"] for l in open(a.out)} if os.path.exists(a.out) else set()
    todo = [t for t in tasks() if t["input"] not in done]
    f = open(a.out, "a")

    def one(t):
        body = {"messages": [{"role": "user", "content": t["input"]}], "max_tokens": a.max_tokens, "temperature": 0.7, "top_p": 0.9,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        for attempt in range(20):      # 12-28: the server can be SIGSTOPped by gamewatch for hours -> retry instead of dying
            try:
                out = json.load(urllib.request.urlopen(req, timeout=1800))["choices"][0]["message"]["content"]; break
            except (TimeoutError, OSError) as e:
                print("retry", attempt, e, flush=True); import time; time.sleep(60)
        return {"input": t["input"], "output": out}
    with ThreadPoolExecutor(a.workers) as ex:
        for r in ex.map(one, todo):
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
    print("gen done", a.out)


def judge_one(t, answer):
    prompt = RUBRIC.format(input=t["input"], output=t["output"], aspect=t["eval_aspect"], answer=answer[:3000])
    for _ in range(3):
        try:
            r = subprocess.run(["opencode", "run", "-m", JUDGE_MODEL, prompt], capture_output=True, text=True, timeout=900)
            m = re.findall(r"SCORE:\s*([1-5])", r.stdout)
            if m:
                return int(m[-1])
        except subprocess.TimeoutExpired:
            pass
    return None


def judge(a):
    T = {t["input"]: t for t in tasks()}
    if a.inp.endswith(".csv"):            # baseline preds shipped with the dataset: columns input, pred(s)
        rows = list(csv.DictReader(open(a.inp)))
        col = [c for c in rows[0] if c not in ("input", "output", "eval_aspect")][0]
        ans = [{"input": r["input"], "output": r[col]} for r in rows]
    else:
        ans = [json.loads(l) for l in open(a.inp)]
    out = a.inp.rsplit(".", 1)[0] + ".judge.jsonl"
    done = {json.loads(l)["input"] for l in open(out)} if os.path.exists(out) else set()
    f = open(out, "a")
    todo = [r for r in ans if r["input"] in T and r["input"] not in done][:a.n]
    with ThreadPoolExecutor(a.workers) as ex:
        for r, s in zip(todo, ex.map(lambda r: judge_one(T[r["input"]], r["output"]), todo)):
            f.write(json.dumps({"input": r["input"], "score": s}, ensure_ascii=False) + "\n"); f.flush()
    sc = [json.loads(l)["score"] for l in open(out)]
    sc = [s for s in sc if s is not None]
    print(json.dumps({"inp": a.inp, "n": len(sc), "mean": round(sum(sc) / max(len(sc), 1), 3)}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "judge"]); ap.add_argument("--out"); ap.add_argument("--inp")
    ap.add_argument("--port", type=int, default=8091); ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    {"gen": gen, "judge": judge}[a.cmd](a)


if __name__ == "__main__":
    main()
