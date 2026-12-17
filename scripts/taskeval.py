"""Task-solving evaluation (not bpb): GSM8K / MGSM-ja (direct answer, no chain of thought), JCommonsenseQA, MMLU
(multiple choice), HumanEval pass@1 (code executed with a timeout). Talks to an OpenAI-compatible chat server
(llama-server on K6, or scripts/serve_hf.py for our own checkpoints). Thinking is disabled: the model must answer
directly (design rule: no token chain-of-thought).

    python scripts/taskeval.py --url http://localhost:18080 --name q35-4b --tasks gsm8k,mgsm_ja,jcsqa,mmlu,humaneval --n 100
results -> artifacts/taskeval/<name>.json
"""
import argparse, json, os, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import urllib.request

D = os.path.join(os.path.dirname(__file__), "..", "artifacts", "taskeval")


COT = False


def chat(url, msg, max_tokens):
    if COT:   # reference mode: visible reasoning allowed (not our design target)
        msg = re.sub(r"\n(Answer with only|最終的な答えの数字だけ|正しい選択肢の番号).*$", "", msg, flags=re.S)
        msg += "\nThink step by step, then give the final answer on the last line as 'Answer: <answer>'."
        max_tokens = max(max_tokens, 1024)
    body = dict(messages=[dict(role="user", content=msg)], max_tokens=max_tokens, temperature=0,
                chat_template_kwargs=dict(enable_thinking=False))
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    err = None
    for _ in range(3):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=1800))
            c = r["choices"][0]["message"]
            return (c.get("content") or ""), r.get("usage", {}).get("completion_tokens", 0)
        except Exception as e:
            err = e; time.sleep(2)
    return f"ERROR {err}", 0


def last_number(s):
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S).replace(",", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return m[-1] if m else None


def num_eq(p, a):
    try:
        return p is not None and abs(float(p) - float(a)) < 1e-6
    except ValueError:
        return False


def task_items(task, n):
    rows = json.load(open(f"{D}/data/{task}.json"))
    return rows[:n]


def run_item(task, r, url):
    if task == "gsm8k":
        out, nt = chat(url, r["q"] + "\nAnswer with only the final number, no explanation.", 24)
        return num_eq(last_number(out), r["a"]), out, nt
    if task == "mgsm_ja":
        out, nt = chat(url, r["q"] + "\n最終的な答えの数字だけを答えてください。説明は不要です。", 24)
        return num_eq(last_number(out), r["a"]), out, nt
    if task == "jcsqa":
        ch = "\n".join(f"{i}. {c}" for i, c in enumerate(r["choices"]))
        out, nt = chat(url, f"質問: {r['q']}\n選択肢:\n{ch}\n正しい選択肢の番号（0〜4）だけを答えてください。", 8)
        m = re.search(r"[0-4]", out.split("Answer:")[-1])
        return bool(m and int(m.group()) == r["a"]), out, nt
    if task == "mmlu":
        ch = "\n".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(r["choices"]))
        out, nt = chat(url, f"{r['q']}\n{ch}\nAnswer with only the letter (A, B, C or D).", 8)
        m = re.search(r"\b([ABCD])\b", out.split("Answer:")[-1])
        return bool(m and "ABCD".index(m.group(1)) == r["a"]), out, nt
    if task == "humaneval":
        out, nt = chat(url, "Complete the following Python function. Reply with the complete function in a single ```python code block.\n\n```python\n"
                       + r["prompt"] + "```", 768)
        m = re.findall(r"```(?:python)?\n(.*?)```", out, flags=re.S)
        code = m[0] if m else out
        if f"def {r['entry']}" not in code:
            code = r["prompt"] + code
        else:
            head = "\n".join(l for l in r["prompt"].splitlines() if l.startswith(("import ", "from ")))
            code = head + "\n" + code
        prog = code + "\n\n" + r["test"] + f"\n\ncheck({r['entry']})\n"
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "t.py"); open(p, "w").write(prog)
            try:
                ok = subprocess.run([sys.executable, "-I", p], cwd=td, capture_output=True, timeout=15).returncode == 0
            except subprocess.TimeoutExpired:
                ok = False
        return ok, out, nt
    raise ValueError(task)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:18080"); ap.add_argument("--name", required=True)
    ap.add_argument("--tasks", default="gsm8k,mgsm_ja,jcsqa,mmlu,humaneval"); ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--par", type=int, default=4); ap.add_argument("--cot", action="store_true")
    a = ap.parse_args()
    global COT
    COT = a.cot
    path = f"{D}/{a.name}.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    for task in a.tasks.split(","):
        if task in res and res[task]["n"] >= a.n:
            continue
        items = task_items(task, a.n)
        t0 = time.time()
        with ThreadPoolExecutor(a.par) as ex:
            outs = list(ex.map(lambda r: run_item(task, r, a.url), items))
        acc = sum(o[0] for o in outs) / len(outs)
        res[task] = dict(acc=acc, n=len(outs), sec=round(time.time() - t0), gen_tokens=sum(o[2] for o in outs),
                         samples=[o[1][:300] for o in outs[:3]])
        json.dump(res, open(path, "w"), ensure_ascii=False, indent=1)
        print(f"{a.name} {task}: {acc:.3f} (n={len(outs)}, {res[task]['sec']}s)", flush=True)


if __name__ == "__main__":
    main()
