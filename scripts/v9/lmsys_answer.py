"""E2: answer selected LMSYS prompts with our own open teacher (Qwen3.5-4B Q4 via a local llama-server), on K6 only.

Resumable (skips prompts already answered). Thinking is disabled so answers are direct chat replies.
Output rows: {"lang", "prompt", "answer", "finish"} -> later tokenised as <|user|>/<|assistant|> chat data
(assistant-only loss), mixed into core/body training as natural-chat data.

  llama-server -m data/models/q35_4b/Qwen3.5-4B-Q4_K_M.gguf -c 16384 --parallel 4 --port 8091 ...
  .venv/bin/python scripts/v9/lmsys_answer.py --inp data/data/lmsys_prompts.jsonl \
      --out data/data/lmsys_answers.jsonl --port 8091 --workers 4
"""
import argparse, json, os, random, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("--inp", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--port", type=int, default=8091); ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--max-tokens", type=int, default=768); ap.add_argument("--ja-first", type=int, default=1)
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.inp)]
done = set()
if os.path.exists(a.out):
    done = {json.loads(l)["prompt"] for l in open(a.out)}
todo = [r for r in rows if r["prompt"] not in done]
random.Random(0).shuffle(todo)
if a.ja_first:                                                       # Japanese is scarce: answer it first
    todo.sort(key=lambda r: r["lang"] != "ja")
print(f"todo {len(todo)} (done {len(done)})", flush=True)
lock = threading.Lock(); out = open(a.out, "a"); n = [0]


def ask(r):
    body = {"messages": [{"role": "user", "content": r["prompt"]}], "max_tokens": a.max_tokens,
            "temperature": 0.7, "top_p": 0.9, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        res = json.load(urllib.request.urlopen(req, timeout=2400))
        ch = res["choices"][0]
        rec = {**r, "answer": ch["message"]["content"].strip(), "finish": ch.get("finish_reason")}
    except Exception as e:
        print("err", str(e)[:100], flush=True); return
    with lock:
        out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush(); n[0] += 1
        if n[0] % 50 == 0:
            print(f"answered {n[0]}", flush=True)


with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(ask, todo))
