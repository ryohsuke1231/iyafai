# X-READEXPLAIN data (12-31, user: build on E9 "thought behind the text", but use it while READING the input, not only as training text).
# An open-weight teacher we run ourselves (Qwen3.5-4B Q4 in the local llama-server; never tokenrouter/closed-model output) reads a task
# input and writes a short self-explanation of it: what is given, what is asked, what matters, the plan - but NOT the final answer.
# Use: stage A (explicit) trains input + <think>gist</think> + answer; stage B fades the gist into the think core's latent thoughts at
# the reading positions (iCoT-style / CODI distillation), so at inference the model explains the input to itself in latent state only.
import argparse, json, os, random, re, threading, time, urllib.request

PROMPT = ("Read the task below carefully, as if explaining it to yourself before solving it. In 2-5 short sentences, say what is "
          "given, what is asked, which details matter, and how you would approach it. Do NOT solve it and do NOT state the final answer.\n\n"
          "Task:\n{q}")


def ask(port, q, max_tokens):
    body = {"messages": [{"role": "user", "content": PROMPT.format(q=q)}], "max_tokens": max_tokens, "temperature": 0.3, "top_p": 0.9,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"].strip()


def leaks(gist, gold):
    """drop gists that state the answer (exact gold string, or the gold number as a whole token)"""
    g = str(gold).strip()
    if not g: return False
    if len(g) >= 3 and g in gist: return True
    return bool(re.fullmatch(r"-?\d+(\.\d+)?", g)) and re.search(rf"(?<![\d.]){re.escape(g)}(?![\d.])", gist) is not None


def main(a):
    rows = []
    for spec in a.data.split(","):
        path, _, lim = spec.partition(":"); rr = [json.loads(l) for l in open(path)]
        random.Random(0).shuffle(rr); rows += rr[: int(lim) if lim else None]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out): done.add(json.loads(l)["q"])
    todo = [r for r in rows if r["q"] not in done]
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    lock = threading.Lock(); it = iter(todo); stats = {"ok": 0, "leak": 0, "err": 0}; t0 = time.time()

    def worker():
        while True:
            with lock:
                r = next(it, None)
            if r is None: return
            g = None
            for tr in range(5):            # the server may be restarting: wait and retry instead of burning through the list
                try:
                    g = ask(a.port, r["q"], a.max_tokens); break
                except Exception:
                    time.sleep(30 * (tr + 1))
            if g is None:
                with lock: stats["err"] += 1
                continue
            bad = leaks(g, r.get("gold", r.get("a", "")))
            with lock:
                stats["leak" if bad else "ok"] += 1
                with open(a.out, "a") as f:
                    f.write(json.dumps({**r, "gist": g, "gist_leak": bad}, ensure_ascii=False) + "\n")
                n = stats["ok"] + stats["leak"]
                if n % 50 == 0: print(f"{n} written ({stats}), {n / (time.time() - t0) * 3600:.0f}/h", flush=True)

    th = [threading.Thread(target=worker) for _ in range(a.workers)]
    for t in th: t.start()
    for t in th: t.join()
    print("done", stats, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/data/reasoning/rg_v1/train.jsonl:3000,data/data/reasoning/deepmath_train.jsonl:1500")
    ap.add_argument("--out", default="data/data/reasoning/read_gist_v1.jsonl")
    ap.add_argument("--port", type=int, default=8091); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--max-tokens", type=int, default=160)
    main(ap.parse_args())
