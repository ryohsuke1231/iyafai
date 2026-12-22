"""Small code-task eval for v4 Core checkpoints: generate Python solutions, extract code, run unit tests in subprocess.
Reports pass rate on a handful of simple function-writing prompts (qualitative capability check).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from iyafai.v4.core import Core, CoreConfig  # noqa: E402
from iyafai.v4.data import V64  # noqa: E402

TASKS = [
    ("add", "Write a Python function add(a, b) that returns the sum.", "assert add(2,3)==5\nassert add(-1,1)==0\n"),
    ("fib", "Write a Python function fib(n) that returns the n-th Fibonacci number (fib(0)=0, fib(1)=1).", "assert fib(0)==0\nassert fib(1)==1\nassert fib(10)==55\n"),
    ("factorial", "Write a Python function factorial(n) that returns n! (factorial(0)=1).", "assert factorial(0)==1\nassert factorial(5)==120\n"),
    ("reverse", "Write a Python function reverse_string(s) that returns the reversed string.", "assert reverse_string('abc')=='cba'\n"),
    ("maxlist", "Write a Python function max_list(xs) that returns the largest element of a list.", "assert max_list([1,5,2])==5\nassert max_list([-3,-1])==-1\n"),
    ("is_even", "Write a Python function is_even(n) that returns True if n is even else False.", "assert is_even(4)==True\nassert is_even(3)==False\n"),
    ("sumlist", "Write a Python function sum_list(xs) that returns the sum of a list of numbers.", "assert sum_list([1,2,3])==6\nassert sum_list([])==0\n"),
    ("count_vowels", "Write a Python function count_vowels(s) that returns the number of vowels in a string.", "assert count_vowels('hello')==2\nassert count_vowels('AEIOU')==5\n"),
    ("palindrome", "Write a Python function is_palindrome(s) that returns True if s reads the same forwards and backwards.", "assert is_palindrome('aba')==True\nassert is_palindrome('abc')==False\n"),
    ("gcd", "Write a Python function gcd(a, b) that returns the greatest common divisor of a and b.", "assert gcd(12,18)==6\nassert gcd(7,13)==1\n"),
    ("square", "Write a Python function square(x) that returns x squared.", "assert square(3)==9\nassert square(-2)==4\n"),
    ("minlist", "Write a Python function min_list(xs) that returns the smallest element of a list.", "assert min_list([1,5,2])==1\nassert min_list([-3,-1])==-3\n"),
]

RAW_SIG = {
    "add": "def add(a, b):\n",
    "fib": "def fib(n):\n",
    "factorial": "def factorial(n):\n",
    "reverse": "def reverse_string(s):\n",
    "maxlist": "def max_list(xs):\n",
    "is_even": "def is_even(n):\n",
    "sumlist": "def sum_list(xs):\n",
    "count_vowels": "def count_vowels(s):\n",
    "palindrome": "def is_palindrome(s):\n",
    "gcd": "def gcd(a, b):\n",
    "square": "def square(x):\n",
    "minlist": "def min_list(xs):\n",
}


def gen(core, voc, prompt, max_new, temp, topk, r, device, raw=False):
    ids = voc.enc(prompt) if raw else voc.chat(prompt)
    if not ids:
        ids = [1]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = list(ids)
    with torch.no_grad():
        h, st = core.hidden(x, r=r, return_state=True)
        lg = core.logits(h[:, -1]).float()
        for _ in range(max_new):
            if temp <= 0:
                nxt = lg.argmax(-1)
            else:
                v, i = (lg / temp).topk(min(topk, lg.shape[-1]))
                nxt = i.gather(-1, torch.multinomial(torch.softmax(v, -1), 1)).squeeze(-1)
            tid = int(nxt.item())
            if tid in (0, 65514, 65516):
                break
            out.append(tid)
            h, st = core.hidden(nxt[:, None], state=st, r=r, return_state=True)
            lg = core.logits(h[:, -1]).float()
    return voc.dec(out[len(ids):])


def extract_code(txt):
    m = re.search(r"```python\s*(.*?)```", txt, re.S)
    if m:
        body = m.group(1)
    else:
        # truncated/unclosed fence: take after the first ```python if present
        m2 = re.search(r"```(?:python)?\s*(.*)", txt, re.S)
        body = m2.group(1) if m2 else txt
    lines = body.splitlines()
    out = []
    seen_def = False
    for ln in lines:
        if ln.strip().startswith("```"):
            break
        if re.match(r"^(def |class )", ln):
            if seen_def and out:
                break
            seen_def = True
        out.append(ln)
    # drop trailing incomplete single line if no body? keep as-is
    return "\n".join(out).strip("\n")


def check(code, tests):
    if not code.strip():
        return False, "empty"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code + "\n" + tests)
        path = f.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=5)
        return r.returncode == 0, (r.stderr or "")[-200:]
    except Exception as e:
        return False, str(e)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=140)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw", action="store_true", help="raw completion: prompt is the function signature")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = s["cfg"]
    if isinstance(cfg.get("r_train"), list):
        cfg["r_train"] = tuple(cfg["r_train"])
    core = Core(CoreConfig(**cfg))
    core.load_state_dict(s["core"], strict=False)
    core.eval()
    voc = V64(os.environ.get("V4_DATA", "data/data/mix_v1_k64"))
    r = cfg.get("r_eval", 1)
    res = {"ckpt": a.ckpt, "tasks": []}
    npass = 0
    for name, prompt, tests in TASKS:
        if a.raw:
            sig = RAW_SIG[name]
            cont = gen(core, voc, sig, a.max_new, a.temperature, a.top_k, r, "cpu", raw=True)
            txt = cont
            # decoding stop: cut at code fence or at the next repeated top-level def
            lines = cont.split("\n")
            cut = []
            for ln in lines:
                if "```" in ln:
                    break
                if ln.startswith("def ") or ln.startswith("class "):
                    break
                cut.append(ln)
            code = sig + "\n".join(cut)
        else:
            txt = gen(core, voc, prompt, a.max_new, a.temperature, a.top_k, r, "cpu")
            code = extract_code(txt)
        ok, err = check(code, tests)
        npass += int(ok)
        res["tasks"].append({"name": name, "prompt": prompt, "output": txt, "code": code, "pass": ok, "err": err})
        print(f"== {name}: {'PASS' if ok else 'FAIL'} err={err.strip()[:120]}", flush=True)
        print(txt[:500].replace("\n", " ⏎ "), flush=True)
    res["passed"] = npass
    res["total"] = len(TASKS)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"PASSED {npass}/{len(TASKS)}", flush=True)


if __name__ == "__main__":
    main()
