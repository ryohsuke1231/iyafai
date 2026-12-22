"""Self-repairing code task agent using our own v4 Core model + Python execution feedback (no external LLM).

For each task: generate Python (chat template), extract code block, run unit tests in a subprocess; if a test fails,
feed the previous code + error back to the same model and ask for a corrected function (up to --retries).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from eval_code_tasks import TASKS, RAW_SIG, gen, extract_code, check
from iyafai.v4.core import Core, CoreConfig
from iyafai.v4.data import V64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="artifacts/v7/embkd150_ckpt.pt")
    ap.add_argument("--out", default="artifacts/v7/eval_code_agent.json")
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = s["cfg"]
    if isinstance(cfg.get("r_train"), list):
        cfg["r_train"] = tuple(cfg["r_train"])
    core = Core(CoreConfig(**cfg)); core.load_state_dict(s["core"], strict=False); core.eval()
    voc = V64(os.environ.get("V4_DATA", "data/data/mix_v1_k64"))
    r = cfg.get("r_eval", 1)
    res = []; npass = 0
    for name, prompt, tests in TASKS:
        cur_prompt = prompt
        tried = []
        ok = False; err = ""
        attempts = list(range(a.retries + 1)) + ["raw"]
        for att in attempts:
            if att == "raw":
                sig = RAW_SIG[name]
                cont = gen(core, voc, sig, a.max_new, a.temperature, 40, r, "cpu", raw=True)
                lines = cont.split("\n")
                cut = []
                for ln in lines:
                    if "```" in ln or ln.startswith("def ") or ln.startswith("class "):
                        break
                    cut.append(ln)
                code = sig + "\n".join(cut)
                txt = cont
                cur_prompt = sig + " [raw completion]"
            else:
                txt = gen(core, voc, cur_prompt, a.max_new, a.temperature, 40, r, "cpu")
                code = extract_code(txt)
            ok, err = check(code, tests)
            tried.append({"prompt": cur_prompt, "output": txt, "code": code, "pass": ok, "err": err[-300:]})
            if ok:
                break
            if att != "raw":
                cur_prompt = (prompt + "\n\nPrevious attempt:\n```python\n" + code + "\n```\n"
                              "It failed with this error:\n" + err[-300:] +
                              "\nPlease write a corrected version of the function. Return only the corrected Python function in a code block.")
        npass += int(ok)
        res.append({"name": name, "pass": ok, "tries": len(tried), "attempts": tried})
        print(f"== {name}: {'PASS' if ok else 'FAIL'} tries={len(tried)} err={err.strip()[:100]}", flush=True)
    json.dump({"ckpt": a.ckpt, "passed": npass, "total": len(TASKS), "tasks": res}, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"PASSED {npass}/{len(TASKS)}")


if __name__ == "__main__":
    main()
