"""Closed-loop evaluation of the bash agent on InterCode-ALFA (300 tasks, 5 container file systems), rootless podman, no network.

Per task: fresh agent container + fresh gold container (same image). The agent may run up to --max-calls commands, then 'done'.
Score (strict, exact): the agent's last command output == the gold command's output (normalized whitespace) AND the set of changed
paths (git status in the image's / repo) is equal AND every changed file has the same md5 — against gold or gold2.
(InterCode's own reward is a weighted similarity; the strict score is a lower bound.)

  python scripts/v9/agent_eval.py selftest            # gold policy should be ~1.0 (ceiling = non-deterministic tasks)
  python scripts/v9/agent_eval.py run --adapter DIR --out res.jsonl [--n 300]
"""
import argparse, json, os, re, subprocess, sys, uuid
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

A = "data/data/agent/intercode_alfa/src/icalfa/assets/datasets/"
SPLITS = [153, 49, 57, 23, 18]
SHELL = {1: "/bin/bash", 2: "/bin/bash", 3: "/bin/bash", 4: "/bin/bash", 5: "/bin/sh"}
HEAD = ("<|user|>\n{task}\nTools: run shell commands with  bash\\n<<<\\nCOMMANDS\\n>>>END  (you see the terminal output). "
          "Finish with  answer\\n<<<\\nANSWER\\n>>>END  if a value was asked, otherwise  done\\n<<<\\n\\n>>>END .\n<|assistant|>\n")
CALL = re.compile(r"^(bash|done|answer)\n<<<\n(.*?)\n?>>>END", re.S)


def tasks():
    out = []
    for i, n in enumerate(SPLITS, 1):
        d = json.load(open(f"{A}nl2bash_fs_{i}.json"))
        assert len(d) == n
        out += [dict(img=i, **t) for t in d]
    return out


class Box:
    def __init__(self, img):
        self.img = img; self.name = f"ica-{uuid.uuid4().hex[:10]}"
        subprocess.run(["podman", "run", "-d", "--rm", "--network", "none", "--hostname", "intercode", "--name", self.name, f"intercode-bash-{img}", "sleep", "600"],
                       check=True, capture_output=True)

    def run(self, cmd, timeout=10):
        try:
            r = subprocess.run(["podman", "exec", "-w", "/", self.name, SHELL[self.img], "-c", cmd], capture_output=True, timeout=timeout,
                               text=True, errors="replace")
            out = r.stdout + r.stderr
        except subprocess.TimeoutExpired:
            out = "timeout\n"
        return out if len(out) <= 3000 else out[:2000] + "\n...(truncated)...\n" + out[-800:]

    def state(self):
        st = self.run("git status --short --porcelain 2>/dev/null", timeout=30)
        paths = sorted({l[3:].strip() for l in st.splitlines() if len(l) > 3})
        hs = {}
        for p in paths:
            hs[p] = self.run(f"if [ -d '/{p}' ]; then find '/{p}' -type f | sort | xargs -r md5sum | md5sum; else md5sum '/{p}' 2>&1; fi").split()[0:1]
        return paths, hs

    def close(self):
        subprocess.run(["podman", "rm", "-f", "-t", "0", self.name], capture_output=True)


def norm(s):
    return "\n".join(l.rstrip() for l in s.strip().splitlines())


def judge(t, agent_cmds):
    """run agent commands (list) and gold/gold2 in fresh boxes; returns (ok, detail)"""
    ab = Box(t["img"])
    try:
        outs = [ab.run(c) for c in agent_cmds]; a_out = outs[-1] if outs else ""; a_st = ab.state()
    finally:
        ab.close()
    det = {}
    for g in ("gold", "gold2"):
        if not t.get(g):
            continue
        gb = Box(t["img"])
        try:
            g_out = gb.run(t[g]); g_st = gb.state()
        finally:
            gb.close()
        same_out = norm(a_out) == norm(g_out); same_st = a_st == g_st
        det[g] = dict(out=same_out, state=same_st)
        if same_out and same_st:
            return True, det
    return False, det


def run_episode(t, policy, max_calls):
    box = Box(t["img"]); ctx = HEAD.format(task=t["query"]); cmds = []; log = []
    try:
        for _ in range(max_calls):
            txt = policy(ctx, t)
            m = CALL.match(txt.strip())
            if not m:
                log.append(("bad", txt[:200])); break
            if m.group(1) in ("done", "answer"):
                log.append(("done",)); break
            c = m.group(2); obs = box.run(c); cmds.append(c); log.append(("bash", c, obs[:300]))
            ctx += f"bash\n<<<\n{c}\n>>>END\n<|obs|>\n{norm(obs)}\n<|assistant|>\n"
    finally:
        box.close()
    # judged by replaying the agent's commands from a fresh box (its exploration commands included: side effects count)
    ok, det = judge(t, cmds) if cmds else (False, {})
    return ok, det, log


def gold_policy(ctx, t):
    return "done\n<<<\n\n>>>END" if "<|obs|>" in ctx else f"bash\n<<<\n{t['gold']}\n>>>END"


def selftest(a):
    T = tasks()[: a.n]
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda t: run_episode(t, gold_policy, 3), T))
    ok = sum(r[0] for r in res); print(f"gold policy {ok}/{len(T)}")
    bad = [(t["query"], t["gold"], r[1]) for t, r in zip(T, res) if not r[0]]
    for b in bad[:15]:
        print("  NONDET?", b)
    if a.out:
        json.dump([dict(query=t["query"], gold_ok=r[0]) for t, r in zip(T, res)], open(a.out, "w"))


def run_episode_native(t, m, max_calls):
    """the integrated model (scripts/v9/iyafai.py) in the native <tool_call> format; judged like run_episode"""
    import iyafai_format as F
    box = Box(t["img"]); cmds = []
    def execute(name, params):
        if name != "bash" or "command" not in params:
            return f"error: unknown tool {name}"
        c = params["command"]; cmds.append(c); return norm(box.run(c))
    try:
        final, _, log = F.run_agent(m.tok, [{"role": "user", "content": t["query"]}], lambda p: m.generate(p, 300), execute, max_calls)
    finally:
        box.close()
    ok, det = judge(t, cmds) if cmds else (False, {})
    return ok, det, log


def run(a):
    import torch
    if a.bundle:
        from iyafai import Iyafai
        m = Iyafai(a.bundle, draft=False, threads=a.threads)   # draft off: identical output (self-tested), faster here
        policy = None
    import x_code_edit as XE
    a.rank = 16
    if not a.bundle:
        _, tok, m = XE.load_model(a, False)
    if a.adapter and not a.bundle:
        from peft import LoraConfig, get_peft_model
        m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                           "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"]))
        s = torch.load(os.path.join(a.adapter, "state.pt"), map_location=a.device); m.load_state_dict(s["lora"], strict=False)
    if not a.bundle:
        m.eval(); torch.set_num_threads(a.threads)

    def policy(ctx, t):
        ids = tok(ctx, return_tensors="pt")["input_ids"].to(a.device)
        with torch.no_grad():
            g = m.generate(ids, max_new_tokens=200, do_sample=False, stop_strings=[">>>END"], tokenizer=tok, eos_token_id=tok.eos_token_id)
        return tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)
    T = tasks()[: a.n]; done = {json.loads(l)["i"] for l in open(a.out)} if os.path.exists(a.out) else set()
    with open(a.out, "a") as f:
        for i, t in enumerate(T):
            if i in done:
                continue
            ok, det, log = run_episode_native(t, m, a.max_calls) if a.bundle else run_episode(t, policy, a.max_calls)
            f.write(json.dumps(dict(i=i, difficulty=t.get("difficulty"), ok=ok, det=det, log=log), ensure_ascii=False) + "\n"); f.flush()
    rows = [json.loads(l) for l in open(a.out)]
    gold = "artifacts/v9/agent_eval_gold.json"     # tasks the gold policy itself fails (non-deterministic output) are excluded
    if os.path.exists(gold):
        okg = [g["gold_ok"] for g in json.load(open(gold))]; rows = [r for r in rows if r["i"] < len(okg) and okg[r["i"]]]
    by = {}
    for r in rows:
        by.setdefault(r["difficulty"], []).append(r["ok"])
    print(json.dumps(dict(n=len(rows), strict=round(sum(r["ok"] for r in rows) / len(rows), 3),
                          by_difficulty={k: round(sum(v) / len(v), 3) for k, v in sorted(by.items(), key=str)})))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["selftest", "run"]); ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out"); ap.add_argument("--adapter"); ap.add_argument("--bundle"); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--max-calls", type=int, default=6)
    ap.add_argument("--body", default=os.path.expanduser("~/hf/Qwen3.5-0.8B")); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args(); {"selftest": selftest, "run": run}[a.cmd](a)
