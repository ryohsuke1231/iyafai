"""X-BASH2 (12-27, user: "use ss64-style commands too"): the 0.8B body + LoRA drives a *real* bash in bwrap.

Every command runs in bwrap (--unshare-all: no network; a throw-away work dir with a generated file tree; prlimit; 5 s timeout),
on K6 only (model-written commands are never run on the sub machine). The sandbox is the safety boundary; the deny list only drops
commands that make no sense offline. Tasks: random file trees + goals; the answer / end state comes from running a reference
command in the same sandbox. Format (multi-turn, one tool call per assistant turn):

  <|user|>\nTask ...\n<|assistant|>\nbash\n<<<\nls\n>>>END\n<|obs|>\n...\n<|assistant|>\nanswer\n<<<\n42\n>>>END

  python scripts/v9/x_bash2.py build --n-train 6000 --n-eval 300 --out artifacts/v9/bash2     # gold episodes with real observations
  python scripts/v9/x_bash2.py eval --adapter DIR --data artifacts/v9/bash2/eval.jsonl --n 200  # closed loop on K6
"""
import argparse, json, os, random, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

DENY = {"sudo", "su", "curl", "wget", "ssh", "scp", "nc", "apt", "apt-get", "pip", "pip3", "npm", "kill", "pkill", "killall",
        "reboot", "shutdown", "mount", "umount", "dd", "mkfs", "chown", "nohup", "screen", "tmux", "python", "python3", "perl"}
WORDS = ("apple banana cherry grape lemon mango peach pear plum kiwi lime fig melon berry olive onion carrot potato tomato pepper "
         "red blue green black white yellow orange purple gray pink alpha beta gamma delta omega north south east west error warn "
         "info debug ok fail start stop open close read write").split()
EXTS = ["txt", "log", "csv", "md", "dat", "tmp"]
CALL_RE = re.compile(r"^(bash|answer)\n<<<\n(.*?)\n>>>END", re.S)


def sandbox(work, cmd, timeout=5):
    """run cmd with bash in bwrap, cwd = work (read-write); returns combined output (truncated)"""
    args = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--ro-bind", "/etc/alternatives", "/etc/alternatives", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--bind", work, "/w", "--chdir", "/w", "--setenv", "HOME", "/w", "--setenv", "LC_ALL", "C",
            "prlimit", "--as=1000000000", "--cpu=5", "--nproc=64", "--fsize=20000000", "/usr/bin/bash", "--norc", "-c", cmd]
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout, errors="replace")
        out = r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        out = "timeout\n"
    out = out.replace("/w/", "")
    return out if len(out) <= 1500 else out[:1500] + "\n...(truncated)\n"


def allowed(cmd):
    toks = re.findall(r"(?:^|[|;&(]\s*)([A-Za-z_][\w.-]*)", cmd)
    return not any(t in DENY for t in toks)


def snapshot(work):
    out = {}
    for root, _, files in os.walk(work):
        for f in files:
            p = os.path.join(root, f)
            try:
                out[os.path.relpath(p, work)] = open(p, "rb").read()[:20000]
            except OSError:
                out[os.path.relpath(p, work)] = b"?"
    return out


# ---------------- file trees ----------------
def make_tree(rng, work):
    names = rng.sample(WORDS, 10); dirs = ["."] + rng.sample(["src", "logs", "data", "docs", "tmp", "old", "notes"], rng.randint(1, 3))
    for d in dirs:
        os.makedirs(os.path.join(work, d), exist_ok=True)
    files = []
    for i in range(rng.randint(4, 9)):
        ext = rng.choice(EXTS); d = rng.choice(dirs); n = f"{names[i % 10]}{rng.choice(['', '_' + str(rng.randint(1, 9))])}.{ext}"
        p = os.path.normpath(os.path.join(d, n))
        if ext == "csv":
            body = "name,qty,price\n" + "".join(f"{rng.choice(WORDS)},{rng.randint(1, 50)},{rng.randint(1, 999)}\n" for _ in range(rng.randint(3, 12)))
        elif ext == "log":
            body = "".join(f"2026-12-{rng.randint(1, 28):02d} {rng.choice(['INFO', 'WARN', 'ERROR', 'DEBUG'])} {rng.choice(WORDS)} {rng.randint(1, 500)}\n"
                           for _ in range(rng.randint(4, 15)))
        else:
            body = "".join(" ".join(rng.choice(WORDS[:24]) for _ in range(rng.randint(1, 5))) + "\n" for _ in range(rng.randint(3, 12)))
        open(os.path.join(work, p), "w").write(body); files.append(p)
    return files, dirs


# ---------------- tasks: (goal text, reference command, kind 'answer'|'state', exploration command) ----------------
def make_task(rng, files, dirs, work):
    f = rng.choice(files); fn = os.path.basename(f); w = rng.choice(WORDS[:24])
    csvs = [x for x in files if x.endswith(".csv")]; logs = [x for x in files if x.endswith(".log")]
    T = []
    T.append((f"How many lines of {f} contain the word {w}?", f"grep -c -w {w} {f}", "answer"))
    T.append((f"How many lines does {f} have?", f"wc -l < {f}", "answer"))
    T.append((f"How many unique lines are in {f}?", f"sort -u {f} | wc -l", "answer"))
    T.append((f"Which word appears most often in {f}? (one word per space-separated token; ties: alphabetical first)",
              f"tr ' ' '\\n' < {f} | grep -v '^$' | sort | uniq -c | sort -k1,1nr -k2,2 | head -n 1 | awk '{{print $2}}'", "answer"))
    T.append((f"How many files under the current directory have the extension .{f.split('.')[-1]}?", f"find . -type f -name '*.{f.split('.')[-1]}' | wc -l", "answer"))
    T.append(("Which file under the current directory has the most lines? Give its path without ./",
              "find . -type f -exec wc -l {} + | grep -v ' total$' | sort -k1,1nr -k2,2 | head -n 1 | awk '{print $2}' | sed 's|^\\./||'", "answer"))
    T.append((f"Print line 2 of {f}.", f"sed -n '2p' {f}", "answer"))
    T.append((f"How many words are in {f}?", f"wc -w < {f}", "answer"))
    T.append((f"Create upper.txt containing {f} converted to upper case.", f"tr a-z A-Z < {f} > upper.txt", "state"))
    T.append((f"Replace every {w} with {rng.choice(WORDS[24:])} in {f} (edit the file in place).", None, "state"))
    T.append((f"Create sorted.txt with the lines of {f} sorted alphabetically.", f"sort {f} > sorted.txt", "state"))
    T.append((f"Delete all .tmp files under the current directory.", "find . -type f -name '*.tmp' -delete", "state"))
    T.append((f"Create the directory backup and copy {f} into it.", f"mkdir -p backup && cp {f} backup/", "state"))
    T.append((f"Create last3.txt with the last 3 lines of {f}.", f"tail -n 3 {f} > last3.txt", "state"))
    T.append((f"Create rev.txt with the lines of {f} in reverse order.", f"tac {f} > rev.txt", "state"))
    T.append((f"Which files under the current directory contain the word {w}? List their paths without ./, sorted, one per line.",
              f"grep -rlw {w} . | sed 's|^\\./||' | sort", "answer"))
    if csvs:
        c = rng.choice(csvs)
        T.append((f"What is the sum of the qty column in {c}?", f"awk -F, 'NR>1{{s+=$2}} END{{print s}}' {c}", "answer"))
        T.append((f"What is the largest price in {c}?", f"tail -n +2 {c} | cut -d, -f3 | sort -n | tail -n 1", "answer"))
        T.append((f"Create names.txt with the name column of {c} (without the header).", f"tail -n +2 {c} | cut -d, -f1 > names.txt", "state"))
    if logs:
        lg = rng.choice(logs); lv = rng.choice(["ERROR", "WARN", "INFO"])
        T.append((f"How many {lv} entries are in {lg}?", f"grep -c ' {lv} ' {lg}", "answer"))
        T.append((f"Create {lv.lower()}s.txt with only the {lv} lines of {lg}.", f"grep ' {lv} ' {lg} > {lv.lower()}s.txt", "state"))
        T.append((f"On which date (YYYY-MM-DD) does {lg} have the most entries? (ties: earliest)",
                  f"cut -d' ' -f1 {lg} | sort | uniq -c | sort -k1,1nr -k2,2 | head -n 1 | awk '{{print $2}}'", "answer"))
    tags = ["grep_c", "wc_l", "uniq", "topword", "find_ext", "maxlines", "line2", "wc_w", "upper", "sed_i", "sort", "rm_tmp", "backup",
            "tail3", "tac", "grep_l"] + (["csv_sum", "csv_max", "csv_cut"] if csvs else []) + (["log_c", "log_grep", "log_date"] if logs else [])
    k = rng.randrange(len(T))
    while HOLDOUT and tags[k] in HOLDOUT:
        k = rng.randrange(len(T))
    goal, ref, kind = T[k]; tag = tags[k]
    if ref is None:   # sed replacement needs the words from the goal
        m = re.match(r"Replace every (\w+) with (\w+) in (\S+) ", goal); ref = f"sed -i 's/\\b{m.group(1)}\\b/{m.group(2)}/g' {m.group(3)}"
    return goal, ref, kind, tag


HOLDOUT = set()    # train: these task types never appear (eval reports them as 'novel types')
NOVEL = {"topword", "tac", "log_date", "csv_max"}


def normalize(s):
    return "\n".join(l.strip() for l in s.strip().splitlines() if l.strip())


def build_episode(seed):
    rng = random.Random(seed); work = tempfile.mkdtemp(prefix="b2_")
    try:
        files, dirs = make_tree(rng, work)
        tree0 = snapshot(work)
        goal, ref, kind, tag = make_task(rng, files, dirs, work)
        ex = rng.choice(["ls", "ls -R", "find . -type f", None])   # gold episodes sometimes look around first
        turns = []
        if ex:
            turns.append(("bash", ex, sandbox(work, ex)))
        if kind == "answer":
            out = sandbox(work, ref); ans = normalize(out)
            if not ans or "timeout" in out or "No such file" in out or len(ans) > 300:
                return None
            if rng.random() < 0.5:   # either compute with a command and then answer, or answer from the observation
                turns.append(("bash", ref, out))
            else:
                turns.append(("bash", ref, out))
            turns.append(("answer", ans, None))
        else:
            out = sandbox(work, ref)
            if "No such file" in out or "timeout" in out:
                return None
            after = snapshot(work)
            if after == tree0:
                return None
            turns.append(("bash", ref, out)); turns.append(("answer", "done", None))
        return dict(seed=seed, goal=goal, kind=kind, ref=ref, turns=turns, tag=tag, novel=tag in NOVEL)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def render(goal, turns):
    """-> list of (prompt, target) rows, one per assistant turn"""
    ctx = f"<|user|>\n{goal}\nUse the tool calls  bash\\n<<<\\nCOMMAND\\n>>>END  and finish with  answer\\n<<<\\nANSWER\\n>>>END  (answer done for file tasks).\n<|assistant|>\n"
    rows = []
    for tool, arg, obs in turns:
        tgt = f"{tool}\n<<<\n{arg}\n>>>END"
        rows.append((ctx, tgt))
        ctx += tgt + "\n"
        if obs is not None:
            ctx += f"<|obs|>\n{obs.rstrip()}\n<|assistant|>\n"
    return rows


def build(a):
    os.makedirs(a.out, exist_ok=True); global HOLDOUT
    for split, n, base in (("train", a.n_train, 0), ("eval", a.n_eval, 10 ** 7)):
        eps = []; HOLDOUT = NOVEL if split == "train" else set()
        with ThreadPoolExecutor(8) as ex:
            for e in ex.map(build_episode, range(base, base + int(n * 1.3))):
                if e is not None and len(eps) < n:
                    eps.append(e)
        with open(os.path.join(a.out, split + ".jsonl"), "w") as f:
            for e in eps:
                if split == "train":
                    for p, t in render(e["goal"], e["turns"]):
                        f.write(json.dumps(dict(kind="bash", prompt=p, target=t)) + "\n")
                else:
                    f.write(json.dumps(e) + "\n")
        kinds = {}
        for e in eps:
            kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
        print(split, len(eps), kinds, flush=True)


def check(e, work_model, work_ref, answer):
    if e["kind"] == "answer":
        return normalize(answer) == normalize(sandbox(work_ref, e["ref"]))
    sandbox(work_ref, e["ref"])
    return snapshot(work_model) == snapshot(work_ref)


def eval_(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import x_code_edit as XE
    import torch
    a.body = a.body; a.rank = 16
    torch_, tok, m = XE.load_model(a, False)
    if a.adapter:
        from peft import LoraConfig, get_peft_model
        m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                           "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"]))
        s = torch.load(os.path.join(a.adapter, "state.pt"), map_location=a.device); m.load_state_dict(s["lora"], strict=False)
    m.eval(); torch.set_num_threads(a.threads)
    eps = [json.loads(l) for l in open(a.data)][:a.n]
    done = {json.loads(l)["seed"] for l in open(a.out)} if os.path.exists(a.out) else set()
    f = open(a.out, "a"); ok_n = 0; n = 0
    for e in eps:
        if e["seed"] in done:
            continue
        rng = random.Random(e["seed"]); wm = tempfile.mkdtemp(prefix="b2m_"); wr = tempfile.mkdtemp(prefix="b2r_")
        try:
            make_tree(rng, wm); make_tree(random.Random(e["seed"]), wr)
            ctx = render(e["goal"], [])[0][0] if False else None
            ctx = f"<|user|>\n{e['goal']}\nUse the tool calls  bash\\n<<<\\nCOMMAND\\n>>>END  and finish with  answer\\n<<<\\nANSWER\\n>>>END  (answer done for file tasks).\n<|assistant|>\n"
            log = []; answer = None
            for _ in range(a.max_calls):
                ids = tok(ctx, return_tensors="pt")["input_ids"].to(a.device)
                with torch.no_grad():
                    g = m.generate(ids, max_new_tokens=160, do_sample=False, stop_strings=[">>>END"], tokenizer=tok,
                                   eos_token_id=tok.eos_token_id)
                txt = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)
                mm = CALL_RE.match(txt.strip())
                if not mm:
                    log.append(("bad", txt[:200])); break
                tool, arg = mm.group(1), mm.group(2)
                if tool == "answer":
                    answer = arg; log.append(("answer", arg)); break
                obs = sandbox(wm, arg) if allowed(arg) else "refused: command not allowed offline\n"
                log.append(("bash", arg, obs[:300]))
                ctx += f"bash\n<<<\n{arg}\n>>>END\n<|obs|>\n{obs.rstrip()}\n<|assistant|>\n"
            ok = answer is not None and check(e, wm, wr, answer if e["kind"] == "answer" else "")
        finally:
            shutil.rmtree(wm, ignore_errors=True); shutil.rmtree(wr, ignore_errors=True)
        ok_n += ok; n += 1
        f.write(json.dumps(dict(seed=e["seed"], goal=e["goal"], kind=e["kind"], tag=e["tag"], novel=e["novel"], ok=bool(ok), log=log)) + "\n")
        f.flush()
    rows = [json.loads(l) for l in open(a.out)]
    by = {}
    for r in rows:
        by.setdefault(r["kind"], []).append(r["ok"]); by.setdefault("novel_type" if r["novel"] else "seen_type", []).append(r["ok"])
    print(json.dumps({"n": len(rows), "success": round(sum(r["ok"] for r in rows) / max(len(rows), 1), 3),
                      "by_kind": {k: round(sum(v) / len(v), 3) for k, v in by.items()}}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval"]); ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=6000); ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--data"); ap.add_argument("--adapter"); ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--body", default=os.path.expanduser("~/hf/Qwen3.5-0.8B")); ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=6); ap.add_argument("--max-calls", type=int, default=5)
    a = ap.parse_args()
    {"build": build, "eval": eval_}[a.cmd](a)


if __name__ == "__main__":
    main()
