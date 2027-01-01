"""X-CODE-EDIT (12-26): can the model create and edit real program files with native tools?

Tools (plain text the model writes; the runtime applies them to sol.py only, never executes them as shell):
  write_file sol.py\n<<<\n...code...\n>>>END
  str_replace sol.py\n<<<\n...old lines...\n===\n...new lines...\n>>>END      (old text must occur exactly once)

Tasks, all from MBPP (CC-BY-4.0; train+validation+prompt = train, test = held-out problems):
  fix     buggy sol.py (one AST mutation of the reference: comparison/arith/bool op swap, constant +-1, dropped not) and
          the failing test output -> str_replace that repairs it. The gold edit is the inverse mutation (no teacher).
  create  problem text + tests -> write_file with a working solution (reference code).
  add     sol.py holds a solution to problem A; asked to add problem B's function -> str_replace that appends it.
Every mutant is checked: the reference passes, the mutant fails (python run in a bwrap sandbox, K6 only).

Subcommands
  build  (K6)  : make train/eval jsonl
  train  (GPU) : LoRA SFT of Qwen3.5-0.8B on the assistant part, optional --copy (pointer mixture head, X-COPY)
  gen    (GPU) : greedy generation for an eval file (base model gets a one-shot example)
  score  (K6)  : apply the tool calls to sol.py and run the tests in bwrap -> pass rates by kind
"""
import argparse, ast, glob, json, os, random, re, subprocess, sys, tempfile, time

MBPP = "~/.cache/huggingface/datasets/google-research-datasets___mbpp/full/0.0.0/*/mbpp-%s.arrow"


# ---------------- sandbox ----------------
def run_tests(code, tests, setup="", timeout=6):
    """run code + asserts with python3 inside bwrap (no network, read-only /usr, empty home). -> (ok, short message)"""
    prog = setup + "\n" + code + "\n\n" + "\n".join(tests) + "\nprint('ALL_PASS')\n"
    with tempfile.TemporaryDirectory() as td:
        open(os.path.join(td, "t.py"), "w").write(prog)
        try:
            r = subprocess.run(["bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", "/usr", "/usr",
                                "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                                "--proc", "/proc", "--dev", "/dev", "--ro-bind", td, "/w", "--chdir", "/w",
                                "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
                                "prlimit", "--as=1000000000", "--cpu=5", "/usr/bin/python3", "-I", "t.py"],
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "Timeout"
    if "ALL_PASS" in r.stdout:
        return True, ""
    err = [l for l in r.stderr.strip().splitlines() if l.strip() and not set(l.strip()) <= set("^~ ")
           and not l.lstrip().startswith(("File ", "Traceback"))]
    return False, ("\n".join(err[-3:]) if err else "no output")[:400]


# ---------------- data ----------------
def load_mbpp(split):
    import pyarrow as pa
    rows = []
    for s in split.split(","):
        f = glob.glob(MBPP % s)[0]
        rows += pa.ipc.open_stream(open(f, "rb")).read_all().to_pylist()
    for r in rows:
        r["code"] = r["code"].replace("\r\n", "\n").replace("\r", "\n").expandtabs(4).rstrip() + "\n"
        r["code"] = "\n".join(l.rstrip() for l in r["code"].split("\n"))
    return rows


SYM = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=", ast.Add: "+", ast.Sub: "-",
       ast.Mult: "*", ast.FloorDiv: "//", ast.Mod: "%", ast.And: "and", ast.Or: "or"}
SWAPS = {"<": "<=", "<=": "<", ">": ">=", ">=": ">", "==": "!=", "!=": "==", "+": "-", "-": "+", "*": "+", "//": "%", "%": "//",
         "and": "or", "or": "and"}


def mutants(code):
    """single-line textual mutations of the reference (only the operator/literal text changes, spacing kept, so the bug's
    position is not given away by formatting). yields (original_line, buggy_line, line_index)"""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    lines = code.split("\n"); out = []

    def gap_swap(line, a_end, b_start, sym):
        gap = line[a_end:b_start]
        m = list(re.finditer(r"(?<![<>=!/*%+\-])" + re.escape(sym) + r"(?![<>=/*%+\-])", gap)) if not sym.isalpha() else \
            list(re.finditer(r"\b" + sym + r"\b", gap))
        if len(m) != 1:
            return None
        return line[:a_end] + gap[:m[0].start()] + SWAPS[sym] + gap[m[0].end():] + line[b_start:]
    for node in ast.walk(tree):
        if not hasattr(node, "lineno") or node.lineno != getattr(node, "end_lineno", -1):
            continue
        li = node.lineno - 1; line = lines[li]
        if not line.isascii():
            continue
        news = []
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in SYM:
            news.append(gap_swap(line, node.left.end_col_offset, node.comparators[0].col_offset, SYM[type(node.ops[0])]))
        elif isinstance(node, ast.BinOp) and type(node.op) in SYM:
            news.append(gap_swap(line, node.left.end_col_offset, node.right.col_offset, SYM[type(node.op)]))
        elif isinstance(node, ast.BoolOp) and type(node.op) in SYM and len(node.values) == 2:
            news.append(gap_swap(line, node.values[0].end_col_offset, node.values[1].col_offset, SYM[type(node.op)]))
        elif isinstance(node, ast.Constant) and type(node.value) is int and not isinstance(node.value, bool):
            seg = line[node.col_offset:node.end_col_offset]
            if seg.isdigit():
                for v in (node.value + 1, node.value - 1):
                    if v >= 0:
                        news.append(line[:node.col_offset] + str(v) + line[node.end_col_offset:])
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            seg = line[node.col_offset:node.operand.col_offset]
            if re.fullmatch(r"not\s+", seg):
                news.append(line[:node.col_offset] + line[node.operand.col_offset:])
        for nl in news:
            if nl and nl != line:
                out.append((line, nl, li))
    return out


def fence(s):
    return s.rstrip("\n")


def prompt_fix(p, buggy, err):
    return (f"<|user|>\nFix the bug in sol.py so that the tests pass. Use one tool call.\nProblem: {p['text']}\n"
            f"--- sol.py ---\n{fence(buggy)}\n--- tests ---\n" + "\n".join(p["test_list"]) +
            f"\n--- test output ---\n{err}\n<|assistant|>\n")


def prompt_create(p):
    return (f"<|user|>\nCreate sol.py that solves the problem and passes the tests. Use one tool call.\nProblem: {p['text']}\n"
            f"--- tests ---\n" + "\n".join(p["test_list"]) + "\n<|assistant|>\n")


def prompt_add(pa_, pb):
    return (f"<|user|>\nAdd a function to sol.py (keep the existing code) so that the new tests pass. Use one tool call.\n"
            f"New problem: {pb['text']}\n--- sol.py ---\n{fence(pa_['code'])}\n--- new tests ---\n" + "\n".join(pb["test_list"]) +
            "\n<|assistant|>\n")


def tool_write(code):
    return f"write_file sol.py\n<<<\n{fence(code)}\n>>>END\n"


def tool_replace(old, new):
    return f"str_replace sol.py\n<<<\n{old}\n===\n{new}\n>>>END\n"


def build(a):
    rng = random.Random(a.seed)
    for split, name, per in ((a.train_split, "train", a.per), ("test", "eval", 1)):
        probs = load_mbpp(split)
        good = [p for p in probs if run_tests(p["code"], p["test_list"], p["test_setup_code"])[0]]
        print(f"{name}: {len(good)}/{len(probs)} references pass", flush=True)
        out = []
        for p in good:
            ms = mutants(p["code"]); rng.shuffle(ms); k = 0
            for fixed, new, li in ms:
                if k >= per:
                    break
                lines = p["code"].split("\n")
                lines[li] = new; buggy = "\n".join(lines)
                if lines.count(new) != 1:
                    continue
                ok, err = run_tests(buggy, p["test_list"], p["test_setup_code"])
                if ok:
                    continue
                lines[li] = fixed
                if not run_tests("\n".join(lines), p["test_list"], p["test_setup_code"])[0]:
                    continue
                # the edit context: the mutated line plus its neighbours when the line alone is too short to be unique-looking
                out.append(dict(kind="fix", tid=p["task_id"], prompt=prompt_fix(p, buggy, err), target=tool_replace(new, fixed),
                                before=buggy, tests=p["test_list"], setup=p["test_setup_code"])); k += 1
            out.append(dict(kind="create", tid=p["task_id"], prompt=prompt_create(p), target=tool_write(p["code"]),
                            before="", tests=p["test_list"], setup=p["test_setup_code"]))
            q = rng.choice(good)
            if q is not p:
                last = fence(p["code"]).split("\n")[-1]
                if p["code"].split("\n").count(last) == 1:
                    out.append(dict(kind="add", tid=p["task_id"], prompt=prompt_add(p, q),
                                    target=tool_replace(last, last + "\n\n" + fence(q["code"])), before=p["code"],
                                    tests=q["test_list"] + p["test_list"], setup=p["test_setup_code"] + "\n" + q["test_setup_code"]))
        rng.shuffle(out)
        path = os.path.join(a.out, f"{name}.jsonl")
        with open(path, "w") as f:
            for e in out:
                f.write(json.dumps(e) + "\n")
        print(name, {k: sum(e["kind"] == k for e in out) for k in ("fix", "create", "add")}, "->", path, flush=True)
        # oracle: gold targets must pass
        bad = sum(not apply_and_test(e, e["target"])[0] for e in out[:a.check])
        print(f"oracle check {name}: {min(a.check, len(out)) - bad}/{min(a.check, len(out))} gold edits pass", flush=True)


# ---------------- applying tool calls ----------------
def parse_tool(text):
    m = re.match(r"\s*(write_file|str_replace) sol\.py\n<<<\n(.*?)\n>>>END", text, re.S)
    if not m:
        return None
    if m.group(1) == "write_file":
        return ("write", m.group(2))
    if "\n===\n" not in m.group(2):
        return None
    old, new = m.group(2).split("\n===\n", 1)
    return ("replace", old, new)


def apply_tool(before, t):
    if t is None:
        return None, "no tool call"
    if t[0] == "write":
        return t[1] + "\n", ""
    n = before.count(t[1])
    if n != 1:
        return None, f"old text found {n} times"
    return before.replace(t[1], t[2], 1), ""


def apply_and_test(e, text):
    code, why = apply_tool(e["before"], parse_tool(text))
    if code is None:
        return False, why
    ok, msg = run_tests(code, e["tests"], e["setup"])
    return ok, "tests fail" if not ok else ""


def build_oci(a):
    """R1 problems without gold in training: OpenCodeInstruct (CC-BY-4.0) problems whose tests all pass; only the problem text and
    tests are used (their solutions only to check the tests are consistent). Decontaminated against MBPP/HumanEval by function name
    and 8-gram overlap of the problem text."""
    import pyarrow.parquet as pq
    t = pq.read_table(a.oci).to_pylist()
    rng = random.Random(a.seed); rng.shuffle(t)
    evtxt = [p["text"].lower() for p in load_mbpp("test")]
    evnames = set(re.findall(r"assert\s+(\w+)\(", " ".join(" ".join(p["test_list"]) for p in load_mbpp("test"))))
    try:
        import pyarrow.parquet as pq2
        he = pq2.read_table("data/data/bench/humaneval.parquet").to_pylist()
        evtxt += [h["prompt"].lower() for h in he]; evnames |= {h["entry_point"] for h in he}
    except Exception as ex:
        print("humaneval decontam skipped:", ex)
    grams = set()
    for x in evtxt:
        w = re.findall(r"\w+", x); grams |= {" ".join(w[i:i + 12]) for i in range(len(w) - 11)}
    out, drop = [], {"contam": 0, "shape": 0, "tests": 0}
    for r in t:
        if len(out) >= a.n_oci:
            break
        if r["average_test_score"] != 1.0 or len(r["input"]) > 1400:
            continue
        tests = [u.strip() for u in json.loads(r["unit_tests"])]
        if len(tests) < 3 or not all(u.startswith("assert ") and "\n" not in u for u in tests):
            drop["shape"] += 1; continue
        names = set(re.findall(r"assert\s+(\w+)\(", " ".join(tests)))
        w = re.findall(r"\w+", r["input"].lower())
        if names & evnames or any(" ".join(w[i:i + 12]) in grams for i in range(len(w) - 11)):
            drop["contam"] += 1; continue
        m = re.search(r"```python\n(.*?)```", r["output"], re.S)
        if not m or not run_tests(m.group(1), tests)[0]:
            drop["tests"] += 1; continue
        prob = re.sub(r"\n{3,}", "\n\n", r["input"].strip())
        p = {"text": prob, "test_list": tests[:3]}
        out.append(dict(kind="create", tid="oci_" + r["id"][:10], prompt=prompt_create(p), target="", before="", tests=tests,
                        setup=""))
    with open(a.out, "w") as f:
        for e in out:
            f.write(json.dumps(e) + "\n")
    print("oci create tasks", len(out), "dropped", drop, "->", a.out, flush=True)


def build_sft2(a):
    """public code SFT data (user 12-27): OpenCodeInstruct (CC-BY-4.0; solutions + tests by open-weight Qwen2.5-Coder-32B) rows whose
    tests all pass, decontaminated vs MBPP test / HumanEval and excluding the R1 shard; converted into the same tool tasks
    (create = write_file with the solution, fix = one mutation of the solution, add = append to an MBPP train file). All checked in bwrap."""
    import pyarrow.parquet as pq
    from concurrent.futures import ThreadPoolExecutor
    evtxt = [p["text"].lower() for p in load_mbpp("test")]
    evnames = set(re.findall(r"assert\s+(\w+)\(", " ".join(" ".join(p["test_list"]) for p in load_mbpp("test"))))
    he = pq.read_table("data/data/bench/humaneval.parquet").to_pylist()
    evtxt += [h["prompt"].lower() for h in he]; evnames |= {h["entry_point"] for h in he}
    grams = set()
    for x in evtxt:
        w = re.findall(r"\w+", x); grams |= {" ".join(w[i:i + 12]) for i in range(len(w) - 11)}
    cands = []
    for f in sorted(glob.glob(a.oci_dir + "/train-000[0-4]*-of-00050.parquet"))[:a.shards]:
        for r in pq.read_table(f, columns=["id", "input", "output", "unit_tests", "average_test_score"]).to_pylist():
            if r["average_test_score"] != 1.0 or len(r["input"]) > 1400 or len(r["output"]) > 3000:
                continue
            tests = [u.strip() for u in json.loads(r["unit_tests"])]
            if len(tests) < 3 or not all(u.startswith("assert ") and "\n" not in u for u in tests):
                continue
            m = re.search(r"```python\n(.*?)```", r["output"], re.S)
            if not m or not m.group(1).isascii():
                continue
            names = set(re.findall(r"assert\s+(\w+)\(", " ".join(tests)))
            w = re.findall(r"\w+", r["input"].lower())
            if names & evnames or any(" ".join(w[i:i + 12]) in grams for i in range(len(w) - 11)):
                continue
            code = "\n".join(l.rstrip() for l in m.group(1).expandtabs(4).rstrip().split("\n")) + "\n"
            cands.append(dict(task_id="oci_" + r["id"][:10], text=re.sub(r"\n{3,}", "\n\n", r["input"].strip()), code=code,
                              test_list=tests, test_setup_code=""))
            if len(cands) >= a.n_sft * 2:
                break
        if len(cands) >= a.n_sft * 2:
            break
    print("candidates", len(cands), flush=True)
    mb = [p for p in load_mbpp("train,validation,prompt")]

    def one(i):
        p = cands[i]; rng = random.Random(a.seed * 100003 + i); out = []
        if not run_tests(p["code"], p["test_list"])[0]:
            return out
        vis = dict(p, test_list=p["test_list"][:3])
        out.append(dict(kind="create", tid=p["task_id"], prompt=prompt_create(vis), target=tool_write(p["code"]), before="",
                        tests=p["test_list"], setup=""))
        ms = mutants(p["code"]); rng.shuffle(ms)
        for fixed, new, li in ms[:6]:
            lines = p["code"].split("\n"); lines[li] = new; buggy = "\n".join(lines)
            if lines.count(new) != 1:
                continue
            ok, err = run_tests(buggy, p["test_list"])
            if ok:
                continue
            out.append(dict(kind="fix", tid=p["task_id"], prompt=prompt_fix(vis, buggy, err), target=tool_replace(new, fixed),
                            before=buggy, tests=p["test_list"], setup="")); break
        if rng.random() < 0.4:
            q = rng.choice(mb); last = fence(q["code"]).split("\n")[-1]
            if q["code"].split("\n").count(last) == 1:
                out.append(dict(kind="add", tid=p["task_id"], prompt=prompt_add(q, vis),
                                target=tool_replace(last, last + "\n\n" + fence(p["code"])), before=q["code"],
                                tests=p["test_list"] + q["test_list"], setup=q["test_setup_code"]))
        return out
    rows = []
    with ThreadPoolExecutor(8) as ex:
        for k, o in enumerate(ex.map(one, range(len(cands)))):
            rows += o
            if k % 2000 == 0:
                print("processed", k, "rows", len(rows), flush=True)
            if sum(r["kind"] == "create" for r in rows) >= a.n_sft:
                break
    gold = [json.loads(l) for l in open(os.path.join(os.path.dirname(a.out), "train.jsonl"))]
    allr = rows + gold; random.Random(1).shuffle(allr)
    with open(a.out, "w") as f:
        for r in allr:
            f.write(json.dumps(r) + "\n")
    print("sft2", {k: sum(r["kind"] == k for r in rows) for k in ("fix", "create", "add")}, "+ MBPP gold", len(gold), "->", a.out, flush=True)


def r1data(a):
    """R1: keep own sampled outputs that pass the tests (bwrap), dedupe per prompt, merge with the gold train set"""
    rows = [json.loads(l) for l in open(a.gen)]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda r: apply_and_test(r, r["output"])[0], rows))
    keep, seen, solved = [], set(), {}
    for r, ok in zip(rows, res):
        solved.setdefault((r["kind"], r["i"]), []).append(ok)
        key = (r["i"], r["output"].strip())
        if ok and key not in seen:
            seen.add(key); out = r["output"].rstrip()
            out = out if out.endswith(">>>END") else out + "\n>>>END"
            keep.append(dict(kind=r["kind"], tid=r["tid"], prompt=r["prompt"], target=out + "\n", before=r["before"],
                             tests=r["tests"], setup=r["setup"], src="own"))
    by = {}
    for (k, _), v in solved.items():
        d = by.setdefault(k, [0, 0, 0]); d[0] += 1; d[1] += any(v); d[2] += 0 < sum(v) < len(v)
    print(json.dumps({k: dict(prompts=v[0], solved_any=round(v[1] / v[0], 3), mixed=round(v[2] / v[0], 3)) for k, v in by.items()}),
          "own successes", len(keep), flush=True)
    gold = [json.loads(l) for l in open(a.base_train)]
    allr = gold + keep; random.Random(0).shuffle(allr)
    with open(a.out, "w") as f:
        for r in allr:
            f.write(json.dumps(r) + "\n")
    print("wrote", a.out, len(allr), flush=True)


def score(a):
    rows = [json.loads(l) for l in open(a.gen)]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda r: apply_and_test(r, r["output"]), rows))
    by = {}
    for r, (ok, why) in zip(rows, res):
        d = by.setdefault(r["kind"], {"n": 0, "pass": 0, "why": {}}); d["n"] += 1; d["pass"] += ok
        if not ok:
            d["why"][why] = d["why"].get(why, 0) + 1
    summ = {k: dict(n=v["n"], pass_rate=round(v["pass"] / v["n"], 3), fails=v["why"]) for k, v in sorted(by.items())}
    tot = sum(v["n"] for v in by.values()); summ["all"] = round(sum(v["pass"] for v in by.values()) / max(tot, 1), 3)
    print(json.dumps(dict(gen=a.gen, **summ)), flush=True)


# ---------------- model ----------------
def load_model(a, train):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.body)
    m = AutoModelForCausalLM.from_pretrained(a.body, dtype=torch.bfloat16).to(a.device)
    m.config.use_cache = not train
    return torch, tok, m


class CopyHead:
    """X-COPY pointer mixture on the final hidden states: p(y) = g p_gen(y) + (1-g) sum_s a_ts [x_s = y]"""
    def __init__(self, torch, d, dev):
        nn = torch.nn
        self.cq, self.ck, self.cg = nn.Linear(d, 128).to(dev), nn.Linear(d, 128).to(dev), nn.Linear(d, 1).to(dev)
        nn.init.zeros_(self.cg.weight); nn.init.constant_(self.cg.bias, 2.0)

    def params(self):
        return [*self.cq.parameters(), *self.ck.parameters(), *self.cg.parameters()]

    def state(self):
        return {k: getattr(self, k).state_dict() for k in ("cq", "ck", "cg")}

    def load(self, s):
        for k in ("cq", "ck", "cg"):
            getattr(self, k).load_state_dict(s[k])

    def scores(self, torch, h):
        q, k = self.cq(h.float()), self.ck(h.float())
        return q @ k.transpose(1, 2) / q.shape[-1] ** 0.5


def train(a):
    torch, tok, m = load_model(a, True)
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    try:
        sys.path.insert(0, os.path.expanduser("~/iyafai/src")); from shiki import softstart; softstart.ramp()
    except Exception as ex:
        print("softstart skipped:", ex)
    m.gradient_checkpointing_enable(); m.enable_input_require_grads()
    m = get_peft_model(m, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                                                     "in_proj_qkv", "in_proj_z", "out_proj"]))
    rows = [json.loads(l) for l in open(a.data)]
    rows = [r for r in rows if r["kind"] in a.kinds.split(",")]
    exs = []
    aux = set(a.aux.split(",")) if a.aux else set()
    import bisect
    for r in rows:
        if a.fulltok:   # X-CODE-AUX arms: tokenize prompt+target once (offsets for the aux labels); same for the plain arm
            full = r["prompt"] + r["target"]; enc = tok(full, return_offsets_mapping=True)
            ids = enc["input_ids"] + ([] if r.get("noeos") else [tok.eos_token_id]); st = [o[0] for o in enc["offset_mapping"]]
            if len(ids) > a.seq:
                continue
            c2t = lambda c: max(0, bisect.bisect_right(st, c) - 1)
            plen = bisect.bisect_left(st, len(r["prompt"]))
            ptr = [(c2t(q), c2t(t)) for q, t, g in r.get("ptr", []) if "ptr" in aux] if "ptr" in aux else []
            ptr = [(q, t) for q, t in ptr if t < q]
            val = [(c2t(c), v) for c, v in r.get("val", [])] if "val" in aux else []
            exs.append((ids[:plen], ids[plen:], ptr, val))
        else:
            # noeos: the target was cut (e.g. a self-generated answer that hit max_new) -> no end-of-turn token is learned for it
            p = tok(r["prompt"])["input_ids"]; t = tok(r["target"])["input_ids"] + ([] if r.get("noeos") else [tok.eos_token_id])
            if len(p) + len(t) <= a.seq:
                exs.append((p, t, [], []))
    print(f"train examples {len(exs)}/{len(rows)}  aux {sorted(aux)}  ptr {sum(len(e[2]) for e in exs)}  val {sum(len(e[3]) for e in exs)}",
          flush=True)
    d = m.get_input_embeddings().weight.shape[1]
    axh = None
    if aux:
        nn_ = torch.nn
        axh = nn_.ModuleDict(dict(pq=nn_.Linear(d, 128), pk=nn_.Linear(d, 128), pv=nn_.Linear(d, 132))).to(a.device)
    ch = CopyHead(torch, d, a.device) if a.copy else None
    params = [p for p in m.parameters() if p.requires_grad] + (ch.params() if ch else []) + (list(axh.parameters()) if axh else [])
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    os.makedirs(a.out, exist_ok=True)
    ck = os.path.join(a.out, "state.pt"); step = 0
    if os.path.exists(ck):
        s = torch.load(ck, map_location=a.device)
        m.load_state_dict(s["lora"], strict=False); opt.load_state_dict(s["opt"]); step = s["step"]
        if ch: ch.load(s["copy"])
        if axh is not None and s.get("aux"): axh.load_state_dict(s["aux"])
        print("resumed at", step, flush=True)
    rng = random.Random(a.seed + step); total = a.epochs * len(exs) // a.batch
    t0 = time.time(); last_save = time.time(); stop = [False]
    import signal; signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))

    def save():
        torch.save(dict(lora={k: v for k, v in m.state_dict().items() if "lora_" in k}, opt=opt.state_dict(), step=step,
                        copy=ch.state() if ch else None, aux=axh.state_dict() if axh is not None else None), ck + ".tmp")
        os.replace(ck + ".tmp", ck)
    m.train(); run = 0.0
    from torch.utils.checkpoint import checkpoint as ckpt_fn
    CE_CHUNK = 256; W_out = m.get_output_embeddings().weight; ooms = 0; skipped = [0]
    def _ce_chunk(hc, w, yc):
        lg = (hc @ w.T).float()
        return (torch.logsumexp(lg, -1) - lg.gather(-1, yc[..., None]).squeeze(-1)).sum()
    while step < total and not stop[0]:
        oom_step = False
        lr = a.lr * min(1, (step + 1) / 30) * (0.1 + 0.9 * (1 - step / total))
        for g in opt.param_groups: g["lr"] = lr
        loss_acc = 0.0
        aux_acc = [0.0, 0.0]
        for p, t, ptr, val in rng.sample(exs, a.batch):
            x = torch.tensor([p + t[:-1]], device=a.device); y = torch.tensor([p[1:] + t], device=a.device)
            msk = torch.zeros_like(y, dtype=torch.bool); msk[0, len(p) - 1:] = True
            if not ch and axh is None:   # 12-29: CE over target positions only, in checkpointed chunks (248k vocab: a 2k-token target
                # would hold 2 GB of fp32 logits + their grad; chunks keep ~0.25 GB and recompute logits in backward)
                try:
                    with torch.autocast(a.device.split(":")[0], dtype=torch.bfloat16):
                        out = m(input_ids=x, logits_to_keep=1, output_hidden_states=True)
                        h = out.hidden_states[-1][:, -len(t):]; yt = y[:, -len(t):]
                        nll_sum = sum(ckpt_fn(_ce_chunk, h[:, i:i + CE_CHUNK], W_out, yt[:, i:i + CE_CHUNK], use_reentrant=False)
                                      for i in range(0, len(t), CE_CHUNK))
                    loss = nll_sum / len(t) / a.batch; loss.backward(); loss_acc += loss.item(); ooms = 0
                except RuntimeError as e:   # rare spikes (the worker's desktop shares the 8 GB): drop this step, retry later
                    if "out of memory" not in str(e): raise
                    out = h = loss = nll_sum = None; opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                    ooms += 1; skipped[0] += 1; print(f"OOM at step {step} (len {len(p) + len(t)}), skipped {skipped[0]}", flush=True)
                    if ooms >= 20: raise
                    time.sleep(10); oom_step = True; break
                continue
            with torch.autocast(a.device.split(":")[0], dtype=torch.bfloat16):
                out = m(input_ids=x, output_hidden_states=True)
            lsm = torch.log_softmax(out.logits.float(), -1)
            nll = -lsm.gather(-1, y[..., None]).squeeze(-1)
            if ch:
                h = out.hidden_states[-1]; T = x.shape[1]
                sc = ch.scores(torch, h).masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1), float("-inf"))
                pc = (sc.softmax(-1) * (x[:, None, :] == y[:, :, None])).sum(-1)
                gl = ch.cg(h.float()).squeeze(-1)
                nll = -torch.logaddexp(F.logsigmoid(gl) - nll, F.logsigmoid(-gl) + torch.log(pc + 1e-12))
            loss = nll[msk].mean() / a.batch
            if axh is not None and (ptr or val):
                h = out.hidden_states[-1][0].float()
                if ptr:   # B/D: from the query token, point to the bound / buggy position (earlier tokens only)
                    qi = torch.tensor([q for q, _ in ptr], device=a.device); ti = torch.tensor([t for _, t in ptr], device=a.device)
                    sc = axh["pq"](h[qi]) @ axh["pk"](h).T / 128 ** 0.5
                    sc = sc.masked_fill(torch.arange(h.shape[0], device=a.device)[None, :] >= qi[:, None], float("-inf"))
                    lp = F.cross_entropy(sc, ti); loss = loss + a.aux_w * lp / a.batch; aux_acc[0] += lp.item() / a.batch
                if val:   # A: value produced by the line, read at its last token
                    vi = torch.tensor([c for c, _ in val], device=a.device); vt = torch.tensor([v for _, v in val], device=a.device)
                    lv = F.cross_entropy(axh["pv"](h[vi]), vt); loss = loss + a.aux_w * lv / a.batch; aux_acc[1] += lv.item() / a.batch
            loss.backward(); loss_acc += loss.item()
        if oom_step: continue
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); step += 1
        run = 0.98 * run + 0.02 * loss_acc if step > 1 else loss_acc
        if step % 25 == 0:
            print(f"step {step}/{total} loss {run:.4f} aux ptr {aux_acc[0]:.3f} val {aux_acc[1]:.3f} {(time.time() - t0) / 25:.2f}s/step",
                  flush=True); t0 = time.time()
        if time.time() - last_save > 300:
            save(); last_save = time.time()
    save()
    if stop[0]:
        print("SIGTERM: saved", flush=True); sys.exit(143)
    open(os.path.join(a.out, "train.done"), "w").write("ok\n")


ONESHOT = None


def gen(a):
    torch, tok, m = load_model(a, False)
    ch = None
    if a.adapter:
        from peft import LoraConfig, get_peft_model
        m = get_peft_model(m, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                           "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"]))
        s = torch.load(os.path.join(a.adapter, "state.pt"), map_location=a.device)
        miss = m.load_state_dict(s["lora"], strict=False)
        print("loaded adapter step", s["step"], "unexpected", len(miss.unexpected_keys), flush=True)
        if s.get("copy"):
            ch = CopyHead(torch, m.get_input_embeddings().weight.shape[1], a.device); ch.load(s["copy"])
    m.eval()
    rows = [json.loads(l) for l in open(a.data)]
    rows = [r for r in rows if r["kind"] in a.kinds.split(",")][:a.n]
    shots = {}
    if a.oneshot:   # base model: one solved example of the same kind from the train file
        for l in open(a.oneshot):
            r = json.loads(l); shots.setdefault(r["kind"], r["prompt"] + r["target"] + "\n")
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["i"] for l in open(a.out)}
    f = open(a.out, "a")
    if ch is None and a.k == 1 and a.gen_batch > 1:   # batched greedy decoding (left padding). NOT exact for Qwen3.5: conv1d/gated-delta see the pad tokens (K6 test 12-27: 2 of 4 outputs differ) -> do not compare with batch-1 numbers
        tok.padding_side = "left"
        todo = [(i, r) for i, r in enumerate(rows) if i not in done]
        todo.sort(key=lambda ir: len(ir[1]["prompt"]))
        for b in range(0, len(todo), a.gen_batch):
            chunk = todo[b:b + a.gen_batch]
            enc = tok([shots.get(r["kind"], "") + r["prompt"] for _, r in chunk], return_tensors="pt", padding=True).to(a.device)
            with torch.no_grad():
                g = m.generate(**enc, max_new_tokens=a.max_new, do_sample=False, eos_token_id=tok.eos_token_id,
                               pad_token_id=tok.pad_token_id or tok.eos_token_id, stop_strings=[">>>END"], tokenizer=tok)
            for j, (i, r) in enumerate(chunk):
                text = tok.decode(g[j, enc["input_ids"].shape[1]:].tolist(), skip_special_tokens=True)
                k = text.find(">>>END")
                text = text[:k + 6] if k >= 0 else text
                f.write(json.dumps(dict(i=i, s=0, kind=r["kind"], tid=r["tid"], before=r["before"], tests=r["tests"], setup=r["setup"],
                                        prompt=r["prompt"], output=text)) + "\n")
            f.flush(); print("gen", b + len(chunk), len(todo), flush=True)
        open(a.out + ".done", "w").write("ok\n"); return
    for i, r in enumerate(rows):
        if i in done:
            continue
        ids = tok(shots.get(r["kind"], "") + r["prompt"], return_tensors="pt")["input_ids"].to(a.device)
        out = []
        with torch.no_grad():
            if ch is None and a.k > 1:   # R1 (expert iteration): k samples per prompt, scored later on K6
                g = m.generate(ids.repeat(a.k, 1), max_new_tokens=a.max_new, do_sample=True, temperature=a.temp, top_p=0.95,
                               eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id, stop_strings=[">>>END"], tokenizer=tok)
                outs = [tok.decode(g[j, ids.shape[1]:].tolist(), skip_special_tokens=True) for j in range(a.k)]
            elif ch is None:
                g = m.generate(ids, max_new_tokens=a.max_new, do_sample=False, eos_token_id=tok.eos_token_id,
                               stop_strings=[">>>END"], tokenizer=tok)
                out = g[0, ids.shape[1]:].tolist()
            else:   # copy mixture needs the full prefix's hidden states each step (no cache; short outputs)
                x = ids
                for _ in range(a.max_new):
                    o = m(input_ids=x, output_hidden_states=True, logits_to_keep=1)   # full-length logits OOM'd at T~1400 (248k vocab)
                    h = o.hidden_states[-1]
                    pg = torch.softmax(o.logits[0, -1].float(), -1)
                    att = ch.scores(torch, h)[0, -1].softmax(-1)
                    pc = torch.zeros_like(pg).scatter_add_(0, x[0], att)
                    gg = torch.sigmoid(ch.cg(h[0, -1].float()))
                    nxt = int((gg * pg + (1 - gg) * pc).argmax())
                    out.append(nxt); x = torch.cat([x, torch.tensor([[nxt]], device=a.device)], 1)
                    if nxt == tok.eos_token_id or tok.decode(out[-4:]).endswith(">>>END"):
                        break
        texts = outs if (ch is None and a.k > 1) else [tok.decode(out, skip_special_tokens=True)]
        for j, text in enumerate(texts):
            f.write(json.dumps(dict(i=i, s=j, kind=r["kind"], tid=r["tid"], before=r["before"], tests=r["tests"], setup=r["setup"],
                                    prompt=r["prompt"], output=text)) + "\n")
        f.flush()
        if i % 25 == 0:
            print("gen", i, len(rows), flush=True)
    open(a.out + ".done", "w").write("ok\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "train", "gen", "score", "r1data", "build_oci", "build_sft2"])
    ap.add_argument("--oci-dir", default="data/data/progdocs/hf/nvidia__OpenCodeInstruct/data")
    ap.add_argument("--shards", type=int, default=6); ap.add_argument("--n-sft", type=int, default=20000)
    ap.add_argument("--oci", default="data/data/oci/train-00049-of-00050.parquet"); ap.add_argument("--n-oci", type=int, default=1200)
    ap.add_argument("--out", default="artifacts/v9/xcode")
    ap.add_argument("--train-split", default="train,validation,prompt")
    ap.add_argument("--per", type=int, default=6)
    ap.add_argument("--check", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--body", default=os.path.expanduser("~/hf/Qwen3.5-0.8B"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data")
    ap.add_argument("--kinds", default="fix,create,add")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--aux", default="", help="X-CODE-AUX losses: ptr (B def-use + D bug line), val (A execution values)")
    ap.add_argument("--aux-w", type=float, default=0.3); ap.add_argument("--fulltok", action="store_true")
    ap.add_argument("--adapter")
    ap.add_argument("--oneshot")
    ap.add_argument("--n", type=int, default=10 ** 9)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--gen")
    ap.add_argument("--k", type=int, default=1); ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--gen-batch", type=int, default=1)
    ap.add_argument("--base-train", help="r1data: gold train file to merge with own successes")
    a = ap.parse_args()
    if a.cmd == "build":
        os.makedirs(a.out, exist_ok=True); build(a)
    else:
        {"train": train, "gen": gen, "score": score, "r1data": r1data, "build_oci": build_oci, "build_sft2": build_sft2}[a.cmd](a)


if __name__ == "__main__":
    main()
