"""X-CODE-AUX (12-27, user approved A/B/C/D): structure labels for code training, used as auxiliary losses (training only).

  B  def-use graph pointer: at each use of a name, point to the token where that name was last bound (assignment / def / arg / import).
  D  bug localization pointer: for fix tasks, from the last prompt token point to the start of the buggy line in the shown sol.py.
  A  execution state: run the solution + tests under sys.settrace in bwrap; at the end of each line, the value it produced
     (first execution, small int / bool / None -> 132 classes).
  C  synthetic programs: random straight-line functions (X-TRACE generator style) with the returned value as the answer.

All offsets are character offsets into prompt+target. `x_code_edit.py train --aux ptr,val` turns them into token losses.

  python scripts/v9/x_code_aux.py annotate --inp artifacts/v9/xcode/train_sft2.jsonl --n 10000 --out artifacts/v9/xcode/aux10k.jsonl
  python scripts/v9/x_code_aux.py synth --n 2000 --out artifacts/v9/xcode/synth2k.jsonl
"""
import argparse, ast, json, os, random, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x_code_edit as XE  # noqa: E402

NVAL = 132   # ints -64..64 -> 0..128, True 129, False 130, None 131


def vclass(v):
    if v is True:
        return 129
    if v is False:
        return 130
    if v is None:
        return 131
    if type(v) is int and -64 <= v <= 64:
        return v + 64
    return -1


def line_starts(code):
    st = [0]
    for ln in code.split("\n"):
        st.append(st[-1] + len(ln) + 1)
    return st


def defuse_pairs(code):
    """[(use_char, def_char)] inside code (ASCII); most recent textual binding of the same name before the use"""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    ls = line_starts(code); ev = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            ev.append((ls[n.lineno - 1] + n.col_offset, n.id, isinstance(n.ctx, (ast.Store, ast.Del))))
        elif isinstance(n, ast.arg):
            ev.append((ls[n.lineno - 1] + n.col_offset, n.arg, True))
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            line = code.split("\n")[n.lineno - 1]; m = re.search(r"\b(def|class)\s+(" + re.escape(n.name) + r")\b", line)
            if m:
                ev.append((ls[n.lineno - 1] + m.start(2), n.name, True))
        elif isinstance(n, ast.alias):
            nm = (n.asname or n.name).split(".")[0]
            if hasattr(n, "lineno"):
                line = code.split("\n")[n.lineno - 1]; m = re.search(r"\b" + re.escape(nm) + r"\b", line[n.col_offset:])
                if m:
                    ev.append((ls[n.lineno - 1] + n.col_offset + m.start(), nm, True))
    ev.sort(); last = {}; out = []
    for off, name, is_def in ev:
        if is_def:
            last[name] = off
        elif name in last and last[name] < off:
            out.append((off, last[name]))
    return out


TRACER = r'''
import sys, json
SRC = open("s.py").read(); TESTS = open("t.py").read()
rec = {}; prev = {}
def vc(v):
    if v is True: return 129
    if v is False: return 130
    if v is None: return 131
    if type(v) is int and -64 <= v <= 64: return v + 64
    return -1
def snap(fr):
    return {k: v for k, v in fr.f_locals.items() if (type(v) in (int, bool) or v is None) and not k.startswith("__")}
def local(fr, ev, arg):
    if ev in ("line", "return"):
        st = prev.get(id(fr))
        if st is not None:
            l1, s0 = st; s1 = snap(fr)
            ch = sorted(k for k in s1 if k not in s0 or s0[k] != s1[k] or type(s0[k]) is not type(s1[k]))
            if ch and l1 not in rec:
                c = vc(s1[ch[0]])
                if c >= 0: rec[l1] = c
        prev[id(fr)] = (fr.f_lineno, snap(fr)) if ev == "line" else None
    return local
def glob(fr, ev, arg):
    if fr.f_code.co_filename != "<sol>": return None
    return local(fr, ev, arg)
g = {"__name__": "sol"}
sys.settrace(glob)
try:
    exec(compile(SRC, "<sol>", "exec"), g)
    exec(TESTS, g)
except BaseException:
    pass
sys.settrace(None)
print("@@" + json.dumps(rec))
'''


def trace_values(code, tests, setup=""):
    """{line_index(0-based in code): value class} for the first execution of each line, run in bwrap"""
    with tempfile.TemporaryDirectory() as td:
        open(os.path.join(td, "s.py"), "w").write(code); open(os.path.join(td, "t.py"), "w").write(setup + "\n" + "\n".join(tests))
        open(os.path.join(td, "tr.py"), "w").write(TRACER)
        try:
            r = subprocess.run(["bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", "/usr", "/usr",
                                "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                                "--proc", "/proc", "--dev", "/dev", "--ro-bind", td, "/w", "--chdir", "/w",
                                "prlimit", "--as=1000000000", "--cpu=5", "/usr/bin/python3", "-I", "tr.py"],
                               capture_output=True, text=True, timeout=8)
        except subprocess.TimeoutExpired:
            return {}
    m = re.search(r"@@(\{.*\})", r.stdout)
    return {int(k) - 1: v for k, v in json.loads(m.group(1)).items()} if m else {}


def code_spans(r):
    """[(code, base_char, run_tests?)] where code text sits in prompt+target"""
    full = r["prompt"] + r["target"]; out = []
    if r["kind"] == "create":
        m = re.match(r"write_file sol\.py\n<<<\n(.*?)\n>>>END", r["target"], re.S)
        if m:
            out.append((m.group(1) + "\n", len(r["prompt"]) + m.start(1), True))
    else:
        i = r["prompt"].find("--- sol.py ---\n")
        if i >= 0:
            code = r["before"].rstrip("\n") + "\n"; j = r["prompt"].find(code.rstrip("\n"), i)
            if j >= 0:
                out.append((code, j, False))
        if r["kind"] == "add":
            m = re.search(r"\n===\n.*?\n\n(.*?)\n>>>END", r["target"], re.S)
            if m:
                out.append((m.group(1) + "\n", len(r["prompt"]) + m.start(1), True))
    return out, full


def annotate_row(r):
    spans, full = code_spans(r)
    ptr, val = [], []
    for code, base, runit in spans:
        for u, d in defuse_pairs(code):
            ptr.append([base + u, base + d, "B"])
        if runit:
            # tests reference the solution's functions; for add rows the earlier file code is needed too
            pre = r["before"] if r["kind"] == "add" else ""
            tv = trace_values(pre + "\n" + code if pre else code, r["tests"], r.get("setup", ""))
            off = len((pre + "\n").split("\n")) - 1 if pre else 0
            ls = line_starts(code); lines = code.split("\n")
            for li, c in tv.items():
                li -= off
                if 0 <= li < len(lines) and lines[li].strip():
                    val.append([base + ls[li] + len(lines[li]) - 1, c])     # last char of the line
    if r["kind"] == "fix":
        m = re.match(r"str_replace sol\.py\n<<<\n(.*?)\n===\n", r["target"], re.S)
        i = r["prompt"].find("--- sol.py ---\n")
        if m and i >= 0:
            j = r["prompt"].find(m.group(1), i)
            if j >= 0:
                ptr.append([len(r["prompt"]) - 1, j, "D"])
    for q, t, _ in ptr:
        assert 0 <= t < q < len(full)
    return dict(r, ptr=ptr, val=val)


def annotate(a):
    rows = [json.loads(l) for l in open(a.inp)]
    rng = random.Random(a.seed); rng.shuffle(rows); rows = rows[:a.n]
    with ThreadPoolExecutor(8) as ex:
        out = list(ex.map(annotate_row, rows))
    st = {"ptrB": sum(sum(p[2] == "B" for p in r["ptr"]) for r in out), "ptrD": sum(sum(p[2] == "D" for p in r["ptr"]) for r in out),
          "val": sum(len(r["val"]) for r in out), "rows_with_val": sum(bool(r["val"]) for r in out)}
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print("annotated", len(out), st, "->", a.out, flush=True)


# ---------------- C: synthetic programs ----------------
def synth_program(rng):
    names = rng.sample(["a", "b", "c", "x", "y", "n", "s", "t", "k", "m", "total", "count", "acc", "val", "res", "tmp"], 4)
    args = names[:2]; body = []; env = {}
    for v in args:
        env[v] = rng.randint(0, 20)
    for _ in range(rng.randint(2, 7)):
        v = rng.choice(names); known = [n for n in names if n in env]
        w, u = rng.choice(known), rng.choice(known); c = rng.randint(1, 9)
        op = rng.choice(["set", "add", "sub", "mul", "mod", "max", "if", "loop"])
        if op == "set":
            body.append(f"{v} = {w} + {c}")
        elif op == "add":
            body.append(f"{v} = {w} + {u}")
        elif op == "sub":
            body.append(f"{v} = {w} - {u}")
        elif op == "mul":
            body.append(f"{v} = {w} * {rng.randint(2, 4)}")
        elif op == "mod":
            body.append(f"{v} = {w} % {rng.randint(2, 7)}")
        elif op == "max":
            body.append(f"{v} = max({w}, {u})")
        elif op == "if":
            body.append(f"if {w} > {c}:\n        {v} = {u} - {c}\n    else:\n        {v} = {u} + {c}")
        else:
            body.append(f"{v} = 0\n    for i in range(min({w}, 6)):\n        {v} += i")
        env[v] = 0
    q = rng.choice([n for n in names if n in env])
    src = f"def f({', '.join(args)}):\n    " + "\n    ".join(body) + f"\n    return {q}\n"
    call = f"f({rng.randint(0, 20)}, {rng.randint(0, 20)})"
    g = {}
    try:
        exec(src, g); out = eval(call, g)      # our own generated code only
    except Exception:
        return None
    if not (type(out) is int and -999 <= out <= 999):
        return None
    return src, call, out


def synth(a):
    rng = random.Random(a.seed); rows = []
    while len(rows) < a.n:
        s = synth_program(rng)
        if s is None:
            continue
        src, call, out = s
        prompt = f"<|user|>\nWhat does {call} return? Answer with the value only.\n--- sol.py ---\n{src.rstrip()}\n<|assistant|>\n"
        rows.append(dict(kind="synth", tid=f"syn{len(rows)}", prompt=prompt, target=f"{out}\n", before=src, tests=[], setup=""))
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("synth", len(rows), "->", a.out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["annotate", "synth"])
    ap.add_argument("--inp"); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"annotate": annotate, "synth": synth}[a.cmd](a)


if __name__ == "__main__":
    main()
