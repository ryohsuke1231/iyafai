"""X-BASH3 (12-29): bash foundation for the 0.8B body. Design: docs/DESIGN_BASH3.md.

Tasks are typed operation graphs over random file trees; the truth is computed in Python (any command that gets it right is right);
gold bash is compiled from the graph with interchangeable spellings and is only kept if it reproduces the Python truth in the sandbox.
Held-out sets (never in training): adjacent op pairs (new combinations), the last phrasing template of every op (new phrasing),
and whole ops (new ops).

  python scripts/v9/x_bash3.py selftest
  python scripts/v9/x_bash3.py build --n-train 30000 --n-eval 200 --out artifacts/v9/bash3
  python scripts/v9/x_bash3.py eval --adapter DIR --data artifacts/v9/bash3/eval_combo.jsonl --out res.jsonl
"""
import argparse, collections, json, os, random, re, shutil, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from x_bash2 import sandbox, allowed, snapshot
CALL_RE = re.compile(r"^(bash|answer|done)\n<<<\n(.*?)\n?>>>END", re.S)

WORDS = ("apple banana cherry grape lemon mango peach pear plum kiwi lime fig melon berry olive onion carrot potato tomato pepper "
         "red blue green black white yellow orange purple gray pink alpha beta gamma delta omega north south east west").split()
CITIES = ["tokyo", "osaka", "kyoto", "nagoya", "sapporo", "fukuoka", "sendai", "kobe"]
STATUS = ["ok", "fail", "pending", "done"]
LEVELS = ["INFO", "WARN", "ERROR", "DEBUG"]
COLS = {"name": "word", "item": "word", "city": "cat", "status": "cat", "qty": "num", "price": "num", "score": "num",
        "weight": "num", "date": "date"}
DELIMS = {",": "comma", "\t": "tab", "|": "pipe"}
NEW_OPS = {"reverse", "longer_than", "nth"}
HOLD_PAIRS = {("filter", "most_freq"), ("sort_by", "last"), ("select", "count_distinct"), ("grep", "sum"),
              ("filter", "write"), ("grep_v", "max")}


# ---------------- environment ----------------
def q(s):
    return "'" + s.replace("'", "'\\''") + "'"


def dq(d):     # delimiter as a bash word
    return "$'\\t'" if d == "\t" else q(d)


def make_env(rng, work):
    env = {"tables": {}, "logs": {}, "texts": {}, "files": []}
    dirs = ["."] + rng.sample(["src", "logs", "data", "docs", "old", "notes", "reports"], rng.randint(1, 3))
    for d in dirs:
        os.makedirs(os.path.join(work, d), exist_ok=True)
    used = set()

    def fname(stem_pool, ext):
        while True:
            n = os.path.normpath(os.path.join(rng.choice(dirs), f"{rng.choice(stem_pool)}{rng.choice(['', '_' + str(rng.randint(1, 9))])}.{ext}"))
            if n not in used:
                used.add(n); return n
    for _ in range(rng.randint(1, 3)):                      # tables
        d = rng.choice(list(DELIMS)); ext = {",": "csv", "\t": "tsv", "|": "txt"}[d]
        cols = rng.sample([c for c in COLS if COLS[c] != "date"], rng.randint(3, 5))
        if not any(COLS[c] == "num" for c in cols):
            cols[-1] = rng.choice(["qty", "price", "score"]) if not {"qty", "price", "score"} & set(cols) else cols[-1]
        if rng.random() < .4:
            cols.insert(rng.randrange(len(cols) + 1), "date")
        rows = []
        for _ in range(rng.randint(6, 18)):
            r = []
            for c in cols:
                t = COLS[c]
                r.append(rng.choice(WORDS) if t == "word" else rng.choice(CITIES if c == "city" else STATUS) if t == "cat"
                         else str(rng.randint(1, 999 if c in ("price", "weight") else 99)) if t == "num" else f"2026-12-{rng.randint(1, 28):02d}")
            rows.append(r)
        p = fname(["sales", "stock", "orders", "people", "scores", "items", "report"], ext)
        env["tables"][p] = {"delim": d, "header": cols, "rows": rows}
        open(os.path.join(work, p), "w").write(d.join(cols) + "\n" + "".join(d.join(r) + "\n" for r in rows))
    for _ in range(rng.randint(0, 2)):                      # logs: date level item value (space separated, no header)
        rows = [[f"2026-12-{rng.randint(1, 28):02d}", rng.choice(LEVELS), rng.choice(WORDS), str(rng.randint(1, 500))] for _ in range(rng.randint(8, 25))]
        p = fname(["app", "server", "worker", "access", "sys"], "log")
        env["logs"][p] = rows
        open(os.path.join(work, p), "w").write("".join(" ".join(r) + "\n" for r in rows))
    for _ in range(rng.randint(1, 3)):                      # plain text
        lines = [" ".join(rng.choice(WORDS[:24]) for _ in range(rng.randint(1, 6))) for _ in range(rng.randint(4, 14))]
        p = fname(["notes", "todo", "words", "list", "memo", "draft"], rng.choice(["txt", "md"]))
        env["texts"][p] = lines
        open(os.path.join(work, p), "w").write("".join(l + "\n" for l in lines))
    for _ in range(rng.randint(0, 3)):                      # junk files for file-set tasks
        p = fname(["cache", "tmp", "old", "copy"], rng.choice(["tmp", "bak", "txt"]))
        open(os.path.join(work, p), "w").write(rng.choice(WORDS) + "\n")
    env["files"] = sorted(os.path.relpath(os.path.join(r, f), work) for r, _, fs in os.walk(work) for f in fs)
    return env


# ---------------- task graphs ----------------
# a task: {"src": {...}, "ops": [{"op":..}, ...], "sink": {"op":..}}; stream types: R (table rows), T (lines), F (file paths)
def sample_task(rng, env, ops_ok, phr):
    """phr: 'train' (templates 0-1) or 'held' (template 2) - stored per clause. returns task dict or None"""
    kind = rng.choices(["table", "log", "text", "files"], [4, 2, 2, 1.5])[0]
    if kind == "table" and env["tables"]:
        p = rng.choice(list(env["tables"])); t = env["tables"][p]; src = {"op": "table", "path": p}
        stream, cols = "R", t["header"]; rows = t["rows"]
    elif kind == "log" and env["logs"]:
        p = rng.choice(list(env["logs"])); src = {"op": "log", "path": p}; stream, cols = "R", ["date", "level", "item", "value"]
        rows = env["logs"][p]
    elif kind == "text" and env["texts"]:
        p = rng.choice(list(env["texts"])); src = {"op": "text", "path": p}; stream, cols, rows = "T", None, None
    elif kind == "files":
        src = {"op": "files", "ext": rng.choice(sorted({f.rsplit(".", 1)[-1] for f in env["files"]}))}; stream, cols, rows = "F", None, None
    else:
        return None
    ops = []; types = {c: COLS.get(c, "num" if c == "value" else "cat" if c == "level" else "word") for c in (cols or [])}
    if src["op"] == "log":
        types.update(date="date", level="cat", item="word", value="num")
    n_ops = rng.choice([0, 1, 1, 2, 2, 3])
    for _ in range(n_ops):
        cand = []
        if stream == "R":
            cand += ["filter", "sort_by", "head", "select"]
        elif stream == "T":
            cand += ["grep", "grep_v", "sort", "distinct", "head", "tail", "upper", "replace", "reverse", "longer_than"]
        cand = [c for c in cand if c in ops_ok]
        if not cand:
            break
        op = rng.choice(cand)
        if op == "filter":
            c = rng.choice([c for c in cols if types[c] in ("num", "cat")]); ci = cols.index(c)
            vals = [r[ci] for r in rows]
            if types[c] == "num":
                v = rng.choice(sorted(set(vals), key=int)); ops.append({"op": op, "col": c, "cmp": rng.choice([">", "<"]), "val": v})
            else:
                ops.append({"op": op, "col": c, "cmp": "==", "val": rng.choice(vals)})
        elif op == "sort_by":
            c = rng.choice([c for c in cols if types[c] in ("num", "word", "date")])
            ops.append({"op": op, "col": c, "num": types[c] == "num", "desc": rng.random() < .5})
        elif op in ("head", "tail"):
            ops.append({"op": op, "n": rng.randint(1, 5)})
        elif op == "select":
            ops.append({"op": op, "col": rng.choice(cols)}); stream = "T"; types = {"_": types[ops[-1]["col"]]}
        elif op in ("grep", "grep_v"):
            ops.append({"op": op, "w": rng.choice(WORDS[:24])})
        elif op == "sort":
            ops.append({"op": op, "num": types.get("_") == "num", "desc": rng.random() < .5})
        elif op == "replace":
            ops.append({"op": op, "a": rng.choice(WORDS[:24]), "b": rng.choice(WORDS[24:])})
        elif op == "longer_than":
            ops.append({"op": op, "n": rng.randint(10, 30)})
        else:
            ops.append({"op": op})
    # sink
    if stream == "R":
        sinks = ["count", "write"]
    elif stream == "T":
        sinks = ["count", "lines", "first", "last", "write", "count_distinct", "most_freq", "nth"]
        if types.get("_") == "num":
            sinks += ["sum", "max", "min"] * 2
    else:
        sinks = ["count", "lines", "copy_to", "move_to", "delete"]
    if src["op"] == "text" and not ops and rng.random() < .3:
        sinks.append("inplace")
    sinks = [s for s in sinks if s in ops_ok]
    if not sinks:
        return None
    sink = {"op": rng.choice(sinks)}
    if sink["op"] == "write":
        sink["out"] = rng.choice(["result.txt", "out.txt", "answer.txt", "selected.txt"])
    if sink["op"] in ("copy_to", "move_to"):
        sink["dir"] = rng.choice(["backup", "archive", "keep", "moved"])
    if sink["op"] == "nth":
        sink["n"] = rng.randint(2, 4)
    if sink["op"] == "inplace":
        sink.update(a=rng.choice(WORDS[:24]), b=rng.choice(WORDS[24:]))
    task = {"src": src, "ops": ops, "sink": sink, "cols": cols}
    task["lang"] = rng.choice(["en", "ja"]); task["tmpl"] = [rng.choice([0, 1]) if phr == "train" else 2 for _ in range(len(ops) + 2)]
    return task


def chain(task):
    return [task["src"]["op"]] + [o["op"] for o in task["ops"]] + [task["sink"]["op"]]


def pairs(task):
    c = chain(task)
    return set(zip(c, c[1:]))


# ---------------- truth (Python) ----------------
def C_sorted(lines):
    return sorted(lines, key=lambda s: s.encode())


def truth(env, task, work):
    """-> ('answer', text) or ('state', {path: content}); None if the task is degenerate"""
    s = task["src"]
    if s["op"] in ("table", "log"):
        if s["op"] == "table":
            t = env["tables"][s["path"]]; d = t["delim"]; cols = t["header"]; rows = [list(r) for r in t["rows"]]
        else:
            d = " "; cols = ["date", "level", "item", "value"]; rows = [list(r) for r in env["logs"][s["path"]]]
        stream = "R"; data = rows
    elif s["op"] == "text":
        stream = "T"; data = list(env["texts"][s["path"]]); d = None
    else:
        stream = "F"; data = sorted(f for f in env["files"] if f.rsplit(".", 1)[-1] == s["ext"]); d = None
    for o in task["ops"]:
        op = o["op"]
        if op == "filter":
            i = cols.index(o["col"])
            data = [r for r in data if (int(r[i]) > int(o["val"]) if o["cmp"] == ">" else int(r[i]) < int(o["val"]) if o["cmp"] == "<" else r[i] == o["val"])]
        elif op == "sort_by":
            i = cols.index(o["col"]); line = lambda r: d.join(r).encode()
            data = sorted(data, key=line)                     # GNU sort -kN,N[n]r: the last-resort whole-line compare stays ascending
            data = sorted(data, key=lambda r: (int(r[i]) if o["num"] else r[i].encode()), reverse=o["desc"])
        elif op == "head":
            data = data[:o["n"]]
        elif op == "tail":
            data = data[-o["n"]:]
        elif op == "select":
            data = [r[cols.index(o["col"])] for r in data]; stream = "T"
        elif op == "grep":
            data = [l for l in data if re.search(rf"\b{o['w']}\b", l)]
        elif op == "grep_v":
            data = [l for l in data if not re.search(rf"\b{o['w']}\b", l)]
        elif op == "sort":
            data = sorted(data, key=lambda l: ((int(l) if o["num"] else l.encode()), l.encode()), reverse=o["desc"])
        elif op == "distinct":
            data = C_sorted(set(data))
        elif op == "upper":
            data = [l.upper() for l in data]
        elif op == "replace":
            data = [re.sub(rf"\b{o['a']}\b", o["b"], l) for l in data]
        elif op == "reverse":
            data = data[::-1]
        elif op == "longer_than":
            data = [l for l in data if len(l) > o["n"]]
        if not data:
            return None
    if stream == "R":
        lines = [d.join(r) for r in data]
    else:
        lines = list(data)
    k = task["sink"]["op"]
    if k == "count":
        return ("answer", str(len(lines)))
    if k == "lines":
        return ("answer", "\n".join(lines)) if len(lines) <= 15 else None
    if k == "first":
        return ("answer", lines[0])
    if k == "last":
        return ("answer", lines[-1])
    if k == "nth":
        n = task["sink"]["n"]; return ("answer", lines[n - 1]) if len(lines) >= n else None
    if k in ("sum", "max", "min"):
        v = [int(x) for x in lines]; return ("answer", str({"sum": sum, "max": max, "min": min}[k](v)))
    if k == "count_distinct":
        return ("answer", str(len(set(lines))))
    if k == "most_freq":
        c = collections.Counter(lines); return ("answer", min(c, key=lambda x: (-c[x], x.encode())))
    snap = {p: open(os.path.join(work, p), "rb").read() for p in env["files"]}
    if k == "write":
        snap[task["sink"]["out"]] = ("\n".join(lines) + "\n").encode(); return ("state", snap)
    if k == "inplace":
        p = task["src"]["path"]; a, b = task["sink"]["a"], task["sink"]["b"]
        new = [re.sub(rf"\b{a}\b", b, l) for l in env["texts"][p]]
        if new == env["texts"][p]:
            return None
        snap[p] = ("\n".join(new) + "\n").encode(); return ("state", snap)
    if k in ("copy_to", "move_to", "delete"):
        for f in lines:
            if k != "delete" and os.path.dirname(f) == task["sink"]["dir"]:
                return None
            if k == "copy_to":
                snap[os.path.join(task["sink"]["dir"], os.path.basename(f))] = snap[f]
            elif k == "move_to":
                snap[os.path.join(task["sink"]["dir"], os.path.basename(f))] = snap.pop(f)
            else:
                snap.pop(f)
        if k != "delete" and len({os.path.basename(f) for f in lines}) < len(lines):
            return None                       # name clash inside the target dir
        return ("state", snap)
    raise ValueError(k)


# ---------------- gold bash (compiled, several spellings) ----------------
def compile_bash(env, task, rng):
    s = task["src"]; parts = []
    if s["op"] == "table":
        t = env["tables"][s["path"]]; d = t["delim"]; cols = t["header"]; parts.append(f"tail -n +2 {s['path']}")
    elif s["op"] == "log":
        d = " "; cols = ["date", "level", "item", "value"]; parts.append(None)   # filled below (cat or direct file arg)
    elif s["op"] == "text":
        d = None; parts.append(None)
    else:
        d = None; parts.append(rng.choice([f"find . -type f -name '*.{s['ext']}' | sed 's|^\\./||' | sort",
                                           f"find . -type f -name '*.{s['ext']}' -printf '%P\\n' | sort"]))
    path = s.get("path")
    for o in task["ops"]:
        op = o["op"]; dd = dq(d) if d else None
        if op == "filter":
            i = cols.index(o["col"]) + 1
            cond = f"${i}{o['cmp']}{o['val']}" if o["cmp"] != "==" else f"${i}==\"{o['val']}\""
            parts.append(f"awk -F{dd} '{cond}'")
        elif op == "sort_by":
            i = cols.index(o["col"]) + 1; fl = ("n" if o["num"] else "") + ("r" if o["desc"] else "")
            parts.append(f"sort -t{dd} -k{i},{i}{fl}")
        elif op == "head":
            parts.append(f"head -n {o['n']}")
        elif op == "tail":
            parts.append(f"tail -n {o['n']}")
        elif op == "select":
            i = cols.index(o["col"]) + 1
            parts.append(rng.choice([f"cut -d{dd} -f{i}", f"awk -F{dd} '{{print ${i}}}'"]) if d != " " else f"awk '{{print ${i}}}'")
            d = None
        elif op == "grep":
            parts.append(f"grep -w {o['w']}")
        elif op == "grep_v":
            parts.append(f"grep -vw {o['w']}")
        elif op == "sort":
            parts.append("sort" + (" -" + ("n" if o["num"] else "") + ("r" if o["desc"] else "") if (o["num"] or o["desc"]) else ""))
        elif op == "distinct":
            parts.append(rng.choice(["sort -u", "sort | uniq"]))
        elif op == "upper":
            parts.append(rng.choice(["tr a-z A-Z", "tr '[:lower:]' '[:upper:]'"]))
        elif op == "replace":
            parts.append(f"sed 's/\\b{o['a']}\\b/{o['b']}/g'")
        elif op == "reverse":
            parts.append("tac")
        elif op == "longer_than":
            parts.append(f"awk 'length($0)>{o['n']}'")
    k = task["sink"]; op = k["op"]
    tail = {"count": rng.choice(["wc -l"]), "lines": None, "first": "head -n 1", "last": "tail -n 1", "nth": f"sed -n '{k.get('n')}p'",
            "sum": "awk '{s+=$1} END{print s}'", "max": "sort -n | tail -n 1", "min": "sort -n | head -n 1",
            "count_distinct": "sort -u | wc -l", "most_freq": "sort | uniq -c | sort -k1,1nr -k2 | head -n 1 | sed 's/^ *[0-9]* //'"}
    if op in tail and tail[op]:
        parts.append(tail[op])
    # first stage: a file source can be the first command's argument
    if parts[0] is None:
        if len(parts) > 1 and rng.random() < .6 and "|" not in parts[1] and parts[1].split()[0] in ("grep", "awk", "sed", "sort", "head", "tail", "cut", "tac"):
            parts = [parts[1] + " " + path] + parts[2:]
        else:
            parts[0] = f"cat {path}"
    if op == "inplace":
        return f"sed -i 's/\\b{k['a']}\\b/{k['b']}/g' {path}"
    cmd = " | ".join(parts)
    if op == "write":
        cmd += f" > {k['out']}"
    elif op == "copy_to":
        cmd = f"mkdir -p {k['dir']} && " + cmd + f" | xargs -I{{}} cp {{}} {k['dir']}/"
    elif op == "move_to":
        cmd = f"mkdir -p {k['dir']} && " + cmd + f" | xargs -I{{}} mv {{}} {k['dir']}/"
    elif op == "delete":
        cmd = cmd + " | xargs rm -f"
    return cmd


# ---------------- task text ----------------
EN = {
    "table": ["Use the table {path}.", "The file {path} is a table with a header row.", "Look at the table in {path}."],
    "log": ["Use the log file {path} (each line: date, level, item, value).", "Read {path}; its lines are date, level, item and value.",
            "The log {path} has one entry per line: date level item value."],
    "text": ["Use the text file {path}.", "Take the lines of {path}.", "Work with the lines of {path}."],
    "files": ["Consider every file under the current directory with the extension .{ext} (paths without ./, sorted).",
              "Find all .{ext} files below the current directory (paths without ./, sorted).",
              "Take the list of .{ext} files anywhere under here (paths without ./, sorted)."],
    "filter": ["Keep only the rows where {col} {cmpw} {val}.", "Select rows whose {col} {cmpw} {val}.", "Drop every row unless its {col} {cmpw} {val}."],
    "sort_by": ["Sort the rows by {col} ({dirw}).", "Order the rows by {col}, {dirw}.", "Arrange the rows by their {col} values, {dirw}."],
    "head": ["Take the first {n}.", "Keep only the first {n}.", "Cut it down to the first {n}."],
    "tail": ["Take the last {n}.", "Keep only the last {n}.", "Cut it down to the last {n}."],
    "select": ["Take the {col} column.", "Extract the {col} values.", "Pull out just the {col} field."],
    "grep": ["Keep the lines containing the word {w}.", "Select lines with the word {w}.", "Filter to lines mentioning the word {w}."],
    "grep_v": ["Remove the lines containing the word {w}.", "Drop lines with the word {w}.", "Exclude every line that mentions the word {w}."],
    "sort": ["Sort them {dirw}.", "Put them in {dirw} order.", "Order the values {dirw}."],
    "distinct": ["Remove duplicates (sorted).", "Keep each distinct value once, sorted.", "Deduplicate them and sort."],
    "upper": ["Convert to upper case.", "Make everything upper case.", "Turn the text into capitals."],
    "replace": ["Replace the word {a} with {b}.", "Change every {a} into {b}.", "Substitute {b} for each {a}."],
    "reverse": ["Reverse the order of the lines.", "Flip the line order.", "Put the lines back to front."],
    "longer_than": ["Keep lines longer than {n} characters.", "Select lines with more than {n} characters.", "Drop lines of {n} characters or fewer."],
    "count": ["How many are there?", "Report the count.", "Tell me how many remain."],
    "lines": ["Print the result, one per line.", "Show the resulting lines.", "List what remains, one per line."],
    "first": ["Give the first one.", "What is the first line?", "Report only the top line."],
    "last": ["Give the last one.", "What is the last line?", "Report only the bottom line."],
    "nth": ["Give line number {n} of the result.", "What is the {n}th line?", "Report the line at position {n}."],
    "sum": ["What is their sum?", "Add them up.", "Report the total."],
    "max": ["What is the largest?", "Give the maximum.", "Report the biggest value."],
    "min": ["What is the smallest?", "Give the minimum.", "Report the lowest value."],
    "count_distinct": ["How many distinct values are there?", "Count the different values.", "Report the number of unique values."],
    "most_freq": ["Which value occurs most often? (ties: alphabetical first)", "Give the most frequent value (ties: alphabetical first).",
                  "Report the commonest value (ties: alphabetical first)."],
    "write": ["Save the result to {out}.", "Write the result into {out}.", "Store what remains in a new file {out}."],
    "inplace": ["Replace the word {a} with {b} in that file itself.", "Edit the file in place, changing {a} to {b}.", "Rewrite the file so every {a} becomes {b}."],
    "copy_to": ["Copy them into the directory {dir}.", "Put copies of them in {dir}/.", "Duplicate those files into a folder named {dir}."],
    "move_to": ["Move them into the directory {dir}.", "Relocate them to {dir}/.", "Shift those files into a folder named {dir}."],
    "delete": ["Delete them.", "Remove those files.", "Get rid of all of them."],
}
JA = {
    "table": ["表 {path} を使います。", "{path} は 1 行目が見出しの表です。", "{path} の表を見てください。"],
    "log": ["ログ {path} を使います（各行: 日付 レベル 品目 値）。", "{path} を読みます。各行は日付・レベル・品目・値です。", "ログ {path} は 1 行に 1 件（日付 レベル 品目 値）です。"],
    "text": ["テキストファイル {path} を使います。", "{path} の各行を取ります。", "{path} の行を対象にします。"],
    "files": ["今のディレクトリ以下の拡張子 .{ext} のファイルすべて（./ なしのパス、並べ替え済み）を対象にします。",
              ".{ext} のファイルを今の場所以下からすべて探します（./ なし、並べ替え済み）。", "ここより下にある .{ext} ファイルの一覧（./ なし、並べ替え済み）を取ります。"],
    "filter": ["{col} が {val} {cmpj} 行だけ残します。", "{col} が {val} {cmpj} 行を選びます。", "{col} が {val} {cmpj} 行以外は捨てます。"],
    "sort_by": ["{col} で並べ替えます（{dirj}）。", "{col} の{dirj}に並べます。", "行を {col} の値で{dirj}に並べ直します。"],
    "head": ["先頭の {n} 件を取ります。", "最初の {n} 件だけ残します。", "頭から {n} 件に絞ります。"],
    "tail": ["末尾の {n} 件を取ります。", "最後の {n} 件だけ残します。", "後ろから {n} 件に絞ります。"],
    "select": ["{col} 列を取り出します。", "{col} の値を抜き出します。", "{col} の欄だけにします。"],
    "grep": ["単語 {w} を含む行を残します。", "{w} という単語のある行を選びます。", "{w} が出てくる行だけにします。"],
    "grep_v": ["単語 {w} を含む行を除きます。", "{w} という単語のある行を消します。", "{w} が出てくる行は外します。"],
    "sort": ["{dirj}に並べます。", "{dirj}に並べ替えます。", "値を{dirj}に整列します。"],
    "distinct": ["重複を除きます（並べ替え済み）。", "同じ値は 1 つにまとめ、並べ替えます。", "重複をなくして整列します。"],
    "upper": ["大文字にします。", "すべて大文字に変えます。", "文字を大文字に直します。"],
    "replace": ["単語 {a} を {b} に置き換えます。", "{a} をすべて {b} に変えます。", "各 {a} を {b} で置換します。"],
    "reverse": ["行の順番を逆にします。", "行を逆順にします。", "行を後ろから並べ直します。"],
    "longer_than": ["{n} 文字より長い行を残します。", "{n} 文字を超える行を選びます。", "{n} 文字以下の行は捨てます。"],
    "count": ["いくつありますか。", "件数を答えてください。", "残った数を教えてください。"],
    "lines": ["結果を 1 行ずつ出してください。", "結果の行を示してください。", "残ったものを 1 行ずつ並べてください。"],
    "first": ["最初の 1 つを答えてください。", "1 行目は何ですか。", "先頭の行だけ答えてください。"],
    "last": ["最後の 1 つを答えてください。", "最終行は何ですか。", "末尾の行だけ答えてください。"],
    "nth": ["結果の {n} 行目を答えてください。", "{n} 行目は何ですか。", "{n} 番目の行を答えてください。"],
    "sum": ["合計はいくつですか。", "足し合わせてください。", "総和を答えてください。"],
    "max": ["最大値は何ですか。", "一番大きい値を答えてください。", "最も大きい値はどれですか。"],
    "min": ["最小値は何ですか。", "一番小さい値を答えてください。", "最も小さい値はどれですか。"],
    "count_distinct": ["異なる値はいくつありますか。", "値の種類を数えてください。", "重複を除いた数を答えてください。"],
    "most_freq": ["最も多く出る値は何ですか（同数ならアルファベット順で先）。", "最頻値を答えてください（同数ならアルファベット順で先）。",
                  "一番よく出てくる値はどれですか（同数ならアルファベット順で先）。"],
    "write": ["結果を {out} に保存してください。", "結果を {out} に書き出してください。", "残ったものを新しいファイル {out} に入れてください。"],
    "inplace": ["そのファイル自体で単語 {a} を {b} に置き換えてください。", "ファイルを直接編集して {a} を {b} に変えてください。", "ファイルを書き換えて、{a} をすべて {b} にしてください。"],
    "copy_to": ["それらをディレクトリ {dir} にコピーしてください。", "{dir}/ に複製を置いてください。", "そのファイルを {dir} というフォルダに複写してください。"],
    "move_to": ["それらをディレクトリ {dir} に移動してください。", "{dir}/ へ移してください。", "そのファイルを {dir} というフォルダに移し替えてください。"],
    "delete": ["それらを削除してください。", "それらのファイルを消してください。", "全部取り除いてください。"],
}


def describe(task):
    L = EN if task["lang"] == "en" else JA; out = []
    steps = [task["src"]] + task["ops"] + [task["sink"]]
    for st, ti in zip(steps, task["tmpl"]):
        f = dict(st)
        if st["op"] == "filter":
            f["cmpw"] = {">": "is greater than", "<": "is less than", "==": "equals"}[st["cmp"]]
            f["cmpj"] = {">": "より大きい", "<": "より小さい", "==": "と等しい"}[st["cmp"]]
        if st["op"] in ("sort_by", "sort"):
            f["dirw"] = ("largest first" if st["desc"] else "smallest first") if st.get("num") else ("Z to A" if st["desc"] else "A to Z")
            f["dirj"] = ("大きい順" if st["desc"] else "小さい順") if st.get("num") else ("逆アルファベット順" if st["desc"] else "アルファベット順")
        out.append(L[st["op"]][ti].format(**f))
    return " ".join(out) if task["lang"] == "en" else "".join(out)


# ---------------- episodes ----------------
PROMPT = ("<|user|>\n{goal}\nTools: run shell commands with  bash\\n<<<\\nCOMMANDS\\n>>>END  (you see the terminal output). "
          "Finish with  answer\\n<<<\\nANSWER\\n>>>END  if a value was asked, otherwise  done\\n<<<\\n\\n>>>END .\n<|assistant|>\n")


def norm(s):
    return "\n".join(l.rstrip() for l in s.strip().splitlines())


def check_answer(kind, truth_v, answer, work):
    if kind == "answer":
        return answer is not None and norm(answer) == norm(truth_v)
    snap = {p: v for p, v in snapshot(work).items()}
    return snap.keys() == truth_v.keys() and all(norm(snap[p].decode(errors="replace")) == norm(truth_v[p].decode(errors="replace")) for p in snap)


def mutate(cmd, rng):
    """a plausible mistake: off-by-one field, missing numeric flag, wrong delimiter, wrong path"""
    muts = []
    m = re.search(r"(-f|\$|-k)(\d+)", cmd)
    if m:
        n = int(m.group(2)); muts.append(cmd[:m.start(2)] + str(n + 1 if n == 1 or rng.random() < .5 else n - 1) + cmd[m.end(2):])
    if "sort -n" in cmd or re.search(r"-k\d+,\d+n", cmd):
        muts.append(cmd.replace("sort -n", "sort", 1) if "sort -n" in cmd else re.sub(r"(-k\d+,\d+)n", r"\1", cmd, 1))
    if "-F" in cmd or "-d" in cmd or "-t" in cmd:
        muts.append(re.sub(r"(-[Fdt])('[^']*'|\$'\\t')", r"\1' '", cmd, 1))
    pm = re.search(r"[\w/.-]+\.(csv|tsv|txt|log|md)", cmd)
    if pm:
        p = pm.group(0); muts.append(cmd.replace(p, os.path.basename(p) if "/" in p else "data/" + p, 1))
    return rng.choice(muts) if muts else None


def build_episode(seed, ops_ok, phr, need_pair=None, forbid_pairs=HOLD_PAIRS, fix_p=0.25):
    rng = random.Random(seed); work = tempfile.mkdtemp(prefix="b3_")
    try:
        env = make_env(rng, work)
        for _ in range(40):
            task = sample_task(rng, env, ops_ok, phr)
            if task is None:
                continue
            pr = pairs(task)
            if forbid_pairs and pr & forbid_pairs:
                continue
            if need_pair and not (pr & need_pair):
                continue
            tv = truth(env, task, work)
            if tv is not None:
                break
        else:
            return None
        kind, val = tv
        if kind == "answer" and len(val) > 400:
            return None
        gold = compile_bash(env, task, rng)
        # verify the gold command against the Python truth on a fresh copy of the tree
        wv = tempfile.mkdtemp(prefix="b3v_"); shutil.rmtree(wv); shutil.copytree(work, wv)
        out = sandbox(wv, gold)
        ok = check_answer(kind, val, out, wv) if kind == "answer" else check_answer(kind, val, None, wv)
        shutil.rmtree(wv, ignore_errors=True)
        ep = dict(seed=seed, task=task, goal=describe(task), kind=kind, gold=gold, gold_ok=bool(ok), chain=chain(task))
        if not ok:
            return ep           # selftest counts these; build drops them
        turns = []
        s = task["src"]
        look = (f"head -n 3 {s['path']}" if s["op"] in ("table", "log") else f"head -n 5 {s['path']}" if s["op"] == "text" else "find . -type f")
        if rng.random() < .85:
            turns.append(("bash", look, sandbox(work, look)))
        if rng.random() < fix_p:
            bad = mutate(gold, rng)
            if bad:
                wb = tempfile.mkdtemp(prefix="b3b_"); shutil.rmtree(wb); shutil.copytree(work, wb)
                bo = sandbox(wb, bad); bad_ok = check_answer(kind, val, bo, wb) if kind == "answer" else check_answer(kind, val, None, wb)
                shutil.rmtree(wb, ignore_errors=True)
                if not bad_ok and kind == "answer":    # state mistakes would change the tree; keep them for answer tasks only
                    turns.append(("bash", bad, sandbox(work, bad)))
                    ep["fix"] = True
        out = sandbox(work, gold)
        turns.append(("bash", gold, out))
        turns.append(("answer", norm(out), None) if kind == "answer" else ("done", "", None))
        ep["turns"] = turns
        return ep
    finally:
        shutil.rmtree(work, ignore_errors=True)


def render(goal, turns):
    ctx = PROMPT.format(goal=goal); rows = []
    for tool, arg, obs in turns:
        tgt = f"{tool}\n<<<\n{arg}\n>>>END"; rows.append((ctx, tgt)); ctx += tgt + "\n"
        if obs is not None:
            ctx += f"<|obs|>\n{obs.rstrip()}\n<|assistant|>\n"
    return rows


ALL_OPS = {"filter", "sort_by", "head", "tail", "select", "grep", "grep_v", "sort", "distinct", "upper", "replace", "reverse", "longer_than",
           "count", "lines", "first", "last", "nth", "sum", "max", "min", "count_distinct", "most_freq", "write", "inplace", "copy_to", "move_to", "delete"}
TRAIN_OPS = ALL_OPS - NEW_OPS


def episodes(n, base, **kw):
    out = []
    with ThreadPoolExecutor(12) as ex:
        for e in ex.map(lambda s: build_episode(s, **kw), range(base, base + int(n * 2))):
            if e is not None and e["gold_ok"] and len(out) < n:
                out.append(e)
    return out


def build(a):
    os.makedirs(a.out, exist_ok=True)
    sets = {"train": dict(n=a.n_train, base=0, ops_ok=TRAIN_OPS, phr="train"),
            "eval_seen": dict(n=a.n_eval, base=10 ** 7, ops_ok=TRAIN_OPS, phr="train", fix_p=0),
            "eval_combo": dict(n=a.n_eval, base=2 * 10 ** 7, ops_ok=TRAIN_OPS, phr="train", need_pair=HOLD_PAIRS, forbid_pairs=None, fix_p=0),
            "eval_phrase": dict(n=a.n_eval, base=3 * 10 ** 7, ops_ok=TRAIN_OPS, phr="held", fix_p=0),
            "eval_newop": dict(n=a.n_eval, base=4 * 10 ** 7, ops_ok=ALL_OPS, phr="train", need_pair={p for p in
                               [(x, y) for x in ALL_OPS | {"table", "log", "text", "files"} for y in NEW_OPS] + [(x, y) for x in NEW_OPS for y in ALL_OPS]}, fix_p=0)}
    for name, kw in sets.items():
        eps = episodes(**kw)
        if name == "train":   # leakage guards
            assert not any(set(zip(e["chain"], e["chain"][1:])) & HOLD_PAIRS for e in eps)
            assert not any(set(e["chain"]) & NEW_OPS for e in eps)
            assert not any(2 in e["task"]["tmpl"] for e in eps)
            with open(os.path.join(a.out, "train.jsonl"), "w") as f:
                for e in eps:
                    for p, t in render(e["goal"], e["turns"]):
                        f.write(json.dumps(dict(kind="bash", prompt=p, target=t), ensure_ascii=False) + "\n")
            json.dump([dict(goal=e["goal"], chain=e["chain"], fix=e.get("fix", False)) for e in eps[:2000]],
                      open(os.path.join(a.out, "train_meta.json"), "w"), ensure_ascii=False)
        else:
            with open(os.path.join(a.out, name + ".jsonl"), "w") as f:
                for e in eps:
                    f.write(json.dumps({k: e[k] for k in ("seed", "goal", "kind", "gold", "chain", "task")}, ensure_ascii=False) + "\n")
        st = collections.Counter(len(e["chain"]) for e in eps); fx = sum(e.get("fix", False) for e in eps)
        print(name, len(eps), "chain lengths", dict(sorted(st.items())), "fix", fx, flush=True)


# ---------------- closed-loop evaluation ----------------
def run_episode(e, policy, max_calls=6):
    """policy(ctx) -> assistant text. rebuilds the tree from the seed; returns (ok, log)"""
    rng = random.Random(e["seed"]); work = tempfile.mkdtemp(prefix="b3e_")
    try:
        env = make_env(rng, work)
        tv = truth(env, e["task"], work)
        ctx = PROMPT.format(goal=e["goal"]); log = []; answer = None
        for _ in range(max_calls):
            txt = policy(ctx, e)
            mm = CALL_RE.match(txt.strip())
            if not mm:
                log.append(("bad", txt[:200])); break
            tool, arg = mm.group(1), mm.group(2)
            if tool in ("answer", "done"):
                answer = arg; log.append((tool, arg)); break
            obs = sandbox(work, arg) if allowed(arg) else "refused: command not allowed offline\n"
            log.append(("bash", arg, obs[:300])); ctx += f"bash\n<<<\n{arg}\n>>>END\n<|obs|>\n{obs.rstrip()}\n<|assistant|>\n"
        ok = answer is not None and tv is not None and (check_answer("answer", tv[1], answer, work) if tv[0] == "answer" else check_answer("state", tv[1], None, work))
        return bool(ok), log
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_episode_native(e, m, max_calls=6):
    """the integrated model (iyafai runtime) in the native <tool_call> format; the final assistant text is the answer"""
    import iyafai_format as F
    rng = random.Random(e["seed"]); work = tempfile.mkdtemp(prefix="b3n_")
    try:
        env = make_env(rng, work)
        tv = truth(env, e["task"], work)
        def execute(name, params):
            if name != "bash" or "command" not in params:
                return f"error: unknown tool {name}"
            c = params["command"]; return sandbox(work, c) if allowed(c) else "refused: command not allowed offline\n"
        final, _, log = F.run_agent(m.tok, [{"role": "user", "content": e["goal"]}], lambda p: m.generate(p, 300), execute, max_calls)
        ok = tv is not None and (check_answer("answer", tv[1], final, work) if tv[0] == "answer" else check_answer("state", tv[1], None, work))
        return bool(ok), log
    finally:
        shutil.rmtree(work, ignore_errors=True)


def gold_policy(ctx, e):
    if "<|obs|>" not in ctx:
        return f"bash\n<<<\n{e['gold']}\n>>>END"
    obs = ctx.rsplit("<|obs|>\n", 1)[1].rsplit("\n<|assistant|>", 1)[0]
    return f"answer\n<<<\n{norm(obs)}\n>>>END" if e["kind"] == "answer" else "done\n<<<\n\n>>>END"


def giveup_policy(ctx, e):
    return "bash\n<<<\nls\n>>>END" if "<|obs|>" not in ctx else "answer\n<<<\n0\n>>>END"


def selftest(a):
    # 1. compiled gold == python truth over many tasks (all ops)
    n = 0; bad = []
    with ThreadPoolExecutor(12) as ex:
        for e in ex.map(lambda s: build_episode(s, ALL_OPS, "train", forbid_pairs=None, fix_p=0.5), range(900000, 900000 + a.n)):
            if e is None:
                continue
            n += 1
            if not e["gold_ok"]:
                bad.append(e)
    print(f"gold==truth {n - len(bad)}/{n}")
    for e in bad[:8]:
        print("  MISMATCH", e["chain"], e["gold"])
    # 2. leakage guards on a small build
    tr = episodes(300, 0, ops_ok=TRAIN_OPS, phr="train")
    assert not any(set(zip(e["chain"], e["chain"][1:])) & HOLD_PAIRS for e in tr) and not any(set(e["chain"]) & NEW_OPS for e in tr)
    assert not any(2 in e["task"]["tmpl"] for e in tr)
    fx = [e for e in tr if e.get("fix")]
    print(f"leakage ok; train sample 300, fix episodes {len(fx)}")
    # 3. render/parse round trip
    for e in tr[:50]:
        for p, t in render(e["goal"], e["turns"]):
            assert CALL_RE.match(t), t
    # 4. evaluator: gold policy 1.0, give-up policy ~0
    ev = episodes(60, 2 * 10 ** 7, ops_ok=TRAIN_OPS, phr="train", need_pair=HOLD_PAIRS, forbid_pairs=None, fix_p=0)
    g = sum(run_episode(e, gold_policy)[0] for e in ev); z = sum(run_episode(e, giveup_policy)[0] for e in ev)
    print(f"eval harness: gold {g}/{len(ev)}  give-up {z}/{len(ev)}")
    # 5. examples + distribution
    for e in tr[:3] + fx[:2]:
        print("----", e["chain"]); print(e["goal"]); [print("  >", t[0], t[1][:120]) for t in e["turns"]]
    c = collections.Counter(x for e in tr for x in e["chain"]); print("op counts", dict(c.most_common()))
    print("chain len", dict(sorted(collections.Counter(len(e["chain"]) for e in tr).items())), "lang", collections.Counter(e["task"]["lang"] for e in tr))


def eval_(a):
    import torch
    import x_code_edit as XE
    if a.bundle:
        from iyafai import Iyafai
        m = Iyafai(a.bundle, draft=False, threads=a.threads); tok = None
    else:
        a.rank = 16; torch_, tok, m = XE.load_model(a, False)
    if a.adapter and not a.bundle:
        from peft import LoraConfig, get_peft_model
        m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                           "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"]))
        s = torch.load(os.path.join(a.adapter, "state.pt"), map_location=a.device); m.load_state_dict(s["lora"], strict=False)
    if not a.bundle:
        m.eval(); torch.set_num_threads(a.threads)

    def policy(ctx, e):
        ids = tok(ctx, return_tensors="pt")["input_ids"].to(a.device)
        with torch.no_grad():
            g = m.generate(ids, max_new_tokens=200, do_sample=False, stop_strings=[">>>END"], tokenizer=tok, eos_token_id=tok.eos_token_id)
        return tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)
    eps = [json.loads(l) for l in open(a.data)][:a.n]
    done = {json.loads(l)["seed"] for l in open(a.out)} if os.path.exists(a.out) else set()
    with open(a.out, "a") as f:
        for e in eps:
            if e["seed"] in done:
                continue
            ok, log = run_episode_native(e, m) if a.bundle else run_episode(e, policy)
            f.write(json.dumps(dict(seed=e["seed"], chain=e["chain"], ok=ok, log=log), ensure_ascii=False) + "\n"); f.flush()
    rows = [json.loads(l) for l in open(a.out)]
    print(json.dumps({"n": len(rows), "success": round(sum(r["ok"] for r in rows) / max(1, len(rows)), 3)}))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["selftest", "build", "eval"])
    ap.add_argument("--out"); ap.add_argument("--n", type=int, default=2000); ap.add_argument("--n-train", type=int, default=30000)
    ap.add_argument("--n-eval", type=int, default=200); ap.add_argument("--data"); ap.add_argument("--adapter"); ap.add_argument("--bundle")
    ap.add_argument("--body", default=os.path.expanduser("~/hf/Qwen3.5-0.8B")); ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args(); {"selftest": selftest, "build": build, "eval": eval_}[a.cmd](a)


if __name__ == "__main__":
    main()
