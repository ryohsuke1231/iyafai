"""X-BASH-AGENT (12-25, user idea): the model issues bash commands itself (one or several), reads the results, and solves a task.

Native tool calls (not text parsing bolted on):
  - every token carries a SOURCE id: 0 task, 1 model text, 2 model tool call, 3 environment observation. A source embedding is
    added to the token embedding, so the model always knows what it said and what the world answered.
  - the model's own output decides the action: the special token CALL (\\x01) opens a bash call, newline closes it and the runtime
    runs the command, the observation is appended with source 3 and OBS_END (\\x02); ANSWER (\\x04) starts the final answer,
    EOT (\\x03) ends the episode. There is no regex over free text: the action is a token the model emits.
  - loss only on model-written tokens (sources 1 and 2).
The filesystem starts hidden (random dirs/files), so the model must explore. Environment = the simulator from x_bash.py
(identical to GNU bash on 300/300 sessions) for training; `--real` evaluation runs whitelisted commands in a bwrap sandbox
(temp dir only, no network). Expert trajectories come from a scripted oracle (imitation learning; RL with the success reward later).

  python scripts/v9/x_bash_agent.py sample
  python scripts/v9/x_bash_agent.py train --device cuda --steps 20000 --out artifacts/v9/xbagent
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shlex
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x_bash as XB  # noqa: E402

CALL, OBS_END, EOT, ANSWER = "\x01", "\x02", "\x03", "\x04"
ALLOWED = {"ls", "cd", "pwd", "cat", "wc", "head", "tail", "grep", "mkdir", "touch", "echo", "cp", "mv", "rm"}


# ---------------- environment ----------------
RAND_NAMES = False      # train on fresh random names every episode -> the model must copy names from observations


def _rname(rng, lo, hi):
    return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(lo, hi)))


def random_fs(rng, novel=False):
    words, files, dirs = (XB.WORDS_B, XB.FILES_B, XB.DIRS_B) if novel else (XB.WORDS_A, XB.FILES_A, XB.DIRS_A)
    if RAND_NAMES and not novel:
        words = [_rname(rng, 2, 6) for _ in range(12)]
        files = list({_rname(rng, 1, 6) + rng.choice([".txt", ".md", ".py", ".log", ".csv", ""]) for _ in range(8)})
        dirs = list({_rname(rng, 2, 5) for _ in range(6)})
    fs = XB.FS()
    for d in rng.sample(dirs, rng.randint(1, 3)):
        fs.dirs.add("/w/" + d)
    places = ["/w"] + sorted(x for x in fs.dirs if x != "/w")
    for _ in range(rng.randint(3, 7)):
        p = rng.choice(places) + "/" + rng.choice(files)
        if p not in fs.files:
            fs.files[p] = [rng.choice(words) for _ in range(rng.randint(0, 4))]
    return fs, words, files, dirs


def check_cmd(cmd):
    """whitelist check before anything is executed for real: one simple command, allowed tool, plain words, > or >> only"""
    try:
        t = shlex.split(cmd)
    except ValueError:
        return False
    if not t or t[0] not in ALLOWED:
        return False
    if any(ch in cmd for ch in ";|&$`()<\\*?[]{}~\"'"):
        return False
    return all(re.fullmatch(r"[A-Za-z0-9_.\-/>]+", x) for x in t) and ".." not in cmd.replace("cd ..", "")


EDIT_TOOLS = {"write_file", "str_replace"}   # X-EDIT (12-26): structured file tools, executed in python on the sandbox FS only


def run_tool(fs, cmd):
    """write_file PATH L1 L2 ...  (each argument is one line; creates or overwrites)
    str_replace PATH OLD NEW     (OLD must match exactly one line of the file; it becomes NEW)"""
    t = cmd.split()
    if len(t) < 2 or not re.fullmatch(r"[A-Za-z0-9_.\-]+", t[1]) or any(not re.fullmatch(r"[A-Za-z0-9_.\-]+", x) for x in t[2:]):
        return "error: bad arguments\n"
    path = fs.p(t[1])
    if t[0] == "write_file":
        fs.files[path] = t[2:]
        return f"wrote {len(t) - 2} lines to {t[1]}\n"
    if len(t) != 4:
        return "error: str_replace needs PATH OLD NEW\n"
    if path not in fs.files:
        return f"error: {t[1]}: no such file\n"
    n = fs.files[path].count(t[2])
    if n != 1:
        return f"error: old string found {n} times\n"
    lines = fs.files[path]; lines[lines.index(t[2])] = t[3]
    return "replaced 1 line\n"


def run_any(fs, cmd):
    if cmd.split()[:1] and cmd.split()[0] in EDIT_TOOLS:
        return run_tool(fs, cmd)
    return fs.run_cmd(cmd) if check_cmd(cmd) else "refused: command not allowed\n"


def run_real(fs0, cmds):
    """replay commands in real bash inside a bwrap sandbox seeded with fs0; returns per-command outputs (None if refused)"""
    with tempfile.TemporaryDirectory() as td:
        w = os.path.join(td, "w"); os.mkdir(w)
        for d in fs0.dirs:
            os.makedirs(os.path.join(td, d[1:]), exist_ok=True)
        for f, lines in fs0.files.items():
            with open(os.path.join(td, f[1:]), "w") as fh:
                fh.write("".join(l + "\n" for l in lines))
        outs = []
        script = "cd /w\nexec 2>&1\n"
        for c in cmds:
            if not check_cmd(c):
                return None
            script += f"printf '@@\\n'\n{c}\n"
        shim = os.path.join(td, "gnubin"); os.mkdir(shim)
        for tool in ("mkdir", "ls", "touch", "cat", "wc", "head", "tail", "rm", "cp", "mv", "pwd"):
            if os.path.exists(f"/usr/bin/gnu{tool}"):
                os.symlink(f"/usr/bin/gnu{tool}", os.path.join(shim, tool))
        r = subprocess.run(["bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", "/usr", "/usr",
                            "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                            "--proc", "/proc", "--dev", "/dev", "--bind", w, "/w", "--ro-bind", shim, "/gnubin",
                            "--setenv", "PATH", "/gnubin:/usr/bin", "--setenv", "LC_ALL", "C", "--chdir", "/w",
                            "bash", "--norc", "--noprofile", "-c", script], capture_output=True, text=True, timeout=10)
        outs = [re.sub(r"bash: line \d+:", "bash: line 1:", g).replace("/w", "$W", 1) if g.startswith("/w") else
                re.sub(r"bash: line \d+:", "bash: line 1:", g) for g in r.stdout.split("@@\n")[1:]]
        return outs


# ---------------- tasks + oracle ----------------
BASE_KINDS = ["count", "first", "find", "exists", "copy", "where"]
COMPOSED_KINDS = ["count_found", "copy_found"]   # never demonstrated: find + count, find + copy (X-DREAM-1)
EDIT_KINDS = ["fix_first", "reverse"]            # X-EDIT: read a file, then edit by copying exact strings from the observation
KINDS_ALL = BASE_KINDS


def make_task(rng, novel=False, kinds=None):
    """returns (task text, fs, oracle command list, answer, checker(fs_after, answer)->bool)"""
    for _ in range(200):
        fs, words, files, dirs = random_fs(rng, novel)
        allf = sorted(fs.files)
        kind = rng.choice(kinds or KINDS_ALL)
        if kind in EDIT_KINDS:
            top = [x for x in allf if x.count("/") == 2 and len(fs.files[x]) >= 2]
            if not top:
                continue
            f = rng.choice(top); name = f[3:]
            if kind == "fix_first":
                old = fs.files[f][0]
                if fs.files[f].count(old) != 1:
                    continue
                new = rng.choice([w for w in words if w not in fs.files[f]] or [None])
                if new is None:
                    continue
                cmds = [f"cat {name}", f"str_replace {name} {old} {new}"]
                tgt = (f, [new] + fs.files[f][1:])
                task = f"In {name}, replace the first line with {new}."
            else:
                nf = rng.choice([x for x in files if "/w/" + x not in fs.files] or [None])
                if nf is None or "." not in nf and nf in [d for d in dirs]:
                    continue
                cmds = [f"cat {name}", "write_file " + " ".join([nf] + fs.files[f][::-1])]
                tgt = ("/w/" + nf, fs.files[f][::-1])
                task = f"Create {nf} with the lines of {name} in reverse order."
            def chk3(fs_after, a, tgt=tgt):
                return a.strip() == "done" and fs_after.files.get(tgt[0]) == tgt[1]
            return task, fs, cmds, "done", chk3
        if kind in ("count_found", "copy_found"):
            top = [x for x in allf if x.count("/") == 2]
            if len(top) < 2:
                continue
            w = rng.choice(words)
            hits = [x for x in top if w in fs.files[x]]
            if len(hits) != 1:
                continue
            cmds = ["ls"]
            for x in sorted(top):
                cmds.append(f"grep {w} {x[3:]}")
                if x == hits[0]:
                    break
            if kind == "count_found":
                cmds.append(f"wc -l {hits[0][3:]}")
                ans = str(len(fs.files[hits[0]]))
                task = f"How many lines does the file containing the word {w} have?"
            else:
                nd = rng.choice([x for x in dirs if "/w/" + x not in fs.dirs] or [None])
                if nd is None:
                    continue
                cmds += [f"mkdir {nd}", f"cp {hits[0][3:]} {nd}"]
                ans = "done"
                task = f"Make a directory {nd} and copy the file containing the word {w} into it."
                tgt = (f"/w/{nd}/{hits[0][3:]}", list(fs.files[hits[0]]))
                def chk2(fs_after, a, tgt=tgt):
                    return a.strip() == "done" and fs_after.files.get(tgt[0]) == tgt[1]
                return task, fs, cmds, ans, chk2
            return task, fs, cmds, ans, (lambda fs_after, a, ans=ans: a.strip() == ans)
        if kind == "count":
            f = rng.choice(allf); d, name = f.rsplit("/", 1); rel = d[3:]
            cmds = ([f"cd {rel}"] if rel else []) + [f"wc -l {name}"]
            ans = str(len(fs.files[f]))
            task = f"How many lines does {(rel + '/') if rel else ''}{name} have?"
        elif kind == "first":
            f = rng.choice([x for x in allf if fs.files[x]] or [None])
            if f is None:
                continue
            d, name = f.rsplit("/", 1); rel = d[3:]
            cmds = ([f"cd {rel}"] if rel else []) + [f"head -n 1 {name}"]
            ans = fs.files[f][0]
            task = f"What is the first line of {(rel + '/') if rel else ''}{name}?"
        elif kind == "find":
            top = [x for x in allf if x.count("/") == 2]
            if len(top) < 2:
                continue
            w = rng.choice(words)
            hits = [x for x in top if w in fs.files[x]]
            if len(hits) != 1:
                continue
            cmds = ["ls"]
            for x in sorted(top):                     # oracle greps the files listed by ls, in ls order
                cmds.append(f"grep {w} {x[3:]}")
                if x == hits[0]:
                    break
            ans = hits[0][3:]
            task = f"Which file in the current directory contains the word {w}?"
        elif kind == "exists":
            dl = sorted(x for x in fs.dirs if x != "/w")
            d = rng.choice(dl); name = rng.choice(files)
            cmds = [f"cd {d[3:]}", "ls"]
            ans = "yes" if (d + "/" + name) in fs.files else "no"
            task = f"Is there a file named {name} in {d[3:]}?"
        elif kind == "where":
            name = rng.choice(files)
            locs = [x for x in allf if x.endswith("/" + name)]
            if len(locs) != 1:
                continue
            cmds = ["ls"]
            if locs[0].count("/") == 2:
                ans = "."
            else:
                dd = locs[0].split("/")[2]
                for d in sorted(x for x in fs.dirs if x != "/w"):
                    cmds += [f"cd {d[3:]}", "ls", "cd .."]
                    if d == "/w/" + dd:
                        break
                ans = dd
            task = f"In which directory is {name}? Answer . for the current directory."
        else:  # copy: a state goal, checked on the final filesystem
            top = [x for x in allf if x.count("/") == 2]
            if not top:
                continue
            f = rng.choice(top); nd = rng.choice([x for x in dirs if "/w/" + x not in fs.dirs] or [None])
            if nd is None:
                continue
            cmds = [f"mkdir {nd}", f"cp {f[3:]} {nd}"]
            ans = "done"
            task = f"Make a directory {nd} and copy {f[3:]} into it."
            tgt = (f"/w/{nd}/{f[3:]}", list(fs.files[f]))
            def chk(fs_after, a, tgt=tgt):
                return a.strip() == "done" and fs_after.files.get(tgt[0]) == tgt[1]
            return task, fs, cmds, ans, chk
        return task, fs, cmds, ans, (lambda fs_after, a, ans=ans: a.strip() == ans)
    raise RuntimeError("task generation failed")


def render_episode(task, fs, cmds, ans):
    """-> list of (text, source) segments; executes the oracle commands in the simulator to get observations"""
    segs = [("Task: " + task + "\n", 0)]
    for c in cmds:
        segs.append((CALL + c + "\n", 2))
        segs.append((run_any(fs, c) + OBS_END, 3))
    segs.append((ANSWER + ans + EOT, 1))
    return segs


# ---------------- model ----------------
def build_model(d, layers, copy=False):
    import torch
    import torch.nn as nn

    class AgentLM(nn.Module):
        def __init__(self, d=256, layers=6, heads=8, ctx=1024):
            super().__init__()
            self.emb = nn.Embedding(128, d); self.src = nn.Embedding(4, d); self.pos = nn.Embedding(ctx, d)
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.ln = nn.LayerNorm(d); self.head = nn.Linear(d, 128, bias=False); self.ctx = ctx
            self.copy = copy                                   # X-COPY: p = g*softmax(head) + (1-g)*copy-attention over earlier chars
            if copy:
                self.cq = nn.Linear(d, d); self.ck = nn.Linear(d, d); self.cg = nn.Linear(d, 1)
            self.hspan = bool(os.environ.get("HSPAN"))   # hard span copy: once per span pick (start, end) in task/obs text
            if self.hspan:
                self.sg = nn.Linear(d, 1); self.sq = nn.Linear(d, d); self.sk = nn.Linear(d, d); self.eq = nn.Linear(2 * d, d); self.ek = nn.Linear(d, d)
            if copy:
                if os.environ.get("COPY_SPAN"):        # X-LENS 12-27: span pointer = continue (previous source + 1) or re-attend
                    self.cc = nn.Linear(d, 1)

        def forward(self, x, s):
            T = x.shape[1]
            mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), 1)
            h = self.tf(self.emb(x) + self.src(s) + self.pos.weight[:T][None], mask=mask, is_causal=True)
            hn = self.ln(h); lg = self.head(hn); self._hn = hn
            if not self.copy:
                return lg
            sc = self.cq(hn) @ self.ck(hn).transpose(1, 2) / hn.shape[-1] ** 0.5 + mask
            allow = torch.isfinite(sc)                   # causal
            if os.environ.get("COPY_NO_SELF"):           # do not re-copy the char just emitted (stutter: 'mkkkrir', 'testt')
                allow = allow & ~torch.eye(T, dtype=torch.bool, device=x.device)[None]
            cf = os.environ.get("COPY_FROM")             # e.g. "0,3": copy only from task text / observations, not own calls/answers
            if cf:
                allow = allow & torch.isin(s, torch.tensor([int(v) for v in cf.split(",")], device=s.device))[:, None, :]
            # finite fill + zeroing empty rows (an all -inf row made NaN gradients with COPY_NO_SELF at t=0)
            a = sc.masked_fill(~allow, -1e9).softmax(-1) * allow.any(-1, keepdim=True)
            if hasattr(self, "cc"):
                # a_t = c_t * shift(A_{t-1}) + (1 - c_t) * fresh_t : copying a span advances the pointer by one char,
                # instead of re-finding the last char (char induction truncated 'k.dat'->'k.d' and re-anchored 'c'->'cdir')
                cg_ = torch.sigmoid(self.cc(hn) - 1.0)[..., 0]           # [B,T]
                rows = [a[:, 0]]
                for t in range(1, T):
                    sh = torch.cat([torch.zeros_like(rows[-1][:, :1]), rows[-1][:, :-1]], 1) * allow[:, t].float()
                    rows.append(cg_[:, t:t + 1] * sh + (1 - cg_[:, t:t + 1]) * a[:, t])
                a = torch.stack(rows, 1)
            pc = torch.zeros_like(lg).scatter_add_(2, x[:, None, :].expand(-1, T, -1), a)
            g = torch.sigmoid(self.cg(hn) + float(os.environ.get("COPY_GATE_BIAS", "2.0")))
            return (g * lg.softmax(-1) + (1 - g) * pc + 1e-9).log()
        def span_logits(self, hn, s, t_idx, start_idx=None):
            """hn [B,T,d], s [B,T] sources; at query positions t_idx [B,Q]: gate [B,Q], start logits [B,Q,T], end logits [B,Q,T]"""
            B, T, _ = hn.shape
            hq = hn.gather(1, t_idx[..., None].expand(-1, -1, hn.shape[-1]))
            src_ok = (s == 0) | (s == 3)
            pos = torch.arange(T, device=hn.device)
            before = pos[None, None, :] <= t_idx[..., None]
            ok = src_ok[:, None, :] & before
            gl = self.sg(hq)[..., 0]
            sl = (self.sq(hq) @ self.sk(hn).transpose(1, 2) / hn.shape[-1] ** .5).masked_fill(~ok, -1e9)
            if start_idx is None:
                start_idx = sl.argmax(-1)
            hs = hn.gather(1, start_idx[..., None].expand(-1, -1, hn.shape[-1]))
            el = (self.eq(torch.cat([hq, hs], -1)) @ self.ek(hn).transpose(1, 2) / hn.shape[-1] ** .5)
            eok = ok & (pos[None, None, :] >= start_idx[..., None]) & (pos[None, None, :] < start_idx[..., None] + 48)
            return gl, sl, el.masked_fill(~eok, -1e9)
    return AgentLM(d, layers)


def span_step(model, st, temp=0.0):
    """after a forward pass (model._hn set): with HSPAN, decide whether to copy a span now; returns the copied text or None"""
    import torch
    hn = model._hn; dev = hn.device; tq = torch.tensor([[hn.shape[1] - 1]], device=dev)
    gl, sl, _ = model.span_logits(hn, st, tq)
    if float(sl[0, 0].max()) < -1e8:
        return None
    pg = float(torch.sigmoid(gl[0, 0]))
    if (torch.rand(()).item() >= pg) if temp > 0 else pg <= 0.5:
        return None
    a0 = int(torch.multinomial(torch.softmax(sl[0, 0] / temp, -1), 1)) if temp > 0 else int(sl[0, 0].argmax())
    _, _, el = model.span_logits(hn, st, tq, torch.tensor([[a0]], device=dev))
    b0 = int(torch.multinomial(torch.softmax(el[0, 0] / temp, -1), 1)) if temp > 0 else int(el[0, 0].argmax())
    return a0, b0


def span_labels(x, s, minlen=3):
    """greedy longest copies of task/obs text inside the model's own segments.
    -> list of (pred_pos, start, end, covered positions) ; pred_pos = position whose state predicts the span's first char"""
    txt = "".join(chr(c) for c in x); out = []; j = 1
    while j < len(x):
        if s[j] not in (1, 2):
            j += 1; continue
        best = None; L = minlen
        while j + L <= len(x) and all(s[k] == s[j] for k in range(j, j + L)):
            sub = txt[j:j + L]; st = -1; q = j
            while True:
                q = txt.rfind(sub, 0, q)
                if q < 0:
                    break
                if all(s[k] in (0, 3) for k in range(q, q + L)) and q + L <= j:
                    st = q; break
            if st < 0:
                break
            best = (st, st + L - 1, L); L += 1
        if best:
            out.append((j - 1, best[0], best[1], list(range(j, j + best[2])))); j += best[2]
        else:
            j += 1
    return out


def segs_to_tensors(segs, ctx):
    x, s = [], []
    for text, src in segs:
        for ch in text:
            x.append(min(ord(ch), 127)); s.append(src)
    return x[-ctx:], s[-ctx:]


def episode_loop(model, task, fs, dev, max_calls=12, max_chars=120, real_fs0=None):
    """closed loop: the model writes; when it emits a full CALL line the runtime executes it (simulator; real bwrap check)"""
    import torch
    segs = [("Task: " + task + "\n", 0)]
    cmds = []
    for _ in range(max_calls + 1):
        x, s = segs_to_tensors(segs, model.ctx)
        # model chooses the next action token (CALL or ANSWER), then writes the command / answer
        out = ""; src = 1
        for k in range(max_chars):
            xt = torch.tensor([x + [ord(c) for c in out]], device=dev)
            st = torch.tensor([s + [src] * len(out)], device=dev)
            with torch.no_grad():
                logits = model(xt[:, -model.ctx:], st[:, -model.ctx:])[0, -1]
                sp = span_step(model, st[:, -model.ctx:]) if getattr(model, "hspan", False) and k > 0 else None
                if sp:
                    if True:
                        a0, b0 = sp; seg = "".join(chr(int(v)) for v in xt[0, -model.ctx:][a0:b0 + 1])
                        out += seg
                        if (src == 2 and "\n" in seg) or len(out) >= max_chars:
                            out = out[:out.index("\n") + 1] if "\n" in out else out; break
                        continue
            c = chr(int(logits.argmax()))
            if k == 0:
                src = 2 if c == CALL else 1
            out += c
            if (src == 2 and c == "\n") or c == EOT:
                break
        if src == 2 and out.startswith(CALL):
            cmd = out[1:].strip()
            cmds.append(cmd)
            try:
                obs = run_any(fs, cmd)
            except Exception:
                obs = "bash: syntax error\n"
            if obs == "SKIP":
                obs = "refused\n"
            segs += [(out, 2), (obs + OBS_END, 3)]
            continue
        ans = out.replace(ANSWER, "").replace(EOT, "")
        return ans, cmds
    return "", cmds


def agent_loss(model, xs, ss, dev):
    """teacher-forced loss on the model's own segments (char CE; with HSPAN also span gate/start/end)"""
    import torch
    import torch.nn.functional as F
    B = len(xs)
    T = max(len(x) for x in xs)
    X = torch.zeros(B, T, dtype=torch.long); S = torch.zeros(B, T, dtype=torch.long); M = torch.zeros(B, T)
    for i, (x, s) in enumerate(zip(xs, ss)):
        X[i, :len(x)] = torch.tensor(x); S[i, :len(s)] = torch.tensor(s)
        M[i, :len(s)] = torch.tensor([1.0 if v in (1, 2) else 0.0 for v in s])
    X, S, M = X.to(dev), S.to(dev), M.to(dev)
    if getattr(model, "hspan", False):
        # hard span copy: span starts get gate=1 + start/end pointers; chars inside spans are not predicted; other own chars gate=0
        labs = [span_labels(x, s_) for x, s_ in zip(xs, ss)]
        for i, lb in enumerate(labs):
            for _, _, _, cov in lb:
                for k in cov[1:]:
                    M[i, k] = 0.0
                M[i, cov[0]] = 0.0
        logits = model(X, S); hn = model._hn
        loss = (F.cross_entropy(logits[:, :-1].reshape(-1, 128), X[:, 1:].reshape(-1), reduction="none") * M[:, 1:].reshape(-1)).sum() / M[:, 1:].sum().clamp(min=1)
        G = torch.zeros(B, T, device=dev); GM = torch.zeros(B, T, device=dev)
        GM[:, :-1] = (M[:, 1:] > 0).float()
        Q = max(1, max(len(lb) for lb in labs)); qi = torch.zeros(B, Q, dtype=torch.long); qs = torch.zeros_like(qi); qe = torch.zeros_like(qi); qm = torch.zeros(B, Q)
        for i, lb in enumerate(labs):
            for k, (pp, st, en, _) in enumerate(lb):
                qi[i, k], qs[i, k], qe[i, k], qm[i, k] = pp, st, en, 1.0; G[i, pp] = 1.0; GM[i, pp] = 1.0
        qi, qs, qe, qm = qi.to(dev), qs.to(dev), qe.to(dev), qm.to(dev)
        gl_all = model.sg(hn)[..., 0]
        lg_ = (F.binary_cross_entropy_with_logits(gl_all, G, reduction="none") * GM).sum() / GM.sum().clamp(min=1)
        _, sl, el = model.span_logits(hn, S, qi, qs)
        ls_ = (F.cross_entropy(sl.flatten(0, 1), qs.flatten(), reduction="none") * qm.flatten()).sum() / qm.sum().clamp(min=1)
        le_ = (F.cross_entropy(el.flatten(0, 1), qe.flatten(), reduction="none") * qm.flatten()).sum() / qm.sum().clamp(min=1)
        loss = loss + lg_ + ls_ + le_
    else:
        logits = model(X[:, :-1], S[:, :-1])
        # target token's source decides whether it is the model's to predict
        loss = (F.cross_entropy(logits.reshape(-1, 128), X[:, 1:].reshape(-1), reduction="none") * M[:, 1:].reshape(-1)).sum() / M[:, 1:].sum()
    return loss


def train(a):
    global RAND_NAMES
    RAND_NAMES = a.rand_names
    global KINDS_ALL
    if a.edit:
        KINDS_ALL = BASE_KINDS + EDIT_KINDS
    import torch
    import torch.nn.functional as F
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    dev = torch.device(a.device); os.makedirs(a.out, exist_ok=True)
    model = build_model(a.d, a.layers, copy=a.copy).to(dev)
    print("params", sum(p.numel() for p in model.parameters()) / 1e6, "M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.03)
    rng = random.Random(a.seed); log = open(os.path.join(a.out, "log.jsonl"), "a"); t0 = time.time()
    for step in range(1, a.steps + 1):
        xs, ss = [], []
        for _ in range(a.batch):
            task, fs, cmds, ans, _ = make_task(rng)
            x, s = segs_to_tensors(render_episode(task, fs, cmds, ans), model.ctx); xs.append(x); ss.append(s)
        loss = agent_loss(model, xs, ss, dev)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 200 == 0:
            print(f"step {step} loss {loss.item():.4f} {(time.time() - t0) / step:.3f}s/step", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate(model, dev, a.eval_n); print("step", step, json.dumps(r), flush=True)
            log.write(json.dumps({"step": step, **r}) + "\n"); log.flush()
            torch.save({"model": model.state_dict(), "args": vars(a)}, os.path.join(a.out, "ckpt.pt"))


def evaluate(model, dev, n):
    model.eval(); res = {}
    for split in ("held", "novel"):
        rng = random.Random(2468); ok = calls = 0; per = {}
        for _ in range(n):
            task, fs, cmds, ans, chk = make_task(rng, split == "novel")
            kind = task.split()[0]
            a, used = episode_loop(model, task, fs, dev)
            good = chk(fs, a); ok += good; calls += len(used)
            per.setdefault(kind, []).append(good)
        res[f"{split}_success"] = round(ok / n, 3); res[f"{split}_calls"] = round(calls / n, 2)
        res[f"{split}_by_task"] = {k: round(sum(v) / len(v), 2) for k, v in per.items()}
    model.train(); return res


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("sample"); s.add_argument("--n", type=int, default=3)
    v = sp.add_parser("verify-real"); v.add_argument("--n", type=int, default=100)
    t = sp.add_parser("train")
    t.add_argument("--steps", type=int, default=20000); t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=5e-4); t.add_argument("--device", default="cpu")
    t.add_argument("--d", type=int, default=256); t.add_argument("--layers", type=int, default=6)
    t.add_argument("--eval-every", type=int, default=5000); t.add_argument("--eval-n", type=int, default=100)
    t.add_argument("--rand-names", action="store_true"); t.add_argument("--edit", action="store_true"); t.add_argument("--copy", action="store_true"); t.add_argument("--seed", type=int, default=0); t.add_argument("--threads", type=int, default=8); t.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "sample":
        rng = random.Random(5)
        for _ in range(a.n):
            task, fs, cmds, ans, _ = make_task(rng)
            print("".join(t.replace(CALL, "[CALL] ").replace(OBS_END, "[/OBS]\n").replace(ANSWER, "[ANSWER] ").replace(EOT, " [EOT]")
                          for t, _ in render_episode(task, fs, cmds, ans)))
            print("-----")
    elif a.cmd == "verify-real":
        # oracle trajectories: simulator observations must equal real bash in the bwrap sandbox
        rng = random.Random(11); bad = 0
        for _ in range(a.n):
            task, fs, cmds, ans, _ = make_task(rng)
            import copy
            fs0 = copy.deepcopy(fs)
            sim = [fs.run_cmd(c) for c in cmds]
            real = run_real(fs0, cmds)
            if real != sim:
                bad += 1
                if bad <= 3:
                    print("MISMATCH", cmds, sim, real)
        print(f"verify-real: {a.n - bad}/{a.n} oracle episodes identical in the bwrap sandbox")
    else:
        train(a)


if __name__ == "__main__":
    main()
