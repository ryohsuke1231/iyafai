"""Public multi-step terminal trajectories (Terminus-2 JSON format) -> our compact tool-call format (design: docs/DESIGN_BASH3.md §9).

Sources (open-weight teachers only): TerminalHorizon-3K (DeepSeek-V4-Pro), Qwen3.8-Agent-Premium (Qwen3.8-27B; the Terminal-Bench 2.1
'Lottolabs' traces are dropped), OpenThoughts-Agent-v1-SFT (GLM-4.6).

Our format (same as X-BASH3, plus 'done'); the teacher's <think>/analysis/plan text is dropped on purpose (Think = latent, not token CoT):
  <|user|>\nTASK\n...tool help...\n<|assistant|>\nbash\n<<<\nCMD LINES\n>>>END\n<|obs|>\nTERMINAL OUTPUT\n<|assistant|>\n ... done\n<<<\n\n>>>END
One training row per assistant turn: prompt = task + (elided older turns) + the most recent turns within the char budget, target = this turn.
Episodes with interactive keystrokes (no trailing newline, C-c/C-d, editors) are dropped: our tool runs whole commands.

  python -I scripts/v9/agent_data.py --out data/data/agent/agent_v1   (stats + train.jsonl + heldout.jsonl)
"""
import argparse, collections, hashlib, json, os, random, re

ROOT = "data/data/agent/"
HEAD = ("<|user|>\n{task}\nTools: run shell commands with  bash\\n<<<\\nCOMMANDS\\n>>>END  (you see the terminal output). "
          "Finish with  answer\\n<<<\\nANSWER\\n>>>END  if a value was asked, otherwise  done\\n<<<\\n\\n>>>END .\n<|assistant|>\n")
PROMPT_RE = re.compile(r"^(?:\(\w+\) )?[\w.-]+@[\w.-]+:([^#$\n]*)[#$] ?", re.M)
BAD_KEYS = re.compile(r"^(C-[a-z]|Escape|Enter|Tab|Up|Down|Left|Right|q|:wq|:q!)\s*$")
EDITORS = re.compile(r"(^|[;&|]\s*)(vim?|nano|less|more|top|htop|man|emacs)\b")


def parse_json(txt):
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
    i, j = txt.find("{"), txt.rfind("}")
    if i < 0 or j < i:
        return None
    try:
        return json.loads(txt[i:j + 1])
    except json.JSONDecodeError:
        return None


def clean_obs(u):
    u = re.sub(r"^Previous response had (warnings|parsing errors):.*?\n\n", "", u, flags=re.S)
    for k in ("New Terminal Output:\n", "Current Terminal Screen:\n", "Current terminal state:\n"):
        if k in u:
            u = u.split(k, 1)[1]
    u = re.split(r"\n\s*Are you sure you want to mark the task as complete\?", u)[0]
    u = PROMPT_RE.sub(lambda m: f"{m.group(1).strip() or '~'}$ ", u)
    u = re.sub(r"\n\s*\n(\s*\n)+", "\n\n", u).strip("\n")
    if len(u) > 2000:
        u = u[:1200] + "\n...(output truncated)...\n" + u[-700:]
    return u


def convert(msgs):
    """-> (task, [(cmd_block or None for done, obs)]) or None"""
    if not msgs or msgs[0]["role"] != "user" or "Task Description:" not in msgs[0]["content"]:
        return None
    u0 = msgs[0]["content"].split("Task Description:", 1)[1]
    task = re.split(r"\n\s*Current [Tt]erminal (?:state|[Ss]creen):", u0)[0].strip()
    turns = []
    for k in range(1, len(msgs)):
        m = msgs[k]
        if m["role"] != "assistant":
            continue
        j = parse_json(m["content"])
        if j is None:
            return None
        cmds = j.get("commands") or []
        keys = []
        for c in cmds:
            ks = c.get("keystrokes", "") if isinstance(c, dict) else ""
            if not ks.strip():
                continue
            if not ks.endswith("\n") or BAD_KEYS.match(ks.strip()) or EDITORS.search(ks):
                return None
            keys.append(ks.rstrip("\n"))
        nxt = msgs[k + 1]["content"] if k + 1 < len(msgs) and msgs[k + 1]["role"] == "user" else ""
        if keys:
            turns.append(("\n".join(keys), clean_obs(nxt)))
        if j.get("task_complete"):
            turns.append((None, ""))
            break
    if not turns or turns[-1][0] is not None or len(turns) < 2:
        return None        # never finished -> not a usable demonstration
    return task, turns


def rows_of(task, turns, budget):
    head = HEAD.format(task=task); rows = []
    blocks = []
    for cmd, obs in turns:
        tgt = f"bash\n<<<\n{cmd}\n>>>END" if cmd is not None else "done\n<<<\n\n>>>END"
        # context = head + as many of the most recent previous blocks as fit
        ctx, used = "", len(head) + len(tgt)
        for b in reversed(blocks):
            if used + len(b) > budget:
                ctx = "(earlier steps omitted)\n" + ctx; break
            ctx = b + ctx; used += len(b)
        if len(head) + len(tgt) <= budget:
            rows.append(dict(kind="bash", prompt=head + ctx, target=tgt))
        if cmd is not None:
            blocks.append(f"{tgt}\n<|obs|>\n{obs}\n<|assistant|>\n")
    return rows


def load_sources():
    import pandas as pd
    out = []
    for l in open(ROOT + "shunzou05__TerminalHorizon-3K/data/TerminalHorizon-3K-SFT.jsonl"):
        out.append(("terminalhorizon", json.loads(l)["conversations"], ""))
    for l in open(ROOT + "saidutta69__Qwen3.8-Agent-Premium/agent_traces/train.jsonl"):
        r = json.loads(l)
        if "lottolabs" in r["source"].lower() or "terminal-bench" in r["source"].lower():
            continue
        m = r["messages"]; out.append(("qwen38", json.loads(m) if isinstance(m, str) else m, r["source"]))
    o = pd.read_parquet(ROOT + "open-thoughts__OpenThoughts-Agent-v1-SFT/data/train-00000-of-00001.parquet")
    for c, t in zip(o["conversations"], o["task"]):
        out.append(("openthoughts", [dict(role=x["role"], content=x["content"]) for x in c], str(t)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--budget", type=int, default=6500)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    tb = {n.lower() for n in os.listdir(ROOT + "terminal_bench/original-tasks")}
    src = load_sources(); st = collections.Counter(); seen = set(); eps = []
    for name, msgs, tag in src:
        st[name + "_in"] += 1
        if any(t in tag.lower() for t in tb if len(t) > 6):
            st[name + "_tb_overlap"] += 1; continue
        r = convert(msgs)
        if r is None:
            st[name + "_dropped"] += 1; continue
        h = hashlib.sha1(r[0].encode()).hexdigest()
        if h in seen:
            st[name + "_dup"] += 1; continue
        seen.add(h); eps.append((name, h, *r)); st[name + "_kept"] += 1
    random.Random(0).shuffle(eps)
    held = eps[:200]; train = eps[200:]
    n_rows = 0; turns_hist = collections.Counter()
    with open(os.path.join(a.out, "train_eps.jsonl"), "w") as f:   # whole episodes, for other renderings (iyafai_format native calls)
        for name, h, task, turns in train:
            fam = "capture" if "# Terminal Automation Request" in task else "inferredbugs" if "# InferredBugs Task" in task else name
            f.write(json.dumps(dict(ep=h[:12], fam=fam, task=task, turns=turns), ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "train.jsonl"), "w") as f:
        for name, h, task, turns in train:
            turns_hist[min(len(turns), 40) // 5 * 5] += 1
            fam = "capture" if "# Terminal Automation Request" in task else "inferredbugs" if "# InferredBugs Task" in task else name
            for r in rows_of(task, turns, a.budget):
                r.update(ep=h[:12], fam=fam)
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); n_rows += 1
    with open(os.path.join(a.out, "heldout.jsonl"), "w") as f:
        for name, h, task, turns in held:
            f.write(json.dumps(dict(src=name, task=task, turns=turns), ensure_ascii=False) + "\n")
    st["train_rows"] = n_rows; st["train_episodes"] = len(train)
    print(json.dumps(dict(st), indent=1)); print("turns per episode (binned)", dict(sorted(turns_hist.items())))
    ex = train[0]; print("EXAMPLE TASK:", ex[2][:600]); print(rows_of(ex[2], ex[3], a.budget)[1]["prompt"][-1500:])


if __name__ == "__main__":
    main()
