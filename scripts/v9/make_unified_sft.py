"""Training mix for the integrated model's tool LoRA, in the single native format of iyafai_format (INTEGRATION §11).

  bash rows : X-BASH3 generated episodes (parsed back from the raw-format rows, round-trip checked) + public terminal trajectories
              (whole episodes from agent_data train_eps.jsonl, capped per family, <= R rows per episode, first/last always kept)
  chat rows : the body's own answers (selfgen, finish=stop) with the same tool list in the system turn -> the model learns to answer
              directly when no tool is needed (no routing anywhere); 15% rendered without the tool list (plain chat stays intact)
Output rows {kind, prompt, target} for `x_code_edit.py train --kinds bash,chat` (loss on the target only).

  python scripts/v9/make_unified_sft.py --out data/data/agent/unified_v1.jsonl
"""
import argparse, collections, glob, json, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iyafai_format as F   # noqa: E402

RAW_HEAD = re.compile(r"^<\|user\|>\n(.*?)\nTools: run shell commands with .*?\n<\|assistant\|>\n", re.S)
RAW_STEP = re.compile(r"bash\n<<<\n(.*?)\n>>>END\n<\|obs\|>\n(.*?)\n<\|assistant\|>\n", re.S)
RAW_END = re.compile(r"^(answer|done)\n<<<\n(.*?)\n?>>>END$", re.S)
JA = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")


def done_text(task):
    return "完了しました。" if JA.search(task) else "Done."


def bash3_episodes(path):
    """final rows of X-BASH3 episodes (target = answer/done) hold the whole episode -> (task, steps, final)"""
    out = []; bad = 0
    for l in open(path):
        r = json.loads(l); m = RAW_END.match(r["target"])
        if not m:
            continue
        h = RAW_HEAD.match(r["prompt"])
        if not h:
            bad += 1; continue
        rest = r["prompt"][h.end():]; steps = RAW_STEP.findall(rest)
        rebuilt = "".join(f"bash\n<<<\n{c}\n>>>END\n<|obs|>\n{o}\n<|assistant|>\n" for c, o in steps)
        if rebuilt != rest:          # round trip: the parse must reproduce the raw context exactly
            bad += 1; continue
        task = h.group(1); final = m.group(2).strip() if m.group(1) == "answer" else done_text(task)
        out.append((task, [(c, o) for c, o in steps], final))
    return out, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bash3", default="artifacts/v9/bash3/train.jsonl")
    ap.add_argument("--pub", default="data/data/agent/agent_v1/train_eps.jsonl")
    ap.add_argument("--selfgen", default="data/data/selfgen/pulled/*.jsonl,data/data/selfgen/kaggle*/s*.jsonl,"
                                          "data/data/selfgen/lap1/*.jsonl")
    ap.add_argument("--cap", default="capture:3000,inferredbugs:1500"); ap.add_argument("--rows-per-ep", type=int, default=6)
    ap.add_argument("--no-tools-frac", type=float, default=0.15); ap.add_argument("--chat-repeat", type=int, default=2); ap.add_argument("--budget", type=int, default=6500)
    ap.add_argument("--out", required=True); ap.add_argument("--check", type=int, default=200)
    a = ap.parse_args(); rng = random.Random(0); cap = {k: int(v) for k, v in (x.split(":") for x in a.cap.split(","))}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/hf/Qwen3.5-0.8B"))
    rows = []; st = collections.Counter()

    def add_episode(task, steps, final, src):
        n = len(steps) + 1        # assistant turns: one per step + the final answer; first and last always kept
        only = None if n <= a.rows_per_ep else {0, n - 1} | set(rng.sample(range(1, n - 1), a.rows_per_ep - 2))
        rs = F.train_rows(tok, F.episode_msgs(task, steps, final), "bash", budget=a.budget, only=only)
        rows.extend(rs); st[src + "_eps"] += 1; st[src + "_rows"] += len(rs)

    eps, bad = bash3_episodes(a.bash3); st["bash3_parse_rejected"] = bad
    pub_all = [json.loads(l) for l in open(a.pub)]
    # fast row cutting == per-turn reference on real episodes (generated + public, incl. long ones over the budget)
    chk = [F.episode_msgs(t, s_, f) for t, s_, f in eps[: a.check // 2]] + \
          [F.episode_msgs(r["task"], [(c, o) for c, o in r["turns"][:-1]], done_text(r["task"])) for r in pub_all[: a.check // 2]]
    for m_ in chk:
        assert F.train_rows(tok, m_, "bash", budget=a.budget) == F.train_rows_ref(tok, m_, "bash", budget=a.budget)
    st["checked_fast_eq_ref_episodes"] = len(chk)
    for task, steps, final in eps:
        add_episode(task, steps, final, "bash3")
    fam = collections.defaultdict(list)
    for r in pub_all:
        fam[r["fam"]].append(r)
    for f, L in fam.items():
        rng.shuffle(L)
        for r in L[: cap.get(f, len(L))]:
            turns = r["turns"]; assert turns[-1][0] is None
            add_episode(r["task"], [(c, o) for c, o in turns[:-1]], done_text(r["task"]), "pub_" + f)
    seen = set(); chat = []
    for pat in a.selfgen.split(","):
        for p in sorted(glob.glob(pat)):
            for l in open(p):
                try: r = json.loads(l)
                except json.JSONDecodeError: continue    # a torn last line of a file still being written
                if r["i"] in seen or not r["response"].strip():
                    continue
                seen.add(r["i"]); chat.append(r)
    for r in chat:        # answers cut at max_new are kept without the end-of-turn token (noeos); repeated to reach the chat share
        tools = rng.random() >= a.no_tools_frac
        rs = F.train_rows(tok, [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["response"]}], "chat",
                          budget=a.budget, tools=tools)
        for x in rs:
            if r.get("finish") != "stop": x["noeos"] = True
        rows.extend(rs * a.chat_repeat); st["chat_rows" + ("" if tools else "_notools")] += len(rs) * a.chat_repeat
        st["chat_cut_noeos"] += sum(1 for x in rs if x.get("noeos")) * a.chat_repeat
    rng.shuffle(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    st["total_rows"] = len(rows)
    print(json.dumps(dict(st), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
