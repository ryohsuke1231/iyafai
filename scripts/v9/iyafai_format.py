"""One conversation format for the integrated iyafai model (docs/INTEGRATION_2026-12-29.md §11).

Chat and tool use share the body's native Qwen3.5 chat template: the tool list sits in the system turn, the assistant either answers in
text or emits a native <tool_call> (single special tokens 248058/248059, XML parameters, multi-line commands are fine), tool results
come back as <tool_response>. The model itself decides whether to call a tool; there is no routing. Training rows, evaluation and the
chat runtime all go through this module, so what is trained is exactly what runs.

  python scripts/v9/iyafai_format.py test
"""
import json, re, sys

TOOLS = [{"type": "function", "function": {
    "name": "bash",
    "description": "Run shell commands in the current working directory (no network) and return the terminal output.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "bash commands to run"}},
                   "required": ["command"]}}}]
CALL_RE = re.compile(r"<tool_call>\s*<function=([\w.-]+)>\s*(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([\w.-]+)>\n?(.*?)\n?</parameter>", re.S)
STOP_STRINGS = ["</tool_call>"]          # generation stops after a call (the result must come from the environment) or at <|im_end|>


def render(tok, msgs, gen=False, tools=True):
    return tok.apply_chat_template(msgs, tools=TOOLS if tools else None, tokenize=False, add_generation_prompt=gen, enable_thinking=False)


def call_msg(cmd, text=""):
    return {"role": "assistant", "content": text, "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": cmd}}}]}


def obs_msg(obs):
    return {"role": "tool", "content": obs.rstrip("\n") if obs.strip() else "(no output)"}


def parse(text):
    """generated assistant text -> (visible text before any call, [(tool name, {param: value})])"""
    calls = [(m.group(1), {k: v for k, v in PARAM_RE.findall(m.group(2))}) for m in CALL_RE.finditer(text)]
    vis = text.split("<tool_call>", 1)[0]
    vis = re.sub(r"<think>.*?</think>", "", vis, flags=re.S).replace("<|im_end|>", "").strip()
    return vis, calls


def episode_msgs(task, steps, final):
    """task text, steps [(cmd, observation)], final assistant text -> messages"""
    msgs = [{"role": "user", "content": task}]
    for cmd, obs in steps:
        msgs += [call_msg(cmd), obs_msg(obs)]
    msgs.append({"role": "assistant", "content": final})
    return msgs


def _fit(tok, msgs, i, budget):
    """drop the oldest (call, result) pairs before assistant turn i until the prompt fits `budget` characters
    (estimates how many pairs to drop from their text length, then re-renders to check; usually 1-2 renders)"""
    msgs = list(msgs)
    while True:
        over = len(render(tok, msgs[:i], gen=True)) - budget
        if over <= 0:
            return msgs, i
        pairs = [k for k in range(1, i - 1) if msgs[k]["role"] == "assistant" and msgs[k + 1]["role"] == "tool"]
        if not pairs:
            return None, i
        n = 0; got = 0
        for k in pairs:
            n += 1; got += len(json.dumps(msgs[k].get("tool_calls", ""), ensure_ascii=False)) + len(msgs[k]["content"]) + len(msgs[k + 1]["content"]) + 60
            if got >= over: break
        for k in reversed(pairs[:n]):
            del msgs[k:k + 2]
        i -= 2 * n


GEN = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def train_rows(tok, msgs, kind, budget=6500, tools=True, only=None):
    """fast path of train_rows_ref: render the conversation once and cut each assistant turn out of it (the template is
    prefix-stable and every assistant turn starts with GEN, which is also the generation prompt); identical output (test)."""
    full = render(tok, msgs, tools=tools); idx = []; k = 0
    while True:
        k = full.find("<|im_start|>assistant\n", k)
        if k < 0: break
        idx.append(k); k += 1
    if len(idx) != sum(m["role"] == "assistant" for m in msgs) or any(not full.startswith(GEN, i) for i in idx):
        rs = train_rows_ref(tok, msgs, kind, budget, tools)
        return rs if only is None else [r for j, r in enumerate(rs) if j in only]
    rows = []; ai = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    for j, (i, k) in enumerate(zip(ai, idx)):
        if only is not None and j not in only:   # only these assistant turns (0-based among assistant turns)
            continue
        p = full[:k + len(GEN)]
        if len(p) > budget:          # long context: drop old steps for this turn (slow path, rare)
            r = _row_ref(tok, msgs, i, kind, budget, tools)
            if r: rows.append(r)
            continue
        rows.append(dict(kind=kind, prompt=p, target=full[k + len(GEN):full.index("<|im_end|>\n", k)]))
    return rows


def _row_ref(tok, msgs, i, kind, budget, tools):
    mm, ii = _fit(tok, msgs, i, budget)
    if mm is None:
        return None
    p = render(tok, mm[:ii], gen=True, tools=tools); full = render(tok, mm[:ii + 1], tools=tools)
    assert full.startswith(p), "chat template is not prefix-stable"
    t = full[len(p):]
    assert t.endswith("<|im_end|>\n"), t[-40:]
    return dict(kind=kind, prompt=p, target=t[:-len("<|im_end|>\n")])


def train_rows_ref(tok, msgs, kind, budget=6500, tools=True):
    """reference: one {kind, prompt, target} row per assistant turn; target = the turn as rendered (empty think block + content or
    native call), without the trailing <|im_end|> (the trainer appends eos = <|im_end|>)."""
    rows = [_row_ref(tok, msgs, i, kind, budget, tools) for i, m in enumerate(msgs) if m["role"] == "assistant"]
    return [r for r in rows if r]


def run_agent(tok, msgs, generate, execute, max_calls=8):
    """generate(prompt) -> assistant text (stopped at </tool_call> or <|im_end|>); execute(tool, params) -> observation.
    Appends the assistant/tool messages to a copy of msgs; returns (final visible text, messages, log)."""
    msgs = list(msgs); log = []
    for _ in range(max_calls + 1):
        out = generate(render(tok, msgs, gen=True))
        vis, calls = parse(out)
        if not calls or len(log) >= max_calls:
            msgs.append({"role": "assistant", "content": vis}); log.append(("final", vis)); return vis, msgs, log
        name, params = calls[0]
        obs = execute(name, params)
        msgs += [{"role": "assistant", "content": vis, "tool_calls": [{"type": "function", "function": {"name": name, "arguments": params}}]},
                 obs_msg(obs)]
        log.append((name, params, obs[:300]))
    return "", msgs, log


def test():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("~/hf/Qwen3.5-0.8B")
    assert tok.eos_token == "<|im_end|>", tok.eos_token
    steps = [("head -n 3 data.csv", "name,qty\napple,3\npear,5\n"), ("tail -n +2 data.csv | cut -d, -f2 | paste -sd+ | bc", "8\n"),
             ("printf 'a\\nb\\n' > out.txt\ncat out.txt", "a\nb\n")]
    msgs = episode_msgs("data.csv の qty の合計は？", steps, "8")
    rows = train_rows(tok, msgs, "bash")
    assert len(rows) == 4
    # every row's target, when generated, parses back to exactly the training step
    for r, (cmd, _) in zip(rows, steps):
        vis, calls = parse(r["target"]); assert vis == "" and calls == [("bash", {"command": cmd})], (r["target"], calls)
    assert parse(rows[-1]["target"]) == ("8", [])
    # rows are prefixes of each other (same conversation)
    for a, b in zip(rows, rows[1:]):
        assert b["prompt"].startswith(a["prompt"] + a["target"])
    # the runtime loop replays the episode exactly when the generator returns the training targets
    it = iter(r["target"] + "<|im_end|>" for r in rows); prompts = []
    def gen(p): prompts.append(p); return next(it)
    obs = iter(o for _, o in steps)
    final, out_msgs, log = run_agent(tok, msgs[:1], gen, lambda n, p: next(obs))
    assert final == "8" and [p for p in prompts] == [r["prompt"] for r in rows], "runtime prompts == training prompts"
    # context budget: old (call, result) pairs are dropped, the task and the latest steps stay
    small = train_rows(tok, msgs, "bash", budget=len(rows[1]["prompt"]) + 5)
    assert len(small) == 4 and all(len(r["prompt"]) <= len(rows[1]["prompt"]) + 5 for r in small) and "qty の合計" in small[-1]["prompt"]
    # plain chat row with the tool list present (the model must learn to answer directly when no tool is needed)
    c = train_rows(tok, [{"role": "user", "content": "こんにちは"}, {"role": "assistant", "content": "こんにちは！何をお手伝いしましょうか。"}], "chat")
    assert c[0]["target"].endswith("こんにちは！何をお手伝いしましょうか。") and "<tools>" in c[0]["prompt"]
    # fast path == reference path (whole conversation once vs per turn), also under a tight budget and without tools
    for b, tl in ((6500, True), (len(rows[1]["prompt"]) + 5, True), (6500, False)):
        assert train_rows(tok, msgs, "bash", budget=b, tools=tl) == train_rows_ref(tok, msgs, "bash", budget=b, tools=tl), (b, tl)
    assert train_rows(tok, msgs, "bash", only={0, 3}) == [rows[0], rows[3]]
    print(rows[1]["prompt"][-300:]); print("---"); print(rows[1]["target"])
    print("iyafai_format test OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        test()
