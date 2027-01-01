"""Self-generated responses of the target model, for training its draft head (speculative decoding, ARCH_INTERRUPT_THINK §7).

A draft head learns best on the target's own outputs (what it must predict at inference), so we let Qwen3.5-0.8B answer
open prompts with the deployment decoding (temp 0.7, top_p 0.9, thinking off) on every spare CPU.

  build : prompts from open sources (human-written or open-model-made only; no closed-model text, no LMSYS)
          -> prompts.jsonl  {i, src, prompt}
  gen   : answers a shard (i % n == k) with HF transformers on CPU, resumable -> out jsonl {i, src, prompt, response, ntok, finish}
  test  : self-test (batched left-padded sampling path == single-prompt greedy path at temp 0; resume skips done ids)

Sources (licenses checked 12-29): llm-jp magpie-sft-v1.0 (Apache-2.0, open-model made), Nemotron ML2 ja code/math/stem (CC-BY-4.0),
Dolci-Instruct-SFT prompts (ODC-BY) only from human / open subsets: Wildchat (human prompts), OpenAssistant, FLAN, Aya,
OpenMathInstruct 2 (Llama-made). Persona / Evol / WildJailbreak / WildGuard subsets (GPT-made) are excluded.
"""
import argparse, json, os, random, time

DOLCI_OK = {"Wildchat": 0.25, "OpenMathInstruct 2": 0.10, "OpenAssistant": 0.03, "FLAN": 0.04, "Aya": 0.03}
MAXC = 2000


def build(a):
    rng = random.Random(0); pools = {}
    def add(src, p):
        p = (p or "").strip()
        if 8 <= len(p) <= MAXC: pools.setdefault(src, []).append(p)
    for l in open(a.magpie):
        c = json.loads(l)["conversations"]
        if c and c[0]["role"] == "user": add("magpie_ja", c[0]["content"])
    for f in a.ml2:
        for l in open(f):
            m = json.loads(l)["messages"]
            if m and m[0]["role"] == "user": add("ml2_" + os.path.basename(f).split("_")[2], m[0]["content"])
    import pyarrow.parquet as pq
    for f in sorted(a.dolci):
        t = pq.read_table(f, columns=["messages", "source_dataset"]).to_pylist()
        for r in t:
            if r["source_dataset"] in DOLCI_OK:
                u = next((x["content"] for x in r["messages"] if x["role"] == "user"), None)   # Wildchat rows start with a system turn
                add("dolci_" + r["source_dataset"].replace(" ", ""), u)
    share = {"magpie_ja": 0.35, "ml2_code": 0.08, "ml2_math": 0.08, "ml2_stem": 0.04}
    share.update({"dolci_" + k.replace(" ", ""): v for k, v in DOLCI_OK.items()})
    rows = []
    for src, w in share.items():
        ps = list(dict.fromkeys(pools.get(src, []))); rng.shuffle(ps)
        k = min(len(ps), int(a.n * w)); rows += [(src, p) for p in ps[:k]]
        print(f"{src}: {k} of {len(ps)}", flush=True)
    rng.shuffle(rows)
    with open(a.out, "w") as f:
        for i, (src, p) in enumerate(rows): f.write(json.dumps({"i": i, "src": src, "prompt": p}, ensure_ascii=False) + "\n")
    print("prompts", len(rows))


def load(a):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(a.threads)
    bf16 = a.dtype == "bf16" or (a.dtype == "auto" and "avx512_bf16" in open("/proc/cpuinfo").read())
    tok = AutoTokenizer.from_pretrained(a.body); tok.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained(a.body, dtype=torch.bfloat16 if bf16 else torch.float32).eval()
    print("dtype", "bf16" if bf16 else "fp32", "threads", a.threads, flush=True)
    return torch, tok, m


def render(tok, p):
    return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)


def generate(torch, tok, m, prompts, a, greedy=False):
    enc = tok([render(tok, p) for p in prompts], return_tensors="pt", padding=True, add_special_tokens=False)
    with torch.no_grad():
        kw = dict(do_sample=False) if greedy else dict(do_sample=True, temperature=0.7, top_p=0.9)
        o = m.generate(**enc, max_new_tokens=a.max_new, pad_token_id=tok.pad_token_id, **kw)
    res = []
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    for row in o[:, enc["input_ids"].shape[1]:].tolist():
        n = next((j for j, t in enumerate(row) if t in eos), None)
        ids = row if n is None else row[:n]
        res.append((tok.decode(ids, skip_special_tokens=True), len(ids), "length" if n is None else "stop"))
    return res


def gen(a):
    rows = [json.loads(l) for l in open(a.prompts)]
    rows = [r for r in rows if r["i"] % a.nshard == a.shard]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try: done.add(json.loads(l)["i"])
            except Exception: pass   # a torn last line after a kill
    todo = [r for r in rows if r["i"] not in done]
    print(f"shard {a.shard}/{a.nshard}: todo {len(todo)} done {len(done)}", flush=True)
    torch, tok, m = load(a)
    todo.sort(key=lambda r: len(r["prompt"]))   # similar lengths per batch = less padding
    out = open(a.out, "a"); t0 = time.time(); ntok = 0; deadline = t0 + a.hours * 3600
    for b in range(0, len(todo), a.batch):
        if time.time() > deadline: print("deadline reached", flush=True); break
        chunk = todo[b:b + a.batch]
        for r, (txt, n, fin) in zip(chunk, generate(torch, tok, m, [r["prompt"] for r in chunk], a)):
            out.write(json.dumps({**r, "response": txt, "ntok": n, "finish": fin}, ensure_ascii=False) + "\n"); ntok += n
        out.flush()
        print(f"{b + len(chunk)}/{len(todo)} {ntok / (time.time() - t0):.1f} tok/s", flush=True)


def test(a):
    a.max_new = 24; torch, tok, m = load(a)
    ps = ["What is 2+3?", "日本の首都はどこですか？短く答えて。", "Write a bash command that counts lines in a.txt."]
    single = [generate(torch, tok, m, [p], a, greedy=True)[0][0] for p in ps]
    batch = [r[0] for r in generate(torch, tok, m, ps, a, greedy=True)]
    for s, b in zip(single, batch): print(repr(s[:60]), "|", repr(b[:60]))
    same = sum(s == b for s, b in zip(single, batch)); print(f"batched == single (greedy): {same}/{len(ps)}")
    assert same >= len(ps) - 1, "left-padded batching changes outputs"
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build", "gen", "test"])
    ap.add_argument("--magpie"); ap.add_argument("--ml2", nargs="*", default=[]); ap.add_argument("--dolci", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=60000); ap.add_argument("--out"); ap.add_argument("--prompts")
    ap.add_argument("--body", default=os.path.expanduser("~/hf/Qwen3.5-0.8B")); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dtype", default="auto"); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--hours", type=float, default=11.5)
    a = ap.parse_args(); {"build": build, "gen": gen, "test": test}[a.cmd](a)
