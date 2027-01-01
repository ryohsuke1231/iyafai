"""iyafai: the integrated model in one place (docs/INTEGRATION_2026-12-29.md §11).

A bundle directory holds a manifest.json naming every part; this program loads them all into one model and talks with it:
  body   Qwen3.5-0.8B (frozen)            + tool LoRA (native <tool_call> format, iyafai_format)
  think  think core at the layer-L input (I3): the gain head decides per position (causal) whether to iterate the core K times
  draft  MTP draft head (I2): speculative decoding, output identical to plain greedy decoding with the same think decisions
  tools  bash in a bwrap sandbox (no network, session workspace only, allowlist) — the model decides when to call it
  memory (I5, next) cross-conversation memory
Conversation format, training rows and this runtime share iyafai_format, so the model sees at run time exactly what it was trained on.

  bin/iyafai chat [--session NAME]          multi-turn chat (history saved per session)
  bin/iyafai ask "question"                 one question
  bin/iyafai test                           self-test of the assembled model (needs the parts on disk)
Manifest keys (paths may use ~): body, lora{path,r,alpha}, think{path,q}, draft{path|null=official,depth}, threads
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iyafai_format as F   # noqa: E402

ROOT = os.environ.get("IYAFAI_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_BUNDLE = os.path.join(ROOT, "artifacts/iyafai/bundle_v1")
HOME = os.path.expanduser("~/.local/share/iyafai")
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"]


def _p(x):
    return None if x is None else os.path.expanduser(x if os.path.isabs(os.path.expanduser(x)) else os.path.join(ROOT, x))


class Iyafai:
    def __init__(s, bundle=DEFAULT_BUNDLE, think=True, draft=True, threads=None, dtype="bf16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from think_body import ThinkBody
        from mtp_draft import MtpDraft
        from iyafai_gen import Decoder
        s.torch = torch
        man = json.load(open(os.path.join(bundle, "manifest.json"))); s.man = man
        torch.set_num_threads(threads or man.get("threads", 8))
        body_dir = _p(man["body"]); dt = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
        s.tok = AutoTokenizer.from_pretrained(body_dir)
        body = AutoModelForCausalLM.from_pretrained(body_dir, dtype=dt).eval()
        for q in body.parameters(): q.requires_grad_(False)
        th = man.get("think") or {}
        st = torch.load(_p(th["path"]), map_location="cpu") if th.get("path") else None
        s.tb = ThinkBody(body, L=st["L"] if st else 12, K=st["K"] if st else 4, mem=bool(st and st.get("mem")), mem_p=st.get("mem_p") if st else None)
        if st:
            s.tb.core.load_state_dict(st["core"]); s.tb.gain.load_state_dict(st["gain"])
            s.tb.thr = st["thr"][th.get("q", 0.3)] if isinstance(next(iter(st["thr"])), float) else st["thr"][str(th.get("q", 0.3))]
        s.tb.eval()
        s.think = think and st is not None
        dr = man.get("draft") or {}
        s.hd = MtpDraft(body).load_official(body_dir) if dr.get("path") is None else MtpDraft(body)
        if dr.get("path"):
            s.hd.load_state_dict(torch.load(_p(dr["path"]), map_location="cpu")["mtp"])
        s.hd = s.hd.to(dt).eval(); s.depth = dr.get("depth", 1); s.draft = draft
        lo = man.get("lora")
        if lo and lo.get("path"):       # after the think hook and the draft head (both hold the unwrapped body's modules)
            from peft import LoraConfig, get_peft_model
            s.tb.body = get_peft_model(body, LoraConfig(r=lo.get("r", 16), lora_alpha=lo.get("alpha", 32), target_modules=lo.get("targets", LORA_TARGETS)))
            sd = torch.load(_p(lo["path"]), map_location="cpu")["lora"]
            missing = s.tb.body.load_state_dict(sd, strict=False)
            assert not missing.unexpected_keys, missing.unexpected_keys[:4]
            s.tb.body.eval()
        s.eos = [s.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "</tool_call>")]
        s.dec = Decoder(s.tb, s.hd, s.eos)
        s.stats = dict(tokens=0, sec=0.0, passes=0)

    def generate(s, prompt, max_new=512):
        torch = s.torch
        ids = s.tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        mode = "policy" if s.think else "none"
        t0 = time.time()
        with torch.no_grad():
            out, info = s.dec.spec(ids, max_new, depth=s.depth, mode=mode) if s.draft else s.dec.plain(ids, max_new, mode=mode)
        s.stats["tokens"] += len(out); s.stats["sec"] += time.time() - t0; s.stats["passes"] += info["body_passes"]
        return s.tok.decode(out, skip_special_tokens=False)

    def execute_fn(s, work):
        from x_bash2 import sandbox, allowed
        os.makedirs(work, exist_ok=True)
        def run(name, params):
            if name != "bash" or "command" not in params:
                return f"error: unknown tool {name}"
            cmd = params["command"]
            return sandbox(work, cmd, timeout=20) if allowed(cmd) else "refused: this command is not allowed here (offline sandbox)"
        return run

    def chat_turn(s, msgs, work, max_calls=8, on_tool=None):
        ex = s.execute_fn(work)
        def run(name, params):
            o = ex(name, params)
            if on_tool: on_tool(name, params, o)
            return o
        return F.run_agent(s.tok, msgs, s.generate, run, max_calls=max_calls)

    def rate(s):
        st = s.stats; tb = s.tb
        return (f"{st['tokens']} tok, {st['tokens'] / max(st['sec'], 1e-9):.1f} tok/s, {st['tokens'] / max(1, st['passes']):.2f} tok/pass"
                + (f", think {tb.n_think / max(1, tb.n_pos):.0%} of positions" if s.think else ""))


def cmd_chat(a, one=None):
    m = Iyafai(a.bundle, think=not a.no_think, draft=not a.no_draft, threads=a.threads, dtype=a.dtype)
    sess = os.path.join(HOME, "sessions", a.session + ".json"); work = os.path.join(HOME, "work", a.session)
    os.makedirs(os.path.dirname(sess), exist_ok=True)
    msgs = json.load(open(sess)) if os.path.exists(sess) and not one else []
    show = lambda n, p, o: print(f"\033[2m[{n}] {p.get('command', p)}\n{o.rstrip()[:800]}\033[0m", flush=True)
    while True:
        if one is not None:
            q = one
        else:
            try: q = input("\nあなた> ").strip()
            except EOFError: break
            if q in ("/exit", "/quit"): break
            if q == "/reset": msgs = []; print("(会話をリセットしました)"); continue
            if q == "/stats": print(m.rate()); continue
            if not q: continue
        final, msgs, log = m.chat_turn(msgs + [{"role": "user", "content": q}], work, on_tool=show)
        print(f"\niyafai> {final}", flush=True)
        if a.stats: print(f"\033[2m({m.rate()})\033[0m")
        if one is not None: break
        json.dump(msgs, open(sess, "w"), ensure_ascii=False, indent=1)


def cmd_test(a):
    """the assembled model: (1) no think, no draft == HF generate of the same (LoRA'd) body, greedy; (2) speculative == plain
    with the think decisions on; (3) the tool loop runs a sandboxed command chosen by the model and returns a final answer"""
    import torch
    m = Iyafai(a.bundle, threads=a.threads, dtype=a.dtype)
    msgs = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
    p = F.render(m.tok, msgs, gen=True); ids = m.tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        ref = m.tb.body.generate(ids, max_new_tokens=40, do_sample=False, eos_token_id=m.eos)[0, ids.shape[1]:].tolist()
        a0, _ = m.dec.plain(ids, 40, mode="none")
        print("plain(no think) == HF generate:", a0 == ref); assert a0 == ref, (m.tok.decode(a0), m.tok.decode(ref))
        b0, _ = m.dec.plain(ids, 40, mode="policy"); b1, inf = m.dec.spec(ids, 40, depth=m.depth, mode="policy")
        print("spec == plain (think policy):", b0 == b1, inf); assert b0 == b1
    print("think on :", m.tok.decode(b0)); print("think off:", m.tok.decode(a0))
    work = os.path.join(HOME, "work", "_selftest"); os.makedirs(work, exist_ok=True)
    open(os.path.join(work, "nums.txt"), "w").write("3\n5\n8\n")
    final, msgs2, log = m.chat_turn([{"role": "user", "content": "nums.txt の数の合計を求めて。"}], work, max_calls=4)
    print("tool loop log:", json.dumps(log, ensure_ascii=False)[:600]); print("final:", final); print(m.rate())
    print("iyafai self-test OK")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["chat", "ask", "test"]); ap.add_argument("text", nargs="?")
    ap.add_argument("--bundle", default=os.environ.get("IYAFAI_BUNDLE", DEFAULT_BUNDLE)); ap.add_argument("--session", default="default")
    ap.add_argument("--no-think", action="store_true"); ap.add_argument("--no-draft", action="store_true")
    ap.add_argument("--threads", type=int); ap.add_argument("--stats", action="store_true"); ap.add_argument("--dtype", choices=["bf16", "fp32"])
    a = ap.parse_args()
    a.dtype = a.dtype or ("fp32" if a.cmd == "test" else "bf16")   # exact equalities hold in fp32; bf16 differs by rounding
    if a.cmd == "test": cmd_test(a)
    elif a.cmd == "ask": cmd_chat(a, one=a.text)
    else: cmd_chat(a)


if __name__ == "__main__":
    main()
