"""think_probe.py — what does the think core actually do, and does the gain head pick the right places? (12-31, user: "is the decision real?
analyse in detail how it thinks when it stops, e.g. decode the intermediate states into tokens")

On GSM8K test problems, teacher-forced on the gold solution (no sampling noise):
 1. counterfactual value of thinking at ONE position t (k=K at t only, 0 elsewhere): local gain = NLL drop of the token predicted at t,
    total gain = NLL drop summed over all later answer tokens (thinking at t also changes what later positions read).
    The training target of the gain head is a different quantity (per-position NLL drop when EVERY position thinks), so we also record it
    ("proxy") and compare: corr(head, true), corr(proxy, true), and the mean true gain of the head's top 10% vs random 10% vs the oracle top 10%.
 2. logit lens over iterations: at selected positions, think i = 0..K iterations (k=i at t only) and decode the upper-layer output at t:
    top-5 next tokens and p(gold) after each iteration -> does the thought change the answer, and how (digits? words?).
 3. where the head / the oracle choose: token classes (digit, operator, space/newline, word) of the chosen positions.
Writes OUT/probe.json (+ a readable OUT/lens.txt). CPU fp32 by default (exact), batches positions as rows.
"""
import argparse, json, os, random, re, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import think_body as T


def nll_rows(tb, x, k, y, a0, a1):
    """x,y [R,T]; returns NLL [R, a1-a0] of the tokens predicted at positions a0..a1-1"""
    out = tb(x, k, logits_to_keep=1, output_hidden_states=True)
    h = out.hidden_states[-1][:, a0:a1]; W = tb.body.get_output_embeddings().weight
    lg = (h @ W.t()).float()
    R, n_ = lg.shape[:2]   # contiguous [rows, vocab] CE: the [R, V, T] layout sums in another order (1e-3 off in fp32 over 248k)
    return F.cross_entropy(lg.reshape(R * n_, -1), y[:, a0:a1].reshape(-1), reduction="none").view(R, n_), lg


def load_rows(a):
    if not a.data:
        return [dict(r, kind="gsm", verify={"type": "gsm", "gold": r["gold"]}) for r in T.gsm_rows("test")]
    return [json.loads(l) for l in open(a.data)]


def rollout(tb, tok, prefix, k_last, max_new):
    """greedy continuation of a gold prefix; the think core runs only at the last prefix position (k_last iterations)"""
    from transformers import DynamicCache
    ids = torch.tensor([prefix], device=next(tb.core.parameters()).device); cache = DynamicCache(config=tb.body.config); tb.reset_decode()
    k = torch.zeros_like(ids); k[0, -1] = k_last
    with torch.no_grad():
        out = tb(ids, k, cache=cache, pos0=0, decoding=True); pos = ids.shape[1]; res = []
        stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
        for _ in range(max_new):
            nt = out.logits[:, -1].argmax(-1, keepdim=True)
            if nt.item() in stop: break
            res.append(nt.item())
            out = tb(nt, torch.zeros_like(nt), cache=cache, pos0=pos, decoding=True); pos += 1
    return tok.decode(res)


def verify(v, txt):
    """general outcome checks: the final number (math), the unit tests in a bwrap sandbox (code)"""
    if v["type"] == "gsm":
        nums = re.findall(r"-?\d[\d,]*\.?\d*", txt.split("####")[-1]); pred = nums[-1].replace(",", "").rstrip(".") if nums else ""
        try: return abs(float(pred) - float(v["gold"])) < 1e-6
        except ValueError: return False
    if v["type"] == "tests":
        import x_code_edit as X
        m = re.search(r"```(?:python)?\n(.*?)(```|$)", txt, re.S); code = m.group(1) if m else txt
        return X.run_tests(code, v["tests"], v.get("setup", ""))[0]
    raise ValueError(v["type"])


def make_data(a):
    """probe sets beside GSM8K: MBPP test (code, verified by its tests) and held-out bash turns from the unified tool data (NLL only)"""
    import ast, pandas as pd
    os.makedirs(a.out, exist_ok=True)
    t = pd.read_parquet("data/data/bench/mbpp_test.parquet")
    with open(os.path.join(a.out, "mbpp.jsonl"), "w") as f:
        for _, r in t.iterrows():
            tests = list(ast.literal_eval(r["test_list"].replace("\n", ",")) if isinstance(r["test_list"], str) else r["test_list"])
            q = r["text"] + "\nYour code should pass these tests:\n" + "\n".join(tests)
            f.write(json.dumps({"kind": "code", "q": q, "a": "```python\n" + r["code"].replace("\r\n", "\n").strip() + "\n```",
                                "verify": {"type": "tests", "tests": tests, "setup": r["test_setup_code"]}}) + "\n")
    lines = open("data/data/agent/unified_v1.jsonl").readlines()[-3000:]     # tail; the think core never saw this data
    n = 0
    with open(os.path.join(a.out, "bash.jsonl"), "w") as f:
        for l in lines:
            r = json.loads(l)
            if r["kind"] == "bash" and "<tool_call>" in r["target"] and len(r["prompt"]) < 6000:
                f.write(json.dumps({"kind": "bash", "prompt": r["prompt"], "target": r["target"]}) + "\n"); n += 1
    print("mbpp", len(t), "bash", n)


def tok_class(s):
    s2 = s.strip()
    if not s2: return "space"
    if re.fullmatch(r"[\d.,]+", s2): return "digit"
    if re.fullmatch(r"[+\-*/=x×÷%$()<>]+", s2): return "op"
    return "word"


def setup(a):
    torch.manual_seed(0); torch.set_num_threads(a.threads); rng = random.Random(0)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(a.body)
    dt = torch.float32 if a.fp32 else (torch.float16 if a.dtype == "fp16" else torch.bfloat16)
    body = AutoModelForCausalLM.from_pretrained(a.body, dtype=dt).to(a.device).eval()
    st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    tb = T.ThinkBody(body, L=st["L"], K=st["K"], mem=bool(st.get("mem")), mem_p=st.get("mem_p")).eval()
    tb.core.load_state_dict(st["core"]); tb.gain.load_state_dict(st["gain"]); K = st["K"]; tb.to(a.device); dev = a.device
    tb.core.float(); tb.gain.float()   # core/gain fp32 master weights (the body may be bf16; the hook casts)
    rows = load_rows(a)
    if rows and "prompt" in rows[0]:   # pre-rendered rows: keep only those whose whole target fits in max_len (else the answer span is cut or empty)
        rows = [r for r in rows if len(tok(r["prompt"] + r["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]) <= a.max_len]
        print(f"{len(rows)} rows fit in {a.max_len} tokens", flush=True)
    rows = rows[a.start: a.start + a.n]
    if a.base_lora: T.attach_base_lora(tb, body, a.base_lora); tb.eval()
    return tok, tb, K, dev, rows, rng


def main(a):
    tok, tb, K, dev, rows, rng = setup(a)
    os.makedirs(a.out, exist_ok=True); res = []; lens_txt = []
    t_start = time.time()
    for ei, r in enumerate(rows):
        if "prompt" in r:    # pre-rendered (e.g. the unified tool data): prompt + target as the answer
            pi = tok(r["prompt"], add_special_tokens=False)["input_ids"]; ai = tok(r["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
            ids = (pi + ai)[: a.max_len]; plen = len(pi)
        else:
            ids, plen = T.encode(tok, r["q"], r["a"], a.max_len)
        x = torch.tensor([ids[:-1]], device=dev); y = torch.tensor([ids[1:]], device=dev); n = x.shape[1]; a0, a1 = plen - 1, n
        with torch.no_grad():
            l0, lg0 = nll_rows(tb, x, torch.zeros_like(x), y, a0, a1); l0 = l0[0]
            gs = tb.gain(tb.last_c.float()).squeeze(-1)[0, a0:a1]
            lK, _ = nll_rows(tb, x, torch.full_like(x, K), y, a0, a1); proxy = l0 - lK[0]
            pos = list(range(a0, a1))
            if a.max_pos and len(pos) > a.max_pos: pos = sorted(rng.sample(pos, a.max_pos))
            loc, tot = {}, {}
            for i in range(0, len(pos), a.rows):
                P = pos[i: i + a.rows]; R = len(P)
                kk = torch.zeros(R, n, dtype=torch.long, device=dev)
                for j, t in enumerate(P): kk[j, t] = K
                l1, _ = nll_rows(tb, x.expand(R, n), kk, y.expand(R, n), a0, a1)
                for j, t in enumerate(P):
                    loc[t] = (l0[t - a0] - l1[j, t - a0]).item(); tot[t] = (l0[t - a0:] - l1[j, t - a0:]).sum().item()
            # logit lens over iterations at the head's top-3, the oracle's top-3 and 2 random measured positions
            by_head = sorted(pos, key=lambda t: -gs[t - a0].item())[:3]
            by_true = sorted(pos, key=lambda t: -tot[t])[:3]
            sel = list(dict.fromkeys(by_head + by_true + rng.sample(pos, min(2, len(pos)))))
            lens = {}
            for t in sel:
                kk = torch.zeros(K + 1, n, dtype=torch.long, device=dev); kk[:, t] = torch.arange(K + 1, device=dev)
                _, lg = nll_rows(tb, x.expand(K + 1, n), kk, y.expand(K + 1, n), t, t + 1)
                pr = lg[:, 0].softmax(-1); gold = y[0, t].item()
                lens[t] = [{"it": it, "p_gold": pr[it, gold].item(), "top": [(tok.decode([j]), round(pr[it, j].item(), 3)) for j in pr[it].topk(5).indices.tolist()]}
                           for it in range(K + 1)]
            flips = {}
            if a.rollout and r.get("verify"):   # outcome: think once at t (gold prefix up to t), then greedy without thinking; is the final answer right?
                rsel = list(dict.fromkeys(by_head[:2] + by_true[:2] + rng.sample(pos, min(2, len(pos)))))
                for t in rsel:
                    res2 = []
                    for kk_t in (0, K):
                        gen = rollout(tb, tok, ids[: t + 1], kk_t, a.max_new)
                        txt = tok.decode(ids[plen: t + 1]) + gen
                        res2.append(txt if a.defer_verify else verify(r["verify"], txt))   # --defer-verify: keep the text, test it on K6 later (no code runs elsewhere)
                    flips[t] = {"no_think": res2[0], "think": res2[1]}
        toks = [tok.decode([i]) for i in ids]
        rec = {"idx": a.start + ei, "plen": plen, "n_ans": a1 - a0,
               "pos": pos, "tok_in": [toks[t] for t in pos], "tok_next": [toks[t + 1] for t in pos],
               "head": [gs[t - a0].item() for t in pos], "proxy": [proxy[t - a0].item() for t in pos],
               "local": [loc[t] for t in pos], "total": [tot[t] for t in pos], "l0": [l0[t - a0].item() for t in pos],
               "lens": {str(t): v for t, v in lens.items()}, "by_head": by_head, "by_true": by_true,
               "flips": {str(t): v for t, v in flips.items()}, "kind": r.get("kind", "gsm")}
        res.append(rec)
        ctx = lambda t: "".join(toks[max(0, t - 8): t + 1]).replace("\n", "⏎")
        lens_txt.append(f"=== problem {rec['idx']}  (answer tokens {a1 - a0})")
        for t in sel:
            tag = ("H" if t in by_head else "") + ("O" if t in by_true else "") or "R"
            lens_txt.append(f"[{tag}] pos {t} ...{ctx(t)!r} -> gold {toks[t + 1]!r}  head {gs[t - a0].item():+.3f}  true total {tot[t]:+.3f} local {loc[t]:+.3f}")
            for v in lens[t]:
                lens_txt.append(f"   it{v['it']}: p(gold) {v['p_gold']:.3f}  " + "  ".join(f"{s!r}:{p}" for s, p in v["top"]))
        for t, v in flips.items():
            lens_txt.append(f"   rollout from pos {t} ({'H' if t in by_head else ''}{'O' if t in by_true else ''}): no-think {v['no_think']}  think-once {v['think']}")
        print(f"{ei + 1}/{len(rows)} problems, {time.time() - t_start:.0f}s", flush=True)
        json.dump(res, open(os.path.join(a.out, "probe.json"), "w"))
        open(os.path.join(a.out, "lens.txt"), "w").write("\n".join(lens_txt) + "\n")
    summarize(res, os.path.join(a.out, "summary.json"))


def roles_of(toks):
    """segment label per token from the chat template: system / user / assistant / tool (<tool_response> inside a user turn) / other"""
    out, role, nxt, tool = [], "other", False, False
    for t in toks:
        if t == "<|im_start|>": nxt = True; out.append("marker"); continue
        if nxt: role = t.strip() or role; nxt = False; tool = False; out.append("marker"); continue
        if "<tool_response>" in t: tool = True
        out.append("tool" if tool else role)
        if "</tool_response>" in t: tool = False
    return out


ARMS = ("none", "prompt", "answer", "both", "content", "content_end")


def read_probe(a):
    """12-31 (user: think while READING the input too; hand-off to the answer). For each problem:
    - single-position thinking at PROMPT positions: effect on the whole answer's NLL (later answer tokens only; nothing in the
      prompt is scored), with the distance to the answer start, token class, chat role (system/user/tool) and the gain head's score;
    - the last prompt position separately ("end-of-input plan state");
    - region arms: think nowhere / at every prompt position / at every answer position / both -> is reading-time thinking useful,
      and does it add to answer-time thinking (hand-off)?"""
    tok, tb, K, dev, rows, rng = setup(a)
    os.makedirs(a.out, exist_ok=True); res = []; t_start = time.time()
    for ei, r in enumerate(rows):
        if "prompt" in r:
            pi = tok(r["prompt"], add_special_tokens=False)["input_ids"]; ai = tok(r["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
            ids = (pi + ai)[: a.max_len]; plen = len(pi)
        else:
            ids, plen = T.encode(tok, r["q"], r["a"], a.max_len)
        x = torch.tensor([ids[:-1]], device=dev); y = torch.tensor([ids[1:]], device=dev); n = x.shape[1]; a0, a1 = plen - 1, n
        toks = [tok.decode([i]) for i in ids]; roles = roles_of(toks)
        with torch.no_grad():
            l0, _ = nll_rows(tb, x, torch.zeros_like(x), y, a0, a1); l0 = l0[0]
            gs = tb.gain(tb.last_c.float()).squeeze(-1)[0]
            arms = {}
            content = torch.tensor([roles[t] in ("system", "user", "tool") for t in range(n)], device=dev)
            kk = torch.zeros(6, n, dtype=torch.long, device=dev)
            kk[1, :a0] = K; kk[2, a0:] = K; kk[3, :] = K          # none / prompt-only / answer-only / both
            kk[4, :a0] = content[:a0].long() * K                   # content only: the user/system/tool text, not the template tail (assistant header)
            kk[5, :a0 + 1] = K; kk[5, :a0] *= content[:a0].long(); # content + the last prompt token (the hand-off point)
            la, _ = nll_rows(tb, x.expand(6, n), kk, y.expand(6, n), a0, a1)
            for j, nm in enumerate(ARMS): arms[nm] = la[j].sum().item()
            cand = list(range(1, a0))                              # prompt positions (position 0 has nothing before it to help)
            if a.max_pos and len(cand) > a.max_pos: cand = sorted(rng.sample(cand, a.max_pos))
            pos = cand + [a0]                                      # a0 = last prompt token (its output is the first answer token)
            eff = {}
            for i in range(0, len(pos), a.rows):
                P = pos[i: i + a.rows]; R = len(P)
                kk = torch.zeros(R, n, dtype=torch.long, device=dev)
                for j, t in enumerate(P): kk[j, t] = K
                l1, _ = nll_rows(tb, x.expand(R, n), kk, y.expand(R, n), a0, a1)
                for j, t in enumerate(P):
                    d = l0 - l1[j]; eff[t] = (d.sum().item(), d[0].item())   # (whole answer, first answer token)
        rec = {"idx": a.start + ei, "plen": plen, "n_ans": a1 - a0, "arms": arms, "pos": pos,
               "tok_in": [toks[t] for t in pos], "role": [roles[t] for t in pos], "dist": [a0 - t for t in pos],
               "head": [gs[t].item() for t in pos], "total": [eff[t][0] for t in pos], "first": [eff[t][1] for t in pos], "kind": r.get("kind", "")}
        res.append(rec)
        print(f"{ei + 1}/{len(rows)} problems, {time.time() - t_start:.0f}s  arms " + " ".join(f"{k} {v:.2f}" for k, v in arms.items()), flush=True)
        json.dump(res, open(os.path.join(a.out, "read.json"), "w"))
    summarize_read(res, os.path.join(a.out, "read_summary.json"))


def summarize_read(res, path):
    import numpy as np
    Tt = np.concatenate([r["total"][:-1] for r in res]); H = np.concatenate([r["head"][:-1] for r in res])
    D = np.concatenate([r["dist"][:-1] for r in res]); cls = [tok_class(s) for r in res for s in r["tok_in"][:-1]]
    rl = [x for r in res for x in r["role"][:-1]]
    s = {"problems": len(res), "prompt_positions": int(len(Tt)),
         "arms_mean_answer_nll": {k: float(np.mean([r["arms"][k] for r in res if k in r["arms"]])) for k in ARMS},
         "frac_prompt_effect_positive": float((Tt > 0).mean()), "mean_prompt_effect": float(Tt.mean()),
         "end_of_input_effect_mean": float(np.mean([r["total"][-1] for r in res])),
         "corr_head_effect_prompt": float(np.corrcoef(H, Tt)[0, 1]) if len(Tt) > 2 else None}
    q = max(1, int(0.1 * len(Tt)))
    s["top10_mean_effect"] = {"head": float(Tt[np.argsort(-H)[:q]].mean()), "oracle": float(Tt[np.argsort(-Tt)[:q]].mean()),
                              "random": float(Tt.mean())}
    bins = [(1, 8), (8, 32), (32, 128), (128, 100000)]
    s["effect_by_distance"] = {f"{lo}-{hi}": [float(Tt[(D >= lo) & (D < hi)].mean()) if ((D >= lo) & (D < hi)).any() else None, int(((D >= lo) & (D < hi)).sum())] for lo, hi in bins}
    s["effect_by_class"] = {k: [float(Tt[[i for i, c in enumerate(cls) if c == k]].mean()), cls.count(k)] for k in sorted(set(cls))}
    s["effect_by_role"] = {k: [float(Tt[[i for i, c in enumerate(rl) if c == k]].mean()), rl.count(k)] for k in sorted(set(rl))}
    json.dump(s, open(path, "w"), indent=1); print(json.dumps(s, indent=1))


def verify_flips(a):
    """K6 only: run the tests for rollout texts stored with --defer-verify (code runs in bwrap via x_code_edit)"""
    pth = os.path.join(a.out, "probe.json"); res = json.load(open(pth)); rows = load_rows(a)
    for rec in res:
        v = rows[rec["idx"]].get("verify")
        for t, f in rec["flips"].items():
            for k in ("no_think", "think"):
                if isinstance(f[k], str): f[k] = verify(v, f[k])
    json.dump(res, open(pth, "w")); print("verified", sum(len(r["flips"]) for r in res), "rollout pairs")


def gist_check(a):
    """X-READEXPLAIN precheck: does reading the self-explanation (gist) help the plain body answer? answer NLL with vs without the notes
    (no think core), per task. If it does not help, distilling it into read-time thoughts cannot help either."""
    torch.set_num_threads(a.threads)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(a.body); dt = torch.float32 if a.fp32 else (torch.float16 if a.dtype == "fp16" else torch.bfloat16)
    body = AutoModelForCausalLM.from_pretrained(a.body, dtype=dt).to(a.device).eval()
    rows = [json.loads(l) for l in open(a.data)]; rows = [r for r in rows if r.get("gist") and not r.get("gist_leak")][a.start: a.start + a.n]
    out = {}
    for r in rows:
        nl = []
        for q in (r["q"], r["q"] + "\n\n[Reading notes]\n" + r["gist"]):
            ids, plen = T.encode(tok, q, r["a"], a.max_len)
            x = torch.tensor([ids[:-1]], device=a.device); y = torch.tensor([ids[1:]], device=a.device)
            with torch.no_grad():   # head on the answer positions only (full-sequence 248k-vocab logits made this 10x slower)
                hs = body(input_ids=x, logits_to_keep=1, output_hidden_states=True).hidden_states[-1][0, plen - 1:]
                lg = body.get_output_embeddings()(hs).float()
            nl.append(F.cross_entropy(lg, y[0, plen - 1:], reduction="sum").item())
        o = out.setdefault(r.get("task", "?"), [0, 0.0, 0.0, 0]); o[0] += 1; o[1] += nl[0]; o[2] += nl[1]; o[3] += nl[1] < nl[0]
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "gist_rows.jsonl"), "a") as f:   # per row: keep the gist only where reading it lowers the answer NLL by > 5%
            f.write(json.dumps({**r, "nll_plain": nl[0], "nll_gist": nl[1], "gist_useful": nl[1] < 0.95 * nl[0]}, ensure_ascii=False) + "\n")
    tot = [sum(v[i] for v in out.values()) for i in range(4)]
    res = {"by_task": {k: {"n": v[0], "nll_plain": v[1] / v[0], "nll_with_gist": v[2] / v[0], "frac_helped": v[3] / v[0]} for k, v in sorted(out.items())},
           "all": {"n": tot[0], "nll_plain": tot[1] / tot[0], "nll_with_gist": tot[2] / tot[0], "frac_helped": tot[3] / tot[0]}}
    os.makedirs(a.out, exist_ok=True); json.dump(res, open(os.path.join(a.out, "gist_check.json"), "w"), indent=1); print(json.dumps(res["all"]))


def summarize(res, path):
    import numpy as np
    H = np.concatenate([r["head"] for r in res]); P = np.concatenate([r["proxy"] for r in res])
    L = np.concatenate([r["local"] for r in res]); Tt = np.concatenate([r["total"] for r in res])
    cls = [tok_class(s) for r in res for s in r["tok_in"]]
    c = lambda u, v: float(np.corrcoef(u, v)[0, 1])
    s = {"positions": int(len(H)), "corr_head_total": c(H, Tt), "corr_head_local": c(H, L), "corr_proxy_total": c(P, Tt), "corr_proxy_local": c(P, L),
         "frac_total_positive": float((Tt > 0).mean()), "mean_total": float(Tt.mean())}
    q = max(1, int(0.1 * len(H))); rs = np.random.default_rng(0)
    s["top10_mean_total"] = {"head": float(Tt[np.argsort(-H)[:q]].mean()), "proxy": float(Tt[np.argsort(-P)[:q]].mean()),
                             "random": float(np.mean([Tt[rs.choice(len(Tt), q, replace=False)].mean() for _ in range(200)])),
                             "oracle": float(Tt[np.argsort(-Tt)[:q]].mean()), "head_bottom": float(Tt[np.argsort(H)[:q]].mean())}
    s["top10_overlap_head_oracle"] = float(len(set(np.argsort(-H)[:q]) & set(np.argsort(-Tt)[:q])) / q)
    tab = {}
    for name, order in (("all", np.arange(len(H))), ("head_top10", np.argsort(-H)[:q]), ("oracle_top10", np.argsort(-Tt)[:q])):
        cnt = {}
        for i in order: cnt[cls[i]] = cnt.get(cls[i], 0) + 1
        tab[name] = {k: round(v / len(order), 3) for k, v in sorted(cnt.items())}
    s["token_class_of_position"] = tab
    s["mean_total_by_class"] = {k: float(Tt[[i for i, x in enumerate(cls) if x == k]].mean()) for k in set(cls)}
    # logit lens: how often thinking changes the argmax at the measured lens positions, and gold-probability trend per iteration
    ch, pg = 0, []
    for r in res:
        for t, v in r["lens"].items():
            ch += v[0]["top"][0][0] != v[-1]["top"][0][0]; pg.append([w["p_gold"] for w in v])
    s["lens_positions"] = len(pg); s["lens_argmax_changed"] = ch
    # outcome flips (after verify): per selection kind, how often one think step turns a wrong final answer right (gain) or right wrong (loss)
    fl = {}
    for r in res:
        for t, f in r.get("flips", {}).items():
            if not isinstance(f.get("think"), bool): continue
            t = int(t); kind = ("H" if t in r["by_head"][:2] else "") + ("O" if t in r["by_true"][:2] else "") or "R"
            o = fl.setdefault(kind, [0, 0, 0, 0]); o[0] += 1; o[1] += (not f["no_think"]) and f["think"]; o[2] += f["no_think"] and not f["think"]; o[3] += f["no_think"]
    if fl: s["flips"] = {k: {"n": v[0], "wrong_to_right": v[1] / v[0], "right_to_wrong": v[2] / v[0], "base_right": v[3] / v[0]} for k, v in fl.items()}
    s["lens_mean_p_gold_by_iter"] = [float(x) for x in np.mean(pg, 0)] if pg else []
    json.dump(s, open(path, "w"), indent=1); print(json.dumps(s, indent=1))


def test(a):
    """the probe's single-position intervention must equal the core's own masking: k=0 rows == plain body; one-hot k changes only positions >= t"""
    torch.manual_seed(0); torch.set_num_threads(a.threads)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(a.body); body = AutoModelForCausalLM.from_pretrained(a.body, dtype=torch.float32).eval()
    tb = T.ThinkBody(body).eval()
    with torch.no_grad():
        for p_ in tb.core.parameters(): p_.normal_(0, 0.02)
        ids, plen = T.encode(tok, "What is 2+3?", "2+3=5\n#### 5", 128)
        x = torch.tensor([ids[:-1]]); y = torch.tensor([ids[1:]]); n = x.shape[1]
        l0, _ = nll_rows(tb, x, torch.zeros_like(x), y, 0, n)
        ref = F.cross_entropy(body(input_ids=x).logits[0].float(), y[0], reduction="none")
        print("k=0 == body", (l0[0] - ref).abs().max().item()); assert (l0[0] - ref).abs().max() < 1e-4
        t = plen + 2; kk = torch.zeros_like(x); kk[0, t] = tb.core.K
        l1, _ = nll_rows(tb, x, kk, y, 0, n)
        d = (l1[0] - l0[0]).abs()
        print("before t unchanged", d[:t].max().item(), "at/after t changed", d[t:].max().item())
        assert d[:t].max() < 1e-5 and d[t:].max() > 1e-4
    print("think_probe test ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "read", "test", "summary", "read-summary", "make-data", "verify-flips", "gist-check"])
    ap.add_argument("--body", default=os.path.expanduser("~/hf/Qwen3.5-0.8B")); ap.add_argument("--ckpt", default="artifacts/iyafai/parts/think_s0/core.pt")
    ap.add_argument("--n", type=int, default=30); ap.add_argument("--start", type=int, default=0); ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-pos", type=int, default=0, help="measure at most this many answer positions per problem (0 = all)")
    ap.add_argument("--rows", type=int, default=16); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--out", default="artifacts/v9/think_probe")
    ap.add_argument("--data", help="jsonl rows {q,a[,verify]} or {prompt,target}; default GSM8K test")
    ap.add_argument("--base-lora", help="frozen tool LoRA under the think core (as in the bundle)")
    ap.add_argument("--defer-verify", action="store_true", help="store rollout texts instead of running tests (verify later on K6 with verify-flips)"); ap.add_argument("--rollout", action="store_true", help="outcome flip test at 6 positions per problem (needs verify)")
    ap.add_argument("--max-new", type=int, default=200); ap.add_argument("--device", default="cpu"); ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    a = ap.parse_args()
    if a.cmd == "summary": summarize(json.load(open(os.path.join(a.out, "probe.json"))), os.path.join(a.out, "summary.json"))
    elif a.cmd == "read-summary": summarize_read(json.load(open(os.path.join(a.out, "read.json"))), os.path.join(a.out, "read_summary.json"))
    else: {"run": main, "read": read_probe, "verify-flips": verify_flips, "gist-check": gist_check, "test": test, "make-data": make_data}[a.cmd](a)
