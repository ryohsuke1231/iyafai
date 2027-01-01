"""X-MEMORY bundle (overview 12-27 §6): one cross-session harness for continual memory proposals
(fine-tune / X-SESSION delta / X-ONESHOT fast writer / X-WGM-3 graph write, x X-FORGET decay, later + X-SELFEXPLAIN).

World: fictional people/companies with attributes (city, job, pet, favourite food, company, founded year ...). A *session* teaches a
few facts in a natural dialogue (JA or EN). Later sessions start with an empty context and ask about them with paraphrases, in the
other language, as compositions ("the pet of the person who works at X"), after updates ("X moved to Y") and after "forget X".

  python scripts/v9/x_memory.py make --out artifacts/v9/xmem --n-people 60
  python scripts/v9/x_memory.py eval --arm none|context|ft --data artifacts/v9/xmem --device cuda

Arms here: none (lower bound), context (all teaching sessions in the prompt = upper bound), ft (LoRA steps on each session's text,
sequentially, = plain continual fine-tune). Later arms plug into the same `remember(session)` / `answer(question)` interface.
"""
import argparse, json, os, random, re, time

GIVEN_EN = "Aiko Bram Cyra Doran Elsa Fumio Greta Haru Ines Jun Kai Lena Mio Nils Oka Pia Quin Rei Sora Taro Uma Vito Wren Yuki Zeno".split()
FAM = "Asano Berg Castell Dorn Ekholm Fujii Garnier Hoshino Ivers Kamata Lund Mori Nakai Okada Price Quist Rauch Sato Tanabe Ueda Voss Wada".split()
ATTR = {
    "city": (["Sapporo", "Kobe", "Lyon", "Porto", "Tartu", "Oaxaca", "Leeds", "Nara", "Bergen", "Cusco"],
             "{p} lives in {v}.", "{p}は{v}に住んでいます。", "Where does {p} live?", "{p}が住んでいる街はどこですか？"),
    "job": (["baker", "pilot", "nurse", "architect", "violinist", "farmer", "chemist", "librarian", "diver", "potter"],
            "{p} works as a {v}.", "{p}の仕事は{v}です。", "What is {p}'s job?", "{p}はどんな仕事をしていますか？"),
    "pet": (["a parrot", "a tortoise", "a ferret", "two cats", "a hedgehog", "a goldfish", "a husky", "a rabbit"],
            "{p} has {v}.", "{p}は{v}を飼っています。", "What pet does {p} have?", "{p}が飼っているペットは何ですか？"),
    "food": (["ramen", "paella", "pierogi", "curry", "tacos", "sushi", "borscht", "falafel"],
             "{p}'s favourite food is {v}.", "{p}の好きな食べ物は{v}です。", "What food does {p} like most?", "{p}がいちばん好きな食べ物は？"),
}


def make(a):
    rng = random.Random(a.seed); os.makedirs(a.out, exist_ok=True)
    people = []
    names = set()
    while len(people) < a.n_people:
        n = f"{rng.choice(GIVEN_EN)} {rng.choice(FAM)}"
        if n in names:
            continue
        names.add(n); people.append({"name": n, **{k: rng.choice(v[0]) for k, v in ATTR.items()}})
    # sessions: each teaches 2 people x 2 attributes in one language, chatty wrapper
    sessions, qs = [], []
    for i in range(0, len(people), 2):
        lang = rng.choice(["en", "ja"]); facts = []
        for p in people[i:i + 2]:
            for k in rng.sample(list(ATTR), 2):
                facts.append((p["name"], k, p[k]))
        lines = [(ATTR[k][1] if lang == "en" else ATTR[k][2]).format(p=n, v=v) for n, k, v in facts]
        intro = "Let me tell you about some friends of mine. " if lang == "en" else "友達のことを少し話しますね。"
        sessions.append({"sid": len(sessions), "lang": lang, "text": intro + " ".join(lines), "facts": facts})
        for n, k, v in facts:
            for ql in ("en", "ja"):     # same-language and cross-language questions
                q = (ATTR[k][3] if ql == "en" else ATTR[k][4]).format(p=n)
                qs.append({"sid": sessions[-1]["sid"], "q": q, "answer": v, "qlang": ql, "cross": ql != lang, "attr": k, "person": n})
    # updates: some facts change in a later session
    upd = []
    for s in rng.sample(sessions, max(1, len(sessions) // 5)):
        n, k, v = rng.choice(s["facts"]); nv = rng.choice([x for x in ATTR[k][0] if x != v])
        txt = f"Update: {(ATTR[k][1]).format(p=n, v=nv)} (this changed recently.)"
        upd.append({"sid": len(sessions) + len(upd), "text": txt, "facts": [(n, k, nv)], "old": v})
    json.dump({"people": people, "sessions": sessions, "updates": upd, "questions": qs}, open(os.path.join(a.out, "world.json"), "w"),
              ensure_ascii=False, indent=0)
    print("made", len(people), "people,", len(sessions), "sessions,", len(qs), "questions,", len(upd), "updates")


def correct(ans, gold):
    g = gold.lower().replace("a ", "").replace("two ", "")
    return g in ans.lower()


def eval_(a):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    W = json.load(open(os.path.join(a.data, "world.json")))
    tok = AutoTokenizer.from_pretrained(a.body)
    m = AutoModelForCausalLM.from_pretrained(a.body, dtype=torch.bfloat16).to(a.device)
    deltas = {}; keys = {}; route_ok = []
    sess = a.arm.startswith("sess")      # X-SESSION: one fresh LoRA delta per session (no interference), oracle-routed at eval
    if a.arm in ("ft", "ft_selfqa", "sess", "sess_selfqa"):
        from peft import LoraConfig, get_peft_model
        m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                           "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"]))
        lora = {n: p for n, p in m.named_parameters() if p.requires_grad}
        init = {n: p.detach().clone() for n, p in lora.items()}
        opt = torch.optim.AdamW(list(lora.values()), lr=a.lr)
        m.train(); t0 = time.time()
        for s in W["sessions"] + (W["updates"] if a.updates else []):
            text = s["text"]
            if sess:
                with torch.no_grad():
                    for n, p in lora.items(): p.copy_(init[n])
                opt = torch.optim.AdamW(list(lora.values()), lr=a.lr)
            if a.arm.endswith("selfqa"):   # X-SELFEXPLAIN-style rehearsal: the model itself writes Q&A about the session (no teacher)
                m.eval()
                pr = (f"<|im_start|>user\n{s['text']}\n\nWrite 6 short question-answer pairs (3 in English, 3 in Japanese) that test "
                      f"the facts above. Format: Q: ... A: ...<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
                pid = tok(pr, return_tensors="pt")["input_ids"].to(a.device)
                with torch.no_grad():
                    g = m.generate(pid, max_new_tokens=220, do_sample=False)
                text = s["text"] + "\n" + tok.decode(g[0, pid.shape[1]:], skip_special_tokens=True)
                m.train()
            ids = tok(text, return_tensors="pt")["input_ids"].to(a.device)
            for _ in range(a.steps_per_session):
                loss = m(input_ids=ids, labels=ids).loss; loss.backward(); opt.step(); opt.zero_grad()
            if sess:
                deltas[s["sid"]] = {n: p.detach().to("cpu", copy=True) for n, p in lora.items()}
                if a.route:    # latent key of the session = mean final hidden state of its text under the base model
                    with torch.no_grad():
                        for n, p in lora.items(): p.copy_(init[n])
                        hs = m(input_ids=tok(s["text"], return_tensors="pt")["input_ids"].to(a.device),
                                           output_hidden_states=True).hidden_states[a.route_layer][0].float()
                        keys[s["sid"]] = F.normalize(hs, dim=-1) if a.route == "maxsim" else hs.mean(0)
        print(f"ft done {time.time() - t0:.0f}s", flush=True)
    m.eval()
    ctx = ""
    if a.arm == "context":
        ctx = "\n".join(s["text"] for s in W["sessions"] + (W["updates"] if a.updates else [])) + "\n\n"
    gold = {}
    for s in W["sessions"]:
        for n, k, v in s["facts"]:
            gold[(n, k)] = v
    if a.updates:
        for u in W["updates"]:
            for n, k, v in u["facts"]:
                gold[(n, k)] = v
    res = []
    qs = W["questions"][:a.n]
    if sess and a.route == "centered":   # X-ROUTE 12-28: subtract the per-language mean state (sessions: their language, questions: qlang)
        lang = {s["sid"]: s["lang"] for s in W["sessions"]}; lang.update({u["sid"]: "en" for u in W["updates"]})   # update notes are English
        mus = {lg: torch.stack([keys[k] for k in keys if lang[k] == lg]).mean(0) for lg in set(lang.values())}
        keys = {k: keys[k] - mus[lang[k]] for k in keys}
        qm = {}
        with torch.no_grad():
            for n, p in lora.items(): p.copy_(init[n])
            for q in qs:
                qm.setdefault(q["qlang"], []).append(m(input_ids=tok(q["q"], return_tensors="pt")["input_ids"].to(a.device),
                                                       output_hidden_states=True).hidden_states[a.route_layer][0].float().mean(0))
        muq = {lg: torch.stack(v).mean(0) for lg, v in qm.items()}
    for q in qs:
        prompt = f"<|im_start|>user\n{ctx}{q['q']} Answer briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(a.device)
        if sess:
            sid = q["sid"]
            if a.route:    # pick the delta whose session key is closest to the question (base model, no delta loaded)
                with torch.no_grad():
                    for n, p in lora.items(): p.copy_(init[n])
                    qh = m(input_ids=tok(q["q"], return_tensors="pt")["input_ids"].to(a.device), output_hidden_states=True).hidden_states[a.route_layer][0].float()
                K = list(keys)
                if a.route == "maxsim":   # late interaction: each question token finds its best match in the session's token states
                    qn = F.normalize(qh, dim=-1); sims = torch.stack([(qn @ keys[k].T).max(1).values.mean() for k in K])
                elif a.route == "centered":
                    sims = torch.stack([F.cosine_similarity(qh.mean(0) - muq[q["qlang"]], keys[k], 0) for k in K])
                else:
                    sims = torch.stack([F.cosine_similarity(qh.mean(0), keys[k], 0) for k in K])
                sid = K[int(sims.argmax())]
                route_ok.append(sid == q["sid"])
            with torch.no_grad():
                for n, p in lora.items(): p.copy_(deltas[sid][n])
        with torch.no_grad():
            g = m.generate(ids, max_new_tokens=24, do_sample=False)
        ans = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)
        res.append({**q, "out": ans, "ok": correct(ans, gold[(q["person"], q["attr"])])})
    by = {}
    for r in res:
        by.setdefault("all", []).append(r["ok"]); by.setdefault("cross" if r["cross"] else "same_lang", []).append(r["ok"])
    out = {k: round(sum(v) / len(v), 3) for k, v in by.items()}
    if route_ok:
        out["route_acc"] = round(sum(route_ok) / len(route_ok), 3)
    print(json.dumps({"arm": a.arm, "updates": a.updates, **out}), flush=True)
    with open(os.path.join(a.data, f"eval_{a.arm}{a.steps_per_session if a.arm.startswith(('ft', 'sess')) else ''}{'_upd' if a.updates else ''}{'' if a.lr == 2e-4 else f'_lr{a.lr:g}'}{'_route' + a.route + str(a.route_layer) if a.route else ''}.jsonl"), "w") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "eval"]); ap.add_argument("--out"); ap.add_argument("--data")
    ap.add_argument("--n-people", type=int, default=60); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", default="none"); ap.add_argument("--device", default="cpu"); ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--body", default=os.path.expanduser("~/hf/Qwen3.5-0.8B")); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps-per-session", type=int, default=5); ap.add_argument("--updates", action="store_true")
    ap.add_argument("--route", default="", help="sess arms: '' oracle, mean = mean-state cosine, maxsim = token late interaction")
    ap.add_argument("--route-layer", type=int, default=-1)
    a = ap.parse_args()
    {"make": make, "eval": eval_}[a.cmd](a)


if __name__ == "__main__":
    main()
