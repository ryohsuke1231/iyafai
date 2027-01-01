"""X-ROUTE (12-28): route accuracy only (which session delta to load for a question), no LoRA training.
End-to-end X-SESSION ~= route_acc x oracle (.592), so this ranks key designs in minutes instead of hours.
Keys: base-model hidden states (mean / maxsim / centered mean = subtract the language mean) at several layers,
and multilingual-e5-small (embedding retriever at inference was allowed 12-17).
  python scripts/v9/x_route.py --data artifacts/v9/xmem --body ~/hf/Qwen3.5-0.8B --out artifacts/v9/xmem/route.json
"""
import argparse, json, os
import torch, torch.nn.functional as F


def acc(scores, qs):
    """scores [nq, ns] -> overall / same-language / cross-language top-1 accuracy"""
    pick = scores.argmax(1).tolist(); r = {"all": [], "same": [], "cross": []}
    for p, q in zip(pick, qs):
        ok = p == q["sid"]; r["all"].append(ok); r["cross" if q["cross"] else "same"].append(ok)
    return {k: round(sum(v) / max(1, len(v)), 3) for k, v in r.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--body"); ap.add_argument("--out")
    ap.add_argument("--layers", default="4,8,12,16,20,24"); ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    w = json.load(open(os.path.join(a.data, "world.json")))
    S = [s for s in w["sessions"]]; Q = [q for q in w["questions"] if q["sid"] < len(S)]
    res = {}
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.body); m = AutoModelForCausalLM.from_pretrained(a.body, dtype=torch.float32).eval()

    def hs(text):
        with torch.no_grad():
            return [h[0].float() for h in m(input_ids=tok(text, return_tensors="pt")["input_ids"], output_hidden_states=True).hidden_states]
    sh = [hs(s["text"]) for s in S]; qh = [hs(q["q"]) for q in Q]
    for L in [int(x) for x in a.layers.split(",")]:
        sm = torch.stack([h[L].mean(0) for h in sh]); qm = torch.stack([h[L].mean(0) for h in qh])
        res[f"mean_L{L}"] = acc(F.normalize(qm, dim=-1) @ F.normalize(sm, dim=-1).T, Q)
        # centered: remove the per-language mean so the key is not dominated by "this is Japanese"
        mu_s = {lg: sm[[i for i, s in enumerate(S) if s["lang"] == lg]].mean(0) for lg in {s["lang"] for s in S}}
        mu_q = {lg: qm[[i for i, q in enumerate(Q) if q["qlang"] == lg]].mean(0) for lg in {q["qlang"] for q in Q}}
        smc = torch.stack([sm[i] - mu_s[s["lang"]] for i, s in enumerate(S)]); qmc = torch.stack([qm[i] - mu_q[q["qlang"]] for i, q in enumerate(Q)])
        res[f"centered_L{L}"] = acc(F.normalize(qmc, dim=-1) @ F.normalize(smc, dim=-1).T, Q)
        sc = torch.zeros(len(Q), len(S))
        for j, h in enumerate(sh):
            k = F.normalize(h[L], dim=-1)
            for i, g in enumerate(qh):
                sc[i, j] = (F.normalize(g[L], dim=-1) @ k.T).max(1).values.mean()
        res[f"maxsim_L{L}"] = acc(sc, Q)
        # maxsim over language-centered token states, and centered-mean + centered-maxsim (z-scored per question)
        tmu_s = {lg: torch.cat([sh[i][L] for i, s in enumerate(S) if s["lang"] == lg]).mean(0) for lg in mu_s}
        tmu_q = {lg: torch.cat([qh[i][L] for i, q in enumerate(Q) if q["qlang"] == lg]).mean(0) for lg in mu_q}
        sc2 = torch.zeros(len(Q), len(S))
        for j, h in enumerate(sh):
            k = F.normalize(h[L] - tmu_s[S[j]["lang"]], dim=-1)
            for i, g in enumerate(qh):
                sc2[i, j] = (F.normalize(g[L] - tmu_q[Q[i]["qlang"]], dim=-1) @ k.T).max(1).values.mean()
        res[f"cmaxsim_L{L}"] = acc(sc2, Q)
        z = lambda x: (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-6)
        res[f"combo_L{L}"] = acc(z(F.normalize(qmc, dim=-1) @ F.normalize(smc, dim=-1).T) + z(sc2), Q)
        print(L, {k: v for k, v in res.items() if k.endswith(f"_L{L}")}, flush=True)
    del m
    try:
        from transformers import AutoModel
        et = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small"); em = AutoModel.from_pretrained("intfloat/multilingual-e5-small").eval()

        def emb(texts):
            b = et(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
            with torch.no_grad():
                o = em(**b).last_hidden_state
            o = (o * b["attention_mask"][..., None]).sum(1) / b["attention_mask"].sum(1, keepdim=True)
            return F.normalize(o, dim=-1)
        res["e5_small"] = acc(emb(["query: " + q["q"] for q in Q]) @ emb(["passage: " + s["text"] for s in S]).T, Q)
        print("e5", res["e5_small"])
    except Exception as e:
        res["e5_small"] = f"failed: {e}"
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
