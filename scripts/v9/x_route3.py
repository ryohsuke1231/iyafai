"""X-ROUTE 3 (12-28 night): is language-centered routing honest? (a) language means from held-out questions only (fit on even,
test on odd), (b) unsupervised: 2-means over all mean states, subtract the assigned cluster center (no language labels)."""
import json, os, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from x_route import acc
D = sys.argv[1]; BODY = sys.argv[2]; OUT = sys.argv[3]; LAYERS = [int(x) for x in sys.argv[4].split(",")]
torch.set_num_threads(4)
w = json.load(open(os.path.join(D, "world.json"))); S = w["sessions"]; Q = w["questions"]
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(BODY); m = AutoModelForCausalLM.from_pretrained(BODY, dtype=torch.float32).eval()
def hs(t):
    with torch.no_grad():
        return [h[0].mean(0) for h in m(input_ids=tok(t, return_tensors="pt")["input_ids"], output_hidden_states=True).hidden_states]
sh = [hs(s["text"]) for s in S]; qh = [hs(q["q"]) for q in Q]
res = {}
for L in LAYERS:
    sm = torch.stack([h[L] for h in sh]); qm = torch.stack([h[L] for h in qh])
    ev = [i for i in range(len(Q)) if (i // 2) % 2 == 0]; od = [i for i in range(len(Q)) if (i // 2) % 2 == 1]   # questions alternate qlang
    mus = {lg: sm[[i for i, s in enumerate(S) if s["lang"] == lg]].mean(0) for lg in ("ja", "en")}
    muq = {lg: qm[[i for i in ev if Q[i]["qlang"] == lg]].mean(0) for lg in ("ja", "en")}
    smc = torch.stack([sm[i] - mus[s["lang"]] for i, s in enumerate(S)])
    qo = torch.stack([qm[i] - muq[Q[i]["qlang"]] for i in od])
    res[f"heldout_L{L}"] = acc(F.normalize(qo, dim=-1) @ F.normalize(smc, dim=-1).T, [Q[i] for i in od])
    # unsupervised: 2-means over sessions+questions together (cosine k-means, 50 iters, init = two farthest points)
    X = F.normalize(torch.cat([sm, qm]), dim=-1); c = X[[0, int((X @ X[0]).argmin())]].clone()
    for _ in range(50):
        a_ = (X @ c.T).argmax(1); c = torch.stack([F.normalize(X[a_ == k].mean(0), dim=0) for k in range(2)])
    raw = torch.cat([sm, qm]); cen = torch.stack([raw[a_ == k].mean(0) for k in range(2)])
    Z = raw - cen[a_]; zs, zq = Z[:len(S)], Z[len(S):]
    purity = sum(int(a_[i]) == int(a_[0]) for i, s in enumerate(S) if s["lang"] == S[0]["lang"]) / sum(s["lang"] == S[0]["lang"] for s in S)
    res[f"unsup2_L{L}"] = acc(F.normalize(zq, dim=-1) @ F.normalize(zs, dim=-1).T, Q); res[f"unsup2_L{L}"]["cluster_purity_s0lang"] = round(purity, 3)
    comp = {f"c{k}": {"sess_ja": int(sum((a_[i] == k) and S[i]["lang"] == "ja" for i in range(len(S)))), "sess_en": int(sum((a_[i] == k) and S[i]["lang"] == "en" for i in range(len(S)))),
                     "q_ja": int(sum((a_[len(S) + i] == k) and Q[i]["qlang"] == "ja" for i in range(len(Q)))), "q_en": int(sum((a_[len(S) + i] == k) and Q[i]["qlang"] == "en" for i in range(len(Q))))} for k in range(2)}
    res[f"unsup2_L{L}"]["clusters"] = comp
    print(L, res[f"heldout_L{L}"], res[f"unsup2_L{L}"], flush=True)
json.dump(res, open(OUT, "w"), indent=1)
