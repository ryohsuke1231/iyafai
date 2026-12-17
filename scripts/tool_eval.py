"""Evaluate self-decided retrieval (tool_build.py format).

qa   : held-out JA wiki QA (ric_qa.qa_pairs). Greedy decoding from the chat prompt. When the model emits <tool_call>, it
       writes the query until </tool_call>; we run the dense retriever on that text, insert <res> docs </res> and let it
       continue. Modes: free (model decides), never (<tool_call> masked = closed book), forced (call with the question
       inserted for it). Metrics: exact match, call rate.
text : val windows of normal text: plain LM loss (no calls; mass the model puts on <tool_call> counts as loss),
       mean p(<tool_call>) per position, fraction of positions with p > 0.5; plus a few free generations with calls
       (written to --samples).

  python3 scripts/tool_eval.py --ckpt runs/tool_400M/ckpt.pt --ric work/ric_wiki --dense work/dense_wiki --tag tool
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from iyafai.v4.data import V64, Mix                  # noqa: E402
from ric_build import Index, sources, EOS            # noqa: E402
from ric_eval import load                            # noqa: E402
from ric_qa import qa_pairs                          # noqa: E402
from tool_build import CALL, CALL_END, RES, RES_END, IM_END, docs_for   # noqa: E402


class Runner:
    def __init__(self, core, v, D, ix, srcs, dev, K=3):
        self.core, self.v, self.D, self.ix, self.srcs, self.dev, self.K = core, v, D, ix, srcs, dev, K
        self.calls = []

    @torch.no_grad()
    def next_logits(self, ids):
        x = torch.tensor([ids[-2048:]], device=self.dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.dev.startswith("cuda")):
            h = self.core.hidden(x)
        return self.core.logits(h[:, -1]).float()[0]

    def results(self, q_ids):
        qt = self.v.dec(q_ids)
        c = self.D.search([qt], 12)[0] if qt.strip() else []
        docs = docs_for(self.ix, self.srcs, c, np.zeros(0, np.int64), self.K)
        self.calls.append(qt)
        out = [RES]
        for d in docs:
            out += d + [EOS]
        return out + [RES_END]

    def generate(self, ids, n, mode="free", stop=(IM_END,)):
        """Greedy; returns the generated ids that are text (calls and results removed) and the number of calls."""
        cur, text, ncall = list(ids), [], 0
        while len(text) < n:
            lg = self.next_logits(cur)
            if mode == "never" or ncall >= 2:
                lg[CALL] = -1e9
            lg[CALL_END] = lg[RES] = lg[RES_END] = -1e9
            t = int(lg.argmax())
            if t == CALL:
                ncall += 1
                q = []
                while len(q) < 48:
                    l2 = self.next_logits(cur + [CALL] + q)
                    l2[CALL] = l2[RES] = l2[RES_END] = -1e9
                    t2 = int(l2.argmax())
                    if t2 == CALL_END:
                        break
                    q.append(t2)
                cur += [CALL] + q + [CALL_END] + self.results(q)
                continue
            cur.append(t); text.append(t)
            if t in stop:
                break
        return text, ncall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ric", required=True)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--n-gen", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--samples", default=None)
    a = ap.parse_args()
    from ric_dense import Dense
    ix = Index(a.ric)
    srcs = sources(ix.meta["data"], ix.meta.get("extra"))
    v = V64(ix.meta["data"])
    core, step = load(a.ckpt, a.device)
    D = Dense(a.dense, a.device)
    R = Runner(core, v, D, ix, srcs, a.device)
    res = {"ckpt": a.ckpt, "tag": a.tag, "step": step}
    qa = qa_pairs(v, ix.meta["data"], a.n)
    for mode in ("free", "never", "forced"):
        em, calls = 0, 0
        for q, ans in qa:
            p = v.chat(q)
            if mode == "forced":
                qi = v.enc(q)
                p = p + [CALL] + qi + [CALL_END] + R.results(qi)
            out, nc = R.generate(p, 16, "never" if mode == "forced" else mode)
            calls += int(nc > 0) + (mode == "forced")
            em += int(v.dec(out).strip().startswith(ans))
        res[f"qa_{mode}"] = {"em": round(em / len(qa), 4), "call_rate": round(calls / len(qa), 3)}
        print(mode, res[f"qa_{mode}"], flush=True)
    # normal text
    mix = Mix()
    g = np.random.default_rng(1)
    tot, cnt, pc, hi = 0.0, 0, 0.0, 0
    with torch.no_grad():
        for _ in range(20):
            x, _ = mix.batch(8, 512, "val", rng=g)
            x = x.to(a.device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=a.device.startswith("cuda")):
                h = core.hidden(x[:, :-1])
            for i in range(x.shape[0]):
                lg = core.logits(h[i]).float()
                tot += F.cross_entropy(lg, x[i, 1:], reduction="sum").item()
                pr = lg.softmax(-1)[:, CALL]
                pc += pr.sum().item(); hi += int((pr > 0.5).sum())
            cnt += x[:, 1:].numel()
    res["text"] = {"val_loss": round(tot / cnt, 4), "p_call": round(pc / cnt, 5), "call_pos_frac": round(hi / cnt, 5)}
    print(res["text"], flush=True)
    gens, ncalls = [], 0
    for j in range(a.n_gen):
        x, _ = mix.batch(1, 256, "val", rng=g)
        pre = [t for t in x[0, :160].tolist() if t]
        out, nc = R.generate(pre, 96, "free", stop=())
        ncalls += nc
        gens.append({"prefix": v.dec(pre[-80:]), "gen": v.dec(out), "calls": nc})
    res["text"]["gen_call_rate"] = round(ncalls / a.n_gen, 3)
    res["queries"] = R.calls[-10:]
    print(json.dumps(res, ensure_ascii=False), flush=True)
    if a.out:
        open(a.out, "a").write(json.dumps(res, ensure_ascii=False) + "\n")
    if a.samples:
        json.dump(gens, open(a.samples, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
