"""Episodic memory across sessions (showcase E, first stage): past turns are stored on SSD with keys; a new session
retrieves the most relevant past turn pairs and replays them as earlier turns of the conversation, so the generator
answers from context (its strongest skill). Deletion removes entries. Generator-agnostic (any model with chat turns).

Keys: char 1-3-gram TF-IDF (language-agnostic, JA/EN) and optionally the generator's own mean hidden state.

  python scripts/v9/episodic.py --eval --ckpt artifacts/v7/interp_long_a0.75_ckpt.pt --max-per-cat 12
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))


def grams(s):
    s = re.sub(r"\s+", " ", s.lower())
    out = []
    for n in (1, 2, 3):
        out += [s[i:i + n] for i in range(len(s) - n + 1)]
    return out


class EpisodicMemory:
    """entries: {id, session, t, user, assistant}; JSONL on disk (append-only + tombstones)."""

    def __init__(self, path=None, encoder=None, w_lex=0.5):
        self.path = path; self.entries = []; self.df = Counter(); self._next = 0
        self.encoder = encoder; self.w_lex = w_lex; self.emb = {}   # id -> unit vector (semantic key)
        if path and os.path.exists(path):
            dead = set()
            for line in open(path, encoding="utf-8"):
                e = json.loads(line)
                if e.get("deleted") is not None:
                    dead.add(e["deleted"])
                else:
                    self._add(e, persist=False)
            self.entries = [e for e in self.entries if e["id"] not in dead]
            self._reindex()

    def _reindex(self):
        self.df = Counter()
        for e in self.entries:
            self.df.update(set(grams(e["user"])))

    def _add(self, e, persist=True):
        self.entries.append(e); self._next = max(self._next, e["id"] + 1)
        self.df.update(set(grams(e["user"])))
        if self.encoder is not None:
            self.emb[e["id"]] = self.encoder.passage(e["user"] + "\n" + e["assistant"])
        if persist and self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    def add_turn(self, session, user, assistant):
        e = {"id": self._next, "session": session, "t": time.time(), "user": user, "assistant": assistant}
        self._add(e); return e["id"]

    def _vec(self, text):
        N = max(1, len(self.entries))
        tf = Counter(grams(text))
        v = {g: (1 + math.log(c)) * math.log((N + 1) / (self.df.get(g, 0) + 0.5)) for g, c in tf.items()}
        nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {g: x / nrm for g, x in v.items()}

    def search(self, query, k=3, exclude_session=None, min_score=0.05):
        q = self._vec(query); res = []
        qe = self.encoder.query(query) if self.encoder is not None else None
        for e in self.entries:
            if exclude_session is not None and e["session"] == exclude_session:
                continue
            d = self._vec(e["user"])
            s = sum(q[g] * d[g] for g in q.keys() & d.keys())
            if qe is not None:
                s = self.w_lex * s + float((qe * self.emb[e["id"]]).sum())
            if s >= min_score:
                res.append((s, e))
        res.sort(key=lambda x: -x[0])
        return res[:k]

    def delete(self, ids):
        ids = set(ids)
        self.entries = [e for e in self.entries if e["id"] not in ids]
        self._reindex()
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                for i in ids:
                    f.write(json.dumps({"deleted": i}) + "\n")

    def replay_messages(self, hits, user_only=False):
        """retrieved turns as earlier conversation turns, chronological.
        user_only: replay what the user said with a short acknowledgement instead of the model's own old reply
        (the model's old replies can be wrong; replaying them would reinforce the error)"""
        msgs = []
        for _, e in sorted(hits, key=lambda x: x[1]["t"] if "t" in x[1] else x[1]["id"]):
            if user_only:
                ack = "はい。" if re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", e["user"]) else "OK."
                msgs += [{"role": "user", "content": e["user"]}, {"role": "assistant", "content": ack}]
            else:
                msgs += [{"role": "user", "content": e["user"]}, {"role": "assistant", "content": e["assistant"]}]
        return msgs


class E5:
    """multilingual-e5-small sentence keys (CPU, ~118M)"""

    def __init__(self, name="intfloat/multilingual-e5-small"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name); self.m = AutoModel.from_pretrained(name).eval()

    def _enc(self, text):
        t = self.torch
        with t.no_grad():
            b = self.tok([text], return_tensors="pt", truncation=True, max_length=256)
            h = self.m(**b).last_hidden_state
            v = (h * b["attention_mask"][..., None]).sum(1) / b["attention_mask"].sum(1, keepdim=True)
            return t.nn.functional.normalize(v, dim=-1)[0]

    def query(self, text):
        return self._enc("query: " + text)

    def passage(self, text):
        return self._enc("passage: " + text)


# ------------------------------------------------------------------ eval with a v4 checkpoint
def load_v4(ckpt, threads):
    import torch
    sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
    sys.path.insert(0, os.path.join(HERE, ".."))
    from iyafai.v4.core import Core, CoreConfig
    from iyafai.v4.data import V64
    torch.set_num_threads(threads)
    s = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfgd = s["cfg"]
    if isinstance(cfgd.get("r_train"), list):
        cfgd["r_train"] = tuple(cfgd["r_train"])
    core = Core(CoreConfig(**cfgd)); core.load_state_dict(s["core"], strict=False); core.eval()
    voc = V64(os.environ.get("V4_DATA", "data/data/mix_v1_k64"))
    return core, voc, cfgd.get("r_eval", 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--ckpt", default="artifacts/v7/interp_long_a0.75_ckpt.pt")
    ap.add_argument("--file", default="artifacts/v7/eval_skills/dialog_eval.json")
    ap.add_argument("--max-per-cat", type=int, default=12); ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--distract", type=int, default=0, help="add N turns from other conversations to the store")
    ap.add_argument("--e5", action="store_true", help="semantic keys (multilingual-e5-small) + lexical score")
    ap.add_argument("--min-score", type=float, default=0.05)
    ap.add_argument("--threads", type=int, default=3); ap.add_argument("--out", default="artifacts/v9/episodic_eval.json")
    a = ap.parse_args()
    import torch
    from scripts.eval_skills import enc_messages, gen, score_dialog
    core, voc, r = load_v4(a.ckpt, a.threads)
    items = json.load(open(a.file)); rnd = random.Random(0)
    bycat = {}
    for it in items:
        bycat.setdefault(it["cat"], []).append(it)
    sel = []
    for c, L in sorted(bycat.items()):
        rnd.shuffle(L); sel += L[: a.max_per_cat]
    allturns = [(it["conv"], m1["content"], m2["content"]) for it in items
                for m1, m2 in zip(it["messages"][0::2], it["messages"][1::2])]
    enc5 = E5() if a.e5 else None
    G = lambda msgs: gen(core, voc, enc_messages(voc, msgs), 64, 0.0, 0, 1.0, 1.0, r)
    tot = Counter(); res = []
    t0 = time.time()
    for i, it in enumerate(sel):
        past = it["messages"][:-1]; q = it["messages"][-1]["content"]
        mem = EpisodicMemory(encoder=enc5)
        for m1, m2 in zip(past[0::2], past[1::2]):
            mem.add_turn("s1", m1["content"], m2["content"])
        if a.distract:
            others = [t for t in allturns if t[0] != it["conv"]]
            for cv, u, asst in rnd.sample(others, a.distract):
                mem.add_turn(f"o{cv}", u, asst)
        hits = mem.search(q, k=a.k, min_score=a.min_score)
        out = {"none": G([{"role": "user", "content": q}]),
               "mem": G(mem.replay_messages(hits) + [{"role": "user", "content": q}]),
               "full": G(it["messages"])}
        # deletion: drop the top hit's entries, re-ask
        mem.delete([e["id"] for _, e in hits])
        hits2 = mem.search(q, k=a.k, min_score=a.min_score)
        out["deleted"] = G(mem.replay_messages(hits2) + [{"role": "user", "content": q}])
        sc = {k: score_dialog(it, v) for k, v in out.items()}
        gold_in_hits = any(any(x in (e["user"] + e["assistant"]) for x in it.get("expect_any", [])) for _, e in hits)
        for k, v in sc.items():
            tot[k] += v
        tot["retrieved_gold"] += gold_in_hits
        res.append({"id": it["id"], "cat": it["cat"], "q": q, "score": sc, "gold_in_hits": gold_in_hits, "out": out})
        if (i + 1) % 10 == 0:
            print(f"{i+1}/{len(sel)} " + " ".join(f"{k} {tot[k]/(i+1):.3f}" for k in sorted(tot)) + f" {time.time()-t0:.0f}s", flush=True)
    n = len(sel)
    summ = {k: round(v / n, 3) for k, v in tot.items()}
    print("FINAL n", n, summ, flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"args": vars(a), "summary": summ, "items": res}, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
