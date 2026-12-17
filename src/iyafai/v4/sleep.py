"""E-SLEEP2 (A6, A9): consolidation by self-testing during sleep, on an E-CART model.

Day    read N new documents -> SSD MemStore (fast-weight snapshot, low rank) + raw text card
Sleep  NREM: for stored memories, the model writes its own question from the card (sampled; it learned to write
       questions with --q-w), answers it WITH the memory (teacher = itself with the card in context), then answers
       WITHOUT memory (student) and learns the teacher's answer, weighted by surprise (wrong -> 1, right -> w_ok).
       Replay of the day objectives on fresh documents keeps the reading skill (no forgetting); after sleep the
       skill is re-measured and the change is rolled back if it dropped by more than --max-drop (A9 safety check).
Measure closed-book accuracy on the day's people (consolidation) and the in-context / snapshot accuracy on new
       people (retention), before and after.

  PYTHONPATH=src .venv/bin/python -m iyafai.v4.sleep --run artifacts/v4/cart/r2 --n-day 200 --steps 400
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random

import torch
import torch.nn.functional as F

from . import cart as C
from . import cart_data as cd
from .core import Core, CoreConfig, fast_state
from .memnet import MemNet, Gate
from .memstore import MemStore, pack_state, unpack_state


def load_run(run, device):
    ck = torch.load(os.path.join(run, "ckpt.pt"), map_location=device, weights_only=False)
    cfg = CoreConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in ck["cfg"].items()})
    core = Core(cfg).to(device)
    core.load_state_dict(ck["core"])
    vp = os.path.join(run, "vocab.json")
    if os.path.exists(vp):
        voc = C.Vocab(json.load(open(vp)))
    else:                                        # run started from a pre-trained core (--lm): 65k vocabulary
        from .data import V64
        voc = V64()
    return core, voc, ck


@torch.no_grad()
def sample_text(core, prompt_ids, n, temp=0.8, stop=None):
    x = torch.tensor([prompt_ids], device=C.DEV)
    h, st = core.hidden(x, return_state=True)
    out = []
    for _ in range(n):
        p = F.softmax(core.logits(h[:, -1]).float() / temp, -1)
        t = int(torch.multinomial(p, 1))
        if t == stop:
            break
        out.append(t)
        h, st = core.hidden(torch.tensor([[t]], device=C.DEV), state=st, return_state=True)
    return out


@torch.no_grad()
def closed_book(core, task, people_qs, bs=50):
    hits = []
    for i in range(0, len(people_qs), bs):
        ch = people_qs[i:i + bs]
        prompts = [task.v.enc("Q: " + q) + task.nl + task.v.enc("A:") for q, _ in ch]
        x, _, v = C.lpad(prompts)
        out = core.generate(x, 10, valid=v)
        for j, (_, a) in enumerate(ch):
            hits.append(float(task.v.dec(out[j].tolist()).split("\n")[0].strip() == a))
    return sum(hits) / len(hits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n-day", type=int, default=200)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--w-ok", type=float, default=0.3)
    ap.add_argument("--replay", type=float, default=1.0, help="weight of the day objectives on fresh documents")
    ap.add_argument("--max-drop", type=float, default=0.05)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    C.DEV = args.device
    core, voc, ck = load_run(args.run, args.device)
    rargs = ck["args"]
    C.SAMPLE = cd.DATASETS[rargs.get("data", "bios")]
    task = C.Task(voc)
    rng = random.Random(args.seed)
    out_dir = os.path.join(args.run, "sleep")
    os.makedirs(out_dir, exist_ok=True)

    # ---- day: read N new people, store memories on SSD
    store = MemStore(os.path.join(out_dir, "mem"), core.cfg.d)
    people = [cd.new_person(rng) for _ in range(args.n_day)]
    langs = [rng.choice(["en", "ja"]) for _ in people]
    texts = [cd.doc(p, l, rng) for p, l in zip(people, langs)]
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            st, H, hv, _ = C.read_docs(core, [voc.enc(t) + task.nl for t in texts[i:i + 32]])
            for j in range(H.shape[0]):
                one = {k: {"S": v["S"][j:j + 1]} for k, v in st.items()}
                store.add(H[j, -1], pack_state(one, rank=16), text=texts[i + j], topic=0)
    qs = []                                            # every attribute of every day person, random question language
    for p in people:
        for a in cd.ATTRS:
            qs.append(cd.question(p, a, rng.choice(["en", "ja"])))

    def skill():
        ev = C.evaluate(core, None, task, n=100, ks=(1,), seed=4242)
        return ev["k1"]["incontext"], ev["k1"]["snap"]

    from iyafai.softstart import ramp; ramp(args.device)          # GPU load step from idle tripped the PSU
    before = {"closed_book": closed_book(core, task, qs)}
    before["incontext"], before["snap"] = skill()
    print("before", before, flush=True)
    snapshot_weights = copy.deepcopy(core.state_dict())

    # ---- sleep (NREM self-test)
    opt = torch.optim.AdamW(core.parameters(), lr=args.lr, weight_decay=0.0)
    nl = task.nl[0]
    log = open(os.path.join(out_dir, "log.jsonl"), "a")
    for step in range(args.steps):
        ids = rng.sample(range(len(store)), args.batch)
        seqs, ws, n_ok = [], [], 0
        core.eval()
        for i in ids:
            card = voc.enc(store.index[i]["text"]) + task.nl
            q = sample_text(core, card + voc.enc("Q:"), 30, stop=nl)          # self-written question
            prompt = voc.enc("Q:") + q + task.nl + voc.enc("A:")
            with torch.no_grad():
                x, _, v = C.lpad([card + prompt])
                teach = core.generate(x, 10, valid=v)[0].tolist()            # answer with memory (card)
                x, _, v = C.lpad([prompt])
                stud = core.generate(x, 10, valid=v)[0].tolist()             # answer without memory
            if nl in teach:
                teach = teach[:teach.index(nl) + 1]
            ok = voc.dec(stud).split("\n")[0] == voc.dec(teach).split("\n")[0]
            n_ok += ok
            seqs.append(prompt + teach)
            ws.append([0.0] * len(prompt) + [args.w_ok if ok else 1.0] * len(teach))
        core.train()
        x, w, v = C.lpad(seqs, ws)
        loss = C.ce_masked(core, x, w, v)
        if args.replay > 0:                            # replay the waking skills on fresh documents
            class A:
                pass
            ra = A()
            ra.modes, ra.k_train, ra.batch, ra.doc_w = ["incontext", "snapshot"], [1, 2], args.batch, 0.2
            ra.train_lowrank, ra.unk_frac, ra.gate_aux = False, 0.0, 0.0
            rl, _ = C.train_step(core, None, task, rng, ra)
            loss = loss + args.replay * rl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()
        if (step + 1) % 20 == 0:
            rec = {"step": step + 1, "loss": round(loss.item(), 4), "student_agrees": n_ok / len(ids)}
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    core.eval()
    after = {"closed_book": closed_book(core, task, qs)}
    after["incontext"], after["snap"] = skill()
    rolled = after["incontext"] < before["incontext"] - args.max_drop
    if rolled:                                           # A9: never keep a sleep that damaged the skill
        core.load_state_dict(snapshot_weights)
    res = {"before": before, "after": after, "rolled_back": rolled, "args": vars(args)}
    print(res, flush=True)
    log.write(json.dumps(res) + "\n")
    json.dump(res, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
