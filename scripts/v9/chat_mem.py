"""Terminal chat with cross-session memory (showcase E, stage 1).

  V4_DATA=data/data/mix_v1_k64 .venv/bin/python scripts/v9/chat_mem.py --user me
  commands: /new (start a new session; old turns are reachable only through memory)  /mem (list memories)
            /forget <text> (delete the memories most related to <text>)  /quit

Memory: every turn (user + reply) is appended to artifacts/v9/mem/<user>.jsonl (SSD). Before each reply the most related
turns from *earlier* sessions are retrieved (multilingual-e5-small + char n-grams) and replayed as earlier turns.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from episodic import E5, EpisodicMemory, load_v4  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="me")
    ap.add_argument("--ckpt", default="artifacts/v7/interp_long_a0.75_ckpt.pt")
    ap.add_argument("--k", type=int, default=6); ap.add_argument("--min-score", type=float, default=0.80)
    ap.add_argument("--max-new", type=int, default=160); ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.7); ap.add_argument("--show-mem", action="store_true")
    a = ap.parse_args()
    from scripts.eval_skills import enc_messages, gen
    core, voc, r = load_v4(a.ckpt, a.threads)
    os.makedirs("artifacts/v9/mem", exist_ok=True)
    mem = EpisodicMemory(f"artifacts/v9/mem/{a.user}.jsonl", encoder=E5())
    session = time.strftime("%Y%m%d-%H%M%S"); cur = []
    print(f"[iyafai] memories: {len(mem.entries)}  session {session}  (/new /mem /forget <text> /quit)")
    while True:
        try:
            u = input("you> ").strip()
        except EOFError:
            break
        if not u:
            continue
        if u == "/quit":
            break
        if u == "/new":
            session = time.strftime("%Y%m%d-%H%M%S"); cur = []; print(f"[new session {session}]"); continue
        if u == "/mem":
            for e in mem.entries[-30:]:
                print(f"  #{e['id']} [{e['session']}] {e['user'][:70]}")
            continue
        if u.startswith("/forget"):
            hits = mem.search(u[len("/forget"):].strip(), k=3, min_score=a.min_score)
            mem.delete([e["id"] for _, e in hits])
            for s, e in hits:
                print(f"  forgot #{e['id']} ({s:.2f}) {e['user'][:70]}")
            cur = [m for m in cur if not any(m["content"] in (e["user"], e["assistant"]) for _, e in hits)]
            continue
        hits = mem.search(u, k=a.k, exclude_session=session, min_score=a.min_score)
        if a.show_mem:
            for s, e in hits:
                print(f"  (recall {s:.2f}) {e['user'][:70]}")
        msgs = mem.replay_messages(hits, user_only=True) + cur + [{"role": "user", "content": u}]
        out = gen(core, voc, enc_messages(voc, msgs), a.max_new, a.temperature, 40, 0.9, 1.2, r).strip()
        print("iyafai>", out)
        cur += [{"role": "user", "content": u}, {"role": "assistant", "content": out}]
        mem.add_turn(session, u, out)


if __name__ == "__main__":
    main()
