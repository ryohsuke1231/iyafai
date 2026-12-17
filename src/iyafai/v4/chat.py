"""v4 multi-turn chat from the terminal (no LLM at inference: our own core only).

- Context across turns lives in the fast-weight state (constant memory, unbounded length); attention keeps only a
  recent window of its cache (--window tokens).
- The session state is saved to the SSD after every turn (sessions/<name>/state.pt) and restored next time.
- Every turn is also written to the session's MemStore (snapshot + text card) for later retrieval / sleep.
- --think K: K latent thoughts before answering (needs a think.py checkpoint with the projection).

  PYTHONPATH=src .venv/bin/python -m iyafai.v4.chat --ckpt runs/main_lm/ckpt.pt --session work
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn.functional as F

from .core import Core, CoreConfig, fast_state
from .data import V64
from .memstore import MemStore, pack_state

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")


def load(ckpt, device):
    s = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = CoreConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in s["cfg"].items()})
    core = Core(cfg).to(device).eval()
    sd = s.get("core") or {k[5:]: v for k, v in s["model"].items() if k.startswith("core.")}
    core.load_state_dict(sd)
    proj = None
    if "model" in s:                                      # think.py checkpoint: latent projection
        from .think import Thinker
        t = Thinker(cfg)
        missing, _ = t.load_state_dict(s["model"], strict=False)
        if "lat_scale" in missing:                       # checkpoint from before the latent-scale fix: scale 1
            with torch.no_grad():
                t.lat_scale.fill_(1.0)
        sc = t.lat_scale.detach().to(device)
        p = t.proj.to(device).eval()
        proj = lambda h: p(h) * sc
    return core, proj


def trim(state, window):
    """Keep only the last `window` positions of attention caches (fast-weight states are kept whole)."""
    out = {}
    for k, v in state.items():
        if "k" in v and v["k"].shape[2] > window:
            v = {**v, "k": v["k"][:, :, -window:], "v": v["v"][:, :, -window:]}
            if "valid" in v:
                v["valid"] = v["valid"][:, -window:]
        out[k] = v
    return out


@torch.no_grad()
def reply(core, voc, state, user, max_new=256, temp=0.7, top_p=0.9, think=0, proj=None, window=2048):
    ids = torch.tensor([voc.enc(f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")])
    h, state = core.hidden(ids, state=state, return_state=True)
    last = h[:, -1:]
    for _ in range(think if proj is not None else 0):     # latent Think: no tokens
        last, state = core.hidden(emb=proj(last), state=state, return_state=True)
    end = voc.enc("<|im_end|>")[-1]
    out = []
    for _ in range(max_new):
        lg = core.logits(last[:, -1]).float() / max(temp, 1e-4)
        p = F.softmax(lg, -1)
        sp, si = p.sort(-1, descending=True)
        keep = sp.cumsum(-1) - sp < top_p
        sp = sp * keep
        t = int(si[0, torch.multinomial(sp[0] / sp[0].sum(), 1)])
        out.append(t)
        if t == end:
            break
        last, state = core.hidden(torch.tensor([[t]]), state=state, return_state=True)
    tail = voc.enc("\n")
    _, state = core.hidden(torch.tensor([tail]), state=state, return_state=True)
    return voc.dec([t for t in out if t != end]), trim(state, window)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("IYAFAI_V4_CKPT", os.path.join(ROOT, "artifacts/v4/main/ckpt.pt")))
    ap.add_argument("--session", default="default")
    ap.add_argument("--think", type=int, default=0)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--once", default=None, help="answer one message and exit (for scripts/tests)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    core, proj = load(args.ckpt, "cpu")
    voc = V64()
    sdir = os.path.join(ROOT, "artifacts", "v4", "sessions", args.session)
    os.makedirs(sdir, exist_ok=True)
    sp = os.path.join(sdir, "state.pt")
    state = torch.load(sp, weights_only=False) if os.path.exists(sp) else None
    mem = MemStore(os.path.join(sdir, "mem"), core.cfg.d)
    msgs = [args.once] if args.once else None
    while True:
        try:
            user = msgs.pop(0) if msgs is not None else input("you> ")
        except (EOFError, IndexError):
            break
        if not user.strip():
            continue
        if user.strip() in ("/exit", "/quit"):
            break
        if user.strip() == "/reset":
            state = None
            print("(session state cleared)")
            continue
        text, state = reply(core, voc, state, user, temp=args.temp, think=args.think, proj=proj, window=args.window)
        print("iyafai>", text, flush=True)
        torch.save(state, sp)
        ids = torch.tensor([voc.enc(f"user: {user}\nassistant: {text}\n")])
        h, st = core.hidden(ids, return_state=True)
        mem.add(h[0, -1], pack_state(fast_state(st), rank=8), text=f"user: {user}\nassistant: {text}", topic=0)
        if msgs is not None and not msgs:
            break


if __name__ == "__main__":
    main()
