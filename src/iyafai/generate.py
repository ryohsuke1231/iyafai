"""Generation, multi-turn chat and CLI for iyafai.

    iyafai gen "日本の首都は" --think 8
    iyafai chat --session work            # state persists in artifacts/iyafai/sessions
    iyafai gen "..." --think 16 --tol 0.01  # adaptive: stop thinking when the state settles

Prompts are not aligned to patches, so the remainder of the last partial patch is
*forced* while the local decoder emits the next patch (prefix-constrained decode).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

from .model import IyafaiConfig, IyafaiModel
from .store import ValueStore
from . import codec as codec_mod

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = ROOT / "artifacts" / "iyafai" / "lm" / "ckpt.pt"
SESS = ROOT / "artifacts" / "iyafai" / "sessions"


def load(ckpt: str | os.PathLike, mem_path: str | None = None) -> IyafaiModel:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = IyafaiModel(IyafaiConfig(**ck["cfg"]))
    m.load_state_dict(ck["model"], strict=False)
    m.codec = codec_mod.make(ck.get("codec"), m.cfg.patch)
    if m.mem is not None:
        path = mem_path or ck.get("mem_path")
        if path:
            path = Path(path) if Path(path).is_absolute() else ROOT / path
            dtype = "float16" if (Path(path) / "meta.json").exists() and '"float16"' in (Path(path) / "meta.json").read_text() else "float32"
            m.mem.store = ValueStore(m.mem.slots, m.mem.rdim, path, dtype=dtype, readonly=True)
        else:
            st = ValueStore(m.mem.slots, m.mem.rdim)
            st.load_state(ck["store"])
            m.mem.store = st
    return m.eval()


class Session:
    """Holds the incremental state: KV caches + bytes not yet forming a full patch."""

    def __init__(self, model: IyafaiModel, think: int = 4, tol: float = 0.0):
        self.m, self.think, self.tol = model, think, tol
        self.caches = model.new_caches(max(think, 1))
        self.pending = b""          # bytes not yet fed (shorter than one patch)
        self.g = None               # global vector predicting the next patch
        self.tail = b""             # last fed bytes (local decoder context across the patch boundary)
        self.iters: list[int] = []
        self.codec = getattr(model, "codec", None) or codec_mod.Codec(model.cfg.patch)
        self.pos = 0                # absolute stream offset (the codec pads relative to it)

    def _feed_full(self, data: bytes):
        P = self.m.cfg.patch
        if not data:
            return
        x = torch.tensor([list(data)], dtype=torch.long)
        self.g = self.m.feed(self.caches, x, self.think, self.tol, self.iters)
        self.tail = (self.tail + data)[-P:]

    def push(self, text: bytes | str):
        P = self.m.cfg.patch
        if isinstance(text, str):
            text = self.codec.encode(text, self.pos)
        self.pos += len(text)
        buf = self.pending + text
        n = len(buf) // P * P
        self._feed_full(buf[:n])
        self.pending = buf[n:]

    def generate(self, max_bytes: int = 400, temperature: float = 0.8, top_p: float = 0.95,
                 stop: list[bytes] | None = None, stream=None) -> bytes:
        P = self.m.cfg.patch
        out = b""
        if self.g is None:            # empty context: feed a BOS-ish patch of newlines
            self._feed_full(b"\n" * P)
            self.pos += P
        while len(out) < max_bytes:
            forced = self.pending
            patch = self._emit(forced, temperature, top_p)
            new = patch[len(forced):]
            self.pending = b""
            self._feed_full(patch)
            out += new
            self.pos += len(new)
            if stream:
                stream(new)
            if stop and any(s in out for s in stop):
                break
        return out

    @torch.no_grad()
    def _emit(self, forced: bytes, temperature: float, top_p: float) -> bytes:
        m = self.m
        P, dl = m.cfg.patch, m.cfg.d_local
        cond = m.from_patch(self.g).view(1, P, dl)
        seq = [256]
        res = []
        dcache = [dict() for _ in m.dec]          # KV cache inside the patch
        K = m.cfg.dec_ctx if m.ctx_pos is not None else 0
        if K:                                     # prefill the bytes before the patch
            ctx = torch.tensor([list(self.tail[-K:].rjust(K, b"\n"))], dtype=torch.long)
            hc = m._ctx_tokens(ctx)
            for blk, c in zip(m.dec, dcache):
                hc = blk(hc, c, 0)
        for t in range(P):
            prev = torch.tensor([[seq[-1]]], dtype=torch.long)
            h = cond[:, t: t + 1] + m.byte_emb(prev)
            for blk, c in zip(m.dec, dcache):
                h = blk(h, c, K + t)
            if t < len(forced):
                b = forced[t]
            else:
                logits = m.head(m.dnorm(h[:, -1])).float()[0]
                logits[0] = -1e9       # never emit the document separator
                if temperature <= 0:
                    b = int(logits.argmax())
                else:
                    p = torch.softmax(logits / temperature, -1)
                    sp, si = p.sort(descending=True)
                    keep = (sp.cumsum(0) - sp) < top_p
                    sp = sp * keep
                    b = int(si[torch.multinomial(sp / sp.sum(), 1)])
            res.append(b)
            seq.append(b)
        return bytes(res)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"caches": self.caches, "pending": self.pending, "g": self.g, "tail": self.tail,
                    "think": self.think, "pos": self.pos}, path)

    def restore(self, path: Path):
        st = torch.load(path, map_location="cpu", weights_only=False)
        self.caches, self.pending, self.g = st["caches"], st["pending"], st["g"]
        self.tail = st.get("tail", b"")
        self.pos = st.get("pos", 0)


def _stream_printer(codec=None):
    codec = codec or codec_mod.Codec()
    rest = [b""]

    def f(b: bytes):
        s, rest[0] = codec.decode(rest[0] + b, final=False)
        if len(rest[0]) > 8:
            s2, rest[0] = codec.decode(rest[0]); s += s2
        sys.stdout.write(s)
        sys.stdout.flush()
    return f


def main(argv=None):
    ap = argparse.ArgumentParser(prog="iyafai")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "ask", "chat"):
        p = sub.add_parser(name)
        if name != "chat":
            p.add_argument("prompt")
        p.add_argument("--ckpt", default=os.environ.get("IYAFAI_CKPT", str(DEFAULT_CKPT)))
        p.add_argument("--mem", default=None)
        p.add_argument("--think", type=int, default=None, help="max core iterations per patch")
        p.add_argument("--tol", type=float, default=0.0, help=">0: stop iterating once the state settles")
        p.add_argument("--max", type=int, default=600, help="max bytes to generate")
        p.add_argument("--temp", type=float, default=0.7)
        p.add_argument("--top-p", type=float, default=0.9)
        p.add_argument("--threads", type=int, default=8)
        p.add_argument("--session", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    m = load(a.ckpt, a.mem)
    think = a.think or m.cfg.r_fixed or round(m.cfg.r_mean)
    s = Session(m, think, a.tol)
    sp = SESS / f"{a.session}.pt" if a.session else None
    if sp and sp.exists():
        s.restore(sp)
    if a.cmd == "gen":
        s.push(a.prompt)
        sys.stdout.write(a.prompt)
        t = time.time()
        out = s.generate(a.max, a.temp, a.top_p, stream=_stream_printer(s.codec))
        dt = time.time() - t
        avg = sum(s.iters) / max(1, len(s.iters))
        print(f"\n\n[{len(out)} bytes in {dt:.1f}s = {len(out)/dt:.0f} B/s, think≈{avg:.1f} iters/patch]",
              file=sys.stderr)
    else:
        turns = [a.prompt] if a.cmd == "ask" else None
        if a.cmd == "chat":
            print("iyafai chat  (/reset, /quit)", file=sys.stderr)
        while True:
            if turns is not None:
                if not turns:
                    break
                msg = turns.pop(0)
            else:
                try:
                    msg = input("you> ")
                except EOFError:
                    break
                if msg.strip() == "/quit":
                    break
                if msg.strip() == "/reset":
                    s = Session(m, think, a.tol)
                    continue
            # if the last reply already ended by producing "<|user|>", don't repeat it
            marker = "" if getattr(s, "user_open", False) else "<|user|>"
            s.push(f"{marker}\n{msg}\n<|assistant|>\n")
            out = s.generate(a.max, a.temp, a.top_p, stop=[b"<|user|>", b"\x00"],
                             stream=None)
            s.user_open = b"<|user|>" in out
            text = s.codec.decode(out)[0].split("<|user|>")[0].rstrip()
            print(("" if a.cmd == "ask" else "iyafai> ") + text, flush=True)
            if sp:
                s.save(sp)


if __name__ == "__main__":
    main()
