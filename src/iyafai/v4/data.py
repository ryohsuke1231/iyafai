"""mix_v1 in the v4 vocabulary (scripts/v4_vocab.py): uint16 compact ids (0 = pad, id = keep index + 1) and a
uint8 loss mask per source. Random windows are drawn from sources in proportion to WEIGHTS (tokens)."""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from tokenizers import Tokenizer

DATA = os.environ.get("V4_DATA", "data/data/mix_v1_k64")
TOKP = os.path.join(os.path.dirname(__file__), "..", "..", "..", "artifacts", "c1", "data", "tokenizer.json")

# relative sampling weight per source (1.0 = proportional to its size). Skill-dense data is up-weighted.
WEIGHTS = {"fineweb_edu": 0.6, "fineweb2_ja": 0.8, "openthoughts": 0.7, "smoltalk": 1.0, "openmath2": 1.0,
           "openscience": 0.6, "opencodeinstruct": 1.0, "opc_pkg": 1.0, "opc_evol": 1.5, "opc_edu": 2.0,
           "gsm8k": 4.0, "ja_logic_math_code": 1.2, "ja_magpie": 2.0, "ja_oasst2": 3.0, "ja_tanuki": 2.0,
           "ja_wikiqa": 2.0}


class Mix:
    def __init__(self, root: str = DATA, val_frac: float = 0.002, seed: int = 0):
        meta = json.load(open(os.path.join(root, "meta.json")))
        weights = dict(WEIGHTS)
        wfile = os.path.join(root, "weights.json")
        if os.path.exists(wfile):
            weights.update(json.load(open(wfile)))
        self.src, self.tok, self.mask, w = [], [], [], []
        for n in sorted(meta):
            p = os.path.join(root, f"{n}.u16")
            if not os.path.exists(p):
                continue
            t = np.memmap(p, np.uint16, "r")
            self.src.append(n)
            self.tok.append(t)
            self.mask.append(np.memmap(os.path.join(root, f"{n}.m8"), np.uint8, "r"))
            w.append(len(t) * weights.get(n, 1.0))
        # long-document-only sources (scripts/v4_long_prep.py -> <root>/long): never in random windows (weight 0),
        # only in long-document rows (batch(long_frac=...)), weighted per source by LONG_WEIGHTS
        lroot = os.path.join(root, "long")
        if os.path.exists(os.path.join(lroot, "meta.json")) and os.environ.get("V4_LONG", "1") == "1":
            for n in sorted(json.load(open(os.path.join(lroot, "meta.json")))):
                self.src.append(n)
                self.tok.append(np.memmap(os.path.join(lroot, f"{n}.u16"), np.uint16, "r"))
                self.mask.append(np.memmap(os.path.join(lroot, f"{n}.m8"), np.uint8, "r"))
                w.append(0.0)
        self.p = np.array(w) / sum(w)
        self.val_frac = val_frac
        self.rng = np.random.default_rng(seed)

    LONG_WEIGHTS = {"pg19": 0.5, "aozora": 2.0}     # sampling weight per token of long documents (JA up-weighted)

    EOS = 65514                                       # <|endoftext|> in the v4 vocabulary: document separator

    def long_docs(self, min_len: int):
        """Index of documents with >= min_len tokens: (source, start, length) arrays, cached next to the data."""
        key = f"_long{min_len}"
        if hasattr(self, key):
            return getattr(self, key)
        S, St, L, W = [], [], [], []
        for s, t in enumerate(self.tok):
            cache = os.path.join(os.environ.get("V4_IDX", "/tmp"), f"docidx_{self.src[s]}_{len(t)}.npy")
            if os.path.exists(cache):
                p = np.load(cache)
            else:
                p = np.concatenate([[0], np.flatnonzero(np.asarray(t) == self.EOS) + 1, [len(t)]]).astype(np.int64)
                try:
                    np.save(cache, p)
                except OSError:
                    pass
            ln = np.diff(p)
            k = np.flatnonzero(ln >= min_len)
            S.append(np.full(len(k), s)); St.append(p[k]); L.append(ln[k])
            W.append(ln[k] * self.LONG_WEIGHTS.get(self.src[s], 1.0))
        r = tuple(np.concatenate(z) for z in (S, St, L, W))
        setattr(self, key, r)
        return r

    def batch(self, B: int, T: int, split: str = "train", rng=None, long_frac: float = 0.0):
        """long_frac: share of rows whose window lies inside one long document (>= T/2 tokens, weighted by length),
        so long-range dependencies exist in the window (random windows over short docs have none)."""
        rng = rng or self.rng
        if long_frac > 0:
            x, m = self.batch(B, T, split, rng)
            S, St, L, W = self.long_docs(T // 2)
            nl = int(rng.binomial(B, long_frac))
            if nl and len(S):
                pick = rng.choice(len(S), size=nl, p=W / W.sum())
                for i, j in enumerate(pick):
                    s, st, ln = S[j], St[j], L[j]
                    n = len(self.tok[s])
                    cut = int(n * (1 - self.val_frac))
                    if (split == "train") != (st + ln <= cut):
                        continue                      # keep the train / val split of the random windows
                    o = st + int(rng.integers(0, max(1, ln - T))) if ln > T else st
                    o = min(o, n - T - 1)
                    x[i] = torch.from_numpy(self.tok[s][o:o + T + 1].astype(np.int64))
                    m[i] = torch.from_numpy(self.mask[s][o:o + T + 1].astype(np.float32))
            return x, m
        x = np.zeros((B, T + 1), np.int64)
        m = np.zeros((B, T + 1), np.float32)
        srcs = rng.choice(len(self.src), size=B, p=self.p)
        for i, s in enumerate(srcs):
            n = len(self.tok[s])
            cut = int(n * (1 - self.val_frac))          # last val_frac of every source is held out
            lo, hi = (0, cut - T - 1) if split == "train" else (cut, n - T - 1)
            hi = min(max(lo + 1, hi), n - T)
            lo = max(0, min(lo, hi - 1))
            j = int(rng.integers(lo, hi))
            x[i] = self.tok[s][j:j + T + 1]
            m[i] = self.mask[s][j:j + T + 1]
        return torch.from_numpy(x), torch.from_numpy(m)


class V64:
    """Text <-> compact ids for the v4 vocabulary."""

    def __init__(self, root: str = DATA):
        self.tok = Tokenizer.from_file(TOKP)
        self.keep = np.load(os.path.join(root, "keep.npy"))
        z = np.load(os.path.join(root, "split.npz"))
        self.offs, self.lens, self.flat = z["offs"], z["lens"], z["flat"]
        self.vocab = len(self.keep) + 1

    def __len__(self):
        return self.vocab

    def enc(self, s: str) -> list[int]:
        out = []
        for t in self.tok.encode(s, add_special_tokens=False).ids:
            o, l = self.offs[t], self.lens[t]
            out += self.flat[o:o + l].astype(np.int64).tolist()
        return out

    def dec(self, ids) -> str:
        ids = [int(i) for i in ids if 0 < int(i) <= len(self.keep)]
        return self.tok.decode(self.keep[np.array(ids, np.int64) - 1].tolist()) if ids else ""

    def chat(self, user: str) -> list[int]:
        return self.enc(f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
