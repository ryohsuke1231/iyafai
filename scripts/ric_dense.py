"""Dense retriever for RIC (owner OK 2026-12-17: a small embedding model may run at inference): multilingual-e5-small
(MIT, 118M, 384-d) embeddings of the chunks of a RIC index (scripts/ric_build.py), restricted to some sources.

  python3 scripts/ric_dense.py embed --ric work/ric_wiki --sources wiki_ja,wiki_en --out work/dense_wiki
Search (used by ric_qa.py --dense): Dense(out).search(["question", ...], topn) -> global chunk ids.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from ric_build import Index, sources               # noqa: E402

MODEL = "intfloat/multilingual-e5-small"
G = {}


def _init(ric):
    from iyafai.v4.data import V64
    G["ix"] = Index(ric)
    G["srcs"] = sources(G["ix"].meta["data"], G["ix"].meta.get("extra"))
    G["v"] = V64(G["ix"].meta["data"])


def _decode(cids):
    ix, srcs, v = G["ix"], G["srcs"], G["v"]
    return [v.dec(ix.chunk(srcs, int(c))[1]) for c in cids]


def load_model(dev):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    m = AutoModel.from_pretrained(MODEL, dtype=torch.float16).to(dev).eval()
    return tok, m


@torch.no_grad()
def encode(tok, m, texts, dev, prefix, maxlen=192):
    b = tok([prefix + t for t in texts], padding=True, truncation=True, max_length=maxlen, return_tensors="pt").to(dev)
    h = m(**b).last_hidden_state
    msk = b["attention_mask"].unsqueeze(-1).to(h.dtype)
    e = (h * msk).sum(1) / msk.sum(1)
    return torch.nn.functional.normalize(e.float(), dim=-1).half()


def cmd_embed(a):
    os.makedirs(a.out, exist_ok=True)
    ix = Index(a.ric)
    srcs = sources(ix.meta["data"], ix.meta.get("extra"))
    names = [n for n, _, _ in srcs]
    want = set(a.sources.split(","))
    base = list(ix.meta["base"]) + [ix.meta["N"]]
    cids = np.concatenate([np.arange(base[i], base[i + 1]) for i, n in enumerate(names) if n in want])
    N = len(cids)
    np.save(os.path.join(a.out, "cid.npy"), cids)
    E = np.lib.format.open_memmap(os.path.join(a.out, "emb.npy"), "w+", np.float16, (N, 384))
    tok, m = load_model(a.device)
    S = 4096
    shards = [cids[i:i + S] for i in range(0, N, S)]
    t0, done = time.time(), 0
    with Pool(a.workers, initializer=_init, initargs=(a.ric,)) as pool:
        for k, texts in enumerate(pool.imap(_decode, shards, chunksize=1)):
            out = [encode(tok, m, texts[j:j + a.batch], a.device, "passage: ") for j in range(0, len(texts), a.batch)]
            E[k * S:k * S + len(texts)] = torch.cat(out).cpu().numpy()
            done += len(texts)
            if k % 100 == 0:
                print(f"{done}/{N} {time.time()-t0:.0f}s", flush=True)
    E.flush()
    print("embed done", flush=True)


class Dense:
    def __init__(self, d, dev="cuda"):
        self.cid = np.load(os.path.join(d, "cid.npy"))
        self.E = torch.from_numpy(np.load(os.path.join(d, "emb.npy"), mmap_mode="r")[:]).to(dev)
        self.tok, self.m = load_model(dev)
        self.dev = dev

    def search(self, qs, topn=24, blk=1024, nblk=48):
        """Exact top-n without GPU sort/top-k (torch.topk over millions of columns uses radix select, which deadlocked
        every process on the shared MI300X 2026-12-17 00:00): GPU block maxima (a plain reduction), CPU picks the best
        nblk blocks (topn <= nblk makes this exact), GPU gathers their scores, CPU ranks them."""
        q = encode(self.tok, self.m, qs, self.dev, "query: ")
        N = self.E.shape[0]
        nb = (N + blk - 1) // blk
        out = []
        for i in range(0, q.shape[0], 64):
            s = q[i:i + 64] @ self.E.T                                   # (b, N) fp16
            s = torch.nn.functional.pad(s, (0, nb * blk - N), value=-1e4).view(s.shape[0], nb, blk)
            bm = s.amax(-1).float().cpu().numpy()
            bi = np.argpartition(-bm, nblk - 1, axis=1)[:, :nblk]
            g = torch.from_numpy(bi).to(self.dev)
            sc = torch.gather(s, 1, g[..., None].expand(-1, -1, blk)).float().cpu().numpy().reshape(len(bi), -1)
            idx = (bi[..., None] * blk + np.arange(blk)).reshape(len(bi), -1)
            o = np.argsort(-sc, axis=1)[:, :topn]
            out += [self.cid[r] for r in np.take_along_axis(idx, o, 1)]
            del s
        return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed"])
    ap.add_argument("--ric", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", default="wiki_ja,wiki_en")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cmd_embed(a)


if __name__ == "__main__":
    main()
