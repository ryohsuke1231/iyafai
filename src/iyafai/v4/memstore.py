"""SSD hippocampus (V4_SPEC §4.2): append-only store of memories made by reading.

Each memory = a key vector (RAM, for addressing) + a payload of fp16 tensors on SSD (state snapshot factors,
memory-net LoRA factors, or anything else) + optional raw text card + topic id. Payloads of one topic are written
next to each other, so a topic switch is one sequential read (never per-token SSD reads).

  st = MemStore(path, d_key)            # opens or creates
  i = st.add(key, {"A": t1, "B": t2}, text="...", topic=3)
  ids, sc = st.search(query, k=8)       # cosine on keys (RAM)
  mems = st.load(ids)                   # list of {name: tensor} read from SSD
  st.load_topic(3)                      # bulk read of one topic
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch


class MemStore:
    def __init__(self, path: str, d_key: int):
        self.path, self.d = path, d_key
        os.makedirs(path, exist_ok=True)
        self.f_payload = os.path.join(path, "payload.f16")
        self.f_index = os.path.join(path, "index.jsonl")
        self.f_keys = os.path.join(path, "keys.f32")
        self.index = []
        if os.path.exists(self.f_index):
            self.index = [json.loads(l) for l in open(self.f_index)]
        n = len(self.index)
        self.keys = np.fromfile(self.f_keys, np.float32).reshape(-1, d_key)[:n] if n else np.zeros((0, d_key), np.float32)
        self._mm = None

    def __len__(self):
        return len(self.index)

    def add(self, key, payload: dict, text: str = "", topic: int = -1, meta: dict | None = None) -> int:
        key = np.asarray(key.detach().float().cpu() if torch.is_tensor(key) else key, np.float32).reshape(-1)
        key = key / max(1e-6, float(np.linalg.norm(key)))
        off = os.path.getsize(self.f_payload) if os.path.exists(self.f_payload) else 0
        shapes = {}
        with open(self.f_payload, "ab") as f:
            for name, t in payload.items():
                a = t.detach().to(torch.float16).cpu().numpy()
                shapes[name] = list(a.shape)
                f.write(a.tobytes())
        rec = {"off": off // 2, "shapes": shapes, "text": text, "topic": topic, **(meta or {})}
        with open(self.f_index, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with open(self.f_keys, "ab") as f:
            f.write(key.tobytes())
        self.index.append(rec)
        self.keys = np.concatenate([self.keys, key[None]], 0)
        self._mm = None
        return len(self.index) - 1

    def search(self, query, k: int = 8, topic: int | None = None):
        q = np.asarray(query.detach().float().cpu() if torch.is_tensor(query) else query, np.float32).reshape(-1)
        q = q / max(1e-6, float(np.linalg.norm(q)))
        sc = self.keys @ q
        if topic is not None:
            sc = np.where(np.array([r["topic"] == topic for r in self.index]), sc, -np.inf)
        ids = np.argsort(-sc)[:k]
        return ids.tolist(), sc[ids].tolist()

    def _payload(self):
        if self._mm is None:
            self._mm = np.memmap(self.f_payload, np.float16, "r")
        return self._mm

    def load(self, ids, device="cpu") -> list[dict]:
        mm = self._payload()
        out = []
        for i in sorted(ids, key=lambda j: self.index[j]["off"]):      # sequential order on disk
            r = self.index[i]
            o, d = r["off"], {}
            for name, shp in r["shapes"].items():
                n = int(np.prod(shp))
                d[name] = torch.from_numpy(np.array(mm[o:o + n]).reshape(shp)).to(device)
                o += n
            out.append((i, d))
        order = {i: d for i, d in out}
        return [order[i] for i in ids]

    def load_topic(self, topic: int, device="cpu"):
        ids = [i for i, r in enumerate(self.index) if r["topic"] == topic]
        return ids, self.load(ids, device)


def pack_state(state: dict, rank: int | None = None) -> dict:
    """Fast-weight snapshot -> payload. rank=None stores S; otherwise its SVD factors U*s (Dk,r) and V (r,Dv)."""
    out = {}
    for (blk, it), v in state.items():
        S = v["S"].float()
        name = f"{blk}.{it}"
        if rank is None:
            out[name] = S
        else:
            U, s, Vh = torch.linalg.svd(S, full_matrices=False)
            out[name + ".u"] = U[..., :rank] * s[..., None, :rank]
            out[name + ".v"] = Vh[..., :rank, :]
    return out


def unpack_state(payload: dict) -> dict:
    st = {}
    for name, t in payload.items():
        if name.endswith(".v"):
            continue
        base = name[:-2] if name.endswith(".u") else name
        blk, it = base.rsplit(".", 1)
        S = t.float() @ payload[base + ".v"].float() if name.endswith(".u") else t.float()
        st[(blk, int(it))] = {"S": S}
    return st
