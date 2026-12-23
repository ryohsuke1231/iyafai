"""Fetch DeepSeek-V4.1-Flash Engram (layer 1) rows for head 0 of each n-gram order (2,3,4) via HTTP Range: weight fp8 [P,256] + e8m0
scale [P,8] per head, plus q/k/wkv (small). ~12.7 GB total, resumable (appends). User approved partial download 2026-12-23. MIT weights."""
import json, os, struct, sys, time
import numpy as np, requests
sys.path.insert(0, "artifacts/v7/deepseek_ref")
import engram as en
OUT = "data/ds_engram"
URL = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main/model-00047-of-00048.safetensors"
layer_ids = (1, 14); max_ng, n_heads = 4, 8; seen = set(); primes = []
for _ in layer_ids:
    per = []
    for _ in range(max_ng - 1):
        cur = 16_000_000 - 1; s = []
        for _ in range(n_heads):
            cur = en.find_next_prime(cur, seen); seen.add(cur); s.append(cur)
        per.append(s)
    primes.append(per)
flat = [p for per in primes[0] for p in per]; offs = np.cumsum([0, *flat[:-1]])
sess = requests.Session()
hl = struct.unpack("<Q", sess.get(URL, headers={"Range": "bytes=0-7"}).content)[0]
meta = json.loads(sess.get(URL, headers={"Range": f"bytes=8-{8+hl-1}"}).content); d0 = 8 + hl
json.dump({"primes_l1": primes[0], "offsets_l1": [int(x) for x in offs]}, open(f"{OUT}/layout.json", "w"))

def fetch(name, start, end, step=64 << 20):
    path = f"{OUT}/{name}"; have = os.path.getsize(path) if os.path.exists(path) else 0
    with open(path, "ab") as f:
        pos = start + have
        while pos < end:
            e = min(end, pos + step)
            for t in range(10):
                try:
                    r = sess.get(URL, headers={"Range": f"bytes={d0+pos}-{d0+e-1}"}, timeout=120)
                    if len(r.content) == e - pos: break
                except Exception as ex:
                    print("retry", ex, flush=True)
                time.sleep(5)
            f.write(r.content); pos = e
            print(f"{time.strftime('%H:%M:%S')} {name} {(pos-start)/1e9:.2f}/{(end-start)/1e9:.2f} GB", flush=True)

for k in ["layers.1.engram.q_weight", "layers.1.engram.k_weight", "layers.1.engram.wkv.weight", "layers.1.engram.wkv.scale"]:
    s, e = meta[k]["data_offsets"]; fetch(k.split("engram.")[1], s, e)
json.dump({k: meta[k] for k in meta if "layers.1.engram" in k}, open(f"{OUT}/meta.json", "w"), indent=1)
wo = meta["layers.1.engram.embed.weight"]["data_offsets"][0]; so = meta["layers.1.engram.embed.scale"]["data_offsets"][0]
for ng in range(3):
    h = ng * n_heads; r0, r1 = int(offs[h]), int(offs[h] + flat[h])
    fetch(f"ng{ng+2}_h0.scale", so + r0 * 8, so + r1 * 8)
    fetch(f"ng{ng+2}_h0.w", wo + r0 * 256, wo + r1 * 256)
print("fetch done", flush=True)
