"""iGPU training hang repro: small transformer LM training loop, prints per-step time."""
import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
L = int(sys.argv[1]) if len(sys.argv) > 1 else 3; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 50
dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[sys.argv[3] if len(sys.argv) > 3 else "fp32"]
dev = "cuda"
print(torch.__version__, torch.cuda.get_device_name(0), os.environ.get("HSA_OVERRIDE_GFX_VERSION"), flush=True)
layer = lambda: nn.TransformerEncoderLayer(256, 4, 1024, batch_first=True, norm_first=True)
m = nn.Sequential(nn.Embedding(4096, 256), *[layer() for _ in range(L)], nn.Linear(256, 4096)).to(dev)
opt = torch.optim.AdamW(m.parameters(), 1e-3)
mask = nn.Transformer.generate_square_subsequent_mask(128, device=dev)
for s in range(steps):
    t0 = time.time()
    x = torch.randint(0, 4096, (16, 129), device=dev)
    h = m[0](x[:, :-1])
    for l in m[1:-1]:
        h = l(h, src_mask=mask, is_causal=True)
    with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        lg = m[-1](h)
    loss = F.cross_entropy(lg.float().reshape(-1, 4096), x[:, 1:].reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step(); torch.cuda.synchronize()
    print(f"step {s} loss {loss.item():.3f} {time.time()-t0:.3f}s", flush=True)
print("DONE", flush=True)
