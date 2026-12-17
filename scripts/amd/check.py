"""On the MI300X: (1) fla kernel vs our PyTorch chunk form (forward + grads), (2) tokens/s of the lm preset.
usage: PYTHONPATH=src python scripts/amd/check.py"""
import os, time, torch
from iyafai.v4 import layers as L
dev = "cuda"
torch.manual_seed(0)
B, H, T, D = 2, 4, 512, 64
q, k, v = (torch.randn(B, H, T, D, device=dev, requires_grad=True) for _ in range(3))
g = -torch.rand(B, H, T, device=dev) * 0.1
beta = torch.rand(B, H, T, device=dev)
def run(fla):
    L.USE_FLA = fla
    for t in (q, k, v): t.grad = None
    kn = torch.nn.functional.normalize(k, dim=-1)
    o, S = L.delta_rule(q * D ** -0.5, kn, v, g, beta)
    (o.square().mean() + S.square().mean()).backward()
    return o.detach(), S.detach(), [t.grad.clone() for t in (q, k, v)]
ok = True
try:
    a = run(True); b = run(False)
    err = max((x - y).abs().max().item() for x, y in zip([a[0], a[1]] + a[2], [b[0], b[1]] + b[2]))
    print("fla vs torch max abs err", err); ok = err < 2e-2
except Exception as e:
    print("fla failed:", repr(e)[:300]); ok = False
print("USE FLA:", ok, "-> export V4_FLA=%d" % int(ok))
L.USE_FLA = ok
from iyafai.v4.core import Core, CoreConfig
from iyafai.v4.lm import PRESETS
for name, d, h in [("M500", 1536, 12), ("M1B", 2048, 16)]:
    cfg = CoreConfig(vocab=65536, d=d, heads=h, **PRESETS[name]); m = Core(cfg).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
    x = torch.randint(1, 65536, (8, 2049), device=dev)
    from iyafai.v4.core import chunked_ce
    for i in range(6):
        if i == 2: torch.cuda.synchronize(); t0 = time.time()
        m.new_step()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hdn = m.hidden(x[:, :-1])[0]
            loss = chunked_ce(m, hdn, x[:, 1:], torch.ones_like(x[:, 1:], dtype=torch.float))
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print(name, "tok/s", round(8 * 2048 * 4 / (time.time() - t0)), "mem GB", round(torch.cuda.max_memory_allocated() / 1e9, 1))
    del m, opt; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
