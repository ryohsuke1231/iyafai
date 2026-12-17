"""Fused DeltaNet layer path (layers.USE_FUSED) vs the reference path: outputs, final state, conv carry, all grads.
usage (rocm container): PYTHONPATH=src python3 scripts/amd/test_fused.py"""
import time, torch
import iyafai.v4.layers as L

torch.manual_seed(0)
dev = "cuda"
for (B, T, d, H) in [(2, 256, 512, 4), (2, 1000, 768, 12), (4, 2048, 1536, 12)]:
    lay = L.DeltaLayer(d, H).to(dev)
    x = torch.randn(B, T, d, device=dev, requires_grad=True)
    S0 = torch.randn(B, H, d // H, d // H, device=dev) * 0.1
    res = {}
    for fused in (False, True):
        L.USE_FUSED = fused
        lay.zero_grad(); x.grad = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y, st = lay(x, {"S": S0})
        (y.float().pow(2).mean() + st["S"].float().pow(2).mean()).backward()
        res[fused] = (y.float().detach(), st["S"].float().detach(), st["conv"].float().detach(), x.grad.clone(),
                      {n: p.grad.clone() for n, p in lay.named_parameters() if p.grad is not None})
    rel = lambda a, b: ((a - b).norm() / (b.norm() + 1e-12)).item()
    r0, r1 = res[False], res[True]
    print(f"B{B} T{T} d{d} H{H}: y {rel(r1[0], r0[0]):.4f} S {rel(r1[1], r0[1]):.4f} conv {rel(r1[2], r0[2]):.4f} "
          f"dx {rel(r1[3], r0[3]):.4f}", {n: round(rel(r1[4][n], g), 4) for n, g in r0[4].items()}, flush=True)
    # speed (fwd+bwd), no initial state
    for fused in (False, True):
        L.USE_FUSED = fused
        for i in range(13):
            if i == 3:
                torch.cuda.synchronize(); t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y, _ = lay(x)
            y.float().pow(2).mean().backward()
        torch.cuda.synchronize()
        print(f"   fused={fused}: {(time.time() - t0) / 10 * 1e3:.1f} ms/iter", flush=True)
