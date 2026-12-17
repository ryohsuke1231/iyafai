"""memlayer: Triton row update == torch reference (up to stochastic rounding), speed of lookup/gather/step at main size.
usage (rocm container): PYTHONPATH=src python3 scripts/amd/test_memtable.py [n_keys dv tokens]"""
import sys, time, torch
from iyafai.v4.memlayer import MemTable, MemLayer
torch.manual_seed(0)
dev = "cuda"
# 1) correctness on a small table
t1 = MemTable(64, 96, device=dev); t2 = MemTable(64, 96, device=dev)
t2.V.copy_(t1.V)
M, K = 3000, 16
rows = torch.randint(0, 64 * 64, (M, K), device=dev); rows[:100] = 7        # one hot row
w = torch.rand(M, K, device=dev); g = torch.randn(M, 96, device=dev).bfloat16()
t1._step_torch(rows, w, g, 0.01); t2._step_triton(rows, w, g, 0.01)
dv = (t1.V.float() - t2.V.float()).abs(); ulp = t1.V.float().abs() * 2 ** -7 + 1e-30
print("acc rel err", ((t1.acc - t2.acc).abs().max() / t1.acc.max()).item(), "V max diff in ulps", (dv / ulp).max().item(),
      "hits equal", torch.equal(t1.hits, t2.hits), flush=True)
# 2) speed at a realistic size
nk, d, ntok = (int(a) for a in (sys.argv[1:4] if len(sys.argv) > 3 else (4096, 1536, 32768)))
tab = MemTable(nk, d, device=dev); tid = None
from iyafai.v4.memlayer import register_table
tid = register_table(tab)
lay = MemLayer(d, nk, d).to(dev); lay.attach(tid); torch.nn.init.normal_(lay.o.weight, std=0.02)
x = torch.randn(1, ntok, d, device=dev, requires_grad=True)
for i in range(6):
    if i == 2:
        torch.cuda.synchronize(); t0 = time.time(); tt = [0.0, 0.0, 0.0]
    a = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = lay(x)
    torch.cuda.synchronize(); b = time.time()
    y.float().pow(2).mean().backward()
    torch.cuda.synchronize(); c = time.time()
    tab.step(); torch.cuda.synchronize(); e = time.time()
    if i >= 2:
        tt[0] += b - a; tt[1] += c - b; tt[2] += e - c
print(f"table {tab.bytes()/1e9:.1f} GB, {ntok} tokens: fwd {tt[0]/4*1e3:.0f} ms, bwd {tt[1]/4*1e3:.0f} ms, step {tt[2]/4*1e3:.0f} ms;"
      f" peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB", tab.stats(), flush=True)
import os
if os.environ.get("PROF"):
    P = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
    with P:
        for _ in range(2):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = lay(x)
            y.float().pow(2).mean().backward(); tab.step()
        torch.cuda.synchronize()
    print(P.key_averages().table(sort_by="self_cuda_time_total", row_limit=25, max_name_column_width=70), flush=True)
# 3) Triton gather fwd/bwd == torch reference
import iyafai.v4.memlayer as ML
rows = torch.randint(0, tab.N, (500, 128), device=dev); w = torch.rand(500, 128, device=dev, requires_grad=True)
o1 = ML._Gather.apply(w, rows, tid); gg = torch.randn_like(o1, dtype=torch.float32); (o1.float() * gg).sum().backward()
dw1 = w.grad.clone(); w.grad = None; tab.pending.clear()
ref = (w[..., None] * tab.V[rows].float()).sum(1); (ref * gg.bfloat16().float()).sum().backward()
print("gather fwd rel", ((o1.float() - ref).norm() / ref.norm()).item(), "dw rel", ((dw1 - w.grad).norm() / w.grad.norm()).item())
