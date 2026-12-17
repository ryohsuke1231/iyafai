"""Throughput bench of the M500 pretraining step on one GPU: time split (fwd / bwd / opt) and variants.
usage (in the rocm container): PYTHONPATH=src python3 scripts/amd/bench.py [variant ...]
variants: base b32 b64 compile adamw nockpt r1 prof"""
import sys, time, torch, torch.nn.functional as F
from iyafai.v4.core import Core, CoreConfig, chunked_ce, fast_state
from iyafai.v4.lm import PRESETS
from iyafai.v4.optim import Combo

dev = "cuda"
import torch._dynamo as _dyn
_dyn.config.cache_size_limit = 512
_dyn.config.accumulated_cache_size_limit = 4096
V, D, H, T = 65537, 1536, 12, 2048


def build(r=None, d=None, h=None, **arch):
    p = dict(PRESETS["M500"]); p.update(arch)
    if r:
        p["r_train"] = (r, r)
    core = Core(CoreConfig(vocab=V, d=d or D, heads=h or H, **p)).to(dev)
    return core


def bench(name, B=16, accum=2, compile_=False, opt_name="muon", ckpt_ce=True, r=None, mem=0.25, steps=12, prof=False,
          arch=None, pkm=None, T_=None):
    global T
    T = T_ or 2048
    torch.manual_seed(0)
    arch = dict(arch or {})
    if pkm:
        arch.update(mem_keys=pkm[0], mem_blocks=pkm[1])
    core = build(r, **arch)
    tab = None
    if pkm:
        from iyafai.v4.memlayer import MemTable
        tab = MemTable(pkm[0], core.cfg.d, device=dev)
        core.attach_table(tab)
        print(f"table {tab.bytes()/1e9:.1f} GB", flush=True)
    opt = Combo(core, 6e-4, fused=True) if opt_name == "muon" else torch.optim.AdamW(core.parameters(), lr=6e-4, fused=True)
    fwd = torch.compile(core.hidden) if compile_ else core.hidden
    tt = {"fwd": 0.0, "bwd": 0.0, "opt": 0.0}
    n_tok = 0
    sync = torch.cuda.synchronize

    def ce(h, y):
        if ckpt_ce:
            return chunked_ce(core, h, y, torch.ones_like(y, dtype=torch.float32))
        lg = core.logits(h).float()
        return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
    for s in range(steps + 3):
        if s == 3:
            for k in tt:
                tt[k] = 0.0
            n_tok = 0
            t_all = time.time()
        if prof and s == 3:
            P = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            P.__enter__()
        for a in range(accum):
            core.new_step()
            x = torch.randint(1, V, (B, T + 1), device=dev)
            sync(); t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if mem and (s * accum + a) % int(1 / mem) == 0:
                    cut = T // 2
                    _, st = core.hidden(x[:, :cut], return_state=True)
                    h = core.hidden(x[:, cut:-1], state=fast_state(st), drop_attn_cache=True)
                    loss = ce(h, x[:, cut + 1:])
                else:
                    h = fwd(x[:, :-1])
                    loss = ce(h, x[:, 1:])
            sync(); t1 = time.time()
            (loss / accum).backward()
            sync(); t2 = time.time()
            tt["fwd"] += t1 - t0; tt["bwd"] += t2 - t1
            n_tok += B * T
        t0 = time.time()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if tab is not None:
            tab.step()
        sync(); tt["opt"] += time.time() - t0
        if prof and s == 5:
            P.__exit__(None, None, None)
            print(P.key_averages().table(sort_by="self_cuda_time_total", row_limit=40, max_name_column_width=90), flush=True)
            return
    el = time.time() - t_all
    mem_gb = torch.cuda.max_memory_allocated() / 1e9
    tot = sum(tt.values())
    from iyafai.v4.core import count_params
    npar = count_params(core, True) / 1e6
    print(f"{name:10s} {npar:5.0f}M tok/s {n_tok / el:8.0f} Mparam*tok/s {npar * n_tok / el / 1e3:6.0f}k  fwd {tt['fwd'] / tot:.0%} bwd {tt['bwd'] / tot:.0%} opt {tt['opt'] / tot:.0%}"
          f"  mem {mem_gb:.0f} GB", flush=True)
    del core, opt, tab
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()


V_ = {
    "base": dict(),
    "nomem": dict(mem=0),
    "b32": dict(B=32, accum=1),
    "b64": dict(B=64, accum=1),
    "compile": dict(compile_=True, mem=0),
    "adamw": dict(opt_name="adamw"),
    "nockpt": dict(ckpt_ce=False),
    "r1": dict(r=1),
    "r3": dict(r=3),
    "prof": dict(prof=True, mem=0),
    "c_prof": dict(compile_=True, prof=True, r=2, mem=0),
    "c_base": dict(compile_=True, r=2, mem=0, steps=10),
    "c_w2048": dict(compile_=True, r=2, mem=0, steps=10, arch=dict(d=2048, h=16)),
    "c_w2560": dict(compile_=True, r=2, mem=0, steps=10, arch=dict(d=2560, h=20)),
    "c_w2048s": dict(compile_=True, r=2, mem=0, steps=10, arch=dict(d=2048, h=16, prelude="DDA", core="DDDA", coda="DDA")),
    "c_w3072s": dict(compile_=True, r=2, mem=0, steps=10, arch=dict(d=3072, h=24, prelude="DA", core="DDDA", coda="DA")),
    "c_dk256": dict(compile_=True, r=2, mem=0, steps=10, arch=dict(h=6)),
    "c_b8": dict(compile_=True, r=2, mem=0, steps=10, B=8, accum=4),
    "c_b32": dict(compile_=True, r=2, mem=0, steps=10, B=32, accum=1),
    # large product-key memory (memlayer.py): table 2^24 rows x 1536 bf16 = 52 GB, 2 layers (prelude end, coda end)
    "c_pkm1k": dict(compile_=True, r=2, mem=0, steps=10, B=32, accum=1, pkm=(1024, "p3,c3")),
    "c_pkm4k": dict(compile_=True, r=2, mem=0, steps=10, B=32, accum=1, pkm=(4096, "p3,c3")),
    "c_pkm5k": dict(compile_=True, r=2, mem=0, steps=10, B=32, accum=1, pkm=(5792, "p3,c3")),
    "c_pkm4k3": dict(compile_=True, r=2, mem=0, steps=10, B=32, accum=1, pkm=(4096, "p1,p3,c3")),
    "c_pkm_prof": dict(compile_=True, r=2, mem=0, steps=10, B=32, accum=1, pkm=(4096, "p3,c3"), prof=True),
    "c_b16": dict(compile_=True, r=2, mem=0, steps=10, B=16, accum=1),
    "c_b16m": dict(compile_=True, r=2, mem=0.5, steps=10, B=16, accum=2),
    "c_pkm4k16": dict(compile_=True, r=2, mem=0, steps=10, B=16, accum=1, pkm=(4096, "p3,c3")),
    "c_pkm5k16": dict(compile_=True, r=2, mem=0, steps=10, B=16, accum=1, pkm=(5792, "p3,c3")),
    # long context: same tokens per step
    "c_T8k": dict(compile_=True, r=2, mem=0, steps=8, B=8, accum=1, T_=8192),
    "c_T16k": dict(compile_=True, r=2, mem=0, steps=8, B=4, accum=1, T_=16384),
    "c_T16k2": dict(compile_=True, r=2, mem=0, steps=6, B=2, accum=1, T_=16384),
    "c_T16k2m": dict(compile_=True, r=2, mem=0.5, steps=6, B=2, accum=2, T_=16384),
    "c_T32k": dict(compile_=True, r=2, mem=0, steps=6, B=2, accum=1, T_=32768),
}
for v in (sys.argv[1:] or ["base", "nomem", "b32", "adamw", "nockpt", "r1"]):
    try:
        bench(v, **V_[v])
    except Exception as e:
        print(v, "FAILED", repr(e)[:300], flush=True)
        torch.cuda.empty_cache()
