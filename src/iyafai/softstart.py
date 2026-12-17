"""GPU soft start: raise the GPU load gradually before a training loop begins.

Why (2026-12-14): the secondary PC (DeepCool DA850R Gold) cut power 4 times in one day, 3 of them within seconds of
a training run starting on an idle GPU. At idle the GPU sits at ~210 MHz; the first kernels boost it to its highest
clock and voltage, and the full load lands on top of that in microseconds. The 12 V rail logged every 2 s stayed at
12.05-12.12 V, so the suspect is that load step (PSU protection latch), not a sustained overload.

ramp() runs matmuls of growing size for `seconds` (small kernels use few SMs, so the current rises gradually), then
returns right before the caller's loop, so the GPU goes from "almost full" to "full" instead of from idle.
Disable with IYAFAI_NO_SOFTSTART=1.
"""
from __future__ import annotations

import os
import time

import torch


def ramp(device, seconds: float = 20.0) -> None:
    if not str(device).startswith("cuda") or not torch.cuda.is_available() or os.environ.get("IYAFAI_NO_SOFTSTART"):
        return
    seconds = float(os.environ.get("IYAFAI_SOFTSTART_SEC", seconds))
    nmax = 4096
    a = torch.randn(nmax, nmax, device=device, dtype=torch.float16)
    t0 = time.time()
    while (el := time.time() - t0) < seconds:
        frac = el / seconds
        n = max(64, int(nmax * frac ** 1.5) // 64 * 64)       # kernel size (and so SMs busy / current) grows with time
        x = a[:n, :n]
        for _ in range(8):
            x @ x
        torch.cuda.synchronize(device)
        time.sleep(0.004 * (1 - frac))                        # short gaps early on, none at the end
    for _ in range(16):                                       # hold full size for a moment, then hand over
        a @ a
    torch.cuda.synchronize(device)
    del a
    print(f"softstart: GPU load ramped over {seconds:.0f}s", flush=True)
