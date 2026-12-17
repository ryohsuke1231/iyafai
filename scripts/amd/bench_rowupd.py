"""Row-update kernel: rows per program / warps (memlayer._row_update_all_kernel)."""
import time, torch, triton
import iyafai.v4.memlayer as ML
tab = ML.MemTable(4096, 1536, device="cuda")
M, K = 32768, 128
rows = torch.randint(0, tab.N, (M, K), device="cuda"); w = torch.rand(M, K, device="cuda"); g = torch.randn(M, 1536, device="cuda").bfloat16()
orig = ML.MemTable._step_triton
for RP in (16, 4, 1):
    for nw in (4, 8, 2):
        src = orig
        def step(self, rows, w, g, lr, RP=RP, nw=nw):
            Mq, Kq = rows.shape; flat = rows.reshape(-1).contiguous(); E, N = flat.numel(), self.N; BL = 4096
            cnt = torch.zeros(N, dtype=torch.int32, device="cuda"); ML._count_kernel[(triton.cdiv(E, BL),)](flat, cnt, E, BLOCK=BL)
            nb = triton.cdiv(N, BL); bs = torch.empty(nb, dtype=torch.int32, device="cuda")
            ML._blocksum_kernel[(nb,)](cnt, bs, N, BLOCK=BL); ML._scan_small_kernel[(1,)](bs, nb, BB=triton.next_power_of_2(nb))
            off = torch.empty(N, dtype=torch.int32, device="cuda"); ML._scan_block_kernel[(nb,)](cnt, bs, off, N, BLOCK=BL)
            cur = torch.zeros(N, dtype=torch.int32, device="cuda"); order = torch.empty(E, dtype=torch.int32, device="cuda")
            ML._fill_kernel[(triton.cdiv(E, BL),)](flat, off, cur, order, E, BLOCK=BL)
            torch.cuda.synchronize(); t0 = time.time()
            ML._row_update_all_kernel[(triton.cdiv(N, RP),)](self.V, self.acc, self.hits, cnt, off, order, w.reshape(-1).contiguous(),
                g.contiguous(), 0.01, 1e-8, 1, Kq, self.dv, N, RP=RP, BD=2048, num_warps=nw)
            torch.cuda.synchronize(); return time.time() - t0
        ts = [step(tab, rows, w, g, 0.01) for _ in range(4)][1:]
        print(f"RP={RP} warps={nw}: row kernel {min(ts)*1e3:.1f} ms", flush=True)
