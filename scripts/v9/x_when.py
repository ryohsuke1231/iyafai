"""X-WHEN (12-28 night): diagnostic for "pause and think where it is hard" - no training of the generator.
For a core0 checkpoint with a loop (val_r1..rR readouts), per token: gain g = nll(r1) - nll(rR).
  1) concentration: how much of the total gain sits in the top 5/10/20% tokens; share of tokens that get worse
  2) oracle policy: think (use rR) only at the top-k% true-gain tokens -> CE vs r1 / rR everywhere
  3) predictability: ridge from the r1 state (+ r1 entropy, max-prob) -> predicted gain on held-out windows;
     policy CE when thinking at the predicted top-k% vs the r1-entropy top-k% vs random k%
Caveat: rR is run for the whole window (later passes attend to earlier tokens' rR states), so "think only at t" is
approximated by mixing per-token outputs of two full runs.
  python scripts/v9/x_when.py --ckpt artifacts/v9/loopc_loop2_s1/ckpt.pt --windows 96 --out artifacts/v9/x_when_loop2_s1.json
"""
import argparse, json, os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core0 import Core0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"); ap.add_argument("--windows", type=int, default=96); ap.add_argument("--out")
    ap.add_argument("--threads", type=int, default=6); ap.add_argument("--r", type=int, default=0, help="deep readout (default = loop_r)")
    c = ap.parse_args(); torch.set_num_threads(c.threads)
    s = torch.load(c.ckpt, map_location="cpu", weights_only=False); a = argparse.Namespace(**s["args"])
    D = a.data; E = np.load(os.path.join(D, a.emb)).astype(np.float32); vmap = np.load(os.path.join(D, a.emb.replace(".npy", "_vmap.npy")))
    V = E.shape[0]
    va = np.memmap(os.path.join(D, "val.u32"), np.uint32, "r")
    m = Core0(E, V, a.d, a.layers, a.heads, a.seq, fdim=0, inject_at=[int(x) for x in a.inject_at.split(",")], hash_rows=a.hash_rows, copy=a.copy,
              loop_top=a.loop_top, loop_r=a.loop_r, loop_gate_init=a.loop_gate_init, loop_inject=a.loop_inject,
              loop_core=tuple(int(v) for v in a.loop_core.split(':')) if getattr(a, "loop_core", "") else None,
              loop_step=getattr(a, "loop_step", False))
    miss = m.load_state_dict(s["model"], strict=False).missing_keys
    assert all(k.startswith("emb.") for k in miss), miss
    m.eval(); R = c.r or a.loop_r
    starts = list(range(0, len(va) - a.seq - 1, (len(va) - a.seq - 1) // c.windows))[:c.windows]
    N1, NR, H1, ENT, PMAX, WIN = [], [], [], [], [], []
    with torch.no_grad():
        for wi, s0 in enumerate(starts):
            x = torch.from_numpy(vmap[np.asarray(va[s0: s0 + a.seq + 1]).astype(np.int64)])[None]
            xi, y = x[:, :-1], x[:, 1:]
            out = {}
            for r in (1, R):
                m.cur_r = r; h, _ = m(xi); lg = m.head(h).float()[0]
                lsm = lg.log_softmax(-1); out[r] = (h[0].float(), -lsm.gather(-1, y[0][:, None]).squeeze(-1), lsm)
            N1.append(out[1][1]); NR.append(out[R][1]); H1.append(out[1][0])
            p = out[1][2].exp(); ENT.append(-(p * out[1][2]).sum(-1)); PMAX.append(p.max(-1).values)
            WIN.append(torch.full((a.seq,), wi))
    n1, nr, h1, ent, pmax, win = map(torch.cat, (N1, NR, H1, ENT, PMAX, WIN))
    g = n1 - nr; T = len(g); res = {"ckpt": c.ckpt, "R": R, "tokens": T, "ce_r1": n1.mean().item(), f"ce_r{R}": nr.mean().item()}
    pos = g.clamp(min=0); gs = g.sort(descending=True).values
    res["share_tokens_better"] = (g > 0).float().mean().item(); res["mean_gain"] = g.mean().item()
    for k in (5, 10, 20, 30, 50):
        kk = int(T * k / 100)
        res[f"top{k}_share_of_positive_gain"] = (gs[:kk].clamp(min=0).sum() / pos.sum()).item()
        res[f"oracle_top{k}_ce"] = (n1.mean() - gs[:kk].sum() / T).item()
    res["oracle_all_positive_ce"] = (n1.mean() - pos.sum() / T).item()
    # predictability: ridge on held-out windows (fit on even windows, test on odd)
    feat = torch.cat([h1, ent[:, None], pmax[:, None], torch.ones(T, 1)], 1)
    tr, te = (win % 2 == 0), (win % 2 == 1)
    X, Y = feat[tr], g[tr]; lam = 10.0
    w = torch.linalg.solve(X.T @ X + lam * torch.eye(X.shape[1]), X.T @ Y)
    pred = feat[te] @ w; gt = g[te]; n1t = n1[te]; Tt = len(gt)
    res["pred_corr"] = torch.corrcoef(torch.stack([pred, gt]))[0, 1].item()
    res["entropy_corr"] = torch.corrcoef(torch.stack([ent[te], gt]))[0, 1].item()
    gen = torch.Generator().manual_seed(0)
    for k in (10, 20, 30, 50):
        kk = int(Tt * k / 100)
        for name, score in (("pred", pred), ("entropy", ent[te]), ("random", torch.rand(Tt, generator=gen))):
            idx = score.topk(kk).indices
            res[f"policy_{name}_top{k}_ce"] = (n1t.mean() - gt[idx].sum() / Tt).item()
        res[f"policy_oracle_top{k}_ce"] = (n1t.mean() - gt.topk(kk).values.sum() / Tt).item()
    res["heldout_ce_r1"] = n1t.mean().item(); res[f"heldout_ce_r{R}"] = (n1t - gt).mean().item()
    print(json.dumps(res, indent=1))
    json.dump(res, open(c.out, "w"), indent=1)


if __name__ == "__main__":
    main()
