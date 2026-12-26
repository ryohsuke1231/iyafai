"""Re-evaluate X-ERR ThinkReg checkpoints with n=1000 per length (eval n=200 had +-.03 noise), soft vs one-hot snapped state."""
import json, random, sys, os
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import x_think_reg as X
torch.set_num_threads(2)
out = {}
for d in sys.argv[1:]:
    ck = torch.load(os.path.join(d, "ckpt.pt"), map_location="cpu")
    a = ck["args"]; m = X.ThinkReg(enc=a["enc"], hid=a["hid"], gated=a["gated"]); m.load_state_dict(ck["model"]); m.eval()
    res = {}
    for L in [8, 16, 32, 64]:
        rng = random.Random(4242 + L); acc = [0, 0]; n = 0
        for _ in range(5):
            lids, qids, tg, qv, ans, Ls = X.make_batch(rng, 200, L=L)
            for j, snap in enumerate([False, True]):
                m.snap_eval = snap
                dist, _, _ = m.forward_eval(lids, qids, L)
                acc[j] += int((dist.argmax(-1) == ans).sum())
            n += 200
        res[L] = (round(acc[0] / n, 3), round(acc[1] / n, 3))
    out[os.path.basename(d)] = res; print(os.path.basename(d), res, flush=True)
json.dump(out, open("artifacts/v9/xerr_eval_big.json", "w"), indent=1)
