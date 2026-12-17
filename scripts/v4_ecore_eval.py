"""Re-evaluate E-CORE checkpoints with the full small-scale suite (evals.run_all, incl. plain recall / copy /
per-domain loss). usage: python scripts/v4_ecore_eval.py <runs_dir> [device] -> <runs_dir>/ecore_eval.json"""
import json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from iyafai.v4.core import Core, CoreConfig, count_params
from iyafai.v4.data import Mix, V64
from iyafai.v4 import evals

root = sys.argv[1]; dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"
torch.set_num_threads(int(os.environ.get("THREADS", "12")))
mix, voc = Mix(), V64()
out_p = os.path.join(root, "ecore_eval.json")
res = json.load(open(out_p)) if os.path.exists(out_p) else {}
for d in sorted(os.listdir(root)):
    ck = os.path.join(root, d, "ckpt.pt")
    if not d.startswith("ecore_") or not os.path.exists(ck) or d in res:
        continue
    s = torch.load(ck, map_location="cpu", weights_only=False)
    cfg = CoreConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in s["cfg"].items()})
    core = Core(cfg).to(dev); core.load_state_dict(s["core"]); core.eval()
    r = evals.run_all(core, voc, mix, n=200, device=dev)
    r["params_nonemb"] = count_params(core, True); r["step"] = s["step"]
    res[d] = r; print(d, r, flush=True)
    json.dump(res, open(out_p, "w"), indent=1)
