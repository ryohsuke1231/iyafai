"""X-DREAM-1 (12-25, user: creativity = learn from experience, reward, come up with things by itself).

Can the tool-calling agent solve task kinds it was never shown, by trying things and keeping what works?

Phase 1 (imitation): X-BASH-AGENT on the 6 base kinds with random names (count, first, find, exists, copy, where).
Phase 2 (experience), same number of updates for every arm, base-kind imitation replay 50% in all arms:
  imit   : imitation only (control: does more practice alone generalise to the composed kinds?)
  reward : tries composed tasks (find+count, find+copy; task text + success check only, never a demonstration),
           K sampled attempts each, executed in the simulator; successful attempts become training data (expert iteration)
  novel  : reward + creativity knobs: temperature rises for tasks that keep failing (search wider), and successes whose
           command skeleton is new get replayed more (intrinsic novelty) - a rough stand-in for curiosity/dopamine novelty
  dream  : novel + recombination: besides sampling, build candidate plans by splicing the agent's own successful plans of
           different kinds (prefix of one + suffix of another, names re-read from the current observations by the model),
           i.e. "replay and recombine past experience", then test them for real
  lp     : learning-progress curiosity (Oudeyer / Schmidhuber): the agent picks WHICH kind of task to practise (base or composed)
           with probability ~ |fast EMA - slow EMA| of its own success on that kind (+ a small floor). No hand rule about
           which tasks matter: it drifts to whatever it is currently getting better at (12-26, after dream wasted its tries on
           easy base kinds).
Eval: success on composed kinds (unseen names), base kinds (no forgetting), distinct successful skeletons.

  python scripts/v9/x_dream.py --device cuda --pre-steps 20000 --exp-rounds 200 --out runs/v9/xdream
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import x_bash_agent as A  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def batch_loss(model, segs_list, dev):
    xs, ss = zip(*[A.segs_to_tensors(sg, model.ctx) for sg in segs_list])
    T = max(len(x) for x in xs); B = len(xs)
    X = torch.zeros(B, T, dtype=torch.long); S = torch.zeros(B, T, dtype=torch.long); M = torch.zeros(B, T)
    for i, (x, s) in enumerate(zip(xs, ss)):
        X[i, :len(x)] = torch.tensor(x); S[i, :len(s)] = torch.tensor(s)
        M[i, :len(s)] = torch.tensor([1.0 if v in (1, 2) else 0.0 for v in s])
    X, S, M = X.to(dev), S.to(dev), M.to(dev)
    lg = model(X[:, :-1], S[:, :-1])
    return (F.cross_entropy(lg.reshape(-1, 128), X[:, 1:].reshape(-1), reduction="none") * M[:, 1:].reshape(-1)).sum() / M[:, 1:].sum()


def imitation_segs(rng, n, kinds=None):
    out = []
    for _ in range(n):
        task, fs, cmds, ans, _ = A.make_task(rng, kinds=kinds)
        out.append(A.render_episode(task, fs, cmds, ans))
    return out


@torch.no_grad()
def attempt(model, task, fs, dev, temp=1.0, forced=None, max_calls=10, max_chars=80):
    """one closed-loop attempt; forced = list of command lines to use for the first calls (recombined plan prefix).
    Returns (answer, segs, cmds)."""
    segs = [("Task: " + task + "\n", 0)]; cmds = []
    forced = list(forced or [])
    for _ in range(max_calls + 1):
        if forced:
            out = A.CALL + forced.pop(0) + "\n"; src = 2
        else:
            x, s = A.segs_to_tensors(segs, model.ctx)
            out = ""; src = 1
            for k in range(max_chars):
                xt = torch.tensor([x + [ord(c) for c in out]], device=dev)[:, -model.ctx:]
                st = torch.tensor([s + [src] * len(out)], device=dev)[:, -model.ctx:]
                lg = model(xt, st)[0, -1].float()
                c = chr(int(torch.multinomial(torch.softmax(lg / temp, -1), 1))) if temp > 0 else chr(int(lg.argmax()))
                if k == 0:
                    src = 2 if c == A.CALL else 1
                out += c
                if (src == 2 and c == "\n") or c == A.EOT:
                    break
        if src == 2 and out.startswith(A.CALL):
            cmd = out[1:].strip(); cmds.append(cmd)
            try:
                obs = fs.run_cmd(cmd) if A.check_cmd(cmd) else "refused: command not allowed\n"
            except Exception:
                obs = "bash: syntax error\n"
            if obs == "SKIP":
                obs = "refused\n"
            segs += [(out, 2), (obs + A.OBS_END, 3)]
            continue
        ans = out.replace(A.ANSWER, "").replace(A.EOT, "")
        segs.append((A.ANSWER + ans + A.EOT, 1))
        return ans, segs, cmds
    return "", segs, cmds


def skeleton(cmds):
    return " ".join(c.split()[0] for c in cmds if c.split())


def evaluate(model, dev, n=60):
    model.eval(); res = {}
    for name, kinds, novel in (("comp", A.COMPOSED_KINDS, False), ("comp_novel", A.COMPOSED_KINDS, True), ("base", None, False)):
        rng = random.Random(97531); ok = 0; per = {}
        for _ in range(n):
            task, fs, cmds, ans, chk = A.make_task(rng, novel=novel, kinds=kinds)
            fs2 = copy.deepcopy(fs)
            a, _, _ = attempt(model, task, fs2, dev, temp=0)
            g = chk(fs2, a); ok += g; per.setdefault(task.split()[0] + ("_copy" if "copy the file" in task else ""), []).append(g)
        res[name] = round(ok / n, 3); res[name + "_by"] = {k: round(sum(v) / len(v), 2) for k, v in per.items()}
    model.train(); return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--d", type=int, default=256); ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--pre-steps", type=int, default=20000); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--init", default="")
    ap.add_argument("--arms", default="imit,reward,novel,dream,lp")
    ap.add_argument("--exp-rounds", type=int, default=200); ap.add_argument("--tasks-per-round", type=int, default=8)
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--upd-per-round", type=int, default=4)
    ap.add_argument("--exp-lr", type=float, default=2e-4); ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-n", type=int, default=200); ap.add_argument("--lp-floor", type=float, default=0.02); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True); ap.add_argument("--copy", action="store_true")
    a = ap.parse_args()
    A.RAND_NAMES = True
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads); dev = torch.device(a.device); os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    def put(r):
        print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()

    pre = os.path.join(a.out, "pre.pt")
    model = A.build_model(a.d, a.layers, copy=a.copy).to(dev)
    if a.init or os.path.exists(pre):
        model.load_state_dict(torch.load(a.init or pre, map_location=dev)["model"]); print("loaded", a.init or pre, flush=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.pre_steps, pct_start=0.03)
        rng = random.Random(a.seed); t0 = time.time()
        for step in range(1, a.pre_steps + 1):
            loss = batch_loss(model, imitation_segs(rng, a.batch), dev)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
            if step % 500 == 0:
                print(f"pre {step} loss {loss.item():.4f} {(time.time() - t0) / step:.3f}s/step", flush=True)
        torch.save({"model": model.state_dict()}, pre)
    base_state = copy.deepcopy(model.state_dict())
    put({"arm": "pre", "round": 0, **evaluate(model, dev, a.eval_n)})

    for arm in a.arms.split(","):
        model.load_state_dict(base_state)
        opt = torch.optim.AdamW(model.parameters(), lr=a.exp_lr, weight_decay=0.01, betas=(0.9, 0.95))
        rng = random.Random(a.seed + 1); buf = []; skel_count = {}; fail_streak = {}; plans = {}   # plans: kind -> successful cmd lists
        tried = succ = 0; t0 = time.time(); ema_f, ema_s = {}, {}
        for rnd in range(1, a.exp_rounds + 1):
            if arm != "imit":
                for _ in range(a.tasks_per_round):
                    if arm == "lp":
                        allk = A.COMPOSED_KINDS + A.BASE_KINDS
                        wts = [abs(ema_f.get(k, 0) - ema_s.get(k, 0)) + a.lp_floor for k in allk]
                        pick = rng.choices(allk, weights=wts)[0]
                        task, fs, cmds, ans, chk = A.make_task(rng, kinds=[pick])
                    else:
                        pick = None
                        task, fs, cmds, ans, chk = A.make_task(rng, kinds=A.COMPOSED_KINDS + A.BASE_KINDS if arm == "dream" else A.COMPOSED_KINDS)
                    kind = "copyf" if "copy the file" in task else task.split()[0] + ("f" if "containing" in task else "")
                    temp = 1.0
                    if arm in ("novel", "dream"):
                        temp = min(1.0 + 0.1 * fail_streak.get(kind, 0), 2.0)
                    cands = [None] * a.k
                    if arm == "dream" and plans:
                        # recombine: prefix of a successful plan of one kind + let the model continue (its own words), or
                        # prefix of one kind followed by the suffix of another kind's plan
                        ks = list(plans)
                        for j in range(a.k // 2):
                            p1 = rng.choice(plans[rng.choice(ks)]); p2 = rng.choice(plans[rng.choice(ks)])
                            cut1 = rng.randint(1, len(p1)); cut2 = rng.randint(0, len(p2) - 1)
                            cands[j] = p1[:cut1] + (p2[cut2:] if rng.random() < 0.5 else [])
                    got = False
                    for fc in cands:
                        fs2 = copy.deepcopy(fs)
                        # forced plan lines refer to names of another episode: keep only lines that are generic (ls / cd ..)
                        # plus the model continues itself -> the recombination supplies the step order, the model the names
                        forced = [c for c in (fc or []) if c in ("ls", "cd ..")] if fc else None
                        ans2, segs, used = attempt(model, task, fs2, dev, temp=temp, forced=forced)
                        tried += 1
                        if chk(fs2, ans2):
                            got = True; succ += 1
                            sk = skeleton(used); skel_count[sk] = skel_count.get(sk, 0) + 1
                            w = 1
                            if arm in ("novel", "dream") and skel_count[sk] == 1:
                                w = 3                                         # novel way of solving: replay more
                            # all model-written parts (also forced ones) are trained: it is the model's experience now
                            buf.extend([segs] * w)
                            plans.setdefault(kind, []).append(used); plans[kind] = plans[kind][-50:]
                    fail_streak[kind] = 0 if got else fail_streak.get(kind, 0) + 1
                    if pick is not None:
                        ema_f[pick] = 0.7 * ema_f.get(pick, 0) + 0.3 * got; ema_s[pick] = 0.95 * ema_s.get(pick, 0) + 0.05 * got
                buf = buf[-2000:]
            for _ in range(a.upd_per_round):
                n_rep = a.batch // 2 if (arm != "imit" and buf) else a.batch
                segs_l = imitation_segs(rng, n_rep)
                if arm != "imit" and buf:
                    segs_l += [rng.choice(buf) for _ in range(a.batch - n_rep)]
                loss = batch_loss(model, segs_l, dev)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if rnd % a.eval_every == 0 or rnd == a.exp_rounds:
                put({"arm": arm, "round": rnd, "tried": tried, "succ_rate": round(succ / max(tried, 1), 3),
                     "skeletons": len(skel_count), "min": round((time.time() - t0) / 60, 1), **evaluate(model, dev, a.eval_n)})


if __name__ == "__main__":
    main()
