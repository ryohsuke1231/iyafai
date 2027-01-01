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
  value / vfix: X-DREAM-V (IDEAS §5, §7.4, user 12-26 "reward is multi-dimensional"): per task kind a value VECTOR, each component
           learned from its own prediction error (success, learning progress, novelty of the solution, "a skill I can't do yet"
           drive, boredom = recent share of practice). The task choice = softmax(w . v_k). vfix: w fixed (equal weights);
           value: w = W @ state (state = progress through the run, recent global success, bias), W learned by REINFORCE with the
           meta-reward "global competence went up" (sum over kinds of the fast success EMA, change after the attempt).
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
    return A.agent_loss(model, list(xs), list(ss), dev)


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
        part = None
        if forced and forced[0].endswith(" "):          # X-DREAM-SLOT: forced command word only; the model writes the arguments
            part = forced.pop(0)
        if forced and part is None:
            out = A.CALL + forced.pop(0) + "\n"; src = 2
        else:
            x, s = A.segs_to_tensors(segs, model.ctx)
            out = A.CALL + part if part else ""; src = 2 if part else 1
            for k in range(max_chars):
                xt = torch.tensor([x + [ord(c) for c in out]], device=dev)[:, -model.ctx:]
                st = torch.tensor([s + [src] * len(out)], device=dev)[:, -model.ctx:]
                lg = model(xt, st)[0, -1].float()
                sp = A.span_step(model, st, temp) if getattr(model, "hspan", False) and (k > 0 or part) else None
                if sp:
                    seg = "".join(chr(int(v)) for v in xt[0][sp[0]:sp[1] + 1]); out += seg
                    if src == 2 and "\n" in seg:
                        out = out[:out.index("\n") + 1]; break
                    continue
                c = chr(int(torch.multinomial(torch.softmax(lg / temp, -1), 1))) if temp > 0 else chr(int(lg.argmax()))
                if k == 0 and not part:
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
        allk = A.COMPOSED_KINDS + A.BASE_KINDS; vnov = {}; tried_k = {}; recent = []
        Wm = torch.zeros(5, 3); Wm[:, 2] = 1.0; mix_lr = 0.5; rbase = 0.0
        # value2 (12-28 fix): the 'value' meta reward above is per-kind success surprise (0.3*(got - ema)), which rewards picking
        # hard kinds and collapsed onto the can't-do drive. value2 uses the real thing: change of success on a fixed probe set
        # over all kinds (temp 0) every 5 rounds, credited to every choice made in that window (REINFORCE with a baseline).
        window = []; probe_prev = None; probes = []
        if arm == "value2":
            mix_lr = float(os.environ.get("MIX_LR", "8.0"))   # 12-28: 0.5 left w at 1.00 for 120 rounds (probe changes are small)
        def probe():
            prng = random.Random(4242); ok = 0
            for k in allk * 4:
                task, fs, cmds, ans, chk = A.make_task(prng, kinds=[k]); fs2 = copy.deepcopy(fs)
                a2, _, _ = attempt(model, task, fs2, dev, temp=0); ok += chk(fs2, a2)
            return ok / (len(allk) * 4)
        def vfeat(k):
            sc = ema_s.get(k, 0); lp = abs(ema_f.get(k, 0) - sc)
            gap = (1 - ema_f.get(k, 0)) if tried_k.get(k) else 0.5
            bore = recent[-30:].count(k) / 30
            return torch.tensor([ema_f.get(k, 0), lp * 5, vnov.get(k, 0.5), gap, -bore * 3])
        for rnd in range(1, a.exp_rounds + 1):
            if arm != "imit":
                for _ in range(a.tasks_per_round):
                    if arm in ("value", "vfix", "value2"):
                        st = torch.tensor([rnd / a.exp_rounds, sum(ema_f.values()) / len(allk), 1.0])
                        w = Wm @ st if arm in ("value", "value2") else torch.ones(5)
                        V = torch.stack([vfeat(k) for k in allk]); probs = torch.softmax(V @ w, 0)
                        pi = int(torch.multinomial(probs, 1)); pick = allk[pi]; recent.append(pick); tried_k[pick] = 1
                        comp_before = sum(ema_f.values())
                        task, fs, cmds, ans, chk = A.make_task(rng, kinds=[pick])
                    elif arm == "lp":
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
                        if os.environ.get("DREAM_SLOT"):
                            # skeleton with slots: keep the command words of the recombined plan, the model re-binds the names
                            forced = [c if c in ("ls", "cd ..") or len(c.split()) == 1 else c.split()[0] + " " for c in fc] if fc else None
                        else:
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
                    if arm == "value2":
                        window.append((V, probs, pi, st))
                    if arm in ("value", "vfix", "value2"):
                        newsk = float(got and any(skel_count.get(skeleton(p), 0) == 1 for p in plans.get(kind, [])[-1:]))
                        vnov[pick] = 0.8 * vnov.get(pick, 0.5) + 0.2 * newsk
                        if arm == "value":     # REINFORCE on the mixer: meta reward = global competence change
                            r = sum(ema_f.values()) - comp_before; adv = r - rbase; rbase = 0.9 * rbase + 0.1 * r
                            grad_logp = V[pi] - probs @ V           # d log p / d w
                            Wm += mix_lr * adv * torch.outer(grad_logp, st)
                buf = buf[-2000:]
                if arm == "value2" and rnd % 5 == 0:
                    model.eval(); pr = probe(); model.train()
                    if probe_prev is not None:
                        r = pr - probe_prev; adv = r - rbase; rbase = 0.8 * rbase + 0.2 * r
                        for V_, pb_, pi_, st_ in window:
                            Wm += (mix_lr / len(window)) * adv * torch.outer(V_[pi_] - pb_ @ V_, st_)
                    probe_prev = pr; window = []; probes.append(round(pr, 3))
            for _ in range(a.upd_per_round):
                n_rep = a.batch // 2 if (arm != "imit" and buf) else a.batch
                segs_l = imitation_segs(rng, n_rep)
                if arm != "imit" and buf:
                    segs_l += [rng.choice(buf) for _ in range(a.batch - n_rep)]
                loss = batch_loss(model, segs_l, dev)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if rnd % a.eval_every == 0 or rnd == a.exp_rounds:
                extra = {"w": [round(x, 2) for x in (Wm @ torch.tensor([rnd / a.exp_rounds, sum(ema_f.values()) / len(allk), 1.0])).tolist()]} if arm in ("value", "value2") else {}
                if arm == "value2":
                    extra["probes"] = probes[-6:]
                put({"arm": arm, "round": rnd, **extra, "tried": tried, "succ_rate": round(succ / max(tried, 1), 3),
                     "skeletons": len(skel_count), "min": round((time.time() - t0) / 60, 1), **evaluate(model, dev, a.eval_n)})


if __name__ == "__main__":
    main()
