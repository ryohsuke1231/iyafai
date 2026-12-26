"""V1 causal check (cf. arXiv 2612.26220: latent CoT can work with input-independent latents): does Gated ThinkReg really
carry the program state in its registers? Run program A for t steps, swap in program B's register state at step t, then continue
reading A's remaining lines. If the registers are causal, the answer follows exec(A[t:], env_B(t)), not A's own answer."""
import os, random, sys, json
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import x_think_reg as X
from x_latops import VARS

def run_lines(lines, env):
    env = dict(env)
    for ln in lines:
        body = ln.split(":", 1)[1]
        loc = {k: v for k, v in env.items()}
        exec(body, {}, loc)                       # our own generated programs only
        env = {k: v % 10 for k, v in loc.items()}
    return env

ck = torch.load(sys.argv[1], map_location="cpu"); a = ck["args"]
m = X.ThinkReg(enc=a["enc"], hid=a["hid"], gated=a["gated"]); m.load_state_dict(ck["model"]); m.eval(); torch.set_num_threads(2)
res = {}
for L in [8, 16, 32]:
    rng = random.Random(99 + L)
    ok_patch = ok_orig = ok_follow_a = n = 0
    while n < 600:
        exA = [X.gen_program(rng, L) for _ in range(100)]; exB = [X.gen_program(rng, L) for _ in range(100)]
        t = L // 2
        la, qa, tga, qva, ansa, _ = X.enc_lines(exA); lb, qb, tgb, *_ = X.enc_lines(exB)
        with torch.no_grad():
            Ea, qe = m.encode(la, qa); Eb, _ = m.encode(lb, qb)
            sa = m.init_state(100, "cpu"); sb = m.init_state(100, "cpu")
            for s in range(t):
                sa, _, _ = m.step(Ea, qe, sa, s); sb, _, _ = m.step(Eb, qe, sb, s)
            sp = sb.clone()
            for s in range(t, L):
                sp, _, _ = m.step(Ea, qe, sp, s); sa, _, _ = m.step(Ea, qe, sa, s)
            dp, _, _ = m.answer_dist(qe, sp); da, _, _ = m.answer_dist(qe, sa)
        for i in range(100):
            textA, statesA, q, ansA = exA[i]; textB, statesB, _, _ = exB[i]
            linesA = textA.split(";")[:-1]
            envB = statesB[t - 1]
            try:
                envP = run_lines(linesA[t:], envB)
            except Exception:
                continue                           # A reads a variable B never defined
            if q not in envP:
                continue
            tgt = envP[q]
            if tgt == ansA:
                continue                           # only cases where patched and original answers differ
            n += 1
            pp = int(dp[i].argmax()); ok_patch += pp == tgt; ok_follow_a += pp == ansA; ok_orig += int(da[i].argmax()) == ansA
    res[L] = {"n": n, "unpatched_acc": round(ok_orig / n, 3), "patched_follows_B_state": round(ok_patch / n, 3),
              "patched_still_says_A": round(ok_follow_a / n, 3)}
    print(L, res[L], flush=True)
json.dump(res, open(sys.argv[2], "w"), indent=1)
