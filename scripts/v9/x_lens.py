"""X-LENS (12-27, user idea): read our latent machinery as text, for analysis only (never used as model output).

  gsm    GSM workbench: free-run step by step; each step's chosen op and operands decoded to "12 (apples) * 5 (boxes) = 60",
         with the top alternatives and the gold steps next to it.
  core0  own LM: logit lens (norm + head on every block's output) at chosen positions, per-layer validation CE,
         and the copy head (gate, which earlier token is copied) while generating.
  agent  char agent with the copy head (X-EDIT): for each emitted char of each command, gate and copy source.

  python scripts/v9/x_lens.py gsm --wb ARTS/xgsm_08b_pairbind_rw2/wb.pt --n 40 --out artifacts/v9/lens/gsm.txt
"""
import argparse, json, os, random, re, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def gsm(a):
    import x_gsm_wb as G
    raw, te = G.load(a.test)
    body = G.Body(a.body, "cpu", 0.6); wb = G.Workbench(body.dim)
    s = torch.load(a.wb, map_location="cpu"); wb.load_state_dict(s["wb"] if "wb" in s else s); wb.pair = True; wb.eval()
    rng = random.Random(0); exs = rng.sample(te, a.n)
    out = open(a.out, "w"); ok_n = 0; cats = {}
    for i in range(0, len(exs), 8):
        bat = exs[i:i + 8]
        with torch.no_grad():
            H, mask, N, Nm = body(bat)
            qv = torch.zeros(len(bat), N.shape[1])
            for b, e in enumerate(bat):
                for k, (v, _) in enumerate(e["qnums"]):
                    qv[b, k] = v
            logs, vals = wb.run(H, mask, N, Nm, qv, None)
        K = N.shape[1]; S = G.MAXSTEP
        for b, e in enumerate(bat):
            q = e["question"]

            def desc(si, res):
                if si < K:
                    if si >= len(e["qnums"]):
                        return "<pad>"
                    v, end = e["qnums"][si]; st = e["qspans"][si][0]
                    ctx = q[max(0, st - 25):min(len(q), end + 20)].replace("\n", " ")
                    return f"q{si}={G.fnum(q[st:end]) if hasattr(G, 'fnum') else v} «{ctx}»"
                if si < K + S:
                    j = si - K
                    return f"r{j}={res[j]:g}" if j < len(res) else f"r{j}=?"
                return f"c={G.CONSTS[si - K - S]:g}"
            res = []; lines = []
            for t, l in enumerate(logs):
                op = int(l[0][b].argmax())
                if op == 4:
                    lines.append(f"  step{t}: STOP (p={torch.softmax(l[0][b], -1)[4]:.2f})"); break
                la, lb = l[1][b], l[2][b]
                v = float(vals[b, t]); ia, ib = int(la.argmax()), int(lb.argmax())
                alt = torch.softmax(l[3][b].flatten(), -1).topk(3) if l[3] is not None else None
                alts = ""
                if alt is not None:
                    Sn = l[3][b].shape[0]
                    alts = " | top pairs: " + "; ".join(f"({desc(int(k) // Sn, res).split(' ')[0]},{desc(int(k) % Sn, res).split(' ')[0]}) {float(p):.2f}"
                                                        for p, k in zip(*alt))
                lines.append(f"  step{t}: {desc(ia, res)} {G.OPS[op]} {desc(ib, res)} = {v:g}{alts}")
                res.append(v)
            ops = [int(l[0][b].argmax()) for l in logs]; stop = ops.index(4) if 4 in ops else S
            pred = float(vals[b, stop - 1]) if stop > 0 else float("nan"); ok = G.same(pred, e["answer"]); ok_n += ok
            gold, gres = [], []
            def gv(sset):
                kind, i = G.rep_src(sset)
                return (e["qnums"][i][0] if kind == "q" else gres[i] if kind == "r" else G.CONSTS[i]), kind, i
            for (op, A, B) in e["steps"]:
                (va, ka, ia_), (vb, kb, ib_) = gv(A), gv(B)
                gold.append(f"{ka}{ia_}={va:g} {op} {kb}{ib_}={vb:g}"); gres.append(G.alu(op, va, vb))
            # first wrong step: predicted value not among the gold intermediate values (order-free)
            kinds = []
            gset = list(gres); prev = None
            for t, v in enumerate(res):
                if any(G.same(v, g) for g in gset):
                    gset = [g for g in gset if not G.same(v, g)] + []; prev = v; continue
                l = logs[t]; ia, ib = int(l[1][b].argmax()), int(l[2][b].argmax())
                vals_ok = [G.same(G.alu(o, *xy), g) for o in G.OPS[:4] for g in gres
                           for xy in [(res[ia - K] if K <= ia < K + S else (e["qnums"][ia][0] if ia < len(e["qnums"]) else 0) if ia < K else G.CONSTS[ia - K - S],
                                       res[ib - K] if K <= ib < K + S else (e["qnums"][ib][0] if ib < len(e["qnums"]) else 0) if ib < K else G.CONSTS[ib - K - S])]]
                if t > 0 and G.same(v, res[t - 1]):
                    kinds.append("repeat")
                elif any(vals_ok):
                    kinds.append("wrong_op")
                elif ia >= K + S or ib >= K + S:
                    kinds.append("wrong_const")
                else:
                    kinds.append("wrong_operand")
                break
            if not kinds:
                kinds.append("ok" if ok else ("stop_early" if len(res) < len(gres) else "stop_late_or_extra"))
            cats[kinds[0]] = cats.get(kinds[0], 0) + 1
            out.write(f"### {'OK' if ok else 'WRONG'} [{kinds[0]}] pred {pred:g} gold {e['answer']:g}\nQ: {q}\nGOLD: " + " ; ".join(gold) +
                      "\nWB:\n" + "\n".join(lines) + "\n\n")
    out.write(f"accuracy {ok_n}/{len(exs)}  first-error categories {cats}\n"); out.close(); print("gsm lens ->", a.out, ok_n, "/", len(exs), cats)


def load_core0(path, data):
    from core0 import Core0
    s = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k: v.float() if v.is_floating_point() else v for k, v in s["model"].items()}
    E = np.load(os.path.join(data, "q4emb768.npy")).astype(np.float32); vm = np.load(os.path.join(data, "q4emb768_vmap.npy"))
    inv = np.zeros(E.shape[0], dtype=np.int64); used = np.where(vm < E.shape[0] - 1)[0]; inv[vm[used]] = used
    core = Core0(E, E.shape[0], 768, 12, 12, 1024, fdim=0, copy="cq.weight" in sd).eval(); core.load_state_dict(sd, strict=False)
    return core, vm, inv, E.shape[0]


def core0(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok); out = open(a.out, "w")
    va = np.memmap(os.path.join(a.data, "val.u32"), np.uint32, "r")
    for path in a.ckpts.split(","):
        core, vm, inv, V = load_core0(path, a.data); name = os.path.basename(path)
        # per-layer CE on validation windows (logit lens)
        rng = np.random.default_rng(0); starts = rng.integers(0, len(va) - 257, 8)
        x = torch.from_numpy(vm[np.stack([va[s:s + 257] for s in starts]).astype(np.int64)])
        ces = []
        with torch.no_grad():
            h = core.inp(core.emb(x[:, :-1])) + core.pos[:256]
            for i, blk in enumerate(core.blocks):
                h = blk(h)
                lg = core.head(core.norm(h)); ces.append(float(torch.nn.functional.cross_entropy(lg.flatten(0, 1), x[:, 1:].flatten())))
        out.write(f"=== {name}: per-layer logit-lens CE (gen head only): " + " ".join(f"L{i}:{c:.2f}" for i, c in enumerate(ces)) + "\n")
        # tuned lens: per-layer affine map (ridge, closed form) to the final block output, fitted on 24 train windows, CE on val
        tr = np.memmap(os.path.join(a.data, "train.u32"), np.uint32, "r"); r2 = np.random.default_rng(1)
        st2 = r2.integers(0, len(tr) - 257, 24)
        xt = torch.from_numpy(vm[np.stack([tr[s:s + 257] for s in st2]).astype(np.int64)])
        def hiddens(xx):
            hs = []
            with torch.no_grad():
                h = core.inp(core.emb(xx[:, :-1])) + core.pos[:256]
                for blk in core.blocks:
                    h = blk(h); hs.append(h.flatten(0, 1))
            return hs
        Htr, Hva = hiddens(xt), hiddens(x); tl = []
        for i in range(len(Htr)):
            X = torch.cat([Htr[i], torch.ones(len(Htr[i]), 1)], 1); Y = Htr[-1]
            W = torch.linalg.solve(X.T @ X + 1e-2 * len(X) * torch.eye(X.shape[1]), X.T @ Y)
            hv = torch.cat([Hva[i], torch.ones(len(Hva[i]), 1)], 1) @ W
            with torch.no_grad():
                tl.append(float(torch.nn.functional.cross_entropy(core.head(core.norm(hv)), x[:, 1:].flatten())))
        out.write(f"=== {name}: tuned-lens CE: " + " ".join(f"L{i}:{c:.2f}" for i, c in enumerate(tl)) + "\n")
        core.tuned = []
        for i in range(len(Htr)):
            X = torch.cat([Htr[i], torch.ones(len(Htr[i]), 1)], 1)
            core.tuned.append(torch.linalg.solve(X.T @ X + 1e-2 * len(X) * torch.eye(X.shape[1]), X.T @ Htr[-1]))
        for text in a.text:
            ids = tok.encode(text.replace("\\n", "\n")); xs = torch.from_numpy(vm[np.array(ids)])[None]
            with torch.no_grad():
                h = core.inp(core.emb(xs)) + core.pos[:xs.shape[1]]; tops = []
                for L_, blk in enumerate(core.blocks):
                    h = blk(h); hh = torch.cat([h[0], torch.ones(h.shape[1], 1)], 1) @ core.tuned[L_]
                    tops.append(core.head(core.norm(hh)).argmax(-1))
                hn = core.norm(h)[0]
            out.write(f"--- {name} text: {text}\n")
            for t in range(len(ids)):
                row = " ".join(repr(tok.decode([int(inv[int(tops[L][t])])]))[1:-1] for L in (1, 3, 5, 7, 9, 11))
                extra = ""
                if core.copy:
                    att = (core.cq(hn[t:t + 1]) @ core.ck(hn[:t + 1]).T / 128 ** 0.5).softmax(-1)[0]
                    g = float(torch.sigmoid(core.cg(hn[t]))); j = int(att.argmax())
                    extra = f" | copy 1-g={1 - g:.2f} from #{j} {tok.decode([ids[j]])!r} ({float(att[j]):.2f})"
                out.write(f"  #{t} {tok.decode([ids[t]])!r:14} tuned next@L1,3,5,7,9,11: {row}{extra}\n")
    out.close(); print("core0 lens ->", a.out)


def agent(a):
    """closed loop like x_bash_agent.episode_loop, logging for every generated char the copy gate and the copy source"""
    import x_bash_agent as A
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False); ca = s.get("args", {})
    m = A.build_model(ca.get("d", 192), ca.get("layers", 4), copy=True); m.load_state_dict(s["model"]); m.eval()
    bias = float(os.environ.get("COPY_GATE_BIAS", "2.0"))
    rng = random.Random(3); out = open(a.out, "w"); n_ok = 0; stats = {"gen": 0, "copy": 0, "copy_task": 0, "copy_obs": 0, "copy_cmd": 0}
    kinds = (A.EDIT_KINDS if ca.get("edit") else []) + ["find", "copy", "count"]
    for ep in range(a.n):
        task, fs, cmds, ans, chk = A.make_task(rng, novel=True, kinds=[k for k in kinds if k in A.KINDS_ALL + A.EDIT_KINDS])
        segs = [("Task: " + task + "\n", 0)]; log = []; final = ""
        for _ in range(8):
            x, sg = A.segs_to_tensors(segs, m.ctx); outs = ""; src = 1; rows = []
            for k in range(120):
                xs = x + [ord(c) for c in outs]; ss = sg + [src] * len(outs)
                xt = torch.tensor([xs[-m.ctx:]]); st = torch.tensor([ss[-m.ctx:]])
                with torch.no_grad():
                    T = xt.shape[1]; mask = torch.triu(torch.full((T, T), float("-inf")), 1)
                    h = m.tf(m.emb(xt) + m.src(st) + m.pos.weight[:T][None], mask=mask, is_causal=True); hn = m.ln(h)
                    lp = m(xt, st)[0, -1]
                    att = (m.cq(hn[0, -1]) @ m.ck(hn[0]).T / hn.shape[-1] ** 0.5).softmax(-1)
                    g = float(torch.sigmoid(m.cg(hn[0, -1]) + bias))
                c = chr(int(lp.argmax())); j_ = int(att.argmax()); txt = "".join(chr(v) for v in xt[0].tolist())
                srcname = {0: "task", 1: "ans", 2: "cmd", 3: "obs"}[int(st[0, j_])]
                rows.append((c, 1 - g, srcname, txt[max(0, j_ - 8):j_ + 1].replace("\n", "⏎"), float(att[j_])))
                if k == 0:
                    src = 2 if c == A.CALL else 1
                outs += c
                if (src == 2 and c == "\n") or c == A.EOT:
                    break
            log.append((outs, rows))
            for c, cg, sn, _, _ in rows:
                if cg > 0.5:
                    stats["copy"] += 1; stats["copy_" + sn] = stats.get("copy_" + sn, 0) + 1
                else:
                    stats["gen"] += 1
            if src == 2 and outs.startswith(A.CALL):
                cmd = outs[1:].strip()
                try:
                    obs = A.run_any(fs, cmd)
                except Exception:
                    obs = "bash: syntax error\n"
                segs += [(outs, 2), ((obs if obs != "SKIP" else "refused\n") + A.OBS_END, 3)]
                continue
            final = outs.replace(A.ANSWER, "").replace(A.EOT, ""); break
        try:
            ok = bool(chk(fs, final))
        except Exception:
            ok = False
        n_ok += ok
        out.write(f"### {'OK' if ok else 'FAIL'} TASK {task}\n  oracle: {cmds}\n")
        for outs, rows in log:
            out.write(f"  wrote {outs.strip()!r}\n")
            out.write("    " + " ".join(f"{c!r}:{'C' if cg > .5 else 'g'}{cg:.2f}" + (f"<{sn}…{ctx[-6:]!r}" if cg > .5 else "") for c, cg, sn, ctx, p in rows) + "\n")
    out.write(f"success {n_ok}/{a.n}  chars {stats}\n"); out.close(); print("agent lens ->", a.out, n_ok, a.n, stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gsm", "core0", "agent"]); ap.add_argument("--out", required=True)
    ap.add_argument("--wb"); ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--body", default=os.path.expanduser("~/hf/Qwen3.5-0.8B")); ap.add_argument("--test", default="artifacts/latent/gsm8k_test.json")
    ap.add_argument("--ckpts"); ap.add_argument("--data", default="data/data/v9_qmix")
    ap.add_argument("--tok", default=os.path.expanduser("~/hf/Qwen3.5-0.8B")); ap.add_argument("--text", action="append")
    ap.add_argument("--ckpt")
    a = ap.parse_args(); os.makedirs(os.path.dirname(a.out), exist_ok=True)
    {"gsm": gsm, "core0": core0, "agent": agent}[a.cmd](a)


if __name__ == "__main__":
    main()
