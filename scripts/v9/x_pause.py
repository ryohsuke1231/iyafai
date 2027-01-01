"""X-PAUSE-1 (12-28 night): selective "pause and think" inside a small causal char LM, with write-back.

Text = filler words mixed with variable statements and queries, e.g.
    "the cat sat . a=47; ok we go b=a+38; the dog ran b?85; "
Answer digits after "?" need: find b's statement, find a's value, add. Most tokens are easy filler.

Model: lower blocks -> THINK block (attention + MLP, shared weights) iterated k_t times per position -> upper blocks -> head.
  The think loop is masked: position t updates its state only while i < k_t; other positions keep theirs but stay attendable,
  so a thought at t is written back into the stream that later tokens read. A clock embedding marks iteration i.
  k_t = 0 everywhere is exactly the plain model (checked by test()).
Arms (same params, same tokens):
  none     : never think in training
  uniform  : k=K at every position (compute-heavy reference)
  random   : k_t in {0..K} at a random 30% of positions (so every policy is in-distribution at eval)
  + a gain head (on the detached lower state) trained to predict nll(k=0) - nll(k=K) per position (random arm only)
Eval: answer-digit accuracy and CE with k=0 / k=K everywhere / k=K at the top 5-30% positions by (gain head | entropy | random | oracle).
  python scripts/v9/x_pause.py test
  python scripts/v9/x_pause.py train --arm random --steps 6000 --out artifacts/v9/xpause_random
"""
import argparse, json, math, os, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

CH = "abcdefghijklmnopqrstuvwxyz0123456789 =+?;.-"
V = len(CH); C2I = {c: i for i, c in enumerate(CH)}
FILL = "the cat dog sat ran ok we go now then it is a big red small one two blue sky sea".split()


PD = 0.12      # share of derived statements (x=y+n); --pd raises it -> longer dependency chains


MAXD = None    # 12-30 X-PAUSE-D: deepest chain asked in TRAINING text (None = any); eval asks every depth
CB = 0.0       # chain bias: share of derived statements built on the most recent derived variable (-> long chains)


def make_text(rng, n_chars, maxd="train"):
    """-> (string, list of (start, end, depth) of answer digits). depth = hops from a literal (a=47 -> 1, b=a+38 -> 2, ...).
    maxd="train" uses MAXD; queries deeper than maxd are never written (their answers never appear in training text)."""
    maxd = MAXD if maxd == "train" else maxd
    out, spans, vals, dep = [], [], {}, {}
    L = 0; last = None
    while L < n_chars:
        r = rng.random()
        if r < 0.55 or len(vals) == 0 and r < 0.75:
            w = rng.choice(FILL) + " "
        elif r < 0.75 or len(vals) == 0:
            v = rng.choice("abcdefghij"); n = rng.randint(10, 49); vals[v] = n; dep[v] = 1; w = f"{v}={n}; "
        elif r < 0.75 + PD:
            v = rng.choice("klmnopqrst")
            u = last if (last is not None and last in vals and last != v and rng.random() < CB) else rng.choice(list(vals))
            n = rng.randint(10, 49)
            if vals[u] + n > 999 or u == v:
                continue
            vals[v] = vals[u] + n; dep[v] = dep[u] + 1; last = v; w = f"{v}={u}+{n}; "
        else:
            ok = [x for x in vals if maxd is None or dep[x] <= maxd]
            if not ok:
                continue
            # eval (maxd None) with chain bias asks deep variables more often (weight depth^2) so every depth gets enough answers
            v = rng.choices(ok, weights=[dep[x] ** 2 for x in ok])[0] if maxd is None and CB > 0 else rng.choice(ok)
            ans = str(vals[v]); w = f"{v}?{ans}; "
            s0 = L + 2; spans.append((s0, s0 + len(ans), dep[v]))
        out.append(w); L += len(w)
    return "".join(out)[:n_chars], [(a, b, d) for a, b, d in spans if b <= n_chars]


TASK = "chain"   # 12-31 X-PAUSE-S: "search" = try candidates, reject the wrong ones (user 12-30: real tasks need trying and changing direction)
MAXC = 3         # most candidates in TRAINING text; eval uses up to EVAL_MAXC (search breadth never seen in training)
EVAL_MAXC = 6


def make_text_search(rng, n_chars, maxc="train"):
    """'x in 31 12 45 . x+17=62; ... x?45; ' -> exactly one candidate satisfies its check; the answer needs trying each one.
    Checks are x+n=m or x-n=m. depth field = number of candidates (search breadth). maxc="train" uses MAXC, None = eval (2..EVAL_MAXC)."""
    hi = MAXC if maxc == "train" else EVAL_MAXC
    out, spans, L = [], [], 0
    pending = []      # (var, answer) defined but not yet asked
    while L < n_chars:
        r = rng.random()
        if r < 0.5:
            w = rng.choice(FILL) + " "
        elif r < 0.75 or not pending:
            v = rng.choice("abcdefghijklmnopqrst"); nc = rng.randint(2, hi)
            cands = rng.sample(range(10, 90), nc); x = rng.choice(cands); n = rng.randint(10, 49)
            if rng.random() < 0.5:
                chk, f = f"{v}+{n}={x + n}", (lambda c, n=n, m=x + n: c + n == m)
            else:
                if x - n < 0:
                    continue
                chk, f = f"{v}-{n}={x - n}", (lambda c, n=n, m=x - n: c - n == m)
            if sum(f(c) for c in cands) != 1:
                continue
            pending = [(u, a, d) for u, a, d in pending if u != v] + [(v, x, nc)]
            w = f"{v} in {' '.join(map(str, cands))} . {chk}; "
        else:
            v, x, nc = pending.pop(rng.randrange(len(pending))); ans = str(x); w = f"{v}?{ans}; "
            s0 = L + 2; spans.append((s0, s0 + len(ans), nc))
        out.append(w); L += len(w)
    return "".join(out)[:n_chars], [(a, b, d) for a, b, d in spans if b <= n_chars]


DEV = "cpu"


def batch(rng, B, T, maxd="train", depth=False):
    x = torch.zeros(B, T + 1, dtype=torch.long); am = torch.zeros(B, T, dtype=torch.long)
    for b in range(B):
        s, spans = make_text(rng, T + 1, maxd) if TASK == "chain" else make_text_search(rng, T + 1, "train" if maxd == "train" else None)
        x[b] = torch.tensor([C2I[c] for c in s])
        for a, e, d in spans:
            am[b, a - 1: e - 1] = d             # target positions (predict char at a..e-1 from position a-1..e-2), value = chain depth
    am = am.to(DEV)
    return x[:, :-1].to(DEV), x[:, 1:].to(DEV), (am if depth else am > 0)


class Block(nn.Module):
    def __init__(s, d, h, T):
        super().__init__(); s.n1 = nn.RMSNorm(d); s.att = nn.MultiheadAttention(d, h, batch_first=True); s.n2 = nn.RMSNorm(d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        s.register_buffer("mask", torch.triu(torch.ones(T, T, dtype=torch.bool), 1))

    def forward(s, x):
        T = x.shape[1]; y = s.n1(x)
        x = x + s.att(y, y, y, attn_mask=s.mask[:T, :T], need_weights=False)[0]
        return x + s.mlp(s.n2(x))

    def forward_ctx(s, z, ctx):
        """12-30: query = own thinking state z, keys/values = fixed context (lower-stack output, think-free).
        Position t then never reads another position's half-finished thought, so parallel training == token-by-token decode."""
        T = z.shape[1]; q = s.n1(z); c = s.n1(ctx)
        z = z + s.att(q, c, c, attn_mask=s.mask[:T, :T], need_weights=False)[0]
        return z + s.mlp(s.n2(z))


class PauseLM(nn.Module):
    def __init__(s, d=128, h=4, lower=2, upper=2, T=192, K=4, kv="self", mem_p=None):
        super().__init__(); s.K = K; s.kv = kv
        s.emb = nn.Embedding(V, d); s.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        s.lower = nn.ModuleList([Block(d, h, T) for _ in range(lower)]); s.upper = nn.ModuleList([Block(d, h, T) for _ in range(upper)])
        s.tcore = None
        if kv in ("tb", "tbmem"):   # 12-30: the production think core (think_body.ThinkCore), optionally with the I3c thought memory
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from think_body import ThinkCore
            s.tcore = ThinkCore(d, h, 4 * d, K, mem=kv == "tbmem", P=mem_p)
        s.think = Block(d, h, T); s.clock = nn.Parameter(torch.zeros(K, d)); s.inj = nn.Linear(d, d, bias=False); nn.init.zeros_(s.inj.weight)
        s.norm = nn.RMSNorm(d); s.head = nn.Linear(d, V, bias=False)
        s.gain = nn.Sequential(nn.Linear(d + 2, 128), nn.GELU(), nn.Linear(128, 1))   # predicts nll(k=0) - nll(k=K) at this position

    def lower_state(s, x):
        h = s.emb(x) + s.pos[: x.shape[1]]
        for b in s.lower:
            h = b(h)
        return h

    def rest(s, h, k):
        """k [B,T] int think steps per position (0 = no thought). masked shared-weight loop, then upper stack"""
        h0 = h
        if s.tcore is not None:
            B, T = k.shape
            h = s.tcore.think(h0, k, torch.arange(T, device=k.device)[None].expand(B, T))[0]
        for i in range(0 if s.tcore is not None else int(k.max()) if k.numel() else 0):
            act = (k > i).unsqueeze(-1)
            z = s.think(h + s.clock[i] + s.inj(h0)) if s.kv == "self" else s.think.forward_ctx(h + s.clock[i] + s.inj(h0), h0)
            h = torch.where(act, z, h)
        for b in s.upper:
            h = b(h)
        return s.head(s.norm(h))

    def forward(s, x, k):
        return s.rest(s.lower_state(x), k)


def nll_of(lg, y):
    return F.cross_entropy(lg.reshape(-1, V), y.reshape(-1), reduction="none").reshape(y.shape)


def test():
    for kv in ("self", "lower", "tb", "tbmem"):
        test_one(kv)
    s, spans = make_text(random.Random(1), 120); print(repr(s)); print([s[a:b] for a, b, _ in spans])
    global PD, CB, MAXD
    PD, CB, MAXD = 0.2, 0.8, 2; rng = random.Random(3); deep = 0
    for _ in range(200):
        s, spans = make_text(rng, 192)
        assert all(d <= 2 for _, _, d in spans), "training text must not ask deeper than MAXD"
        s, spans = make_text(rng, 192, maxd=None); deep += sum(d >= 3 for _, _, d in spans)
        for a_, b_, d in spans:      # recompute each answer from the text itself
            env = {}
            for st in s[:a_].split(";"):
                st = st.strip().split(" ")[-1]
                if "=" in st and "?" not in st:
                    v, e = st.split("="); env[v] = env[e.split("+")[0]] + int(e.split("+")[1]) if "+" in e else int(e)
            q = s[a_ - 2]; assert str(env[q]).startswith(s[a_:b_]), (s, a_, b_)
    print("depth>=3 queries in 200 eval texts:", deep); assert deep > 50
    x, y, amd = batch(rng, 4, 192, maxd=None, depth=True); print("depths in an eval batch:", sorted(set(amd.flatten().tolist())))
    PD, CB, MAXD = 0.12, 0.0, None
    rng = random.Random(5); seen = {}
    for _ in range(300):
        for mx in ("train", None):
            s, spans = make_text_search(rng, 192, mx)
            for a_, b_, d in spans:
                v = s[a_ - 2]; i = s[:a_ - 2].rfind(f" {v} in ") + 1 if s[:a_ - 2].rfind(f" {v} in ") >= 0 else s.find(f"{v} in ")
                st = s[i: s.index(";", i)]; cands = [int(c) for c in st.split(" . ")[0].split()[2:]]; chk = st.split(" . ")[1]
                op = "+" if "+" in chk else "-"; n_, m_ = map(int, chk[2:].split("=")); ok = [c for c in cands if (c + n_ if op == "+" else c - n_) == m_]
                assert ok == [int(s[a_:b_])] and len(cands) == d, (st, s[a_:b_])
                assert mx is None or d <= MAXC, "training text must not exceed MAXC candidates"
                seen[d] = seen.get(d, 0) + 1
    print("search task: answers by #candidates", sorted(seen.items())); assert max(seen) == EVAL_MAXC
    print("tests ok")


def test_one(kv):
    torch.manual_seed(0); m = PauseLM(T=64, kv=kv).eval(); rng = random.Random(0); x, y, am = batch(rng, 3, 64)
    with torch.no_grad():
        if m.tcore is not None:     # zero-initialised outputs: make the core non-trivial for the write-back checks
            for p_ in m.tcore.parameters(): p_.normal_(0, 0.05)
        h = m.lower_state(x); hh = h
        for b in m.upper:
            hh = b(hh)
        plain = m.head(m.norm(hh)); k0 = m(x, torch.zeros_like(x))
        assert torch.equal(plain, k0), "k=0 must be exactly the plain model"
        # causality: changing a future token must not change earlier logits, with thinking on
        k = torch.randint(0, 5, x.shape); a = m(x, k); x2 = x.clone(); x2[:, 40:] = (x2[:, 40:] + 1) % V; b = m(x2, k)
        assert (a[:, :40] - b[:, :40]).abs().max() < 1e-5, "causality broken"
        # a thought at position t can change later positions (write-back), never earlier ones
        kk = torch.zeros_like(x); kk[:, 30] = 4; c = m(x, kk)
        assert (c[:, :30] - k0[:, :30]).abs().max() < 1e-5 and (c[:, 30:] - k0[:, 30:]).abs().max() > 0
        if kv != "self":   # token-by-token decode (prefix only, each position thinks once, sees fixed context) == parallel
            k = torch.randint(0, 5, x.shape); par = m(x, k)
            seq = torch.stack([m(x[:, : t + 1], k[:, : t + 1])[:, t] for t in range(x.shape[1])], 1)
            d = (par - seq).abs().max().item(); print("kv=lower parallel vs sequential max diff", d)
            assert d < 1e-4, "parallel != sequential"
    print("test ok kv=" + kv)


def evaluate(m, rng_seed, n_batch, B, T, K):
    rng = random.Random(rng_seed); m.eval(); res = {}
    acc = {}; tot = {}
    with torch.no_grad():
        rows = []
        for _ in range(n_batch):
            x, y, amd = batch(rng, B, T, maxd=None, depth=True); am = amd > 0; h = m.lower_state(x)
            n0 = nll_of(m.rest(h, torch.zeros_like(x)), y); nK = nll_of(m.rest(h, torch.full_like(x, K)), y)
            lg0 = m.rest(h, torch.zeros_like(x)); p = lg0.softmax(-1); ent = -(p * lg0.log_softmax(-1)).sum(-1)
            gpred = m.gain(torch.cat([h, ent.unsqueeze(-1), p.max(-1).values.unsqueeze(-1)], -1)).squeeze(-1)
            rows.append((x, y, am, h, n0, nK, ent, gpred, amd))
        for name in ["k0", "kK"] + [f"{pol}_{q}" for pol in ("gain", "entropy", "random", "oracle") for q in (5, 10, 20, 30)]:
            ok = n = 0; ce = ce_ans = 0.0; nt = na = 0; okd = {}; nd = {}
            for x, y, am, h, n0, nK, ent, gpred, amd in rows:
                if name == "k0":
                    k = torch.zeros_like(x)
                elif name == "kK":
                    k = torch.full_like(x, K)
                else:
                    pol, q = name.split("_"); q = int(q)
                    sc = {"gain": gpred, "entropy": ent, "random": torch.rand(x.shape, generator=torch.Generator().manual_seed(1)).to(DEV),
                          "oracle": n0 - nK}[pol]
                    thr = sc.flatten().kthvalue(max(1, int(sc.numel() * (1 - q / 100)))).values
                    k = (sc > thr).long() * K
                lg = m.rest(h, k); nl = nll_of(lg, y)
                ce += nl.sum().item(); nt += nl.numel(); ce_ans += nl[am].sum().item(); na += int(am.sum())
                hit = lg.argmax(-1) == y
                ok += hit[am].sum().item(); n += int(am.sum())
                for d in amd[am].unique().tolist():
                    sel = amd == d; okd[d] = okd.get(d, 0) + hit[sel].sum().item(); nd[d] = nd.get(d, 0) + int(sel.sum())
            res[name] = {"ce": round(ce / nt, 4), "ce_ans": round(ce_ans / max(1, na), 4), "ans_char_acc": round(ok / max(1, n), 4),
                         "by_depth": {str(d): [round(okd[d] / nd[d], 4), nd[d]] for d in sorted(nd)}}
        # where does the gain sit?
        g = torch.cat([(r[4] - r[5]).flatten() for r in rows]); amf = torch.cat([r[2].flatten() for r in rows])
        res["gain_mean_answer_pos"] = round(g[amf].mean().item(), 4); res["gain_mean_other"] = round(g[~amf].mean().item(), 4)
        gp = torch.cat([r[7].flatten() for r in rows])
        res["gainhead_corr"] = round(torch.corrcoef(torch.stack([gp, g]))[0, 1].item(), 4)
    m.train(); return res


def train(a):
    torch.manual_seed(a.seed); rng = random.Random(a.seed); torch.set_num_threads(a.threads)
    global DEV; DEV = a.device
    global PD; PD = a.pd
    global MAXD; MAXD = a.maxd
    global CB; CB = a.cb
    global TASK, MAXC; TASK = a.task; MAXC = a.maxc
    m = PauseLM(d=a.d, T=a.seq, K=a.K, lower=a.lower, upper=a.upper, kv=a.think_kv, mem_p=a.mem_p).to(DEV); opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    os.makedirs(a.out, exist_ok=True); ck = os.path.join(a.out, "ckpt.pt"); step0 = 0; log = []
    if os.path.exists(ck):
        s = torch.load(ck, weights_only=False); m.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); step0 = s["step"]; log = s["log"]
        rng = random.Random(a.seed + step0)
    t0 = time.time()
    for step in range(step0 + 1, a.steps + 1):
        lr = a.lr * min(1, step / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for gr in opt.param_groups:
            gr["lr"] = lr
        x, y, am = batch(rng, a.batch, a.seq); h = m.lower_state(x)
        if a.arm == "none":
            k = torch.zeros_like(x)
        elif a.arm == "uniform" or (a.arm == "curric" and step <= a.steps // 4):   # curric: grow the think block first
            k = torch.full_like(x, a.K)
        elif False:
            k = torch.full_like(x, a.K)
        elif a.arm == "seqmix":   # 12-29: whole sequence thinks (k=K) or not (k=0), 50/50 -> both modes stay intact
            k = (torch.rand(x.shape[0], 1, device=DEV) < 0.5).long().expand_as(x) * a.K
        elif a.arm in ("policy", "policymix", "curric"):   # 12-29: think (k=K) where the gain head scores highest (top 30%) + 10% random exploration
            with torch.no_grad():
                lg0 = m.rest(h, torch.zeros_like(x)); p0 = lg0.softmax(-1)
                sc = m.gain(torch.cat([h, (-(p0 * lg0.log_softmax(-1)).sum(-1)).unsqueeze(-1), p0.max(-1).values.unsqueeze(-1)], -1)).squeeze(-1)
                thr = sc.flatten().kthvalue(int(sc.numel() * 0.7)).values
            k = ((sc > thr) | (torch.rand(x.shape, device=DEV) < 0.1)).long() * a.K
            if a.arm == "policymix":   # half of the sequences never think -> keep the no-think mode intact
                k = k * (torch.rand(x.shape[0], 1, device=DEV) < 0.5).long()
        else:
            k = torch.randint(1, a.K + 1, x.shape, device=DEV) * (torch.rand(x.shape, device=DEV) < 0.3).long()
        loss = nll_of(m.rest(h, k), y).mean()
        if a.arm in ("random", "seqmix", "policy", "policymix", "curric"):   # gain head: regress the measured per-position gain of a full thought (targets detached)
            with torch.no_grad():
                lg0 = m.rest(h, torch.zeros_like(x)); gt = nll_of(lg0, y) - nll_of(m.rest(h, torch.full_like(x, a.K)), y)
                p = lg0.softmax(-1); ent = -(p * lg0.log_softmax(-1)).sum(-1); pm = p.max(-1).values
            gp = m.gain(torch.cat([h.detach(), ent.unsqueeze(-1), pm.unsqueeze(-1)], -1)).squeeze(-1)
            loss = loss + 0.1 * F.smooth_l1_loss(gp, gt)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.3f} {(time.time() - t0) / (step - step0):.3f}s/step", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate(m, 12345, 8, 32, a.seq, a.K); r["step"] = step; log.append(r); print(json.dumps(r), flush=True)
            torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "step": step, "log": log}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
            json.dump({"args": vars(a), "log": log}, open(os.path.join(a.out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["test", "train"])
    ap.add_argument("--arm", default="random", choices=["none", "uniform", "random", "seqmix", "policy", "policymix", "curric"]); ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--seq", type=int, default=192); ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--K", type=int, default=4); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="artifacts/v9/xpause")
    ap.add_argument("--device", default="cpu"); ap.add_argument("--pd", type=float, default=0.12)
    ap.add_argument("--maxd", type=int, default=None, help="deepest chain asked in training text (eval asks all depths)")
    ap.add_argument("--mem-p", type=int, default=None, help="thought-memory stage length (default K//2 = one stage)")
    ap.add_argument("--task", default="chain", choices=["chain", "search"]); ap.add_argument("--maxc", type=int, default=3)
    ap.add_argument("--cb", type=float, default=0.0, help="chain bias: derived statements built on the latest derived variable")
    ap.add_argument("--think-kv", default="self", choices=["self", "lower", "tb", "tbmem"])
    ap.add_argument("--lower", type=int, default=2); ap.add_argument("--upper", type=int, default=2)
    a = ap.parse_args()
    test() if a.cmd == "test" else train(a)
