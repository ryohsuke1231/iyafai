"""C1: convert a pretrained Qwen3.5 into our architecture (prelude -> shared recurrent core x r -> coda,
pruned ~60k output vocab) and retrain it ("retrofitted recurrence", McLeish et al. 2025).

    python -m iyafai.retro layers  --base Qwen/Qwen3.5-0.8B-Base --data data/c1          # layer-drop scan
    python -m iyafai.retro train   --base ... --data ... --out runs/c1_retro --prelude 0-3 --recur 12-19 --coda 20-23
    python -m iyafai.retro eval    --ckpt runs/c1_retro/ckpt.pt --rs 1,2,4,8,16

Think = the core block applied r times to the whole sequence; r is random in training (Poisson-lognormal,
mean ramped up by a curriculum, gradients through the last --bptt iterations only), chosen freely at test time.
State update: s <- R(A [s; e]) where e is the prelude output; A = [I, 0] at init, so r=1 equals the
layer-dropped original exactly.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def rng(s):
    out = []
    for part in s.split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def load_base(name, device, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    tm = m.model if hasattr(m, "model") else m
    if hasattr(tm, "language_model"):
        tm = tm.language_model
    return m.to(device).eval(), tm


class Retro(nn.Module):
    def __init__(self, tm, prelude, recur, coda, keep, adapter=True, head_weight=None):
        super().__init__()
        L = tm.layers
        self.embed = tm.embed_tokens
        self.embed.weight.requires_grad_(False)
        self.prelude = nn.ModuleList([L[i] for i in prelude])
        self.recur = nn.ModuleList([L[i] for i in recur])
        self.coda = nn.ModuleList([L[i] for i in coda])
        self.norm = tm.norm
        self.rotary = tm.rotary_emb
        self.types = {id(l): l.block_type for l in L}
        d = self.embed.weight.shape[1]
        self.register_buffer("keep", torch.as_tensor(keep, dtype=torch.long), persistent=True)
        hw = head_weight if head_weight is not None else self.embed.weight   # untied models (e.g. 9B) pass lm_head
        self.head = nn.Parameter(hw.detach()[self.keep].clone())
        self.adapter = nn.Linear(2 * d, d, bias=False) if adapter and len(recur) else None
        if self.adapter is not None:
            with torch.no_grad():
                w = torch.zeros(d, 2 * d); w[:, :d] = torch.eye(d)
                self.adapter.weight.copy_(w)
        self.layer_ids = dict(prelude=prelude, recur=recur, coda=coda)
        self.ckpt = False
        self.pause_id = None
        self.pause_vec = nn.Parameter(self.embed.weight.detach().float().mean(0).clone())

    def _run(self, layers, h, pe):
        for l in layers:
            if self.ckpt and self.training and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(lambda x, l=l: l(x, position_embeddings=pe, attention_mask=None), h,
                                                      use_reentrant=False)
            else:
                h = l(h, position_embeddings=pe, attention_mask=None)
        return h

    def hidden(self, ids, r, bptt=None):
        B, T = ids.shape
        h = self.embed(ids)
        if self.pause_id is not None:
            h = torch.where((ids == self.pause_id)[..., None], self.pause_vec.to(h.dtype), h)
        pos = torch.arange(T, device=ids.device).view(1, 1, -1).expand(3, B, -1)
        pe = self.rotary(h, pos)
        e = self._run(self.prelude, h, pe)
        s = e
        for i in range(r):
            grad = bptt is None or i >= r - bptt
            with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
                x = self.adapter(torch.cat([s, e], -1)) if self.adapter is not None else s
                s = self._run(self.recur, x, pe)
        h = self._run(self.coda, s, pe)
        return self.norm(h)

    def logits(self, h):
        return h @ self.head.to(h.dtype).t()


def _chunk_loss(h, head, y, th, thead, kd, kdm=None):
    lg = (h @ head.to(h.dtype).t()).float()
    ce = F.cross_entropy(lg, y, reduction="sum")
    if th is None:
        return ce
    tl = (th @ thead.to(th.dtype).t()).float()
    kl = F.kl_div(F.log_softmax(lg, -1), F.log_softmax(tl, -1), log_target=True, reduction="none").sum(-1)
    kl = (kl * kdm).sum() if kdm is not None else kl.sum()
    return (1 - kd) * ce + kd * kl


def chunked_loss(h, head, y, th, thead, kd, chunk=2048, kdm=None):
    """Mean per-token (1-kd)*CE + kd*KL(teacher||student) without materialising all logits at once."""
    h = h.reshape(-1, h.shape[-1]); y = y.reshape(-1)
    th = th.reshape(-1, th.shape[-1]) if th is not None else None
    kdm = kdm.reshape(-1).float() if kdm is not None else None
    tot = 0.0
    for i in range(0, h.shape[0], chunk):
        sl = slice(i, i + chunk)
        tot = tot + torch.utils.checkpoint.checkpoint(_chunk_loss, h[sl], head, y[sl], th[sl] if th is not None else None,
                                                      thead, kd, kdm[sl] if kdm is not None else None, use_reentrant=False)
    return tot / h.shape[0]


PAUSE = 248051   # <|quad_start|>, reused as the latent "think" slot


def poisson_lognormal(mean, sigma=0.5, maxr=32):
    if mean <= 1:
        return 1
    tau = np.random.normal(math.log(mean) - sigma ** 2 / 2, sigma)
    return int(min(maxr, max(1, np.random.poisson(math.exp(tau)))))


class Data:
    def __init__(self, d, keep, split="train"):
        self.a = np.memmap(f"{d}/{split}.r.u32", dtype=np.uint32, mode="r")
        V = int(max(keep.max(), self.a[:1000000].max())) + 1
        self.map = np.full(V, -1, np.int64); self.map[keep] = np.arange(len(keep))

    def batch(self, B, T, dev, gen=None):
        g = gen or np.random
        st = g.randint(0, len(self.a) - T - 2, size=B)
        x = np.stack([self.a[s:s + T + 1] for s in st]).astype(np.int64)
        return torch.from_numpy(x[:, :-1]).to(dev), torch.from_numpy(self.map[x[:, 1:]]).to(dev)


class Synth:
    """Multi-hop arithmetic chains written as text; the answer needs `depth` sequential lookups+adds, no CoT.
    "v3=41. q8=v3+17. a1=29. z5=q8-6. ... z5? =52" (mod 100, shuffled statements, distractors)."""
    def __init__(self, tokpath, keep, pause_id=None, pause_k=0):
        self.pause_id, self.pause_k = pause_id, pause_k
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(tokpath)
        self.map = np.full(260000, -1, np.int64); self.map[keep] = np.arange(len(keep))

    def problem(self, g, depth):
        q, a, _ = self.problem_v(g, depth)
        return q, a

    def problem_v(self, g, depth):
        names = set()
        while len(names) < depth + 1 + 3:
            names.add(chr(97 + g.randint(26)) + str(g.randint(10)))
        names = list(names); g.shuffle(names)
        chain, dis = names[:depth + 1], names[depth + 1:]
        v = g.randint(100); stm = [f"{chain[0]}={v}"]; vals = [v]
        for i in range(1, depth + 1):
            c = g.randint(1, 10)
            if g.rand() < 0.4:
                stm.append(f"{chain[i]}={chain[i-1]}")
                vals.append(v); continue
            elif g.rand() < 0.67:
                v = (v + c) % 100; stm.append(f"{chain[i]}={chain[i-1]}+{c}")
            else:
                v = (v - c) % 100; stm.append(f"{chain[i]}={chain[i-1]}-{c}")
            vals.append(v)
        for d in dis:
            stm.append(f"{d}={g.randint(100)}")
        g.shuffle(stm)
        return ". ".join(stm) + f". {chain[-1]}? =", f"{v:02d}", vals

    def sequence(self, g, T, maxd, aux=None):
        ids, ans = [], []
        while len(ids) < T + 1:
            d = g.randint(1, maxd + 1)
            q, a, vals = self.problem_v(g, d)
            qi = self.tok.encode(q, add_special_tokens=False).ids; ai = self.tok.encode(a, add_special_tokens=False).ids
            if self.pause_k and aux is not None:          # intermediate mode: K slots, slot j holds the value after hop j+1
                base = len(ids) + len(qi)
                for j in range(self.pause_k):
                    aux.append((base + j, vals[min(j + 1, d)]))
                qi = qi + [self.pause_id] * self.pause_k
            elif self.pause_k:
                qi = qi + [self.pause_id] * g.randint(0, self.pause_k + 1)
            ans += list(range(len(ids) + len(qi), len(ids) + len(qi) + len(ai)))
            ids += qi + ai + self.tok.encode("\n", add_special_tokens=False).ids
        if aux is not None:
            aux[:] = [(p_, v_) for p_, v_ in aux if p_ < T]
        return np.array(ids[:T + 1], np.int64), [i for i in ans if i < T + 1]

    @torch.no_grad()
    def evaluate(self, model, rs, dev, depths=range(1, 13), n=64, pauses=(0,)):
        out = {}
        for k in pauses:
            res = self._evaluate(model, rs, dev, depths, n, k)
            if len(pauses) == 1:
                return res
            out[f"pause{k}"] = res
        return out

    def _evaluate(self, model, rs, dev, depths, n, k):
        g = np.random.RandomState(999); out = {}
        model.eval()
        for d in depths:
            items = [self.problem(g, d) for _ in range(n)]
            seqs = [self.tok.encode(q, add_special_tokens=False).ids + [self.pause_id] * k + self.tok.encode(a, add_special_tokens=False).ids
                    for q, a in items]
            alen = [len(self.tok.encode(a, add_special_tokens=False).ids) for _, a in items]
            nl = self.tok.encode("\n", add_special_tokens=False).ids[0]
            L = max(map(len, seqs)) + 1; x = np.full((n, L), nl, np.int64)
            for i, sq in enumerate(seqs):
                x[i, L - len(sq):] = sq        # left-pad with newlines (the separator used in training)
            xt = torch.from_numpy(x).to(dev)
            for r in rs:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model.logits(model.hidden(xt, r)).float()
                pred = lg.argmax(-1).cpu().numpy()
                ok = 0
                for i in range(n):
                    tgt = self.map[x[i, L - alen[i]:]]
                    ok += int((pred[i, L - alen[i] - 1:L - 1] == tgt).all())
                out.setdefault(r, {})[d] = ok / n
        model.train()
        return out


def byte_lens(tokpath, V):
    import json as js
    tj = js.load(open(tokpath))
    L = np.ones(V, np.float64)
    for s, i in tj["model"]["vocab"].items():
        L[i] = len(s)
    return L


@torch.no_grad()
def evaluate(model, d, keep, rs, dev, n_tok=200000, T=1024, B=4, tokpath=None):
    a = np.memmap(f"{d}/val.r.u32", dtype=np.uint32, mode="r")[: n_tok + 1].astype(np.int64)
    m = np.full(int(max(keep.max(), a.max())) + 1, -1, np.int64); m[keep] = np.arange(len(keep))
    lens = byte_lens(tokpath, len(m)) if tokpath else None
    nbytes = lens[a[1:]].sum() if lens is not None else None
    model.eval()
    res = {}
    n = (len(a) - 1) // T
    for r in rs:
        tot = 0.0; cnt = 0
        for i in range(0, n, B):
            xs = [a[j * T:(j + 1) * T + 1] for j in range(i, min(n, i + B))]
            x = torch.from_numpy(np.stack(xs)).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.hidden(x[:, :-1], r)
                lg = model.logits(h).float()
            tgt = torch.from_numpy(m[x[:, 1:].cpu().numpy()]).to(dev)
            tot += F.cross_entropy(lg.view(-1, lg.shape[-1]), tgt.view(-1), reduction="sum").item(); cnt += tgt.numel()
        lt = tot / cnt
        res[r] = dict(loss=lt, bpb=(tot / math.log(2) / lens[a[1:n * T + 1]].sum()) if lens is not None else None)
    model.train()
    return res


def cmd_layers(a):
    dev = "cuda"
    keep = np.load(f"{a.data}/keep.npy")
    _, tm = load_base(a.base, dev)
    N = len(tm.layers)
    out = {}
    full = Retro(tm, list(range(N)), [], [], keep).to(dev)
    out["full"] = evaluate(full, a.data, keep, [0], dev, n_tok=a.eval_tok, tokpath=a.tok)[0]
    print("full", out["full"], flush=True)
    for g in range(0, N, a.group):
        rest = [i for i in range(N) if not (g <= i < g + a.group)]
        mdl = Retro(tm, rest, [], [], keep).to(dev)
        out[f"drop{g}-{g + a.group - 1}"] = evaluate(mdl, a.data, keep, [0], dev, n_tok=a.eval_tok, tokpath=a.tok)[0]
        print(f"drop {g}-{g + a.group - 1}", out[f"drop{g}-{g + a.group - 1}"], flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


def cmd_train(a):
    dev = "cuda"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    keep = np.load(f"{a.data}/keep.npy")
    _, tm = load_base(a.base, "cpu", dtype=torch.float32)
    model = Retro(tm, rng(a.prelude), rng(a.recur), rng(a.coda), keep)
    model.ckpt = a.grad_ckpt
    model.embed.to(torch.bfloat16)
    model.to(dev)
    del tm
    torch.cuda.empty_cache()
    teacher = None
    if a.kd > 0:
        tmod, ttm = load_base(a.teacher or a.base, dev)
        teacher = Retro(ttm, list(range(len(ttm.layers))), [], [], keep, head_weight=tmod.get_output_embeddings().weight).to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    print("trainable params", sum(p.numel() for p in params) / 1e6, "M", flush=True)
    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    data = Data(a.data, keep)
    synth = Synth(a.tok, keep, PAUSE, a.pause_k) if a.synth_frac > 0 else None
    if a.pause_k:
        model.pause_id = PAUSE
    if a.interm:
        model.aux_head = nn.Linear(model.embed.weight.shape[1], 100).to(dev)
        opt.add_param_group(dict(params=list(model.aux_head.parameters()), lr=a.lr * 10))
        params += list(model.aux_head.parameters())
    step = 0
    logf = open(f"{a.out}/log.jsonl", "a")
    ck = f"{a.out}/ckpt.pt"
    if os.path.exists(ck):
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(sd["model"], strict=False); opt.load_state_dict(sd["opt"]); step = sd["step"]
    elif a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"], strict=False)
        print("init from", a.init, flush=True)
    if os.path.exists(ck):
        np.random.set_state(sd["np_rng"])
        print("resumed at", step, flush=True)
    stop = {"flag": False}
    import signal
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))

    def save():
        sd = {k: v for k, v in model.state_dict().items() if not k.startswith("embed.")}
        torch.save(dict(model=sd, opt=opt.state_dict(), step=step, np_rng=np.random.get_state(), args=vars(a)), ck + ".tmp")
        os.replace(ck + ".tmp", ck)

    total = a.steps
    t0 = time.time(); tokens = 0
    if step == 0 and a.eval_every:
        ev = evaluate(model, a.data, keep, rng(a.eval_rs), dev, n_tok=a.eval_tok, tokpath=a.tok)
        logf.write(json.dumps(dict(step=0, eval=ev)) + "\n"); logf.flush(); print("eval0", ev, flush=True)
    model.train()
    while step < total and not stop["flag"]:
        lr = a.lr * min(1, (step + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, step / total))))
        for g in opt.param_groups:
            g["lr"] = lr
        mu = 1 + (a.mean_r - 1) * min(1, step / max(1, a.curriculum * total))
        tot_loss = 0.0; rs = []
        for _ in range(a.accum):
            x, y = data.batch(a.batch, a.seq, dev)
            kdm = torch.ones_like(y, dtype=torch.float32)
            if synth is not None:
                kdm[: int(round(a.synth_frac * a.batch))] = 0
                ns = int(round(a.synth_frac * a.batch))
                auxl = []
                for j in range(ns):
                    cur = max(1, min(a.synth_depth, 1 + int(a.synth_depth * 1.5 * step / total)))   # depth curriculum
                    al = [] if a.interm else None
                    sq, _ = synth.sequence(np.random, a.seq, cur, aux=al)
                    if al:
                        auxl += [(j, p_, v_) for p_, v_ in al]
                    ys = synth.map[sq[1:]].copy(); ys[sq[1:] == PAUSE] = -1; x[j] = torch.from_numpy(sq[:-1]); y[j] = torch.from_numpy(np.where(ys < 0, -100, ys))
            r = poisson_lognormal(mu, maxr=a.max_r) if len(model.recur) and not a.fixed_r else max(1, a.fixed_r) if len(model.recur) else 0
            rs.append(r)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.hidden(x, r, bptt=a.bptt)
                th = None
                if teacher is not None:
                    with torch.no_grad():
                        th = teacher.hidden(x, 0)
                loss = chunked_loss(h, model.head, y, th, teacher.head if teacher is not None else None, a.kd, kdm=kdm)
                if synth is not None and a.interm and auxl:
                    ai_ = torch.tensor(auxl, device=dev)
                    lgx = model.aux_head(h[ai_[:, 0], ai_[:, 1]].float())
                    loss = loss + a.aux_w * max(0.0, 1 - step / max(1, a.aux_decay * total)) * F.cross_entropy(lgx, ai_[:, 2])
            (loss / a.accum).backward()
            tot_loss += loss.item() / a.accum
            tokens += x.numel()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 20 == 0:
            el = time.time() - t0
            rec = dict(step=step, loss=round(tot_loss, 4), lr=lr, mu=round(mu, 2), r=rs, tok_s=round(tokens / el), mem=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            logf.write(json.dumps(rec) + "\n"); logf.flush(); print(rec, flush=True)
        if a.eval_every and step % a.eval_every == 0:
            ev = evaluate(model, a.data, keep, rng(a.eval_rs), dev, n_tok=a.eval_tok, tokpath=a.tok)
            logf.write(json.dumps(dict(step=step, eval=ev)) + "\n"); logf.flush(); print("eval", step, ev, flush=True)
            if synth is not None:
                se = synth.evaluate(model, rng(a.eval_rs), dev, pauses=rng(a.eval_pause))
                logf.write(json.dumps(dict(step=step, synth=se)) + "\n"); logf.flush(); print("synth", step, se, flush=True)
            save()
    save()
    if step >= total:
        ev = evaluate(model, a.data, keep, rng(a.final_rs), dev, n_tok=a.eval_tok, tokpath=a.tok)
        logf.write(json.dumps(dict(step=step, final=ev)) + "\n"); logf.flush(); print("final", ev, flush=True)
        if synth is not None:
            se = synth.evaluate(model, rng(a.final_rs), dev, pauses=rng(a.eval_pause))
            logf.write(json.dumps(dict(step=step, synth_final=se)) + "\n"); logf.flush(); print("synth_final", se, flush=True)
        open(f"{a.out}/done", "w").write("ok")
    else:
        raise SystemExit(143)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["layers", "train"])
    ap.add_argument("--base", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tok", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--prelude", default="0-3"); ap.add_argument("--recur", default="12-19"); ap.add_argument("--coda", default="20-23")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--seq", type=int, default=1024); ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--mean-r", type=float, default=4); ap.add_argument("--max-r", type=int, default=16)
    ap.add_argument("--fixed-r", type=int, default=0); ap.add_argument("--bptt", type=int, default=4)
    ap.add_argument("--curriculum", type=float, default=0.25)
    ap.add_argument("--kd", type=float, default=0.5)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--eval-every", type=int, default=500); ap.add_argument("--eval-tok", type=int, default=100000)
    ap.add_argument("--eval-rs", default="1,2,4,8"); ap.add_argument("--final-rs", default="1,2,3,4,6,8,12,16,24,32")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="start from this Retro ckpt (model weights only)")
    ap.add_argument("--pause-k", type=int, default=0, help="train with 0..k latent pause slots before each synth answer")
    ap.add_argument("--eval-pause", default="0")
    ap.add_argument("--interm", action="store_true", help="K=pause-k slots always; aux head predicts the value after hop j at slot j")
    ap.add_argument("--aux-w", type=float, default=0.5)
    ap.add_argument("--aux-decay", type=float, default=1e9, help="aux weight goes linearly to 0 at this fraction of training")
    ap.add_argument("--synth-frac", type=float, default=0.0); ap.add_argument("--synth-depth", type=int, default=6)
    a = ap.parse_args()
    a.tok = a.tok or f"{a.data}/tokenizer.json"
    {"layers": cmd_layers, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
