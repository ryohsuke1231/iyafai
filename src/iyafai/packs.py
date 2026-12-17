"""C2: topic packs on a converted Qwen3.5 core (design v3 §11.2).

A pack = one extra gated FFN (width --pack-width) in every used layer, zero-initialised output, so adding packs
does not change the model. Each training sequence comes from ONE topic stream (documents of one topic cluster,
concatenated), i.e. topic-blocked reading. Pack choice:
  oracle   the sequence's topic group (training, and an upper bound at eval)
  router   a learned linear gate on the mean prelude state of the first --route-tok tokens (causal: the loss is
           only counted after them); trained with CE against the topic group, used hard at eval
Baselines at equal tokens: --n-packs 1 (one shared extra FFN = same active params) and --pack-width 0 (no extra).

    python -m iyafai.packs train --data data/c1 --topics runs/c2_embed/topics.npz --out runs/c2_p8 --n-packs 8
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from iyafai.retro import Retro, load_base, rng, byte_lens, poisson_lognormal, chunked_loss


class PackMLP(nn.Module):
    """mode 'add':  y = mlp(x) + pack_k(x), pack_k a new gated FFN of width w with zero-init output.
    mode 'copy': y = mlp_k(x), mlp_k starts as an exact copy of the layer's FFN (BTX-style branch)."""
    def __init__(self, mlp, d, n, w, mode="copy"):
        super().__init__()
        self.mlp = mlp
        self.n, self.w, self.mode = n, w, mode
        if n and mode == "copy":
            gu = torch.cat([mlp.gate_proj.weight.t(), mlp.up_proj.weight.t()], 1).detach()   # [d, 2ff]
            self.up = nn.Parameter(gu[None].repeat(n, 1, 1).clone())
            self.down = nn.Parameter(mlp.down_proj.weight.t().detach()[None].repeat(n, 1, 1).clone())   # [n, ff, d]
        elif n and w:
            self.up = nn.Parameter(torch.randn(n, d, 2 * w) * d ** -0.5)
            self.down = nn.Parameter(torch.zeros(n, w, d))
        self.sel = None   # [B] long pack ids, set by the owner before forward

    def forward(self, x):
        if not self.n or self.sel is None:
            return self.mlp(x)
        up = self.up[self.sel].to(x.dtype); down = self.down[self.sel].to(x.dtype)
        g, u = torch.bmm(x, up).chunk(2, -1)
        z = torch.bmm(F.silu(g) * u, down)
        return z if self.mode == "copy" else self.mlp(x) + z


class PackModel(nn.Module):
    def __init__(self, core: Retro, n_packs, width, n_groups, route_tok, mode="copy", layers=None):
        super().__init__()
        self.core = core
        d = core.embed.weight.shape[1]
        self.pmlps = []
        allL = [l for blk in [core.prelude, core.recur, core.coda] for l in blk]
        for j, l in enumerate(allL):
            if layers is None or j in layers:
                l.mlp = PackMLP(l.mlp, d, n_packs, width, mode)
                self.pmlps.append(l.mlp)
        self.router = nn.Linear(d, n_groups)
        self.route_tok = route_tok

    def set_packs(self, sel):
        for m in self.pmlps:
            m.sel = sel

    def route_logits(self, ids):
        """Router input: mean prelude state over the first route_tok tokens (computed without packs)."""
        self.set_packs(None)
        c = self.core
        x = ids[:, : self.route_tok]
        h = c.embed(x)
        pos = torch.arange(x.shape[1], device=x.device).view(1, 1, -1).expand(3, x.shape[0], -1)
        ck, c.ckpt = c.ckpt, False      # no recompute: pack selection changes after this call
        e = c._run(c.prelude, h, c.rotary(h, pos))
        c.ckpt = ck
        return self.router(e.float().mean(1))


def topic_streams(data, topics, n_groups, seed=0):
    """Group the K topic clusters into n_groups by k-means on their centers; return per-group token index arrays."""
    t = np.load(topics)
    lab, C = t["labels"], t["centers"]
    if n_groups < len(C):
        from sklearn.cluster import KMeans
        g = KMeans(n_groups, n_init=5, random_state=seed).fit(C).labels_
    else:
        g = np.arange(len(C))
    docs = np.load(os.path.join(os.path.dirname(topics), "docs.npy"))
    grp = g[lab]
    return [docs[grp == k] for k in range(n_groups)], grp


class TopicData:
    def __init__(self, data, groups_docs, split_frac=0.005, seed=0):
        self.a = np.memmap(f"{data}/train.r.u32", dtype=np.uint32, mode="r")
        r = np.random.RandomState(seed)
        self.train, self.val = [], []
        for d in groups_docs:
            d = d[r.permutation(len(d))]
            nv = max(4, int(len(d) * split_frac))
            self.val.append(d[:nv]); self.train.append(d[nv:])

    def window(self, docs, T, r):
        """T+1 tokens of consecutive documents of one group starting at a random doc."""
        out = []; n = 0
        i = r.randint(len(docs))
        while n < T + 1:
            s, e = docs[i % len(docs)]
            out.append(self.a[s:e + 1]); n += e + 1 - s; i += 1
        return np.concatenate(out)[: T + 1].astype(np.int64)

    def batch(self, B, T, r, groups=None, split="train"):
        src = self.train if split == "train" else self.val
        gs = groups if groups is not None else r.randint(len(src), size=B)
        x = np.stack([self.window(src[g], T, r) for g in gs])
        return x, np.asarray(gs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--base", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--init", default=None, help="Retro ckpt to start from (else layers below)")
    ap.add_argument("--prelude", default="0-3"); ap.add_argument("--recur", default="12-19"); ap.add_argument("--coda", default="20-23")
    ap.add_argument("--r", type=float, default=1, help="mean recurrence in training (1 = fixed 1)")
    ap.add_argument("--data", required=True); ap.add_argument("--topics", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n-groups", type=int, default=8); ap.add_argument("--n-packs", type=int, default=8)
    ap.add_argument("--mode", default="copy", choices=["copy", "add"]); ap.add_argument("--pack-layers", default="16-23", help="indices into the used-layer list")
    ap.add_argument("--pack-width", type=int, default=1024); ap.add_argument("--route-tok", type=int, default=128)
    ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--pack-lr", type=float, default=5e-4)
    ap.add_argument("--teacher", default=None, help="HF id/path of a bigger same-vocab teacher for KD (training loss)")
    ap.add_argument("--kd", type=float, default=0.7)
    ap.add_argument("--freeze-core", action="store_true", help="train only packs + router")
    ap.add_argument("--eval-every", type=int, default=500); ap.add_argument("--eval-seqs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed); r = np.random.RandomState(a.seed)
    os.makedirs(a.out, exist_ok=True)
    keep = np.load(f"{a.data}/keep.npy")
    _, tm = load_base(a.base, "cpu", dtype=torch.float32)
    if a.init:
        sd = torch.load(a.init, map_location="cpu", weights_only=False); ar = sd["args"]
        core = Retro(tm, rng(ar["prelude"]), rng(ar["recur"]), rng(ar["coda"]), keep); core.load_state_dict(sd["model"], strict=False)
    else:
        core = Retro(tm, rng(a.prelude), rng(a.recur), rng(a.coda), keep)
    core.embed.to(torch.bfloat16); core.ckpt = True
    del tm
    model = PackModel(core, a.n_packs, a.pack_width, a.n_groups, a.route_tok, a.mode, set(rng(a.pack_layers))).to(dev)
    teacher = None
    if a.teacher:
        tmod, ttm = load_base(a.teacher, dev)
        teacher = Retro(ttm, list(range(len(ttm.layers))), [], [], keep, head_weight=tmod.get_output_embeddings().weight).to(dev).eval()
        del tmod
        for p_ in teacher.parameters():
            p_.requires_grad_(False)
    gdocs, _ = topic_streams(a.data, a.topics, a.n_groups, a.seed)
    data = TopicData(a.data, gdocs, seed=a.seed)
    print("group docs", [len(g) for g in gdocs], flush=True)
    m = np.full(int(keep.max()) + 1, -1, np.int64); m[keep] = np.arange(len(keep))
    lens = byte_lens(f"{a.data}/tokenizer.json", len(m))
    pack_p = [p for n, p in model.named_parameters() if (n.endswith(".up") or n.endswith(".down") or n.startswith("router")) and p.requires_grad]
    ids = set(map(id, pack_p))
    core_p = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    if a.freeze_core:
        for p in core_p:
            p.requires_grad_(False)
        core_p = []
    import bitsandbytes as bnb
    groups = [dict(params=pack_p, lr=a.pack_lr)] + ([dict(params=core_p, lr=a.lr)] if core_p else [])
    opt = bnb.optim.AdamW8bit(groups, betas=(0.9, 0.95), weight_decay=0.0)
    base_lr = [g["lr"] for g in opt.param_groups]
    print("pack params %.1fM core trainable %.1fM" % (sum(p.numel() for p in pack_p) / 1e6, sum(p.numel() for p in core_p) / 1e6), flush=True)
    logf = open(f"{a.out}/log.jsonl", "a")
    R0 = a.route_tok

    def lm_loss(x, sel, rr):
        if not torch.is_grad_enabled() and x.shape[0] > 4:      # eval: sub-batches (logits of 16x1024x60k do not fit)
            return torch.cat([lm_loss(x[i:i + 4], sel[i:i + 4] if sel is not None else None, rr) for i in range(0, x.shape[0], 4)])
        model.set_packs(sel)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = core.hidden(x[:, :-1], rr, bptt=4)[:, R0:]
            lg = core.logits(h).float()
        y = torch.from_numpy(m[x[:, R0 + 1:].cpu().numpy()]).to(dev)
        return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="none").view(y.shape)

    @torch.no_grad()
    def evaluate(step):
        model.eval(); er = np.random.RandomState(123)
        res = {}
        tot = {k: 0.0 for k in ["oracle", "router", "nopack"]}; nb = 0.0; correct = 0; n = 0
        per_group = []
        for g in range(a.n_groups):
            xs, _ = data.batch(a.eval_seqs, a.seq, er, groups=[g] * a.eval_seqs, split="val")
            x = torch.from_numpy(xs).to(dev)
            b = lens[xs[:, R0 + 1:]].sum() * math.log(2); nb += b
            rr = max(1, round(a.r))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pr = model.route_logits(x).argmax(-1)
            correct += int((pr == g).sum()); n += len(pr)
            sel_o = torch.full((len(xs),), g if a.n_packs > 1 else 0, device=dev)
            lo = lm_loss(x, sel_o, rr).sum().item()
            lr_ = lm_loss(x, pr if a.n_packs > 1 else sel_o, rr).sum().item()
            ln = lm_loss(x, None, rr).sum().item()
            tot["oracle"] += lo; tot["router"] += lr_; tot["nopack"] += ln
            per_group.append(round(lo / b, 4))
        res = {k: v / nb for k, v in tot.items()}; res["route_acc"] = correct / n; res["oracle_per_group"] = per_group
        model.train()
        logf.write(json.dumps(dict(step=step, eval=res)) + "\n"); logf.flush(); print("eval", step, res, flush=True)
        return res

    evaluate(0)
    if teacher is not None:      # sanity: teacher bpb on the same val windows
        with torch.no_grad():
            er = np.random.RandomState(123); tl = 0.0; nb = 0.0
            for g in range(a.n_groups):
                xs, _ = data.batch(a.eval_seqs, a.seq, er, groups=[g] * a.eval_seqs, split="val")
                x = torch.from_numpy(xs).to(dev)
                for i in range(0, len(xs), 4):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg = teacher.logits(teacher.hidden(x[i:i + 4, :-1], 0)[:, R0:]).float()
                    y = torch.from_numpy(m[xs[i:i + 4, R0 + 1:]]).to(dev)
                    tl += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="sum").item()
                nb += lens[xs[:, R0 + 1:]].sum() * math.log(2)
        print("teacher bpb", tl / nb, flush=True); logf.write(json.dumps(dict(teacher_bpb=tl / nb)) + "\n"); logf.flush()
    t0 = time.time(); tokens = 0
    for step in range(1, a.steps + 1):
        f = min(1, step / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g, bl in zip(opt.param_groups, base_lr):
            g["lr"] = bl * f
        xs, gs = data.batch(a.batch, a.seq, r)
        x = torch.from_numpy(xs).to(dev)
        rr = poisson_lognormal(a.r, maxr=16) if a.r > 1 else 1
        sel = torch.from_numpy(gs).to(dev) if a.n_packs > 1 else torch.zeros(len(gs), dtype=torch.long, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rl = F.cross_entropy(model.route_logits(x).float(), torch.from_numpy(gs).to(dev))
        if teacher is None:
            loss = lm_loss(x, sel, rr).mean()      # last, so the pack selection stays set for checkpoint recompute
        else:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                th = teacher.hidden(x[:, :-1], 0)[:, R0:]
            model.set_packs(sel)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = core.hidden(x[:, :-1], rr, bptt=4)[:, R0:]
                y = torch.from_numpy(m[x[:, R0 + 1:].cpu().numpy()]).to(dev)
                loss = chunked_loss(h, core.head, y, th, teacher.head, a.kd)
        (loss + 0.1 * rl).backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        tokens += x.numel()
        if step % 20 == 0:
            rec = dict(step=step, loss=round(loss.item(), 4), route=round(rl.item(), 3), r=rr, tok_s=round(tokens / (time.time() - t0)))
            logf.write(json.dumps(rec) + "\n"); logf.flush(); print(rec, flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            evaluate(step)
    sd = {k: v for k, v in model.state_dict().items() if k.endswith(".up") or k.endswith(".down") or k.startswith("router")}
    torch.save(dict(packs=sd, args=vars(a)), f"{a.out}/packs.pt")
    open(f"{a.out}/done", "w").write("ok")


if __name__ == "__main__":
    main()
