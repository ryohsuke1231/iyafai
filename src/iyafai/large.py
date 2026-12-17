"""iyafai-L: converted Qwen3.5-4B core + design-v2 modules, trained by KD from Qwen3.5-9B.

Modules (all zero-initialised on their output, so the converted model starts exactly at the original):
  --table     hashed n-gram memory (Engram-like, = v3 T1 / v2 hippocampal table). Rows are addressed only by the
              input tokens, so at inference the table can live on SSD/RAM and be prefetched one step ahead.
              e = concat over (order n, hash h) of E[hash_h(last n tokens)];  k=W_k e, v=W_v e
              h += sigmoid(<rms(h), rms(k)>/sqrt(d)) * v       (context gate; W_v zero-init)
  --plan      slow loop (v2 §8.3) + dendritic apical gate (§8.2): every C tokens a GRU plan state is updated from
              the mean mid-layer state of the previous chunk (causal); in upper layers the FFN output is
              multiplied by (1 + tanh(A_l p)) (A_l zero-init). The plan also predicts the next chunk's mean
              mid-layer state (predictive-coding auxiliary loss).
  --sleep     every --sleep-every steps, --sleep-steps replay steps on recent batches: the model WITH the table
              teaches the model WITHOUT it (KL), updating only the core trainables (memory -> cortex consolidation).
Trainable core: FFNs of the top --train-layers layers (others frozen, bf16).

    python -m iyafai.large train --data data/c1 --out runs/L1 --table
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from iyafai.retro import Retro, load_base, byte_lens, chunked_loss

P64 = (1 << 61) - 1


class HashTable(nn.Module):
    def __init__(self, d, rows=1 << 19, dim=256, orders=(2, 3), heads=2, seed=0):
        super().__init__()
        self.orders, self.heads, self.rows = orders, heads, rows
        n = len(orders) * heads
        self.emb = nn.Embedding(n * rows, dim, sparse=True)
        nn.init.normal_(self.emb.weight, std=0.02)
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("mult", torch.randint(1, 1 << 30, (n, max(orders)), generator=g, dtype=torch.long) * 2 + 1)
        self.wk = nn.Linear(n * dim, d, bias=False)
        self.wv = nn.Linear(n * dim, d, bias=False)
        nn.init.zeros_(self.wv.weight)
        self.n = n

    def addresses(self, ids):
        """ids [B,T] -> [B,T,n] row indices (only depends on the tokens up to t)."""
        B, T = ids.shape
        out = []
        j = 0
        for o in self.orders:
            pad = F.pad(ids, (o - 1, 0), value=0)
            win = torch.stack([pad[:, i:i + T] for i in range(o)], -1)            # [B,T,o]
            for h in range(self.heads):
                x = (win * self.mult[j, :o]).sum(-1)
                x = (x ^ (x >> 17)) % self.rows
                out.append(x + j * self.rows); j += 1
        return torch.stack(out, -1)

    def forward(self, h, ids):
        e = self.emb(self.addresses(ids)).flatten(2).to(h.dtype)                 # [B,T,n*dim]
        k = self.wk(e); v = self.wv(e)
        gate = torch.sigmoid((F.rms_norm(h, (h.shape[-1],)) * F.rms_norm(k, (k.shape[-1],))).sum(-1, keepdim=True) / math.sqrt(h.shape[-1]))
        return h + gate * v


class Plan(nn.Module):
    def __init__(self, d, dp=512, chunk=64):
        super().__init__()
        self.chunk, self.dp = chunk, dp
        self.inp = nn.Linear(d, dp)
        self.gru = nn.GRUCell(dp, dp)
        self.pred = nn.Linear(dp, d)

    def forward(self, h):
        """h [B,T,d] mid-layer states -> plan per position [B,T,dp] (from chunks strictly before), aux loss."""
        B, T, d = h.shape
        C = self.chunk; nc = T // C
        m = h[:, : nc * C].float().view(B, nc, C, d).mean(2)                    # [B,nc,d]
        x = self.inp(m)
        p = torch.zeros(B, self.dp, device=h.device)
        ps = []
        for c in range(nc):
            ps.append(p)                     # plan used in chunk c is built from chunks < c
            p = self.gru(x[:, c], p)
        P = torch.stack(ps, 1)                                                   # [B,nc,dp]
        aux = F.mse_loss(self.pred(P[:, 1:]), m[:, 1:].detach()) if nc > 1 else h.new_zeros(())
        P = P.repeat_interleave(C, 1)
        if P.shape[1] < T:
            P = torch.cat([P, P[:, -1:].expand(B, T - P.shape[1], -1)], 1)
        return P, aux


class ApicalMLP(nn.Module):
    def __init__(self, mlp, d, dp):
        super().__init__()
        self.mlp = mlp
        self.a = nn.Linear(dp, d, bias=False); nn.init.zeros_(self.a.weight)
        self.plan = None

    def forward(self, x):
        y = self.mlp(x)
        if self.plan is None:
            return y
        return y * (1 + torch.tanh(self.a(self.plan.to(y.dtype))))


class Large(nn.Module):
    def __init__(self, core: Retro, table_layer=-1, plan_layer=-1, plan_from=0, dp=512, chunk=64, rows=1 << 19):
        super().__init__()
        self.core = core
        d = core.embed.weight.shape[1]
        self.layers = list(core.prelude)
        self.table = HashTable(d, rows=rows) if table_layer >= 0 else None
        self.table_layer = table_layer
        self.plan = Plan(d, dp, chunk) if plan_layer >= 0 else None
        self.plan_layer = plan_layer
        self.apical = []
        if self.plan is not None:
            for i in range(plan_from, len(self.layers)):
                self.layers[i].mlp = ApicalMLP(self.layers[i].mlp, d, dp)
                self.apical.append(self.layers[i].mlp)
        self.use_table = True

    def hidden(self, ids):
        c = self.core
        B, T = ids.shape
        h = c.embed(ids)
        pos = torch.arange(T, device=ids.device).view(1, 1, -1).expand(3, B, -1)
        pe = c.rotary(h, pos)
        aux = h.new_zeros(())
        for m in self.apical:
            m.plan = None
        for i, l in enumerate(self.layers):
            if c.ckpt and self.training and torch.is_grad_enabled() and (h.requires_grad or any(p.requires_grad for p in l.parameters())):
                h = torch.utils.checkpoint.checkpoint(lambda x, l=l: l(x, position_embeddings=pe, attention_mask=None), h, use_reentrant=False)
            else:
                h = l(h, position_embeddings=pe, attention_mask=None)
            if i == self.table_layer and self.table is not None and self.use_table:
                h = self.table(h, ids)
            if i == self.plan_layer and self.plan is not None:
                P, aux = self.plan(h)
                for m in self.apical:
                    m.plan = P
        return c.norm(h), aux


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B-Base"); ap.add_argument("--teacher", default="Qwen/Qwen3.5-9B-Base")
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--train-layers", type=int, default=8)
    ap.add_argument("--table", action="store_true"); ap.add_argument("--table-layer", type=int, default=3)
    ap.add_argument("--rows", type=int, default=1 << 19); ap.add_argument("--table-lr", type=float, default=1e-3)
    ap.add_argument("--plan", action="store_true"); ap.add_argument("--plan-layer", type=int, default=15); ap.add_argument("--plan-w", type=float, default=0.1)
    ap.add_argument("--sleep", action="store_true"); ap.add_argument("--sleep-every", type=int, default=200); ap.add_argument("--sleep-steps", type=int, default=20)
    ap.add_argument("--steps", type=int, default=1200); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--mod-lr", type=float, default=3e-4); ap.add_argument("--kd", type=float, default=0.7)
    ap.add_argument("--eval-every", type=int, default=400); ap.add_argument("--eval-tok", type=int, default=65536)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    keep = np.load(f"{a.data}/keep.npy")
    _, tm = load_base(a.base, "cpu", dtype=torch.bfloat16)
    N = len(tm.layers)
    core = Retro(tm, list(range(N)), [], [], keep)
    core.ckpt = True
    for p in core.parameters():
        p.requires_grad_(False)
    trainable = []
    for l in list(core.prelude)[N - a.train_layers:]:
        l.mlp.float()
        for p in l.mlp.parameters():
            p.requires_grad_(True); trainable.append(p)
    model = Large(core, a.table_layer if a.table else -1, a.plan_layer if a.plan else -1, a.plan_layer + 1).to(dev)
    mods = [p for n, p in model.named_parameters() if p.requires_grad and not any(p is q for q in trainable) and not n.startswith("table.emb")]
    for p in mods:
        p.data = p.data.float()
    print("trainable core %.0fM, modules %.1fM, table rows %s" % (sum(p.numel() for p in trainable) / 1e6, sum(p.numel() for p in mods) / 1e6,
          model.table.emb.weight.shape if model.table is not None else None), flush=True)
    tmod, ttm = load_base(a.teacher, dev)
    teacher = Retro(ttm, list(range(len(ttm.layers))), [], [], keep, head_weight=tmod.get_output_embeddings().weight).to(dev).eval()
    del tmod
    for p in teacher.parameters():
        p.requires_grad_(False)
    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit([dict(params=trainable, lr=a.lr), dict(params=mods, lr=a.mod_lr)] if mods else trainable,
                              lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    base_lr = [g["lr"] for g in opt.param_groups]
    topt = torch.optim.SparseAdam(list(model.table.emb.parameters()), lr=a.table_lr) if model.table is not None else None
    arr = np.memmap(f"{a.data}/train.r.u32", dtype=np.uint32, mode="r")
    mp = np.full(int(keep.max()) + 1, -1, np.int64); mp[keep] = np.arange(len(keep))
    lens = byte_lens(f"{a.data}/tokenizer.json", len(mp))
    va = np.memmap(f"{a.data}/val.r.u32", dtype=np.uint32, mode="r")[: a.eval_tok + 1].astype(np.int64)
    logf = open(f"{a.out}/log.jsonl", "a")

    def batch():
        st = np.random.randint(0, len(arr) - a.seq - 2, size=a.batch)
        x = np.stack([arr[s:s + a.seq + 1] for s in st]).astype(np.int64)
        return torch.from_numpy(x).to(dev)

    @torch.no_grad()
    def evaluate(step, teacher_too=False):
        model.eval(); res = {}
        n = (len(va) - 1) // a.seq
        nb = lens[va[1:n * a.seq + 1]].sum() * math.log(2)
        modes = [("with", True)] + ([("notable", False)] if model.table is not None else [])
        for name, ut in modes:
            model.use_table = ut; tot = 0.0
            for i in range(0, n, 4):
                x = torch.from_numpy(np.stack([va[j * a.seq:(j + 1) * a.seq + 1] for j in range(i, min(n, i + 4))])).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h, _ = model.hidden(x[:, :-1])
                    lg = core.logits(h).float()
                tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), torch.from_numpy(mp[x[:, 1:].cpu().numpy()]).to(dev).reshape(-1), reduction="sum").item()
            res[name] = tot / nb
        model.use_table = True
        if teacher_too:
            tot = 0.0
            for i in range(0, n, 4):
                x = torch.from_numpy(np.stack([va[j * a.seq:(j + 1) * a.seq + 1] for j in range(i, min(n, i + 4))])).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = teacher.logits(teacher.hidden(x[:, :-1], 0)).float()
                tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), torch.from_numpy(mp[x[:, 1:].cpu().numpy()]).to(dev).reshape(-1), reduction="sum").item()
            res["teacher"] = tot / nb
        model.train()
        logf.write(json.dumps(dict(step=step, eval=res)) + "\n"); logf.flush(); print("eval", step, res, flush=True)

    evaluate(0, teacher_too=True)
    recent = []
    t0 = time.time(); tokens = 0
    for step in range(1, a.steps + 1):
        f = min(1, step / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g, bl in zip(opt.param_groups, base_lr):
            g["lr"] = bl * f
        x = batch()
        recent = (recent + [x.cpu()])[-16:]
        y = torch.from_numpy(mp[x[:, 1:].cpu().numpy()]).to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            th = teacher.hidden(x[:, :-1], 0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, aux = model.hidden(x[:, :-1])
            loss = chunked_loss(h, core.head, y, th, teacher.head, a.kd)
        tot = loss + a.plan_w * aux
        tot.backward()
        torch.nn.utils.clip_grad_norm_(trainable + mods, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if topt is not None:
            topt.step(); topt.zero_grad(set_to_none=True)
        tokens += x.numel()
        # sleep: replay recent batches, table-on model teaches table-off model (core/modules only)
        if a.sleep and model.table is not None and step % a.sleep_every == 0:
            sl = 0.0
            for _ in range(a.sleep_steps):
                xr = recent[np.random.randint(len(recent))].to(dev)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    model.use_table = True
                    ht, _ = model.hidden(xr[:, :-1])
                model.use_table = False
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hs, aux = model.hidden(xr[:, :-1])
                    yr = torch.full(xr[:, 1:].shape, -100, device=dev)
                    l2 = chunked_loss(hs, core.head, yr, ht, core.head, 1.0)
                l2.backward(); sl += l2.item()
                torch.nn.utils.clip_grad_norm_(trainable + mods, 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                if topt is not None:
                    topt.zero_grad(set_to_none=True)
            model.use_table = True
            logf.write(json.dumps(dict(step=step, sleep_kl=sl / a.sleep_steps)) + "\n")
        if step % 20 == 0:
            rec = dict(step=step, loss=round(loss.item(), 4), aux=round(float(aux), 4), tok_s=round(tokens / (time.time() - t0)),
                       mem=round(torch.cuda.max_memory_allocated() / 2**30, 1))
            logf.write(json.dumps(rec) + "\n"); logf.flush(); print(rec, flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            evaluate(step)
    sd = {k: v for k, v in model.state_dict().items() if any(s in k for s in ("table.", "plan.", ".a.weight")) or
          any(f"prelude.{i}.mlp" in k for i in range(N - a.train_layers, N))}
    torch.save(dict(model=sd, args=vars(a)), f"{a.out}/ckpt.pt")
    open(f"{a.out}/done", "w").write("ok")


if __name__ == "__main__":
    main()
