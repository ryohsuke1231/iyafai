"""iyafai main line: one model that keeps all modules on and keeps improving.

Core: converted Qwen3.5 (weights transplanted, full vocab), top --train-layers layers trained (fp32 master), rest frozen.
Modules (output zero-init -> start == base model):
  table  : hashed n-gram memory (SSD-able, v2 hippocampal table / v3 T1)          [large.HashTable]
  plan   : slow chunk-level GRU plan + apical gate on upper FFNs + predictive aux   [large.Plan, large.ApicalMLP]
  think  : latent Think. The final hidden state goes through W_think (init = scaled identity) and is fed back as the next
           input embedding; no tokens are emitted. Trained with a Coconut curriculum on math with written steps:
           stage s replaces the first s steps with s*c latent passes; the stage rises with training steps.
  sleep  : every --sleep-every steps, table-on model teaches table-off model on recent batches (consolidation).
Data: mix_v1_tok (16 HF sources, docs/DATA_SOURCES.md); optional KD from a teacher on LM batches.
Eval (task accuracy, every --eval-every): GSM8K / MGSM-ja direct answers after latent passes, JCommonsenseQA / MMLU
by choice-label logits. Ablations on the same weights: table off, plan off, 0 latent passes.

    python -m iyafai.main --base Qwen/Qwen3.5-4B-Base --data /data/mix_v1_tok --out runs/main
"""
import argparse, json, math, os, random, re, signal, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from iyafai.large import HashTable, Plan, ApicalMLP
from iyafai.retro import load_base

IM_S, IM_E, EOT = 248045, 248046, 248044


class Main(nn.Module):
    def __init__(self, tm, head_w, table_layer, plan_layer, rows, dp=512, chunk=64):
        super().__init__()
        self.embed, self.layers, self.norm, self.rotary = tm.embed_tokens, tm.layers, tm.norm, tm.rotary_emb
        self.head_w = head_w                                    # tied or untied lm head weight [V, d]
        d = self.embed.weight.shape[1]
        self.table = HashTable(d, rows=rows) if table_layer >= 0 else None
        self.table_layer = table_layer
        self.plan = Plan(d, dp, chunk) if plan_layer >= 0 else None
        self.plan_layer = plan_layer
        self.apical = []
        if self.plan is not None:
            for i in range(plan_layer + 1, len(self.layers)):
                self.layers[i].mlp = ApicalMLP(self.layers[i].mlp, d, dp)
                self.apical.append(self.layers[i].mlp)
        self.think = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.think.weight)
        self.think_gain = nn.Parameter(torch.ones(()))
        self.use_table = True; self.use_plan = True; self.ckpt = True

    def run(self, e, ids):
        """e: input embeddings [B,T,d]; ids: token ids for table addressing (latent slots carry a placeholder id)."""
        B, T, _ = e.shape
        pos = torch.arange(T, device=e.device).view(1, 1, -1).expand(3, B, -1)
        pe = self.rotary(e, pos)
        h = e; aux = e.new_zeros(())
        for m in self.apical:
            m.plan = None
        for i, l in enumerate(self.layers):
            if self.ckpt and self.training and torch.is_grad_enabled() and (h.requires_grad or any(p.requires_grad for p in l.parameters())):
                h = torch.utils.checkpoint.checkpoint(lambda x, l=l: l(x, position_embeddings=pe, attention_mask=None), h, use_reentrant=False)
            else:
                h = l(h, position_embeddings=pe, attention_mask=None)
            if i == self.table_layer and self.table is not None and self.use_table:
                h = self.table(h, ids)
            if i == self.plan_layer and self.plan is not None and self.use_plan:
                P, aux = self.plan(h)
                for m in self.apical:
                    m.plan = P
        return self.norm(h), aux

    def logits(self, h):
        return h @ self.head_w.to(h.dtype).t()

    def latent_vec(self, hlast):
        return (self.think(hlast.float()) * self.think_gain).to(hlast.dtype)


def chunked_ce(model, h, y, mask, th=None, teacher=None, kd=0.0, chunk=1024):
    """masked CE (+ KL to teacher) without materialising all logits at once."""
    h = h.reshape(-1, h.shape[-1]); y = y.reshape(-1); mask = mask.reshape(-1).float()
    if th is not None:
        th = th.reshape(-1, th.shape[-1])
    tot = h.new_zeros((), dtype=torch.float32); n = mask.sum().clamp(min=1)

    def part(hc, yc, mc, thc):
        lg = model.logits(hc).float()
        l = (F.cross_entropy(lg, yc, reduction="none") * mc).sum()
        if thc is not None and kd > 0:
            with torch.no_grad():
                tp = F.log_softmax(teacher.logits(thc).float(), -1)
            l = (1 - kd) * l + kd * (F.kl_div(F.log_softmax(lg, -1), tp, log_target=True, reduction="none").sum(-1) * mc).sum()
        return l
    for s in range(0, h.shape[0], chunk):
        sl = slice(s, s + chunk)
        if mask[sl].sum() == 0:
            continue
        tot = tot + torch.utils.checkpoint.checkpoint(part, h[sl], y[sl], mask[sl], th[sl] if th is not None else None, use_reentrant=False)
    return tot / n


class Mix:
    def __init__(self, d, weights):
        self.meta = json.load(open(f"{d}/meta.json"))
        self.src = {}
        for k in self.meta:
            if weights.get(k, 1.0) > 0:
                self.src[k] = (np.memmap(f"{d}/{k}.tok.u32", np.uint32, "r"), np.memmap(f"{d}/{k}.mask.u8", np.uint8, "r"))
        names = list(self.src)
        # sampling weight ~ (loss tokens)^0.5 * user weight  (flattens the big web corpora)
        w = np.array([max(1, self.meta[k]["loss_tokens"]) ** 0.5 * weights.get(k, 1.0) for k in names])
        self.names, self.p = names, w / w.sum()
        print("mix:", {k: round(float(p), 3) for k, p in zip(names, self.p)}, flush=True)

    def batch(self, B, T, dev):
        X, M = [], []
        for k in np.random.choice(self.names, size=B, p=self.p):
            t, m = self.src[k]
            s = np.random.randint(0, len(t) - T - 2)
            X.append(t[s:s + T + 1].astype(np.int64)); M.append(m[s + 1:s + T + 1].astype(np.int64))
        return torch.from_numpy(np.stack(X)).to(dev), torch.from_numpy(np.stack(M)).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B-Base"); ap.add_argument("--teacher", default="")
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--evaldata", default="artifacts/taskeval/data")
    ap.add_argument("--tok", default="artifacts/c1/data/tokenizer.json")
    ap.add_argument("--train-layers", type=int, default=12)
    ap.add_argument("--table-layer", type=int, default=3); ap.add_argument("--rows", type=int, default=1 << 19)
    ap.add_argument("--plan-layer", type=int, default=-2, help="-2 = middle layer; -1 = off")
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lat-frac", type=float, default=0.3, help="fraction of steps that are latent-Think batches")
    ap.add_argument("--lat-batch", type=int, default=8); ap.add_argument("--c", type=int, default=2); ap.add_argument("--max-stage", type=int, default=4)
    ap.add_argument("--stage-frac", type=float, default=0.6, help="curriculum reaches the final stage at this fraction of training")
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--mod-lr", type=float, default=3e-4); ap.add_argument("--table-lr", type=float, default=1e-3)
    ap.add_argument("--kd", type=float, default=0.5); ap.add_argument("--plan-w", type=float, default=0.1)
    ap.add_argument("--sleep-every", type=int, default=250); ap.add_argument("--sleep-steps", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=500); ap.add_argument("--eval-n", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=500); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", default="", help="per-source weights, e.g. fineweb_edu=0.5,openthoughts=0.5")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    tok = Tokenizer.from_file(a.tok)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids

    hf, tm = load_base(a.base, "cpu", dtype=torch.bfloat16)
    N = len(tm.layers)
    plan_layer = N // 2 - 1 if a.plan_layer == -2 else a.plan_layer
    head_w = hf.get_output_embeddings().weight
    for p in hf.parameters():
        p.requires_grad_(False)
    model = Main(tm, head_w, a.table_layer, plan_layer, a.rows)
    core_tr = []
    for l in tm.layers[N - a.train_layers:]:
        l.float()
        for p in l.parameters():
            p.requires_grad_(True); core_tr.append(p)
    model.to(dev)
    del hf
    mods = [p for n, p in model.named_parameters() if p.requires_grad and not any(p is q for q in core_tr) and not n.startswith("table.emb")]
    for p in mods:
        p.data = p.data.float()
    print("core trainable %.0fM, modules %.1fM, layers %d, plan@%d" % (sum(p.numel() for p in core_tr) / 1e6, sum(p.numel() for p in mods) / 1e6, N, plan_layer), flush=True)
    # scale W_think so fed-back vectors have the embedding's RMS
    with torch.no_grad():
        x = torch.tensor([enc("Question: What is 2+3?\nAnswer:")], device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _ = model.run(model.embed(x), x)
        model.think_gain.fill_(float(model.embed.weight.float().pow(2).mean().sqrt() / h.float().pow(2).mean().sqrt()))
    teacher = None
    if a.teacher:
        thf, ttm = load_base(a.teacher, dev)
        teacher = Main(ttm, thf.get_output_embeddings().weight, -1, -1, 1).to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit([dict(params=core_tr, lr=a.lr), dict(params=mods, lr=a.mod_lr)], betas=(0.9, 0.95), weight_decay=0.0)
    base_lr = [g["lr"] for g in opt.param_groups]
    topt = torch.optim.SparseAdam(list(model.table.emb.parameters()), lr=a.table_lr) if model.table is not None else None
    weights = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.weights.split(",") if kv}
    mix = Mix(a.data, weights)
    math_rows = [json.loads(l) for l in open(f"{a.data}/math_steps.jsonl")]
    print("math rows", len(math_rows), flush=True)
    log = open(f"{a.out}/log.jsonl", "a")
    PH = enc(" ")[0]                                  # placeholder id for latent slots (table addressing only)
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    def stage_at(step):
        return min(a.max_stage, int(a.max_stage * step / max(1, a.stage_frac * a.steps)) + 0)

    def n_lat_final():
        return a.max_stage * a.c + a.c

    def latent_prefix(q_ids, n_lat):
        """embeddings for prompt + n_lat latent vectors; returns (emb, ids)."""
        ids = torch.tensor([q_ids], device=dev)
        e = model.embed(ids)
        for _ in range(n_lat):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, _ = model.run(e, ids)
            v = model.latent_vec(h[:, -1:])
            e = torch.cat([e, v.to(e.dtype)], 1)
            ids = torch.cat([ids, torch.full((1, 1), PH, device=dev)], 1)
        return e, ids

    def prompt_ids(q):
        return enc(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n")

    def latent_loss(row, stage):
        st = row["steps"]
        k = min(stage, len(st)) if stage < a.max_stage else len(st)
        n_lat = k * a.c if stage < a.max_stage else n_lat_final()
        rest = st[k:]
        tail = enc(("\n".join(rest) + "\n" if rest else "") + f"Answer: {row['answer']}<|im_end|>\n")
        e, ids = latent_prefix(prompt_ids(row["q"]), n_lat)
        t = torch.tensor([tail], device=dev)
        e = torch.cat([e, model.embed(t)], 1); ids = torch.cat([ids, t], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _ = model.run(e, ids)
            L = len(tail)
            return chunked_ce(model, h[:, -L - 1:-1], t, torch.ones_like(t))

    # ---------------- evaluation (task accuracy) ----------------
    ev = {k: json.load(open(f"{a.evaldata}/{k}.json"))[: a.eval_n] for k in ("gsm8k", "mgsm_ja", "jcsqa", "mmlu")}

    @torch.no_grad()
    def gen_answer(q, n_lat, max_new=12):
        e, ids = latent_prefix(prompt_ids(q), n_lat)
        pre = torch.tensor([enc("Answer:")], device=dev)
        e = torch.cat([e, model.embed(pre)], 1); ids = torch.cat([ids, pre], 1)
        out = []
        for _ in range(max_new):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, _ = model.run(e, ids)
                nx = int(model.logits(h[:, -1]).argmax())
            if nx in (IM_E, EOT) or "\n" in tok.decode([nx]):
                break
            out.append(nx)
            t = torch.tensor([[nx]], device=dev)
            e = torch.cat([e, model.embed(t)], 1); ids = torch.cat([ids, t], 1)
        s = tok.decode(out).replace(",", "")
        m = re.findall(r"-?\d+(?:\.\d+)?", s)
        return m[0] if m else None

    @torch.no_grad()
    def choice(prompt, labels, n_lat):
        e, ids = latent_prefix(prompt_ids(prompt), n_lat)
        pre = torch.tensor([enc("Answer:")], device=dev)
        e = torch.cat([e, model.embed(pre)], 1); ids = torch.cat([ids, pre], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _ = model.run(e, ids)
            lg = model.logits(h[:, -1]).float()[0]
        cand = [enc(" " + l)[0] for l in labels]
        return int(torch.stack([lg[c] for c in cand]).argmax())

    def num_ok(p, ans):
        try:
            return p is not None and abs(float(p) - float(ans)) < 1e-6
        except ValueError:
            return False

    def evaluate(step, ablations=True):
        model.eval(); res = {}
        configs = [("full", True, True, None)]
        if ablations:
            configs += [("no_table", False, True, None), ("no_plan", True, False, None), ("lat0", True, True, 0)]
        for name, ut, up, nl in configs:
            model.use_table, model.use_plan = ut, up
            n_lat = n_lat_final() if nl is None else nl
            r = {}
            r["gsm8k"] = np.mean([num_ok(gen_answer(x["q"] + "\nAnswer with only the final number.", n_lat), x["a"]) for x in ev["gsm8k"]])
            r["mgsm_ja"] = np.mean([num_ok(gen_answer(x["q"] + "\n最終的な答えの数字だけを答えてください。", n_lat), x["a"]) for x in ev["mgsm_ja"]])
            r["jcsqa"] = np.mean([choice(f"質問: {x['q']}\n選択肢:\n" + "\n".join(f"{i}. {c}" for i, c in enumerate(x["choices"])) + "\n番号で答えてください。",
                                         [str(i) for i in range(5)], n_lat) == x["a"] for x in ev["jcsqa"]])
            r["mmlu"] = np.mean([choice(x["q"] + "\n" + "\n".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(x["choices"])) + "\nAnswer with the letter.",
                                        list("ABCD"), n_lat) == x["a"] for x in ev["mmlu"]])
            res[name] = {k: round(float(v), 3) for k, v in r.items()}
            if not ablations:
                break
        model.use_table = model.use_plan = True
        model.train()
        rec = dict(step=step, stage=stage_at(step), eval=res)
        log.write(json.dumps(rec) + "\n"); log.flush(); print("EVAL", rec, flush=True)

    # ---------------- resume ----------------
    step = 0
    ck = f"{a.out}/ckpt.pt"
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    if os.path.exists(ck):
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=False); opt.load_state_dict(st["opt"])
        if topt is not None and "topt" in st:
            topt.load_state_dict(st["topt"])
        step = st["step"]; print("resumed at", step, flush=True)
    else:
        evaluate(0)

    def save():
        sd = {n: p.detach().cpu() for n, p in model.named_parameters() if n in trainable_names}
        torch.save(dict(model=sd, opt=opt.state_dict(), topt=topt.state_dict() if topt else None, step=step, args=vars(a)), ck + ".tmp")
        os.replace(ck + ".tmp", ck)

    all_tr = core_tr + mods
    recent = []
    t0 = time.time(); ntok = 0; s0 = step
    model.train()
    while step < a.steps:
        step += 1
        f = min(1, step / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g, bl in zip(opt.param_groups, base_lr):
            g["lr"] = bl * f
        rec = dict(step=step)
        if random.random() < a.lat_frac:
            stage = stage_at(step); tot = 0.0
            for row in random.sample(math_rows, a.lat_batch):
                l = latent_loss(row, stage) / a.lat_batch
                l.backward(); tot += l.item()
            rec.update(kind="lat", stage=stage, loss=round(tot, 4))
        else:
            x, m = mix.batch(a.batch, a.seq, dev)
            recent = (recent + [(x.cpu(), m.cpu())])[-16:]
            th = None
            if teacher is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    th, _ = teacher.run(teacher.embed(x[:, :-1]), x[:, :-1])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, aux = model.run(model.embed(x[:, :-1]), x[:, :-1])
                loss = chunked_ce(model, h, x[:, 1:], m, th, teacher, a.kd)
            (loss + a.plan_w * aux).backward()
            ntok += x.numel()
            rec.update(kind="lm", loss=round(loss.item(), 4), aux=round(float(aux), 4))
        torch.nn.utils.clip_grad_norm_(all_tr, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if topt is not None:
            topt.step(); topt.zero_grad(set_to_none=True)
        # sleep: consolidate table knowledge into the cortex (table-on teaches table-off)
        if model.table is not None and a.sleep_every and step % a.sleep_every == 0 and recent:
            sl = 0.0
            for _ in range(a.sleep_steps):
                xr, mr = random.choice(recent); xr, mr = xr.to(dev), mr.to(dev)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    ht, _ = model.run(model.embed(xr[:, :-1]), xr[:, :-1])
                model.use_table = False
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hs, _ = model.run(model.embed(xr[:, :-1]), xr[:, :-1])
                    l2 = chunked_ce(model, hs, xr[:, 1:], mr, ht, model, 1.0)
                model.use_table = True
                l2.backward(); sl += l2.item()
                torch.nn.utils.clip_grad_norm_(all_tr, 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                if topt is not None:
                    topt.zero_grad(set_to_none=True)
            rec["sleep_kl"] = round(sl / a.sleep_steps, 4)
        if step % 10 == 0 or "sleep_kl" in rec:
            rec.update(tok_s=round(ntok / (time.time() - t0)), mem=round(torch.cuda.max_memory_allocated() / 2**30, 1))
            log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
        if step % a.save_every == 0 or stop["flag"]:
            save()
            if stop["flag"]:
                print("SIGTERM: saved, exiting", flush=True); raise SystemExit(143)
        if step % a.eval_every == 0 or step == a.steps:
            evaluate(step)
    save()
    open(f"{a.out}/done", "w").write("ok")


if __name__ == "__main__":
    main()
