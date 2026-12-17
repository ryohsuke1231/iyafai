"""Latent Think on GSM8K (Coconut-style curriculum), measured by task accuracy.

Think = the last hidden state is fed back as the next input embedding (no tokens are emitted).
Curriculum: stage s replaces the first s written reasoning steps with s*c latent passes; the final stage has no
written reasoning at all (question -> latent passes -> answer). Baselines with the same data/steps:
  --mode nocot  : finetune to answer directly          (what our design must beat)
  --mode cot    : finetune with written reasoning       (ceiling; not allowed by our design at inference)
  --mode latent : curriculum above

    python -m iyafai.latent --base Qwen/Qwen3.5-0.8B-Base --mode latent --out runs/lat08
Data: GSM8K train (MIT). Eval: GSM8K test (first --eval-n), greedy, exact numeric match.
"""
import argparse, json, math, os, random, re, signal, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def steps_of(sol):
    body, ans = sol.split("####")
    st = [re.sub(r"<<.*?>>", "", l).strip() for l in body.strip().split("\n") if l.strip()]
    return st, ans.strip().replace(",", "")


class Lat:
    def __init__(self, a, dev):
        self.a, self.dev = a, dev
        self.tok = AutoTokenizer.from_pretrained(a.base)
        self.m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16).to(dev)
        self.m.gradient_checkpointing_enable()
        self.emb = self.m.get_input_embeddings()
        self.bot = self.enc("\n<think>")       # markers are plain text (no new vocabulary)
        self.eot = self.enc("</think>\n")

    def enc(self, s):
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def forward_latent(self, prefix_ids, n_lat, grad=True):
        """embeddings of prefix + n_lat latent vectors (each = last hidden of the previous pass)."""
        e = self.emb(torch.tensor([prefix_ids], device=self.dev))
        for _ in range(n_lat):
            out = self.m.model(inputs_embeds=e)
            h = out.last_hidden_state[:, -1:]
            e = torch.cat([e, h.to(e.dtype)], 1)
        return e

    def example(self, q, steps, ans, stage):
        a = self.a
        qi = self.enc(f"Question: {q}\nAnswer:")
        if a.mode == "nocot":
            n_lat, rest = 0, []
        elif a.mode == "cot":
            n_lat, rest = 0, steps
        else:
            k = min(stage, len(steps)) if stage < a.max_stage else len(steps)
            n_lat, rest = k * a.c, steps[k:]
        tail = (" " + " ".join(rest) if rest else "") + f" #### {ans}" + self.tok.eos_token
        return qi, n_lat, self.enc(tail)

    def loss(self, q, steps, ans, stage):
        qi, n_lat, ti = self.example(q, steps, ans, stage)
        pre = qi + (self.bot if n_lat else [])
        e = self.forward_latent(pre, n_lat)
        post = (self.eot if n_lat else []) + ti
        e = torch.cat([e, self.emb(torch.tensor([post], device=self.dev))], 1)
        logits = self.m(inputs_embeds=e).logits[0]
        tgt = torch.tensor(post, device=self.dev)
        start = e.shape[1] - len(post)
        lp = logits[start - 1:-1].float()
        mask = torch.ones(len(post), device=self.dev)
        if n_lat:
            mask[: len(self.eot)] = 0
        return (F.cross_entropy(lp, tgt, reduction="none") * mask).sum() / mask.sum()

    @torch.no_grad()
    def answer(self, q, stage, max_new=200):
        a = self.a
        qi = self.enc(f"Question: {q}\nAnswer:")
        n_lat = 0 if a.mode != "latent" else (a.max_stage_lat if stage >= a.max_stage else stage * a.c)
        pre = qi + (self.bot if n_lat else [])
        e = self.forward_latent(pre, n_lat)
        if n_lat:
            e = torch.cat([e, self.emb(torch.tensor([self.eot], device=self.dev))], 1)
        g = self.m.generate(inputs_embeds=e, attention_mask=torch.ones(e.shape[:2], dtype=torch.long, device=self.dev),
                            max_new_tokens=max_new, do_sample=False, eos_token_id=self.tok.eos_token_id,
                            pad_token_id=self.tok.eos_token_id)
        out = g[0].tolist()
        if self.tok.eos_token_id in out:
            out = out[: out.index(self.tok.eos_token_id)]
        txt = self.tok.decode(out)
        m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", txt)
        return (m.group(1).replace(",", "").rstrip(".") if m else None), txt, len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-0.8B-Base"); ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["latent", "nocot", "cot"], default="latent")
    ap.add_argument("--c", type=int, default=2, help="latent passes per replaced step")
    ap.add_argument("--max-stage", type=int, default=4, help="stage >= this: all steps latent")
    ap.add_argument("--epochs-per-stage", type=float, default=1.0); ap.add_argument("--epochs0", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--eval-n", type=int, default=300); ap.add_argument("--train-n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--cpu", action="store_true"); ap.add_argument("--data", default="artifacts/latent")
    a = ap.parse_args()
    a.max_stage_lat = a.max_stage * a.c + a.c        # latent passes in the final stage (fixed budget)
    random.seed(a.seed); torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    L = Lat(a, dev)
    tr = [(r["question"], *steps_of(r["answer"])) for r in json.load(open(f"{a.data}/gsm8k_train.json"))]
    if a.train_n:
        tr = tr[: a.train_n]
    te = [(r["question"], *steps_of(r["answer"])) for r in json.load(open(f"{a.data}/gsm8k_test.json"))][: a.eval_n]
    n_stages = (a.max_stage + 1) if a.mode == "latent" else 1
    sched = [(0, a.epochs0)] + [(s, a.epochs_per_stage) for s in range(1, n_stages)]
    if a.mode != "latent":
        sched = [(0, a.epochs0)] + [(0, a.epochs_per_stage)] * a.max_stage   # same number of examples
    log = open(f"{a.out}/log.jsonl", "a")
    L.emb.weight.requires_grad_(False)          # frozen (tied) vocab embedding: saves ~1.5GB of grads+Adam on 8GB GPUs
    params = [p for p in L.m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    total = sum(int(len(tr) * ep) for _, ep in sched) // a.accum
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    def evaluate(stage, tag):
        L.m.eval(); ok = 0; ntok = 0; t0 = time.time(); samples = []
        for q, st, ans in te:
            p, txt, n = L.answer(q, stage)
            try:
                ok += int(p is not None and abs(float(p) - float(ans)) < 1e-6)
            except ValueError:
                pass
            ntok += n
            if len(samples) < 3:
                samples.append(txt[:200])
        L.m.train()
        r = dict(tag=tag, stage=stage, acc=ok / len(te), mean_out_tokens=ntok / len(te), sec=round(time.time() - t0), samples=samples)
        log.write(json.dumps(r, ensure_ascii=False) + "\n"); log.flush(); print(r, flush=True)
        return r

    step = 0; t0 = time.time(); step0 = 0
    ck = f"{a.out}/stage.pt"
    done_stages = -1
    if os.path.exists(ck):                     # resume at a stage boundary (worker may be paused/killed)
        st = torch.load(ck, map_location="cpu", weights_only=False)
        L.m.load_state_dict(st["model"])
        try:
            opt.load_state_dict(st["opt"])
        except (ValueError, KeyError):
            print("optimizer state not compatible (param set changed); fresh optimizer", flush=True)
        step = st["step"]; step0 = step; done_stages = st["idx"]
        print("resumed after schedule item", done_stages, "step", step, flush=True)
    L.m.train()
    for idx, (stage, ep) in enumerate(sched):
        if idx <= done_stages:
            continue
        order = [tr[i % len(tr)] for i in random.sample(range(len(tr)), len(tr))] * math.ceil(ep)
        order = order[: int(len(tr) * ep)]
        run = 0.0
        for i, (q, st, ans) in enumerate(order):
            try:
                loss = L.loss(q, st, ans, stage if a.mode == "latent" else 0) / a.accum
                loss.backward(); run += loss.item()
            except RuntimeError as e:
                print("FAIL ex", i, "q_tokens", len(L.enc(q)), "steps", len(st), "maxmem_GB", round(torch.cuda.max_memory_allocated() / 2**30, 2),
                      "reserved_GB", round(torch.cuda.memory_reserved() / 2**30, 2), flush=True)
                raise
            if (i + 1) % a.accum == 0:
                step += 1
                lr = a.lr * min(1, step / 30) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, step / total))))
                for g in opt.param_groups:
                    g["lr"] = lr
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                if step % 20 == 0:
                    rec = dict(step=step, stage=stage, loss=round(run / 20, 4), ex_s=round((step - step0) * a.accum / (time.time() - t0), 2), mem=round(torch.cuda.max_memory_allocated() / 2**30, 2))
                    log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True); run = 0.0
            if stop["flag"]:
                print("SIGTERM: stopping", flush=True); raise SystemExit(143)
        if a.mode == "latent" and stage < n_stages - 1:
            evaluate(stage, f"end_stage{stage}")
        torch.save(dict(model=L.m.state_dict(), opt=opt.state_dict(), step=step, idx=idx), ck + ".tmp")
        os.replace(ck + ".tmp", ck)
    final_stage = n_stages - 1 if a.mode == "latent" else 0
    evaluate(final_stage, "final")
    if a.mode == "latent":       # Think scaling: more latent passes at test time than trained with
        for k in (0, a.max_stage_lat * 2):
            a.max_stage_lat, old = k, a.max_stage_lat
            evaluate(final_stage, f"final_lat{k}")
            a.max_stage_lat = old
    open(f"{a.out}/done", "w").write("ok")
    os.remove(ck)


if __name__ == "__main__":
    main()
