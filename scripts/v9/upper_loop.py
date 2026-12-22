"""v9 Phase A prototype: pretrained Qwen3.5 (dense) with a frozen lower stack and a *looped upper stack*.

  h_k   = lower(x)                      (layers [0,k), frozen, run once, no grad)
  h^1   = U(h_k)                        (layers [k,L) + LoRA; first pass == base model exactly)
  h^t+1 = h^t + a_t * (U(h^t + e_t) - h^t)   a_t zero-init per-dim gate, e_t iteration embedding (t>=1)
  readout every iteration (anytime): logits_t = head(norm(h^t)); Ouro exit gate lam_t = sigmoid(w . h^t)
  loss  = sum_t p(t) CE_t - beta H(p)  [+ trace CE: iteration t predicts the value after m*t steps]
        + kd_w * KL(student_final || base)  on general text (base = LoRA disabled, r=1)

Task 'chain': natural-language multi-step arithmetic (EN/JA), answer = final value mod 100, no CoT allowed.
Train L in [1, lmax]; evaluate accuracy by L and r (does more latent iteration extrapolate to longer chains?).

  ~/venvs/v9/bin/python scripts/v9/upper_loop.py --model ~/hf/Qwen3.5-0.8B --k 18 --steps 50 --batch 4 --device cpu --check
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- data

OPS_EN = [("add", "Add {n} to x.", lambda v, n: v + n), ("sub", "Subtract {n} from x.", lambda v, n: v - n),
          ("mul", "Multiply x by {n}.", lambda v, n: v * n)]
OPS_JA = [("add", "xに{n}を足す。", lambda v, n: v + n), ("sub", "xから{n}を引く。", lambda v, n: v - n),
          ("mul", "xを{n}倍する。", lambda v, n: v * n)]


MOD = 10


def make_chain(L, rnd, lang=None):
    lang = lang or rnd.choice(["en", "ja"])
    ops = OPS_EN if lang == "en" else OPS_JA
    v = rnd.randint(0, MOD - 1)
    lines = [f"x = {v}." if lang == "en" else f"x = {v} とする。"]
    trace = [v]
    for _ in range(L):
        name, tmpl, f = rnd.choice(ops)
        n = rnd.randint(2, 9) if name == "mul" else rnd.randint(1, 20)
        v = f(v, n) % MOD
        lines.append(tmpl.format(n=n)); trace.append(v)
    q = (" ".join(lines) + f" Work modulo {MOD}. What is x? Answer with only the number." if lang == "en"
         else "".join(lines) + f"{MOD}で割った余りで計算する。xはいくつ？数字だけで答えて。")
    return q, trace


class ChainData:
    def __init__(self, tok, device):
        self.tok = tok; self.device = device
        # numbers 0..99 must be single tokens for clean anytime/trace readout
        self.num_ids = [tok.encode(str(i), add_special_tokens=False) for i in range(MOD)]
        self.single = all(len(x) == 1 for x in self.num_ids)

    def prompt_ids(self, q):
        msgs = [{"role": "user", "content": q}]
        s = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.tok.encode(s, add_special_tokens=False)

    def batch(self, B, lmin, lmax, rnd, L=None, lang=None):
        items = []
        for _ in range(B):
            l = L if L is not None else rnd.randint(lmin, lmax)
            q, tr = make_chain(l, rnd, lang)
            ids = self.prompt_ids(q)
            items.append((ids, tr))
        T = max(len(i) for i, _ in items)
        pad = self.tok.pad_token_id or 0
        x = torch.full((B, T), pad, dtype=torch.long)
        for b, (ids, _) in enumerate(items):
            x[b, T - len(ids):] = torch.tensor(ids)  # left pad: answer position is always last
        return x.to(self.device), [tr for _, tr in items]


# ---------------------------------------------------------------- model

class LoopUpper(nn.Module):
    def __init__(self, lm, k, rmax, inject=0):
        super().__init__()
        self.inject = inject
        self.lm = lm
        tm = lm.model
        self.tm = tm; self.k = k
        self.lower = list(tm.layers[:k]); self.upper = list(tm.layers[k:])
        d = lm.config.hidden_size
        self.it_emb = nn.Parameter(torch.zeros(rmax + 1, d))
        self.gate = nn.Parameter(torch.zeros(rmax + 1, d))      # a_t, t>=1 used
        self.exit = nn.Linear(d, 1)
        nn.init.zeros_(self.exit.weight); nn.init.constant_(self.exit.bias, -1.0)
        if inject:   # input injection: x_t = h_k + B(A(rmsnorm(h^t))) + e_t ; h^{t+1} = U(x_t)  (B zero-init -> r=any == base at init)
            self.inj_a = nn.Linear(d, inject, bias=False); self.inj_b = nn.Linear(inject, d, bias=False)
            nn.init.normal_(self.inj_a.weight, std=d ** -0.5); nn.init.zeros_(self.inj_b.weight)
            self.inj_scale = nn.Parameter(torch.ones(1))

    def _ctx(self, x):
        tm = self.tm
        B, T = x.shape
        emb = tm.embed_tokens(x)
        pos = torch.arange(T, device=x.device).view(1, 1, -1).expand(4, B, -1)
        tpos, pos3 = pos[0], pos[1:]
        from transformers.masking_utils import create_causal_mask
        mk = dict(config=tm.config, inputs_embeds=emb, attention_mask=None, past_key_values=None, position_ids=tpos)
        try:
            causal = create_causal_mask(**mk)
        except TypeError:
            mk.pop("past_key_values"); mk["cache"] = None; causal = create_causal_mask(**mk)
        pe = tm.rotary_emb(emb, pos3)
        return emb, dict(pe=pe, causal=causal, tpos=tpos)

    def _run(self, layers, h, c):
        for l in layers:
            mask = c["causal"] if getattr(l, "layer_type", getattr(l, "block_type", "")) == "full_attention" else None
            if torch.is_grad_enabled() and self.training:
                out = torch.utils.checkpoint.checkpoint(
                    lambda x, l=l, mask=mask: l(x, position_embeddings=c["pe"], attention_mask=mask, position_ids=c["tpos"]),
                    h, use_reentrant=False)
            else:
                out = l(h, position_embeddings=c["pe"], attention_mask=mask, position_ids=c["tpos"])
            h = out[0] if isinstance(out, tuple) else out
        return h

    def lower_states(self, x):
        with torch.no_grad():
            emb, c = self._ctx(x)
            hk = self._run(self.lower, emb, c)
        return hk, c

    def iterate(self, hk, c, r):
        """returns list of hidden states h^1..h^r (all positions)"""
        hs = []
        h = self._run(self.upper, hk, c)
        hs.append(h)
        for t in range(1, r):
            if self.inject:
                z = h.float(); z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-6)
                fb = self.inj_b(self.inj_a(z.to(self.inj_a.weight.dtype))) * self.inj_scale
                h = self._run(self.upper, hk + fb.to(hk.dtype) + self.it_emb[t].to(hk.dtype), c)
            else:
                u = self._run(self.upper, h + self.it_emb[t].to(h.dtype), c)
                h = h + self.gate[t].to(h.dtype) * (u - h)
            hs.append(h)
        return hs

    def head(self, h):
        return self.lm.lm_head(self.tm.norm(h))


# ---------------------------------------------------------------- train / eval

def answer_logits(model, hs, num_ids):
    """logits over the MOD number tokens at the last position, per iteration -> [r, B, 100]"""
    W = model.lm.lm_head.weight[num_ids]  # [100, d]
    out = []
    for h in hs:
        z = model.tm.norm(h[:, -1])
        out.append((z.to(W.dtype) @ W.t()).float())
    return torch.stack(out)


def evaluate(model, data, rs, Ls, n, seed=123):
    model.eval(); res = {}
    rnd = random.Random(seed)
    num_ids = torch.tensor([i[0] for i in data.num_ids], device=data.device)
    with torch.no_grad():
        for L in Ls:
            lgs, lams, ys = [], [], []
            for _ in range(0, n, 16):
                x, trs = data.batch(16, 0, 0, rnd, L=L)
                ys.append(torch.tensor([t[-1] for t in trs], device=x.device))
                hk, c = model.lower_states(x)
                hs = model.iterate(hk, c, max(rs))
                lgs.append(answer_logits(model, hs, num_ids))
                lams.append(torch.sigmoid(torch.stack([model.exit(h[:, -1].float()).squeeze(-1) for h in hs])))
                del hs
            lg = torch.cat(lgs, 1); lam = torch.cat(lams, 1); y = torch.cat(ys); n = len(y)
            for r in rs:
                res[f"L{L}_r{r}"] = float((lg[r - 1].argmax(-1) == y).float().mean())
            # halting: first t with lam_t > .5
            halt = []
            for b in range(n):
                t = next((i for i in range(lam.shape[0]) if lam[i, b] > .5), lam.shape[0] - 1)
                halt.append(t + 1)
            res[f"L{L}_halt"] = sum(halt) / n
    model.train()
    return res


def _softstart(device):
    """PSU rule on the sub machine: ramp the GPU load from idle (shiki.softstart, needs PYTHONPATH=src)"""
    try:
        from iyafai.softstart import ramp
    except ImportError:
        return
    ramp(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", type=int, required=True, help="first looped layer")
    ap.add_argument("--rmax", type=int, default=8)
    ap.add_argument("--train-rs", default="1,2,3,4")
    ap.add_argument("--lmin", type=int, default=1); ap.add_argument("--lmax", type=int, default=8)
    ap.add_argument("--eval-ls", default="1,2,4,6,8,12,16")
    ap.add_argument("--eval-rs", default="1,2,3,4,6,8")
    ap.add_argument("--eval-n", type=int, default=64)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--no-loop", action="store_true", help="control: same LoRA, r=1 only")
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--trace-m", type=int, default=0, help="trace supervision: iteration t predicts value after m*t steps (0=off)")
    ap.add_argument("--trace-w", type=float, default=0.5)
    ap.add_argument("--kd-w", type=float, default=0.0, help="self-KD on chat text vs base (LoRA off)")
    ap.add_argument("--load4bit", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--check", action="store_true", help="verify r=1 == base model logits, then exit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gate-lr", type=float, default=1e-2, help="lr for loop gates / iteration emb / exit head")
    ap.add_argument("--curriculum", action="store_true", help="grow lmax from lmin when running train acc > .8")
    ap.add_argument("--r-follow", type=int, default=0, help="if >0: r = min(rmax, ceil(L/m)+U[0,r_follow-1]) with m=trace-m")
    ap.add_argument("--mod", type=int, default=10)
    ap.add_argument("--inject", type=int, default=0, help=">0: input-injection loop with rank-N zero-init feedback (v3)")
    a = ap.parse_args()
    _softstart(a.device)
    global MOD
    MOD = a.mod
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(a.model)
    kw = dict(dtype=torch.bfloat16 if a.device != "cpu" else torch.float32)
    if a.load4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                                       bnb_4bit_quant_type="nf4")
        kw["device_map"] = a.device
    lm = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    if not a.load4bit:
        lm.to(a.device)
    if hasattr(lm.model, "language_model"):   # multimodal wrapper
        class _W: pass
        inner = lm.model.language_model; lm_head = lm.lm_head
        w = nn.Module(); w.model = inner; w.lm_head = lm_head; w.config = inner.config
        lm = w
    for p in lm.parameters():
        p.requires_grad_(False)
    data = ChainData(tok, a.device)
    print(f"layers {len(lm.model.layers)} d {lm.config.hidden_size} single-token numbers {data.single}", flush=True)
    model = LoopUpper(lm, a.k, a.rmax, a.inject).to(a.device)

    if a.check:
        rnd = random.Random(0)
        x, _ = data.batch(2, 3, 3, rnd)
        with torch.no_grad():
            ref = lm.lm_head(lm.model(input_ids=x).last_hidden_state)
            hk, c = model.lower_states(x)
            lg = model.head(model.iterate(hk, c, 2)[0])
            lg2 = model.head(model.iterate(hk, c, 2)[1])
        print("r=1 vs base max diff", float((lg - ref).abs().max()), "| r=2 (zero gate) vs r=1", float((lg2 - lg).abs().max()))
        return

    # LoRA on upper layers (shared across iterations)
    from peft import LoraConfig, inject_adapter_in_model
    names = []
    for i in range(a.k, len(lm.model.layers)):
        for n_, m in lm.model.layers[i].named_modules():
            if isinstance(m, nn.Linear) or m.__class__.__name__.startswith("Linear"):
                if any(s in n_ for s in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                                         "in_proj_qkvz", "in_proj_ba", "out_proj", "in_proj_qkv", "in_proj_z"]):
                    names.append(f"layers.{i}.{n_}")
    cfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, target_modules=names, lora_dropout=0.0)
    inject_adapter_in_model(cfg, lm.model)
    if not a.load4bit:
        lm.model.to(a.device)
    else:
        for n_, p in lm.model.named_parameters():
            if "lora_" in n_:
                p.data = p.data.to(a.device, torch.float32)
    params = [p for n_, p in lm.model.named_parameters() if "lora_" in n_]
    for p in params:
        p.requires_grad_(True)
    gparams = [model.it_emb, model.gate] + list(model.exit.parameters())
    if a.inject:
        gparams += [model.inj_scale]
        params += [model.inj_a.weight, model.inj_b.weight]
    print(f"trainable {sum(p.numel() for p in params + gparams)/1e6:.2f}M  LoRA modules {len(names)}", flush=True)
    opt = torch.optim.AdamW([{"params": params, "lr": a.lr}, {"params": gparams, "lr": a.gate_lr}], weight_decay=0.0)
    params = params + gparams
    cur_lmax = a.lmin if a.curriculum else a.lmax
    run_acc = []
    num_ids = torch.tensor([i[0] for i in data.num_ids], device=a.device)
    rs_train = [1] if a.no_loop else [int(s) for s in a.train_rs.split(",")]
    eval_rs = [1] if a.no_loop else [int(s) for s in a.eval_rs.split(",")]
    eval_ls = [int(s) for s in a.eval_ls.split(",")]
    rnd = random.Random(a.seed)
    log = []
    t0 = time.time()
    res = evaluate(model, data, eval_rs, eval_ls, a.eval_n)
    print("step 0", json.dumps(res), flush=True); log.append({"step": 0, **res})
    for step in range(1, a.steps + 1):
        x, trs = data.batch(a.batch, a.lmin, cur_lmax, rnd)
        if a.r_follow and not a.no_loop:
            Lb = max(len(t) - 1 for t in trs)
            r = min(a.rmax, -(-Lb // max(1, a.trace_m)) + rnd.randint(0, a.r_follow - 1))
        else:
            r = rnd.choice(rs_train)
        y = torch.tensor([t[-1] for t in trs], device=a.device)
        hk, c = model.lower_states(x)
        hs = model.iterate(hk, c, r)
        lg = answer_logits(model, hs, num_ids)                               # [r,B,MOD]
        ce = torch.stack([F.cross_entropy(lg[t], y, reduction="none") for t in range(r)])  # [r,B]
        if r > 1:
            lam = torch.sigmoid(torch.stack([model.exit(h[:, -1].float()).squeeze(-1) for h in hs]))  # [r,B]
            S = torch.cumprod(1 - lam, 0)
            p = torch.cat([lam[:1], lam[1:] * S[:-1]], 0)
            p = torch.cat([p[:-1], (1 - p[:-1].sum(0, keepdim=True))], 0).clamp_min(1e-6)
            H = -(p * p.log()).sum(0)
            loss = (p * ce).sum(0).mean() - a.beta * H.mean()
        else:
            loss = ce[0].mean()
        if a.trace_m and r > 1:
            tl = []
            for t in range(r):
                yt = torch.tensor([tr[min(len(tr) - 1, a.trace_m * (t + 1))] for tr in trs], device=a.device)
                tl.append(F.cross_entropy(lg[t], yt))
            loss = loss + a.trace_w * torch.stack(tl).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        run_acc.append(float((lg[-1].argmax(-1) == y).float().mean())); run_acc = run_acc[-50:]
        if a.curriculum and len(run_acc) == 50 and sum(run_acc) / 50 > .8 and cur_lmax < a.lmax:
            cur_lmax += 1; run_acc = []; print(f"step {step} curriculum lmax -> {cur_lmax}", flush=True)
        if step % 25 == 0:
            acc = float((lg[-1].argmax(-1) == y).float().mean())
            print(f"step {step} r {r} loss {loss.item():.3f} acc_last {acc:.2f} gate {(model.inj_b.weight.abs().mean().item() if a.inject else model.gate[1:].abs().mean().item()):.4f} "
                  f"{(time.time()-t0)/step:.2f}s/step", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            res = evaluate(model, data, eval_rs, eval_ls, a.eval_n)
            print(f"step {step}", json.dumps(res), flush=True); log.append({"step": step, **res})
            if a.out:
                os.makedirs(a.out, exist_ok=True)
                json.dump({"args": vars(a), "log": log}, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    if a.out:
        torch.save({"lora": {n_: p.detach().cpu() for n_, p in lm.model.named_parameters() if "lora_" in n_},
                    "it_emb": model.it_emb.detach().cpu(), "gate": model.gate.detach().cpu(),
                    "exit": model.exit.state_dict(), "args": vars(a)}, os.path.join(a.out, "ckpt.pt"))


if __name__ == "__main__":
    main()
