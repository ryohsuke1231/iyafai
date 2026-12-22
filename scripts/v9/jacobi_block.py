"""X-JACOBI: block-parallel refinement decoding on a pretrained causal LM (Qwen3.5) + consistency training.

Decoding (lossless Jacobi): put B guess tokens after the prefix, run one parallel pass, replace every guess by the
argmax at its position, repeat. The converged prefix (+1 exact token) is accepted each pass; the result equals
greedy AR decoding. Speed = accepted tokens per pass (each pass = one weight read on a bandwidth-bound CPU).
Lossy variant: also accept unconverged tokens whose probability > tau (diffusion-like), reported as agreement with greedy.

Consistency training (LoRA): block inputs are corrupted (mask token or the model's own previous-pass guesses),
targets are the true next tokens -> the model learns to predict correct tokens from wrong partial guesses.

  python scripts/v9/jacobi_block.py --model ~/hf/Qwen3.5-0.8B --data ~/data/v7t_qwen --steps 0      # baseline only
  python scripts/v9/jacobi_block.py --model ~/hf/Qwen3.5-0.8B --data ~/data/v7t_qwen --steps 2000 --out ~/runs/v9/xjac
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_lm(path, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    lm = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(device)
    return tok, lm


def logits_of(lm, x):
    return lm(input_ids=x, use_cache=False).logits


@torch.no_grad()
def jacobi_decode(lm, prefix, n_new, B, mask_id, tau=None, max_pass=10_000):
    """prefix: 1D LongTensor. Returns (tokens, passes). tau=None -> lossless."""
    dev = prefix.device
    out = prefix.clone()
    passes = 0
    while out.numel() - prefix.numel() < n_new and passes < max_pass:
        block = torch.full((B,), mask_id, dtype=torch.long, device=dev)
        P = out.numel()
        while True:
            x = torch.cat([out, block])[None]
            lg = logits_of(lm, x)[0, P - 1: P - 1 + B].float()   # prediction for block positions 0..B-1
            passes += 1
            pred = lg.argmax(-1)
            # converged prefix: positions where the input guess equals the prediction (pos 0 is always exact)
            k = 1
            while k < B and block[k - 1] == pred[k - 1] and block[k] == pred[k]:
                k += 1
            # lossless accept: pred[0..j] where block[0..j-1]==pred[0..j-1]
            acc = 1
            while acc < B and torch.equal(block[:acc], pred[:acc]):
                acc += 1
            if tau is not None:
                pr = lg.softmax(-1).max(-1).values
                while acc < B and pr[acc] > tau:
                    acc += 1
            if acc >= B or acc > 1 or passes > max_pass:
                out = torch.cat([out, pred[:acc]])
                break
            block = pred   # refine
        if out.numel() - prefix.numel() >= n_new:
            break
    return out[prefix.numel(): prefix.numel() + n_new], passes


@torch.no_grad()
def greedy(lm, prefix, n_new):
    out = prefix.clone()
    for _ in range(n_new):
        lg = logits_of(lm, out[None])[0, -1]
        out = torch.cat([out, lg.argmax()[None]])
    return out[prefix.numel():]


@torch.no_grad()
def jacobi_decode2(lm, prefix, n_new, B, mask_id, tau=None):
    """Standard Jacobi with a sliding block: keep the unaccepted tail as the next initial guess."""
    dev = prefix.device
    out = prefix.clone(); passes = 0
    block = torch.full((B,), mask_id, dtype=torch.long, device=dev)
    while out.numel() - prefix.numel() < n_new:
        P = out.numel()
        lg = logits_of(lm, torch.cat([out, block])[None])[0, P - 1: P - 1 + B].float()
        passes += 1
        pred = lg.argmax(-1)
        acc = 1
        while acc < B and torch.equal(block[:acc], pred[:acc]):
            acc += 1
        if tau is not None:
            pr = lg.softmax(-1).max(-1).values
            while acc < B and pr[acc] > tau:
                acc += 1
        out = torch.cat([out, pred[:acc]])
        block = torch.cat([pred[acc:], torch.full((acc,), mask_id, dtype=torch.long, device=dev)])
    return out[prefix.numel(): prefix.numel() + n_new], passes


def evaluate(lm, va, a, mask_id, n_seq, rnd, taus=(None, 0.9, 0.7)):
    lm.eval(); res = {}
    with torch.no_grad():
        ces = []
        for i in range(8):
            s0 = 1000 + i * 4096
            x = torch.from_numpy(va[s0: s0 + 513].astype(np.int64)).to(a.device)[None]
            ces.append(float(F.cross_entropy(logits_of(lm, x[:, :-1])[0].float(), x[0, 1:])))
        res["val_ce"] = round(sum(ces) / len(ces), 4)
    starts = [rnd.randrange(0, len(va) - 600) for _ in range(n_seq)]
    refs = []
    for s in starts:
        pre = torch.from_numpy(va[s: s + a.prefix].astype(np.int64)).to(a.device)
        refs.append((pre, greedy(lm, pre, a.n_new)))
    for tau in taus:
        tot_p = 0; agree = 0; tot = 0
        for pre, ref in refs:
            toks, p = jacobi_decode2(lm, pre, a.n_new, a.block, mask_id, tau)
            tot_p += p; agree += int((toks == ref).sum()); tot += ref.numel()
        key = "lossless" if tau is None else f"tau{tau}"
        res[f"{key}_tok_per_pass"] = round(tot / tot_p, 3)
        res[f"{key}_agree"] = round(agree / tot, 3)
    lm.train()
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
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=""); ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=384); ap.add_argument("--block", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--prefix", type=int, default=128); ap.add_argument("--n-new", type=int, default=64)
    ap.add_argument("--eval-n", type=int, default=24); ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--self-frac", type=float, default=0.5, help="fraction of steps using the model's own guesses")
    ap.add_argument("--ar-w", type=float, default=1.0, help="weight of normal AR loss on the prefix")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    _softstart(a.device)
    torch.manual_seed(a.seed); rnd = random.Random(a.seed)
    tok, lm = load_lm(a.model, a.device)
    tr = np.memmap(os.path.join(a.data, "train.u32"), np.uint32, "r")
    va = np.memmap(os.path.join(a.data, "val.u32"), np.uint32, "r")
    mask_id = tok.convert_tokens_to_ids("<|endoftext|>") if tok.convert_tokens_to_ids("<|endoftext|>") is not None else 0
    log = []
    t0 = time.time()
    res = evaluate(lm, va, a, mask_id, a.eval_n, random.Random(123))
    print("step 0", json.dumps(res), f"{time.time()-t0:.0f}s", flush=True); log.append({"step": 0, **res})
    if a.steps == 0:
        return
    from peft import LoraConfig, get_peft_model
    tgt = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
           "in_proj_qkvz", "in_proj_ba", "in_proj_qkv", "in_proj_z", "out_proj"]
    lm = get_peft_model(lm, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, target_modules=tgt, lora_dropout=0.0))
    lm.print_trainable_parameters()
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lm.enable_input_require_grads()
    head = lm.get_output_embeddings()
    opt = torch.optim.AdamW([p for p in lm.parameters() if p.requires_grad], lr=a.lr)
    B = a.block
    for step in range(1, a.steps + 1):
        T = a.seq
        xs = []
        for _ in range(a.batch):
            s = rnd.randrange(0, len(tr) - T - 2)
            xs.append(torch.from_numpy(tr[s: s + T + 1].astype(np.int64)))
        x = torch.stack(xs).to(a.device)            # [b, T+1]
        inp, y = x[:, :-1].clone(), x[:, 1:]
        # choose a block start per sample; corrupt block tokens (positions st..st+B-1 hold guesses of tokens)
        st = [rnd.randrange(32, T - B) for _ in range(a.batch)]
        use_self = rnd.random() < a.self_frac
        if use_self:
            with torch.no_grad():
                cur = inp.clone()
                for b in range(a.batch):
                    cur[b, st[b]:st[b] + B] = mask_id
                # 0..3 refinement passes of the model's own guesses
                for _ in range(rnd.randint(0, 3)):
                    g = lm(input_ids=cur, use_cache=False).logits.argmax(-1)
                    for b in range(a.batch):
                        cur[b, st[b]:st[b] + B] = g[b, st[b] - 1: st[b] - 1 + B]
            inp = cur
        else:
            for b in range(a.batch):
                q = rnd.random()
                m = torch.rand(B) < q
                blk = inp[b, st[b]:st[b] + B].clone()
                blk[m.to(blk.device)] = mask_id
                inp[b, st[b]:st[b] + B] = blk
        # logits only where needed (full-vocab logits for b*T positions OOM the 8 GB GPU)
        hs = lm(input_ids=inp, use_cache=False, output_hidden_states=True, logits_to_keep=1).hidden_states[-1]
        bl, ar = [], []
        for b in range(a.batch):
            sl = slice(st[b] - 1, st[b] - 1 + B)    # predictions for block positions
            bl.append(F.cross_entropy(head(hs[b, sl]).float(), y[b, sl]))
            pi = torch.randperm(st[b] - 1, device=hs.device)[:96]
            ar.append(F.cross_entropy(head(hs[b, pi]).float(), y[b, pi]))
        loss = torch.stack(bl).mean() + a.ar_w * torch.stack(ar).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in lm.parameters() if p.requires_grad], 1.0); opt.step()
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.3f} self {use_self} {(time.time()-t0)/step:.2f}s/step", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            res = evaluate(lm, va, a, mask_id, a.eval_n, random.Random(123))
            print(f"step {step}", json.dumps(res), flush=True); log.append({"step": step, **res})
            if a.out:
                os.makedirs(a.out, exist_ok=True)
                json.dump({"args": vars(a), "log": log}, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    if a.out:
        lm.save_pretrained(os.path.join(a.out, "lora"))


if __name__ == "__main__":
    main()
