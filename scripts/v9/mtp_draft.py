"""Draft head for the Qwen3.5 body: the official MTP module (1 full-attention layer + MLP, ~30M), which HF transformers drops
on load. INTEGRATION_2026-12-29 §3 I2 / ARCH_INTERRUPT_THINK §7.

MTP step (Qwen3-Next / Qwen3.5 layout, as in vLLM's qwen3_next_mtp):
    u_t = fc( cat[ pre_fc_norm_embedding(embed(x_{t+1})), pre_fc_norm_hidden(h_t) ] )
    g_t = layer(u_t)  (causal attention over the MTP positions, same rotary positions as the body)
    logits_{t} = lm_head( norm(g_t) )  -> predicts x_{t+2}
Deeper drafts feed g_t back as h and the drafted token as x.

  probe : which body hidden (final-normed or pre-norm) and concat order the released weights expect, measured as
          agreement of the MTP's top-1 at t with the body's own top-1 at t+1 (what greedy speculative decoding accepts)
"""
import argparse, json, os, random, glob
import torch, torch.nn as nn


class MtpDraft(nn.Module):
    def __init__(self, body, hidden="normed", order="eh"):
        super().__init__()
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm
        cfg = body.config.get_text_config() if hasattr(body.config, "get_text_config") else body.config
        d = cfg.hidden_size; fi = cfg.layer_types.index("full_attention")
        self.layer = Qwen3_5DecoderLayer(cfg, fi)
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(d, cfg.rms_norm_eps); self.pre_fc_norm_hidden = Qwen3_5RMSNorm(d, cfg.rms_norm_eps)
        self.norm = Qwen3_5RMSNorm(d, cfg.rms_norm_eps); self.fc = nn.Linear(2 * d, d, bias=False)
        self.hidden, self.order = hidden, order
        self._body = [body]   # not a submodule: the body stays frozen and is saved separately

    def load_official(self, path):
        from safetensors import safe_open
        sd = {}
        for f in glob.glob(os.path.join(path, "*.safetensors")):
            with safe_open(f, "pt") as s:
                sd.update({k[4:]: s.get_tensor(k) for k in s.keys() if k.startswith("mtp.")})
        sd = {k.replace("layers.0.", "layer."): v for k, v in sd.items()}
        missing, unexpected = self.load_state_dict(sd, strict=False)
        assert not unexpected and not missing, (missing, unexpected)
        return self

    def forward(self, h, next_ids, pos):
        """h: body hidden at t (B,T,d); next_ids: x_{t+1} (B,T); pos: positions of t (B,T). Returns (logits for x_{t+2}, g)."""
        body = self._body[0]; m = body.model if hasattr(body, "model") else body
        tm = m.language_model if hasattr(m, "language_model") else m
        e = self.pre_fc_norm_embedding(tm.embed_tokens(next_ids)); hn = self.pre_fc_norm_hidden(h)
        u = self.fc(torch.cat([e, hn] if self.order == "eh" else [hn, e], -1))
        p3 = pos[None].expand(3, *pos.shape)
        pe = tm.rotary_emb(u, p3)
        g = self.layer(u, position_embeddings=pe, attention_mask=None, position_ids=pos)
        return body.lm_head(self.norm(g)), g


def body_states(body, ids):
    """final-normed and pre-norm last hidden states + body logits, one forward."""
    m = body.model; tm = m.language_model if hasattr(m, "language_model") else m
    cap = {}
    hk = tm.layers[-1].register_forward_hook(lambda mod, i, o: cap.__setitem__("pre", o[0] if isinstance(o, tuple) else o))
    try:
        out = body(input_ids=ids, output_hidden_states=True)
    finally:
        hk.remove()
    return out.hidden_states[-1], cap["pre"], out.logits


def probe(a):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(a.body)
    body = AutoModelForCausalLM.from_pretrained(a.body, dtype=torch.float32).eval()
    rows = [json.loads(l) for l in open(a.data)][: a.n]
    texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["response"]}],
                                     tokenize=False, enable_thinking=False) for r in rows]
    heads = {(hv, od): MtpDraft(body, hv, od).load_official(a.body).eval() for hv in ("normed", "pre") for od in ("eh", "he")}
    hit = {k: 0 for k in heads}; tot = 0
    with torch.no_grad():
        for t in texts:
            ids = tok(t, return_tensors="pt", add_special_tokens=False)["input_ids"][:, : a.max_len]
            T = ids.shape[1]
            if T < 8: continue
            hn, hp, lg = body_states(body, ids)
            target = lg.argmax(-1)[:, 1:T - 1]           # body's own top-1 at t+1 = token x_{t+2} under greedy
            pos = torch.arange(T - 2)[None]
            for (hv, od), hd in heads.items():
                h = (hn if hv == "normed" else hp)[:, : T - 2]
                dl, _ = hd(h, ids[:, 1:T - 1], pos)       # x_{t+1} is the real next token (teacher forcing)
                hit[(hv, od)] += (dl.argmax(-1) == target).sum().item()
            tot += T - 2
    for k, v in hit.items(): print(f"hidden={k[0]:6s} order={k[1]}: top-1 agreement {v / tot:.3f} ({tot} positions)", flush=True)


def chain(a):
    """acceptance of a 2-3 token draft chain (fixed layout normed/eh) and of a draft restricted to the most frequent tokens.
    step j input: hidden = previous MTP output g (step 1: body hidden), token = previous draft (teacher-forced by the body's own top-1)"""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import collections
    torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(a.body)
    body = AutoModelForCausalLM.from_pretrained(a.body, dtype=torch.float32).eval()
    hd = MtpDraft(body).load_official(a.body).eval()
    rows = [json.loads(l) for l in open(a.data)]
    freq = collections.Counter()
    for r in rows[a.n:]:   # vocabulary from other rows than the evaluated ones
        freq.update(tok(r["response"], add_special_tokens=False)["input_ids"])
    V = body.lm_head.weight.shape[0]
    subsets = {}
    for nv in (8192, 32768):
        keep = torch.zeros(V, dtype=torch.bool); keep[[t for t, _ in freq.most_common(nv)]] = True
        keep[tok.convert_tokens_to_ids("<|im_end|>")] = True; subsets[nv] = keep
    texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["response"]}],
                                     tokenize=False, enable_thinking=False) for r in rows[: a.n]]
    acc = collections.Counter(); tot = collections.Counter()
    with torch.no_grad():
        for r, t in zip(rows[: a.n], texts):
            ids = tok(t, return_tensors="pt", add_special_tokens=False)["input_ids"][:, : a.max_len]
            plen = len(tok(tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False), add_special_tokens=False)["input_ids"])
            T = ids.shape[1]
            if T - plen < 8: continue
            hn, _, lg = body_states(body, ids)
            top = lg.argmax(-1)                       # body's greedy continuation token at every position
            # chain over the answer part only; step j predicts the body's top-1 at t+j
            h = hn[:, : T - 1]; tokin = ids[:, 1:T]; pos = torch.arange(T - 1)[None]
            ok_prev = torch.ones(T - 1, dtype=torch.bool)
            for j in range(1, a.depth + 1):
                dl, g = hd(h, tokin, pos)              # predicts x_{t+1+j}
                n = T - 1 - j
                if n <= plen: break
                tgt = top[0, j: j + n]                 # body top-1 at position t+j (predicting x_{t+j+1})
                pred = dl[0, :n].argmax(-1)
                ok = (pred == tgt) & ok_prev[:n]
                sl = slice(plen, n)
                acc[f"d{j}"] += ok[sl].sum().item(); tot[f"d{j}"] += (sl.stop - sl.start)
                if j == 1:
                    for nv, keep in subsets.items():
                        pr = dl[0, :n].masked_fill(~keep, float("-inf")).argmax(-1)
                        acc[f"d1_v{nv}"] += (pr == tgt)[sl].sum().item(); tot[f"d1_v{nv}"] += (sl.stop - sl.start)
                ok_prev = ok
                h = g[:, :n]; tokin = pred[None]; pos = pos[:, :n] + 1
    for k in sorted(acc): print(f"{k}: {acc[k] / max(1, tot[k]):.3f}  ({tot[k]} answer positions)", flush=True)
    print("expected tokens per verify (greedy, chain):", 1 + sum(acc[f"d{j}"] / max(1, tot[f"d{j}"]) for j in range(1, a.depth + 1)))


def train(a):
    """I2: train the draft head on the body's own answers (selfgen) as a chain of `depth` steps, each step fed with its own
    previous hidden g and its own previous draft token (as at inference). Loss = KL(body distribution at t+j || draft step j)
    on answer positions. The body stays frozen; only the MTP weights move (starting from the released ones)."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import math, time, signal, torch.nn.functional as F
    torch.manual_seed(a.seed); rng = random.Random(a.seed); dev = a.device
    tok = AutoTokenizer.from_pretrained(a.body)
    body = AutoModelForCausalLM.from_pretrained(a.body, dtype=torch.bfloat16).to(dev).eval()
    for p_ in body.parameters(): p_.requires_grad_(False)
    hd = MtpDraft(body).load_official(a.body).to(dev).float().train()
    rows = []
    for f in a.data_files:
        for l in open(f):
            try: r = json.loads(l)
            except json.JSONDecodeError: continue
            if r.get("response"): rows.append(r)
    held = rows[: a.held]; rows = rows[a.held:]
    def enc(r):
        p = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pi = tok(p, add_special_tokens=False)["input_ids"]; ri = tok(r["response"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        return (pi + ri)[: a.max_len], len(pi)
    data = [enc(r) for r in rows]; held = [enc(r) for r in held]
    print(f"train rows {len(data)}  held {len(held)}", flush=True)
    opt = torch.optim.AdamW(hd.parameters(), lr=a.lr, weight_decay=0.0)
    os.makedirs(a.out, exist_ok=True); ck = os.path.join(a.out, "mtp.pt"); step = 0
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev); hd.load_state_dict(st["mtp"]); opt.load_state_dict(st["opt"]); step = st["step"]
        print("resumed", step, flush=True)
    total = max(1, int(a.epochs * len(data)) // a.accum)
    stop = [False]; signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))

    def chain_loss(ids, plen, train_mode=True):
        x = torch.tensor([ids], device=dev); T = x.shape[1]
        with torch.no_grad(), torch.autocast(dev.split(":")[0], dtype=torch.bfloat16):
            out = body(input_ids=x, output_hidden_states=True)
            hn = out.hidden_states[-1].float()
            lp_ans = out.logits[:, plen:].float().log_softmax(-1)   # body distribution, answer positions only (memory: 248k vocab)
        h = hn[:, : T - 1]; tokin = x[:, 1:T]; pos = torch.arange(T - 1, device=dev)[None]
        loss = 0.0; accs = []; okp = None
        for j in range(1, a.depth + 1):
            n = T - 1 - j                               # draft positions t = 0..n-1 predict x_{t+j+1}
            if n <= plen: break
            with torch.autocast(dev.split(":")[0], dtype=torch.bfloat16):
                dl, g = hd(h, tokin, pos)
            ds = dl[:, plen:n].float()                  # scored part: t = plen..n-1 (index i <-> t = plen + i)
            tgt = lp_ans[:, j: j + n - plen]            # body distribution at t + j
            kl = F.kl_div(ds.log_softmax(-1), tgt, log_target=True, reduction="none").sum(-1).mean()
            loss = loss + kl / a.depth
            pred = dl.argmax(-1)
            ok = ds[0].argmax(-1) == tgt[0].argmax(-1); okp = ok if okp is None else okp[: ok.shape[0]] & ok
            accs.append(okp.float().mean().item())
            h = g[:, :n]; tokin = pred.detach()[:, :n]; pos = pos[:, :n] + 1
        return loss, accs

    def held_eval():
        hd.eval(); acc = [0.0] * a.depth; n = 0
        with torch.no_grad():
            for ids, plen in held:
                if len(ids) - plen < 8: continue
                _, accs = chain_loss(ids, plen, False)
                for j, v in enumerate(accs): acc[j] += v
                n += 1
        hd.train(); acc = [v / max(1, n) for v in acc]
        return acc, 1 + sum(acc)

    if step == 0:
        acc, tpv = held_eval(); print(f"held before: chain acc {[round(v, 3) for v in acc]}  tokens/verify {tpv:.3f}", flush=True)
    t0 = time.time(); last = time.time(); run = None
    while step < total and not stop[0]:
        lr = a.lr * min(1, (step + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total)))
        for g_ in opt.param_groups: g_["lr"] = lr
        lacc = 0.0
        for _ in range(a.accum):
            ids, plen = rng.choice(data)
            if len(ids) - plen < 8: continue
            loss, _ = chain_loss(ids, plen)
            (loss / a.accum).backward(); lacc += float(loss) / a.accum
        torch.nn.utils.clip_grad_norm_(hd.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True); step += 1
        run = lacc if run is None else 0.98 * run + 0.02 * lacc
        if step % 25 == 0:
            print(f"step {step}/{total} kl {run:.4f} {(time.time() - t0) / 25:.2f}s/step", flush=True); t0 = time.time()
        if time.time() - last > 300:
            torch.save({"mtp": hd.state_dict(), "opt": opt.state_dict(), "step": step}, ck + ".tmp"); os.replace(ck + ".tmp", ck); last = time.time()
    torch.save({"mtp": hd.state_dict(), "opt": opt.state_dict(), "step": step}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
    if stop[0]: print("SIGTERM: saved", flush=True); raise SystemExit(143)
    acc, tpv = held_eval(); print(f"held after: chain acc {[round(v, 3) for v in acc]}  tokens/verify {tpv:.3f}", flush=True)
    json.dump({"chain_acc": acc, "tokens_per_verify": tpv}, open(os.path.join(a.out, "held.json"), "w"))
    open(os.path.join(a.out, "train.done"), "w").write("ok")


def export(a):
    """write a HF directory = the body's files + the trained MTP weights under the original `mtp.*` names, so llama.cpp's
    converter (conversion/qwen.py maps mtp.* to the nextn layer) produces a GGUF whose speculative decoding uses our draft head."""
    import shutil
    from safetensors import safe_open
    from safetensors.torch import save_file
    os.makedirs(a.out, exist_ok=True)
    st = torch.load(a.ckpt, map_location="cpu")["mtp"]
    new = {("mtp." + k.replace("layer.", "layers.0.", 1)): v.to(torch.bfloat16).contiguous() for k, v in st.items()}
    for f in os.listdir(a.body):
        src = os.path.join(a.body, f)
        if f.endswith(".safetensors"):
            with safe_open(src, "pt") as sf:
                meta = sf.metadata(); t = {k: sf.get_tensor(k) for k in sf.keys()}
            old = {k for k in t if k.startswith("mtp.")}
            assert old == set(new), (sorted(old ^ set(new)))[:6]
            for k in old: assert t[k].shape == new[k].shape, k
            t.update(new); save_file(t, os.path.join(a.out, f), metadata=meta)
        elif os.path.isfile(src):
            shutil.copy(src, os.path.join(a.out, f))
    # round trip: the exported weights load back into MtpDraft unchanged
    from transformers import AutoModelForCausalLM
    body = AutoModelForCausalLM.from_pretrained(a.out, dtype=torch.float32)
    hd = MtpDraft(body).load_official(a.out)
    d = max((hd.state_dict()[k].float() - v.float().to(torch.bfloat16).float()).abs().max().item() for k, v in st.items())
    print("exported to", a.out, "round-trip max diff", d); assert d == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["probe", "chain", "train", "export"]); ap.add_argument("--ckpt")
    ap.add_argument("--data-files", nargs="*", default=[]); ap.add_argument("--held", type=int, default=200); ap.add_argument("--device", default="cpu")
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--epochs", type=float, default=1); ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out"); ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--body", default=os.path.expanduser("~/hf/Qwen3.5-0.8B")); ap.add_argument("--data")
    ap.add_argument("--n", type=int, default=24); ap.add_argument("--max-len", type=int, default=768); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(); {"probe": probe, "chain": chain, "train": train, "export": export}[a.cmd](a)
