"""I3 (INTEGRATION_2026-12-29): the interrupt-think core inside the Qwen3.5 body (X-PAUSE-Q, ARCH_INTERRUPT_THINK §6 + INTEGRATION §5).

Body = Qwen3.5-0.8B (frozen; LoRA adapters may sit on it). The input of layer L (default 12) is the "context" c_t.
At positions chosen by the decision (k_t > 0) a small own block iterates k_t times:
    z^0 = c_t ;  z^{i+1} = Core(z^i + clock_i + inj(c_t) ; keys/values = c_{<=t})
and z^{k_t} replaces c_t as the input of layer L (write-back); later tokens read it through layers L.. (gated-delta state / attention).
- keys/values come from the fixed context c (think-free), so parallel training == token-by-token decode (test()).
- every output projection of the core, the clock and inj start at zero -> at init any k gives exactly the body (test()).
- gain head (decision): from detached c_t + entropy/max-prob of the k=0 prediction, regresses nll(k=0) - nll(k=K) (X-PAUSE-2: corr .90).

  python scripts/v9/think_body.py test      # CPU self-test on the real 0.8B body
"""
import argparse, math, os
import torch, torch.nn as nn, torch.nn.functional as F


def rope(x, pos, base=10000.0):
    """x [B,H,T,D], pos [B,T] -> rotary on the full head dim"""
    D = x.shape[-1]; inv = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    ang = pos[:, None, :, None].float() * inv          # [B,1,T,D/2]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class ThinkCore(nn.Module):
    def __init__(s, d=1024, heads=8, ff=2816, K=4, mem=False, P=None):
        super().__init__(); s.h = heads; s.dh = d // heads; s.K = K; s.mem = mem; s.P = P or max(1, K // 2)
        s.nq = nn.RMSNorm(d); s.nc = nn.RMSNorm(d); s.n2 = nn.RMSNorm(d)
        s.q = nn.Linear(d, d, bias=False); s.k = nn.Linear(d, d, bias=False); s.v = nn.Linear(d, d, bias=False); s.o = nn.Linear(d, d, bias=False)
        s.gate = nn.Linear(d, ff, bias=False); s.up = nn.Linear(d, ff, bias=False); s.down = nn.Linear(ff, d, bias=False)
        s.clock = nn.Parameter(torch.zeros(K, d)); s.inj = nn.Linear(d, d, bias=False)
        for w in (s.o, s.down, s.inj): nn.init.zeros_(w.weight)
        if mem:   # I3c thought memory (INTEGRATION §12): carried from thought to thought across positions
            s.mnw = nn.RMSNorm(d); s.mnq = nn.RMSNorm(d)
            s.mk = nn.Linear(d, d, bias=False); s.mv = nn.Linear(d, d, bias=False); s.mq = nn.Linear(d, d, bias=False)
            s.mo = nn.Linear(d, d, bias=False); nn.init.zeros_(s.mo.weight)          # read starts at zero -> exactly the core without memory
            s.mdec = nn.Linear(d, heads); nn.init.zeros_(s.mdec.weight); nn.init.constant_(s.mdec.bias, -3.0)  # decay per write ~0.95
            s.mwr = nn.Linear(d, heads); nn.init.zeros_(s.mwr.weight); nn.init.zeros_(s.mwr.bias)               # write gate ~0.5

    # ---- thought memory: M_t = lam_t M_{t-1} + w_t k_t v_t^T, written only where a thought reached P iterations (lam=1, w=0 elsewhere);
    #      iterations >= P read M_{t-1} (earlier positions only). Writes come from the first P iterations, which never read the memory,
    #      so every position's write is known in parallel: training == chunked decode == token-by-token decode (testcore).
    def mem_write(s, z, wm):
        B, T, _ = z.shape; y = s.mnw(z.float())
        k = F.normalize(s.mk(y).view(B, T, s.h, s.dh), dim=-1); v = s.mv(y).view(B, T, s.h, s.dh)
        f = wm.float().unsqueeze(-1)
        logl = -F.softplus(s.mdec(y)) * f                    # [B,T,H] log decay, 0 where nothing is written
        w = torch.sigmoid(s.mwr(y)) * f                       # [B,T,H] write strength
        return k, v, logl, w

    def mem_coef(s, logl, w):
        """[B,H,T,T] weight of write j in the read at t (j < t) and the decay of the chunk's incoming state at t"""
        Lc = logl.cumsum(1)                                   # inclusive [B,T,H]
        Lp = Lc - logl                                        # exclusive: sum over positions < t
        T = logl.shape[1]
        e = Lp.permute(0, 2, 1).unsqueeze(-1) - Lc.permute(0, 2, 1).unsqueeze(-2)   # [B,H,t,j] = L_{t-1} - L_j
        strict = torch.ones(T, T, dtype=torch.bool, device=logl.device).tril(-1)
        C = torch.where(strict, e, torch.full_like(e, -float("inf"))).exp() * w.permute(0, 2, 1).unsqueeze(-2)
        return C, Lp.exp().permute(0, 2, 1), Lc

    def mem_read(s, x, wk, wv, C, din, M0):
        B, T, d = x.shape
        q = F.normalize(s.mq(s.mnq(x.float())).view(B, T, s.h, s.dh), dim=-1).transpose(1, 2)        # [B,H,T,dh]
        sc = (q @ wk.transpose(1, 2).transpose(-1, -2)) * C                                            # [B,H,T,T]
        r = sc @ wv.transpose(1, 2)                                                                    # [B,H,T,dh]
        if M0 is not None:
            r = r + din.unsqueeze(-1) * (q @ M0)
        return s.mo(r.transpose(1, 2).reshape(B, T, d)).to(x.dtype)

    def mem_state(s, wk, wv, logl, w, Lc, M0):
        """state after the chunk: exp(L_T) M0 + sum_j exp(L_T - L_j) w_j k_j v_j^T"""
        LT = Lc[:, -1]                                                                                 # [B,H]
        a = ((LT.unsqueeze(1) - Lc).exp() * w).permute(0, 2, 1)                                        # [B,H,T]
        M = torch.einsum("bht,bhtk,bhtv->bhkv", a, wk.transpose(1, 2), wv.transpose(1, 2))
        if M0 is not None:
            M = M + LT.exp()[..., None, None] * M0
        return M

    def kv(s, c, pos):
        B, T, _ = c.shape; y = s.nc(c)
        k = rope(s.k(y).view(B, T, s.h, s.dh).transpose(1, 2), pos); v = s.v(y).view(B, T, s.h, s.dh).transpose(1, 2).contiguous()
        return k.contiguous(), v

    def step(s, z, c_self, i, kv, qpos, mask, mread=None):
        """one iteration for queries z [B,Tq,d] (with their own context c_self), keys/values kv over the context"""
        B, Tq, d = z.shape; x = z + s.clock[i] + s.inj(c_self)
        q = rope(s.q(s.nq(x)).view(B, Tq, s.h, s.dh).transpose(1, 2), qpos)
        # contiguous: ROCm SDPA on gfx1103 returns wrong values for non-contiguous inputs (12-30: max err 2e-2 at scale 1e-1)
        a = F.scaled_dot_product_attention(q.contiguous(), kv[0].contiguous(), kv[1].contiguous(), attn_mask=mask).transpose(1, 2).reshape(B, Tq, d)
        x = x + s.o(a)
        if mread is not None:
            x = x + s.mem_read(x, *mread)
        y = s.n2(x)
        return x + s.down(F.silu(s.gate(y)) * s.up(y))

    def think(s, c, k, pos, past=None, kvalid=None):
        """c [B,T,d] context at layer L for the new positions; k [B,T] steps; pos [B,T] absolute positions.
        past: state of earlier positions (decode) = {"kv": (k, v), "M": [one thought memory per stage] or None}.
        Thought memory in stages of P iterations (12-31): after stage j (iteration j*P-1) the thoughts that reached it write memory j;
        stage j+1 reads memory j of EARLIER positions. A write depends only on reads of the stage before, so every stage is one parallel
        pass and the decode state is one memory per stage. K=4, P=2 -> one stage (the 12-30 form); K=8, P=2 -> results carried 3 hops.
        Returns the written-back input of layer L and the updated state."""
        past_kv = past["kv"] if past is not None else None
        nst = s.n_stages(); Ms = list(past["M"]) if (past is not None and past.get("M") is not None) else [None] * nst
        kv_new = s.kv(c, pos)
        kv = kv_new if past_kv is None else (torch.cat([past_kv[0], kv_new[0]], 2), torch.cat([past_kv[1], kv_new[1]], 2))
        S, T = kv[0].shape[2], c.shape[1]
        mask = torch.ones(T, S, dtype=torch.bool, device=c.device).tril(S - T)   # query t sees context <= t
        if kvalid is not None:   # 12-31 batched decode with left padding: pads are never keys (a query may always see itself -> no empty row)
            diag = torch.arange(S, device=c.device)[None, :] == (torch.arange(T, device=c.device) + S - T)[:, None]
            mask = (mask[None] & kvalid[:, None, :]) | diag[None]
            mask = mask[:, None]                                               # [B,1,T,S]
        z = c; nmax = int(k.max()) if k.numel() else 0; mread = None; newM = list(Ms)
        for i in range(nmax):
            act = (k > i).unsqueeze(-1)
            z = torch.where(act, s.step(z, c, i, kv, pos, mask, mread), z)
            j = (i + 1) // s.P                   # stage just finished (1-based) if i is its last iteration
            if s.mem and (i + 1) % s.P == 0 and j <= nst:
                wk, wv, logl, w = s.mem_write(z, k >= i + 1)        # only thoughts that reached this iteration write
                C, din, Lc = s.mem_coef(logl, w)
                mread = (wk, wv, C, din, Ms[j - 1])                  # next stage reads earlier positions' memory j
                newM[j - 1] = s.mem_state(wk, wv, logl, w, Lc, Ms[j - 1])
            elif s.mem and (i + 1) % s.P == 0:
                mread = None
        return z, {"kv": kv, "M": newM if s.mem else None}

    def n_stages(s):
        return max(0, (s.K - 1) // s.P) if s.mem else 0


class ThinkBody(nn.Module):
    """wraps a HF Qwen3.5 causal LM; a forward-pre-hook on layer L applies the think core"""
    def __init__(s, body, L=12, K=4, ff=2816, mem=False, mem_p=None):
        super().__init__(); s.body = body; s.L = L
        tm = s._text_model(); d = tm.config.hidden_size
        s.core = ThinkCore(d, 8, ff, K, mem=mem, P=mem_p)          # fp32 master weights; the body may be bf16
        # decision: from the layer-L context only (known before the upper layers run, so decode can decide in the hook).
        # I4 adds the draft head's confidence for x_{t+1} (also known early) as a second input.
        s.gain = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 1))
        s._k = None; s._pos = None; s._past = None; s.last_c = None; s.thr = None; s._decoding = False; s.n_pos = 0; s.n_think = 0
        s.training_aux = False; s.last_z = None; s.rx = None        # 12-31 read-aux head (set up by train when --read-aux > 0)
        s.srcemb = None; s._roles = None; s._role_tok = None        # 01-01 source channel (X-SOURCE): per-token role embedding, zero-init
        s._qvalid = None; s._kvalid = None; s._rowthr = None      # batched decode: valid (non-pad) new positions / all positions so far
        tm.layers[L].register_forward_pre_hook(s._hook, with_kwargs=True)

    def enable_src(s, tok):
        """X-SOURCE (adopted 01-01): add a zero-init embedding of each token's source (0 other/marker, 1 system, 2 user, 3 self =
        assistant, 4 tool result) to the body's input embeddings. Roles come from the chat template tokens; generated tokens are self."""
        tm = s._text_model(); d = tm.config.hidden_size
        s.srcemb = nn.Embedding(5, d); nn.init.zeros_(s.srcemb.weight)
        g = lambda t: tok.convert_tokens_to_ids(t)
        s._role_tok = {"start": g("<|im_start|>"), "system": g("system"), "user": g("user"), "assistant": g("assistant"),
                       "tr0": tok("<tool_response>", add_special_tokens=False)["input_ids"], "tr1": tok("</tool_response>", add_special_tokens=False)["input_ids"]}
        tm.embed_tokens.register_forward_hook(s._emb_hook)

    def roles(s, ids):
        """[B,T] role ids from token ids (left to right state machine over the chat template)"""
        R = s._role_tok; out = torch.zeros_like(ids); m = {R["system"]: 1, R["user"]: 2, R["assistant"]: 3}
        tr0, tr1 = R["tr0"], R["tr1"]
        for b in range(ids.shape[0]):
            row = ids[b].tolist(); role, nxt, tool = 0, False, False
            for t, v in enumerate(row):
                if v == R["start"]: nxt = True; out[b, t] = 0; continue
                if nxt: role = m.get(v, 0); nxt = False; tool = False; out[b, t] = 0; continue
                if row[t: t + len(tr0)] == tr0: tool = True
                out[b, t] = 4 if tool else role
                if t + 1 >= len(tr1) and row[t + 1 - len(tr1): t + 1] == tr1: tool = False
        return out

    def _emb_hook(s, mod, inp, out):
        if s.srcemb is None or s._roles is None: return None
        return out + s.srcemb(s._roles.to(out.device)).to(out.dtype)

    def _text_model(s):
        m = s.body.model
        return m.language_model if hasattr(m, "language_model") else m

    def _hook(s, mod, args, kwargs):
        c = args[0] if args else kwargs["hidden_states"]
        s.last_c = c
        if s._k is None: return None
        k = s._k
        if isinstance(k, str):   # "policy": think K steps where the gain head clears the threshold (decided per position, causal)
            with torch.no_grad():
                g = s.gain(c.float().detach()).squeeze(-1)
            k = (g > s.thr).long() * s.core.K
        elif s._rowthr is not None and bool((k < 0).any()):   # mixed modes in one batch: k<0 rows decide by their own threshold
            with torch.no_grad():
                g = s.gain(c.float().detach()).squeeze(-1)
            k = torch.where(k < 0, (g > s._rowthr[:, None]).long() * s.core.K, k)
        if s._qvalid is not None:
            k = k * s._qvalid.long()           # pads never think (and never write the thought memory)
        if s._decoding:   # how often the decision thinks (runtime statistics)
            s.n_pos += k.numel(); s.n_think += int((k > 0).sum())
        cf = c.float()
        z, st = s.core.think(cf, k, s._pos, s._past, s._kvalid)
        s.last_z = z if s.training_aux else None          # read-aux (self-explanation) needs the thought states with grad
        z = z.to(c.dtype)
        s._past = st if s._decoding else None
        if args: return (z,) + tuple(args[1:]), kwargs
        kwargs["hidden_states"] = z; return args, kwargs

    def forward(s, ids, k=None, cache=None, pos0=0, decoding=False, attn=None, **kw):
        """k None = plain body. pos0 = number of tokens already in the cache (decode).
        attn [B, cache+T] (batched decode, left padding): 1 = real token. Positions then count real tokens only, as in a single-row run."""
        B, T = ids.shape
        s._k = k; s._decoding = decoding
        if attn is None:
            s._pos = (torch.arange(T, device=ids.device) + pos0)[None].expand(B, T); s._qvalid = s._kvalid = None
        else:
            posall = (attn.long().cumsum(-1) - 1).clamp(min=0); s._pos = posall[:, -T:]
            s._qvalid = attn[:, -T:].bool(); s._kvalid = attn.bool()
            kw = dict(kw, attention_mask=attn, position_ids=s._pos)
        if not decoding: s._past = None
        if s.srcemb is not None:   # prefill: roles from the template; decode steps: the model's own tokens are 'self'
            s._roles = torch.full_like(ids, 3) if (decoding and pos0 > 0) else s.roles(ids)
        try:
            out = s.body(input_ids=ids, past_key_values=cache, use_cache=cache is not None, **kw)
        finally:
            s._k = None
        return out

    def reset_decode(s):
        s._past = None


def testcore(a):
    """ThinkCore alone (fast, random context): the thought memory keeps every exactness property of the core"""
    for K, P in ((4, 2), (8, 2), (6, 3), (8, 4)):
        _testcore(K, P)


def _mdiff(A, B):
    return max((x - y).abs().max().item() for x, y in zip(A, B))


def _testcore(K, P):
    print(f"-- K={K} P={P}")
    torch.manual_seed(0)
    B, T, d = 2, 23, 64
    c = torch.randn(B, T, d); pos = torch.arange(T)[None].expand(B, T)
    k = (torch.rand(B, T) < 0.4).long() * K; k[:, 5] = K; k[0, 9] = 1           # mostly 0/K, one short thought (never writes)
    base = ThinkCore(d, 4, 128, K); memc = ThinkCore(d, 4, 128, K, mem=True, P=P)
    with torch.no_grad():
        for p_ in base.parameters(): p_.normal_(0, 0.05)
        memc.load_state_dict(base.state_dict(), strict=False)
        z0, _ = base.think(c, k, pos); z1, st1 = memc.think(c, k, pos)
        print("memory read at zero == core without memory:", (z0 - z1).abs().max().item()); assert torch.equal(z0, z1)
        for n_, p_ in memc.named_parameters():
            if n_.startswith("m"): p_.normal_(0, 0.1)
        zp, stp = memc.think(c, k, pos)
        assert (zp - z0).abs().max() > 1e-3, "memory must matter once trained"
        # token by token (decode) == parallel
        past = None; outs = []
        for t in range(T):
            o, past = memc.think(c[:, t:t + 1], k[:, t:t + 1], pos[:, t:t + 1], past); outs.append(o)
        dz = (torch.cat(outs, 1) - zp).abs().max().item(); dM = _mdiff(past["M"], stp["M"])
        print(f"token-by-token == parallel: z {dz:.2e}, final memory {dM:.2e}"); assert dz < 1e-4 and dM < 1e-4
        # chunks (prefill 9, then 3, 1, 10) == parallel
        past = None; outs = []; i = 0
        for n_ in (9, 3, 1, 10):
            o, past = memc.think(c[:, i:i + n_], k[:, i:i + n_], pos[:, i:i + n_], past); outs.append(o); i += n_
        dz = (torch.cat(outs, 1) - zp).abs().max().item(); print(f"chunked == parallel: {dz:.2e}"); assert dz < 1e-4
        # causality: future context and future decisions never change earlier outputs
        c2 = c.clone(); c2[:, 15:] += 1.0; k2 = k.clone(); k2[:, 15:] = K - k2[:, 15:]
        zc, _ = memc.think(c2, k2, pos); print("causal:", (zc[:, :15] - zp[:, :15]).abs().max().item()); assert torch.allclose(zc[:, :15], zp[:, :15], atol=1e-5)
        # positions that do not think leave the memory untouched; a short thought (k < P) does not write either
        _, sa = memc.think(c[:, :9], k[:, :9], pos[:, :9])
        _, sb = memc.think(c[:, 9:10], torch.zeros_like(k[:, 9:10]), pos[:, 9:10], sa)
        _, sc_ = memc.think(c[:, 9:10], torch.ones_like(k[:, 9:10]), pos[:, 9:10], sa)
        assert _mdiff(sa["M"], sb["M"]) == 0 and _mdiff(sa["M"], sc_["M"]) == 0; print("no thought / short thought: memory unchanged", len(sa["M"]), "stage(s)")
    # gradient: a later thought's output reaches an earlier thought's write (carry-over is trainable)
    zg, _ = memc.think(c.requires_grad_(True), k, pos)
    j = 5; t = max(int(x) for x in (k[0] == K).nonzero().flatten() if x > j + 2)
    g = torch.autograd.grad(zg[0, t].sum(), c)[0]
    print(f"d z[{t}] / d c[{j}] through the memory (and attention):", g[0, j].abs().sum().item()); assert g[0, j].abs().sum() > 0


def test(a):
    from transformers import AutoModelForCausalLM, DynamicCache
    torch.manual_seed(0); torch.set_num_threads(a.threads)
    body = AutoModelForCausalLM.from_pretrained(a.body, dtype=torch.float32).eval()
    tb = ThinkBody(body, L=a.L).eval()
    ids = torch.randint(100, 50000, (2, 40))
    with torch.no_grad():
        plain = body(input_ids=ids).logits
        k0 = tb(ids, torch.zeros_like(ids)).logits
        assert torch.equal(plain, k0), "k=0 must be exactly the body"
        kK = tb(ids, torch.full_like(ids, 4)).logits
        d0 = (kK - plain).abs().max().item(); print("init, k=4 everywhere vs body:", d0); assert d0 == 0, "zero-init core must be the identity"
        for p in tb.core.parameters():   # make the core non-trivial for the remaining checks
            p.normal_(0, 0.02)
        k = torch.randint(0, 5, ids.shape); k[:, :3] = 0
        par = tb(ids, k).logits
        # causality: a change in the future never moves earlier logits
        ids2 = ids.clone(); ids2[:, 25:] = 777; b = tb(ids2, k).logits
        assert (par[:, :25] - b[:, :25]).abs().max() < 1e-4, "causality"
        # a thought at t changes t and later positions only
        kk = torch.zeros_like(ids); kk[:, 20] = 4; c = tb(ids, kk).logits
        assert (c[:, :20] - plain[:, :20]).abs().max() < 1e-4 and (c[:, 20:] - plain[:, 20:]).abs().max() > 1e-3
        # token-by-token decode with the HF cache (gated-delta recurrent path) == parallel; tolerance from the plain body itself
        def decode(kmat):
            cache = DynamicCache(config=body.config); tb.reset_decode(); outs = []
            for t in range(ids.shape[1]):
                o = tb(ids[:, t:t + 1], None if kmat is None else kmat[:, t:t + 1], cache=cache, pos0=t, decoding=True)
                outs.append(o.logits[:, -1])   # the DynamicCache is updated in place
            return torch.stack(outs, 1)
        tol = (decode(None) - plain).abs().max().item()
        dd = (decode(k) - par).abs().max().item()
        print(f"decode vs parallel: body alone {tol:.2e}, with thinking {dd:.2e}")
        assert dd < max(10 * tol, 1e-3), "think decode != parallel"
    print("think_body tests ok; core params", sum(p.numel() for p in tb.core.parameters()) / 1e6, "M")


# ---------------- data / train / eval (I3 first stage: GSM8K, body frozen) ----------------
import json, random, re, time
AMP = [torch.bfloat16]     # 12-31 --dtype fp16 for GPUs without bf16 hardware (Kaggle T4): body weights and autocast


GSM_DIR = os.environ.get("GSM8K_DIR", "")   # local copy {train,test}.jsonl (the sub machine has no `datasets`)


def gsm_rows(split):
    if GSM_DIR:
        ds = [json.loads(l) for l in open(os.path.join(GSM_DIR, split + ".jsonl"))]
    else:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split=split)
    return [{"q": r["question"], "a": re.sub(r"<<[^>]*>>", "", r["answer"]), "gold": r["answer"].split("####")[-1].strip().replace(",", "")}
            for r in ds]


NATIVE = [False]      # --native: prompts in the integrated runtime's format (iyafai_format: tool list in the system turn)
BASE_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"]


def prompt_of(tok, q):
    if NATIVE[0]:
        import iyafai_format as Fm
        return Fm.render(tok, [{"role": "user", "content": q}], gen=True)
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)


def attach_base_lora(tb, body, path, r=16):
    """I3b: the frozen tool LoRA (x_code_edit state.pt, r=16, alpha=32) under the think core, as in the integrated model.
    The think hook sits on the layer module, which peft keeps (it only replaces the Linear children)."""
    from peft import LoraConfig, get_peft_model
    st = torch.load(path, map_location="cpu")
    if "lora" in st:
        tb.body = get_peft_model(body, LoraConfig(r=r, lora_alpha=2 * r, target_modules=BASE_LORA_TARGETS)); w = st["lora"]
    else:   # 12-31 format-first: a think_body --arm lora state (same data, upper layers 12-23) carries the answer format,
        #      so the think core trained on top of it can only gain where thinking itself helps
        w = st["w"]; r = next(v.shape[0] for k, v in w.items() if "lora_A" in k)
        tb.body = get_peft_model(body, LoraConfig(r=r, lora_alpha=2 * r, target_modules=r".*layers\.(1[2-9]|2[0-3])\..*(proj|in_proj_\w+)$"))
    miss = tb.body.load_state_dict(w, strict=False)
    assert not miss.unexpected_keys, miss.unexpected_keys[:3]
    n = sum(1 for k in miss.missing_keys if "lora_" in k); assert n == 0, f"{n} LoRA weights missing"
    for p_ in tb.body.parameters(): p_.requires_grad_(False)
    return tb.body


def encode(tok, q, a, max_len, end=True):
    p = prompt_of(tok, q)
    pi = tok(p, add_special_tokens=False)["input_ids"]; ai = tok(a + ("<|im_end|>" if end else ""), add_special_tokens=False)["input_ids"]
    ids = (pi + ai)[:max_len]
    return ids, len(pi)

CE_CHUNK = 256


def _ce_rows(h, w, y):
    return F.cross_entropy((h @ w.t()).float(), y, reduction="none")


def _kl_rows(hs, ht, w):
    ls = F.log_softmax((hs @ w.t()).float(), -1); lt = F.log_softmax((ht @ w.t()).float(), -1)
    return (lt.exp() * (lt - ls)).sum(-1)


def ans_nll(tb, x, k, y, m, grad, ret_h=False):
    """per-token NLL at the masked (answer) positions only, as a flat vector in row-major order of m.
    The 248k-vocab logits are made 256 rows at a time (checkpointed when grad) instead of for every position."""
    from torch.utils.checkpoint import checkpoint
    out = tb(x, k, logits_to_keep=1, output_hidden_states=True)
    h = out.hidden_states[-1][m]; yt = y[m]; W = tb.body.get_output_embeddings().weight
    parts = []
    for i in range(0, h.shape[0], CE_CHUNK):
        if grad: parts.append(checkpoint(_ce_rows, h[i:i + CE_CHUNK], W, yt[i:i + CE_CHUNK], use_reentrant=False))
        else: parts.append(_ce_rows(h[i:i + CE_CHUNK], W, yt[i:i + CE_CHUNK]))
    return (torch.cat(parts), h) if ret_h else torch.cat(parts)


def pack(exs, dev, pad_id):
    """right-pad a list of (src, ids, plen); returns x, y, answer mask m, valid mask v"""
    T = max(len(e[1]) for e in exs) - 1; B = len(exs)
    x = torch.full((B, T), pad_id, dtype=torch.long); y = torch.full((B, T), pad_id, dtype=torch.long)
    m = torch.zeros((B, T), dtype=torch.bool); v = torch.zeros((B, T), dtype=torch.bool)
    for b, e in enumerate(exs):
        ids, plen = e[1], e[2]; n = len(ids) - 1; x[b, :n] = torch.tensor(ids[:-1]); y[b, :n] = torch.tensor(ids[1:]); m[b, plen - 1:n] = True; v[b, :n] = True
    return x.to(dev), y.to(dev), m.to(dev), v.to(dev)


def batch_loss(tb, a, exs, curriculum, explore, dev, pad_id, amp=True):
    """loss of one micro-batch = mean over examples of (mean answer NLL [+ 0.1 * gain loss]), identical to running the
    examples one at a time. Returns (loss, list of per-example gain correlations)."""
    x, y, m, v = pack(exs, dev, pad_id); B = x.shape[0]
    cnt = m.sum(1, keepdim=True).clamp(min=1).float()
    wtok = (1.0 / cnt).expand_as(m)[m] / B          # per answer token weight: mean within the example, then over examples
    with torch.autocast(dev.split(":")[0], dtype=AMP[0], enabled=amp and AMP[0] != torch.float32):
        if a.arm == "lora":
            return (ans_nll(tb, x, None, y, m, True) * wtok).sum(), []
        with torch.no_grad():
            l0 = ans_nll(tb, x, torch.zeros_like(x), y, m, False); c = tb.last_c.float()
            gs = tb.gain(c).squeeze(-1)
        # 12-31 --rand-k: each example thinks a random 1..K iterations, so every iteration count is a trained read-out (the probe found
        # iteration 1-3 states decode to off-distribution tokens and iteration 4 sometimes worse than 3 when only K was trained)
        kr = torch.randint(1, a.K + 1, (B, 1), device=dev) if a.rand_k else torch.full((B, 1), a.K, device=dev)
        if curriculum:
            k = kr.expand_as(x).clone()
        else:   # per example: think at its top 30% of positions by the gain head (+ exploration)
            k = torch.zeros_like(x)
            for b in range(B):
                g = gs[b][v[b]]; thr = g.kthvalue(max(1, int(g.numel() * 0.7))).values
                kb = (gs[b] > thr) | (torch.rand(x.shape[1], device=dev) < explore); k[b] = kb.long() * kr[b]
            k = k * v
        tb.training_aux = a.read_aux > 0
        lk, hst = ans_nll(tb, x, k, y, m, True, ret_h=True)
        tb.training_aux = False
        loss_gist = 0.0
        sel = [i for i, e in enumerate(exs) if len(e) == 5] if a.gist_distill > 0 else []
        if sel:
            # 12-31 X-READEXPLAIN stage B (E9 at reading time): the same body reads the input PLUS a self-explanation (gist written by our
            # open teacher) and answers; the student reads the input only, with the think core active while reading, and must give the
            # same answer distribution (KL on the answer tokens). The explanation is thus moved into latent read-time thoughts.
            xt, yt_, mt, _ = pack([(exs[i][0], exs[i][3], exs[i][4]) for i in sel], dev, pad_id)
            with torch.no_grad():
                ht = tb(xt, None, logits_to_keep=1, output_hidden_states=True).hidden_states[-1][mt]
            off = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), m.sum(1).cumsum(0)]); offt = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), mt.sum(1).cumsum(0)])
            W = tb.body.get_output_embeddings().weight; kls = []
            from torch.utils.checkpoint import checkpoint
            for j, i in enumerate(sel):
                hs_i = hst[off[i]:off[i + 1]]; ht_i = ht[offt[j]:offt[j + 1]]
                if hs_i.shape[0] != ht_i.shape[0] or hs_i.shape[0] == 0: continue      # cut differently by max_len: skip
                kls.append(checkpoint(_kl_rows, hs_i, ht_i.to(hs_i.dtype), W, use_reentrant=False).mean())
            if kls: loss_gist = a.gist_distill * torch.stack(kls).sum() / B
        gp = tb.gain(c).squeeze(-1)
        raux = torch.zeros((), device=dev)
        if a.read_aux > 0 and tb.last_z is not None:
            # 12-31 latent self-explanation (user: explain to yourself while reading): a thought at a PROMPT position that thinks must be
            # able to say which tokens the answer will need (bag of the answer's tokens, decoded through the frozen output head after a
            # small learned map). Training-only head; it gives the read-time thoughts a target (law 2: extra compute needs supervision).
            tm = tb._text_model(); W = tb.body.lm_head.weight
            for b in range(B):
                Q = ((v[b] & ~m[b]) & (k[b] > 0)).nonzero().squeeze(-1); Q = Q[Q > 0]
                if len(Q) == 0: continue
                Q = Q[torch.randperm(len(Q), device=dev)[:8]]
                hz = tm.norm(tb.rx(tb.last_z[b, Q].float()).to(W.dtype))
                lp = F.log_softmax((hz @ W.t()).float(), -1)                       # [q, V]
                ya = y[b][m[b]]
                raux = raux + (-lp[:, ya].mean()) / B
            loss_aux = a.read_aux * raux
        else:
            loss_aux = 0.0
        if a.gain_target == "single":
            # 12-31: the head's target = what thinking at THIS position alone saves on the rest of the answer (counterfactual, M sampled
            # positions per example), not the per-position NLL drop when every position thinks (corr .52 with the real value in the probe)
            gb, gpos, gtg = [], [], []
            with torch.no_grad():
                l0r = torch.zeros_like(x, dtype=torch.float); l0r[m] = l0.float()
                for b in range(B):
                    P = m[b].nonzero().squeeze(-1); P = P[torch.randperm(len(P), device=dev)[: a.gain_m]]
                    if a.gain_read:   # 12-31 read-time thinking: half of the candidates from the PROMPT (its effect = the whole answer's NLL drop)
                        Q = (v[b] & ~m[b]).nonzero().squeeze(-1); Q = Q[Q > 0]; Q = Q[torch.randperm(len(Q), device=dev)[: max(1, a.gain_m // 2)]]
                        P = torch.cat([P[: a.gain_m - len(Q)], Q])
                    kk = torch.zeros(len(P), x.shape[1], dtype=torch.long, device=dev); kk[torch.arange(len(P)), P] = a.K
                    mm = m[b:b + 1].expand(len(P), -1)
                    l1 = torch.zeros(len(P), x.shape[1], device=dev); l1[mm] = ans_nll(tb, x[b:b + 1].expand(len(P), -1), kk, y[b:b + 1].expand(len(P), -1), mm, False).float()
                    after = torch.arange(x.shape[1], device=dev)[None] >= P[:, None]
                    gtg.append(((l0r[b:b + 1] - l1) * after * mm).sum(1)); gpos.append(P); gb.append(torch.full_like(P, b))
            gb, gpos, gtg = torch.cat(gb), torch.cat(gpos), torch.cat(gtg)
            gt = None; loss = (lk * wtok).sum() + 0.1 * F.smooth_l1_loss(gp[gb, gpos].float(), gtg) + loss_aux + loss_gist
        else:
            with torch.no_grad():
                lK = lk.detach() if (curriculum and not a.rand_k) else ans_nll(tb, x, torch.full_like(x, a.K), y, m, False)
                gt = (l0 - lK).float()
            loss = (lk * wtok).sum() + 0.1 * (F.smooth_l1_loss(gp[m], gt, reduction="none") * wtok).sum() + loss_aux + loss_gist
    corr = []
    if gt is None: return loss, corr
    gsm = gs[m]; off = 0
    for b in range(B):
        n = int(m[b].sum())
        if n > 8: corr.append(torch.corrcoef(torch.stack([gsm[off:off + n].float(), gt[off:off + n]]))[0, 1].item())
        off += n
    return loss, corr


def train(a):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.manual_seed(a.seed); rng = random.Random(a.seed); dev = a.device
    tok = AutoTokenizer.from_pretrained(a.body)
    body = AutoModelForCausalLM.from_pretrained(a.body, dtype=AMP[0]).to(dev).eval()
    for p_ in body.parameters(): p_.requires_grad_(False)
    tb = ThinkBody(body, L=a.L, K=a.K, mem=a.mem, mem_p=a.mem_p).to(dev)
    if a.base_lora:
        assert a.arm == "think"; body = attach_base_lora(tb, body, a.base_lora)
    if a.init_core:     # I3c: start from a trained core (+ its gain head); the memory weights are new (read starts at zero)
        ic = torch.load(a.init_core, map_location=dev)
        miss = tb.core.load_state_dict(ic["core"], strict=False); tb.gain.load_state_dict(ic["gain"])
        assert not miss.unexpected_keys and all(k.startswith("m") for k in miss.missing_keys), miss
        print("init core from", a.init_core, "new:", len(miss.missing_keys), "tensors", flush=True)
    if a.arm == "lora":   # control with the same data and a similar number of trained weights, no thinking
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, target_modules=r".*layers\.(1[2-9]|2[0-3])\..*(proj|in_proj_\w+)$")
        tb.body = body = get_peft_model(body, cfg)
        params = [p_ for p_ in body.parameters() if p_.requires_grad]
    else:
        params = list(tb.core.parameters()) + list(tb.gain.parameters())
        if a.src_emb:
            tb.enable_src(tok); tb.srcemb.to(dev); params += list(tb.srcemb.parameters())
        if a.read_aux > 0:   # training-only map for the self-explanation loss (identity init; not saved with the core, not used at inference)
            d = tb._text_model().config.hidden_size; tb.rx = nn.Linear(d, d).to(dev)
            with torch.no_grad(): tb.rx.weight.copy_(torch.eye(d)); tb.rx.bias.zero_()
            params += list(tb.rx.parameters())
    print("trained params %.1fM" % (sum(p_.numel() for p_ in params) / 1e6), flush=True)
    data = [] if (a.data and not a.with_gsm) else [("gsm",) + encode(tok, r["q"], r["a"], a.max_len) for r in gsm_rows("train")]
    if a.data:    # 12-30: hard tasks with answer-only rows (rg_make.py / DeepMath): "path[:max_rows],path2[:max_rows]"
        for spec in a.data.split(","):
            path, _, lim = spec.partition(":"); rows_ = [json.loads(l) for l in open(path)]
            rng.shuffle(rows_); rows_ = rows_[: int(lim)] if lim else rows_
            for r in rows_:
                if "prompt" in r:   # 2027-01-01: pre-rendered multi-turn rows (unified tool data: system+tools, turns, tool results)
                    pi = tok(r["prompt"], add_special_tokens=False)["input_ids"]; ai = tok(r["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
                    if len(pi) + len(ai) <= a.max_len: data.append((r.get("task", "tool"), pi + ai, len(pi)))
                    continue
                ids, plen = encode(tok, r["q"], r["a"], a.max_len)
                n_ans = len(tok(r["a"] + "<|im_end|>", add_special_tokens=False)["input_ids"])
                if plen + min(n_ans, 8) <= a.max_len:      # short answers are whole examples; keep if they fit
                    if a.gist_distill > 0 and r.get("gist") and not r.get("gist_leak") and r.get("gist_useful", True):   # teacher view: input + its self-explanation
                        tids, tplen = encode(tok, r["q"] + "\n\n[Reading notes]\n" + r["gist"], r["a"], a.max_len)
                        data.append((r.get("task", "data"), ids, plen, tids, tplen))
                    else:
                        data.append((r.get("task", "data"), ids, plen))
            print("data", path, len(rows_), "rows", flush=True)
    if a.replay:   # the body's own answers (selfgen): keeps general text intact
        rep = []
        for l in open(a.replay):   # the self-gen file may still be growing: skip a torn last line
            try: rep.append(json.loads(l))
            except json.JSONDecodeError: pass
        rep = [("rep",) + encode(tok, r["prompt"], r["response"], a.max_len, end=r.get("finish", "stop") == "stop") for r in rep if r.get("response")]
        rng.shuffle(rep); data += rep[: int(len(data) * a.replay_frac / (1 - a.replay_frac))]
    nd = len(data); data = [d for d in data if len(d[1]) - d[2] >= (8 if d[0] in ("gsm", "rep") else 1)]   # answer tokens left after the max_len cut
    print("examples", len(data), "dropped (no answer within max_len)", nd - len(data), flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler(enabled=AMP[0] == torch.float16)   # fp16: dynamic loss scaling (a skipped step on inf grads); bf16: no-op
    os.makedirs(a.out, exist_ok=True); ck = os.path.join(a.out, "state.pt"); step = 0
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev)
        if a.arm == "lora": body.load_state_dict(st["w"], strict=False)
        else:
            tb.core.load_state_dict(st["core"]); tb.gain.load_state_dict(st["gain"])
            if tb.srcemb is not None and "srcemb" in st: tb.srcemb.load_state_dict(st["srcemb"])
        opt.load_state_dict(st["opt"]); step = st["step"]; print("resumed", step, flush=True)
    total = max(1, int(a.epochs * len(data)) // a.accum); rng = random.Random(a.seed + step)
    stop = [False]; import signal; signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    def save():
        st = {"opt": opt.state_dict(), "step": step, "arm": a.arm, "K": a.K, "L": a.L, "mem": a.mem, "mem_p": a.mem_p}
        if a.arm == "lora": st["w"] = {k: v for k, v in body.state_dict().items() if "lora_" in k}
        else:
            st["core"] = tb.core.state_dict(); st["gain"] = tb.gain.state_dict()
            if tb.srcemb is not None: st["srcemb"] = tb.srcemb.state_dict()
        torch.save(st, ck + ".tmp"); os.replace(ck + ".tmp", ck)
    def nll(logits, y): return F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none")
    t0 = time.time(); last = time.time(); run = None; gcorr = []; n_oom = 0
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    while step < total and not stop[0]:
        lr = a.lr * min(1, (step + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total)))
        for g in opt.param_groups: g["lr"] = lr
        lacc = 0.0; exs = [rng.choice(data) for _ in range(a.accum)]; oom = False
        for i in range(0, len(exs), a.mb):
            part = exs[i:i + a.mb]
            try:
                loss, corr = batch_loss(tb, a, part, step < total // 4, 0.1, dev, pad_id)
                scaler.scale(loss * len(part) / len(exs)).backward(); lacc += loss.item() * len(part) / len(exs); gcorr += corr
            except RuntimeError as e:   # a rare very long batch: skip the step instead of dying
                if "out of memory" not in str(e): raise
                oom = True; break
        if oom:
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); n_oom += 1
            print("OOM, step skipped", n_oom, flush=True)
            if n_oom > 20: raise SystemExit("too many OOM steps")
            continue
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step += 1
        run = lacc if run is None else 0.98 * run + 0.02 * lacc
        if step % 25 == 0:
            gc = sum(gcorr[-200:]) / max(1, len(gcorr[-200:]))
            print(f"step {step}/{total} loss {run:.4f} gain-corr {gc:.3f} {(time.time() - t0) / 25:.2f}s/step", flush=True); t0 = time.time()
        if time.time() - last > 300: save(); last = time.time()
    save()
    if stop[0]: print("SIGTERM: saved", flush=True); raise SystemExit(143)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)   # the threshold pass below is cheap to redo; let a cancel stop it
    if a.arm != "lora":   # threshold for "think at the top q of positions", from training answers
        with torch.no_grad():
            g = []
            for src, ids, plen in ([d for d in data if d[0] != "rep"] if a.data else [d for d in data if d[0] == "gsm"])[: a.thr_n]:
                tb(torch.tensor([ids], device=dev), torch.zeros((1, len(ids)), dtype=torch.long, device=dev))
                g.append(tb.gain(tb.last_c.float())[0, plen - 1:, 0].cpu())
            g = torch.cat(g)
            st = torch.load(ck, map_location="cpu"); st["thr"] = {q: g.quantile(1 - q).item() for q in (0.1, 0.3)}; torch.save(st, ck)
            print("thresholds", st["thr"], flush=True)
    open(os.path.join(a.out, "train.done"), "w").write("ok")


def generate(tb, tok, q, mode, max_new, dev):
    from transformers import DynamicCache
    p = prompt_of(tok, q)
    ids = tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
    cache = DynamicCache(config=tb.body.config); tb.reset_decode()
    def k_of(x):
        if mode == "none": return torch.zeros_like(x)
        if mode == "all": return torch.full_like(x, tb.core.K)
        return "policy"
    out = tb(ids, k_of(ids), cache=cache, pos0=0, decoding=True); pos = ids.shape[1]; res = []
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    for _ in range(max_new):
        nt = out.logits[:, -1].argmax(-1, keepdim=True)
        if nt.item() in (eos, tok.eos_token_id): break
        res.append(nt.item())
        out = tb(nt, k_of(nt), cache=cache, pos0=pos, decoding=True); pos += 1
    return tok.decode(res)


def generate_batch(tb, tok, qs, mode, max_new, dev, thr=None):
    """12-31: greedy decode of several prompts at once (left padding, per-row positions, pads masked in the body and the think core).
    Same tokens as generate() row by row (test_batch). mode = one mode or a list (one per row: none / all / policy), so all eval modes of
    the same problems share one batch; thr = per-row threshold list for policy rows (default tb.thr). Returns the decoded answers."""
    if isinstance(mode, list):
        K = tb.core.K; kr = [0 if m == "none" else K if m == "all" else -1 for m in mode]
        if any(x < 0 for x in kr):
            tb._rowthr = torch.tensor([(thr[i] if thr else tb.thr) if kr[i] < 0 else 0.0 for i in range(len(kr))], device=dev)
        krow = torch.tensor(kr, device=dev)[:, None]
        try:
            return _generate_batch(tb, tok, qs, lambda x: krow.expand_as(x).clone(), max_new, dev)
        finally:
            tb._rowthr = None
    def k_of(x):
        if mode == "none": return torch.zeros_like(x)
        if mode == "all": return torch.full_like(x, tb.core.K)
        return "policy"
    return _generate_batch(tb, tok, qs, k_of, max_new, dev)


def _generate_batch(tb, tok, qs, k_of, max_new, dev):
    from transformers import DynamicCache
    ps = [prompt_of(tok, q) for q in qs]
    enc = [tok(p, add_special_tokens=False)["input_ids"] for p in ps]; S = max(map(len, enc)); pad = tok.pad_token_id or 0
    ids = torch.tensor([[pad] * (S - len(e)) + e for e in enc], device=dev)
    attn = torch.tensor([[0] * (S - len(e)) + [1] * len(e) for e in enc], device=dev)
    cache = DynamicCache(config=tb.body.config); tb.reset_decode()
    out = tb(ids, k_of(ids), cache=cache, decoding=True, attn=attn)
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    res = [[] for _ in qs]; done = [False] * len(qs)
    for _ in range(max_new):
        nt = out.logits[:, -1].argmax(-1, keepdim=True)
        for b, t in enumerate(nt[:, 0].tolist()):
            if not done[b]:
                if t in eos: done[b] = True
                else: res[b].append(t)
        if all(done): break
        attn = torch.cat([attn, torch.ones_like(nt)], 1)
        out = tb(nt, k_of(nt), cache=cache, decoding=True, attn=attn)
    return [tok.decode(r) for r in res]


def test_batch(a):
    """batched greedy decode == single-row decode for none / all / policy, with a non-trivial core and the thought memory (fp32)"""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.manual_seed(0); torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(a.body)
    body = AutoModelForCausalLM.from_pretrained(a.body, dtype=torch.float32).eval()
    tb = ThinkBody(body, mem=True).eval()
    with torch.no_grad():
        for p_ in tb.core.parameters(): p_.normal_(0, 0.02)
        for p_ in tb.gain.parameters(): p_.normal_(0, 0.05)
        qs = ["What is 17+25?", "日本の首都はどこですか？", "Sort these numbers: 5 3 9 1", "Calculate 309 using all of these numbers: 6, 61, 94, 4."]
        tb(tok(prompt_of(tok, qs[0]), return_tensors="pt", add_special_tokens=False)["input_ids"], torch.zeros(1, 1, dtype=torch.long))
        g = tb.gain(tb.last_c.float()).squeeze(-1).flatten().sort().values; i_ = int(0.6 * len(g))
        tb.thr = ((g[i_] + g[i_ + 1]) / 2).item()     # midpoint: a threshold equal to some gain makes that decision flip on 1e-7 rounding
        for mode in ("none", "all", "policy"):
            single = [generate(tb, tok, q, mode, a.max_new, "cpu") for q in qs]
            batch = generate_batch(tb, tok, qs, mode, a.max_new, "cpu")
            same = sum(x == y for x, y in zip(single, batch))
            for x, y in zip(single, batch):
                if x != y: print("  differs:", repr(x[:50]), "|", repr(y[:50]))
            print(f"{mode}: batched == single {same}/{len(qs)}", repr(batch[1][:40]), flush=True)
            assert same == len(qs), mode
        # all modes of the same prompts in one batch (eval layout), per-row thresholds
        mixq = qs[:2] * 3; mixm = ["none"] * 2 + ["all"] * 2 + ["policy"] * 2
        mix = generate_batch(tb, tok, mixq, mixm, a.max_new, "cpu", thr=[None] * 4 + [tb.thr] * 2)
        ref = [generate(tb, tok, q, m, a.max_new, "cpu") for q, m in zip(mixq, mixm)]
        print("mixed modes == single", sum(x == y for x, y in zip(mix, ref)), "/", len(ref)); assert mix == ref
    print("test_batch ok")


def evaluate(a):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    dev = a.device; tok = AutoTokenizer.from_pretrained(a.body)
    body = AutoModelForCausalLM.from_pretrained(a.body, dtype=AMP[0]).to(dev).eval()
    st = torch.load(os.path.join(a.out, "state.pt"), map_location=dev) if a.out and os.path.exists(os.path.join(a.out, "state.pt")) else None
    tb = ThinkBody(body, L=a.L, K=st["K"] if st else a.K, mem=bool(st and st.get("mem")), mem_p=st.get("mem_p") if st else None).to(dev).eval()
    if a.base_lora:
        body = attach_base_lora(tb, body, a.base_lora).eval()
    modes = ["none"]
    if st is not None and st.get("arm") == "lora":
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, target_modules=r".*layers\.(1[2-9]|2[0-3])\..*(proj|in_proj_\w+)$")
        tb.body = get_peft_model(body, cfg); tb.body.load_state_dict(st["w"], strict=False)
    elif st is not None:
        # k=0 is the body exactly (self-tested), so "none" for a think arm equals the base run; skipped unless asked
        tb.core.load_state_dict(st["core"]); tb.gain.load_state_dict(st["gain"])
        if "srcemb" in st: tb.enable_src(tok); tb.srcemb.load_state_dict(st["srcemb"]); tb.srcemb.to(dev)
        modes = (["none"] if a.with_none else []) + ["all"] + (["p10", "p30"] if "thr" in st else [])
    rows = gsm_rows("test")[: a.n] if not a.eval_data else eval_rows(a.eval_data, a.n); res = {}; os.makedirs(a.out or ".", exist_ok=True)
    sfx = ""
    if a.nshard > 1:     # 12-31: several batch-1 eval processes share one GPU (each is launch/bandwidth bound) -> rows[shard::nshard]
        rows = rows[a.shard:: a.nshard]; sfx = f".s{a.shard}"
    if a.gen_batch > 1:
        res = eval_batched(a, tb, tok, st, rows, modes, sfx, dev)
        json.dump(res, open(os.path.join(a.out or ".", f"gsm_eval{sfx}.json"), "w"), indent=1); return
    for mode in modes:
        if mode.startswith("p"): tb.thr = st["thr"][int(mode[1:]) / 100]
        fn = os.path.join(a.out or ".", f"gsm_{mode}{sfx}.jsonl"); prev = []
        if os.path.exists(fn):     # resume: keep finished problems (the queue may stop a long eval)
            for l in open(fn):
                try: prev.append(json.loads(l))
                except json.JSONDecodeError: break
        prev = prev[: len(rows)]
        with open(fn, "w") as f:
            for x in prev: f.write(json.dumps(x) + "\n")
        ok = sum(x["ok"] for x in prev); ntok = sum(x.get("ntok", 0) for x in prev); sec = sum(x.get("sec", 0.0) for x in prev)
        with open(fn, "a") as f, torch.no_grad(), torch.autocast(dev.split(":")[0], dtype=AMP[0], enabled=AMP[0] != torch.float32):
            for r in rows[len(prev):]:
                t0 = time.time()
                txt = generate(tb, tok, r["q"], "policy" if mode.startswith("p") else mode, a.max_new, dev)
                if a.eval_data:
                    pred = txt.strip(); hit = norm_ans(pred) == norm_ans(r["gold"])
                else:
                    nums = re.findall(r"-?\d[\d,]*\.?\d*", txt.split("####")[-1]); pred = nums[-1].replace(",", "").rstrip(".") if nums else ""
                    hit = pred == r["gold"] or (pred and r["gold"] and _num(pred) == _num(r["gold"]))
                ok += bool(hit)
                n_ = len(tok(txt)["input_ids"]); dt = time.time() - t0; ntok += n_; sec += dt
                f.write(json.dumps({k_: r[k_] for k_ in ("task", "group", "seed", "size", "idx") if k_ in r} |
                                   {"q": r["q"], "out": txt, "pred": pred, "gold": r["gold"], "ok": bool(hit), "ntok": n_, "sec": dt}) + "\n"); f.flush()
        res[mode] = {"acc": ok / len(rows), "tok_s": ntok / max(sec, 1e-9)}
        if a.eval_data and os.path.exists(RG_PY):    # verifier scores (any valid answer counts), per task and group
            import subprocess
            out_ = subprocess.run([RG_PY, "-I", "-W", "ignore", os.path.join(os.path.dirname(os.path.abspath(__file__)), "rg_make.py"), "score", "--gens", fn],
                                  capture_output=True, text=True).stdout
            try: res[mode]["verified"] = json.loads(out_[out_.index("{"):])
            except ValueError: pass
        print(mode, res[mode], flush=True)
    json.dump(res, open(os.path.join(a.out or ".", f"gsm_eval{sfx}.json"), "w"), indent=1)


RG_PY = os.path.expanduser("~/venvs/rg/bin/python")


def score_row(a, r, txt):
    if a.eval_data:
        pred = txt.strip(); return pred, norm_ans(pred) == norm_ans(r["gold"])
    nums = re.findall(r"-?\d[\d,]*\.?\d*", txt.split("####")[-1]); pred = nums[-1].replace(",", "").rstrip(".") if nums else ""
    return pred, bool(pred == r["gold"] or (pred and r["gold"] and _num(pred) == _num(r["gold"])))


def eval_batched(a, tb, tok, st, rows, modes, sfx, dev):
    """12-31: every mode of a chunk of problems in one batch (gen_batch rows = chunk x modes); same files/fields as the row-by-row eval.
    Resume = the common finished prefix of all mode files. sec/ntok per row = chunk wall time shared by its rows (tok_s = batch throughput)."""
    fns = {m: os.path.join(a.out or ".", f"gsm_{m}{sfx}.jsonl") for m in modes}; prev = {}
    for m, fn in fns.items():
        prev[m] = []
        if os.path.exists(fn):
            for l in open(fn):
                try: prev[m].append(json.loads(l))
                except json.JSONDecodeError: break
    done = min(len(v) for v in prev.values())
    for m, fn in fns.items():
        prev[m] = prev[m][:done]
        with open(fn, "w") as f:
            for x in prev[m]: f.write(json.dumps(x) + "\n")
    thr_of = lambda m: st["thr"][int(m[1:]) / 100] if m.startswith("p") else None
    per = max(1, a.gen_batch // len(modes)); fs = {m: open(fn, "a") for m, fn in fns.items()}
    with torch.no_grad(), torch.autocast(dev.split(":")[0], dtype=AMP[0], enabled=AMP[0] != torch.float32):
        for i in range(done, len(rows), per):
            ch = rows[i: i + per]; t0 = time.time()
            qs = [r["q"] for m in modes for r in ch]; ms = [("policy" if m.startswith("p") else m) for m in modes for r in ch]
            outs = generate_batch(tb, tok, qs, ms, a.max_new, dev, thr=[thr_of(m) for m in modes for r in ch])
            dt = (time.time() - t0) / len(qs)
            for j, (m, r) in enumerate([(m, r) for m in modes for r in ch]):
                txt = outs[j]; pred, hit = score_row(a, r, txt); n_ = len(tok(txt)["input_ids"])
                rec = {k_: r[k_] for k_ in ("task", "group", "seed", "size", "idx") if k_ in r} | \
                      {"q": r["q"], "out": txt, "pred": pred, "gold": r["gold"], "ok": bool(hit), "ntok": n_, "sec": dt}
                fs[m].write(json.dumps(rec) + "\n"); prev[m].append(rec)
            for f in fs.values(): f.flush()
            print(f"{min(i + per, len(rows))}/{len(rows)} rows, {dt * len(qs):.1f}s/chunk", flush=True)
    for f in fs.values(): f.close()
    res = {}
    for m in modes:
        P = prev[m]; res[m] = {"acc": sum(x["ok"] for x in P) / max(len(P), 1), "tok_s": sum(x["ntok"] for x in P) / max(sum(x["sec"] for x in P), 1e-9)}
        if a.eval_data and os.path.exists(RG_PY):
            import subprocess
            out_ = subprocess.run([RG_PY, "-I", "-W", "ignore", os.path.join(os.path.dirname(os.path.abspath(__file__)), "rg_make.py"), "score", "--gens", fns[m]],
                                  capture_output=True, text=True).stdout
            try: res[m]["verified"] = json.loads(out_[out_.index("{"):])
            except ValueError: pass
        print(m, res[m], flush=True)
    return res


def eval_rows(path, n):
    """n rows per task (file order), so every task is in a short eval"""
    out, cnt = [], {}
    for l in open(path):
        r = json.loads(l); t = r.get("task", "?")
        if cnt.get(t, 0) < n:
            out.append(r); cnt[t] = cnt.get(t, 0) + 1
    return out


def norm_ans(x):
    x = re.sub(r"\\boxed\{(.*)\}", r"\1", str(x)).strip().strip("$").strip().rstrip(".")
    return re.sub(r"\s+", " ", x).lower()


def _num(s):
    try: return float(s)
    except ValueError: return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["test", "testcore", "test_batch", "train", "eval"])
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"]); ap.add_argument("--src-emb", action="store_true", help="X-SOURCE source channel (zero-init role embedding on every token)"); ap.add_argument("--gist-distill", type=float, default=0.0, help="X-READEXPLAIN: KL weight to the gist-reading teacher view (rows with 'gist')"); ap.add_argument("--read-aux", type=float, default=0.0, help="weight of the latent self-explanation loss at prompt thoughts (0 = off)"); ap.add_argument("--gain-read", action="store_true", help="single gain target also over prompt positions (think while reading)"); ap.add_argument("--rand-k", action="store_true"); ap.add_argument("--gain-target", default="all", choices=["all", "single"]); ap.add_argument("--gain-m", type=int, default=4)
    ap.add_argument("--arm", default="think", choices=["think", "lora"]); ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--mem", action="store_true"); ap.add_argument("--mem-p", type=int, default=None); ap.add_argument("--init-core"); ap.add_argument("--base-lora"); ap.add_argument("--native", action="store_true"); ap.add_argument("--with-none", action="store_true"); ap.add_argument("--accum", type=int, default=8); ap.add_argument("--mb", type=int, default=4); ap.add_argument("--max-len", type=int, default=640); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", help="answer-only jsonl rows (q, a): path[:max_rows],... (replaces GSM8K unless --with-gsm)")
    ap.add_argument("--with-gsm", action="store_true"); ap.add_argument("--gen-batch", type=int, default=1); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--eval-data", help="jsonl eval rows; --n = rows per task")
    ap.add_argument("--replay"); ap.add_argument("--replay-frac", type=float, default=0.25); ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--out"); ap.add_argument("--n", type=int, default=150); ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--thr-n", type=int, default=400)
    ap.add_argument("--body", default=os.path.expanduser("~/hf/Qwen3.5-0.8B")); ap.add_argument("--L", type=int, default=12)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(); NATIVE[0] = a.native; AMP[0] = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]; {"test": test, "testcore": testcore, "test_batch": test_batch, "train": train, "eval": evaluate}[a.cmd](a)
