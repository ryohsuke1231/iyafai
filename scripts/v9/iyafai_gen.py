"""Reference decoder of the integrated model (INTEGRATION_2026-12-29 §2): body + think core (I3) + draft head (I2).

Greedy speculative decoding with interrupt-think:
  1. the draft head proposes d1..dD from the last body state (chain: its own hidden and draft fed back)
  2. the body verifies [x_last, d1..dD] in one parallel pass; inside it the think core runs at the positions its decision picks
     (decided from the layer-12 context, causal, so a position decides the same in a block as alone)
  3. accept the longest prefix where the draft equals the body's greedy token, plus the body's own next token
  4. roll the caches back (body KV + gated-delta states + think-core KV) and replay the accepted block
Output must equal plain greedy decoding with the same think policy, token for token (test()). This is a correctness
reference in PyTorch (step 4 replays, so it is not fast); the K6 runtime is a separate piece of work (INTEGRATION §3 I6).

  python scripts/v9/iyafai_gen.py test
"""
import argparse, copy, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from think_body import ThinkBody          # noqa: E402
from mtp_draft import MtpDraft            # noqa: E402


class Decoder:
    def __init__(s, tb, hd, eos):
        s.tb, s.hd, s.eos = tb, hd, set(eos)

    def _fwd(s, ids, cache, pos0, mode):
        k = None if mode is None else ("policy" if mode == "policy" else torch.full_like(ids, s.tb.core.K) if mode == "all" else torch.zeros_like(ids))
        s.tb._k = k; s.tb._decoding = True
        s.tb._pos = (torch.arange(ids.shape[1]) + pos0)[None].expand(ids.shape[0], -1)
        try:
            out = s.tb.body(input_ids=ids, past_key_values=cache, use_cache=True, output_hidden_states=True)
        finally:
            s.tb._k = None
        return out.logits, out.hidden_states[-1]

    def plain(s, prompt_ids, max_new, mode="policy"):
        from transformers import DynamicCache
        cache = DynamicCache(config=s.tb.body.config); s.tb.reset_decode()
        lg, _ = s._fwd(prompt_ids, cache, 0, mode); pos = prompt_ids.shape[1]; out = []
        for _ in range(max_new):
            t = int(lg[0, -1].argmax()); out.append(t)
            if t in s.eos: break
            lg, _ = s._fwd(torch.tensor([[t]]), cache, pos, mode); pos += 1
        return out, {"body_passes": len(out)}

    def _draft(s, H, toks, depth):
        """H [1,T,d] body hidden of all processed positions, toks [1,T+1] tokens incl. the newest; drafts for after toks[-1]"""
        T = H.shape[1]; h = H; tin = toks[:, 1:T + 1]; pos = torch.arange(T)[None]; d = []
        for j in range(depth):
            dl, g = s.hd(h, tin, pos)
            nt = dl[0, -1].argmax().item(); d.append(nt)
            h = g; tin = torch.cat([tin[:, 1:], torch.tensor([[nt]])], 1); pos = pos + 1   # chain: own hidden, own draft
        return d

    def spec(s, prompt_ids, max_new, depth=3, mode="policy"):
        from transformers import DynamicCache
        cache = DynamicCache(config=s.tb.body.config); s.tb.reset_decode()
        lg, H = s._fwd(prompt_ids, cache, 0, mode); pos = prompt_ids.shape[1]
        toks = prompt_ids.clone(); out = []; passes = 1; acc_hist = []
        nxt = int(lg[0, -1].argmax())
        while len(out) < max_new:
            out.append(nxt); toks = torch.cat([toks, torch.tensor([[nxt]])], 1)
            if nxt in s.eos or len(out) >= max_new: break
            drafts = s._draft(H, toks, depth)
            block = torch.tensor([[nxt] + drafts])
            snap = (copy.deepcopy(cache), copy.deepcopy(s.tb._past))
            vlg, vH = s._fwd(block, cache, pos, mode); passes += 1
            greedy = vlg[0].argmax(-1).tolist()          # greedy token after each block position
            m = 0
            while m < depth and drafts[m] == greedy[m] and drafts[m] not in s.eos and len(out) + m + 1 < max_new:
                m += 1
            acc_hist.append(m)
            accepted = drafts[:m]
            # roll back and replay exactly the kept positions (nxt + accepted drafts)
            cache, s.tb._past = snap
            keep = torch.tensor([[nxt] + accepted])
            lg, kH = s._fwd(keep, cache, pos, mode)
            H = torch.cat([H, kH], 1); pos += keep.shape[1]
            for t in accepted:
                out.append(t)
            toks = torch.cat([toks, torch.tensor([accepted], dtype=toks.dtype)], 1) if accepted else toks
            nxt = int(lg[0, -1].argmax())
            if any(t in s.eos for t in accepted): break
        return out[:max_new], {"body_passes": passes, "accepted_per_pass": sum(acc_hist) / max(1, len(acc_hist))}


def test(a):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.manual_seed(0); torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(a.body)
    body = AutoModelForCausalLM.from_pretrained(a.body, dtype=torch.float32).eval()
    tb = ThinkBody(body, mem=a.mem).eval(); hd = MtpDraft(body).load_official(a.body).eval()
    with torch.no_grad():
        for p in tb.core.parameters(): p.normal_(0, 0.02)       # a non-trivial core, so thinking changes outputs
        for p in tb.gain.parameters(): p.normal_(0, 0.05)
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    dec = Decoder(tb, hd, eos)
    prompts = ["Explain in two sentences why the sky is blue.", "日本の首都について一文で説明してください。", "Write a bash command that counts the lines of a.txt."]
    with torch.no_grad():
        for p in prompts:
            ids = tok(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False),
                      return_tensors="pt", add_special_tokens=False)["input_ids"]
            c = tb.last_c
            tb(ids, torch.zeros_like(ids)); g = tb.gain(tb.last_c.float()).squeeze(-1)
            tb.thr = g.quantile(0.7).item()                       # ~30% of positions think
            base, _ = dec.plain(ids, a.max_new, "none")
            pl, st0 = dec.plain(ids, a.max_new, "policy")
            sp, st = dec.spec(ids, a.max_new, a.depth, "policy")
            print(repr(tok.decode(pl)[:70]))
            print(f"  thinking changed the text: {pl != base}; spec == plain: {sp == pl}; body passes {st0['body_passes']} -> {st['body_passes']},"
                  f" accepted drafts/pass {st['accepted_per_pass']:.2f}", flush=True)
            assert sp == pl, "speculative + think decoding must equal plain greedy with the same policy"
    print("iyafai_gen tests ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["test"])
    ap.add_argument("--body", default=os.path.expanduser("~/hf/Qwen3.5-0.8B")); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=40); ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--mem", action="store_true", help="core with the I3c thought memory (rollback must restore it too)")
    a = ap.parse_args(); {"test": test}[a.cmd](a)
