import torch
from iyafai.model import IyafaiConfig, IyafaiModel
from iyafai.store import ValueStore


def _model(**kw):
    torch.manual_seed(0)
    cfg = IyafaiConfig(patch=4, d_local=32, d=64, heads=4, window=16, r_fixed=3, **kw)
    m = IyafaiModel(cfg).eval()
    if m.mem is not None:
        m.mem.store = ValueStore(m.mem.slots, m.mem.rdim)
        torch.nn.init.normal_(m.mem.out.weight, std=0.05)   # memory starts silent; make it matter here
    return m


def _check(m):
    P = m.cfg.patch
    x = torch.randint(0, 256, (2, 12 * P))
    with torch.no_grad():
        pe = m.encode(x)
        g_full = m.core_forward(pe, 3)
        caches = m.new_caches(3)
        g1 = m.feed(caches, x[:, : 5 * P], 3)
        gs = [m.feed(caches, x[:, i * P:(i + 1) * P], 3) for i in range(5, 12)]
    assert torch.allclose(g_full[:, 4], g1, atol=1e-4)
    for k, g in enumerate(gs):
        assert torch.allclose(g_full[:, 5 + k], g, atol=1e-4), k


def test_incremental_matches_parallel():
    _check(_model())


def test_incremental_with_memory_and_window():
    _check(_model(mem_sqrt=16, mem_topk=4, mem_kdim=16))


def test_ssd_store_roundtrip(tmp_path):
    s = ValueStore(256, 8, tmp_path / "m")
    idx = torch.tensor([1, 5, 9])
    before = s.gather(idx).clone()
    s.update(idx, torch.ones(3, 8), lr=0.1)
    after = s.gather(idx)
    assert torch.all(after < before)
    s.flush()
    s2 = ValueStore(256, 8, tmp_path / "m")
    assert torch.allclose(s2.gather(idx), after)


def test_session_emit_matches_teacher_forcing():
    """Greedy bytes from the cached local decoder == argmax of decode_logits."""
    from iyafai.generate import Session
    m = _model()
    P = m.cfg.patch
    s = Session(m, think=3)
    s.push(bytes(range(65, 65 + 3 * P)))
    out = s._emit(b"", temperature=0, top_p=1.0)
    with torch.no_grad():
        tgt = torch.tensor([list(out)])
        logits = m.decode_logits(s.g[:, None], tgt[:, None])[0, 0]
        logits[:, 0] = -1e9
    assert bytes(logits.argmax(-1).tolist()) == out


def test_incremental_new_core_options():
    """Complex phase core, workspace slots, step embedding, delta-rule layer, PEER memory."""
    _check(_model(complex_core=1, slots=2, step_emb=1, delta_layers=1, halt=1,
                  mem_sqrt=16, mem_topk=4, mem_kdim=16, mem_peer=1, mem_vdim=64))


def test_incremental_complex2():
    """complex_core=2 (residual state + phase state); zproj randomised so the phase path is exercised."""
    m = _model(complex_core=2)
    torch.nn.init.normal_(m.zproj.weight, std=0.1)
    _check(m)


def test_incremental_phase_attn():
    """Phase-synchrony attention in the core (angles from the thought state)."""
    m = _model(phase_attn=1)
    torch.nn.init.normal_(m.core.attn.phase.weight, std=0.3)
    _check(m)


def test_session_emit_with_decoder_context():
    """dec_ctx: cached decoder with the preceding bytes == teacher-forced decode_logits with ctx."""
    from iyafai.generate import Session
    m = _model(dec_ctx=3)
    torch.nn.init.normal_(m.ctx_pos, std=0.5)
    P = m.cfg.patch
    s = Session(m, think=3)
    data = bytes(range(65, 65 + 3 * P))
    s.push(data)
    out = s._emit(b"", temperature=0, top_p=1.0)
    with torch.no_grad():
        tgt = torch.tensor([list(out)])
        ctx = torch.tensor([[list(data[-3:])]])
        logits = m.decode_logits(s.g[:, None], tgt[:, None], ctx)[0, 0]
        logits[:, 0] = -1e9
        assert bytes(logits.argmax(-1).tolist()) == out
        g = m.emit_patch(s.g, greedy=True, ban={0}, ctx=ctx[:, 0])
    assert bytes(g[0].tolist()) == out


def test_silent_steps_exact_and_causal():
    """Silent steps: positions before the first marked patch are unchanged; the marked patch's readout
    equals running the K steps one at a time through the incremental core."""
    m = _model(silent=2)
    torch.nn.init.normal_(m.silent_out.weight, std=0.05)   # non-zero so the residual path is tested
    P = m.cfg.patch
    x = torch.randint(1, 256, (1, 6 * P))
    with torch.no_grad():
        pe = m.encode(x)
        plain = m.core_forward(pe, 3)
        out = m.silent_core(pe, 3, [2])
        assert torch.allclose(out[:, :2], plain[:, :2], atol=1e-5)
        # sequential reference: feed patches 0..2, then each step's input = silent_e[k] + silent_in(prev readout)
        seq = m.core_forward(pe[:, :3], 3)
        g = g0 = seq[:, -1:]
        e = pe[:, :3]
        for k in range(2):
            e = torch.cat([e, m.silent_e[k][None, None] + m.silent_in(g)], 1)
            g = m.core_forward(e, 3)[:, -1:]
        assert torch.allclose(out[:, 2:3], g0 + m.silent_out(g), atol=1e-5)


def test_codecs_roundtrip_and_alignment():
    from iyafai import codec as C
    t = "Hello 日本語のテスト🙂 abc\n<|user|>\nこんにちは"
    for c in (C.Codec(8), C.PadCodec(8), C.K2Codec(8, list("のはをにがでとたしてい日本"))):
        for pos in (0, 3, 7):
            e = c.encode(t, pos)
            assert c.decode(e)[0] == t
            if c.name != "utf8":   # no character straddles a patch boundary
                q = pos
                for ch in t:
                    code = c.encode(ch, q)
                    n = len(code.lstrip(bytes([C.PAD])))
                    q += len(code)
                    assert (q - n) // 8 == (q - 1) // 8
            s, rest = "", b""
            for i in range(0, len(e), 5):
                x, rest = c.decode(rest + e[i:i + 5], final=False); s += x
            assert s + c.decode(rest)[0] == t
