"""v4 core invariants: chunked delta rule == recurrent, left padding is exact, state continuation == one pass,
chunked CE == full CE, low-rank state reconstruction at full rank is exact."""
import torch
import torch.nn.functional as F

from iyafai.v4.layers import gated_delta_chunk, gated_delta_recurrent, DeltaLayer, AttnLayer
from iyafai.v4.core import Core, CoreConfig, chunked_ce, lowrank_state, fast_state


def _core():
    torch.manual_seed(0)
    return Core(CoreConfig(vocab=50, d=32, heads=2, prelude="DD", core="AD", coda="D")).eval()


def test_chunk_matches_recurrent():
    torch.manual_seed(0)
    B, H, T, D = 2, 2, 70, 8
    q = F.normalize(torch.randn(B, H, T, D), dim=-1); k = F.normalize(torch.randn(B, H, T, D), dim=-1)
    v = torch.randn(B, H, T, D); g = -torch.rand(B, H, T); b = torch.rand(B, H, T); S0 = torch.randn(B, H, D, D)
    o1, s1 = gated_delta_recurrent(q, k, v, g, b, S0)
    o2, s2 = gated_delta_chunk(q, k, v, g, b, S0, C=16)
    assert torch.allclose(o1, o2, atol=1e-4) and torch.allclose(s1, s2, atol=1e-4)


def test_padding_and_continuation():
    m = _core()
    x = torch.randint(1, 50, (2, 20))
    h = m.hidden(x)
    xp = torch.cat([torch.zeros(2, 5, dtype=torch.long), x], 1)
    assert torch.allclose(m.hidden(xp, valid=xp > 0)[:, 5:], h, atol=1e-4)
    h1, st = m.hidden(x[:, :12], return_state=True)
    assert torch.allclose(torch.cat([h1, m.hidden(x[:, 12:], state=st)], 1), h, atol=1e-4)
    assert torch.equal(m.generate(x, 4), m.generate(xp, 4, valid=xp > 0))


def test_chunked_ce():
    m = _core()
    x = torch.randint(1, 50, (2, 30)); w = torch.rand(2, 29)
    h = m.hidden(x[:, :-1])
    full = (F.cross_entropy(m.logits(h).reshape(-1, 50), x[:, 1:].reshape(-1), reduction="none") * w.reshape(-1)).sum() / w.sum()
    assert torch.allclose(chunked_ce(m, h, x[:, 1:], w, chunk=7), full, atol=1e-5)


def test_lowrank_full_rank_exact():
    m = _core()
    _, st = m.hidden(torch.randint(1, 50, (1, 10)), return_state=True)
    fs = fast_state(st)
    lr = lowrank_state(fs, 16)
    for k in fs:
        assert torch.allclose(fs[k]["S"], lr[k]["S"], atol=1e-4)


def test_memstore_roundtrip(tmp_path):
    from iyafai.v4.memstore import MemStore, pack_state, unpack_state
    m = _core()
    _, st = m.hidden(torch.randint(1, 50, (1, 10)), return_state=True)
    fs = fast_state(st)
    ms = MemStore(str(tmp_path / "mem"), 8)
    for t in range(3):
        ms.add(torch.randn(8), pack_state(fs, rank=None if t else 4), text=f"doc{t}", topic=t % 2)
    ids, _ = ms.search(ms.keys[2], k=1)
    assert ids == [2]
    back = unpack_state(MemStore(str(tmp_path / "mem"), 8).load([1])[0])
    for k in fs:
        assert torch.allclose(back[k]["S"], fs[k]["S"].float(), atol=1e-2)
    assert len(ms.load_topic(0)[0]) == 2
