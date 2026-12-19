import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model.encoder import Adapter, LayerMix  # noqa: E402
from model.memory import Memory  # noqa: E402
from model.state_cores import make_core  # noqa: E402

D = 16
CORES = ["mts", "mamba", "gru", "titans"]


def batch(E=3, P=4, n_entries=(3, 1, 0), seed=0):
    g = torch.Generator().manual_seed(seed)
    B = len(n_entries)
    mem = torch.randn(B, E, 12, P, D, generator=g)
    mem_mask = torch.tensor([[j < n for j in range(E)] for n in n_entries])
    piece = mem_mask.unsqueeze(-1).expand(B, E, P).clone()
    piece[0, 1, 2:] = False                                              # a short turn with 2 pieces
    rel = torch.tensor([[0, 1, 0]] * B)[:, :E]
    dist = torch.tensor([[0, 1, 2]] * B)[:, :E]
    return dict(mem=mem, mem_piece_mask=piece, mem_mask=mem_mask, rel=rel, dist=dist)


def make(**kw):
    torch.manual_seed(0)
    kw.setdefault("state", "gru")
    return Memory(LayerMix(12), Adapter(D, D, 0.0), d_model=D, **kw).eval()


def test_shapes_order_and_masks():
    m = make(n_persistent=2)
    tok, mask, info = m(**batch())
    assert tok.shape == (3, 2 + 1 + 3, D)                               # [persistent 2][state 1][bank 3]
    assert mask.tolist() == [[True] * 6, [True, True, True, False, False, True], [True, True, False, False, False, False]]
    attn = info["piece_attn"]
    assert torch.isfinite(tok).all() and attn.shape == (3, 3, 4)
    assert attn[0, 1, 2:].abs().sum() == 0 and torch.allclose(attn[0, 1].sum(), torch.tensor(1.0))


@pytest.mark.parametrize("core", CORES)
def test_every_core_ignores_padding(core):
    m = make(state=core)
    b = batch(n_entries=(1, 2, 0))
    tok, _, _ = m(**b)
    b2 = {k: v[:, :2] for k, v in b.items()}                            # fewer padded entries
    tok2, _, _ = m(**b2)
    assert torch.allclose(tok[:, 4], tok2[:, 4], atol=1e-5)             # state token
    assert tok[2, 4].abs().sum() == 0                                   # no memory -> zero state


@pytest.mark.parametrize("core", CORES)
def test_every_core_depends_on_turn_order_and_trains(core):
    m = make(state=core, n_persistent=0, use_bank=False)
    b = batch(n_entries=(3, 3, 3))
    a = m(**b)[0][:, 0]
    b2 = dict(b, mem=b["mem"].flip(1))
    assert not torch.allclose(a, m(**b2)[0][:, 0], atol=1e-5)
    m.train()
    m(**b)[0].sum().backward()
    assert m.mix.w.grad.abs().sum() > 0
    assert all(p.grad is not None for p in m.core.parameters() if p.requires_grad)


@pytest.mark.parametrize("core", CORES)
def test_oldest_turn_still_reaches_the_summary_at_init(core):
    """DyMem v1 sanity check [5]: change only the OLDEST of 30 turns; the summary must move. Prints the size."""
    torch.manual_seed(0)
    c = make_core(core, D).eval()
    u = torch.randn(4, 30, D)
    n = torch.full((4,), 30)
    with torch.no_grad():
        a, _ = c(u, n)
        u2 = u.clone()
        u2[:, 0] = torch.randn(4, D)
        b, _ = c(u2, n)
    change = ((a - b).norm(dim=-1) / a.norm(dim=-1)).mean().item()
    print(f"{core}: relative change from the oldest of 30 turns = {change:.2e}")
    assert change > 0 and change == change


def test_state_sees_all_turns_but_bank_is_capped():
    m = make(bank_cap=1, n_persistent=0)
    b = batch(n_entries=(3, 3, 3))
    tok, mask, _ = m(**b)
    assert mask[0].tolist() == [True, False, False, True]               # state + only the nearest bank entry
    full = make(bank_cap=None, n_persistent=0)
    assert torch.allclose(tok[:, 0], full(**b)[0][:, 0], atol=1e-6)     # same state either way


def test_titans_surprise_per_entry_nearest_first():
    m = make(state="titans")
    _, _, info = m(**batch(n_entries=(3, 1, 0)))
    s = info["surprise"]
    assert s.shape == (3, 3) and (s[0] > 0).all() and s[1, 1:].abs().sum() == 0 and s[2].abs().sum() == 0


def test_entry_dropout_only_in_training():
    m = make(entry_dropout=0.99)
    b = batch(n_entries=(3, 3, 3))
    assert m(**b)[1].sum() == make()(**b)[1].sum()                      # eval: nothing dropped
    m.train()
    torch.manual_seed(1)
    assert m(**b)[1][:, 4:].sum() < 9                                   # bank entries dropped


def test_text_content_options():
    emb = torch.nn.Embedding(50, 8)
    ids = torch.randint(1, 50, (3, 3, 5))
    tmask = torch.ones(3, 3, 5, dtype=torch.bool)
    b = dict(batch(), mem_text_ids=ids, mem_text_mask=tmask)
    for content in ("video+text", "text"):
        m = make(content=content, text_embed=emb, text_dim=8)
        tok, mask, _ = m(**b)
        assert tok.shape == (3, 4 + 1 + 3, D) and torch.isfinite(tok).all()
    assert "text_embed" not in dict(make(content="text", text_embed=emb, text_dim=8).named_modules())
    with pytest.raises(ValueError):
        make(content="text")
    with pytest.raises(ValueError):
        make(content="text", text_embed=emb, text_dim=8)(**batch())


def test_ablations():
    tok, mask, _ = make(state="none", n_persistent=0)(**batch())
    assert tok.shape[1] == 3
    with pytest.raises(ValueError):
        make(state="none", use_bank=False)
    with pytest.raises(ValueError):
        make(state="lstm")
    empty = {k: v[:, :0] for k, v in batch().items()}
    tok, mask, _ = make(n_persistent=2)(**empty)
    assert tok.shape == (3, 2, D) and mask.all()


def test_k_queries_give_k_tokens_per_entry_in_order_and_ignore_padding():
    """n_queries K (2026-12-18): K bank tokens per entry, side by side, farthest entry first; padding changes nothing."""
    m = make(n_persistent=2, n_queries=3)
    b = batch()
    tok, mask, info = m(**b)
    E = b["mem_mask"].shape[1]
    assert tok.shape == (3, 2 + 1 + 3 * E, D) and info["entry_vectors"].shape == (3, E, D)
    assert mask[:, 3:].tolist() == [[x for x in row.flip(0).tolist() for _ in range(3)] for row in b["mem_mask"]]
    assert info["piece_attn"].shape == b["mem_piece_mask"].shape
    k1 = make(n_persistent=2)
    assert k1(**b)[0].shape == (3, 2 + 1 + E, D) and k1.pool.q.dim() == 1      # K = 1: earlier checkpoints still load
    b2 = batch(n_entries=(1, 2, 0))
    t1, m1, _ = m(**b2)
    t2, m2, _ = m(**{k: v[:, :2] for k, v in b2.items()})
    assert torch.allclose(t1[m1], t2[m2], atol=1e-5)
