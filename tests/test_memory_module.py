import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model.encoder import Adapter, LayerMix  # noqa: E402
from model.memory import Memory  # noqa: E402

D = 16


def batch(E=3, P=4, n_entries=(3, 1, 0), seed=0):
    g = torch.Generator().manual_seed(seed)
    B = len(n_entries)
    mem = torch.randn(B, E, 12, P, D, generator=g)
    mem_mask = torch.tensor([[j < n for j in range(E)] for n in n_entries])
    piece = mem_mask.unsqueeze(-1).expand(B, E, P).clone()
    piece[0, 1, 2:] = False                                              # a short turn with 2 pieces
    rel = torch.tensor([[0, 1, 0]] * B)
    dist = torch.tensor([[0, 1, 2]] * B)
    return dict(mem=mem, mem_piece_mask=piece, mem_mask=mem_mask, rel=rel, dist=dist)


def make(**kw):
    torch.manual_seed(0)
    return Memory(LayerMix(12), Adapter(D, D, 0.0), d_model=D, **kw).eval()


def test_shapes_order_and_masks():
    m = make(n_persistent=2)
    tok, mask, attn = m(**batch())
    assert tok.shape == (3, 2 + 1 + 3, D)                               # [persistent 2][state 1][bank 3]
    assert mask.tolist() == [[True] * 6, [True, True, True, False, False, True], [True, True, False, False, False, False]]
    assert torch.isfinite(tok).all() and attn.shape == (3, 3, 4)
    assert attn[0, 1, 2:].abs().sum() == 0 and torch.allclose(attn[0, 1].sum(), torch.tensor(1.0))


def test_padding_and_extra_empty_entries_change_nothing():
    m = make()
    b = batch(n_entries=(1, 1, 1))
    tok, mask, _ = m(**b)
    b2 = {k: v[:, :1] for k, v in b.items()}                            # same row without the padded entries
    tok2, mask2, _ = m(**b2)
    state, state2 = tok[:, 4], tok2[:, 4]
    assert torch.allclose(state, state2, atol=1e-5)
    assert torch.allclose(tok[:, -1], tok2[:, -1], atol=1e-5)           # nearest entry sits last in both


def test_state_sees_all_turns_but_bank_is_capped():
    m = make(bank_cap=1, n_persistent=0)
    tok, mask, _ = m(**batch(n_entries=(3, 3, 3)))
    assert mask[0].tolist() == [True, False, False, True]               # state + only the nearest bank entry
    full = make(bank_cap=None, n_persistent=0)
    b = batch(n_entries=(3, 3, 3))
    assert torch.allclose(tok[:, 0], full(**b)[0][:, 0], atol=1e-6)     # same state either way


def test_state_depends_on_turn_order():
    m = make(n_persistent=0, use_bank=False)
    b = batch(n_entries=(3, 3, 3))
    a = m(**b)[0][:, 0]
    b["mem"] = b["mem"].flip(1)
    assert not torch.allclose(a, m(**b)[0][:, 0], atol=1e-4)


def test_ablations_and_unbuilt_options():
    tok, mask, _ = make(state="none", n_persistent=0)(**batch())
    assert tok.shape[1] == 3
    with pytest.raises(NotImplementedError):
        make(state="mts")
    with pytest.raises(ValueError):
        make(state="none", use_bank=False)
    empty = {k: v[:, :0] for k, v in batch().items()}
    tok, mask, _ = make(n_persistent=2)(**empty)
    assert tok.shape == (3, 2, D) and mask.all()


def test_gradients_reach_layer_mix_and_adapter():
    m = make().train()
    tok, mask, _ = m(**batch())
    (tok * mask.unsqueeze(-1)).sum().backward()
    assert m.mix.w.grad.abs().sum() > 0 and m.persistent.grad is not None and m.gru.weight_ih_l0.grad is not None
