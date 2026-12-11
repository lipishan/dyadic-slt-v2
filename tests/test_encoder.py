import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model.encoder import LayerMix, VideoEncoder, load_shubert  # noqa: E402

REPO = os.environ.get("SHUBERT_REPO", os.path.join(os.path.dirname(__file__), "..", "third_party", "SHuBERT"))


def test_layer_mix_starts_as_average_and_shapes():
    x = torch.randn(2, 12, 7, 768)
    mix = LayerMix(12)
    assert torch.allclose(mix(x), x.mean(1), atol=1e-5)
    enc = VideoEncoder("features", d_model=512)
    mask = torch.tensor([[True] * 7, [True] * 4 + [False] * 3])
    y, m = enc(mask, features=x)
    assert y.shape == (2, 7, 512) and torch.all(y[1, 4:] == 0)


@pytest.mark.skipif(not os.path.isdir(os.path.join(REPO, "fairseq")), reason="SHuBERT code not in third_party/")
def test_streams_mode_matches_the_official_extraction():
    """Trainable SHuBERT gives the same layers as shubert_inference.py for one clip (batch of 1, no padding)."""
    torch.manual_seed(0)
    sh = load_shubert(REPO).eval()
    T = 20
    face, lh, rh, body = torch.randn(T, 384), torch.randn(T, 384), torch.randn(T, 384), torch.randn(T, 14)
    z = torch.zeros(T, 1)
    src = [{"face": face, "left_hand": lh, "right_hand": rh, "body_posture": body,
            "label_face": z, "label_left_hand": z, "label_right_hand": z, "label_body_posture": z}]
    with torch.no_grad():
        r = sh.extract_features(src, padding_mask=None, kmeans_labels=None, mask=False)
        official = torch.stack([lr[-1].squeeze(1) for lr in r["layer_results"]])      # (12, T, 768), as saved
        enc = VideoEncoder("streams", shubert=sh).eval()
        ours = enc.streams(face[None], lh[None], rh[None], body[None], torch.ones(1, T, dtype=torch.bool))
    assert ours.shape == (1, 12, T, 768) and torch.allclose(ours[0], official, atol=1e-5)
    y, _ = enc(torch.ones(1, T, dtype=torch.bool), face=face[None], left_hand=lh[None], right_hand=rh[None], body=body[None])
    assert y.shape == (1, T, 768)


@pytest.mark.skipif(not os.path.isdir(os.path.join(REPO, "fairseq")), reason="SHuBERT code not in third_party/")
def test_padding_does_not_change_a_short_clip():
    from model.encoder import SHuBERTStreams
    torch.manual_seed(0)
    s = SHuBERTStreams(load_shubert(REPO)).eval()
    x = [torch.randn(2, 20, d) for d in (384, 384, 384, 14)]
    mask = torch.ones(2, 20, dtype=torch.bool)
    mask[1, 12:] = False
    with torch.no_grad():
        both = s(*x, mask)
        alone = s(*[t[1:2, :12] for t in x], torch.ones(1, 12, dtype=torch.bool))
    assert torch.allclose(both[1, :, :12], alone[0], atol=1e-4)
