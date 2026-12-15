import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
REPO = os.environ.get("SHUBERT_REPO", os.path.join(os.path.dirname(__file__), "..", "third_party", "SHuBERT"))


@pytest.mark.skipif(not os.path.isdir(os.path.join(REPO, "fairseq")), reason="SHuBERT code not in third_party/")
def test_stage1_checkpoint_reextracts_exactly_what_the_encoder_computes(tmp_path):
    import features.index_features as ix
    import features.reextract_shubert as rx
    from model.encoder import SHuBERTStreams, load_shubert
    torch.manual_seed(0)
    sh = load_shubert(REPO)
    with torch.no_grad():
        for p in sh.parameters():
            p.add_(0.01 * torch.randn_like(p))                       # "fine-tuned"
    torch.save(dict(state={rx.PREFIX + k: v for k, v in sh.state_dict().items()}), tmp_path / "model.pt")
    files = dict(face=("face_feats", "U_face.npy", (9, 384)), hand1=("hand_feats", "U_hand1.npy", (9, 384)),
                 hand2=("hand_feats", "U_hand2.npy", (9, 384)), body=("body_feats", "U_pose.npy", (9, 7, 2)))
    x = []
    for sub, name, shape in files.values():
        (tmp_path / sub).mkdir(exist_ok=True)
        a = np.random.randn(*shape).astype("float32")
        np.save(tmp_path / sub / name, a)
        x.append(torch.from_numpy(a.reshape(9, -1)).unsqueeze(0))
    ix.main(["--dir", str(tmp_path), "--kind", "streams"])
    rx.main(["--ckpt", str(tmp_path / "model.pt"), "--streams", str(tmp_path / "streams.csv"), "--out",
             str(tmp_path / "out"), "--repo", REPO, "--device", "cpu"])
    y = np.load(tmp_path / "out" / "shubert_feats" / "U.npy")
    with torch.no_grad():
        ref = SHuBERTStreams(sh).eval()(*x, torch.ones(1, 9, dtype=torch.bool))[0].numpy()
    assert y.shape == (12, 9, 768) and np.abs(y - ref).max() < 1e-5


@pytest.mark.skipif(not os.path.isdir(os.path.join(REPO, "fairseq")), reason="SHuBERT code not in third_party/")
def test_shubert_loading_is_checked(tmp_path, capsys):
    from model.encoder import load_shubert
    torch.manual_seed(0)
    m = load_shubert(REPO)
    torch.save({"model": m.state_dict()}, tmp_path / "ok.pt")
    loaded = load_shubert(REPO, str(tmp_path / "ok.pt"))
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), loaded.state_dict().values()))
    assert " 0 missing" in capsys.readouterr().out
    sd = m.state_dict()
    sd.pop(next(iter(sd)))
    torch.save({"model": sd}, tmp_path / "bad.pt")
    with pytest.raises(RuntimeError):
        load_shubert(REPO, str(tmp_path / "bad.pt"))
    renamed = {"encoder_wrapper." + k: v for k, v in m.state_dict().items()}       # names that do not match
    torch.save({"model": renamed}, tmp_path / "renamed.pt")
    with pytest.raises(RuntimeError):
        load_shubert(REPO, str(tmp_path / "renamed.pt"))
