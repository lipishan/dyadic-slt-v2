"""eval/persistent_tokens.py (user 2026-12-26): (a)+(b) weights of the learned persistent tokens, (c) attention share
per Qwen layer on persistent tokens / memory / clip / start / earlier target words."""
import os
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)


def test_weight_report_finds_a_planted_word_and_beats_random():
    torch = pytest.importorskip("torch")
    from eval.persistent_tokens import weight_report
    g = torch.Generator().manual_seed(0)
    emb = torch.randn(500, 64, generator=g)
    P0 = torch.randn(3, 64, generator=g) * 0.02
    P = torch.stack([emb[7] * 2, emb[42], torch.randn(64, generator=g)])     # tokens 0/1 = a word, token 2 random
    r = weight_report(P, P0, emb, top=5)
    assert r["closest"][0]["ids"][0] == 7 and r["closest"][1]["ids"][0] == 42
    assert r["top1_cos"][0] > 0.999 and r["top1_cos"][0] > r["random_top1_cos"]["p99"]
    assert r["top1_cos"][2] < r["random_top1_cos"]["p99"] + 0.05               # a random token looks like random
    assert r["numbers"] == 3 * 64 and len(r["moved"]) == 3
    assert weight_report(P0, P0, emb)["moved"] == [0.0, 0.0, 0.0]
    assert abs(r["cos_between"][0][0] - 1) < 1e-5


def test_parts_of_the_input():
    torch = pytest.importorskip("torch")
    from eval.persistent_tokens import part_of
    from model.translator import PERSISTENT, VIDEO
    lay = torch.tensor([PERSISTENT, PERSISTENT, 1, 1, 0, VIDEO, VIDEO])
    p = part_of(lay, 7, 3)
    assert p.tolist() == [0, 0, 1, 1, 1, 2, 2, 3, 4, 4, 4]


def _tiny(tmp_path, **mem):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    import test_memory_retrieve as r
    return r.dataset(tmp_path), r.model("qwen", **mem)


@pytest.mark.parametrize("n_persistent", [4, 0])
def test_attention_shares_match_the_translators_own_attention(tmp_path, n_persistent):
    torch = pytest.importorskip("torch")
    from eval.persistent_tokens import LayerTap, attention_shares
    from model.data import collate
    from model.translator import PERSISTENT, VIDEO
    ds, m = _tiny(tmp_path, n_persistent=n_persistent)
    b = collate([ds[0]])
    with torch.no_grad():
        ref = m.score(b, attentions=True)                       # mean over layers and heads, target rows, prefix cols
    tap = LayerTap(m.decoder.model)
    try:
        s, layout = attention_shares(m, b, tap)
    finally:
        tap.remove()
    assert s.shape == (2, 6)                                    # 2 layers x (5 parts + position 0)
    assert torch.allclose(s[:, :5].sum(1), torch.ones(2), atol=1e-4)     # every row's attention adds up to 1
    a = ref["attn"][0]
    lay = ref["layout"][0]
    mean = s.mean(0)
    assert abs(float(a[:, lay == PERSISTENT].sum(-1).mean()) - float(mean[0])) < 1e-4
    assert abs(float(a[:, lay >= 0].sum(-1).mean()) - float(mean[1])) < 1e-4
    assert abs(float(a[:, lay == VIDEO].sum(-1).mean()) - float(mean[2])) < 1e-4
    assert abs(float(a[:, 0].mean()) - float(mean[5])) < 1e-4
    if n_persistent == 0:
        assert float(mean[0]) == 0.0
    assert "prefix" not in m.__dict__ and "token_logp" not in m.decoder.__dict__   # methods restored
    with torch.no_grad():                                       # and the model still scores as before
        assert torch.allclose(m.score(b)["logp"], ref["logp"], atol=1e-5)


def test_weights_command_on_a_saved_run(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    import json
    import yaml
    from eval import persistent_tokens as pt
    run = tmp_path / "run_s1"
    (run / "best").mkdir(parents=True)
    yaml.safe_dump(dict(model=dict(decoder="qwen", decoder_name="fake/qwen")), open(run / "config.yaml", "w"))
    g = torch.Generator().manual_seed(3)
    emb = torch.randn(50, 16, generator=g)
    P0 = torch.randn(4, 16, generator=g) * 0.02
    P = P0 + 0.1 * torch.randn(4, 16, generator=g)
    torch.save(dict(state={"memory.persistent": P, "type_emb.weight": torch.zeros(2, 16)}), run / "best" / "model.pt")
    torch.save({"memory.persistent": P0}, run / "memory_init.pt")
    open(run / "memory_log.jsonl", "w").write(json.dumps(dict(epoch=1, step=10, weight_change={"persistent": 0.5})) + "\n")
    open(run / "log.jsonl", "w").write(json.dumps(dict(epoch=1, valid_nll=2.0)) + "\n")

    class FakeQwen:
        def get_input_embeddings(self):
            return torch.nn.Embedding.from_pretrained(emb)

    class FakeTok:
        def decode(self, ids):
            return f"w{ids[0]}"
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: FakeQwen())
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTok())
    pt.main(["weights", "--run", str(run), "--top", "3"])
    out = json.load(open(run / "persistent_weights_best.json"))
    assert out["best_epoch"] == 1 and out["epoch_changes"] == [[1, {"persistent": 0.5}]]
    assert len(out["tokens"]["moved"]) == 4 and all(x > 0 for x in out["tokens"]["moved"])
    assert out["as_received"]["closest"][0]["words"][0].startswith("w")
    assert "4 persistent tokens x 16 numbers = 64 learned numbers" in capsys.readouterr().out
