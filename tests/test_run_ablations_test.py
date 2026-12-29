"""eval/run_ablations_test.py (all ablation models on test) and evaluate.py for every kind of ablation model, with a
long segment that is cut at pauses."""
import json
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))


def fake_run(d, hyps):
    os.makedirs(d / "best")
    (d / "log.jsonl").write_text(json.dumps(dict(valid_nll=2.0)) + "\n")
    if hyps is None:
        return
    os.makedirs(d / "eval_test")
    ids = ["A__1", "A__2", "B__1", "B__2"]
    pd.DataFrame(dict(id=ids, video=[i[0] for i in ids], ref=["the dog ran home today"] * 4, hyp=hyps, seconds=1.0,
                      n_entries=1, ntok=5, logp=[-5.0, -6, -7, -8])).to_csv(d / "eval_test" / "units.csv", index=False)
    (d / "eval_test" / "summary.json").write_text("{}")


def test_scores_done_models_reports_missing_ones_and_writes_the_table(tmp_path, monkeypatch, capsys):
    from eval import run_ablations_test as r
    monkeypatch.chdir(ROOT)
    pd.DataFrame(dict(video=list("AABB"), lines=list("1212"), turn_id=list("1212"), signer=list("xyxy"),
                      start=[0, 1, 0, 1])).to_csv(tmp_path / "data.csv", index=False)
    real = r.call
    monkeypatch.setattr(r, "call", lambda c, cpu=False: real(
        c + (["--dataset", str(tmp_path / "data.csv")] if "join_turns.py" in c[1] else []), cpu))
    runs = tmp_path / "runs"
    fake_run(runs / r.THREAD, ["the dog ran home today"] * 4)
    fake_run(runs / r.NOMEM, ["the cat sat"] * 4)
    fake_run(runs / "abl_text_only_qwen_s1", ["the dog ran away today"] * 4)
    a = ["--runs", str(runs), "--out", str(tmp_path / "out"), "--no_bleurt"]
    assert r.main(a + ["--only", "text_only"]) == 0
    t = pd.read_csv(tmp_path / "out" / "table.csv")
    s = t[t.metric == "BLEU-1"].set_index("model").score
    assert s["THREAD"] == pytest.approx(100) and s["text_only"] == pytest.approx(80) and s["segment_level"] < 80
    assert r.main(a + ["--only", "text_only", "recent4"]) == 1                 # recent4 has no model: said, not hidden
    assert "no trained model" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        r.main(a + ["--only", "nonsense"])


def test_the_video_text_folder_with_the_trained_model_is_used(tmp_path):
    from eval import run_ablations_test as r
    fs = next(m[3] for m in r.MODELS if m[0] == "video_text")
    os.makedirs(tmp_path / fs[1])                                               # only a config from a memory check
    fake_run(tmp_path / fs[0], None)
    assert r.find(str(tmp_path), fs).endswith(fs[0])


def test_every_model_is_listed_once():
    from eval import run_ablations_test as r
    assert len({m[0] for m in r.MODELS}) == len(r.MODELS) == 24
    assert len({f for m in r.MODELS for f in m[3]}) == 25


KINDS = dict(
    text_only=dict(memory=dict(entry_text=True, entry_frames=False)), video_text=dict(memory=dict(entry_text=True)),
    recent4=dict(memory=dict(raw_turns=4, retrieve_k=0)), no_persistent=dict(memory=dict(n_persistent=0)),
    own=dict(data=dict(memory_from="self")), partner=dict(data=dict(memory_from="partner")),
    retrieve5=dict(memory=dict(retrieve_k=5)),
    fixed_intervals=dict(data=dict(time_pieces=5), memory=dict(rel_marker=False, dist_marker=False)),
    compressed=dict(memory=dict(entry_mode="slots", slot_tokens=3)), mamba=dict(memory=dict(state="mamba")),
    mts=dict(memory=dict(state="mts")), gru=dict(memory=dict(state="gru")), titans=dict(memory=dict(state="titans")),
    no_signer=dict(memory=dict(rel_marker=False)), dropout_turns=dict(memory=dict(pick_drop=0.2)),
    dropout_recent=dict(memory=dict(raw_drop=0.5)))


@pytest.mark.parametrize("kind", list(KINDS))
def test_evaluate_runs_for_every_kind_of_ablation(kind, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    import yaml
    import model.translator as tr
    from eval import evaluate
    from test_after_ablations import build
    from test_memory_streams import FakeStreams
    path, units = build(tmp_path, 2)
    cfg = yaml.safe_load(open(path))
    cfg["model"]["memory"].update(KINDS[kind].get("memory", {}))
    cfg["data"].update(KINDS[kind].get("data", {}))
    rows = pd.read_csv(tmp_path / "units.csv")                                  # one unit per turn, as the lists of build()
    rows.assign(turn_id=rows.id.str[-1]).to_csv(tmp_path / "units.csv", index=False)
    lists = [json.loads(x) for x in open(tmp_path / "test.jsonl")]
    for r in lists:                                                             # the lists leave out the nearest turn
        r["history"] = r["history"][1:]
    (tmp_path / "test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lists))
    seen = {}
    real = evaluate.translate_all
    monkeypatch.setattr(evaluate, "translate_all", lambda m, c, items, *a, **k: (
        seen.update({r["id"]: r["history"] for r in items}), real(m, c, items, *a, **k))[1])
    if kind == "compressed":
        f = str(tmp_path / "slots.pt")
        torch.save({u["id"]: torch.randn(3, 32) for u in units}, f)
        cfg["model"]["memory"]["slots_file"] = f
    orig = tr.VideoEncoder
    monkeypatch.setattr(tr, "load_shubert", lambda repo, ck=None: None)

    def ve(*a, **k):
        k["streams_module"] = k.get("streams_module") or FakeStreams()
        return orig(*a, **k)
    monkeypatch.setattr(tr, "VideoEncoder", ve)
    from model.build import make_model
    run = tmp_path / "run"
    os.makedirs(run / "best")
    m = make_model(cfg)
    m.save(str(run / "best"))
    yaml.safe_dump(cfg, open(run / "config.yaml", "w"))
    evaluate.main(["--run", str(run), "--split", "test", "--window_seconds", "0.5", "--nll_max_seconds", "3",
                   "--body_dir", "none", "--beams", "1"])
    u = pd.read_csv(run / "eval_test" / "units.csv")
    assert len(u) == 12 and u["logp"].notna().all() and (u.pieces > 1).any()
    assert seen == {r["id"]: r["history"] for r in lists}                        # translated with the list's memory
