"""User's points of 2026-12-30: no-history controls with persistent tokens, hidden streams with the same remembered turns,
repeated words across turns vs within a turn, output checks."""
import json
import os
import sys

import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
import yaml  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
from test_after_ablations import build, ev  # noqa: E402
from test_memory_streams import FakeStreams  # noqa: E402


@pytest.fixture()
def fake(monkeypatch):
    import model.translator as tr
    orig = tr.VideoEncoder
    monkeypatch.setattr(tr, "load_shubert", lambda repo, ck=None: None)

    def ve(*a, **k):
        k["streams_module"] = k.get("streams_module") or FakeStreams()
        return orig(*a, **k)
    monkeypatch.setattr(tr, "VideoEncoder", ve)


@pytest.mark.parametrize("flag", [dict(memory_from="none"), dict(hide_history=True)])
def test_controls_never_see_history_and_train_end_to_end(flag, tmp_path, fake):
    from helpers_pipeline import load_train
    from model.build import make_dataset, make_loader
    path, _ = build(tmp_path)
    thread = yaml.safe_load(open(path))
    thread["data"]["max_tokens"] = 60
    cfg = yaml.safe_load(yaml.safe_dump(thread))
    cfg["data"].update(flag)
    p = tmp_path / "control.yaml"
    yaml.safe_dump(cfg, open(p, "w"))
    a, b = (make_dataset(c, c["data"]["train"]) for c in (thread, cfg))
    assert any(a[i]["memory"] for i in range(len(a))) and not any(b[i]["memory"] for i in range(len(b)))
    A, B = ([list(x) for x in make_loader(c, d, shuffle=True, seed=1).batch_sampler] for c, d in ((thread, a), (cfg, b)))
    assert (A == B) == ("hide_history" in flag)                            # THREAD's own batches only with hide_history
    if "hide_history" not in flag:
        assert len(B) < len(A)
    load_train().main([str(p), "--seed", "1"])
    run = tmp_path / "runs" / "control_s1"
    assert (run / "best").is_dir() and json.loads(open(run / "log.jsonl").readline())["memory_gap"] == pytest.approx(0, abs=1e-6)
    seen = []
    from eval import evaluate
    real = evaluate.collate
    evaluate.collate = lambda x: (seen.append(len(x[0]["memory"])), real(x))[1]
    try:
        ev(["--run", str(run), "--split", "test", "--window_seconds", "0.5", "--nll_max_seconds", "3", "--body_dir", "none",
            "--beams", "1"])
    finally:
        evaluate.collate = real
    assert seen and not any(seen)                                          # parts of a long segment are not memory either
    u = pd.read_csv(run / "eval_test" / "units.csv")
    assert (u["logp"] - u["logp_nomem"]).abs().max() < 1e-4


def test_configs_change_only_the_history():
    from model.config import load_config
    main = load_config(os.path.join(ROOT, "configs/main_model_qwen.yaml"))
    for name, extra in (("dyadic_nomem_persistent_qwen", dict(memory_from="none")),
                        ("dyadic_nohistory_samebatches_qwen", dict(hide_history=True))):
        c = load_config(os.path.join(ROOT, f"configs/{name}.yaml"))
        assert {k: v for k, v in c["data"].items() if k not in extra} == main["data"]
        assert {k: c["data"][k] for k in extra} == extra
        assert c["model"] == main["model"] and c["train"] == main["train"]
        assert c["model"]["memory"]["n_persistent"] == 4 and c["train"]["patience"] == 5


def test_hidden_streams_with_the_same_remembered_turns(tmp_path, fake, capsys):
    from eval import analyses
    from model.build import make_model
    path, _ = build(tmp_path)
    cfg = yaml.safe_load(open(path))
    run = tmp_path / "run"
    os.makedirs(run / "best")
    torch.manual_seed(0)
    make_model(cfg).save(str(run / "best"))
    yaml.safe_dump(cfg, open(run / "config.yaml", "w"))
    c = ["--run", str(run), "--split", "test", "--no_translate", "--nll_max_seconds", "3", "--body_dir", "none"]
    ev(c)
    picks = lambda d: {r["id"]: r["picks"] for r in map(json.loads, open(run / d / "memory.jsonl")) if "picks" in r}
    full = picks("eval_test")
    ev(c + ["--hide_streams", "hands"])
    ev(c + ["--hide_streams", "hands", "--picks_from", str(run / "eval_test")])
    assert picks("eval_test_hide-hands_same-turns") == full
    # turns forced to something else are really used
    forced = tmp_path / "forced"
    os.makedirs(forced)
    with open(forced / "memory.jsonl", "w") as f:
        for i in full:
            f.write(json.dumps(dict(id=i, picks=[], entries=[])) + "\n")
    ev(c + ["--hide_streams", "hands", "--picks_from", str(forced), "--out", str(run / "eval_test_none")])
    u = pd.read_csv(run / "eval_test_none" / "units.csv")
    assert (u["logp"] - u["logp_nomem"]).abs().max() < 1e-4                 # no remembered turn = no history
    with pytest.raises(SystemExit):
        ev(c + ["--picks_from", str(run / "eval_test")])                    # only with hidden streams
    capsys.readouterr()
    analyses.main(["picks", "--eval", str(run / "eval_test"), str(run / "eval_test_hide-hands_same-turns")])
    assert "both retrieved turns the same 100.0%" in capsys.readouterr().out


def test_places_of_earlier_mentions():
    from eval.analyses import earlier_places, place_group
    units = dict(a=dict(text="Maine is small"), b=dict(text="the Maine shirt"), c=dict(text="a shirt"))
    item = dict(history=[dict(units=["c"], dist=0, same_turn=True), dict(units=["b"], dist=1, same_turn=False),
                         dict(units=["a"], dist=2, same_turn=False)])
    p = earlier_places(item, units)
    assert p["maine"] == [False, {1, 2}] and p["shirt"] == [True, {1}] and p["small"] == [False, {2}]
    assert [place_group(s, n) for s, n in ((False, 0), (False, 1), (False, 2), (True, 0), (True, 3))] == [
        "not mentioned before", "in 1 earlier turn", "in 2+ earlier turns", "earlier in the same turn only",
        "same turn and earlier turns"]


def test_output_checks(tmp_path, capsys):
    from eval import output_checks as o
    def run(name, hyps):
        d = tmp_path / name / "eval_test_turns"
        os.makedirs(d)
        pd.DataFrame(dict(id=list("abc"), video=["v", "v", "w"], n_entries=[0, 2, 5], ref=["we saw the dog run home now"] * 3,
                          hyp=hyps, logp=[-1.0, -2.0, None])).to_csv(d / "units.csv", index=False)
        return f"{name}={tmp_path / name}"
    good = "we saw the dog run home now"
    o.main([run("good", [good] * 3), run("loops", [good, "so we go on " * 6, ""])])
    out = capsys.readouterr().out
    lines = [l for l in out.splitlines() if l.startswith("loops")]
    assert lines[0].split()[-1] == "1" and lines[1].split()[1:3] == ["1", "24"]
    assert o.copied(o.load(str(tmp_path / "good")), "hyp") == pytest.approx(100 / 3)


def test_copy_split_separates_what_the_reference_also_repeats():
    import pandas as pd
    from eval.output_checks import copy_split
    d = pd.DataFrame(dict(video=["a", "a", "b"], hyp=["i like the red car", "i like the red bus", "i like the red car"],
                          ref=["i like the red car", "we like the red bus", "x y z w"]))
    # turn 2 repeats 'i like the red' from turn 1 and its reference does not; 'like the red bus' is new; video b starts fresh
    c, good, bad, refs = copy_split(d)
    assert (round(c, 2), good, round(bad, 2), refs) == (16.67, 0, 16.67, 0)
    d.loc[1, "ref"] = "i like the red bus"
    c, good, bad, refs = copy_split(d)
    assert round(good, 2) == 16.67 and bad == 0 and round(refs, 2) == 20.0
