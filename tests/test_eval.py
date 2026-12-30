import csv
import json
import os
import shutil
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("rouge_score")
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
from helpers_pipeline import load_train, make_data, write_config  # noqa: E402


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    train = load_train()
    root = make_data(str(tmp_path_factory.mktemp("pipe")))
    train.main([write_config(root, "mem", memory=dict(state="titans", n_persistent=2)), "--seed", "1"])
    train.main([write_config(root, "nomem", memory=False), "--seed", "1"])
    return root


def read(p):
    return list(csv.DictReader(open(p)))


def test_evaluate_writes_everything(trained):
    from eval import evaluate
    run = f"{trained}/runs/mem_s1"
    evaluate.main(["--run", run, "--split", "test", "--tokens", "--attention", "--bank_curve", "1", "all",
                   "--window_seconds", "2", "--nll_max_seconds", "3", "--body_dir", "none", "--beams", "1"])
    out = f"{run}/eval_test"
    u = read(f"{out}/units.csv")
    assert len(u) == 10 and all(r["hyp"] is not None for r in u)
    longs = [r for r in u if float(r["seconds"]) > 3]
    assert len(longs) == 2 and all(int(r["pieces"]) >= 2 and r["logp"] == "" for r in longs)                 # windows, and no NLL above 3 s
    short = [r for r in u if r["logp"] != ""]
    assert all(r["logp_nomem"] != "" and r["logp_swapmem"] != "" and r["logp_swapvid"] != "" for r in short)
    toks = [json.loads(l) for l in open(f"{out}/tokens.jsonl")]
    assert len(toks) == len(short) and all(len(t["lp"]) == len(t["lp_nomem"]) == len(t["offsets"]) for t in toks)
    att = [json.loads(l) for l in open(f"{out}/attn.jsonl")]
    a0 = next(a for a in att if a["attn"] and a["attn"][0]["bank"])
    s = a0["attn"][0]
    assert abs(s["video"] + s["persistent"] + s["state"] + sum(s["bank"]) - 1) < 1e-3   # T5 cross-attention sums to 1
    mem = [json.loads(l) for l in open(f"{out}/memory.jsonl")]
    assert any(e.get("surprise") is not None and "novelty" in e for m in mem for e in m["entries"])
    assert [r["bank_size"] for r in read(f"{out}/bank_curve.csv")] == ["1", "all"]
    summ = json.load(open(f"{out}/summary.json"))
    assert {"cxmi", "content_gain", "video_gap", "long_units", "forced_cuts"} <= set(summ)


def test_metrics_single_and_paired(trained, capsys):
    from eval import evaluate, metrics
    for r in ("mem", "nomem"):
        if not os.path.exists(f"{trained}/runs/{r}_s1/eval_test/units.csv"):
            evaluate.main(["--run", f"{trained}/runs/{r}_s1", "--split", "test", "--tokens", "--window_seconds", "2",
                           "--nll_max_seconds", "3", "--body_dir", "none", "--beams", "1"])
    metrics.main(["--a", f"{trained}/runs/mem_s1/eval_test", "--n", "50", "--json", f"{trained}/m.json"])
    m = json.load(open(f"{trained}/m.json"))["metrics"]
    assert {"BLEU-1", "BLEU-4", "chrF", "ROUGE-L", "NLL", "NLL/word"} <= set(m) and m["BLEU-1"]["lo"] <= m["BLEU-1"]["score"]
    import pandas as pd
    u = pd.read_csv(f"{trained}/runs/mem_s1/eval_test/units.csv").dropna(subset=["logp"])
    words = u["ref"].str.split().str.len().sum()
    assert abs(m["NLL/word"]["score"] - (-u["logp"].sum() / words)) < 1e-6
    metrics.main(["--a", f"{trained}/runs/nomem_s1/eval_test", "--b", f"{trained}/runs/mem_s1/eval_test", "--n", "50",
                  "--json", f"{trained}/p.json"])
    p = json.load(open(f"{trained}/p.json"))["metrics"]
    assert abs(p["chrF"]["diff"] - (p["chrF"]["b"] - p["chrF"]["a"])) < 1e-9


def test_analyses_run(trained, capsys):
    from eval import analyses, evaluate
    out = f"{trained}/runs/mem_s1/eval_test"
    if not os.path.exists(f"{out}/attn.jsonl"):
        evaluate.main(["--run", f"{trained}/runs/mem_s1", "--split", "test", "--tokens", "--attention",
                       "--window_seconds", "2", "--nll_max_seconds", "3", "--body_dir", "none", "--beams", "1"])
    res = analyses.main(["cxmi", "--eval", out])
    assert "CXMI (no memory - real)" in res
    analyses.main(["pcxmi", "--eval", out])
    analyses.main(["attention", "--eval", out])
    analyses.main(["surprise", "--eval", out])
    analyses.main(["surprise", "--eval", out, "--measure", "novelty"])
    text = capsys.readouterr().out
    assert "content: repeated" in text and "first-mention" in text and "Spearman" in text


def test_predicted_text_memory_pipeline(trained):
    train = load_train()
    from eval import evaluate
    evaluate.main(["--run", f"{trained}/runs/nomem_s1", "--all_units", "--window_seconds", "2", "--body_dir", "none",
                   "--beams", "1"])
    pred = read(f"{trained}/runs/nomem_s1/all_units/pred.csv")
    assert len(pred) == 30
    with pytest.raises(SystemExit):
        evaluate.main(["--run", f"{trained}/runs/mem_s1", "--all_units"])
    cfg = write_config(trained, "vtext", memory=dict(state="gru", content="video+text"),
                       extra=dict(data=dict(mem_texts=f"{trained}/runs/nomem_s1/all_units/pred.csv"), train=dict(epochs=1)))
    train.main([cfg, "--seed", "1"])
    evaluate.main(["--run", f"{trained}/runs/vtext_s1", "--split", "test", "--window_seconds", "2",
                   "--nll_max_seconds", "3", "--body_dir", "none", "--beams", "1"])
    assert len(read(f"{trained}/runs/vtext_s1/eval_test/units.csv")) == 10


REPO = os.environ.get("SHUBERT_REPO", os.path.join(ROOT, "third_party", "SHuBERT"))


@pytest.mark.skipif(not os.path.isdir(os.path.join(REPO, "fairseq")), reason="SHuBERT code not in third_party/")
def test_translate_long_with_stage1_streams(tmp_path):
    import numpy as np
    from eval import evaluate
    from helpers_model import config, tokenizer
    from model.data import DyadDataset
    from model.translator import Translator
    rng = np.random.default_rng(0)
    rows = []
    for uid, T in (("short", 20), ("long", 150)):
        body = rng.normal(size=(T, 14)).astype("float32")
        if T > 70:
            body[60:70] = body[60]                                 # a pause at frames 60-70
        np.savez(tmp_path / f"{uid}.npz", face=rng.normal(size=(T, 384)).astype("float16"),
                 left_hand=rng.normal(size=(T, 384)).astype("float16"),
                 right_hand=rng.normal(size=(T, 384)).astype("float16"), body_posture=body)
        rows.append(f"{uid},{T},{uid}.npz,True")
    (tmp_path / "streams.csv").write_text("id,frames,npz,crop_ok\n" + "\n".join(rows) + "\n")
    items = [dict(id="short", video="A", text="hello", start=0, end=2),
             dict(id="long", video="B", text="hello world", start=0, end=15)]
    ds = DyadDataset(None, str(tmp_path / "streams.csv"), mode="streams", items=items)
    torch.manual_seed(0)
    m = Translator(config("t5", memory=None, video_mode="streams", shubert_repo=REPO, shubert_ckpt=None, beams=1,
                          max_new_tokens=3), tokenizer("t5")).eval()
    hyp, n, forced = evaluate.translate_long(m, ds, 1, torch.device("cpu"), window=7.0, body_dir=None, k_pieces=4,
                                             beams=1)
    assert isinstance(hyp, str) and n >= 2


def test_evaluate_with_its_own_batch_budget(trained, capsys):
    from eval import evaluate
    evaluate.main(["--run", f"{trained}/runs/nomem_s1", "--split", "test", "--window_seconds", "2",
                   "--nll_max_seconds", "3", "--body_dir", "none", "--beams", "2", "--max_tokens", "40",
                   "--batch_size", "3", "--out", f"{trained}/runs/nomem_s1/eval_budget"])
    out = capsys.readouterr().out
    assert "scoring max_tokens 40, translation max_tokens 20 (beam 2), batch_size 3" in out
    assert len(read(f"{trained}/runs/nomem_s1/eval_budget/units.csv")) == 10


def test_evaluate_a_run_saved_with_the_old_batch_frames_name(trained, capsys):
    """The finished stage-1 T5 run's config.yaml says batch_frames (before 2026-12-15): it must still evaluate."""
    import shutil
    import yaml
    from eval import evaluate
    old = f"{trained}/runs/old_s1"
    shutil.copytree(f"{trained}/runs/nomem_s1", old, ignore=shutil.ignore_patterns("eval_*", "all_units"))
    c = yaml.safe_load(open(f"{old}/config.yaml"))
    c["data"].pop("max_tokens", None)
    c["data"]["batch_frames"] = 30
    yaml.safe_dump(c, open(f"{old}/config.yaml", "w"))
    evaluate.main(["--run", old, "--split", "test", "--window_seconds", "2", "--nll_max_seconds", "3",
                   "--body_dir", "none", "--beams", "1"])
    out = capsys.readouterr().out
    assert "batch_frames 30; used as max_tokens" in out and "scoring max_tokens 30" in out
    evaluate.main(["--run", old, "--all_units", "--window_seconds", "2", "--body_dir", "none", "--beams", "1"])
    assert os.path.exists(f"{old}/all_units/pred.csv")


def test_check_video_use_runs_on_a_saved_run(trained, capsys):
    from eval import check_video_use
    sys.argv = ["check_video_use.py", "--run", f"{trained}/runs/nomem_s1", "--n", "6", "--batch_size", "4"]
    check_video_use.main()
    out = capsys.readouterr().out
    assert "1. adapter output" in out and "2. T5 encoder output" in out and "3. NLL per token" in out
    layers = out.split("own video): ")[1].split("\n")[0].split()
    assert len(layers) == 2 and all(float(x) > 0 for x in layers)       # tiny test decoder: 2 layers, video is read
    assert "5. largest |value|" in out
    for flag in ("--fp32", "--untrained"):
        sys.argv = ["check_video_use.py", "--run", f"{trained}/runs/nomem_s1", "--n", "6", flag]
        check_video_use.main()
        out = capsys.readouterr().out
        assert "RESULT" in out and ("UNTRAINED" in out) == (flag == "--untrained") and "fp32" in out


def test_targets_without_features_are_left_out_not_scored_as_empty(trained, capsys):
    """fix 2026-12-16: a target with no feature file is left out of units.csv (was: empty translation, counted)."""
    from eval import evaluate
    rows = [json.loads(l) for l in open(f"{trained}/lists/test.jsonl")]
    ghost = dict(rows[0], id="no_such_clip", parts=["no_such_clip"], text="never seen")
    lst = f"{trained}/lists/test_with_ghost.jsonl"
    with open(lst, "w") as fh:
        for r in rows + [ghost]:
            fh.write(json.dumps(r) + "\n")
    out = f"{trained}/runs/nomem_s1/eval_ghost"
    evaluate.main(["--run", f"{trained}/runs/nomem_s1", "--split", "test", "--list", lst, "--window_seconds", "2",
                   "--nll_max_seconds", "3", "--body_dir", "none", "--beams", "2", "--out", out])
    assert "1 targets without a feature file left out" in capsys.readouterr().out
    units = read(f"{out}/units.csv")
    assert len(units) == len(rows) and "no_such_clip" not in {u["id"] for u in units}
    summ = json.load(open(f"{out}/summary.json"))
    assert summ["targets"] == len(rows) and summ["no_features_left_out"] == 1


def test_memory_from_self_or_partner_keeps_only_those_entries(trained):
    """19b / RQ2-D: --memory_from filters the memory entries at test and writes to its own folder."""
    from eval import evaluate
    run = f"{trained}/runs/mem_s1"
    for who in ("self", "partner"):
        evaluate.main(["--run", run, "--split", "test", "--no_translate", "--memory_from", who,
                       "--nll_max_seconds", "3", "--body_dir", "none"])
        out = f"{run}/eval_test_mem-{who}"
        ents = [e for l in open(f"{out}/memory.jsonl") for e in json.loads(l)["entries"]]
        assert ents and all(e["rel"] == who for e in ents)
        assert json.load(open(f"{out}/summary.json"))["memory_from"] == who


def test_hide_streams_needs_stream_files(trained):
    from eval import evaluate
    with pytest.raises(SystemExit, match="needs a run that reads the stream files"):
        evaluate.main(["--run", f"{trained}/runs/mem_s1", "--split", "test", "--no_translate", "--hide_streams",
                       "face", "--body_dir", "none"])


def test_gains_table_and_paired_differences(trained, capsys):
    """RQ2-D / RQ2-E: memory gain per system, and paired differences for systems on the same targets."""
    from eval import analyses, evaluate
    run = f"{trained}/runs/mem_s1"
    for extra in ([], ["--memory_from", "self"]):
        evaluate.main(["--run", run, "--split", "test", "--no_translate", "--nll_max_seconds", "3", "--body_dir",
                       "none"] + extra + (["--out", f"{run}/eval_gains_all"] if not extra else []))
    res = analyses.main(["gains", "--eval", f"all={run}/eval_gains_all", f"self={run}/eval_test_mem-self"])
    out = capsys.readouterr().out
    assert set(res) == {"all", "self"} and "self - all" in out
    rows = analyses.load_gains(f"{run}/eval_gains_all")
    g = analyses.gain_stat(rows, list(rows))
    assert abs(res["all"][0] - g) < 1e-9 and res["all"][1] <= g <= res["all"][2]


def test_check_memory_use_runs_on_a_saved_run(trained, capsys):
    from eval import check_memory_use
    check_memory_use.main(["--run", f"{trained}/runs/mem_s1", "--n", "6", "--batch_size", "2", "--grad_batches", "2"])
    out = capsys.readouterr().out
    assert "0. coverage" in out and "memory_gap subset" in out and "RESULT" in out
    div = float(out.split("differs between entries: ")[1].split()[0])
    assert 0 < div <= 1                                                  # random features: entries differ
    assert "4. NLL per token: own memory" in out
    grads = {l.split(" grad ")[0].strip(): float(l.split(" grad ")[1].split()[0])
             for l in out.splitlines() if " grad " in l and "tensors" in l}
    assert grads["memory pool"] > 0 and grads["memory core"] > 0       # the loss reaches the memory


def test_check_memory_use_needs_a_memory_run(trained):
    from eval import check_memory_use
    with pytest.raises(SystemExit):
        check_memory_use.main(["--run", f"{trained}/runs/nomem_s1", "--n", "2"])


def test_all_units_of_another_data_config(trained, tmp_path):
    """--all_units --data_config: a run translates the units of another data config (2a on all dyadic units)."""
    import yaml
    from eval import evaluate
    cfg = yaml.safe_load(open(f"{trained}/runs/nomem_s1/config.yaml"))
    dc = tmp_path / "data_other.yaml"
    yaml.safe_dump(dict(data={k: cfg["data"][k] for k in ("train", "valid", "test", "units", "features", "mode") if k in cfg["data"]}),
                   open(dc, "w"))
    out = tmp_path / "pred_other"
    evaluate.main(["--run", f"{trained}/runs/nomem_s1", "--all_units", "--data_config", str(dc), "--out", str(out),
                   "--window_seconds", "2", "--body_dir", "none", "--beams", "1"])
    assert len(read(f"{out}/pred.csv")) == 30
    with pytest.raises(SystemExit):
        evaluate.main(["--run", f"{trained}/runs/nomem_s1", "--split", "test", "--data_config", str(dc)])


def test_conversation_items_have_the_list_history(trained):
    """Turn-by-turn evaluation rebuilds every unit's memory from the units table: the same as in the test list."""
    import yaml
    from eval import evaluate
    cfg = yaml.safe_load(open(f"{trained}/runs/nomem_s1/config.yaml"))
    lst = {r["id"]: r for r in evaluate.read_list(f"{trained}/lists/test.jsonl")}
    index = {r["id"] for r in read(f"{trained}/lists/units.csv")}
    conv = evaluate.conversation_items(cfg, "test", index)
    assert {r["id"] for r in conv} == set(lst)                       # all units of the test conversations
    for r in conv:
        assert [(h["units"], h["rel"], h["dist"]) for h in r["history"]] == \
            [(h["units"], h["rel"], h["dist"]) for h in lst[r["id"]]["history"]]


def test_translate_in_order_uses_the_models_own_earlier_translations(monkeypatch):
    """Each wave sees as memory English only the model's own outputs for units translated before it."""
    from eval import evaluate
    seen = []

    def fake(model, cfg, items, *a, mem_texts=None, **kw):
        seen.append(([r["id"] for r in items], dict(mem_texts)))
        return {r["id"]: dict(hyp=f"own {r['id']}", pieces=1, forced=0) for r in items}
    monkeypatch.setattr(evaluate, "translate_all", fake)
    monkeypatch.setattr(evaluate, "data_cfg", lambda cfg, saved_run=True: dict(max_history=None))
    H = lambda *us: dict(units=list(us), rel="self", dist=1)
    items = [dict(id="A1", history=[]), dict(id="A2", history=[H("A1")]), dict(id="A3", history=[H("A2"), H("A1")]),
             dict(id="B1", history=[]), dict(id="B2", history=[H("B1"), H("Bgone")])]   # Bgone: no stream file
    out = evaluate.translate_in_order(None, {}, items, {"A1", "A2", "A3", "B1", "B2"}, None, 30, None, 16, 1)
    assert [w for w, _ in seen] == [["A1", "B1"], ["A2", "B2"], ["A3"]]
    assert seen[0][1] == {} and seen[2][1] == {"A1": "own A1", "A2": "own A2", "B1": "own B1", "B2": "own B2"}
    assert out["A3"]["hyp"] == "own A3" and len(out) == 5


def test_metrics_subset_by_tag(tmp_path):
    """--tags + --where scores only the tagged targets (paired, same ids in A and B)."""
    import pandas as pd
    from eval import metrics
    rows = [dict(id=f"v{v}__{i}", video=f"v{v}", ref="a b c d", hyp="a b c d" if i % 2 else "x y", logp=-4.0, ntok=4)
            for v in range(3) for i in range(4)]
    for name in ("A", "B"):
        os.makedirs(tmp_path / name)
        pd.DataFrame(rows).to_csv(tmp_path / name / "units.csv", index=False)
    pd.DataFrame([dict(id=r["id"], answers_partner=int(r["id"][-1]) % 2) for r in rows]).to_csv(tmp_path / "t.csv",
                                                                                                 index=False)
    res = metrics.main(["--a", str(tmp_path / "A"), "--b", str(tmp_path / "B"), "--tags", str(tmp_path / "t.csv"),
                        "--where", "answers_partner == 1", "--n", "20", "--json", str(tmp_path / "r.json")])
    import json
    r = json.load(open(tmp_path / "r.json"))
    assert r["units"] == 6 and abs(r["metrics"]["chrF"]["a"] - 100.0) < 1e-6 and r["metrics"]["chrF"]["diff"] == 0


def test_every_segment_is_scored_with_its_full_text(trained):
    """user, 2026-12-30: no test segment is left out for its length and no reference is cut; training limits stay"""
    import torch
    import yaml
    from eval import evaluate
    src, run = f"{trained}/runs/mem_s1", f"{trained}/runs/short_cap_s1"
    if not os.path.exists(run):
        shutil.copytree(src, run, ignore=shutil.ignore_patterns("eval_*"))
    cfg = yaml.safe_load(open(f"{run}/config.yaml"))
    cfg["model"]["max_target_tokens"] = 2                                   # the run itself reads 2 tokens per text
    yaml.safe_dump(cfg, open(f"{run}/config.yaml", "w"))
    c, model = evaluate.load_run(run, "best", device=torch.device("cpu"))
    items = evaluate.read_list(c["data"]["test"])
    r = evaluate.score_pass(model, c, items, model.device, "x", want_tokens=True)
    full = {i["id"]: evaluate.token_offsets(model.decoder, i["text"], 10 ** 4)[0] for i in items}
    assert set(r) == set(full) and all(list(r[u]["ids"]) == list(full[u]) and r[u]["ntok"] == len(full[u]) for u in full)
    assert max(len(x) for x in full.values()) > 2
    assert model.cfg["max_target_tokens"] == 2 and c["model"]["max_target_tokens"] == 2      # put back
    evaluate.main(["--run", run, "--split", "test", "--no_translate", "--tokens", "--body_dir", "none"])
    u = read(f"{run}/eval_test/units.csv")
    assert len(u) == len(items) and all(x["logp"] != "" for x in u)
    assert any(float(x["seconds"]) > 3 for x in u)                          # longer than the training limit of 3 s
    assert json.load(open(f"{run}/eval_test/summary.json"))["nll_targets"] == len(items)
