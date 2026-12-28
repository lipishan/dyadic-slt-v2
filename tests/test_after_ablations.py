"""Scripts for the checks after the ablations (user 2026-12-26): test-time checks (shuffled order of the memory
turns, reused translations with tokens / attention, retrieval-aware first-mention attention), labels and the
with-vs-without difference test, training vs valid curves, and nearest-turn comparison on the same words.
A tiny Qwen with the retrieval memory, read through a SHuBERT stand-in from stream files, trained for one epoch."""
import csv
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
from helpers_model import config, tokenizer  # noqa: E402
from test_memory_streams import FakeStreams, H, make_streams  # noqa: E402

TEXTS = ["hello alex", "thank you alex", "good news today", "my name alex", "the dog ran home", "alex likes the dog"]


def build(tmp, raw=2):
    import yaml
    rng = np.random.default_rng(1)
    lengths, units = {}, []
    for v in range(6):
        split = "train" if v < 2 else ("valid" if v < 4 else "test")
        t = 0.0
        for k in range(6):
            uid = f"V{v}__{k}"
            T = int(rng.integers(4, 9))
            lengths[uid] = T
            units.append(dict(id=uid, video=f"V{v}", split=split, signer="AB"[k % 2], start=t, end=t + T / 10,
                              text=TEXTS[(v + k) % 6], confidence="confirmed" if k % 2 else "plausible"))
            t += T / 10 + 0.5
    streams = make_streams(tmp, lengths)
    for split in ("train", "valid", "test"):
        with open(tmp / f"{split}.jsonl", "w") as f:
            for u in units:
                if u["split"] != split:
                    continue
                earlier = [e for e in units if e["video"] == u["video"] and e["end"] <= u["start"]][::-1]
                hist = [H([e["id"]], "self" if e["signer"] == u["signer"] else "partner", i + 1)
                        for i, e in enumerate(earlier)]
                f.write(json.dumps(dict(u, history=hist)) + "\n")
    with open(tmp / "units.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in units[0] if k != "confidence"])
        w.writeheader()
        w.writerows([{k: v for k, v in u.items() if k != "confidence"} for u in units])
    tok_dir = tmp / "tok"
    if not tok_dir.exists():
        tokenizer("qwen").save_pretrained(tok_dir)
    cfg = dict(model=config("qwen", tokenizer=str(tok_dir), video_mode="streams", shubert_ckpt=None,
                            memory=dict(state="none", n_persistent=2, entry_mode="retrieve", raw_turns=raw,
                                        retrieve_k=1, retrieve_window=2), beams=1, max_new_tokens=4),
               data=dict(train=str(tmp / "train.jsonl"), valid=str(tmp / "valid.jsonl"), test=str(tmp / "test.jsonl"),
                         units=str(tmp / "units.csv"), features=streams, mode="streams", batch_size=4, max_tokens=None,
                         batch_mem_frames=200, num_workers=0, max_seconds=3.0, valid_max_seconds=3.0),
               train=dict(epochs=1, warmup_steps=1, bf16=False, log_every=1, runs_dir=str(tmp / "runs"),
                          gap_batches=2, label_smoothing=0.2))
    path = tmp / f"ret{raw}.yaml"
    yaml.safe_dump(cfg, open(path, "w"))
    return path, units


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    from helpers_pipeline import load_train
    import model.translator as tr
    tmp = tmp_path_factory.mktemp("after")
    orig, orig_ve = tr.load_shubert, tr.VideoEncoder
    tr.load_shubert = lambda repo, ck=None: None

    def ve(*a, **k):
        k["streams_module"] = k.get("streams_module") or FakeStreams()
        return orig_ve(*a, **k)
    tr.VideoEncoder = ve
    try:
        out = {}
        for raw in (2, 3):
            path, units = build(tmp, raw)
            load_train().main([str(path), "--seed", "1"])
            out[raw] = tmp / "runs" / f"ret{raw}_s1"
        yield dict(tmp=tmp, runs=out, units=units)
    finally:
        tr.load_shubert, tr.VideoEncoder = orig, orig_ve


def rows(p):
    return list(csv.DictReader(open(p)))


def ev(args):
    """evaluate.main with a fixed seed: the tiny test Qwen's base weights are random on every load (real runs load
    the fixed Qwen3 weights), so runs can only be compared with the same seed"""
    from eval import evaluate
    torch.manual_seed(0)
    evaluate.main(args)


def test_shuffled_order_moves_turns_and_keeps_or_moves_their_markers():
    from model.memory import Memory
    m = Memory.__new__(Memory)
    torch.nn.Module.__init__(m)
    m.eval()
    m.entry_text, m.shuffle_order, m._shuffle_gen = False, None, None
    picks = [[0, 1, 4, 7], [0], [2, 3]]
    assert m._shuffled(picks) == (picks, picks)                     # off: nothing changes
    m.shuffle_order = "order"
    placed, mark = m._shuffled(picks)
    assert placed[1] == [0] and all(sorted(p) == sorted(q) and (len(p) < 2 or p != q) for p, q in zip(picks, placed))
    assert mark == placed                                            # each turn keeps its own markers
    m.shuffle_order, m._shuffle_gen = "order_markers", None
    placed2, mark2 = m._shuffled(picks)
    assert placed2 == placed and mark2 == picks                      # same order (same seed); markers by position
    m.train()
    with pytest.raises(RuntimeError):
        m._shuffled(picks)


def test_shuffle_order_changes_the_prefix_only_as_intended(tmp_path):
    import test_memory_retrieve as r
    ds, m = r.dataset(tmp_path), r.model("qwen")
    from model.data import collate
    b = collate([ds[0]])
    with torch.no_grad():                              # the markers start at zero: give them values to tell apart
        torch.nn.init.normal_(m.memory.merge_rel.weight)
        torch.nn.init.normal_(m.memory.merge_dist.weight)
        p0, _, lay0, info0 = m.prefix(b)
        m.memory.shuffle_order = "order"
        p1, _, lay1, info1 = m.prefix(b)
        m.memory.shuffle_order, m.memory._shuffle_gen = "order_markers", None
        p2, _, _, info2 = m.prefix(b)
    picks = info0["retrieved"][0]
    assert len(picks) >= 2 and info1["retrieved"][0] != picks and sorted(info1["retrieved"][0]) == picks
    rows_of = lambda p: sorted(map(tuple, p[0].round(decimals=4).tolist()))    # noqa: E731
    assert rows_of(p0) == rows_of(p1)                  # 'order': the same rows (frames + own markers), moved
    assert not torch.allclose(p0, p1)
    assert rows_of(p0) != rows_of(p2)                  # 'order_markers': frames moved, markers stay: other rows


def test_attention_shares_map_retrieval_ranks_back_to_history_entries():
    from eval.evaluate import attention_shares
    from model.translator import VIDEO
    layout = torch.tensor([1, 1, 0, 0, VIDEO])        # codes = ranks: rank 1 (farther kept), rank 0 (nearest kept)
    att = torch.tensor([0.1, 0.1, 0.2, 0.2, 0.4])
    s = attention_shares(att, layout, 6, picks=[0, 4])
    assert s["bank"] == pytest.approx([0.4, 0, 0, 0, 0.2, 0])
    assert attention_shares(att, layout, 2)["bank"] == pytest.approx([0.4, 0.2])   # other memories: unchanged


def test_evaluate_reuses_translations_adds_tokens_and_shuffles(runs, capsys):
    from eval import analyses
    run = runs["runs"][2]
    common = ["--window_seconds", "2", "--nll_max_seconds", "3", "--beams", "1"]
    ev(["--run", str(run), "--split", "test"] + common)
    base = rows(run / "eval_test" / "units.csv")
    ev(["--run", str(run), "--split", "test", "--hyps_from", str(run / "eval_test"), "--tokens",
                   "--attention", "--out", str(run / "eval_test_tokens")] + common)
    tok = rows(run / "eval_test_tokens" / "units.csv")
    assert [r["hyp"] for r in tok] == [r["hyp"] for r in base]
    assert all(abs(float(a["logp"]) - float(b["logp"])) < 1e-4 for a, b in zip(tok, base) if a["logp"])
    att = [json.loads(l) for l in open(run / "eval_test_tokens" / "attn.jsonl")]
    mem = [json.loads(l) for l in open(run / "eval_test_tokens" / "memory.jsonl")]
    a = next(x for x in att if x["attn"] and "picks" in x and len(x["picks"]) < len(x["attn"][0]["bank"]))
    gone = [j for j in range(len(a["attn"][0]["bank"])) if j not in a["picks"]]
    assert all(t["bank"][j] == 0 for t in a["attn"] for j in gone)          # turns not kept get no attention
    assert any(e["picked"] for x in mem for e in x["entries"]) and any(not e["picked"] for x in mem for e in x["entries"])
    with pytest.raises(SystemExit):                                         # never overwrite the source folder
        ev(["--run", str(run), "--split", "test", "--hyps_from", str(run / "eval_test")] + common)
    for mode in ("order", "order_markers"):
        ev(["--run", str(run), "--split", "test", "--no_translate", "--shuffle_order", mode] + common)
        sh = rows(run / f"eval_test_shuffle-{mode.replace('_', '-')}" / "units.csv")
        assert any(r["logp"] and abs(float(r["logp"]) - float(b["logp"])) > 1e-6 for r, b in zip(sh, base))
        assert [r["logp_nomem"] for r in sh] == [r["logp_nomem"] for r in base]   # no memory: nothing to shuffle
    capsys.readouterr()
    analyses.main(["attention", "--eval", str(run / "eval_test_tokens")])
    out = capsys.readouterr().out
    assert "first-mention turn was in memory" in out
    analyses.main(["gains", "--eval", f"main={run / 'eval_test'}", f"shuffled={run / 'eval_test_shuffle-order'}"])
    assert "shuffled - main" in capsys.readouterr().out


def test_labels_and_with_vs_without_difference(runs, tmp_path, capsys):
    from eval import subset_difference
    from eval.unit_labels import labels
    run2, run3 = runs["runs"][2], runs["runs"][3]
    items = [json.loads(l) for l in open(runs["tmp"] / "test.jsonl")]
    trust = {u["id"]: ("suspicious" if u["id"].endswith("__1") else "confirmed") for u in runs["units"]}
    lab = labels(items, trust, "words", [2])
    by = {r["id"]: r for r in lab}
    assert by["V4__3"]["history_clean"] == 0 and by["V4__1"]["history_clean"] == 1 and by["V4__0"]["history_clean"] == 1
    assert by["V4__1"]["confirmed"] == 1 and by["V4__0"]["confirmed"] == 0          # from the item's own confidence
    assert {r["len_group"] for r in lab} == {0, 1}
    p = tmp_path / "labels.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lab[0]))
        w.writeheader()
        w.writerows(lab)
    common = ["--window_seconds", "2", "--nll_max_seconds", "3", "--beams", "1"]
    for run in (run2, run3):
        if not (run / "eval_test" / "units.csv").exists():
            ev(["--run", str(run), "--split", "test"] + common)
    capsys.readouterr()
    subset_difference.main(["--a", str(run3 / "eval_test"), "--b", str(run2 / "eval_test"), "--tags", str(p),
                            "--tag", "confirmed", "--n", "50", "--json", str(tmp_path / "d.json")])
    res = json.load(open(tmp_path / "d.json"))
    m = res["metrics"]["NLL/word"]
    assert res["with_targets"] + res["without_targets"] == 12
    assert m["difference"] == pytest.approx(m["with_diff"] - m["rest_diff"])
    assert "P(larger with)" in capsys.readouterr().out


def test_train_valid_curves_and_nearest_compare(runs, capsys):
    from eval import nearest_compare, train_valid_curves
    run2, run3 = runs["runs"][2], runs["runs"][3]
    train_valid_curves.main([str(run2), str(run3)])
    out = capsys.readouterr().out
    assert "ret2_s1" in out and "ret3_s1" in out and os.path.exists(run2.parent / "train_valid_curves.csv")
    nearest_compare.main(["--runs", str(run2), str(run3), "--split", "test", "--max_seconds", "3"])
    res = json.load(open(run2 / "nearest_compare_test.json"))
    assert res["runs"][str(run2)]["raw_turns"] == 2 and res["runs"][str(run3)]["raw_turns"] == 3
    allg = res["runs"][str(run2)]["all"]
    assert allg["targets"] > 0 and res["runs"][str(run3)]["all"]["tokens"] == allg["tokens"]   # same tokens
    v = res["vs_reference"][str(run3)]["all"]["diff"]
    assert v == pytest.approx(res["runs"][str(run3)]["all"]["nll"] - allg["nll"], abs=1e-6)


def test_run_steps_plan_resume_and_failures(tmp_path, monkeypatch, capsys):
    from eval import run_steps
    res = tmp_path / "res"
    run_steps.main(["--list", "--results", str(res)])
    out = capsys.readouterr().out
    ids = [l.split("] ", 1)[1].split()[0] for l in out.splitlines() if l.startswith("[")]
    assert ids[0] == "1.tokens" and "1.self" in ids and "2.mentions" in ids and "3.nearest_compare" in ids
    assert {"1.length_0", "1.length_1", "1.length_2", "1.length_3", "1.retrieval_eval"} <= set(ids)   # 5.7 B, 5.5 A
    assert "1.length_4" not in ids
    run_steps.main(["--list", "--results", str(res), "--length_by", "words", "--length_cuts", "13", "40"])
    out = capsys.readouterr().out.split()
    assert "1.length_2" in out and "1.length_3" not in out
    py = sys.executable
    fake = [dict(group=1, id="1.a", what="prints", cmd=[py, "-c", "print('hello step')"], done=None, env=None),
            dict(group=1, id="1.b", what="fails", cmd=[py, "-c", "import sys; sys.exit(3)"], done=None, env=None),
            dict(group=2, id="2.c", what="other group", cmd=[py, "-c", "print('c')"], done=None, env=None)]
    monkeypatch.setattr(run_steps, "steps", lambda a: fake)
    main, nomem = tmp_path / "m", tmp_path / "n"
    main.mkdir(), nomem.mkdir()
    args = ["--results", str(res), "--main", str(main), "--nomem", str(nomem), "--group", "1"]
    with pytest.raises(SystemExit):                           # a failed step: reported, exit code 1 at the end
        run_steps.main(args)
    out = capsys.readouterr().out
    assert "hello step" in out and "FAILED (exit 3)" in out and "2.c" not in out
    assert "hello step" in open(res / "1.a.txt").read() and (res / "1.a.ok").exists() and not (res / "1.b.ok").exists()
    with pytest.raises(SystemExit):
        run_steps.main(args)
    assert "1.a: prints\n    done before, skipped" in capsys.readouterr().out


def test_run_steps_has_the_openasl_and_leftover_groups(tmp_path, capsys):
    """2026-12-28: group 4 = OpenASL test evaluation (tracker 9.3-9.6), group 5 = dyadic leftovers."""
    from eval import run_steps
    a = run_steps.main.__globals__["argparse"].Namespace(
        main="M", nomem="N", no_persistent="NP", nearest5="N5", nearest8="N8", tags="t", kin="k", labels="l",
        length_by="words", length_cuts=[5, 15, 30], results=str(tmp_path), openasl_main="OM", openasl_nomem="ON",
        titans="TI")
    plan = {st["id"]: st for st in run_steps.steps(a)}
    g4 = [k for k, st in plan.items() if st["group"] == 4]
    g5 = [k for k, st in plan.items() if st["group"] == 5]
    assert g4[0] == "4.eval_main" and "4.metrics" in g4 and "4.older_words" in g4 and "4.mentions" in g4
    assert plan["4.eval_main"]["cmd"][-1] == "--tokens" and "OM" in plan["4.eval_main"]["cmd"]
    assert plan["4.gains"]["cmd"][-2:] == ["dialogue=M/eval_test", "monologue=OM/eval_test"]
    assert g5 == ["5.persistent_attention", "5.persistent_attention_none", "5.titans_eval", "5.surprise"]
    assert "--no_translate" in plan["5.titans_eval"]["cmd"] and "TI" in plan["5.titans_eval"]["cmd"]
