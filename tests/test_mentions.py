"""RQ2-A mention-number analysis (eval/analyses.py mentions) on a tiny hand-made eval folder."""
import csv
import json
import os
import sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("yaml")
import yaml  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval import analyses  # noqa: E402

# per conversation: u1 "Alex likes cooking", u2 "cooking pasta", u3 "pasta cooking again"
# targets u2 (history u1) and u3 (history u2, u1): mention numbers in u3: pasta 2, cooking 3, again 1
TEXTS = {"u1": "Alex likes cooking", "u2": "cooking pasta", "u3": "pasta cooking again"}
GAIN = {1: 0.0, 2: 1.0, 3: 2.0}                  # word gain = f(mention number), so the slope must be positive


def build(tmp, n_videos=6, content="video"):
    run = tmp / "run"
    ev = run / "eval_test"
    ev.mkdir(parents=True)
    units, items, toks, rows = [], [], [], []
    for v in range(n_videos):
        vid = f"v{v}"
        for k, (u, t) in enumerate(TEXTS.items()):
            units.append(dict(id=f"{vid}_{u}", video=vid, split="test", signer="Alex" if k == 0 else "Bea", text=t))
        hist = {"u2": ["u1"], "u3": ["u2", "u1"]}
        for u in ("u2", "u3"):
            uid = f"{vid}_{u}"
            items.append(dict(id=uid, video=vid, text=TEXTS[u], history=[
                dict(units=[f"{vid}_{h}"], rel="partner", dist=j + 1) for j, h in enumerate(hist[u])]))
            earlier = [TEXTS[h] for h in hist[u]]
            offs, lp, lq = [], [], []
            for m in analyses.WORD.finditer(TEXTS[u]):
                w = m.group()
                n = 1 + sum(analyses.lemma(w) in {analyses.lemma(x) for x in e.split()} for e in earlier)
                offs.append([m.start(), m.end()])
                lp.append(-1.0)
                lq.append(-1.0 - GAIN[min(n, 3)])
            toks.append(dict(id=uid, video=vid, text=TEXTS[u], offsets=offs, lp=lp, lp_nomem=lq, lp_swapmem=lq))
            rows.append(dict(id=uid, video=vid, ref=TEXTS[u], hyp=TEXTS[u] if u == "u3" else "", logp=sum(lp),
                             logp_nomem=sum(lq)))
    with open(tmp / "units.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(units[0]))
        w.writeheader()
        w.writerows(units)
    with open(tmp / "test.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    with open(tmp / "train.jsonl", "w") as f:
        f.write(json.dumps(dict(id="t1", text="cooking cooking pasta")) + "\n")
    yaml.safe_dump(dict(data=dict(units=str(tmp / "units.csv"), test=str(tmp / "test.jsonl"),
                                  train=str(tmp / "train.jsonl")), model=dict(memory=dict(content=content))),
                   open(run / "config.yaml", "w"))
    with open(ev / "tokens.jsonl", "w") as f:
        for t in toks:
            f.write(json.dumps(t) + "\n")
    with open(ev / "units.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return ev


def test_lemma_maps_forms_together_and_keeps_news():
    assert [analyses.lemma(w) for w in ("signs", "stories", "boxes", "Alex's", "news", "new")] == \
        ["sign", "story", "box", "alex", "news", "new"]


def test_mentions_buckets_regression_and_recall(tmp_path, capsys):
    ev = build(tmp_path)
    res = analyses.main(["mentions", "--eval", str(ev), "--baseline", str(ev), "--n", "200"])
    out = capsys.readouterr().out
    # every bucket's mean gain equals the planted gain of that mention number
    for bucket, g in (("1st mention", 0.0), ("2nd mention", 1.0), ("3rd+ mention", 2.0)):
        line = next(l for l in out.splitlines() if l.strip().startswith(bucket))
        assert abs(float(line.split()[3]) - g) < 1e-9, line
    assert res["coef"][1] > 0.5                                 # gain rises with the mention index
    assert "term recall" in out and "WARNING" not in out
    # stop words are not mentions ("again" is one): u2 cooking + pasta, u3 pasta + cooking, in 6 conversations
    assert res["n"] == 6 * (2 + 2)


def test_mentions_warns_for_text_memory(tmp_path, capsys):
    ev = build(tmp_path, content="video_text")
    analyses.main(["mentions", "--eval", str(ev), "--n", "50"])
    assert "WARNING" in capsys.readouterr().out


def test_deaf_and_ordinary_words_are_not_names():
    names, lower = {"right", "alex", "deaf"}, {"right", "deaf"}
    f = lambda w, first: analyses.corrected_kind(w, first, names, lower)
    assert [f("Deaf", False), f("deaf", False), f("right", False), f("Right", True), f("Cooking", True)] == ["content"] * 5
    assert [f("Maine", False), f("Alex", True), f("Alex", False)] == ["name"] * 3
    assert analyses.mention_kind("deaf", False, names) == "name"                 # the first rule, kept for comparison


def test_word_recovery_table(tmp_path, capsys):
    ev = build(tmp_path)                                                         # u3 is translated perfectly, u2 is empty
    base = tmp_path / "base"
    base.mkdir()
    rows = list(csv.DictReader(open(ev / "units.csv")))
    with open(base / "units.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([dict(r, hyp="") for r in rows])
    analyses.main(["mentions", "--eval", str(ev), "--baseline", str(base), "--n", "50"])
    out = capsys.readouterr().out.split("word recovery by mention number (all words)")[1].splitlines()
    third = next(l for l in out if l.strip().startswith("3rd+"))
    assert "100.0000" in third and "without 0.0  with 100.0" in third
