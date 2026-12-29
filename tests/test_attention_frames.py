import csv
import json
import os
import sys

import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval import analyses  # noqa: E402


def make(tmp_path, bank):
    """4 remembered turns of 1200 / 600 / 600 / 600 frames; the word was first said in the long one (oldest, j 3)"""
    run, ev = tmp_path / "run", tmp_path / "run" / "eval_test"
    ev.mkdir(parents=True)
    n = {"v__1": 1200, "v__2": 600, "v__3": 600, "v__4": 600}
    texts = {"v__1": "I met Amaree there", "v__2": "sure", "v__3": "okay", "v__4": "right", "v__5": "Amaree"}
    with open(tmp_path / "units.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "video", "signer", "text"])
        w.writerows([k, "v", "Renca", t] for k, t in texts.items())
    with open(tmp_path / "streams.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "frames"])
        w.writerows(n.items())
    hist = [dict(units=[f"v__{4 - j}"], rel="partner", dist=j + 1) for j in range(4)]
    (tmp_path / "test.jsonl").write_text(json.dumps(dict(id="v__5", video="v", text="Amaree", history=hist)) + "\n")
    data = dict(units=str(tmp_path / "units.csv"), test=str(tmp_path / "test.jsonl"), features=str(tmp_path / "streams.csv"))
    (run / "config.yaml").write_text(yaml.safe_dump(dict(data=data)))
    (ev / "tokens.jsonl").write_text(json.dumps(dict(id="v__5", video="v", text="Amaree", offsets=[[0, 6]])) + "\n")
    (ev / "attn.jsonl").write_text(json.dumps(dict(id="v__5", picks=[0, 1, 2, 3], attn=[dict(bank=bank)])) + "\n")
    return str(ev)


def lines(out, title):
    return next(l for l in out.split(title)[1].splitlines() if "all repeated-word tokens" in l)


@pytest.mark.parametrize("bank, turns, frames", [([.1, .1, .1, .2], 0.15, 0.0),        # even over frames: no preference
                                                 ([.05, .05, .1, .3], 0.35, 0.2)])     # a real preference stays
def test_long_turns_are_not_counted_as_a_preference(tmp_path, capsys, bank, turns, frames):
    analyses.main(["attention", "--eval", make(tmp_path, bank)])
    out = capsys.readouterr().out
    assert float(lines(out, "Bank attention").split()[4]) == pytest.approx(turns, abs=1e-3)
    assert float(lines(out, "The same, with chance").split()[4]) == pytest.approx(frames, abs=1e-3)
