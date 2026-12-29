import os
import sys

import pytest

pytest.importorskip("matplotlib")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from plots import paper_figures as pf  # noqa: E402

TEXT = """
memory gain per word by mention number (content words), nats
  group                                   n     mean  95% CI
  1st mention                          4960   0.0160  [0.0037, 0.0279]
  2nd mention                          1380   0.1565  [0.1193, 0.2022]
  3rd+ mention                         1353   0.2137  [0.1663, 0.2756]

memory gain per word by mention number (name words), nats
  group                                   n     mean  95% CI
  1st mention                           605   0.0448  [-0.0236, 0.1374]
  2nd mention                           220   0.9119  [0.5646, 1.3303]
  3rd+ mention                          546   0.6631  [0.4090, 0.8959]
"""


def test_mentions_reads_the_right_table_and_missing_files_are_skipped(tmp_path):
    d = tmp_path / "runs" / "after_ablations"
    d.mkdir(parents=True)
    (d / "2.mentions.txt").write_text(TEXT)
    t = pf.read_table(str(d / "2.mentions.txt"), "(name words)")
    assert t["1st mention"] == (0.0448, -0.0236, 0.1374) and len(t) == 3
    out = tmp_path / "out"
    assert pf.main(["--runs", str(tmp_path / "runs"), "--out", str(out), "--only", "mentions", "memory_size"]) == 0
    assert sorted(os.listdir(out)) == ["mentions.pdf", "mentions.png"]
