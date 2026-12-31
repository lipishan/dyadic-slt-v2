import os
import sys

import pytest

pytest.importorskip("matplotlib")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from plots import paper_figures as pf  # noqa: E402

TEXT = """
memory gain per word by mention number (content words, corrected), nats
  group                                   n     mean  95% CI
  1st mention                          4960   0.0160  [0.0037, 0.0279]
  2nd mention                          1380   0.1565  [0.1193, 0.2022]
  3rd+ mention                         1353   0.2137  [0.1663, 0.2756]

memory gain per word by mention number (names, corrected), nats
  group                                   n     mean  95% CI
  1st mention                           605   0.0448  [-0.0236, 0.1374]
  2nd mention                           220   0.9119  [0.5646, 1.3303]
  3rd+ mention                          546   0.6631  [0.4090, 0.8959]
"""


def test_mentions_reads_the_right_table_and_missing_files_are_skipped(tmp_path):
    d = tmp_path / "runs" / "after_ablations"
    d.mkdir(parents=True)
    (d / "2.mentions.txt").write_text(TEXT)
    t = pf.read_table(str(d / "2.mentions.txt"), "(names, corrected)")
    assert t["1st mention"] == (0.0448, -0.0236, 0.1374) and len(t) == 3
    out = tmp_path / "out"
    assert pf.main(["--runs", str(tmp_path / "runs"), "--out", str(out), "--only", "mentions", "memory_size"]) == 0
    assert sorted(os.listdir(out)) == ["mentions.pdf", "mentions.png"]


def test_two_panel_figure_needs_the_new_tables_and_masked_streams_reads_the_gains(tmp_path, capsys):
    d = tmp_path / "runs" / "after_ablations"
    d.mkdir(parents=True)
    (d / "2.mentions.txt").write_text(TEXT)
    (d / "6.gains_hide_same.txt").write_text("""
system                       targets NLL/word mem   no mem     gain  95% CI (by conversation)
all_streams                      676       2.8325   2.9018   0.0693  [0.0548, 0.0828]
no_face                          676       3.0034   3.1004   0.0970  [0.0785, 0.1158]
no_hands                         676       3.9722   4.1911   0.2189  [0.1759, 0.2785]
no_body                          676       3.2302   3.3616   0.1313  [0.1103, 0.1513]

paired differences in memory gain (same targets), nats per word
  no_face - all_streams                           676  +0.0277  [+0.0155, +0.0448]
""")
    a = ["--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "out"), "--only", "mention_recovery", "masked_streams"]
    assert pf.main(a) == 0 and "run the analysis again" in capsys.readouterr().out
    assert sorted(os.listdir(tmp_path / "out")) == ["masked_streams.pdf", "masked_streams.png"]
    rows = "\n  1st mention   605   0.1  [-0.2, 0.3]\n  2nd mention   220   0.9  [0.5, 1.3]\n  3rd+ mention   546   0.6  [0.4, 0.8]\n"
    (d / "2.mentions.txt").write_text("".join(f"\n{t} ({g}): x{rows}" for t in (
        "memory gain per word by mention number", "word recovery by mention number")
        for g in ("content words, corrected", "names, corrected")))
    assert pf.main(a) == 0 and "mention_recovery.pdf" in os.listdir(tmp_path / "out")


def test_whose_history_uses_the_saved_likelihoods_of_the_same_segments(tmp_path, capsys):
    head = "id,video,ref,logp,logp_nomem,logp_swapmem\n"
    a = ["--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "out"), "--only", "whose_history"]
    for name, better in (("", 4), ("_mem-self", 3), ("_mem-partner", 2)):   # 2 words per segment, no history = -20
        d = tmp_path / "runs" / pf.MAIN / f"eval_test{name}"
        d.mkdir(parents=True)
        (d / "units.csv").write_text(head + "".join(f"s{i},v{i % 3},two words,{-20 + better},-20,-22\n" for i in range(6)))
    assert pf.main(a) == 0
    out = capsys.readouterr().out
    for x in ("6 segments", "Unrelated conversation   -1.000", "Current signer only      +1.500", "Partner only             +1.000",
              "Both signers             +2.000", "both - unrelated conversation   +3.000", "both - current signer only      +0.500"):
        assert x in out, out
    assert "whose_history.pdf" in os.listdir(tmp_path / "out")
    (d / "units.csv").write_text(head + "s0,v0,two words,-18,-20,-22\n")    # a run that scored fewer segments is refused
    assert pf.main(a) == 1 and "not scored on the same segments" in capsys.readouterr().out
