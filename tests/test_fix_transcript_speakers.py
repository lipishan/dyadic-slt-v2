"""Tests for data/fix_transcript_speakers.py: unlabeled paragraphs continue the previous speaker."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "data", "fix_transcript_speakers.py")
sys.path.insert(0, os.path.join(ROOT, "data"))
import fix_transcript_speakers as fx  # noqa: E402

SPEAKERS = {"Alex": {"role": "host"}, "CAROLINE SOLOMON": {"role": "guest"}}


def T(speaker, raw, text, section="interview"):
    return dict(speaker=speaker, speaker_raw=raw, text=text, section=section)


def test_continuation_paragraphs_go_to_previous_speaker():
    data = {"speakers": SPEAKERS, "turns": [
        T("Alex", None, "Transcript: DAILY MOTH (ALEX): Happy New Year!"),
        T("CAROLINE SOLOMON", "DR. CAROLINE SOLOMON", "Absolutely, a big change."),
        T("Alex", None, "There are many ways to be deaf here. We have almost 60 years."),   # hers
        T("Alex", None, "DAILY MOTH (ALEX): What was the moment?"),
        T(None, None, "[Image of the campus]"),
        T("CAROLINE SOLOMON", "DR. CAROLINE SOLOMON", "I always admired NTID."),
        T("Alex", None, "So that's one. The other area is..."),                              # hers
        T("Alex", None, "Thank you for watching.", section="outro"),                         # host
    ]}
    fixed, ch = fx.fix_turns(data)
    assert [(i, o, n) for i, o, n, _ in ch] == [(3, "Alex", "CAROLINE SOLOMON"), (7, "Alex", "CAROLINE SOLOMON")]
    assert fixed["turns"][2]["speaker_orig"] == "Alex"
    assert fixed["turns"][7]["speaker"] == "Alex"                 # new section -> host
    assert data["turns"][2]["speaker"] == "Alex"                  # input not modified


def test_header_lines_name_the_next_line():
    data = {"speakers": {"Renca": {"role": "host"}, "Dana Miles": {"role": "guest"}}, "turns": [
        T(None, None, "Renca:"), T("Renca", None, "Welcome!"),
        T(None, None, "Dana:"), T("Renca", None, "Thanks for having me.")]}
    fixed, ch = fx.fix_turns(data)
    assert fixed["turns"][3]["speaker"] == "Dana Miles"
    assert ch[-1][3] == "name on the line above"


def test_cli_writes_new_folder_and_refuses_in_place(tmp_path):
    src, out = tmp_path / "tr", tmp_path / "fixed"
    src.mkdir()
    (src / "V.transcript.json").write_text(json.dumps({"speakers": SPEAKERS, "turns": [
        T("CAROLINE SOLOMON", "DR. CAROLINE SOLOMON", "Hi."), T("Alex", None, "More from her.")]}),
        encoding="utf-8")
    res = subprocess.run([sys.executable, SCRIPT, "--transcript_dir", str(src), "--out_dir", str(out)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "1 lines relabeled in 1 videos" in res.stdout
    assert json.load(open(out / "V.transcript.json"))["turns"][1]["speaker"] == "CAROLINE SOLOMON"
    assert json.load(open(src / "V.transcript.json"))["turns"][1]["speaker"] == "Alex"    # original kept
    res = subprocess.run([sys.executable, SCRIPT, "--transcript_dir", str(src), "--out_dir", str(src)],
                         capture_output=True, text=True)
    assert res.returncode != 0
