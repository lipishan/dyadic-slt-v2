import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import apply_review as ar  # noqa: E402


def U(video, lines, conf="plausible", kind="single_source", **kw):
    u = dict(video=video, lines=lines, start="10.0", end="14.0", duration="4.0", signer="Alex", signer_role="",
             confidence=conf, plausible_kind=kind if conf == "plausible" else "", memory_only="",
             text="One two three four five six.", words="6", tool_start="", tool_end="", tool_signer="")
    u.update(kw)
    return u


def A(sec, video, lines, answer="", start="", end=""):
    return {(sec, video, lines): dict(section=sec, video=video, lines=lines, answer=answer, start=start, end=end)}


def run(units, answers, edits=None, split=None):
    return ar.apply(units, answers, edits or {}, split or {"V": "test", "M": "train"})


def test_answers_change_units_as_agreed():
    units = [U("V", "1", "suspicious"), U("V", "2", "suspicious"), U("V", "3", "suspicious"),
             U("V", "tool 4", kind="tool_only"), U("V", "tool 5", kind="tool_only"),
             U("V", "6", kind="disputed", tool_start="11.0", tool_end="13.0", tool_signer="Bo"),
             U("V", "7", kind="disputed"), U("V", "8", kind="disputed"), U("V", "9"),
             U("V", "10", "suspicious")]
    ans = {**A("C", "V", "1", "ok"), **A("C", "V", "2", "start_off", "11.5", "13.5"), **A("C", "V", "3", "unsure"),
           **A("F", "V", "tool 4", "signs"), **A("F", "V", "tool 5", "nobody"), **A("D", "V", "6", "tool"),
           **A("D", "V", "7", "both_wrong"), **A("D", "V", "8", "both_wrong", "20", "22"),
           **A("C", "V", "99", "ok")}
    out, log, unmatched = run(units, ans)
    by = {u["lines"]: u for u in out}
    assert sorted(by) == ["1", "10", "2", "3", "6", "8", "9", "tool 4"]          # tool 5 and 7 removed
    assert by["1"]["target"] == "yes" and by["10"]["target"] == "no"            # 10: suspicious, not reviewed
    assert (by["2"]["start"], by["2"]["end"], by["2"]["duration"], by["2"]["target"]) == ("11.5", "13.5", "2.000", "yes")
    assert (by["3"]["target"], by["3"]["target_reason"]) == ("no", "review: unsure")
    assert by["tool 4"]["target"] == "yes"
    assert (by["6"]["start"], by["6"]["end"], by["6"]["signer"]) == ("11.0", "13.0", "Bo")
    assert (by["8"]["start"], by["8"]["end"]) == ("20", "22")
    assert by["9"]["split"] == "test" and unmatched == [("C", "V", "99")]


def test_memory_only_roles_and_same_numbering():
    units = [U("M", "1", memory_only="yes"), U("V", "2", signer_role="several"), U("V", "3", signer_role="context_clip"),
             U("V", "4", signer_role="interpreter_for"), U("OaSmZgZIbeI", "tool 9", "suspicious")]
    out, _, unmatched = run(units, A("C", "OaSmZgZIbeI", "9", "start_off", "343.04", "375.38"))
    t = {u["lines"]: (u["target"], u["target_reason"]) for u in out}
    assert t["1"] == ("no", "memory-only video") and t["2"] == ("no", "signer role several")
    assert t["3"] == ("no", "signer role context_clip") and t["4"] == ("yes", "")
    oas = [u for u in out if u["video"] == "OaSmZgZIbeI"][0]
    assert (oas["start"], oas["target"]) == ("343.04", "yes") and not unmatched


def test_text_edits():
    assert ar.apply_text_edit("A b c. Then more that it may be unnecessarily done now.", "keep_until",
                              "that it may be unnecessarily") == "A b c. Then more that it may be unnecessarily"
    assert ar.apply_text_edit("Hello there. Chris says this. Bye now.", "remove", "Chris says this.") == \
        "Hello there. Bye now."
    out, log, _ = run([U("V", "13", text="Hello there. Chris says this. Bye now.")], {},
                      {("V", "13"): dict(action="remove", text="Chris says this.")})
    assert out[0]["text"] == "Hello there. Bye now." and out[0]["words"] == "4"


def test_repo_answers_and_edits_load():
    ans = ar.read_answers()
    assert ans[("D", "QaEHGIODZDs", "13")]["answer"] == "annotator2"
    assert ans[("F", "Uprhsf-071M", "tool 3")]["answer"] == "nobody"
    import csv
    edits = list(csv.DictReader(open(ar.TEXT_EDITS, encoding="utf-8")))
    assert {e["action"] for e in edits} <= {"keep_until", "remove"}


def test_same_numbering_copies_dropped_and_second_answers_not_unmatched():
    units = [U("OaSmZgZIbeI", "9"), U("OaSmZgZIbeI", "tool 9"), U("OaSmZgZIbeI", "tool 7"), U("V", "22", "suspicious")]
    out, log, unmatched = run(units, {**A("C", "V", "22", "ok"), **A("D", "V", "22", "annotator2")})
    assert sorted((u["video"], u["lines"]) for u in out) == [("OaSmZgZIbeI", "9"), ("OaSmZgZIbeI", "tool 7"), ("V", "22")]
    assert not unmatched and "removed 1 tool copies" in log[0]
