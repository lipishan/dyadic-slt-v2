"""data/dataset_stats.py (user, 2026-12-31): the dataset tables, on a tiny hand-made conversation."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from data.dataset_stats import recurrence, segments, split_stats, turns_of  # noqa: E402


def H(units, rel, dist, same=False):
    return dict(units=units, rel=rel, dist=dist, same_turn=same)


UNITS = {"V__1": dict(id="V__1", signer="Alex", text="I visited Paris with my sister."),
         "V__2": dict(id="V__2", signer="Kim", text="Did you like the food?"),
         "V__3": dict(id="V__3", signer="Alex", text="The food in Paris was great."),
         "V__4": dict(id="V__4", signer="Alex", text="My sister loved the museum."),
         "V__5": dict(id="V__5", signer="Kim", text="Museum trips are fun, Paris too.")}
# turns: 1 Alex (V__1), 2 Kim (V__2), 3 Alex (V__3 + V__4), 4 Kim (V__5)
ITEMS = [dict(id="V__2", video="V", signer="Kim", turn_id="2", start=5.0, end=7.0, text=UNITS["V__2"]["text"],
              history=[H(["V__1"], "partner", 1)]),
         dict(id="V__3", video="V", signer="Alex", turn_id="3", start=8.0, end=10.0, text=UNITS["V__3"]["text"],
              history=[H(["V__2"], "partner", 1), H(["V__1"], "self", 2)]),
         dict(id="V__4", video="V", signer="Alex", turn_id="3", start=10.0, end=13.0, text=UNITS["V__4"]["text"],
              history=[H(["V__3"], "self", 0, True), H(["V__2"], "partner", 1), H(["V__1"], "self", 2)]),
         dict(id="V__5", video="V", signer="Kim", turn_id="4", start=14.0, end=16.0, text=UNITS["V__5"]["text"],
              history=[H(["V__3", "V__4"], "partner", 1), H(["V__2"], "self", 2), H(["V__1"], "partner", 3)])]
NAMES, LOWER = {"alex", "kim"}, {"visited", "the", "food", "museum", "trips", "are", "fun"}


def test_segments_need_stream_files():
    keep, dropped = segments(ITEMS, {"V__2": {}, "V__3": {}, "V__4": {}})
    assert [i["id"] for i in keep] == ["V__2", "V__3", "V__4"] and dropped == ["V__5"]


def test_turns_counts_and_preceding_turns():
    tags = {"V__3": dict(answers_partner=1), "V__5": dict(overlaps_partner=1)}
    st = split_stats(ITEMS, UNITS, tags, NAMES, LOWER)
    assert st["segments"] == 4 and st["turns"] == 3 and st["multi"] == 1 and st["conversations"] == 1
    assert st["signers"] == 2
    assert st["max_prec"] == 3 and st["median_prec"] == 2.0          # [1, 2, 2, 3]: dist 0 is not a preceding turn
    assert abs(st["hours"] * 3600 - 9.0) < 1e-9                         # 2 + 2 + 3 + 2 seconds
    assert st["median_dur"] == 2.0                                      # turns: 2, 5, 2 s
    assert abs(st["q"] - 100 / 3) < 1e-9 and abs(st["overlap"] - 100 / 3) < 1e-9 and st["backchannel"] == 0
    assert len(turns_of(ITEMS)[("V", "3", "Alex")]) == 2


def test_recurrence_uses_only_preceding_turns_and_who_said_it():
    T = turns_of(ITEMS)
    alex = recurrence(T[("V", "3", "Alex")], UNITS, NAMES, LOWER)
    # turn 3: "food" (partner, turn 2), "Paris" (self, turn 1: a name), "sister" (self, turn 1), "museum" new.
    assert sorted(p for p in alex["content"] if p) == ["partner", "self"]
    assert alex["name"] == ["self"]
    kim = recurrence(T[("V", "4", "Kim")], UNITS, NAMES, LOWER)
    # turn 4: "museum" in turn 3 (partner), "Paris" in turns 1 and 3 (both Alex = partner), "trips" / "fun" new
    assert kim["name"] == ["partner"] and "partner" in kim["content"]
    # a word repeated only inside the current turn is not recurring: "museum" is new in turn 3 (V__4 only)
    assert alex["content"].count(None) >= 1


def test_self_partner_both_shares():
    st = split_stats(ITEMS, UNITS, {}, NAMES, LOWER)
    assert abs(st["self_only"] + st["partner_only"] + st["both"] - 100) < 1e-9
    assert st["rec_name"] > 0 and st["rec_content"] > 0


def test_main_runs_on_files(tmp_path, capsys):
    import csv
    import json
    import yaml
    from data.dataset_stats import main
    lists = {}
    for s, its in (("train", ITEMS[:2]), ("valid", ITEMS[2:3]), ("test", ITEMS[3:])):
        lists[s] = str(tmp_path / f"{s}.jsonl")
        with open(lists[s], "w") as f:
            for it in its:
                f.write(json.dumps(it) + "\n")
    with open(tmp_path / "units.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "signer", "text"])
        w.writeheader()
        w.writerows(UNITS.values())
    with open(tmp_path / "streams.csv", "w", newline="") as f:
        f.write("id,npz\n" + "".join(f"{u},{u}.npz\n" for u in UNITS))
    rows = [dict(video="V", lines=k.split("__")[1], turn_id=i, start=i * 3, end=i * 3 + 2, signer=u["signer"],
                 signer_role="", text=u["text"], split="train", target="yes", overlaps_partner="False",
                 likely_backchannel="False") for i, (k, u) in enumerate(UNITS.items(), 1)]
    with open(tmp_path / "ds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    yaml.safe_dump(dict(data=dict(lists, units=str(tmp_path / "units.csv"), features=str(tmp_path / "streams.csv"))),
                   open(tmp_path / "d.yaml", "w"))
    json.dump(dict(hosts=["Alex"]), open(tmp_path / "meta.json", "w"))
    with open(tmp_path / "names.csv", "w", newline="") as f:
        f.write("person_id,name,status,videos\nAlex,Alex,auto,V\nKim,Kim,auto,V\n")
    assert main(["--data_config", str(tmp_path / "d.yaml"), "--dataset", str(tmp_path / "ds.csv"),
                 "--split_meta", str(tmp_path / "meta.json"), "--names", str(tmp_path / "names.csv")]) == 0
    out = capsys.readouterr().out
    assert "| Translation segments | 2 | 1 | 1 | 4 |" in out and "Number of distinct hosts | 1 (Alex)" in out
    assert "| Unique signers | 2 | 1 | 1 | 2 |" in out


def test_signers_are_persons_not_labels():
    from data.dataset_stats import people, person_of, signer_set
    person = person_of([dict(person_id="Renca", name="Renca Dunn", videos="A B"),
                        dict(person_id="Renca", name="RENCA DUNN", videos="C"),
                        dict(person_id="CJ", name="CJ Jones", videos="A"), dict(person_id="CJ", name="CJ JONES",
                                                                              videos="C"),
                        dict(person_id="A:Interpreter", name="Interpreter", videos="A")])
    its = [dict(id=f"{v}__{i}", video=v, signer=s) for i, (v, s) in enumerate(
        [("A", "Renca Dunn"), ("C", "RENCA DUNN"), ("A", "CJ Jones"), ("C", "CJ JONES"), ("A", "Interpreter"),
         ("C", "Claudia and Isidore"), ("C", "Nobody")])]
    assert signer_set(its, person) == {"Renca", "CJ", "A:Interpreter", "nobody"}     # "and" label left out
    rows = [dict(video=i["video"], lines=i["id"].split("__")[1],
                 signer_role="unnamed_interpreter" if i["signer"] == "Interpreter" else "") for i in its]
    host, guest, other, groups = people(its, rows, {"Renca"}, person)
    assert set(host) == {"Renca"} and set(other) == {"A:Interpreter"} and set(guest) == {"CJ", "nobody"}
    assert host["Renca"] == {"Renca Dunn", "RENCA DUNN"} and groups == {"Claudia and Isidore"}


def test_label_missing_from_table_joins_its_spelling_twin():
    from data.dataset_stats import person_of
    missing = {}
    person = person_of([dict(person_id="ARTURO RUVALCABA", name="ARTURO RUVALCABA", videos="A")], missing)
    assert person("B", "Arturo Ruvalcaba") == "ARTURO RUVALCABA"          # not 'B:Arturo Ruvalcaba'
    assert person("C", "Nobody Here") == person("D", "Nobody Here")      # one person in every video
    assert missing == {"Arturo Ruvalcaba": "ARTURO RUVALCABA", "Nobody Here": "(new person)"}
