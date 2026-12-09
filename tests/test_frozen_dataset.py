"""DyadASL v1 is frozen (2026-12-09): it must never change. A new version gets a new file name."""
import csv
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "dataset", "dyadasl_v1.csv")
META = os.path.join(ROOT, "dataset", "dyadasl_v1.meta.json")


def test_v1_unchanged():
    meta = json.load(open(META))
    assert hashlib.sha256(open(CSV, "rb").read()).hexdigest() == meta["sha256"]


def test_v1_matches_the_frozen_split_and_rules():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    split = {}
    for f in ("dyadic_split_v1.csv", "dyadic_split_v1_additions.csv"):
        split.update({r["video"]: r["split"] for r in csv.DictReader(open(os.path.join(ROOT, "splits", f)))})
    assert all(r["split"] == split[r["video"]] for r in rows)
    assert all(r["target"] == "no" for r in rows if r["memory_only"] == "yes")
    assert all(r["target"] in ("yes", "no") for r in rows)
