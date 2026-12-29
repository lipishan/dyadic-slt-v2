"""Compare the settings a run saved (runs/<run>/config.yaml) with a config file as it reads today.

  python eval/compare_config.py --run runs/X_s1 --config configs/X.yaml

Prints every setting that differs (or exists on one side only), or "same settings". The run's seed is ignored.
Note: `train.py --check_memory` rewrites a run folder's config.yaml, so a run checked again later shows the settings
of that check, not of its own training.
"""
import argparse
import os
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model.config import load_config  # noqa: E402


def flatten(d, pre=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{pre}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def differences(saved, now):
    """-> list of (setting, value in the run, value today); missing on one side = '(not set)'."""
    a, b = flatten(saved), flatten(now)
    a.pop("seed", None)
    out = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k, "(not set)"), b.get(k, "(not set)")
        if va != vb:
            out.append((k, va, vb))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    saved = yaml.safe_load(open(os.path.join(a.run, "config.yaml"), encoding="utf-8"))
    diff = differences(saved, load_config(a.config))
    if not diff:
        print("same settings")
    for k, va, vb in diff:
        print(f"{k}: run {va!r} | today {vb!r}")
    return diff


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
