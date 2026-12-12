"""Experiment configs: YAML files with three sections (data, model, train). `base: other.yaml` (or a list) inherits
from other files (paths relative to this file); later values win, nested dicts merge. A value `null` removes the
inherited value (e.g. model: {memory: null} = no memory)."""
import copy
import os

import yaml


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and v:
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    bases = cfg.pop("base", None) or []
    if isinstance(bases, str):
        bases = [bases]
    out = {}
    for b in bases:
        out = merge(out, load_config(os.path.join(os.path.dirname(path), b)))
    out = merge(out, cfg)
    out["name"] = os.path.splitext(os.path.basename(path))[0]      # the experiment is named after its own file
    return out
