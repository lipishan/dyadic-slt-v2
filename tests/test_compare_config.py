"""eval/compare_config.py: a run's saved settings vs a config file today."""
import os
import sys

import yaml

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
from eval.compare_config import differences, main  # noqa: E402
from model.config import load_config  # noqa: E402

CFG = os.path.join(HERE, "..", "configs", "dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen.yaml")


def test_same_settings_and_one_difference(tmp_path, capsys):
    run = tmp_path / "run_s1"
    run.mkdir()
    cfg = load_config(CFG)
    yaml.safe_dump(dict(cfg, seed=1), open(run / "config.yaml", "w"), sort_keys=False)    # as train.py saves it
    assert main(["--run", str(run), "--config", CFG]) == []
    assert "same settings" in capsys.readouterr().out
    cfg["model"]["memory"]["retrieve_k"] = 3
    cfg["train"]["extra"] = 1
    yaml.safe_dump(dict(cfg, seed=1), open(run / "config.yaml", "w"), sort_keys=False)
    d = dict((k, (a, b)) for k, a, b in differences(yaml.safe_load(open(run / "config.yaml")), load_config(CFG)))
    assert d == {"model.memory.retrieve_k": (3, 2), "train.extra": (1, "(not set)")}
