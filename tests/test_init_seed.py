"""train.py --init_seed (2026-12-29): seeds 2-3 of a stage-3 run start from seed 1's checkpoint."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))


def test_seed2_starts_from_seed1_checkpoint(tmp_path, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import yaml
    from helpers_pipeline import load_train, make_data, write_config
    root = make_data(str(tmp_path))
    train = load_train()
    start = write_config(root, "start", extra=dict(train=dict(epochs=1)))
    train.main([start, "--seed", "1"])
    cfg = write_config(root, "next", extra=dict(train=dict(epochs=1, init_from=f"{root}/runs/start_s{{seed}}/best")))
    with pytest.raises(SystemExit, match="start_s2/best not found"):     # without --init_seed: looks for seed 2's start
        train.main([cfg, "--seed", "2"])
    os.remove(f"{root}/runs/next_s2/config.yaml")
    capsys.readouterr()
    train.main([cfg, "--seed", "2", "--init_seed", "1"])
    out = capsys.readouterr().out
    assert f"init from {root}/runs/start_s1/best" in out
    saved = yaml.safe_load(open(f"{root}/runs/next_s2/config.yaml"))
    assert saved["seed"] == 2 and saved["init_seed"] == 1
    assert os.path.exists(f"{root}/runs/next_s2/best")


def test_patience_override_is_used_and_saved(tmp_path, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import yaml
    from helpers_pipeline import load_train, make_data, write_config
    root = make_data(str(tmp_path))
    train = load_train()
    cfg = write_config(root, "pat", extra=dict(train=dict(epochs=1, patience=5)))
    train.main([cfg, "--seed", "3", "--patience", "3"])
    saved = yaml.safe_load(open(f"{root}/runs/pat_s3/config.yaml"))
    assert saved["train"]["patience"] == 3 and saved["seed"] == 3
