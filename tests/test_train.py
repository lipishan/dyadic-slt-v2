import glob
import json
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
from helpers_pipeline import load_train, make_data, write_config  # noqa: E402
from model.config import load_config  # noqa: E402

EXPERIMENTS = sorted(p for p in glob.glob(os.path.join(ROOT, "configs", "*.yaml"))
                     if not os.path.basename(p).startswith(("base_", "data_", "memory_")))


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: os.path.basename(p))
def test_every_experiment_config_is_complete_and_its_memory_options_are_valid(path):
    from model.encoder import Adapter, LayerMix
    from model.memory import Memory
    cfg = load_config(path)
    assert cfg["name"] == os.path.splitext(os.path.basename(path))[0]
    for k in ("train", "valid", "features"):
        assert cfg["data"].get(k), (path, k)
    assert cfg["model"]["decoder"] in ("t5", "qwen") and cfg["model"]["video_mode"] == cfg["data"]["mode"]
    init = cfg.get("train", {}).get("init_from")
    if not os.path.basename(path).startswith("stage1a"):
        assert init and "{seed}" in init, path                    # every later stage starts from the stage before
    mem = cfg["model"].get("memory")
    if mem is not None:
        assert cfg["data"].get("memory_dir")
        mc = dict(mem)
        if mc.get("state_impl") == "official":
            mc["state_impl"] = "torch"                              # mamba_ssm not installed in tests
        text = mc.get("content", "video") != "video"
        if text:
            assert cfg["data"].get("mem_texts")
        Memory(LayerMix(12), Adapter(768, 16), d_model=16, text_embed=torch.nn.Embedding(5, 8) if text else None,
               text_dim=8 if text else None, **mc)


def test_main_and_ablation_configs_differ_only_where_intended():
    main = load_config(os.path.join(ROOT, "configs", "dyadic_mem_t5.yaml"))
    assert main["model"]["memory"]["state"] == "mamba" and main["model"]["memory"]["bank_cap"] is None
    abl = load_config(os.path.join(ROOT, "configs", "abl_core_titans.yaml"))
    assert abl["model"]["memory"]["state"] == "titans"
    assert {k: v for k, v in abl["model"]["memory"].items() if k != "state"} == \
           {k: v for k, v in main["model"]["memory"].items() if k != "state"}
    assert abl["data"] == main["data"] and abl["train"] == main["train"]
    nomem = load_config(os.path.join(ROOT, "configs", "dyadic_nomem_t5.yaml"))
    assert nomem["model"].get("memory") is None and nomem["data"] == main["data"]


@pytest.mark.parametrize("kind", ["t5", "qwen"])
def test_train_end_to_end_and_resume(tmp_path, kind):
    train = load_train()
    root = make_data(str(tmp_path))
    cfg = write_config(root, f"tiny_{kind}", kind)
    train.main([cfg, "--seed", "1"])
    run = f"{root}/runs/tiny_{kind}_s1"
    log = [json.loads(l) for l in open(f"{run}/log.jsonl")]
    assert len(log) == 2 and all(k in log[0] for k in ("valid_nll", "video_gap", "memory_gap"))
    assert log[-1]["video_gap"] != 0 and log[-1]["memory_gap"] != 0     # swaps happened (2 valid conversations)
    assert os.path.exists(f"{run}/best/model.pt") and os.path.exists(f"{run}/last/train_state.pt")
    # resume: two more epochs from last
    import yaml
    c = yaml.safe_load(open(cfg))
    c["train"]["epochs"] = 3
    yaml.safe_dump(c, open(cfg, "w"))
    train.main([cfg, "--seed", "1", "--resume"])
    log = [json.loads(l) for l in open(f"{run}/log.jsonl")]
    assert [r["epoch"] for r in log] == [1, 2, 3]


def test_init_from_previous_stage(tmp_path):
    train = load_train()
    root = make_data(str(tmp_path))
    train.main([write_config(root, "nomem", memory=False), "--seed", "1"])
    cfg = write_config(root, "mem", extra=dict(train=dict(init_from=f"{root}/runs/nomem_s{{seed}}/best", epochs=1)))
    train.main([cfg, "--seed", "1"])
    with pytest.raises(SystemExit):
        train.main([cfg, "--seed", "2"])                              # seed 2 of the earlier stage does not exist


def test_freeze_shubert_option_is_wired():
    cfg = load_config(os.path.join(ROOT, "configs", "stage1a_ytasl_single_t5_frozen_shubert.yaml"))
    assert cfg["model"]["freeze_shubert"] is True and cfg["model"]["video_mode"] == "streams"
    src = open(os.path.join(ROOT, "model", "translator.py")).read()
    assert 'cfg.get("freeze_shubert")' in src
