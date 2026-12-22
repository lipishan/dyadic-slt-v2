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
                     if not os.path.basename(p).startswith(("base_", "data_", "memory_", "recipe_")))
NOT_BUILT_YET = {"abl_text_pred.yaml", "abl_video_predtext.yaml"}   # text memory with ECHO: needs code


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: os.path.basename(p))
def test_every_experiment_config_is_complete_and_its_memory_options_are_valid(path):
    if os.path.basename(path) in NOT_BUILT_YET:
        pytest.skip("text memory for the ECHO memory is not built yet (2026-12-19)")
    from model.encoder import Adapter, LayerMix
    from model.memory import Memory
    cfg = load_config(path)
    assert cfg["name"] == os.path.splitext(os.path.basename(path))[0]
    for k in ("train", "valid", "features"):
        assert cfg["data"].get(k), (path, k)
    assert cfg["model"]["decoder"] in ("t5", "qwen") and cfg["model"]["video_mode"] == cfg["data"]["mode"]
    init = cfg.get("train", {}).get("init_from")
    name = os.path.basename(path)
    if name.startswith("stage2b_"):                                 # seeds repeat from 2b on: all 2b runs start from 2a seed 1
        assert init and init.startswith("runs/stage2a_") and init.endswith("_s1/best"), path
    elif not name.startswith("stage1_"):
        assert init and "{seed}" in init, path                    # every later stage starts from the stage before
    assert cfg["data"]["mode"] == "streams"                         # SHuBERT runs inside the model in every stage
    mem = cfg["model"].get("memory")
    if mem is not None:
        assert cfg["data"].get("batch_mem_frames")
        mc = dict(mem)
        if mc.get("state_impl") == "official":
            mc["state_impl"] = "torch"                              # mamba_ssm not installed in tests
        if mc.get("compressor_impl") == "official":
            mc["compressor_impl"] = "torch"
        text = mc.get("content", "video") != "video"
        if text or mc.get("entry_text"):
            assert cfg["data"].get("mem_texts")
        Memory(LayerMix(12), Adapter(768, 16), d_model=16,
               text_embed=torch.nn.Embedding(5, 8) if text or mc.get("entry_text") else None,
               text_dim=8 if text else None, **mc)


def twin(dec):
    """the 2b twin (memory off): Qwen's is named explicitly (user 2026-12-21), T5 / ByT5 keep the old name"""
    return "stage2b_openasl_twin_qwen" if dec == "qwen" else f"stage2b_openasl_nomem_{dec}"


def test_pipeline_chain_and_recipes():
    c = {os.path.splitext(os.path.basename(p))[0]: load_config(p) for p in EXPERIMENTS}
    for dec in ("t5", "byt5", "qwen"):
        assert c[f"stage1_ytasl_{dec}"]["train"]["total_steps"] == 250000
        assert c[f"stage1_ytasl_{dec}"]["train"]["label_smoothing"] == 0.2
        assert c[f"stage2a_openasl_{dec}"]["train"]["init_from"] == f"runs/stage1_ytasl_{dec}_s{{seed}}/best"
        for kind in ("mem", "nomem"):
            two_b = c[f"stage2b_openasl_mem_{dec}"] if kind == "mem" else c[twin(dec)]
            assert two_b["train"]["init_from"] == f"runs/stage2a_openasl_{dec}_s1/best"   # one 2a run for all seeds
            assert two_b["data"]["train"].endswith("_train_mixed.jsonl") and two_b["data"]["valid"].endswith(
                "_valid_mixed.jsonl")
            two_b_run = "hybrid_bimba" if (kind, dec) == ("mem", "qwen") else kind   # Qwen main = ECHO (BIMBA 2b, 2026-12-20)
            start = twin(dec) if kind == "nomem" else f"stage2b_openasl_{two_b_run}_{dec}"
            assert c[f"dyadic_{kind}_{dec}"]["train"]["init_from"] == f"runs/{start}_s{{seed}}/best"
            assert (c[f"dyadic_{kind}_{dec}"]["model"].get("memory") is not None) == (kind == "mem")
            assert (two_b["model"].get("memory") is not None) == (kind == "mem")
        a, b = c[f"stage2b_openasl_mem_{dec}"], c[twin(dec)]
        assert a["data"] == b["data"] and a["train"] == b["train"]          # the twin differs only in memory
        assert c[f"stage2a_openasl_{dec}"]["train"]["total_steps"] == 50000
    assert c["stage1_ytasl_byt5"]["model"]["decoder_name"] == "google/byt5-base"


def test_main_and_ablation_configs_differ_only_where_intended():
    main = load_config(os.path.join(ROOT, "configs", "dyadic_mem_qwen.yaml"))    # Qwen3 = main decoder (2026-12-16)
    m = main["model"]["memory"]                                          # ECHO memory (rebased 2026-12-19)
    assert m["entry_mode"] == "hybrid" and m["raw_turns"] == 2 and m["state"] == "none" and m["bank_cap"] is None
    assert m["n_persistent"] == 4 and main["train"]["init_from"] == "runs/stage2b_openasl_hybrid_bimba_qwen_s{seed}/best"
    assert main["model"]["decoder"] == "qwen"
    hy = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_hybrid_bimba_qwen.yaml"))
    assert m == hy["model"]["memory"]                     # same memory as the 2b ECHO run it starts from
    abl = load_config(os.path.join(ROOT, "configs", "abl_core_titans.yaml"))
    assert abl["model"]["memory"]["state"] == "titans"
    assert {k: v for k, v in abl["model"]["memory"].items() if k != "state"} == \
           {k: v for k, v in main["model"]["memory"].items() if k != "state"}
    assert abl["data"] == main["data"] and abl["train"] == main["train"]
    nomem = load_config(os.path.join(ROOT, "configs", "dyadic_nomem_qwen.yaml"))
    for f in os.listdir(os.path.join(ROOT, "configs")):                 # every ablation builds on the Qwen main system
        if f.startswith("abl_"):
            c = load_config(os.path.join(ROOT, "configs", f))
            assert c["model"]["decoder"] == "qwen" and "qwen" in c["train"]["init_from"], f
            assert "_t5_" not in str(c), f                              # no T5 run or path left anywhere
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
    cfg = load_config(os.path.join(ROOT, "configs", "stage1_ytasl_t5_frozen_shubert.yaml"))
    assert cfg["model"]["freeze_shubert"] is True and cfg["model"]["video_mode"] == "streams"
    src = open(os.path.join(ROOT, "model", "translator.py")).read()
    assert 'cfg.get("freeze_shubert")' in src


def test_gap_checks_score_exactly_the_same_targets(tmp_path):
    train = load_train()
    from model.build import make_dataset, make_loader
    root = make_data(str(tmp_path))
    cfg = load_config(write_config(root, "g"))
    d = cfg["data"]
    valid_ds = make_dataset(cfg, d["valid"], max_seconds=d["valid_max_seconds"])
    vl = make_loader(cfg, valid_ds, shuffle=False)
    gl = train.gap_loaders(cfg, valid_ds, vl, 2, d["valid_max_seconds"])
    ids = {k: sorted(i for b in L for i in b["ids"]) for k, L in gl.items()}
    first2 = sorted(valid_ds.items[i]["id"] for b in list(vl.batch_sampler)[:2] for i in b)
    assert ids["gap_own"] == ids["gap_swap_video"] == ids["gap_swap_memory"] == first2
    texts = {k: sorted(t for b in L for t in b["texts"]) for k, L in gl.items()}
    assert texts["gap_own"] == texts["gap_swap_video"]                 # same references, only the video differs
    sw = gl["gap_swap_video"].dataset
    assert all(r.get("video_from") == "swapped" for r in sw.items)


def test_cosine_schedule_and_label_smoothing():
    train = load_train()
    f = [train.lr_factor(s, 10, 110, "cosine") for s in (0, 9, 10, 60, 109, 200)]
    assert abs(f[0] - 0.1) < 1e-9 and abs(f[1] - 1) < 1e-9 and abs(f[2] - 1) < 1e-9
    assert abs(f[3] - 0.5) < 1e-9 and f[4] < 0.01 and f[5] == 0
    from helpers_model import config, fake_batch, tokenizer
    from model.translator import Translator
    torch.manual_seed(0)
    m = Translator(config("t5", memory=None), tokenizer("t5")).eval()
    b = fake_batch()
    with torch.no_grad():
        plain = m(b)
        sm = m(b, label_smoothing=0.2)
    # torch's definition: (1-e) * NLL + e * mean over classes of -log p
    r = m.score(b)
    n = r["ntok"].sum()
    want = 0.8 * (-r["logp"].sum() / n) + 0.2 * (-r["logp_mean"].sum() / n)
    assert torch.allclose(sm["loss"], want) and torch.allclose(plain["loss"], plain["nll"])
    assert torch.allclose(sm["nll"], plain["nll"])


def test_total_steps_budget_sets_epochs_and_stops(tmp_path):
    train = load_train()
    root = make_data(str(tmp_path))
    cfg = write_config(root, "budget", memory=False, extra=dict(train=dict(total_steps=3, epochs=99,
                                                                            label_smoothing=0.2)))
    train.main([cfg, "--seed", "1"])
    log = [json.loads(l) for l in open(f"{root}/runs/budget_s1/log.jsonl")]
    assert log[-1]["step"] == 3


def test_param_groups_rates_and_decay_only_on_matrices():
    train = load_train()
    from helpers_model import config, tokenizer
    from model.translator import Translator
    torch.manual_seed(0)
    m = Translator(config("t5", memory=dict(state="mamba", n_persistent=2)), tokenizer("t5"))
    t = dict(train.TRAIN_DEFAULTS, lr=1e-3, lr_decoder=2e-3, lr_shubert=3e-3, weight_decay=0.1)
    groups = {g["name"]: g for g in train.param_groups(m, t)}
    assert set(groups) == {"decoder", "decoder_nodecay", "new", "new_nodecay"}
    assert all(p.ndim >= 2 for g in ("decoder", "new") for p in groups[g]["params"])
    assert all(p.ndim < 2 for g in ("decoder_nodecay", "new_nodecay") for p in groups[g]["params"])
    assert groups["new"]["weight_decay"] == 0.1 and groups["new_nodecay"]["weight_decay"] == 0.0
    assert groups["decoder"]["lr"] == 2e-3 and groups["new"]["lr"] == 1e-3
    assert any(p is m.video.mix.w for p in groups["new_nodecay"]["params"])          # layer mix not decayed
    n_all = sum(1 for p in m.parameters() if p.requires_grad)
    assert sum(len(g["params"]) for g in groups.values()) == n_all


def test_log_has_train_nll_next_to_the_smoothed_loss(tmp_path, capsys):
    train = load_train()
    root = make_data(str(tmp_path))
    train.main([write_config(root, "ls", memory=False, extra=dict(train=dict(label_smoothing=0.2, epochs=1))),
                "--seed", "1"])
    rec = json.loads(open(f"{root}/runs/ls_s1/log.jsonl").readline())
    assert "train_nll" in rec and rec["train_loss"] != rec["train_nll"]
    out = capsys.readouterr().out
    assert "(nll " in out and " lr " in out


def test_no_hidden_length_skip_and_old_batch_frames_rejected():
    from model.build import DATA_DEFAULTS, data_cfg
    assert DATA_DEFAULTS["max_seconds"] is None and DATA_DEFAULTS["valid_max_seconds"] is None
    with pytest.raises(ValueError):
        data_cfg(dict(data=dict(batch_frames=100)))
    c = load_config(os.path.join(ROOT, "configs", "stage1_ytasl_t5.yaml"))
    assert c["data"].get("max_seconds") is None and c["data"]["max_tokens"] == 16000 and c["data"]["batch_size"] == 16
    b = load_config(os.path.join(ROOT, "configs", "stage1_ytasl_byt5.yaml"))
    assert b["model"]["gradient_checkpointing"] is True and b["data"]["batch_size"] == 16
    assert b["data"]["max_tokens"] == c["data"]["max_tokens"] == 16000           # ByT5 and T5: same batches
    assert not b["train"].get("grad_accum") or b["train"]["grad_accum"] == 1
    d = load_config(os.path.join(ROOT, "configs", "dyadic_mem_t5.yaml"))
    assert d["data"]["max_seconds"] == 60                                # the user's 60 s for dyadic training


def test_target_lengths_follow_the_decoder(tmp_path):
    from transformers import ByT5Tokenizer
    from helpers_model import tokenizer
    import model.build as mb
    tokenizer("t5").save_pretrained(tmp_path / "t5tok")
    ByT5Tokenizer().save_pretrained(tmp_path / "byt5tok")
    t5 = dict(model=dict(decoder="t5", decoder_name="x", tokenizer=str(tmp_path / "t5tok"), max_target_tokens=3))
    assert mb.target_lengths(t5, ["hello world", "hello"]) == [3, 2]     # words + </s>, cut at 3
    by = dict(model=dict(decoder="t5", decoder_name="y", tokenizer=str(tmp_path / "byt5tok"), max_target_tokens=99))
    assert mb.target_lengths(by, ["héllo"]) == [7]                       # 6 bytes + </s>


def test_memory_check_runs(tmp_path, capsys):
    train = load_train()
    root = make_data(str(tmp_path))
    assert train.main([write_config(root, "mc", extra=dict(data=dict(max_tokens=20))), "--seed", "1",
                       "--check_memory"]) == 0
    out = capsys.readouterr().out
    assert "largest padded batch" in out and "longest clip" in out and "memory check: all fit" in out
    assert not os.path.exists(f"{root}/runs/mc_s1/log.jsonl")           # nothing trained or logged


def test_short_test_run_logs_the_video_gap_every_n_steps(tmp_path, capsys):
    """--max_steps + --gap_every (ByT5 precision test, 2026-12-15): gap lines, no full validation at the end."""
    train = load_train()
    root = make_data(str(tmp_path))
    train.main([write_config(root, "gaps", memory=False), "--seed", "1", "--max_steps", "2", "--gap_every", "1"])
    log = [json.loads(l) for l in open(f"{root}/runs/gaps_s1/log.jsonl")]
    assert [r["step"] for r in log] == [1, 2] and all(r["gap"] and "video_gap" in r for r in log)
    out = capsys.readouterr().out
    assert "step 1: video_gap" in out and "short test done: 2 steps" in out


def test_byt5_precision_check_configs():
    c = {n: load_config(os.path.join(ROOT, "configs", f"stage1_ytasl_byt5_check_{n}.yaml"))
         for n in ("bf16", "fp32", "encfp32")}
    base = load_config(os.path.join(ROOT, "configs", "stage1_ytasl_byt5.yaml"))
    strip = lambda x: {k: v for k, v in x.items() if k != "name"}   # noqa: E731
    assert strip(c["bf16"]) == strip(base)
    assert c["fp32"]["train"]["bf16"] is False and c["fp32"]["model"] == base["model"]
    assert c["encfp32"]["model"]["encoder_fp32"] is True and c["encfp32"]["train"] == base["train"]



def test_stage1_reads_the_clean_youtube_asl_lists():
    """2026-12-16: 18 dyadic videos (1 dyadic test, 2 valid) were in YouTube-ASL train; stage 1 now uses lists_clean."""
    d = load_config(os.path.join(ROOT, "configs", "data_ytasl.yaml"))["data"]
    assert all("/lists_clean/" in d[k] for k in ("train", "valid", "test"))
    for dec in ("t5", "byt5", "qwen"):
        c = load_config(os.path.join(ROOT, "configs", f"stage1_ytasl_{dec}.yaml"))
        assert c["data"]["train"] == d["train"]


def test_training_refuses_to_overwrite_an_existing_run(tmp_path):
    train = load_train()
    root = make_data(str(tmp_path))
    cfg = write_config(root, "once", memory=False)
    train.main([cfg, "--seed", "1", "--max_steps", "1", "--gap_every", "1"])
    before = open(f"{root}/runs/once_s1/log.jsonl").read()
    with pytest.raises(SystemExit, match="already holds a run"):
        train.main([cfg, "--seed", "1", "--max_steps", "1", "--gap_every", "1"])
    assert open(f"{root}/runs/once_s1/log.jsonl").read() == before


def test_patience_per_stage():
    """user: stage 1 patience 3 (2026-12-16), stage 2b + twin 3, 2a and stage 3 keep 5 (2026-12-17)."""
    p = lambda name: load_config(os.path.join(ROOT, "configs", name))["train"]["patience"]   # noqa: E731
    for dec in ("t5", "byt5", "qwen"):
        assert p(f"stage1_ytasl_{dec}.yaml") == 3
        assert p(f"stage2a_openasl_{dec}.yaml") == 5
        assert p(f"stage2b_openasl_mem_{dec}.yaml") == 3 and p(f"{twin(dec)}.yaml") == 3
        assert p(f"dyadic_mem_{dec}.yaml") == 5 and p(f"dyadic_nomem_{dec}.yaml") == 5


def test_memory_only_training_freezes_the_rest_but_saves_everything(tmp_path, capsys):
    """stage 2b memory-only (2026-12-18): only memory.* changes; the checkpoint still holds adapter, decoder parts;
    the short test logs memory_gap next to video_gap."""
    import torch
    train = load_train()
    root = make_data(str(tmp_path))
    train.main([write_config(root, "full", memory=True), "--seed", "1"])
    cfg = write_config(root, "monly", memory=True,
                       extra=dict(model=dict(train_only_memory=True), train=dict(init_from=f"{root}/runs/full_s1/best")))
    train.main([cfg, "--seed", "1", "--max_steps", "2", "--gap_every", "1"])
    log = [json.loads(l) for l in open(f"{root}/runs/monly_s1/log.jsonl")]
    assert all("memory_gap" in r for r in log)
    assert "memory_gap" in capsys.readouterr().out
    train.main([cfg, "--seed", "2"])
    a = torch.load(f"{root}/runs/full_s1/best/model.pt", weights_only=False)["state"]
    b = torch.load(f"{root}/runs/monly_s2/best/model.pt", weights_only=False)["state"]
    assert set(a) == set(b)                                             # nothing missing from the checkpoint
    changed = {k for k in a if not torch.equal(a[k], b[k])}
    assert changed and all(k.startswith("memory.") for k in changed)


def test_memory_only_config():
    c = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_memonly_qwen.yaml"))
    m = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_mem_qwen.yaml"))
    assert c["model"]["train_only_memory"] is True and c["model"]["memory"] == m["model"]["memory"]
    assert c["train"]["init_from"] == "runs/stage2a_openasl_qwen_s1/best" and c["train"]["lr"] == 1e-3
    assert c["data"] == m["data"] and c["train"]["patience"] == 3


def test_memory_only_gold_text_config_and_training(tmp_path):
    c = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_memonly_goldtext_qwen.yaml"))
    m = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_memonly_qwen.yaml"))
    assert c["model"]["memory"]["content"] == "text" and c["data"]["mem_texts"] == "data-bin/openasl/lists/openasl_units.csv"
    assert c["model"]["train_only_memory"] is True and c["train"] == m["train"]
    assert {k: v for k, v in c["model"]["memory"].items() if k != "content"} == \
        {k: v for k, v in m["model"]["memory"].items() if k != "content"}
    import torch
    train = load_train()
    root = make_data(str(tmp_path))
    train.main([write_config(root, "full", memory=True), "--seed", "1"])
    cfg = write_config(root, "gt", memory=dict(state="mamba", n_persistent=2, content="text"),
                       extra=dict(model=dict(train_only_memory=True),
                                  data=dict(mem_texts=f"{root}/lists/units.csv"),
                                  train=dict(init_from=f"{root}/runs/full_s1/best")))
    train.main([cfg, "--seed", "1"])
    b = torch.load(f"{root}/runs/gt_s1/best/model.pt", weights_only=False)["state"]
    assert any(k.startswith("memory.text_pool") for k in b)


def test_memory_only_k8_config():
    c = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_memonly_k8_qwen.yaml"))
    m = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_memonly_qwen.yaml"))
    assert c["model"]["memory"]["n_queries"] == 8 and c["model"]["train_only_memory"] is True
    assert {k: v for k, v in c["model"]["memory"].items() if k != "n_queries"} == m["model"]["memory"]
    assert c["train"] == m["train"] and c["data"] == m["data"]


def test_reconstruction_training_logs_and_config(tmp_path, capsys):
    """option b (2026-12-18): train recon, valid memory_recon (epoch log and --gap_every lines); recon_texts is a
    target only and cannot be combined with mem_texts."""
    c = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_memonly_k8_recon_qwen.yaml"))
    k8 = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_memonly_k8_qwen.yaml"))
    assert c["model"]["recon_weight"] == 1.0 and c["model"]["recon_entries"] == 4
    assert c["data"]["recon_texts"] == "data-bin/openasl/lists/openasl_units.csv" and not c["data"].get("mem_texts")
    assert c["model"]["memory"] == k8["model"]["memory"] and c["train"] == k8["train"]
    train = load_train()
    root = make_data(str(tmp_path))
    cfg = write_config(root, "rec", memory=dict(state="mamba", n_persistent=2, n_queries=2),
                       extra=dict(model=dict(recon_weight=1.0), data=dict(recon_texts=f"{root}/lists/units.csv")))
    train.main([cfg, "--seed", "1"])
    log = [json.loads(l) for l in open(f"{root}/runs/rec_s1/log.jsonl")]
    assert all("train_recon_nll" in r and "memory_recon" in r for r in log)
    train.main([cfg, "--seed", "2", "--max_steps", "2", "--gap_every", "1"])
    gl = [json.loads(l) for l in open(f"{root}/runs/rec_s2/log.jsonl")]
    assert all("memory_recon" in r for r in gl) and "memory_recon" in capsys.readouterr().out
    from model.build import make_dataset
    bad = load_config(cfg)
    bad["data"]["mem_texts"] = f"{root}/lists/units.csv"
    with pytest.raises(ValueError):
        make_dataset(bad, bad["data"]["valid"])


def test_no_pooling_configs():
    full = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_mem_qwen.yaml"))
    raw = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_rawmem2_qwen.yaml"))
    m16 = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_merge16_qwen.yaml"))
    for c in (raw, m16):
        assert c["model"]["memory"]["entry_mode"] == "merge" and not c["model"].get("train_only_memory")
        assert c["train"] == full["train"] and c["model"]["decoder_name"] == full["model"]["decoder_name"]
    assert raw["model"]["memory"]["merge_tokens"] is None and raw["data"]["max_history"] == 2
    assert raw["model"]["memory"]["state"] == "none" and raw["model"]["memory"]["n_persistent"] == 0
    assert m16["model"]["memory"]["merge_tokens"] == 16 and m16["data"]["max_history"] == full["data"]["max_history"]
    assert m16["model"]["memory"]["state"] == "mamba"


def test_rawmem5_and_hybrid_configs():
    raw2 = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_rawmem2_qwen.yaml"))
    raw5 = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_rawmem5_qwen.yaml"))
    hy = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_hybrid_bimba_qwen.yaml"))
    old = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_hybrid_qwen.yaml"))["model"]["memory"]
    assert old["compressor_input"] == "adapter" and old["compressor_dim"] == 256        # as it was run (2026-12-19)
    assert {k: v for k, v in old.items() if not k.startswith("compressor_")} == \
        {k: v for k, v in hy["model"]["memory"].items() if not k.startswith("compressor_")}
    assert raw5["data"]["max_history"] == 5 and raw5["model"] == raw2["model"] and raw5["train"] == raw2["train"]
    m = hy["model"]["memory"]
    echo = load_config(os.path.join(ROOT, "configs", "memory_echo.yaml"))["model"]["memory"]
    assert all(m[k] == v for k, v in echo.items())                          # the shared ECHO memory file
    assert m["entry_mode"] == "hybrid" and m["raw_turns"] == 2 and m["compress_tokens"] == 8
    assert m["compressor_impl"] == "official" and m["state"] == "none" and m["n_persistent"] == 4
    assert m["compressor_input"] == "encoder" and m["compressor_dim"] == 768
    assert hy["data"]["batch_mem_frames"] == 60000 and hy["data"]["train"].endswith("openasl_train_mixed.jsonl")
    assert hy["model"]["gradient_checkpointing"] is True                     # 86% at 60,000 without it (2026-12-21)
    assert hy["data"]["max_history"] == 64 and hy["train"] == raw2["train"] and not hy["model"].get("train_only_memory")
    a = load_config(os.path.join(ROOT, "configs", "stage2b_openasl_hybrid_bimba_memonly_qwen.yaml"))   # step A
    assert a["model"]["train_only_memory"] is True and a["model"]["memory"] == m and a["data"] == hy["data"]
    assert a["train"]["lr"] == 1e-3 and a["train"]["warmup_steps"] == 500
    assert a["train"]["init_from"] == "runs/stage2a_openasl_qwen_s1/best" and a["name"].endswith("bimba_memonly_qwen")


def test_memory_log_records_gradients_and_weight_change(tmp_path):
    """memory_log.jsonl (2026-12-20): gradient size per memory part every log_every steps (measured before clipping)
    and the change from the starting weights at every validation."""
    train = load_train()
    assert [train.memory_part(n) for n in ("memory.compressor.q", "memory.merge_dist.weight", "memory.dist.weight",
                                           "memory.persistent", "memory.core.x", "video.mix.w")] == \
        ["compressor", "markers", "markers", "persistent", "other", None]
    root = make_data(str(tmp_path))
    cfg = write_config(root, "mlog", "t5")
    train.main([cfg, "--seed", "1"])
    run = f"{root}/runs/mlog_s1"
    rows = [json.loads(l) for l in open(f"{run}/memory_log.jsonl")]
    grads = [r for r in rows if "grad" in r]
    moved = [r for r in rows if "weight_change" in r]
    assert grads and len(moved) == 2                                     # 2 epochs -> 2 validations
    assert {"markers", "persistent", "other"} <= set(grads[0]["grad"]) and grads[0]["grad_total"] > 0
    assert all(v > 0 for v in moved[-1]["weight_change"].values())       # every memory part trained
    assert os.path.exists(f"{run}/memory_init.pt")
    log = [json.loads(l) for l in open(f"{run}/log.jsonl")]
    assert len(log) == 2                                                 # log.jsonl keeps its format


@pytest.mark.parametrize("kind", ["qwen", "t5"])
def test_make_loader_counts_the_whole_qwen_sequence(tmp_path, kind):
    """2026-12-21: Qwen reads memory + video + target as one sequence: a clip costs frames + target tokens + start +
    persistent (2 here) + state token (mamba); T5 keeps max(frames, target tokens)."""
    from model.build import make_dataset, make_loader, target_lengths
    root = make_data(str(tmp_path))
    cfg = load_config(write_config(root, "b", kind=kind))
    ds = make_dataset(cfg, cfg["data"]["train"], max_seconds=cfg["data"]["max_seconds"])
    s = make_loader(cfg, ds, shuffle=False).batch_sampler
    tgt = target_lengths(cfg, [r["text"] for r in ds.items])
    fr = [ds.frames(i) for i in range(len(ds))]
    want = [f + t + 1 + 2 + 1 for f, t in zip(fr, tgt)] if kind == "qwen" else [max(f, t) for f, t in zip(fr, tgt)]
    assert s.lengths == want
