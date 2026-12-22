"""entry_mode retrieve (user 2026-12-21): the raw_turns nearest turns + the retrieve_k older turns most similar to the
clip, picked at every step with the current SHuBERT (no gradient), all given as raw frames in time order."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from helpers_model import config, tokenizer  # noqa: E402
from test_memory_streams import FakeStreams, H, make_streams  # noqa: E402
from model.data import DyadDataset, collate  # noqa: E402
from model.translator import Translator  # noqa: E402

LENGTHS = {"C__1": 5, "C__2": 7, "C__3": 4, "C__4": 6, "C__5": 3, "C__6": 8, "C__7": 5,
           "D__1": 4, "D__2": 6, "D__3": 5}
ITEMS = [dict(id="C__7", video="C", text="hello world we are signing", start=9, end=10,
              history=[H(["C__6"], "partner", 1), H(["C__5"], "self", 2), H(["C__4"], "partner", 3),
                       H(["C__2", "C__3"], "self", 4), H(["C__1"], "partner", 5)]),
         dict(id="D__3", video="D", text="my name alex", start=5, end=6,
              history=[H(["D__2"], "partner", 1), H(["D__1"], "self", 2)])]


def dataset(tmp_path):
    return DyadDataset(None, make_streams(tmp_path, LENGTHS), mode="streams", items=[dict(r) for r in ITEMS])


def model(kind="qwen", **mem):
    torch.manual_seed(0)
    m = Translator(config(kind, video_mode="streams",
                          memory=dict(dict(state="none", n_persistent=4, entry_mode="retrieve", raw_turns=2,
                                           retrieve_k=2, retrieve_window=2), **mem)),
                   tokenizer(kind), streams_module=FakeStreams())
    return m.eval()


def test_picks_keep_nearest_and_take_the_most_similar_older_turns():
    m = model()
    mem = m.memory
    torch.manual_seed(1)
    D = 6
    q = torch.randn(8, D)
    other = lambda n: torch.randn(n, D)
    frames = [other(4), other(4), other(4), q[:4] + 0.01 * torch.randn(4, D), other(4), other(4)]
    entry = torch.tensor([0, 1, 2, 3, 4, 5])               # one unit per entry, target 0 has 6 entries
    mask = torch.ones(1, 6, dtype=torch.bool)
    rel = torch.tensor([[1, 0, 1, 0, 1, 0]])
    mem.retrieve_signer_mean = False
    p = mem.retrieve_picks(mask, rel, frames, entry, [q])[0]
    assert p[:2] == [0, 1] and len(p) == 4 and 3 in p and p == sorted(p)       # nearest 2 kept, entry 3 found
    mask2 = mask.clone()
    mask2[0, 3] = False                                       # an entry that is not real is never picked
    assert 3 not in mem.retrieve_picks(mask2, rel, frames, entry, [q])[0]
    short = torch.tensor([[True, True, True, False, False, False]])
    assert mem.retrieve_picks(short, rel, frames, entry, [q])[0] == [0, 1, 2]  # fewer than k older: all kept


def test_signer_mean_removes_who_signs():
    """Without the signer mean the partner turn that shares only the signer's look is picked; with it, the turn with
    the same sign content."""
    m = model(retrieve_k=1)
    mem = m.memory
    torch.manual_seed(2)
    D = 8
    look_self, look_partner = torch.zeros(D), torch.zeros(D)
    look_self[0], look_partner[1] = 10.0, 10.0
    sign = torch.zeros(D)
    sign[2] = 1.0
    q = look_self + sign + 0.01 * torch.randn(4, D)
    frames = [look_partner + 0.3 * torch.randn(4, D), look_self + 0.3 * torch.randn(4, D),     # nearest 2
              look_partner + sign + 0.01 * torch.randn(4, D),                                    # same sign, partner
              look_self - sign + 0.01 * torch.randn(4, D)]                                       # same signer only
    entry = torch.arange(4)
    mask = torch.ones(1, 4, dtype=torch.bool)
    rel = torch.tensor([[1, 0, 1, 0]])
    mem.retrieve_signer_mean = False
    assert mem.retrieve_picks(mask, rel, frames, entry, [q])[0] == [0, 1, 3]
    mem.retrieve_signer_mean = True
    assert mem.retrieve_picks(mask, rel, frames, entry, [q])[0] == [0, 1, 2]


@pytest.mark.parametrize("kind", ["t5", "qwen"])
def test_bank_is_the_picked_turns_raw_frames_in_time_order(tmp_path, kind):
    ds = dataset(tmp_path)
    m = model(kind)
    b = collate([ds[0], ds[1]])
    with torch.no_grad():
        prefix, pmask, layout, info = m.prefix(b)
        picks = info["retrieved"]
        assert picks[0][:2] == [0, 1] and len(picks[0]) == 4 and picks[1] == [0, 1]
        enc = m.video.streams
        mem = m.memory

        def frames(units):
            ys = [enc(*(u[k].float().unsqueeze(0) for k in ("face", "left_hand", "right_hand", "body")),
                      torch.ones(1, u["face"].shape[0], dtype=torch.bool))[0] for u in units]
            return m.video.adapter(m.video.mix(torch.cat(ys, 1).unsqueeze(0)))[0]
        ex = ds[0]
        expect = []
        for e in reversed(picks[0]):                                     # farthest kept entry first
            h = ex["memory"][e]
            mk = mem.merge_rel.weight[h["rel"]] + mem.merge_dist.weight[h["dist"]]
            expect.append(frames(h["units"]) + mk + m.type_emb.weight[1])           # raw frames: video marker
        bank = prefix[0][pmask[0] & (layout[0] >= 0)]
        assert torch.allclose(bank, torch.cat(expect), atol=1e-4)
        assert int(info["entry_mask"][0].sum()) == 4
        one = m.score(collate([ds[0]]))["logp"]
        two = m.score(collate([ds[0], ds[1]]))["logp"]
        assert torch.allclose(one, two[:1], atol=1e-3)


def test_retrieve_trains_in_bf16_and_picking_sends_no_gradient_into_shubert(tmp_path):
    ds = dataset(tmp_path)
    m = model("qwen").train()
    m.video.streams.drop.p = 0.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        info = m.prefix(collate([ds[0], ds[1]]))[3]
        out = m(collate([ds[0], ds[1]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and len(info["retrieved"][0]) == 4
    mem = m.memory
    assert mem.persistent.grad.abs().sum() > 0
    assert mem.merge_dist.weight.grad.abs().sum() > 0 and mem.merge_rel.weight.grad.abs().sum() > 0
    # the memory path gives SHuBERT no gradient: with the current clip cut off, SHuBERT gets none at all
    m.zero_grad()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        b = collate([ds[0], ds[1]])
        tok, mask, codes, _ = m._memory(b)
    (tok * mask.unsqueeze(-1)).float().sum().backward()
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in m.video.streams.parameters())
    assert m.video.adapter.net[0].weight.grad.abs().sum() > 0                 # the picked frames train the adapter


def test_batch_budget_counts_the_nearest_and_the_largest_older_turns(tmp_path):
    from model.build import memory_tokens
    ds = dataset(tmp_path)
    cfg = dict(model=dict(memory=dict(entry_mode="retrieve", raw_turns=2, retrieve_k=2)))
    # C__7: nearest 8 + 3; older 6, 7+4=11, 5 -> the 2 largest 11 + 6. D__3: 6 + 4, no older
    assert memory_tokens(cfg, ds) == [8 + 3 + 11 + 6, 6 + 4]


def test_retrieval_config():
    from model.config import load_config
    c = load_config(os.path.join(HERE, "..", "configs", "dyadic_retrieval_qwen.yaml"))
    m = c["model"]["memory"]
    assert (m["entry_mode"], m["raw_turns"], m["retrieve_k"], m["retrieve_window"], m["retrieve_signer_mean"],
            m["state"], m["n_persistent"]) == ("retrieve", 2, 2, 60, True, "none", 4)
    assert c["data"]["max_history"] is None and c["model"]["decoder"] == "qwen"
    base = load_config(os.path.join(HERE, "..", "configs", "dyadic_nomem_qwen.yaml"))
    assert c["train"] == base["train"] and c["train"]["init_from"] == "runs/stage2b_openasl_twin_qwen_s{seed}/best"
    assert c["data"]["train"] == base["data"]["train"] and c["data"]["valid"] == base["data"]["valid"]


def test_frozen_shubert_gets_no_gradient_but_is_saved_and_loaded(tmp_path):
    """freeze_shubert in stage 3 freezes a FINE-TUNED SHuBERT (from init_from): it must not train, but its weights must
    be in the checkpoint, or evaluation would rebuild the model with the official SHuBERT."""
    ds = dataset(tmp_path)
    torch.manual_seed(0)
    cfg = config("qwen", video_mode="streams", freeze_shubert=True,
                 memory=dict(state="none", n_persistent=4, entry_mode="retrieve", raw_turns=2, retrieve_k=2,
                             retrieve_window=2))
    m = Translator(cfg, tokenizer("qwen"), streams_module=FakeStreams()).train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(collate([ds[0], ds[1]]))
    out["loss"].backward()
    assert all(p.grad is None for p in m.video.streams.parameters())
    assert not any(p.requires_grad for p in m.video.streams.parameters())
    assert m.video.adapter.net[0].weight.grad.abs().sum() > 0 and m.memory.persistent.grad.abs().sum() > 0
    with torch.no_grad():                                    # stands for the fine-tuned SHuBERT of the start checkpoint
        for p in m.video.streams.parameters():
            p.add_(0.5)
    m.save(str(tmp_path / "ck"))
    torch.manual_seed(1)
    m2 = Translator(cfg, tokenizer("qwen"), streams_module=FakeStreams())
    loaded, skipped = m2.load(str(tmp_path / "ck"))
    assert not skipped and any(n.startswith("video.streams.") for n in loaded)
    for a, b in zip(m.video.streams.parameters(), m2.video.streams.parameters()):
        assert torch.equal(a, b)


def test_retrieval_2a_frozen_config():
    from model.config import load_config
    c = load_config(os.path.join(HERE, "..", "configs", "dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen.yaml"))
    r = load_config(os.path.join(HERE, "..", "configs", "dyadic_retrieval_qwen.yaml"))
    assert c["model"]["freeze_shubert"] is True and not r["model"].get("freeze_shubert")
    assert c["train"]["init_from"] == "runs/stage2a_openasl_qwen_s{seed}/best"
    assert c["model"]["memory"] == r["model"]["memory"] and c["data"] == r["data"]
    assert {k: v for k, v in c["train"].items() if k != "init_from"} == \
           {k: v for k, v in r["train"].items() if k != "init_from"}
    assert c["name"] == "dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen"


@pytest.mark.parametrize("lr", ["3e-5", "1e-5"])
def test_lr_tuning_configs_change_only_the_learning_rate(lr):
    from model.config import load_config
    b = "dyadic_retrieval_raw2_k2_from2a_frozenshubert"
    c = load_config(os.path.join(HERE, "..", "configs", f"{b}_lr{lr}_qwen.yaml"))
    r = load_config(os.path.join(HERE, "..", "configs", f"{b}_qwen.yaml"))
    assert c["train"]["lr"] == c["train"]["lr_decoder"] == float(lr)
    assert {k: v for k, v in c["train"].items() if k not in ("lr", "lr_decoder")} == \
           {k: v for k, v in r["train"].items() if k not in ("lr", "lr_decoder")}
    assert c["model"] == r["model"] and c["data"] == r["data"] and c["name"] == f"{b}_lr{lr}_qwen"


def test_raw_drop_keeps_only_the_retrieved_turns_in_training_and_nothing_changes_at_eval(tmp_path):
    ds = dataset(tmp_path)
    b = collate([ds[0], ds[1]])
    m = model("qwen", raw_drop=1.0)
    ref = model("qwen")
    with torch.no_grad():
        info_eval = m.prefix(b)[3]                                   # eval mode: no drop
        assert info_eval["retrieved"] == ref.prefix(b)[3]["retrieved"]
        assert info_eval["retrieved"][0][:2] == [0, 1]
        m.train()
        m.video.streams.drop.p = 0.0
        info = m.prefix(b)[3]
    assert info["retrieved"][0] == [e for e in info_eval["retrieved"][0] if e >= 2]   # same picks, nearest dropped
    assert len(info["retrieved"][0]) == 2 and info["retrieved"][1] == []             # D__3 has no older turns
    assert int(info["entry_mask"][0].sum()) == 2
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(b)
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and m.memory.merge_dist.weight.grad.abs().sum() > 0


def test_raw_drop_config():
    from model.config import load_config
    base = "dyadic_retrieval_raw2_k2_from2a_frozenshubert"
    c = load_config(os.path.join(HERE, "..", "configs", f"{base}_rawdrop0.5_qwen.yaml"))
    r = load_config(os.path.join(HERE, "..", "configs", f"{base}_qwen.yaml"))
    assert c["model"]["memory"]["raw_drop"] == 0.5
    assert {k: v for k, v in c["model"]["memory"].items() if k != "raw_drop"} == r["model"]["memory"]
    assert c["train"] == r["train"] and c["data"] == r["data"] and c["model"]["freeze_shubert"] is True
