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
    assert {k: v for k, v in c["train"].items() if k != "patience"} == {k: v for k, v in r["train"].items() if k != "patience"} and c["data"] == r["data"] and c["model"]["freeze_shubert"] is True


# ---------------------------------------------------------------- video-text memory (user, 2026-12-22)
GOLD = {"C__1": "gold one", "C__2": "gold two", "C__3": "gold three", "C__4": "gold four", "C__5": "gold five",
        "C__6": "gold six", "D__1": "gold d one", "D__2": "gold d two"}
PRED = {k: v.replace("gold", "pred") for k, v in GOLD.items()}


def text_dataset(tmp_path, **kw):
    return DyadDataset(None, make_streams(tmp_path, LENGTHS), mode="streams", items=[dict(r) for r in ITEMS],
                       mem_texts=PRED, **kw)


def test_memory_text_is_predicted_unless_gold_is_mixed_in(tmp_path):
    import random
    ds = text_dataset(tmp_path)                                    # valid / test: predicted only
    assert [e["text"] for e in ds[0]["memory"]] == ["pred six", "pred five", "pred four", "pred two pred three",
                                                    "pred one"]
    random.seed(0)
    mix = text_dataset(tmp_path, gold_texts=GOLD, gold_share=0.5)
    seen = [e["text"].split()[0] for _ in range(40) for e in mix[0]["memory"]]
    share = seen.count("gold") / len(seen)
    assert 0.35 < share < 0.65 and set(seen) == {"gold", "pred"}  # drawn per turn, about half gold
    with pytest.raises(ValueError):
        DyadDataset(None, make_streams(tmp_path, LENGTHS), mode="streams", items=[dict(ITEMS[0])],
                    gold_texts=GOLD, gold_share=0.5)


def test_gold_memory_text_only_in_the_training_dataset(tmp_path, monkeypatch):
    """Leak guard: make_dataset gives gold memory English only with train=True; valid / gap / test sets get none."""
    import model.build as build
    made = []
    monkeypatch.setattr(build, "DyadDataset", lambda *a, **kw: made.append(kw) or kw)
    monkeypatch.setattr(build, "read_texts", lambda path, col=None: {"path": path})
    cfg = dict(model=dict(memory=dict(entry_mode="retrieve", entry_text=True)),
               data=dict(units="u.csv", mem_texts="p.csv", mem_texts_column="hyp", mem_texts_gold_share=0.5,
                         features="f.csv", mode="streams"))
    build.make_dataset(cfg, None, items=[], train=True)
    build.make_dataset(cfg, None, items=[])
    assert made[0]["gold_share"] == 0.5 and made[0]["gold_texts"] == {"path": "u.csv"}
    assert "gold_texts" not in made[1] and not made[1].get("gold_share")
    assert made[0]["mem_texts"] == made[1]["mem_texts"] == {"path": "p.csv"}


def test_entry_label_words():
    assert Translator.entry_label(1, 14) == "Partner, 14 turns ago:"
    assert Translator.entry_label(0, 1) == "You, 1 turn ago:"
    assert Translator.entry_label(0, 0) == "You, earlier in this turn:"


@pytest.mark.parametrize("kind", ["t5", "qwen"])
def test_video_text_prefix_is_label_frames_english_then_now_clip_english(tmp_path, kind):
    ds = text_dataset(tmp_path)
    m = model(kind, entry_text=True)
    b = collate([ds[0], ds[1]])
    emb = m.decoder.embed()
    tok = m.decoder.tok
    words = lambda s: emb(tok(s, add_special_tokens=False, return_tensors="pt").input_ids)[0]
    with torch.no_grad():
        prefix, pmask, layout, info = m.prefix(b)
        picks = info["retrieved"][0]
        ex = ds[0]
        enc, mem = m.video.streams, m.memory

        def frames(units):
            ys = [enc(*(u[k].float().unsqueeze(0) for k in ("face", "left_hand", "right_hand", "body")),
                      torch.ones(1, u["face"].shape[0], dtype=torch.bool))[0] for u in units]
            return m.video.adapter(m.video.mix(torch.cat(ys, 1).unsqueeze(0)))[0]
        expect = []
        for e in reversed(picks):                                   # farthest kept entry first
            h = ex["memory"][e]
            expect += [words(Translator.entry_label(h["rel"], h["dist"]) + " "),
                       frames(h["units"]) + m.type_emb.weight[1],              # frames: video marker, no learned markers
                       words(' Signed: "' + h["text"] + '"\n')]
        bank = prefix[0][pmask[0] & (layout[0] >= 0)]
        assert torch.allclose(bank, torch.cat(expect), atol=1e-4)
        from model.translator import WORDS, VIDEO
        real = layout[0][pmask[0]]
        w = prefix[0][pmask[0]][real == WORDS]
        assert torch.allclose(w, torch.cat([words("Now: "), words("\nEnglish:")]), atol=1e-5)
        pos = torch.nonzero(real == WORDS)[:, 0]
        vid = torch.nonzero(real == VIDEO)[:, 0]
        assert pos.min() < vid.min() and pos.max() > vid.max()              # Now: [clip] English:
        one = m.score(collate([ds[0]]))["logp"]
        two = m.score(collate([ds[0], ds[1]]))["logp"]
        assert torch.allclose(one, two[:1], atol=1e-3)


def test_video_text_memory_trains_in_bf16(tmp_path):
    ds = text_dataset(tmp_path)
    m = model("qwen", entry_text=True, raw_drop=0.5).train()
    m.video.streams.drop.p = 0.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(collate([ds[0], ds[1]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert m.memory.persistent.grad.abs().sum() > 0 and m.video.adapter.net[0].weight.grad.abs().sum() > 0


def test_entry_text_needs_retrieve():
    with pytest.raises(ValueError):
        model("qwen", entry_mode="hybrid", entry_text=True)


def test_video_text_config():
    from model.config import load_config
    base = "dyadic_retrieval_raw2_k2_from2a_frozenshubert"
    c = load_config(os.path.join(HERE, "..", "configs", f"{base}_videotext_qwen.yaml"))
    r = load_config(os.path.join(HERE, "..", "configs", f"{base}_qwen.yaml"))
    new = ("entry_text", "entry_text_max_tokens")
    assert c["model"]["memory"]["entry_text"] is True
    assert {k: v for k, v in c["model"]["memory"].items() if k not in new} == r["model"]["memory"]
    assert c["data"]["mem_texts"] == "runs/stage2a_openasl_qwen_s1/pred.csv"
    assert c["data"]["mem_texts_gold_share"] == 0.5 and c["data"]["mem_texts_column"] == "hyp"
    assert {k: v for k, v in c["train"].items() if k != "patience"} == {k: v for k, v in r["train"].items() if k != "patience"} and c["model"]["freeze_shubert"] is True


def test_batch_budget_adds_the_memory_words(tmp_path):
    from model.build import memory_tokens
    ds = dataset(tmp_path)
    mem = dict(entry_mode="retrieve", raw_turns=2, retrieve_k=2)
    plain = memory_tokens(dict(model=dict(memory=mem)), ds)
    words = memory_tokens(dict(model=dict(memory=dict(mem, entry_text=True, entry_text_max_tokens=10))), ds)
    assert words[0] == plain[0] + 4 * 26 + 8 and words[1] == plain[1] + 2 * 26 + 8   # C__7: 4 kept turns, D__3: 2


def test_frozen_adapter_gets_no_gradient_but_is_saved_and_memory_still_trains(tmp_path):
    ds = dataset(tmp_path)
    m = model("qwen")
    m2 = Translator(dict(m.cfg, freeze_shubert=True, freeze_adapter=True), tokenizer("qwen"),
                    streams_module=FakeStreams()).train()
    m2.video.streams.drop.p = 0.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m2(collate([ds[0], ds[1]]))
    out["loss"].backward()
    frozen = list(m2.video.mix.parameters()) + list(m2.video.adapter.parameters()) + list(m2.video.streams.parameters())
    assert all(not p.requires_grad and p.grad is None for p in frozen)
    assert m2.memory.persistent.grad.abs().sum() > 0 and m2.memory.merge_dist.weight.grad.abs().sum() > 0
    assert any("lora" in n and p.grad is not None and p.grad.abs().sum() > 0 for n, p in m2.named_parameters())
    names = m2._saved_names
    assert any(n.startswith("video.adapter.") for n in names) and any(n.startswith("video.mix.") for n in names)
    import train as tr
    groups = tr.param_groups(m2, dict(lr=1e-4, lr_decoder=1e-4, lr_shubert=5e-5, weight_decay=0.1))
    ids = {id(p) for g in groups for p in g["params"]}
    assert not any(id(p) in ids for p in frozen)


def test_frozen_adapter_config():
    from model.config import load_config
    base = "dyadic_retrieval_raw2_k2_from2a_frozenshubert"
    c = load_config(os.path.join(HERE, "..", "configs", f"{base}_frozenadapter_qwen.yaml"))
    r = load_config(os.path.join(HERE, "..", "configs", f"{base}_qwen.yaml"))
    assert c["model"]["freeze_adapter"] is True and c["model"]["freeze_shubert"] is True
    assert {k: v for k, v in c["model"].items() if k != "freeze_adapter"} == r["model"]
    assert {k: v for k, v in c["train"].items() if k != "patience"} == {k: v for k, v in r["train"].items() if k != "patience"} and c["data"] == r["data"]


def test_matched_nomem_baseline_differs_from_the_best_memory_run_only_in_memory():
    from model.config import load_config
    c = load_config(os.path.join(HERE, "..", "configs", "dyadic_nomem_from2a_frozenshubert_qwen.yaml"))
    r = load_config(os.path.join(HERE, "..", "configs", "dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen.yaml"))
    assert c["model"].get("memory") in (None, False) and c["model"]["freeze_shubert"] is True
    assert {k: v for k, v in c["model"].items() if k != "memory"} == {k: v for k, v in r["model"].items() if k != "memory"}
    assert {k: v for k, v in c["train"].items() if k != "patience"} == {k: v for k, v in r["train"].items() if k != "patience"}
    assert {k: v for k, v in c["data"].items() if k != "batch_mem_frames"} == \
        {k: v for k, v in r["data"].items() if k != "batch_mem_frames"}


def test_new_stage3_runs_stop_after_3_bad_validations():
    from model.config import load_config
    for n in ("dyadic_retrieval_raw2_k2_from2a_frozenshubert_frozenadapter_qwen",
              "dyadic_retrieval_raw2_k2_from2a_frozenshubert_videotext_qwen"):
        assert load_config(os.path.join(HERE, "..", "configs", f"{n}.yaml"))["train"]["patience"] == 3, n


# ---------------------------------------------------------------- ranking loss (user, 2026-12-22)
def rank_model(kind="qwen", **mem):
    m = model(kind, **mem)
    m2 = Translator(dict(m.cfg, rank_weight=1.0, rank_margin=0.05), tokenizer(kind), streams_module=FakeStreams())
    m2.load_state_dict(m.state_dict())
    return m2


def test_wrong_picks_keep_nearest_and_swap_only_retrieved_older_turns(tmp_path):
    import random
    ds = dataset(tmp_path)
    m = rank_model()
    b = collate([ds[0], ds[1]])
    with torch.no_grad():
        picks = m.prefix(b)[3]["retrieved"]
    random.seed(0)
    wrong, ok = m.wrong_picks(b, picks)
    assert ok == [True, False]                                   # D__3 has no older turn to swap
    near = [e for e in picks[0] if e < 2]
    old = [e for e in picks[0] if e >= 2]
    real = [e for e in range(2, b["mem_mask"].shape[1]) if b["mem_mask"][0, e]]
    assert [e for e in wrong[0] if e < 2] == near                # nearest turns kept
    new = [e for e in wrong[0] if e >= 2]
    assert new and not set(new) & set(old) and set(new) <= set(real)   # other older turns, same conversation
    assert len(new) == min(len(old), len(set(real) - set(old)))
    assert wrong[1] == picks[1]


@pytest.mark.parametrize("text", [False, True])
def test_rank_loss_is_the_hinge_between_real_and_wrong_memory(tmp_path, text):
    import random
    ds = text_dataset(tmp_path) if text else dataset(tmp_path)
    m = rank_model(entry_text=text).train()
    m.video.streams.drop.p = 0.0
    for mod in m.modules():                                      # no dropout: both passes comparable to a manual check
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    b = collate([ds[0], ds[1]])
    random.seed(3)
    out = m(b)
    assert out["rank_targets"] == 1 and torch.isfinite(out["rank_loss"])
    with torch.no_grad():
        r = m.score(b)
        random.seed(3)
        wrong, ok = m.wrong_picks(b, r["info"]["retrieved"])
        m.memory._force_picks, m.memory._layer_cache = wrong, None
        m.memory._layer_cache = m.memory.unit_layers(b["mem_units"])
        w = m.score(b)
        m.memory._force_picks = m.memory._layer_cache = None
        assert w["info"]["retrieved"] == wrong
        n = r["ntok"].clamp(min=1)
        want = torch.relu(0.05 - (r["logp"] / n - w["logp"] / n))[0]
    assert torch.allclose(out["rank_loss"], want, atol=1e-4)
    assert torch.allclose(out["loss"], out["nll"] + out["rank_loss"], atol=1e-5)
    out["loss"].backward()
    assert m.memory.persistent.grad is not None


def test_rank_loss_trains_in_bf16_and_is_off_in_eval(tmp_path):
    ds = dataset(tmp_path)
    m = rank_model().train()
    m.video.streams.drop.p = 0.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(collate([ds[0], ds[1]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and "rank_loss" in out
    m.eval()
    with torch.no_grad():
        assert "rank_loss" not in m(collate([ds[0]]))
    assert m.memory._force_picks is None and m.memory._layer_cache is None


def test_rank_loss_needs_retrieve():
    with pytest.raises(ValueError):
        Translator(config("qwen", rank_weight=1.0), tokenizer("qwen"))


def test_rank_config():
    from model.config import load_config
    base = "dyadic_retrieval_raw2_k2_from2a_frozenshubert_frozenadapter"
    c = load_config(os.path.join(HERE, "..", "configs", f"{base}_rank_qwen.yaml"))
    r = load_config(os.path.join(HERE, "..", "configs", f"{base}_qwen.yaml"))
    assert c["model"]["rank_weight"] == 1.0 and c["model"]["rank_margin"] == 0.05
    assert c["model"]["gradient_checkpointing"] is True
    assert {k: v for k, v in c["model"].items() if not k.startswith("rank_") and k != "gradient_checkpointing"} == \
        {k: v for k, v in r["model"].items() if k != "gradient_checkpointing"}
    assert c["train"] == r["train"] and c["data"] == r["data"]


def test_rank_loss_with_frozen_adapter_and_checkpointing_same_numbers(tmp_path):
    """The ranking-loss run's setup (SHuBERT + adapter frozen, gradient checkpointing): same loss and LoRA gradients."""
    import random
    ds = dataset(tmp_path)
    res = []
    for ckpt in (False, True):
        m = model()
        m2 = Translator(dict(m.cfg, rank_weight=1.0, rank_margin=0.05, freeze_shubert=True, freeze_adapter=True,
                             gradient_checkpointing=ckpt), tokenizer("qwen"), streams_module=FakeStreams())
        m2.load_state_dict(m.state_dict())
        m2.train()
        for mod in m2.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.p = 0.0
        random.seed(5)
        out = m2(collate([ds[0], ds[1]]))
        out["loss"].backward()
        g = {n: p.grad.clone() for n, p in m2.named_parameters() if "lora" in n and p.grad is not None}
        assert g and any(x.abs().sum() > 0 for x in g.values())
        res.append((out["loss"].detach(), g))
    assert torch.allclose(res[0][0], res[1][0], atol=1e-5)
    assert all(torch.allclose(res[0][1][n], res[1][1][n], atol=1e-4) for n in res[0][1])


@pytest.mark.parametrize("k", [0, 5, 8])
def test_older_turn_count_configs_change_only_retrieve_k(k):
    """User 2026-12-24: k in {0, 2, 5, 8} retrieved older turns, everything else as the 1.959 run."""
    from model.config import load_config
    c = load_config(os.path.join(HERE, "..", "configs", f"dyadic_retrieval_raw2_k{k}_from2a_frozenshubert_qwen.yaml"))
    r = load_config(os.path.join(HERE, "..", "configs", "dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen.yaml"))
    assert c["model"]["memory"]["retrieve_k"] == k and r["model"]["memory"]["retrieve_k"] == 2
    cm = {a: b for a, b in c["model"]["memory"].items() if a != "retrieve_k"}
    rm = {a: b for a, b in r["model"]["memory"].items() if a != "retrieve_k"}
    ct = {a: b for a, b in c["train"].items() if a != "patience"}
    rt = {a: b for a, b in r["train"].items() if a != "patience"}
    assert cm == rm and ct == rt and c["data"] == r["data"]
    assert c["train"]["patience"] == (3 if k == 8 else r["train"]["patience"])   # k 8: patience 3 (user 2026-12-24 18:41)
    skip = ("memory", "gradient_checkpointing")
    assert {a: b for a, b in c["model"].items() if a not in skip} == {a: b for a, b in r["model"].items() if a not in skip}
    assert bool(c["model"].get("gradient_checkpointing")) == (k in (5, 8))    # k 5 and 8 (user 2026-12-24, option A)
    assert c["name"] == f"dyadic_retrieval_raw2_k{k}_from2a_frozenshubert_qwen"


@pytest.mark.parametrize("k", [0, 5])
def test_picks_with_k_0_and_5(k):
    """k 0 keeps only the 2 nearest turns; k 5 keeps the 2 nearest + 5 older (all older when fewer exist)."""
    m = model(retrieve_k=k)
    mem = m.memory
    mem.retrieve_signer_mean = False
    torch.manual_seed(1)
    D = 6
    q = torch.randn(8, D)
    frames = [torch.randn(4, D) for _ in range(9)]
    entry = torch.arange(9)
    mask = torch.ones(1, 9, dtype=torch.bool)
    rel = torch.tensor([[1, 0, 1, 0, 1, 0, 1, 0, 1]])
    p = mem.retrieve_picks(mask, rel, frames, entry, [q])[0]
    assert p[:2] == [0, 1] and len(p) == 2 + k and p == sorted(p)
    short = torch.tensor([[True] * 5 + [False] * 4])
    assert mem.retrieve_picks(short, rel, frames, entry, [q])[0] == ([0, 1] if k == 0 else [0, 1, 2, 3, 4])


def test_k0_and_k5_train_in_bf16(tmp_path):
    """The k 0 and k 5 paths run forward + backward in bf16; C__7 has 5 entries (2 nearest + 3 older), D__3 2."""
    ds = dataset(tmp_path)
    for k, kept in ((0, 2), (5, 5)):
        m = model("qwen", retrieve_k=k).train()
        m.video.streams.drop.p = 0.0
        with torch.autocast("cpu", dtype=torch.bfloat16):
            info = m.prefix(collate([ds[0], ds[1]]))[3]
            out = m(collate([ds[0], ds[1]]))
        out["loss"].backward()
        assert torch.isfinite(out["loss"]) and len(info["retrieved"][0]) == kept and len(info["retrieved"][1]) == 2
        assert m.memory.persistent.grad.abs().sum() > 0
