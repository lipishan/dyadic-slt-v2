"""Next ablations (user 2026-12-25 10:42-11:01), each one change from main_model_qwen.yaml, from 2a's best:
4.6 nearest 5 + k 0, 4.7 trained on another conversation's memory, 4.8 text-only memory (picked by video, option i;
training text 50/50 gold / 2a, test = own translations), 7.3/7.4 summary token over ALL earlier turns, 7.5 no
persistent tokens, 7.6 memory dropout AFTER picking, 7.2 search range (backup)."""
import os
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)


def load(name):
    from model.config import load_config
    return load_config(os.path.join(HERE, "..", "configs", name))


def strip(c, *keys):
    import copy
    c = copy.deepcopy(c)
    c.pop("name", None)
    for k in keys:
        d = c
        *path, last = k.split(".")
        for p in path:
            d = d.get(p, {})
        d.pop(last, None)
    return c


ONE_CHANGE = [
    ("abl_nearest5_k0_qwen.yaml", {"model.memory.raw_turns": 5, "model.memory.retrieve_k": 0}),
    ("abl_trained_shuffled_memory_qwen.yaml", {"train.shuffled_memory_training": True}),
    ("abl_no_persistent_qwen.yaml", {"model.memory.n_persistent": 0}),
    ("abl_pick_dropout_qwen.yaml", {"model.memory.pick_drop": 0.2}),
    ("abl_summary_mamba_qwen.yaml", {"model.memory.state": "mamba"}),
    ("abl_summary_mts_qwen.yaml", {"model.memory.state": "mts"}),
    ("abl_summary_gru_qwen.yaml", {"model.memory.state": "gru"}),
    ("abl_summary_titans_qwen.yaml", {"model.memory.state": "titans"}),
    ("abl_search8_qwen.yaml", {"data.max_history": 8}),
    ("abl_search16_qwen.yaml", {"data.max_history": 16}),
    ("abl_search32_qwen.yaml", {"data.max_history": 32}),
    ("abl_text_only_qwen.yaml", {"model.memory.entry_text": True, "model.memory.entry_frames": False,
                                 "model.memory.entry_text_max_tokens": 128,
                                 "data.mem_texts": "runs/stage2a_openasl_qwen_s1/pred.csv",
                                 "data.mem_texts_column": "hyp", "data.mem_texts_gold_share": 0.5}),
]


@pytest.mark.parametrize("name,changes", ONE_CHANGE)
def test_each_next_ablation_changes_only_its_settings(name, changes):
    c, m = load(name), load("main_model_qwen.yaml")
    for key, value in changes.items():
        d = c
        for p in key.split("."):
            d = d[p]
        assert d == value, key
    assert strip(c, *changes, "train.patience") == strip(m, *changes, "train.patience")
    assert c["train"]["patience"] == 3                       # user 2026-12-25 11:31: patience 3 for every ablation
    assert c["train"]["init_from"] == "runs/stage2a_openasl_qwen_s{seed}/best"
    assert not c["model"].get("gradient_checkpointing")      # decided after the memory checks (user 2026-12-25)
    assert c["name"] == name[:-5]


def test_text_only_uses_the_same_text_settings_as_the_video_text_run():
    t, v = load("abl_text_only_qwen.yaml"), load("dyadic_retrieval_raw2_k2_from2a_frozenshubert_videotext_qwen.yaml")
    for k in ("mem_texts", "mem_texts_column", "mem_texts_gold_share"):
        assert t["data"][k] == v["data"][k]
    assert t["model"]["memory"]["entry_text_max_tokens"] == v["model"]["memory"]["entry_text_max_tokens"]


# ---- model tests (tiny offline models) ----

def _mods():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    import test_memory_retrieve as r
    return torch, r


def test_nearest5_k0_keeps_the_5_latest_turns(tmp_path):
    torch, r = _mods()
    from model.data import collate
    ds = r.dataset(tmp_path)
    m = r.model("qwen", raw_turns=5, retrieve_k=0)
    with torch.no_grad():
        info = m.prefix(collate([ds[0], ds[1]]))[3]
    assert info["retrieved"] == [[0, 1, 2, 3, 4], [0, 1]]


def test_text_only_picks_as_the_main_model_and_gives_only_words(tmp_path):
    torch, r = _mods()
    from model.data import collate
    from model.translator import Translator, VIDEO, WORDS
    ds = r.text_dataset(tmp_path)
    b = collate([ds[0], ds[1]])
    m = r.model("qwen", entry_text=True, entry_frames=False)
    main = r.model("qwen")
    emb, tok = m.decoder.embed(), m.decoder.tok
    words = lambda s: emb(tok(s, add_special_tokens=False, return_tensors="pt").input_ids)[0]
    with torch.no_grad():
        prefix, pmask, layout, info = m.prefix(b)
        assert info["retrieved"] == main.prefix(b)[3]["retrieved"]          # option i: picked by video, as the main
        _, mmask, _, minfo = m._memory(b)
        bank_mask = mmask[:, m.memory.persistent.shape[0]:]
        assert int(((minfo["bank_kind"] == 1) & bank_mask).sum()) == 0     # no memory frames anywhere (real positions)
        ex = ds[0]
        expect = []
        for e in reversed(info["retrieved"][0]):                           # farthest kept entry first
            h = ex["memory"][e]
            expect += [words(Translator.entry_label(h["rel"], h["dist"]) + " "), words(' Signed: "' + h["text"] + '"\n')]
        bank = prefix[0][pmask[0] & (layout[0] >= 0)]
        assert torch.allclose(bank, torch.cat(expect), atol=1e-4)
        real = layout[0][pmask[0]]
        n_video = int((real == VIDEO).sum())
        assert n_video == int(b["target_mask"][0].sum())                     # only the current clip is video
        assert int((real == WORDS).sum()) > 0


def test_text_only_trains_in_bf16_and_needs_entry_text(tmp_path):
    torch, r = _mods()
    from model.data import collate
    ds = r.text_dataset(tmp_path)
    m = r.model("qwen", entry_text=True, entry_frames=False).train()
    m.video.streams.drop.p = 0.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(collate([ds[0], ds[1]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and m.memory.persistent.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        r.model("qwen", entry_frames=False)


def test_text_only_batch_budget_counts_words_not_frames(tmp_path):
    _, r = _mods()
    from model.build import memory_tokens
    ds = r.dataset(tmp_path)
    mem = dict(entry_mode="retrieve", raw_turns=2, retrieve_k=2, entry_text=True, entry_text_max_tokens=10)
    n = memory_tokens(dict(model=dict(memory=dict(mem, entry_frames=False))), ds)
    assert n == [4 * (10 + 16) + 8, 2 * (10 + 16) + 8]


def test_pick_drop_hides_kept_turns_after_picking_and_never_at_eval(tmp_path):
    torch, r = _mods()
    from model.data import collate
    ds = r.dataset(tmp_path)
    b = collate([ds[0], ds[1]])
    ref = r.model("qwen")
    with torch.no_grad():
        picks = ref.prefix(b)[3]["retrieved"]
        m = r.model("qwen", pick_drop=1.0)
        assert m.prefix(b)[3]["retrieved"] == picks                         # eval: no drop
        m.train()
        m.video.streams.drop.p = 0.0
        assert m.prefix(b)[3]["retrieved"] == [[], []]                     # p 1: every kept turn hidden
        half = r.model("qwen", pick_drop=0.5).train()
        half.video.streams.drop.p = 0.0
        torch.manual_seed(3)
        seen = [half.prefix(b)[3]["retrieved"][0] for _ in range(20)]
    assert all(set(s) <= set(picks[0]) for s in seen)                      # only the main model's picks, never others
    assert any(0 < len(s) < len(picks[0]) for s in seen)
    with pytest.raises(ValueError):
        r.model("qwen", entry_mode="hybrid", pick_drop=0.2)


def test_pick_drop_trains_in_bf16(tmp_path):
    torch, r = _mods()
    from model.data import collate
    ds = r.dataset(tmp_path)
    m = r.model("qwen", pick_drop=0.2).train()
    m.video.streams.drop.p = 0.0
    torch.manual_seed(0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(collate([ds[0], ds[1]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"])


@pytest.mark.parametrize("core", ["mamba", "mts", "gru", "titans"])
def test_summary_reads_every_earlier_turn_not_only_the_picked_ones(tmp_path, core):
    torch, r = _mods()
    from model.data import collate
    ds = r.dataset(tmp_path)
    m = r.model("qwen", state=core, retrieve_k=1)
    b = collate([ds[0], ds[1]])
    with torch.no_grad():
        tok, mask, codes, info = m._memory(b)
        picks = info["retrieved"][0]
        unpicked = [e for e in range(5) if e not in picks]
        assert unpicked                                                  # C__7: 5 turns, 3 kept
        e = unpicked[0]
        units = [i for i, s in enumerate(b["mem_unit_entry"].tolist()) if s == e]   # target 0 -> slot = e
        b2 = dict(b, mem_units=[dict(u) for u in b["mem_units"]])
        for i in units:
            b2["mem_units"][i] = {k: v + 3.0 for k, v in b2["mem_units"][i].items()}
        tok2, _, _, info2 = m._memory(b2)
    assert info2["retrieved"] == info["retrieved"] or e not in info2["retrieved"][0]
    from model.translator import STATE
    s = (codes[0] == STATE).nonzero()[0, 0]
    assert not torch.allclose(tok[0, s], tok2[0, s])                     # the summary saw the unpicked turn
    if info2["retrieved"] == info["retrieved"]:
        n_p = m.memory.persistent.shape[0]
        assert torch.allclose(tok[0, n_p + 1:], tok2[0, n_p + 1:])       # the kept turns' tokens did not change


@pytest.mark.parametrize("core", ["mamba", "titans"])
def test_summary_trains_in_bf16_and_its_core_learns(tmp_path, core):
    torch, r = _mods()
    from model.data import collate
    ds = r.dataset(tmp_path)
    m = r.model("qwen", state=core).train()
    m.video.streams.drop.p = 0.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(collate([ds[0], ds[1]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.memory.core.parameters())


def test_main_model_without_summary_is_unchanged_by_the_summary_code(tmp_path):
    """state none (the main model): no extra frames go through the adapter, the memory output is as before."""
    torch, r = _mods()
    from model.data import collate
    ds = r.dataset(tmp_path)
    b = collate([ds[0], ds[1]])
    m = r.model("qwen")
    calls = []
    h = m.video.adapter.register_forward_hook(lambda mod, i, o: calls.append(i[0].shape[1]))
    with torch.no_grad():
        info = m._memory(b)[3]
    h.remove()
    kept_frames = sum(int(u["face"].shape[0]) for i, u in enumerate(b["mem_units"])
                      if divmod(int(b["mem_unit_entry"][i]), b["mem_mask"].shape[1])[1]
                      in info["retrieved"][divmod(int(b["mem_unit_entry"][i]), b["mem_mask"].shape[1])[0]])
    assert sum(calls) == kept_frames


def test_trained_shuffled_memory_swaps_only_the_training_data(tmp_path):
    _, r = _mods()
    from model.data import DyadDataset
    from test_memory_streams import make_streams
    items = [dict(x) for x in r.ITEMS]
    train = DyadDataset(None, make_streams(tmp_path, r.LENGTHS), mode="streams", items=items, swap_memory=True, seed=0)
    valid = DyadDataset(None, make_streams(tmp_path, r.LENGTHS), mode="streams", items=[dict(x) for x in r.ITEMS])
    own = {x["id"]: x["history"] for x in valid.items}
    for x in train.items:
        assert x["history"] != own[x["id"]] and x.get("memory_from") == "swapped"
        other = [h for i, h in own.items() if i != x["id"]]
        assert x["history"] in other                                      # another conversation's earlier turns
    assert all("memory_from" not in x for x in valid.items)


def test_search_range_limits_the_candidates(tmp_path):
    torch, r = _mods()
    from model.data import DyadDataset, collate
    from test_memory_streams import make_streams
    ds = DyadDataset(None, make_streams(tmp_path, r.LENGTHS), mode="streams", items=[dict(x) for x in r.ITEMS],
                     max_history=3)
    m = r.model("qwen")
    with torch.no_grad():
        info = m.prefix(collate([ds[0], ds[1]]))[3]
    assert len(ds[0]["memory"]) == 3 and set(info["retrieved"][0]) <= {0, 1, 2}
    assert info["retrieved"][0][:2] == [0, 1]
