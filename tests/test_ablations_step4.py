"""Step-4 ablations of the experiment tracker (user 2026-12-24): own-only / partner-only memory (4.1 / 4.2), no
self/partner markers (4.3), nearest 4 turns with k 0 (4.5). Each config changes ONE thing from main_model_qwen.yaml."""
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
    """Copy of a config without the given dotted keys (and without the name)."""
    import copy
    c = copy.deepcopy(c)
    c.pop("name", None)
    c.get("model", {}).pop("gradient_checkpointing", None)   # speed only (same results); on for the step-4 runs
    c.get("train", {}).pop("patience", None)                 # patience 3 for every ablation (user 2026-12-25)
    for k in keys:
        d = c
        *path, last = k.split(".")
        for p in path:
            d = d.get(p, {})
        d.pop(last, None)
    return c


def test_main_model_is_the_k2_run_from_2a():
    m = load("main_model_qwen.yaml")
    r = load("dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen.yaml")
    assert strip(m) == strip(r)
    assert m["train"]["init_from"] == "runs/stage2a_openasl_qwen_s{seed}/best"


@pytest.mark.parametrize("name,key,value", [
    ("abl_self_only_qwen.yaml", "data.memory_from", "self"),
    ("abl_partner_only_qwen.yaml", "data.memory_from", "partner"),
    ("abl_no_markers_qwen.yaml", "model.memory.rel_marker", False),
])
def test_each_ablation_changes_one_thing(name, key, value):
    c, m = load(name), load("main_model_qwen.yaml")
    d = c
    for p in key.split("."):
        d = d[p]
    assert d == value
    assert strip(c, key) == strip(m)
    assert c["train"]["init_from"] == "runs/stage2a_openasl_qwen_s{seed}/best"
    assert c["name"] == name[:-5]


def test_nearest4_k0_changes_only_the_turn_counts():
    c, m = load("abl_nearest4_k0_qwen.yaml"), load("main_model_qwen.yaml")
    assert c["model"]["memory"]["raw_turns"] == 4 and c["model"]["memory"]["retrieve_k"] == 0
    assert m["model"]["memory"]["raw_turns"] + m["model"]["memory"]["retrieve_k"] == 4    # same number of turns
    assert strip(c, "model.memory.raw_turns", "model.memory.retrieve_k") == \
           strip(m, "model.memory.raw_turns", "model.memory.retrieve_k")


@pytest.mark.parametrize("name", ["abl_self_only_qwen.yaml", "abl_partner_only_qwen.yaml", "abl_no_markers_qwen.yaml",
                                  "abl_nearest4_k0_qwen.yaml", "abl_time_pieces_qwen.yaml"])
def test_step4_runs_use_gradient_checkpointing(name):
    """User 2026-12-24 23:21: gradient checkpointing on for every step-4 run; the main model ran without it."""
    assert load(name)["model"]["gradient_checkpointing"] is True
    assert load(name)["train"]["patience"] == 3                     # user 2026-12-25 11:34
    assert not load("main_model_qwen.yaml")["model"].get("gradient_checkpointing")


@pytest.mark.parametrize("n", [5, 8])
def test_nearest_n_k2_changes_only_the_nearest_count(n):
    """User 2026-12-24 23:14 / 23:26: nearest 5 and 8 + the best k (2), from 2a's best, before the step-4 runs."""
    c, m = load(f"abl_nearest{n}_k2_qwen.yaml"), load("main_model_qwen.yaml")
    assert c["model"]["memory"]["raw_turns"] == n and c["model"]["memory"]["retrieve_k"] == m["model"]["memory"]["retrieve_k"] == 2
    assert strip(c, "model.memory.raw_turns") == strip(m, "model.memory.raw_turns")
    assert c["model"]["gradient_checkpointing"] is True
    assert c["train"]["init_from"] == "runs/stage2a_openasl_qwen_s{seed}/best"
    assert c["name"] == f"abl_nearest{n}_k2_qwen"


def H(units, rel, dist):
    return dict(units=units, rel=rel, dist=dist, same_turn=False)


def test_memory_from_keeps_only_one_side_with_true_distances(tmp_path):
    torch = pytest.importorskip("torch")
    from test_memory_streams import make_streams
    from model.data import DyadDataset
    lengths = {"C__1": 5, "C__2": 4, "C__3": 6, "C__4": 3, "C__5": 4}
    item = dict(id="C__5", video="C", text="hello", start=9, end=10,
                history=[H(["C__4"], "partner", 1), H(["C__3"], "self", 2), H(["C__2"], "partner", 3),
                         H(["C__1"], "self", 4)])
    streams = make_streams(tmp_path, lengths)
    ds = lambda **kw: DyadDataset(None, streams, mode="streams", items=[dict(item)], **kw)
    assert [h["dist"] for h in ds().history(0)] == [1, 2, 3, 4]
    assert [(h["rel"], h["dist"]) for h in ds(memory_from="self").history(0)] == [("self", 2), ("self", 4)]
    assert [(h["rel"], h["dist"]) for h in ds(memory_from="partner").history(0)] == [("partner", 1), ("partner", 3)]
    # filtered BEFORE the max_history cap: the nearest own turn survives a cap of 1
    assert [h["dist"] for h in ds(memory_from="self", max_history=1).history(0)] == [2]
    with pytest.raises(ValueError):
        ds(memory_from="both")


def test_make_dataset_passes_memory_from(tmp_path):
    pytest.importorskip("torch")
    from test_memory_streams import make_streams
    from model.build import make_dataset
    lengths = {"C__1": 5, "C__2": 4}
    item = dict(id="C__2", video="C", text="hi", start=3, end=4, history=[H(["C__1"], "partner", 1)])
    cfg = dict(data=dict(features=make_streams(tmp_path, lengths), mode="streams", memory_from="self"),
               model=dict(memory=dict(entry_mode="retrieve")))
    ds = make_dataset(cfg, None, items=[dict(item)])
    assert ds.memory_from == "self" and ds.history(0) == []


def test_no_markers_hides_who_signed_and_keeps_the_picks(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from test_memory_retrieve import dataset, model
    from model.data import collate
    ds = dataset(tmp_path)
    on, off = model("qwen"), model("qwen", rel_marker=False)
    off.load_state_dict(on.state_dict())
    for m in (on, off):                                     # give the markers real values (they start at zero)
        with torch.no_grad():
            m.memory.merge_rel.weight.copy_(torch.randn_like(m.memory.merge_rel.weight))
    b = collate([ds[0], ds[1]])
    with torch.no_grad():
        p_on, p_off = on.prefix(b)[3]["retrieved"], off.prefix(b)[3]["retrieved"]
    assert p_on == p_off                                    # retrieval picks the same turns
    tok_off = off._memory(b)[0]
    with torch.no_grad():
        off.memory.merge_rel.weight.mul_(5.0)
    assert torch.allclose(tok_off, off._memory(b)[0])       # the marker no longer reaches the memory input
    assert not torch.allclose(on._memory(b)[0], tok_off)    # with the marker it does
    off.train()
    off.video.streams.drop.p = 0.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = off(collate([ds[0], ds[1]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    g = off.memory.merge_rel.weight.grad
    assert g is None or g.abs().sum() == 0                  # nothing to learn from who signed
    assert off.memory.merge_dist.weight.grad.abs().sum() > 0  # distance markers still train


def test_nearest4_k0_keeps_the_4_latest_turns(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from test_memory_retrieve import dataset, model
    from model.data import collate
    ds = dataset(tmp_path)
    m = model("qwen", raw_turns=4, retrieve_k=0).train()
    m.video.streams.drop.p = 0.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        info = m.prefix(collate([ds[0], ds[1]]))[3]
        out = m(collate([ds[0], ds[1]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert info["retrieved"][0] == [0, 1, 2, 3] and info["retrieved"][1] == [0, 1]   # C__7: 5 turns, D__3: 2 turns


def test_time_pieces_config_changes_only_the_memory_cutting():
    c, m = load("abl_time_pieces_qwen.yaml"), load("main_model_qwen.yaml")
    assert c["data"]["time_pieces"] == "median"
    assert c["model"]["memory"]["rel_marker"] is False and c["model"]["memory"]["dist_marker"] is False
    assert strip(c, "data.time_pieces", "model.memory.rel_marker", "model.memory.dist_marker") == strip(m)
    assert c["train"]["init_from"] == "runs/stage2a_openasl_qwen_s{seed}/best"


def test_time_pieces_cut_the_joined_earlier_video_from_the_newest_end(tmp_path):
    torch = pytest.importorskip("torch")
    from test_memory_streams import make_streams
    from model.data import DyadDataset
    lengths = {"C__1": 5, "C__2": 4, "C__3": 6, "C__4": 3}        # earlier: 5 + 4 + 6 = 15 frames (C__4 = target)
    item = dict(id="C__4", video="C", text="hello", start=9, end=10,
                history=[H(["C__3"], "partner", 1), H(["C__1", "C__2"], "self", 2)])     # nearest first
    streams = make_streams(tmp_path, lengths)
    ds = DyadDataset(None, streams, mode="streams", items=[dict(item)], time_pieces=7)
    ex = ds[0]
    sizes = [e["units"][0]["face"].shape[0] for e in ex["memory"]]
    assert sizes == [7, 7, 1] == ds.piece_sizes(0)                # newest end first; the oldest piece is the remainder
    assert [e["dist"] for e in ex["memory"]] == [1, 2, 3] and all(e["rel"] == 0 for e in ex["memory"])
    # the pieces are the units joined in time order (C__1, C__2, C__3), cut at fixed points, not at turn edges
    plain = DyadDataset(None, streams, mode="streams", items=[dict(item)])[0]
    order = [plain["memory"][1]["units"][0], plain["memory"][1]["units"][1], plain["memory"][0]["units"][0]]
    joined = torch.cat([u["face"] for u in order], 0)
    got = torch.cat([e["units"][0]["face"] for e in reversed(ex["memory"])], 0)
    assert torch.equal(joined, got)
    first_piece = ex["memory"][0]["units"][0]["face"]             # frames 8-14: the last frame of C__2 + all 6 of C__3
    assert torch.equal(first_piece, joined[8:15])
    with pytest.raises(ValueError):
        DyadDataset(None, streams, mode="features", items=[dict(item)], time_pieces=7)


def test_median_turn_frames_counts_each_turn_once(tmp_path):
    pytest.importorskip("torch")
    import json
    from test_memory_streams import make_streams
    from model.data import median_turn_frames
    lengths = {"C__1": 5, "C__2": 4, "C__3": 6, "C__4": 3, "C__5": 2}
    streams = make_streams(tmp_path, lengths)
    rows = [dict(id="C__4", history=[H(["C__3"], "partner", 1), H(["C__1", "C__2"], "self", 2)]),
            dict(id="C__5", history=[H(["C__4"], "self", 1), H(["C__3"], "partner", 2), H(["C__1", "C__2"], "self", 3)])]
    lst = tmp_path / "train.jsonl"
    lst.write_text("\n".join(json.dumps(r) for r in rows))
    assert median_turn_frames(str(lst), streams) == 6               # turns 3, 6, 9 frames -> median 6


def test_time_pieces_train_in_bf16_with_no_markers(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from test_memory_retrieve import ITEMS, LENGTHS, model
    from test_memory_streams import make_streams
    from model.data import DyadDataset, collate
    from model.build import memory_tokens
    ds = DyadDataset(None, make_streams(tmp_path, LENGTHS), mode="streams", items=[dict(r) for r in ITEMS],
                     time_pieces=4)
    m = model("qwen", rel_marker=False, dist_marker=False).train()
    m.video.streams.drop.p = 0.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        info = m.prefix(collate([ds[0], ds[1]]))[3]
        out = m(collate([ds[0], ds[1]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    # C__7 has 33 earlier frames -> 9 pieces (8 x 4 + 1); 2 nearest + 2 retrieved kept; D__3: 10 frames -> 3 pieces
    assert len(info["retrieved"][0]) == 4 and info["retrieved"][0][:2] == [0, 1] and len(info["retrieved"][1]) == 3
    for p in (m.memory.merge_rel.weight, m.memory.merge_dist.weight):
        assert p.grad is None or p.grad.abs().sum() == 0            # no who-signed and no distance marker
    cfg = dict(model=dict(memory=dict(entry_mode="retrieve", raw_turns=2, retrieve_k=2)))
    assert memory_tokens(cfg, ds) == [4 + 4 + 4 + 4, 4 + 4 + 2]     # batch budget counts pieces, not turns


@pytest.mark.parametrize("R", [3, 5])
def test_nearest_n_keeps_n_latest_plus_retrieved_and_trains_in_bf16(tmp_path, R):
    """raw_turns R + retrieve_k 2: the R latest turns always kept, the 2 retrieved come only from the older ones."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from test_memory_retrieve import dataset, model
    from model.data import collate
    ds = dataset(tmp_path)
    m = model("qwen", raw_turns=R, retrieve_k=2).train()
    m.video.streams.drop.p = 0.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        info = m.prefix(collate([ds[0], ds[1]]))[3]
        out = m(collate([ds[0], ds[1]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    p0 = info["retrieved"][0]                                   # C__7 has 5 earlier turns
    assert p0[:R] == list(range(R)) and len(p0) == min(5, R + 2) and all(e >= R for e in p0[R:])
    assert info["retrieved"][1] == [0, 1]                       # D__3 has 2 turns: all nearest


def test_nearest_n_batch_budget(tmp_path):
    from model.build import memory_tokens
    from test_memory_retrieve import dataset
    ds = dataset(tmp_path)
    fs = [sum(int(ds.index[u]["frames"]) for u in h["units"] if u in ds.index) for h in ds.history(0)]
    cfg = dict(model=dict(memory=dict(entry_mode="retrieve", raw_turns=3, retrieve_k=2)))
    assert memory_tokens(cfg, ds)[0] == sum(fs[:3]) + sum(sorted(fs[3:], reverse=True)[:2])


def test_main_model_with_fixed_lists_changes_only_the_lists():
    """User 2026-12-28: the main model again, corrected memory lists, nothing else changed (patience 5 as that run)."""
    new, old = load("main_model_fixedlists_qwen.yaml"), load("dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen.yaml")
    assert new["model"] == old["model"] and new["train"] == old["train"]
    changed = {k for k in new["data"] if new["data"][k] != old["data"].get(k)}
    assert changed == {"train", "valid", "test", "units"} and set(new["data"]) == set(old["data"])
    assert all(new["data"][k] == old["data"][k].replace("/lists/", "/lists_fixed/") for k in changed)
