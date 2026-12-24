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
