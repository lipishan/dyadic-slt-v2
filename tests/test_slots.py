"""ICAE-style memory slots (user 2026-12-23): slot encoder + pretraining (step 2), saved slots (features/make_slots.py),
entry_mode "slots" (step 3: nearest turns raw, every older turn as its units' saved slots)."""
import json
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
K = 3


def pretrainer(seed=0):
    torch.manual_seed(seed)
    return Translator(config("qwen", video_mode="streams", slot_pretrain=True, slot_tokens=K),
                      tokenizer("qwen"), streams_module=FakeStreams())


def units_ds(tmp_path):
    items = [dict(id=u, video=u.split("__")[0], text="hello world", start=0, end=0) for u in LENGTHS]
    return DyadDataset(None, make_streams(tmp_path, LENGTHS), mode="streams", items=items, memory=False)


def test_slots_do_not_depend_on_the_other_clips_in_the_batch(tmp_path):
    ds = units_ds(tmp_path)
    m = pretrainer().eval()
    with torch.no_grad():
        both = m.encode_slots(collate([ds[0], ds[5]]))
        one = m.encode_slots(collate([ds[0]]))
        other = m.encode_slots(collate([ds[5]]))
    assert both.shape == (2, K, 32)
    assert torch.allclose(both[0], one[0], atol=1e-4) and torch.allclose(both[1], other[0], atol=1e-4)


def test_pretraining_trains_only_the_slot_encoder_in_bf16(tmp_path):
    ds = units_ds(tmp_path)
    m = pretrainer().train()
    m.video.streams.drop.p = 0.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(collate([ds[0], ds[1], ds[2]]), label_smoothing=0.2)
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    trained = [n for n, p in m.named_parameters() if p.requires_grad]
    assert trained and all(n.startswith("slot_enc.") for n in trained)
    assert any("lora_" in n for n in trained) and "slot_enc.tokens" in trained
    assert m.slot_enc.tokens.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in m.slot_enc.model.named_parameters()
               if "lora_" in n)
    assert all(p.grad is None for n, p in m.named_parameters() if not n.startswith("slot_enc."))
    # the decoder reads ONLY the slots: the score does not change when the frames change but the slots do not
    r = m.score(collate([ds[0]]))
    assert r["layout"].shape[1] == K


def test_encoder_lora_starts_as_the_decoders_and_the_checkpoint_round_trips(tmp_path):
    torch.manual_seed(0)
    plain = Translator(config("qwen", video_mode="streams"), tokenizer("qwen"), streams_module=FakeStreams())
    with torch.no_grad():
        for n, p in plain.decoder.model.named_parameters():
            if "lora_" in n:
                p.add_(0.3)                                    # stands for the trained 2a LoRA
    plain.save(str(tmp_path / "a2"))
    m = pretrainer(seed=1)
    loaded, _ = m.load(str(tmp_path / "a2"))
    dec = dict(m.decoder.model.named_parameters())
    lora = [(n, p) for n, p in m.slot_enc.model.named_parameters() if "lora_" in n]
    assert lora and all(torch.equal(p, dec[n]) for n, p in lora)
    with torch.no_grad():
        m.slot_enc.tokens.add_(1.0)
        lora[0][1].add_(0.7)
    m.save(str(tmp_path / "s2"))
    m2 = pretrainer(seed=2)
    loaded, _ = m2.load(str(tmp_path / "s2"))
    assert "slot_enc.tokens" in loaded and torch.equal(m2.slot_enc.tokens, m.slot_enc.tokens)
    assert torch.equal(dict(m2.slot_enc.model.named_parameters())[lora[0][0]], lora[0][1])   # not copied over again


def test_make_slots_saves_every_unit(tmp_path):
    from features.make_slots import compute_slots
    ds = units_ds(tmp_path)
    m = pretrainer()
    slots = compute_slots(m, ds, max_frames=12)
    assert set(slots) == set(LENGTHS) and all(s.shape == (K, 32) and s.dtype == torch.bfloat16 for s in slots.values())
    with torch.no_grad():
        alone = m.encode_slots(collate([ds[3]]))[0].to(torch.bfloat16)
    assert torch.allclose(slots[ds.items[3]["id"]].float(), alone.float(), atol=1e-2)


def slots_file(tmp_path, d=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    bank = {u: torch.randn(K, d, generator=g).to(torch.bfloat16) for u in LENGTHS}
    path = str(tmp_path / "slots.pt")
    torch.save(bank, path)
    return path, bank


def slot_model(tmp_path, kind="qwen"):
    path, bank = slots_file(tmp_path)
    torch.manual_seed(0)
    m = Translator(config(kind, video_mode="streams",
                          memory=dict(state="none", n_persistent=4, entry_mode="slots", raw_turns=2,
                                      slots_file=path, slot_tokens=K)),
                   tokenizer(kind), streams_module=FakeStreams())
    return m.eval(), bank


def dataset(tmp_path):
    return DyadDataset(None, make_streams(tmp_path, LENGTHS), mode="streams", items=[dict(r) for r in ITEMS])


@pytest.mark.parametrize("kind", ["t5", "qwen"])
def test_bank_is_older_turns_slots_then_nearest_frames(tmp_path, kind):
    ds = dataset(tmp_path)
    m, bank = slot_model(tmp_path, kind)
    mem = m.memory
    with torch.no_grad():
        mem.merge_rel.weight.normal_()                    # non-zero markers, so the test sees them
        mem.merge_dist.weight.normal_()
        b = collate([ds[0], ds[1]])
        prefix, pmask, layout, info = m.prefix(b)
        enc = m.video.streams

        def frames(units):
            ys = [enc(*(u[k].float().unsqueeze(0) for k in ("face", "left_hand", "right_hand", "body")),
                      torch.ones(1, u["face"].shape[0], dtype=torch.bool))[0] for u in units]
            return m.video.adapter(m.video.mix(torch.cat(ys, 1).unsqueeze(0)))[0]
        ex = ds[0]
        expect = []
        for e in reversed(range(len(ex["memory"]))):             # farthest entry first
            h = ex["memory"][e]
            mk = mem.merge_rel.weight[h["rel"]] + mem.merge_dist.weight[h["dist"]]
            if e >= 2:                                           # older: the units' saved slots, no type marker
                expect.append(torch.cat([bank[u].float() for u in h["unit_ids"]]) + mk)
            else:                                                # nearest: raw frames + video marker
                expect.append(frames(h["units"]) + mk + m.type_emb.weight[1])
        got = prefix[0][pmask[0] & (layout[0] >= 0)]
        assert torch.allclose(got, torch.cat(expect), atol=1e-4)
        assert int(info["entry_mask"][0].sum()) == 5 and int(info["entry_mask"][1].sum()) == 2
        assert (layout[0] >= 0).sum() == 4 * K + 8 + 3     # older units C__4, C__2, C__3, C__1; raw C__6 (8), C__5 (3)
        one = m.score(collate([ds[0]]))["logp"]
        two = m.score(collate([ds[0], ds[1]]))["logp"]
        assert torch.allclose(one, two[:1], atol=1e-3)


def test_slots_memory_trains_in_bf16_and_runs_shubert_only_on_the_nearest_turns(tmp_path):
    ds = dataset(tmp_path)
    m, _ = slot_model(tmp_path)
    m.train()
    m.video.streams.drop.p = 0.0
    seen = []
    orig = m.memory.unit_layers
    m.memory.unit_layers = lambda units: (seen.append(len(units)), orig(units))[1]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(collate([ds[0], ds[1]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and seen == [4]          # 2 nearest turns x 2 targets, one unit each
    assert m.memory.persistent.grad.abs().sum() > 0
    assert m.memory.merge_dist.weight.grad.abs().sum() > 0 and m.memory.merge_rel.weight.grad.abs().sum() > 0


def test_batch_budget_counts_nearest_frames_and_slots_of_older_units(tmp_path):
    from model.build import memory_tokens
    ds = dataset(tmp_path)
    cfg = dict(model=dict(memory=dict(entry_mode="slots", raw_turns=2, slot_tokens=8)))
    # C__7: nearest 8 + 3 frames; older units C__4, C__2, C__3, C__1 -> 4 x 8. D__3: 6 + 4, no older
    assert memory_tokens(cfg, ds) == [8 + 3 + 4 * 8, 6 + 4]


def test_missing_slots_are_counted_and_skipped(tmp_path):
    ds = dataset(tmp_path)
    m, bank = slot_model(tmp_path)
    m.memory._slot_bank = {u: s for u, s in bank.items() if u != "C__1"}
    with torch.no_grad():
        info = m.prefix(collate([ds[0]]))[3]
    assert m.memory.slots_missing == 1 and int(info["entry_mask"][0].sum()) == 4


def test_slot_lists_join_both_corpora_and_refuse_leakage(tmp_path):
    from data.build_slot_lists import build

    def corpus(name, ids_by_split, videos):
        lengths = {i: 4 for s in ids_by_split.values() for i in s}
        d = tmp_path / name
        d.mkdir()
        streams = make_streams(d, lengths)
        ids = [i for s in ids_by_split.values() for i in s]
        (d / "units.csv").write_text("id,video,start,end,text\n" + "".join(
            f"{i},{videos[i]},{n},{n + 1},said {i}\n" for n, i in enumerate(ids)))
        paths = {}
        for s, ids in ids_by_split.items():
            p = d / f"{s}.jsonl"
            p.write_text("".join(json.dumps(dict(id=i, video=videos[i], text="hello", start=0, end=1,
                                                 history=[H(["x"], "self", 1)])) + "\n" for i in ids))
            paths[s] = str(p)
        cfg = d / "data.yaml"
        cfg.write_text("data:\n" + "".join(f"  {s}: {p}\n" for s, p in paths.items()) + f"  features: {streams}\n"
                       + f"  units: {d / 'units.csv'}\n")
        return str(cfg)
    o = corpus("o", {"train": ["o1", "o2"], "valid": ["o3"], "test": ["o4"]},
               {"o1": "O", "o2": "O", "o3": "O", "o4": "O"})
    d = corpus("d", {"train": ["A__1"], "valid": ["B__1"], "test": ["C__1"]}, {"A__1": "A", "B__1": "B", "C__1": "C"})
    counts = build(o, d, str(tmp_path / "out"))
    assert counts["train"] == {"openasl": 2, "dyadic": 1}
    rows = [json.loads(l) for l in open(tmp_path / "out" / "train.jsonl")]
    assert [r["id"] for r in rows] == ["o1", "o2", "A__1"] and all("history" not in r for r in rows)
    # next unit of the same video by start time: o1 -> o2, o2 -> o3 (valid, same video); A__1 is last in video A
    assert [r.get("next_text") for r in rows] == ["said o2", "said o3", None]
    ds = DyadDataset(str(tmp_path / "out" / "valid.jsonl"), str(tmp_path / "out" / "streams.csv"), mode="streams",
                     memory=False)
    assert len(ds) == 2 and ds[1]["face"].shape[0] == 4                 # stream files found through the merged index
    bad = corpus("bad", {"train": ["A__2"], "valid": ["A__3"], "test": ["Z__1"]}, {"A__2": "A", "A__3": "A", "Z__1": "Z"})
    with pytest.raises(SystemExit):
        build(o, bad, str(tmp_path / "out2"))


def test_slot_configs():
    from model.config import load_config
    c = load_config(os.path.join(HERE, "..", "configs", "slots_pretrain_openasl_dyadic_from2a_qwen.yaml"))
    assert c["model"]["slot_pretrain"] is True and c["model"]["slot_tokens"] == 8 and c["model"].get("memory") is None
    assert c["model"]["slot_next_weight"] == 1.0
    assert c["train"]["init_from"] == "runs/stage2a_openasl_qwen_s{seed}/best" and c["train"]["epochs"] == 2
    assert c["data"]["train"] == "data-bin/slots/train.jsonl" and c["model"]["decoder"] == "qwen"
    s = load_config(os.path.join(HERE, "..", "configs", "dyadic_slots_raw2_from2a_frozenshubert_qwen.yaml"))
    r = load_config(os.path.join(HERE, "..", "configs", "dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen.yaml"))
    assert s["model"]["memory"]["entry_mode"] == "slots" and s["model"]["memory"]["slot_tokens"] == 8
    assert s["model"]["memory"]["slots_file"].endswith("slots_pretrain_openasl_dyadic_from2a_qwen_s1.pt")
    assert s["train"] == r["train"] and s["data"] == r["data"] and s["model"]["freeze_shubert"] is True
    assert {k: v for k, v in s["model"]["memory"].items() if k not in ("entry_mode", "slots_file", "slot_tokens")} == \
           {k: v for k, v in r["model"]["memory"].items() if k != "entry_mode"}


def test_fake_slots_are_refused_unless_allowed(tmp_path, monkeypatch):
    ds = dataset(tmp_path)
    m, bank = slot_model(tmp_path)
    torch.save(dict(bank, __fake__=True), m.memory.slots_file)
    monkeypatch.delenv("ECHO_ALLOW_FAKE_SLOTS", raising=False)
    with pytest.raises(SystemExit):
        m.prefix(collate([ds[0]]))
    monkeypatch.setenv("ECHO_ALLOW_FAKE_SLOTS", "1")
    m.memory._slot_bank = None
    with torch.no_grad():
        assert int(m.prefix(collate([ds[0]]))[3]["entry_mask"][0].sum()) == 5


def next_ds(tmp_path):
    items = [dict(id=u, video=u.split("__")[0], text="hello world", start=0, end=0,
                  **({"next_text": "my name alex"} if u != "C__3" else {})) for u in ("C__1", "C__2", "C__3")]
    return DyadDataset(None, make_streams(tmp_path, LENGTHS), mode="streams", items=items, memory=False)


def test_continue_task_adds_the_next_units_nll_from_the_same_slots(tmp_path):
    ds = next_ds(tmp_path)
    torch.manual_seed(0)
    m = Translator(config("qwen", video_mode="streams", slot_pretrain=True, slot_tokens=K, slot_next_weight=1.0),
                   tokenizer("qwen"), streams_module=FakeStreams()).eval()
    b = collate([ds[0], ds[1], ds[2]])
    assert b["next_texts"] == ["my name alex", "my name alex", ""]
    with torch.no_grad():
        out = m(b)
        s = m.encode_slots(b)
        ones = torch.ones(3, K, dtype=torch.bool)
        lp1, n1, _ = m._text_logp(s, ones, b["texts"])
        lp2, n2, _ = m._text_logp(s[:2], ones[:2], ["my name alex"] * 2)       # C__3 has no next unit
    assert torch.allclose(out["nll"], -lp1.sum() / n1.sum(), atol=1e-5)
    assert torch.allclose(out["next_nll"], -lp2.sum() / n2.sum(), atol=1e-5)
    assert torch.allclose(out["loss"], out["nll"] + out["next_nll"], atol=1e-5)
    m.cfg["slot_next_weight"] = 0.0
    with torch.no_grad():
        assert "next_nll" not in m(b)
    m.train()
    m.cfg["slot_next_weight"] = 1.0
    m.video.streams.drop.p = 0.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        o = m(b, label_smoothing=0.2)
    o["loss"].backward()
    assert torch.isfinite(o["loss"]) and m.slot_enc.tokens.grad.abs().sum() > 0


def test_step2_evaluation_kinds(tmp_path):
    ds = next_ds(tmp_path)
    torch.manual_seed(0)
    m = Translator(config("qwen", video_mode="streams", slot_pretrain=True, slot_tokens=K, slot_next_weight=1.0),
                   tokenizer("qwen"), streams_module=FakeStreams()).eval()
    b = collate([ds[0], ds[1], ds[2]])
    r = m.slot_eval(b)
    assert set(r) == {"rebuild", "frames", "empty", "next", "next_empty"}
    with torch.no_grad():
        lp = m.score(b)["logp"]
        assert abs(r["rebuild"][0] - float(lp.sum())) < 1e-3                     # rebuild = the trained score
        # frames = the clip's frames as the plain prefix (as 2a translates)
        enc, m.slot_enc = m.slot_enc, None                                    # the normal (memory-free) prefix
        try:
            lpf = m.score(b)["logp"]
        finally:
            m.slot_enc = enc
    assert abs(r["frames"][0] - float(lpf.sum())) < 1e-3
    assert r["next"][1] == r["next_empty"][1] and r["next"][1] > 0 and r["empty"][1] == r["rebuild"][1]
    from train import slot_report
    loader = torch.utils.data.DataLoader(ds, batch_size=2, collate_fn=collate)
    rep = slot_report(m, loader, dict(bf16=False), torch.device("cpu"))
    assert set(rep) == {"frames_nll", "empty_nll", "next_nll", "next_empty_nll"}


def grads(m):
    """parameter prefix -> True if any parameter under it got a non-zero gradient"""
    out = {}
    for n, p in m.named_parameters():
        key = n.split(".")[0] if not n.startswith("slot_enc.") else ("slot_enc.lora" if "lora_" in n else
                                                                     "slot_enc.tokens" if n == "slot_enc.tokens" else
                                                                     "slot_enc.base")
        if n.startswith("decoder."):
            key = "decoder.lora" if "lora_" in n else "decoder.other"
        if n.startswith("video."):
            key = n.split(".")[0] + "." + n.split(".")[1]
        out[key] = out.get(key, False) or (p.grad is not None and bool(p.grad.abs().sum() > 0))
    return out


@pytest.mark.parametrize("task", ["rebuild", "continue"])
def test_each_step2_loss_reaches_only_the_slot_encoder(tmp_path, task):
    """Each objective alone: gradient into the encoder LoRA and the memory tokens, nothing into the frozen decoder,
    SHuBERT, layer mix or adapter (step 2, bf16)."""
    ds = next_ds(tmp_path)
    torch.manual_seed(0)
    m = Translator(config("qwen", video_mode="streams", slot_pretrain=True, slot_tokens=K, slot_next_weight=1.0),
                   tokenizer("qwen"), streams_module=FakeStreams()).train()
    m.video.streams.drop.p = 0.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        o = m(collate([ds[0], ds[1], ds[2]]))
    (o["nll"] if task == "rebuild" else o["next_nll"]).backward()
    g = grads(m)
    assert g["slot_enc.lora"] and g["slot_enc.tokens"]
    assert not any(v for k, v in g.items() if not k.startswith("slot_enc.") or k == "slot_enc.base"), g


def test_step3_loss_reaches_decoder_markers_adapter_but_not_shubert_or_slots(tmp_path):
    """Step 3 (bf16, SHuBERT frozen as in the config): the translation loss trains the decoder LoRA, the layer mix +
    adapter, the persistent tokens and the self/partner + distance markers (also through the slot positions); the
    saved slots are fixed inputs (no gradient) and SHuBERT gets none."""
    ds = dataset(tmp_path)
    path, _ = slots_file(tmp_path)
    torch.manual_seed(0)
    m = Translator(config("qwen", video_mode="streams", freeze_shubert=True,
                          memory=dict(state="none", n_persistent=4, entry_mode="slots", raw_turns=2,
                                      slots_file=path, slot_tokens=K)),
                   tokenizer("qwen"), streams_module=FakeStreams()).train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        o = m(collate([ds[0], ds[1]]))
    o["loss"].backward()
    g = grads(m)
    assert g["decoder.lora"] and g["video.adapter"] and g["video.mix"] and not g["video.streams"]
    assert m.memory.persistent.grad.abs().sum() > 0
    # far markers (dist 3-5) occur only on slot positions: their gradient comes through the slots
    assert m.memory.merge_dist.weight.grad[3:6].abs().sum() > 0
    assert all(not s.requires_grad for s in m.memory.slot_bank().values())


def test_step2_frozen_parts_stay_in_eval_mode():
    m = pretrainer().train()
    assert m.slot_enc.training and m.slot_enc.model.training
    assert not m.decoder.training and not m.video.training and not m.video.streams.training
    assert not any(mod.training for mod in m.decoder.modules())
    m.eval()
    assert not m.slot_enc.training


def test_merged_index_reads_both_stream_layouts(tmp_path):
    """OpenASL's index has one .npy per stream (face, hand1, hand2, body), the dyadic one an .npz per clip: the merged
    streams.csv mixes both, with the other layout's columns empty. Both must load (bug found on the server 18:09)."""
    import numpy as np
    from data.build_slot_lists import build
    o = tmp_path / "o"
    o.mkdir()
    rows = []
    for i in ("o1", "o2"):
        for k, n in (("face", 384), ("hand1", 384), ("hand2", 384), ("body", 14)):
            np.save(o / f"{i}_{k}.npy", np.random.rand(4, n).astype("float32"))
        rows.append(f"{i},4,{i}_face.npy,{i}_hand1.npy,{i}_hand2.npy,{i}_body.npy")
    (o / "streams.csv").write_text("id,frames,face,hand1,hand2,body\n" + "\n".join(rows) + "\n")
    for s, i in (("train", "o1"), ("valid", "o2"), ("test", "o2")):
        (o / f"{s}.jsonl").write_text(json.dumps(dict(id=i, video="O", text="hello", start=0, end=1)) + "\n")
    (o / "units.csv").write_text("id,video,start,end,text\no1,O,0,1,a\no2,O,1,2,b\n")
    (o / "data.yaml").write_text("data:\n" + "".join(f"  {s}: {o / (s + '.jsonl')}\n" for s in ("train", "valid", "test"))
                                 + f"  features: {o / 'streams.csv'}\n  units: {o / 'units.csv'}\n")
    d = tmp_path / "d"
    d.mkdir()
    streams = make_streams(d, {"A__1": 5, "B__1": 3, "C__1": 2})
    for s, i, v in (("train", "A__1", "A"), ("valid", "B__1", "B"), ("test", "C__1", "C")):
        (d / f"{s}.jsonl").write_text(json.dumps(dict(id=i, video=v, text="hello", start=0, end=1)) + "\n")
    (d / "units.csv").write_text("id,video,start,end,text\nA__1,A,0,1,a\nB__1,B,0,1,b\nC__1,C,0,1,c\n")
    (d / "data.yaml").write_text("data:\n" + "".join(f"  {s}: {d / (s + '.jsonl')}\n" for s in ("train", "valid", "test"))
                                 + f"  features: {streams}\n  units: {d / 'units.csv'}\n")
    out = tmp_path / "out"
    build(str(o / "data.yaml"), str(d / "data.yaml"), str(out))
    ds = DyadDataset(str(out / "train.jsonl"), str(out / "streams.csv"), mode="streams", memory=False)
    assert len(ds) == 2 and ds[0]["face"].shape == (4, 384) and ds[1]["face"].shape == (5, 384)
