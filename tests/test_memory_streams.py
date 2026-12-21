"""Memory read live through SHuBERT from stream files (decision 2026-12-14), tested with a small SHuBERT stand-in."""
import csv
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
from helpers_model import config, tokenizer  # noqa: E402
from model.data import DyadDataset, LengthBatches, collate  # noqa: E402
from model.translator import Translator  # noqa: E402

nn = torch.nn


class FakeStreams(nn.Module):
    """Same interface as SHuBERTStreams: streams + mask -> (B, 12, T, 768). Has dropout and a masked mean over time
    (so padding mistakes would change the result)."""

    def __init__(self, L=12, D=768):
        super().__init__()
        self.inp = nn.ModuleDict({k: nn.Linear(n, D) for k, n in
                                  (("face", 384), ("left_hand", 384), ("right_hand", 384), ("body", 14))})
        self.layers = nn.ModuleList(nn.Linear(D, D) for _ in range(L))
        self.drop = nn.Dropout(0.5)

    def forward(self, face, left_hand, right_hand, body, mask):
        x = self.inp["face"](face) + self.inp["left_hand"](left_hand) + self.inp["right_hand"](right_hand) \
            + self.inp["body"](body)
        x = self.drop(x)
        m = mask.unsqueeze(-1).float()
        out = []
        for lin in self.layers:
            ctx = (x * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
            x = torch.tanh(lin(x) + 0.1 * ctx) * m
            out.append(x)
        return torch.stack(out, 1)


def make_streams(tmp_path, lengths, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for uid, T in lengths.items():
        np.savez(tmp_path / f"{uid}.npz", face=rng.normal(size=(T, 384)).astype("float16"),
                 left_hand=rng.normal(size=(T, 384)).astype("float16"),
                 right_hand=rng.normal(size=(T, 384)).astype("float16"),
                 body_posture=rng.normal(size=(T, 14)).astype("float32"))
        rows.append(f"{uid},{T},{uid}.npz,True")
    (tmp_path / "streams.csv").write_text("id,frames,npz,crop_ok\n" + "\n".join(rows) + "\n")
    return str(tmp_path / "streams.csv")


def H(units, rel, dist, same=False):
    return dict(units=units, rel=rel, dist=dist, same_turn=same)


LENGTHS = {"A__1": 5, "A__2": 7, "A__3": 3, "A__4": 6, "B__1": 4, "B__2": 8}
ITEMS = [dict(id="A__4", video="A", text="hello world we are signing", start=9, end=10,
              history=[H(["A__3"], "self", 0, True), H(["A__1", "A__2"], "partner", 1)]),
         dict(id="B__2", video="B", text="my name alex", start=5, end=6, history=[H(["B__1"], "partner", 1)])]


def dataset(tmp_path, **kw):
    return DyadDataset(None, make_streams(tmp_path, LENGTHS), mode="streams", items=[dict(r) for r in ITEMS], **kw)


def model(kind="t5", **mem):
    torch.manual_seed(0)
    m = Translator(config(kind, video_mode="streams", memory=dict(dict(state="mamba", n_persistent=2), **mem)),
                   tokenizer(kind), streams_module=FakeStreams())
    return m.eval()


def test_loader_gives_memory_units_and_budgets_memory_frames(tmp_path):
    ds = dataset(tmp_path)
    ex = ds[0]
    assert [len(e["units"]) for e in ex["memory"]] == [1, 2] and ex["memory"][1]["units"][1]["face"].shape == (7, 384)
    assert ds.mem_frames(0) == 3 + 5 + 7 and ds.mem_frames(1) == 4
    b = collate([ds[0], ds[1]])
    assert len(b["mem_units"]) == 4 and b["mem_unit_entry"].tolist() == [0, 1, 1, 2]
    assert b["mem_mask"].tolist() == [[True, True], [True, False]] and "mem" not in b
    s = LengthBatches(ds, batch_size=8, batch_mem_frames=15, shuffle=False)
    assert sorted(len(x) for x in s) == [1, 1]                       # 15 + 4 > 15: two batches
    assert len(LengthBatches(ds, batch_size=8, shuffle=False)) == 1
    assert DyadDataset(None, str(tmp_path / "streams.csv"), mode="streams", items=[dict(r) for r in ITEMS],
                       memory=False)[0]["memory"] == []


@pytest.mark.parametrize("kind", ["t5", "qwen"])
def test_a_sample_scores_the_same_alone_and_in_a_batch(tmp_path, kind):
    ds = dataset(tmp_path)
    m = model(kind)
    with torch.no_grad():
        both = m.score(collate([ds[0], ds[1]]))["logp"]
        for i in range(2):
            assert torch.allclose(both[i], m.score(collate([ds[i]]))["logp"][0], atol=1e-3)


def test_entry_is_attention_over_all_frames_of_its_units_and_chunking_changes_nothing(tmp_path):
    ds = dataset(tmp_path)
    m = model()
    b = collate([ds[0]])
    with torch.no_grad():
        v, _ = m.memory.frame_entries(b["mem_units"], b["mem_unit_entry"], 2)
        # by hand: entry 1 = units A__1 + A__2 -> SHuBERT per unit -> join frames -> mix + adapter -> attention
        enc = m.video.streams
        layers = []
        for u in b["mem_units"][1:]:
            T = u["face"].shape[0]
            y = enc(*(u[k].float().unsqueeze(0) for k in ("face", "left_hand", "right_hand", "body")),
                    torch.ones(1, T, dtype=torch.bool))[0]
            layers.append(y)
        x = m.video.adapter(m.video.mix(torch.cat(layers, 1).unsqueeze(0)))[0]
        p = m.memory.pool
        a = torch.softmax(p.k(x) @ p.q / x.shape[-1] ** 0.5, 0)
        assert torch.allclose(v[1], (a.unsqueeze(-1) * x).sum(0), atol=1e-5)
        m.memory.mem_chunk_frames = 1                                 # one unit per SHuBERT call
        v2, _ = m.memory.frame_entries(b["mem_units"], b["mem_unit_entry"], 2)
    assert torch.allclose(v, v2, atol=1e-5)


def test_shubert_learns_only_from_the_current_clip_and_memory_is_read_without_dropout(tmp_path):
    ds = dataset(tmp_path)
    m = model().train()
    b = collate([ds[0], ds[1]])
    args = {k: b[k] for k in ("mem_mask", "rel", "dist", "mem_unit_entry")}
    tok, mask, info = m.memory(mem_units=b["mem_units"], **args)
    tok.sum().backward()
    assert all(p.grad is None for p in m.video.streams.parameters())     # memory path: no gradient into SHuBERT
    assert m.video.mix.w.grad.abs().sum() > 0 and m.memory.pool.q.grad.abs().sum() > 0
    assert m.video.streams.training                                       # training mode restored
    v1, _ = m.memory.frame_entries(b["mem_units"], b["mem_unit_entry"], 4)
    v2, _ = m.memory.frame_entries(b["mem_units"], b["mem_unit_entry"], 4)
    assert torch.allclose(v1, v2)                                         # no dropout while reading memory
    m.zero_grad()
    m(b)["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.video.streams.parameters())


def test_training_and_evaluation_end_to_end_with_streams_memory(tmp_path):
    """train.py and evaluate.py with memory read through SHuBERT (stand-in), including a long unit cut into pieces."""
    from eval import evaluate
    from helpers_pipeline import load_train
    import yaml
    rng = np.random.default_rng(1)
    lengths, units = {}, []
    for v in range(6):
        split = "train" if v < 2 else ("valid" if v < 4 else "test")
        t = 0.0
        for k in range(4):
            uid = f"V{v}__{k}"
            T = 40 if (split == "test" and k == 3) else int(rng.integers(4, 9))
            lengths[uid] = T
            units.append(dict(id=uid, video=f"V{v}", split=split, signer="AB"[k % 2], start=t, end=t + T / 10,
                              text=["hello alex", "thank you alex", "good news today", "my name alex"][(v + k) % 4]))
            t += T / 10 + 0.5
    streams = make_streams(tmp_path, lengths)
    for split in ("train", "valid", "test"):
        with open(tmp_path / f"{split}.jsonl", "w") as f:
            for u in units:
                if u["split"] != split:
                    continue
                earlier = [e for e in units if e["video"] == u["video"] and e["end"] <= u["start"]][::-1]
                hist = [H([e["id"]], "self" if e["signer"] == u["signer"] else "partner", i + 1)
                        for i, e in enumerate(earlier)]
                f.write(json.dumps(dict(u, history=hist)) + "\n")
    with open(tmp_path / "units.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(units[0]))
        w.writeheader()
        w.writerows(units)
    tok_dir = tmp_path / "tok"
    tokenizer("t5").save_pretrained(tok_dir)
    cfg = dict(model=config("t5", tokenizer=str(tok_dir), video_mode="streams", shubert_ckpt=None,
                            memory=dict(state="gru", n_persistent=2), beams=1, max_new_tokens=4),
               data=dict(train=str(tmp_path / "train.jsonl"), valid=str(tmp_path / "valid.jsonl"),
                         test=str(tmp_path / "test.jsonl"), units=str(tmp_path / "units.csv"), features=streams,
                         mode="streams", batch_size=4, max_tokens=None, batch_mem_frames=60, num_workers=0,
                         max_seconds=3.0, valid_max_seconds=3.0),
               train=dict(epochs=1, warmup_steps=1, bf16=False, log_every=1, runs_dir=str(tmp_path / "runs"),
                          gap_batches=2, label_smoothing=0.2))
    path = tmp_path / "sm.yaml"
    yaml.safe_dump(cfg, open(path, "w"))
    import model.translator as tr
    orig = tr.load_shubert
    tr.load_shubert = lambda repo, ck=None: None                        # no official SHuBERT in tests
    orig_ve = tr.VideoEncoder

    def ve(*a, **k):
        k["streams_module"] = k.get("streams_module") or FakeStreams()
        return orig_ve(*a, **k)
    tr.VideoEncoder = ve
    try:
        load_train().main([str(path), "--seed", "1"])
        run = tmp_path / "runs" / "sm_s1"
        log = [json.loads(l) for l in open(run / "log.jsonl")]
        assert log[-1]["memory_gap"] != 0 and log[-1]["video_gap"] != 0
        evaluate.main(["--run", str(run), "--split", "test", "--window_seconds", "2", "--nll_max_seconds", "3",
                       "--beams", "1", "--tokens"])
    finally:
        tr.load_shubert, tr.VideoEncoder = orig, orig_ve
    rows = list(csv.DictReader(open(run / "eval_test" / "units.csv")))
    assert len(rows) == 8 and all(r["hyp"] is not None for r in rows)
    longs = [r for r in rows if float(r["seconds"]) > 3]
    assert len(longs) == 2 and all(int(r["pieces"]) >= 2 for r in longs)
    assert all(r["logp_nomem"] != "" for r in rows if r["logp"] != "")


def test_long_unit_pieces_get_the_memory_plus_earlier_pieces(tmp_path):
    from eval import evaluate
    lengths = dict(LENGTHS, A__5=90)
    items = [dict(id="A__5", video="A", text="hello world", start=20, end=29,
                  history=[H(["A__3"], "self", 0, True), H(["A__1"], "partner", 1)])]
    ds = DyadDataset(None, make_streams(tmp_path, lengths), mode="streams", items=items)
    m = model()
    seen = []
    real = m.translate

    def spy(batch, **kw):
        seen.append((batch["mem_mask"].sum().item(), len(batch["mem_units"]),
                     sum(u["face"].shape[0] for u in batch["mem_units"])))
        return real(batch, **kw)
    m.translate = spy
    hyp, n, _ = evaluate.translate_long(m, ds, 0, torch.device("cpu"), window=3.0, body_dir=None, k_pieces=16,
                                        beams=1)
    assert n >= 3 and len(seen) == n
    # piece 1: the 2 memory entries (A__3 same turn, A__1); later pieces: same entries, the same-turn entry grows
    assert seen[0][:2] == (2, 2) and all(s[0] == 2 for s in seen)
    assert [s[1] for s in seen] == list(range(2, 2 + n))
    frames = [s[2] for s in seen]
    assert frames[0] == 3 + 5                                         # A__3 + A__1 only
    assert all(b > a for a, b in zip(frames, frames[1:]))            # each piece adds the one before it
    assert frames[-1] - frames[0] < 90                                # never the piece being translated


REPO = os.environ.get("SHUBERT_REPO", os.path.join(ROOT, "third_party", "SHuBERT"))


@pytest.mark.skipif(not os.path.isdir(os.path.join(REPO, "fairseq")), reason="SHuBERT code not in third_party/")
def test_memory_through_the_real_shubert_code(tmp_path):
    ds = dataset(tmp_path)
    torch.manual_seed(0)
    m = Translator(config("t5", video_mode="streams", shubert_repo=REPO, shubert_ckpt=None,
                          memory=dict(state="mamba", n_persistent=2)), tokenizer("t5")).eval()
    with torch.no_grad():
        both = m.score(collate([ds[0], ds[1]]))["logp"]
        alone = m.score(collate([ds[0]]))["logp"]
    assert torch.isfinite(both).all() and torch.allclose(both[0], alone[0], atol=1e-3)
    m.train()
    m(collate([ds[0], ds[1]]), label_smoothing=0.2)["loss"].backward()
    assert m.video.streams.training and m.video.mix.w.grad.abs().sum() > 0


def test_segment_pool_accepts_bf16_frames_and_returns_fp32():
    """2b crash 2026-12-16: under bf16 autocast the pooled frames were bf16 and the weights fp32 (index_add error)."""
    from model.memory import AttnPool, segment_pool
    torch.manual_seed(0)
    seg = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2])
    for K in (1, 4):                                                        # one query, and K queries (2026-12-18)
        pool, x = AttnPool(16, K), torch.randn(9, 16)
        ref, _ = segment_pool(pool, x, seg, 3)
        out, a = segment_pool(pool, x.bfloat16(), seg, 3)
        assert out.dtype == torch.float32 and a.dtype == torch.float32
        assert out.shape == ((3, 16) if K == 1 else (3, K, 16)) and torch.allclose(out, ref, atol=0.05)
        same, _ = pool(x.view(1, 9, 16)[:, :3], torch.ones(1, 3, dtype=torch.bool))     # segment 0 by AttnPool
        assert torch.allclose(same[0], ref[0], atol=1e-5)


@pytest.mark.parametrize("kind", ["t5", "qwen"])
@pytest.mark.parametrize("state,K", [("mamba", 1), ("mts", 1), ("gru", 1), ("titans", 1), ("mamba", 8)])
def test_memory_runs_in_fp32_and_shubert_keeps_the_callers_autocast(tmp_path, kind, state, K):
    ds = dataset(tmp_path)
    m = model(kind, state=state, n_queries=K).train()
    b = collate([ds[0], ds[1]])
    seen = {}
    def note(key):
        def f(mod, i, o):
            seen.setdefault(key, o.dtype)                                   # first call: the memory units
        return f
    h1 = m.video.streams.layers[0].register_forward_hook(note("shubert"))
    h2 = m.memory.norm.register_forward_hook(note("memory"))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(b)
    out["loss"].backward()
    h1.remove(), h2.remove()
    assert seen == {"shubert": torch.bfloat16, "memory": torch.float32}
    assert torch.isfinite(out["loss"]) and m.memory.pool.q.grad.abs().sum() > 0
    with torch.no_grad():                                                   # same numbers without autocast
        lp32 = m.eval().score(b)["logp"]
    assert torch.isfinite(lp32).all()


def test_hide_streams_zeroes_only_the_current_clip(tmp_path):
    """RQ2-E: hiding the hands sets both hand streams of the current clip to zero; face, body and memory stay."""
    ds = dataset(tmp_path)
    plain = ds[0]
    ds.items[0]["hide_streams"] = ["hands"]
    hidden = ds[0]
    assert hidden["left_hand"].abs().sum() == 0 and hidden["right_hand"].abs().sum() == 0
    assert torch.equal(hidden["face"], plain["face"]) and torch.equal(hidden["body"], plain["body"])
    assert all(torch.equal(u["left_hand"], v["left_hand"]) for e, f in zip(hidden["memory"], plain["memory"])
               for u, v in zip(e["units"], f["units"]))
    ds.items[0]["hide_streams"] = ["face", "body"]
    h2 = ds[0]
    assert h2["face"].abs().sum() == 0 and h2["body"].abs().sum() == 0 and torch.equal(h2["left_hand"], plain["left_hand"])


@pytest.mark.parametrize("kind", ["t5", "qwen"])
@pytest.mark.parametrize("K", [1, 3])
def test_check_memory_use_streams(tmp_path, kind, K):
    """eval/check_memory_use.py on memory read through SHuBERT: entries captured, attention shares, NLL, gradients."""
    from eval.check_memory_use import check
    m = model(kind, n_queries=K)
    own, swap, none = dataset(tmp_path), dataset(tmp_path, swap_memory=True), dataset(tmp_path, memory=False)
    r = check(m, own, swap, none, batch_size=2, grad_batches=1, bf16=False, log=lambda *a, **k: None)
    assert r["entries"] == 3 and 0 < r["content_diversity"] <= 1 and r["content_ratio"] > 0
    assert all(r["attn"][k] > 0 for k in ("persistent", "state", "bank", "video"))
    assert sum(r["attn"].values()) <= 1 + 1e-4
    assert r["nll"]["own"] != r["nll"]["none"]
    assert r["grad"]["memory pool"]["grad"] > 0 and r["grad"]["memory core"]["grad"] > 0
    assert not hasattr(m.memory.__dict__, "frame_entries") and "frame_entries" not in m.memory.__dict__


@pytest.mark.parametrize("kind", ["t5", "qwen"])
def test_k_queries_over_frames(tmp_path, kind):
    """n_queries 3: each entry = 3 attention averages over all frames of its units (one per query), checked by hand;
    the prefix layout repeats each entry's code 3 times; a sample scores the same alone and in a batch."""
    ds = dataset(tmp_path)
    m = model(kind, n_queries=3)
    b = collate([ds[0]])
    with torch.no_grad():
        v, _ = m.memory.frame_entries(b["mem_units"], b["mem_unit_entry"], 2)
        assert v.shape == (2, 3, m.memory.d_model)
        enc = m.video.streams
        layers = [enc(*(u[k].float().unsqueeze(0) for k in ("face", "left_hand", "right_hand", "body")),
                      torch.ones(1, u["face"].shape[0], dtype=torch.bool))[0] for u in b["mem_units"][1:]]
        x = m.video.adapter(m.video.mix(torch.cat(layers, 1).unsqueeze(0)))[0]
        p = m.memory.pool
        for j in range(3):
            a = torch.softmax(p.k(x) @ p.q[j] / x.shape[-1] ** 0.5, 0)
            assert torch.allclose(v[1, j], (a.unsqueeze(-1) * x).sum(0), atol=1e-5)
        from model.translator import STATE
        _, pmask, layout, _ = m.prefix(b)
        codes = layout[0][pmask[0]].tolist()
        bank = [c for c in codes if c >= 0]
        assert bank == [1, 1, 1, 0, 0, 0] and codes.count(STATE) == 1
        both = collate([ds[0], ds[1]])
        one = m.score(collate([ds[0]]))["logp"]
        two = m.score(both)["logp"]
        assert torch.allclose(one, two[:1], atol=1e-4)


TEXTS = {"A__1": "hello", "A__2": "world", "A__3": "we are signing", "B__1": "my name alex"}


@pytest.mark.parametrize("kind", ["t5", "qwen"])
def test_reconstruction_objective(tmp_path, kind):
    """recon (2026-12-18): an entry's K memory tokens alone -> its English; equals scoring by hand; trains the memory;
    only in training; gold text never changes the memory tokens (memory stays video-only); runs under bf16."""
    from model.translator import Translator
    ds = dataset(tmp_path, mem_texts=TEXTS)
    torch.manual_seed(0)
    m = Translator(config(kind, video_mode="streams", recon_weight=1.0, recon_entries=4,
                          memory=dict(state="mamba", n_persistent=2, n_queries=3)),
                   tokenizer(kind), streams_module=FakeStreams()).eval()
    b = collate([ds[0], ds[1]])
    assert b["mem_texts"] == [["we are signing", "hello world"], ["my name alex"]]
    with torch.no_grad():
        r = m.score(b)
        rec = m.recon_nll(b, r["info"])
        vk = r["info"]["entry_tokens"]
        lp_sum, n = 0.0, 0
        for bb, e, t in ((0, 0, "we are signing"), (0, 1, "hello world"), (1, 0, "my name alex")):
            ids, im = m.decoder.labels([t], m.cfg["max_target_tokens"])
            lp, _, _, _ = m.decoder.token_logp((vk[bb, e] + m.type_emb.weight[0]).unsqueeze(0),
                                               torch.ones(1, 3, dtype=torch.bool), ids, im)
            lp_sum, n = lp_sum + float(lp.sum()), n + int(im.sum())
        assert abs(float(rec) + lp_sum / n) < 1e-4
        assert "recon_nll" not in m(b)                                           # eval: no reconstruction
        other = collate([dataset(tmp_path, mem_texts={k: "yes no" for k in TEXTS})[i] for i in (0, 1)])
        assert torch.equal(m.prefix(b)[0], m.prefix(other)[0])                  # text never enters the memory
        assert m.recon_nll(b, dict(r["info"], entry_tokens=None)) is None
    m.train()
    out = m(b)
    assert "recon_nll" in out and torch.isfinite(out["loss"])
    out["recon_nll"].backward()
    assert m.memory.pool.q.grad.abs().sum() > 0                                 # the objective reaches the queries
    m.zero_grad()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(b)
    assert torch.isfinite(out["recon_nll"]) and torch.isfinite(out["loss"])


def test_merge_segments_keeps_order_and_merges_alike_neighbours():
    from model.memory import merge_segments
    a, b, c = torch.full((4,), 1.0), torch.tensor([1.0, -1, 1, -1]), torch.tensor([0.0, 2, 0, 2])
    x = torch.stack([a, a * 1.01, a, b, b, c, c * 0.99, c, c])                 # entry 0: 3 blocks; then entry 1: 2 frames
    x = torch.cat([x, torch.randn(2, 4)])
    seg = torch.tensor([0] * 9 + [1, 1])
    tok, m = merge_segments(x, seg, 3, 3)                                     # third entry: empty
    assert tok.shape == (3, 3, 4) and m.tolist() == [[True] * 3, [True, True, False], [False] * 3]
    assert torch.allclose(tok[0, 0], x[:3].mean(0)) and torch.allclose(tok[0, 1], b) and torch.allclose(tok[0, 2], x[5:9].mean(0))
    assert torch.equal(tok[1, :2], x[9:])                                     # shorter than M: frames unchanged
    full, fm = merge_segments(x, seg, 3, None)                                # None: every frame, in order
    assert torch.equal(full[0], x[:9]) and fm.sum() == 11
    with pytest.raises(ValueError):
        merge_segments(x, seg.flip(0), 3, 3)


@pytest.mark.parametrize("kind", ["t5", "qwen"])
def test_merge_mode_memory_is_the_earlier_frames(tmp_path, kind):
    """entry_mode merge, merge_tokens None: the bank holds the adapter outputs of the earlier units' frames, in time
    order, farthest entry first, with the VIDEO type marker (markers start at zero); layout codes per frame; a sample
    scores the same alone and in a batch; trains (markers get gradient) under bf16; reconstruction works."""
    from model.translator import Translator, VIDEO
    ds = dataset(tmp_path, mem_texts=TEXTS)
    torch.manual_seed(0)
    m = Translator(config(kind, video_mode="streams", recon_weight=1.0,
                          memory=dict(state="none", n_persistent=0, entry_mode="merge", merge_tokens=None)),
                   tokenizer(kind), streams_module=FakeStreams()).eval()
    b = collate([ds[0]])
    with torch.no_grad():
        prefix, pmask, layout, info = m.prefix(b)
        enc = m.video.streams
        frames = []
        for u in b["mem_units"]:                                              # entry 0 = A__3; entry 1 = A__1 + A__2
            y = enc(*(u[k].float().unsqueeze(0) for k in ("face", "left_hand", "right_hand", "body")),
                    torch.ones(1, u["face"].shape[0], dtype=torch.bool))[0]
            frames.append(m.video.adapter(m.video.mix(y.unsqueeze(0)))[0])
        expect = torch.cat([frames[1], frames[2], frames[0]]) + m.type_emb.weight[1]   # farthest entry first
        bank = prefix[0][pmask[0] & (layout[0] >= 0)]
        assert torch.allclose(bank, expect, atol=1e-5)
        codes = layout[0][pmask[0]].tolist()
        assert [c for c in codes if c >= 0] == [1] * (7 + 5) + [0] * 3 and codes.count(VIDEO) == 6
        one = m.score(collate([ds[0]]))["logp"]
        two = m.score(collate([ds[0], ds[1]]))["logp"]
        assert torch.allclose(one, two[:1], atol=1e-4)
        assert m.recon_nll(collate([ds[0], ds[1]]), m.score(collate([ds[0], ds[1]]))["info"]) is not None
    m.train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(collate([ds[0], ds[1]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and m.memory.merge_dist.weight.grad.abs().sum() > 0
    assert m.memory.merge_rel.weight.grad.abs().sum() > 0


def test_merge_mode_with_m_tokens_and_check_memory_use(tmp_path):
    from eval.check_memory_use import check
    torch.manual_seed(0)
    m = model("qwen", entry_mode="merge", merge_tokens=2)
    own, swap, none = dataset(tmp_path), dataset(tmp_path, swap_memory=True), dataset(tmp_path, memory=False)
    with torch.no_grad():
        _, pmask, layout, _ = m.prefix(collate([own[0]]))
    assert [c for c in layout[0][pmask[0]].tolist() if c >= 0] == [1, 1, 0, 0]  # 2 tokens per entry
    r = check(m, own, swap, none, batch_size=2, grad_batches=1, bf16=False, log=lambda *a, **k: None)
    assert r["entries"] == 3 and r["nll"]["own"] != r["nll"]["none"]
    with pytest.raises(ValueError):
        model("t5", entry_mode="merge", content="text")


def test_merge_mode_without_any_frames():
    m = model("t5", entry_mode="merge", merge_tokens=4)
    tok, mask = m.memory.frame_entries([], torch.zeros(0, dtype=torch.long), 3)
    assert tok.shape == (3, 1, m.memory.d_model) and not mask.any()


def test_merge_memory_frames_count_in_the_batch_budget(tmp_path):
    """OOM on the server (2026-12-18): with raw earlier frames the decoder input is memory + clip, so the batch budget
    counts both; merge_tokens M caps each entry at M; pooled memories are not counted (unchanged)."""
    from model.build import memory_tokens
    from model.data import LengthBatches
    ds = dataset(tmp_path)
    raw = dict(model=dict(memory=dict(entry_mode="merge", merge_tokens=None)))
    m2 = dict(model=dict(memory=dict(entry_mode="merge", merge_tokens=2)))
    assert memory_tokens(raw, ds) == [3 + 5 + 7, 4]                       # A__4: A__3 + (A__1, A__2); B__2: B__1
    assert memory_tokens(m2, ds) == [2 + 2, 2]
    assert memory_tokens(dict(model=dict(memory=dict(n_queries=8))), ds) is None
    assert memory_tokens(raw, dataset(tmp_path, memory=False)) is None
    s = LengthBatches(ds, 16, 40, shuffle=False, extra_lens=memory_tokens(raw, ds))
    assert s.lengths == [6 + 15, 8 + 4]


@pytest.mark.parametrize("impl", ["torch", "ssd"])
def test_frame_compressor_tokens_order_padding_and_direction(impl):
    """FrameCompressor (2026-12-19): M tokens per older turn; a target's tokens do not depend on what else is in the
    batch (padding); the scan runs both ways inside a target's history; turns of other targets never mix in."""
    from model.memory import FrameCompressor
    torch.manual_seed(0)
    c = FrameCompressor(16, d=8, M=3, layers=1, impl=impl).eval()
    a = [torch.randn(7, 16), torch.randn(2, 16)]                               # target 0: two turns, oldest first
    b = [torch.randn(11, 16)]
    with torch.no_grad():
        both = c([a, b])
        alone = c([a])
        assert len(both[0]) == 2 and both[0][0].shape == (3, 16) and len(both[1]) == 1
        assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(both[0], alone[0]))
        a2 = [a[0], a[1] + 1.0]                                               # change the NEWER turn of target 0
        out2 = c([a2, b])
        assert not torch.allclose(out2[0][0], both[0][0])                      # backward scan: older turn sees it
        assert torch.allclose(out2[1][0], both[1][0], atol=1e-6)               # other target unchanged
        seq, qpos = c.interleave(torch.randn(7, 8))
        assert seq.shape == (10, 8) and qpos == [2, 6, 9]                     # pieces of 2, 3, 2 frames


@pytest.mark.parametrize("kind,impl,n_pers", [("t5", "torch", 0), ("qwen", "torch", 0), ("t5", "ssd", 2),
                                             ("qwen", "ssd", 2)])
def test_hybrid_memory_recent_raw_older_compressed(tmp_path, kind, impl, n_pers):
    """entry_mode hybrid, raw_turns 1: the nearest turn enters as its frames (video marker), the older turn as M
    compressed tokens (memory marker), farthest first; same scores alone and in a batch; trains under bf16 with
    gradients into the compressor; reconstruction works on the compressed turn."""
    from model.translator import Translator, VIDEO
    ds = dataset(tmp_path, mem_texts=TEXTS)
    torch.manual_seed(0)
    m = Translator(config(kind, video_mode="streams", recon_weight=1.0,
                          memory=dict(state="none", n_persistent=n_pers, entry_mode="hybrid", raw_turns=1,
                                      compress_tokens=2, compressor_dim=8, compressor_impl=impl)),
                   tokenizer(kind), streams_module=FakeStreams()).eval()
    b = collate([ds[0]])
    with torch.no_grad():
        prefix, pmask, layout, info = m.prefix(b)
        codes = layout[0][pmask[0]].tolist()
        assert [c for c in codes if c >= 0] == [1, 1, 0, 0, 0] and codes.count(VIDEO) == 6   # entry 0 = A__3 (3 frames)
        from model.translator import PERSISTENT
        assert codes[:n_pers] == [PERSISTENT] * n_pers and codes.count(PERSISTENT) == n_pers
        u = b["mem_units"][0]                                                   # A__3, the nearest turn
        y = m.video.streams(*(u[k].float().unsqueeze(0) for k in ("face", "left_hand", "right_hand", "body")),
                            torch.ones(1, 3, dtype=torch.bool))[0]
        frames = m.video.adapter(m.video.mix(y.unsqueeze(0)))[0] + m.type_emb.weight[1]
        bank = prefix[0][pmask[0] & (layout[0] >= 0)]
        assert torch.allclose(bank[2:], frames, atol=1e-5)
        assert info["entry_token_mask"][0].tolist() == [[False, False], [True, True]]
        one = m.score(collate([ds[0]]))["logp"]
        two = m.score(collate([ds[0], ds[1]]))["logp"]
        assert torch.allclose(one, two[:1], atol=1e-4)
        both = collate([ds[0], ds[1]])
        assert m.recon_nll(both, m.score(both)["info"]) is not None
    m.train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(collate([ds[0], ds[1]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and m.memory.compressor.q.grad.abs().sum() > 0
    assert m.memory.compressor.bwd[0].out_proj.weight.grad.abs().sum() > 0
    assert m.memory.compressor.fwd[0].A_log.grad.abs().sum() > 0


def test_hybrid_memory_counts_in_the_batch_budget(tmp_path):
    from model.build import memory_tokens
    ds = dataset(tmp_path)
    cfg = dict(model=dict(memory=dict(entry_mode="hybrid", raw_turns=1, compress_tokens=2)))
    assert memory_tokens(cfg, ds) == [3 + 2, 4]                                 # A__4: A__3 raw + 1 older turn x 2
    with pytest.raises(ValueError):
        model("t5", entry_mode="hybrid", content="video+text")


def test_ssd_chunked_scan_equals_the_step_by_step_recurrence():
    """model/ssd.py (2026-12-19): the chunked Mamba-2 scan is exact (lengths not a multiple of the chunk, several
    chunks), and a Mamba2Block is causal (later input cannot change earlier output) with finite gradients."""
    from model.ssd import Mamba2Block, ssd_scan, ssd_scan_ref
    torch.manual_seed(0)
    b, l, h, p, n = 2, 11, 3, 4, 5
    x, B, C = torch.randn(b, l, h, p), torch.randn(b, l, h, n), torch.randn(b, l, h, n)
    a = -torch.rand(b, l, h)
    for chunk in (4, 16):
        assert torch.allclose(ssd_scan(x, a, B, C, chunk), ssd_scan_ref(x, a, B, C), atol=1e-4)
    blk = Mamba2Block(8, d_state=4, headdim=4, chunk=4)
    u = torch.randn(2, 13, 8, requires_grad=True)
    y = blk(u)
    assert torch.allclose(y, blk(u, ref=True), atol=1e-4)
    u2 = u.detach().clone()
    u2[:, 9:] += 1.0
    assert torch.allclose(blk(u2)[:, :9], y[:, :9].detach(), atol=1e-5)
    y.sum().backward()
    assert torch.isfinite(u.grad).all() and torch.isfinite(blk.A_log.grad).all()


@pytest.mark.parametrize("kind,impl", [("t5", "torch"), ("qwen", "ssd")])
def test_bimba_compressor_reads_shubert_frames_and_shares_the_adapter(tmp_path, kind, impl):
    """compressor_input 'encoder' (user 2026-12-20, as BIMBA): Mamba runs on the SHuBERT layer-mix frames (768) of the
    older turn, with no projection layers; its kept query outputs go through the SAME adapter as raw frames."""
    from model.memory import FrameCompressor
    ds = dataset(tmp_path)
    torch.manual_seed(0)
    m = Translator(config(kind, video_mode="streams",
                          memory=dict(state="none", n_persistent=0, entry_mode="hybrid", raw_turns=1, compress_tokens=2,
                                      compressor_input="encoder", compressor_dim=768, compressor_impl=impl)),
                   tokenizer(kind), streams_module=FakeStreams()).eval()
    c = m.memory.compressor
    assert isinstance(c.inp, nn.Identity) and isinstance(c.out, nn.Identity) and isinstance(c.final, nn.Identity)
    assert c.q is None                                                         # BIMBA: queries = average pooling only
    assert not [n for n, _ in c.named_parameters() if n == "q"]
    with pytest.raises(ValueError):
        FrameCompressor(768, 256, bimba=True)                                 # BIMBA: no narrowing
    b = collate([ds[0]])                                                       # A__4: A__3 raw, 1 older turn
    with torch.no_grad():
        prefix, pmask, layout, info = m.prefix(b)
        assert b["mem_unit_entry"].tolist()[1:] == [1, 1]                      # the older turn = units 1 and 2
        ys = [m.video.streams(*(u[k].float().unsqueeze(0) for k in ("face", "left_hand", "right_hand", "body")),
                              torch.ones(1, u["face"].shape[0], dtype=torch.bool))[0] for u in b["mem_units"][1:]]
        frames768 = m.video.mix(torch.cat(ys, 1).unsqueeze(0))[0]              # (5 + 7, 768) SHuBERT layer mix
        expect = m.video.adapter(c([[frames768]])[0][0])                       # (2, d): adapter(Mamba(SHuBERT frames))
        bank = prefix[0][pmask[0] & (layout[0] >= 0)]                          # [older: 2 tokens][raw: frames]
        diff = bank[:2] - expect                       # = the translator's type embedding (markers start at zero)
        assert torch.allclose(diff[0], diff[1], atol=1e-4)
        assert min(float((diff[0] - w).abs().max()) for w in m.type_emb.weight) < 1e-4
    m.train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(collate([ds[0], ds[1]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and c.fwd[0].out_proj.weight.grad.abs().sum() > 0
    assert c.fwd[0].A_log.grad.abs().sum() > 0 and c.bwd[0].out_proj.weight.grad.abs().sum() > 0
    assert m.video.adapter.net[1].weight.grad.abs().sum() > 0


def test_bimba_queries_start_as_average_pooling_of_each_piece():
    """BIMBA (user 2026-12-20): query i = the average of piece i of the turn, nothing learned added."""
    from model.memory import FrameCompressor
    c = FrameCompressor(8, 8, M=2, bimba=True)
    x = torch.arange(10, dtype=torch.float).unsqueeze(1).repeat(1, 8)          # frames 0..9, 2 pieces of 5
    seq, qpos = c.interleave(x)
    assert qpos == [5, 11] and torch.allclose(seq[5], x[:5].mean(0)) and torch.allclose(seq[11], x[5:].mean(0))


def test_memory_only_trains_just_the_bimba_memory_in_bf16(tmp_path):
    """Step A (user 2026-12-21): train_only_memory with the BIMBA hybrid memory: under bf16 only memory.* gets gradients
    (compressor both directions, persistent tokens, markers); SHuBERT, adapter, layer mix and the decoder stay frozen,
    but the gradient still flows THROUGH the frozen adapter into the compressor."""
    ds = dataset(tmp_path)
    torch.manual_seed(0)
    m = Translator(config("qwen", video_mode="streams", train_only_memory=True,
                          memory=dict(state="none", n_persistent=2, entry_mode="hybrid", raw_turns=1, compress_tokens=2,
                                      compressor_input="encoder", compressor_dim=768, compressor_impl="ssd")),
                   tokenizer("qwen"), streams_module=FakeStreams()).train()
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith("memory.") for n in trainable)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(collate([ds[0], ds[1]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    c = m.memory.compressor
    assert c.fwd[0].out_proj.weight.grad.abs().sum() > 0 and c.bwd[0].out_proj.weight.grad.abs().sum() > 0
    assert m.memory.persistent.grad.abs().sum() > 0
    assert all(p.grad is None for n, p in m.named_parameters() if not n.startswith("memory."))
    assert m.video.adapter.net[1].weight.grad is None                       # frozen, yet passes the gradient on
