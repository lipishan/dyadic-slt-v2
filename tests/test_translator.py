import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from helpers_model import config, fake_batch, take, tokenizer  # noqa: E402
from model.translator import PERSISTENT, STATE, VIDEO, Translator  # noqa: E402

MEM = dict(state="mamba", n_persistent=2)


def make(kind, memory=MEM, **kw):
    torch.manual_seed(0)
    return Translator(config(kind, memory=memory, **kw), tokenizer(kind)).eval()


@pytest.mark.parametrize("kind", ["t5", "qwen"])
@pytest.mark.parametrize("memory", [None, MEM, dict(state="titans", n_persistent=0), dict(state="none")])
def test_a_sample_scores_the_same_alone_and_in_a_padded_batch(kind, memory):
    m = make(kind, memory)
    b = fake_batch()
    with torch.no_grad():
        both = m.score(b)
        for i in range(2):
            alone = m.score(take(b, i))
            assert torch.allclose(both["logp"][i], alone["logp"][0], atol=1e-3), (kind, memory, i)


@pytest.mark.parametrize("kind", ["t5", "qwen"])
def test_training_step_reaches_video_memory_and_decoder(kind):
    m = make(kind).train()
    out = m(fake_batch())
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert m.video.mix.w.grad.abs().sum() > 0
    assert m.memory.persistent.grad.abs().sum() > 0 and m.type_emb.weight.grad.abs().sum() > 0
    trained = [n for n, p in m.decoder.named_parameters() if p.grad is not None]
    if kind == "qwen":                                         # base frozen, LoRA + start vector trained
        assert trained and all("lora" in n or n == "start" for n in trained)
        assert m.decoder.start.grad.abs().sum() > 0
    else:
        assert any("encoder" in n for n in trained)


@pytest.mark.parametrize("kind", ["t5", "qwen"])
def test_prefix_layout_and_attention(kind):
    m = make(kind)
    b = fake_batch()
    with torch.no_grad():
        prefix, pmask, layout, _ = m.prefix(b)
        r = m.score(b, attentions=True)
    # sample 0: [persistent x2][state][bank 2,1,0][video x7]; sample 1: [p x2][state][bank 0][video x4]
    real0 = layout[0][pmask[0]].tolist()
    assert real0 == [PERSISTENT] * 2 + [STATE, 2, 1, 0] + [VIDEO] * 7
    assert layout[1][pmask[1]].tolist() == [PERSISTENT] * 2 + [STATE, 0] + [VIDEO] * 4
    assert r["attn"].shape[:2] == r["ids"].shape and r["attn"].shape[2] == prefix.shape[1]
    assert r["attn"][1][:, ~pmask[1]].abs().sum() < 1e-6       # no attention to padding


@pytest.mark.parametrize("kind", ["t5", "qwen"])
def test_translate_and_text_memory(kind):
    m = make(kind, dict(state="gru", content="video+text"))
    out = m.translate(fake_batch())
    assert len(out) == 2 and all(isinstance(s, str) for s in out)
    m2 = make(kind, dict(state="mts", content="text", n_persistent=0))
    assert torch.isfinite(m2(fake_batch())["loss"])


def test_save_and_load_only_trained_parts(tmp_path):
    m = make("qwen")
    m.save(tmp_path / "ck")
    saved = torch.load(tmp_path / "ck" / "model.pt", weights_only=False)["state"]
    assert not any("embed_tokens" in k for k in saved)                 # frozen Qwen weights not saved
    m2 = make("qwen")
    for p in m2.parameters():
        if p.requires_grad:
            torch.nn.init.normal_(p)
    loaded, skipped = m2.load(tmp_path / "ck")
    assert loaded and not skipped
    b = fake_batch()
    with torch.no_grad():
        assert torch.allclose(m.score(b)["logp"], m2.score(b)["logp"], atol=1e-4)


def test_video_stride_option():
    m = make("t5", None, video_stride=2)
    prefix, pmask, _, _ = m.prefix(fake_batch())
    assert pmask.sum(1).tolist() == [4, 2]


def test_tiny_t5_learns_a_sentence_from_the_video():
    """Overfit check: two clips, two sentences; after training the right sentence comes out for each clip."""
    torch.manual_seed(0)
    m = Translator(config("t5", memory=None, beams=1, max_new_tokens=8), tokenizer("t5"))
    b = fake_batch(texts=["hello world", "thank you alex"])
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    m.train()
    for _ in range(150):
        opt.zero_grad()
        m(b)["loss"].backward()
        opt.step()
    m.eval()
    assert m.translate(b) == ["hello world", "thank you alex"]


@pytest.mark.parametrize("kind", ["t5", "qwen"])
def test_text_memory_with_all_texts_empty(kind):
    m = make(kind, dict(state="gru", content="video+text"))
    b = fake_batch()
    b["mem_texts"] = [["", "", ""], [""]]
    assert torch.isfinite(m(b)["loss"])


REPO = os.environ.get("SHUBERT_REPO", os.path.join(os.path.dirname(__file__), "..", "third_party", "SHuBERT"))


@pytest.mark.skipif(not os.path.isdir(os.path.join(REPO, "fairseq")), reason="SHuBERT code not in third_party/")
@pytest.mark.parametrize("freeze", [False, True])
def test_stage1_streams_mode_trains_shubert_unless_frozen(freeze):
    torch.manual_seed(0)
    m = Translator(config("t5", memory=None, video_mode="streams", shubert_repo=REPO, shubert_ckpt=None,
                          freeze_shubert=freeze), tokenizer("t5")).train()
    T = (9, 6)
    mask = torch.zeros(2, 9, dtype=torch.bool)
    for b, t in enumerate(T):
        mask[b, :t] = True
    batch = dict(texts=["hello world", "thank you"], target_mask=mask, face=torch.randn(2, 9, 384),
                 left_hand=torch.randn(2, 9, 384), right_hand=torch.randn(2, 9, 384), body=torch.randn(2, 9, 14))
    m(batch)["loss"].backward()
    g = [p.grad for p in m.video.streams.parameters()]
    if freeze:
        assert all(x is None for x in g) and not any(p.requires_grad for p in m.video.streams.parameters())
    else:
        assert any(x is not None and x.abs().sum() > 0 for x in g)
    assert m.video.mix.w.grad.abs().sum() > 0


def test_byt5_decoder_scores_translates_and_maps_bytes_to_characters():
    from transformers import ByT5Tokenizer
    from eval.evaluate import token_offsets
    tok = ByT5Tokenizer()
    cfg = config("t5", memory=dict(state="gru", n_persistent=0), no_repeat_ngram=0)
    cfg["decoder_random_init"] = dict(cfg["decoder_random_init"], vocab_size=384)
    torch.manual_seed(0)
    m = Translator(cfg, tok).eval()
    b = fake_batch(texts=["héllo wörld", "hi"])
    with torch.no_grad():
        r = m.score(b)
        both = r["logp"]
        alone = m.score(take(b, 1))["logp"]
    assert torch.allclose(both[1], alone[0], atol=1e-3) and r["ntok"].tolist() == [14, 3]   # 13 bytes + eos, 2 + eos
    assert len(m.translate(b)) == 2
    ids, offs = token_offsets(m.decoder, "héllo", 64)
    assert len(ids) == 7 and offs[:3] == [[0, 1], [1, 2], [1, 2]] and offs[-1] == [5, 5]   # é = 2 bytes; eos empty


def test_hugging_face_loss_equals_ours_and_checkpointing_changes_nothing():
    torch.manual_seed(0)
    m = make("t5", None).train()
    for mod in m.modules():                           # all dropout off, incl. T5 attention's (a plain float)
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
        if isinstance(getattr(mod, "dropout", None), float):
            mod.dropout = 0.0
    b = fake_batch()
    o = m(b)
    assert o["hf_nll"] is not None and torch.allclose(o["hf_nll"], o["nll"], atol=1e-4)
    o["loss"].backward()
    g1 = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    m.zero_grad()
    m.decoder.model.gradient_checkpointing_enable()
    m.decoder.model.config.use_cache = False
    o2 = m(b)
    o2["loss"].backward()
    assert torch.allclose(o["loss"], o2["loss"], atol=1e-5)
    assert all(torch.allclose(g1[n], p.grad, atol=1e-4) for n, p in m.named_parameters() if n in g1)
    q = make("qwen", None)(fake_batch())
    assert q["hf_nll"] is None


def test_encoder_fp32_option_gives_the_same_scores_and_translates():
    """encoder_fp32 (ByT5 fix, 2026-12-15): same numbers in fp32 (CPU); the encoder runs outside autocast."""
    a, b = make("t5", None), make("t5", None, encoder_fp32=True)
    assert not a.decoder.encoder_fp32 and b.decoder.encoder_fp32
    batch = fake_batch()
    with torch.no_grad():
        sa, sb = a.score(batch), b.score(batch)
    assert torch.allclose(sa["logp"], sb["logp"], atol=1e-5) and torch.allclose(sa["hf_loss"], sb["hf_loss"], atol=1e-5)
    assert a.translate(batch, beams=2, max_new=4) == b.translate(batch, beams=2, max_new=4)
    seen = []
    h = b.decoder.model.encoder.register_forward_hook(lambda mod, i, o: seen.append(o[0].dtype))
    with torch.autocast("cpu", dtype=torch.bfloat16), torch.no_grad():
        b.score(batch)
    h.remove()
    assert seen == [torch.float32]                              # encoder kept in fp32 under bf16 autocast



def test_qwen_scores_only_the_text_positions_with_the_same_numbers():
    """logits_to_keep (2026-12-15): the log-probabilities equal those from the full logits over all positions."""
    m = make("qwen", None)
    m.eval()
    batch = fake_batch()
    with torch.no_grad():
        prefix, pmask, _, _ = m.prefix(batch)
        ids, idmask = m.decoder.labels(batch["texts"], 16)
        lp, _, lp_mean, _ = m.decoder.token_logp(prefix, pmask, ids, idmask)
        x, mask, pos = m.decoder._inputs(prefix, pmask, ids, idmask)
        full = m.decoder.model(inputs_embeds=x, attention_mask=mask.long(), position_ids=pos).logits
        P = prefix.shape[1]
        ref = torch.log_softmax(full[:, P:P + ids.shape[1]].float(), -1)
    assert torch.allclose(lp, ref.gather(-1, ids.unsqueeze(-1)).squeeze(-1) * idmask, atol=1e-5)
    assert torch.allclose(lp_mean, ref.mean(-1) * idmask, atol=1e-5)


@pytest.mark.parametrize("bf16", [False, True])
def test_qwen_gradient_checkpointing_changes_nothing(bf16):
    """gradient_checkpointing: true (the config path used in training, 2026-12-21): same loss and gradients as without
    it, in fp32 and under bf16 autocast; only memory and time change."""
    out = []
    for ckpt in (False, True):
        m = make("qwen", gradient_checkpointing=ckpt).train()
        for mod in m.modules():                                   # LoRA dropout off, so both runs see the same numbers
            if isinstance(mod, torch.nn.Dropout):
                mod.p = 0.0
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            o = m(fake_batch())
        o["loss"].backward()
        out.append((o["loss"].detach().float(), {n: p.grad.float().clone() for n, p in m.named_parameters()
                                                 if p.grad is not None}))
    (l1, g1), (l2, g2) = out
    assert m.decoder.model.base_model.model.is_gradient_checkpointing
    assert torch.allclose(l1, l2, atol=1e-5) and set(g1) == set(g2)
    assert any("lora" in n for n in g2) and any(n.startswith("video.") for n in g2) and any("memory." in n for n in g2)
    assert all(torch.allclose(g1[n], g2[n], atol=1e-4, rtol=1e-3) for n in g1)


def test_qwen_long_batches_are_translated_one_clip_at_a_time_with_the_same_result():
    """2026-12-23 (valid run out of GPU memory in beam search): over gen_split_len positions each clip is generated
    alone, without padding or mask; the translations equal the batched ones."""
    m = make("qwen")
    m.eval()
    b = fake_batch()
    with torch.no_grad():
        prefix, pmask, _, _ = m.prefix(b)
        dec = m.decoder
        calls = []
        real = dec.model.generate
        dec.model.generate = lambda **kw: (calls.append(kw["inputs_embeds"].shape), real(**kw))[1]
        try:
            together = dec.generate(prefix, pmask, 2, 6, 0)
            dec.gen_split_len = 0
            alone = dec.generate(prefix, pmask, 2, 6, 0)
        finally:
            dec.model.generate = real
            dec.gen_split_len = type(dec).gen_split_len
    assert len(calls) == 3 and calls[0][0] == 2 and calls[1][0] == calls[2][0] == 1
    assert calls[1][1] == int(pmask[0].sum()) + 1 and calls[2][1] == int(pmask[1].sum()) + 1   # real positions + start
    assert alone == together


@pytest.mark.parametrize("bf16", [False, True])
def test_qwen_attention_cut_per_layer_equals_the_full_weights(bf16):
    """2026-12-26: attention is cut to the target rows / prefix columns inside each layer (the test run ran out of GPU
    memory keeping all layers' full weights). Same numbers as the old way: all layers' weights, mean over layers and
    heads, then cut; also inside a padded batch."""
    m = make("qwen", MEM)
    batch = fake_batch()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        r = m.score(batch, attentions=True)
        prefix, pmask, _, _ = m.prefix(batch)
        ids, idmask = m.decoder.labels(batch["texts"], m.cfg["max_target_tokens"])
        x, mask, pos = m.decoder._inputs(prefix, pmask, ids, idmask)
        cfg = m.decoder.model.config
        old, cfg._attn_implementation = cfg._attn_implementation, "eager"
        try:
            out = m.decoder.model(inputs_embeds=x, attention_mask=mask.long(), position_ids=pos, output_attentions=True)
        finally:
            cfg._attn_implementation = old
    P, L = prefix.shape[1], ids.shape[1]
    ref = torch.stack([t.float().mean(1) for t in out.attentions]).mean(0)[:, P:P + L, :P]
    assert r["attn"].shape == ref.shape
    assert torch.allclose(r["attn"], ref, atol=1e-5)
    assert not any(h for mod in m.decoder.model.modules() for h in mod._forward_hooks.values())   # hooks removed


def test_qwen_attention_pass_keeps_no_full_weights():
    """2026-12-26 (second OOM on the test run): what each layer hands on must be a small copy, not a view of the full
    (B, heads, S, S) weights; a view keeps every layer's full weights alive until the forward pass ends."""
    m = make("qwen", MEM)
    batch = fake_batch()
    seen = {}
    real = m.decoder.model.forward

    def spy(*a, **kw):
        out = real(*a, **kw)
        seen["att"] = out.attentions
        return out
    m.decoder.model.forward = spy
    try:
        with torch.no_grad():
            r = m.score(batch, attentions=True)
    finally:
        del m.decoder.model.forward
    assert r["attn"] is not None and seen["att"]
    for t in seen["att"]:
        assert t.untyped_storage().nbytes() <= t.numel() * t.element_size()     # owns only its own 1 x 1 piece
