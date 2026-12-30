"""Build datasets / loaders / the model from an experiment config (shared by train.py and eval/)."""
import functools

import torch

from model.data import DyadDataset, LengthBatches, collate, read_texts
from model.translator import DEFAULTS as MODEL_DEFAULTS
from model.translator import Translator, build_tokenizer

# max_seconds None = no clip is skipped for length (user 2026-12-15); the dyadic configs set their own 60 s.
# Batching (user 2026-12-15, option b): fairseq-style token budget per batch, counting max(video frames, target
# tokens) per clip, plus at most batch_size clips (the SHuBERT paper's 16 per update). Qwen (fix 2026-12-21): the sum of
# memory + video + target tokens + fixed tokens, since Qwen reads them as one sequence (max undercounted by up to ~11%).
DATA_DEFAULTS = dict(train=None, valid=None, test=None, features=None, memory_dir=None, mode="features",
                     max_seconds=None, valid_max_seconds=None, max_history=None, mem_texts=None,
                     mem_texts_column=None, mem_texts_gold_share=0.0, recon_texts=None, memory_from="all", time_pieces=None, hide_history=False, batch_size=16, max_tokens=None, batch_mem_frames=None, num_workers=4)


def data_cfg(cfg, saved_run=False):
    """saved_run: the config.yaml of a run trained before 2026-12-15 may still say batch_frames; it is read as
    max_tokens (same budget). New experiment configs must use max_tokens."""
    d = {**DATA_DEFAULTS, **cfg.get("data", {})}
    if "batch_frames" in d:
        if not saved_run:
            raise ValueError("data.batch_frames was replaced by data.max_tokens (counts max(frames, target tokens))")
        if d.get("max_tokens") is None:
            d["max_tokens"] = d["batch_frames"]
            print(f"note: this run's config says batch_frames {d['batch_frames']}; used as max_tokens", flush=True)
        d.pop("batch_frames")
    return d


@functools.lru_cache(maxsize=4)
def _tokenizer(name, tok_path):
    return build_tokenizer(dict(decoder_name=name, tokenizer=tok_path))


def target_lengths(cfg, texts):
    """Target tokens per text, as the decoder sees them in training (with its end token, cut at max_target_tokens):
    T5 word pieces + </s>; ByT5 UTF-8 bytes + </s>; Qwen word pieces + end of text."""
    m = {**MODEL_DEFAULTS, **cfg.get("model", {})}
    cap = m["max_target_tokens"]
    tok = _tokenizer(m["decoder_name"], m.get("tokenizer"))
    if len(texts) > 20000:
        print(f"counting target tokens of {len(texts)} clips for batching ...", flush=True)
    if not tok.is_fast:                                       # ByT5: one token per byte
        return [min(len(t.encode("utf-8")) + 1, cap) for t in texts]
    if m["decoder"] == "qwen":
        ids = tok([t + tok.eos_token for t in texts], add_special_tokens=False)["input_ids"]
    else:
        ids = tok(list(texts))["input_ids"]
    return [min(len(i), cap) for i in ids]


def uses_memory(cfg):
    return cfg.get("model", {}).get("memory") is not None


def make_dataset(cfg, list_path, max_seconds=None, train=False, **kw):
    """train: the TRAINING dataset (only there can a memory entry carry its gold English: data.mem_texts_gold_share,
    gold text from data.units); every other dataset gets predicted memory text only."""
    d = data_cfg(cfg, saved_run=True)
    mem_texts = read_texts(d["mem_texts"], d["mem_texts_column"]) if d["mem_texts"] else None
    if train and d["mem_texts_gold_share"]:
        kw.setdefault("gold_texts", read_texts(d["units"], "text"))
        kw.setdefault("gold_share", d["mem_texts_gold_share"])
    if d["recon_texts"]:          # gold English of earlier units as a TRAINING TARGET only (model.recon_weight > 0);
        if mem_texts is not None:  # with memory content "video" it never enters the memory, so test stays video-only
            raise ValueError("set mem_texts or recon_texts, not both")
        mem_texts = read_texts(d["recon_texts"], "text")
    opts = dict(mode=d["mode"], max_seconds=max_seconds, max_history=d["max_history"], memory=uses_memory(cfg),
                mem_texts=mem_texts, memory_from=d["memory_from"],
                time_pieces=d["time_pieces"], hide_history=d["hide_history"])
    opts.update(kw)                                        # e.g. memory=False, swap_memory=True, items=[...]
    return DyadDataset(list_path, d["features"], d["memory_dir"], **opts)


def memory_tokens(cfg, ds):
    """Memory tokens per item that the decoder reads, for batching (2026-12-18): with memory entry_mode "merge" an
    earlier turn adds its frames (merge_tokens None) or up to merge_tokens tokens to the decoder input, so they count
    towards the batch budget like the clip's own frames. None for other memories (a few tokens per turn: not counted,
    as before)."""
    mem = (cfg.get("model") or {}).get("memory") or {}
    mode = mem.get("entry_mode")
    if mode not in ("merge", "hybrid", "retrieve", "slots") or not getattr(ds, "memory", False) or not hasattr(ds, "history"):
        return None
    M = mem.get("merge_tokens")
    out = []
    for i in range(len(ds)):
        n = 0
        if mode == "retrieve":       # the picks are made during training: count the raw nearest turns + the LARGEST
            fs = (ds.piece_sizes(i) if getattr(ds, "time_pieces", None) else   # ablation 4.4: pieces, not turns
                  [sum(int(ds.index[u]["frames"]) for u in h["units"] if u in ds.index) for h in ds.history(i)])
            R = mem.get("raw_turns", 2)                              # k older turns (the most a batch can need)
            n = sum(fs[:R]) + sum(sorted(fs[R:], reverse=True)[:mem.get("retrieve_k", 2)])
            if mem.get("entry_frames", True) is False:                 # text-only memory: no frames, words only
                n = 0
            if mem.get("entry_text"):    # video-text memory: label + English words per kept turn (at most their cap)
                kept = min(len(fs), R + mem.get("retrieve_k", 2))
                n += kept * (mem.get("entry_text_max_tokens", 128) + 16) + 8  # + 'Now:' / 'English:' around the clip
            out.append(n)
            continue
        if mode == "slots":          # nearest raw_turns turns: their frames; older turns: slot_tokens per unit
            R, k = mem.get("raw_turns", 2), mem.get("slot_tokens", 8)
            for j, h in enumerate(ds.history(i)):
                us = [u for u in h["units"] if u in ds.index]
                n += sum(int(ds.index[u]["frames"]) for u in us) if j < R else k * len(us)
            out.append(n)
            continue
        for j, h in enumerate(ds.history(i)):                          # nearest first
            f = sum(int(ds.index[u]["frames"]) for u in h["units"] if u in ds.index)
            if mode == "hybrid":                                       # recent turns raw, older ones compressed
                n += f if j < mem.get("raw_turns", 2) else (mem.get("compress_tokens", 8) if f else 0)
            else:
                n += f if M is None else min(f, M)
        out.append(n)
    return out


def make_loader(cfg, ds, shuffle, seed=0, batch_size=None, max_tokens=None):
    """batch_size / max_tokens override the config (evaluation uses a smaller budget for beam search)."""
    d = data_cfg(cfg, saved_run=True)
    items = ds.items if hasattr(ds, "items") else [ds.dataset.items[i] for i in ds.indices]   # Subset too
    tgt = target_lengths(cfg, [r["text"] for r in items]) if len(ds) else []
    m = {**MODEL_DEFAULTS, **cfg.get("model", {})}
    qwen = m["decoder"] == "qwen"                # Qwen reads memory + video + target in one sequence (2026-12-21)
    fixed = 0
    if qwen:                                     # start vector + persistent tokens + the state token (if any)
        mem = m.get("memory")
        fixed = 1 if mem is None else 1 + mem.get("n_persistent", 4) + (mem.get("state", "mamba") != "none")
    sampler = LengthBatches(ds, batch_size or d["batch_size"], max_tokens or d["max_tokens"], shuffle=shuffle,
                            seed=seed, batch_mem_frames=d["batch_mem_frames"], tgt_lens=tgt,
                            extra_lens=memory_tokens(cfg, ds), one_sequence=qwen, fixed_tokens=fixed)
    return torch.utils.data.DataLoader(ds, batch_sampler=sampler, collate_fn=collate, num_workers=d["num_workers"],
                                       persistent_workers=d["num_workers"] > 0)


def make_model(cfg, tokenizer=None):
    return Translator(dict(cfg.get("model", {})), tokenizer)
