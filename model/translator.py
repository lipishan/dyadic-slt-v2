"""ECHO translator: [persistent][memory][current video] prefix -> English, with a T5 or a Qwen3 decoder.

Prefix (decisions 2026-12-11): memory tokens from model/memory.py, then the current clip's frames (SHuBERT layer mix +
adapter, shared with the memory), each part marked by a learned type embedding (memory / video).
  T5    (encoder-decoder): the prefix is the T5 encoder input (inputs_embeds); the decoder writes the English.
  Qwen3 (decoder-only, Base checkpoint): [prefix][learned start vector] English <eos>, LoRA on the attention layers;
        the prefix is left-padded so batched generation works.

Main calls
  forward(batch)          -> loss (mean over target tokens) + per-sample logp / ntok
  score(batch)            -> per-sample logp, ntok, per-token logp and token ids (NLL, CXMI, P-CXMI)
  translate(batch)        -> list of strings (beam search)
  attention(batch)        -> per-sample attention from each target token to each prefix position, with the layout of
                             the prefix (which positions are persistent / state / bank entry j / video)
Memory settings (cfg["memory"] = None for the no-memory baseline) are in model/memory.py.
"""
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.encoder import VideoEncoder, load_shubert
from model.memory import Memory

# prefix layout codes (per position): >= 0 bank entry index (nearest = 0); negative codes below
PERSISTENT, STATE, VIDEO, PAD = -1, -2, -3, -9
WORDS = -4          # label words around the current clip ('Now:' ... 'English:'), video-text memory


def build_tokenizer(cfg):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"] or cfg["decoder_name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


class T5Decoder(nn.Module):
    kind = "t5"

    def __init__(self, cfg, tokenizer):
        super().__init__()
        from transformers import AutoConfig, T5ForConditionalGeneration
        if cfg.get("decoder_random_init"):                       # tests / sanity runs: no download
            m = T5ForConditionalGeneration(AutoConfig.for_model("t5", **cfg["decoder_random_init"]))
        else:
            m = T5ForConditionalGeneration.from_pretrained(cfg["decoder_name"])
        if cfg.get("gradient_checkpointing"):                    # recompute activations in backward (ByT5)
            m.gradient_checkpointing_enable()
            m.config.use_cache = False
        if cfg.get("lora_r"):
            from peft import LoraConfig, TaskType, get_peft_model
            m = get_peft_model(m, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=cfg["lora_r"],
                                             lora_alpha=2 * cfg["lora_r"], lora_dropout=0.05,
                                             target_modules=["q", "k", "v", "o"]))
        self.model, self.tok = m, tokenizer
        self.d_model = (m.config.d_model)
        # ByT5's encoder reaches values of ~1e5 inside; bf16 (about 3 digits) then rounds away the differences
        # between clips (check 2026-12-15, eval/check_video_use.py). This keeps the encoder in fp32.
        self.encoder_fp32 = bool(cfg.get("encoder_fp32"))

    def embed(self):
        return self.model.get_input_embeddings()

    def labels(self, texts, max_len):
        t = self.tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        return t.input_ids, t.attention_mask.bool()

    def encode(self, prefix, pmask):
        """T5 encoder output (B, S, d); in fp32 when encoder_fp32 (autocast switched off inside)."""
        if not self.encoder_fp32:
            return self.model.encoder(inputs_embeds=prefix, attention_mask=pmask.long()).last_hidden_state
        with torch.autocast(prefix.device.type, enabled=False):
            return self.model.encoder(inputs_embeds=prefix.float(), attention_mask=pmask.long()).last_hidden_state

    def token_logp(self, prefix, pmask, ids, idmask, attentions=False):
        labels = ids.masked_fill(~idmask, -100)
        if self.encoder_fp32:
            out = self.model(encoder_outputs=(self.encode(prefix, pmask),), attention_mask=pmask.long(),
                             labels=labels, output_attentions=attentions)
        else:
            out = self.model(inputs_embeds=prefix, attention_mask=pmask.long(), labels=labels,
                             output_attentions=attentions)
        logp = torch.log_softmax(out.logits.float(), -1)
        lp = logp.gather(-1, ids.unsqueeze(-1)).squeeze(-1) * idmask
        lp_mean = logp.mean(-1) * idmask                         # for label smoothing
        att = None
        if attentions:                                           # cross-attention: (B, tgt, src), mean over layers/heads
            att = torch.stack([a.float().mean(1) for a in out.cross_attentions]).mean(0)
        return lp, att, lp_mean, out.loss                        # out.loss: Hugging Face's own loss (kept, user)

    @torch.no_grad()
    def generate(self, prefix, pmask, beams, max_new, no_repeat):
        if self.encoder_fp32:
            from transformers.modeling_outputs import BaseModelOutput
            src = dict(encoder_outputs=BaseModelOutput(last_hidden_state=self.encode(prefix, pmask)))
        else:
            src = dict(inputs_embeds=prefix)
        out = self.model.generate(**src, attention_mask=pmask.long(), num_beams=beams,
                                  max_new_tokens=max_new, no_repeat_ngram_size=no_repeat or 0)
        return self.tok.batch_decode(out, skip_special_tokens=True)


class QwenDecoder(nn.Module):
    kind = "qwen"

    def __init__(self, cfg, tokenizer):
        super().__init__()
        from transformers import AutoConfig, AutoModelForCausalLM
        dtype = getattr(torch, cfg.get("decoder_dtype", "bfloat16"))
        if cfg.get("decoder_random_init"):
            m = AutoModelForCausalLM.from_config(AutoConfig.for_model("qwen3", **cfg["decoder_random_init"]),
                                                 torch_dtype=dtype)
        else:
            m = AutoModelForCausalLM.from_pretrained(cfg["decoder_name"], torch_dtype=dtype,
                                                     attn_implementation=cfg.get("attn_impl", "sdpa"))
        if cfg.get("gradient_checkpointing"):
            m.gradient_checkpointing_enable()
            m.enable_input_require_grads()
        for p in m.parameters():
            p.requires_grad_(False)
        if cfg.get("lora_r", 16):
            from peft import LoraConfig, TaskType, get_peft_model
            m = get_peft_model(m, LoraConfig(task_type=TaskType.CAUSAL_LM, r=cfg.get("lora_r", 16),
                                             lora_alpha=2 * cfg.get("lora_r", 16), lora_dropout=0.05,
                                             target_modules=cfg.get("lora_targets",
                                                                    ["q_proj", "k_proj", "v_proj", "o_proj"])))
        self.model, self.tok = m, tokenizer
        self.d_model = m.config.hidden_size
        self.start = nn.Parameter(torch.randn(self.d_model) * 0.02)   # Qwen Base has no BOS: learned start vector

    def embed(self):
        return self.model.get_input_embeddings()

    def labels(self, texts, max_len):
        t = self.tok([s + self.tok.eos_token for s in texts], padding=True, truncation=True, max_length=max_len,
                     add_special_tokens=False, return_tensors="pt")
        return t.input_ids, t.attention_mask.bool()

    def _inputs(self, prefix, pmask, ids=None, idmask=None):
        dt = self.embed().weight.dtype
        B = prefix.shape[0]
        x = [prefix.to(dt), self.start.to(dt).view(1, 1, -1).expand(B, 1, -1)]
        m = [pmask, torch.ones(B, 1, dtype=torch.bool, device=prefix.device)]
        if ids is not None:
            x.append(self.embed()(ids))
            m.append(idmask)
        mask = torch.cat(m, 1)
        pos = (mask.long().cumsum(1) - 1).clamp(min=0)
        return torch.cat(x, 1), mask, pos

    def token_logp(self, prefix, pmask, ids, idmask, attentions=False):
        x, mask, pos = self._inputs(prefix, pmask, ids, idmask)
        cfg = self.model.config
        old = cfg._attn_implementation
        if attentions:
            cfg._attn_implementation = "eager"
        L = ids.shape[1]
        P = prefix.shape[1]
        # attention: each layer's weights (B, heads, S, S) are cut to the rows and columns we keep as soon as the layer
        # has run, and only a 1 x 1 piece is handed on. Before, all 28 layers' full weights were kept at once and a
        # long test target (memory + clip ~12K positions) ran out of GPU memory (2026-12-26). Same numbers.
        acc, hooks = [], []
        if attentions:
            def keep(mod, inp, o):
                w = o[1] if isinstance(o, tuple) and len(o) > 1 else None
                if w is None or w.shape[-2] < P + L or w.shape[-1] < P:      # already cut by another tool's hook
                    return o
                acc.append(w[:, :, P:P + L, :P].float().mean(1))
                return (o[0], w[..., :1, :1].clone()) + tuple(o[2:])   # clone: a view would keep the full weights alive
            hooks = [m.register_forward_hook(keep) for n, m in self.model.named_modules() if n.endswith("self_attn")]
        try:
            # word predictions only for the last L+1 positions (start vector + targets), not for the ~thousands of
            # video positions: same numbers, much less work over Qwen's 152K-word vocabulary (2026-12-15)
            out = self.model(inputs_embeds=x, attention_mask=mask.long(), position_ids=pos,
                             output_attentions=attentions, logits_to_keep=L + 1)
        finally:
            cfg._attn_implementation = old
            for h in hooks:
                h.remove()
        logits = out.logits[:, :L].float()                       # kept positions P..P+L; P (start) predicts token 0
        logp = torch.log_softmax(logits, -1)
        lp = logp.gather(-1, ids.unsqueeze(-1)).squeeze(-1) * idmask
        lp_mean = logp.mean(-1) * idmask                         # for label smoothing
        att = None
        if attentions and acc:                                   # from each target-predicting position to the prefix:
            att = torch.stack(acc).mean(0)                       # mean over layers and heads, (B, L, P)
        return lp, att, lp_mean, None                            # Qwen: no Hugging Face loss (no labels passed)

    gen_split_len = 4096    # longer padded batches are translated one clip at a time (2026-12-23, see generate)

    @torch.no_grad()
    def generate(self, prefix, pmask, beams, max_new, no_repeat):
        """Beam search. A padded batch needs an attention mask, and with a mask the attention over a long prefix is
        computed in full for every beam (the valid run ran out of GPU memory: one 40 GiB attention matrix, memory +
        clip ~16K positions x 5 beams, 2026-12-23). So when the longest prefix is over gen_split_len positions, each
        clip is translated alone with only its real positions: no padding, no mask, the memory-saving attention
        kernel, same beam search."""
        x, mask, _ = self._inputs(prefix, pmask)
        kw = dict(num_beams=beams, max_new_tokens=max_new, no_repeat_ngram_size=no_repeat or 0,
                  eos_token_id=self.tok.eos_token_id, pad_token_id=self.tok.pad_token_id)
        if x.shape[0] > 1 and x.shape[1] > self.gen_split_len:
            texts = []
            for b in range(x.shape[0]):
                xb = x[b][mask[b]].unsqueeze(0)
                out = self.model.generate(inputs_embeds=xb, attention_mask=torch.ones(xb.shape[:2], dtype=torch.long,
                                                                                    device=xb.device), **kw)
                texts += self.tok.batch_decode(out, skip_special_tokens=True)
            return [s.strip() for s in texts]
        out = self.model.generate(inputs_embeds=x, attention_mask=mask.long(), **kw)
        return [s.strip() for s in self.tok.batch_decode(out, skip_special_tokens=True)]


DECODERS = {"t5": T5Decoder, "qwen": QwenDecoder}

DEFAULTS = dict(
    decoder="t5", decoder_name="t5-base", tokenizer=None, decoder_random_init=None, lora_r=0,
    video_mode="features",            # features (frozen SHuBERT features) | streams (SHuBERT fine-tuned, stage 1)
    shubert_repo="third_party/SHuBERT", shubert_ckpt=None, video_stride=1, adapter_dropout=0.1,
    max_target_tokens=256,
    memory=None,                      # None = no memory; else a dict of Memory options (see model/memory.py)
    freeze_adapter=False,             # user 2026-12-22: layer mix + adapter not trained (still saved)
    train_only_memory=False,          # stage 2b-memonly (2026-12-18): only memory.* is trained; the rest is frozen
    recon_weight=0.0,                 # reconstruction loss (2026-12-18, BLIP-2 style): from an earlier turn's memory
    recon_entries=4,                  # tokens alone, write that turn's English (nearest recon_entries per target)
    rank_weight=0.0,                  # ranking loss (user 2026-12-22; Jean & Cho 2019), retrieve memory, training only:
    rank_margin=0.05,                 # weight * max(0, margin - (score real - score wrong)), score = mean log-prob per
                                      # reference token; wrong = the retrieved older turns replaced by random other older
                                      # turns of the same conversation (nearest turns kept)
    slot_pretrain=False,              # ICAE-style slots, step 2 (user 2026-12-23, model/slots.py): the frozen decoder
    slot_tokens=8,                    # reads ONLY a clip's slot_tokens memory slots and writes its English; only the
                                      # slot encoder (its own LoRA + memory tokens) trains
    slot_next_weight=0.0,             # ICAE's 2nd task ("continue", user 2026-12-23 17:59): from the same slots, also
                                      # write the NEXT unit's English (batch next_texts); loss = rebuild + w * continue
    beams=5, max_new_tokens=200, no_repeat_ngram=3,
    encoder_fp32=False,               # T5 / ByT5: run the T5 encoder in fp32 even when training uses bf16
)


class Translator(nn.Module):
    def __init__(self, cfg, tokenizer=None, streams_module=None):
        """streams_module: optional stand-in for SHuBERTStreams (tests); normally SHuBERT is loaded from cfg."""
        super().__init__()
        self.cfg = cfg = {**DEFAULTS, **cfg}
        tok = tokenizer or build_tokenizer(cfg)
        self.decoder = DECODERS[cfg["decoder"]](cfg, tok)
        d = self.decoder.d_model
        shubert = None
        if cfg["video_mode"] == "streams" and streams_module is None:
            ck = cfg["shubert_ckpt"]
            if ck == "auto":                                   # same file-name rule as features/shubert_extract.py
                from features.shubert_extract import find_weights
                ck = find_weights(cfg.get("shubert_weights", "third_party/shubert_weights"))["shubert"]
            shubert = load_shubert(cfg["shubert_repo"], ck)
        self.video = VideoEncoder(cfg["video_mode"], d_model=d, dropout=cfg["adapter_dropout"], shubert=shubert,
                                  streams_module=streams_module)
        self.type_emb = nn.Embedding(2, d)                     # 0 memory, 1 video
        self.memory = None
        if cfg["memory"] is not None:
            mc = dict(cfg["memory"])
            text = mc.get("content", "video") != "video" or bool(mc.get("entry_text"))
            self.memory = Memory(self.video.mix, self.video.adapter, d_model=d,
                                 text_embed=self.decoder.embed() if text else None,
                                 text_dim=self.decoder.embed().weight.shape[1] if mc.get("content", "video") != "video"
                                 else None,
                                 encoder=self.video.streams, **mc)
        self.slot_enc = None
        if cfg["slot_pretrain"]:
            if cfg["decoder"] != "qwen" or self.memory is not None:
                raise ValueError("slot_pretrain is built for the Qwen decoder without memory")
            from model.slots import SlotEncoder
            self.slot_enc = SlotEncoder(cfg, cfg["slot_tokens"])
        # weights saved in checkpoints: those trainable by the model's design (Qwen base is not saved). Fixed BEFORE
        # train_only_memory and freeze_shubert, so a memory-only or frozen-SHuBERT run still saves SHuBERT.
        self._saved_names = {n for n, p in self.named_parameters() if p.requires_grad}
        # freeze_shubert: SHuBERT is still SAVED (fixed above), because a later stage freezes a FINE-TUNED SHuBERT
        # (e.g. the twin's); evaluation builds the model from the official checkpoint and must load these weights.
        if self.video.streams is not None and cfg.get("freeze_shubert"):   # SHuBERT not fine-tuned in this run
            for p in self.video.streams.parameters():
                p.requires_grad_(False)
        if cfg.get("rank_weight"):
            if self.memory is None or self.memory.entry_mode != "retrieve":
                raise ValueError("rank_weight (ranking loss) is built for entry_mode 'retrieve'")
            self.memory._keep_layers = True              # the 2nd (wrong-memory) pass reuses the SHuBERT layers
        if cfg.get("freeze_adapter"):        # user 2026-12-22: layer mix + adapter frozen too (shared by clip and memory)
            for p in list(self.video.mix.parameters()) + list(self.video.adapter.parameters()):
                p.requires_grad_(False)
        if cfg.get("train_only_memory"):
            if self.memory is None:
                raise ValueError("train_only_memory needs a memory")
            for n, p in self.named_parameters():               # shared layer mix + adapter are named video.*: frozen
                p.requires_grad_(n.startswith("memory."))
        if self.slot_enc is not None:          # ICAE: the decoder (and the video path) stay fixed; the encoder trains
            for n, p in self.named_parameters():
                if not n.startswith("slot_enc."):
                    p.requires_grad_(False)

    @property
    def device(self):
        return self.type_emb.weight.device

    def train(self, mode=True):
        """slot_pretrain: only the slot encoder trains; the frozen parts (SHuBERT, layer mix, adapter, the 2a decoder
        and its LoRA) stay in eval mode, so their dropout is off and they act as the same fixed model as at test."""
        super().train(mode)
        if mode and self.slot_enc is not None:
            for name, child in self.named_children():
                if name != "slot_enc":
                    child.eval()
        return self

    # ------------------------------------------------------------------ prefix
    def _video(self, batch):
        dev = self.device
        m = batch["target_mask"].to(dev)
        if self.cfg["video_mode"] == "streams":
            x, m = self.video(m, face=batch["face"].to(dev), left_hand=batch["left_hand"].to(dev),
                              right_hand=batch["right_hand"].to(dev), body=batch["body"].to(dev))
        else:
            x, m = self.video(m, features=batch["target"].to(dev))
        s = self.cfg["video_stride"]
        if s > 1:                                                # mean over s neighbouring frames (setting only)
            B, T, d = x.shape
            pad = (-T) % s
            x = F.pad(x, (0, 0, 0, pad)).view(B, -1, s, d)
            mm = F.pad(m, (0, pad)).view(B, -1, s)
            x = (x * mm.unsqueeze(-1)).sum(2) / mm.sum(2, keepdim=True).clamp(min=1)
            m = mm.any(2)
        return x + self.type_emb.weight[1], m

    def _memory(self, batch):
        dev = self.device
        keys = ["mem", "mem_piece_mask", "mem_mask", "rel", "dist", "mem_unit_entry"]
        args = {k: batch[k].to(dev) for k in keys if k in batch}
        if "mem_units" in batch:                                 # memory read through SHuBERT (streams mode)
            args["mem_units"] = batch["mem_units"]
        if self.memory.entry_mode == "slots":                    # older turns: the saved slots of these units
            args["mem_unit_ids"] = batch.get("mem_unit_ids")
        if self.memory.entry_mode == "retrieve":                 # the clip's own frames: the query of the retrieval
            tm = batch["target_mask"]
            args["query_units"] = [{k: batch[k][b][tm[b]] for k in ("face", "left_hand", "right_hand", "body")}
                                   for b in range(tm.shape[0])]
        if self.memory.entry_text:
            args["mem_pre"], args["mem_post"] = self._entry_words(batch, args["rel"], args["dist"], args["mem_mask"])
        if self.memory.content != "video":
            B, E = args["mem_mask"].shape
            texts = batch.get("mem_texts") or [[] for _ in range(B)]   # list (B) of lists (E) of strings
            flat = [t for row in texts for t in (row + [""] * (E - len(row)))[:E]] or [""]
            t = self.decoder.tok(flat, padding=True, truncation=True, max_length=64, add_special_tokens=False,
                                 return_tensors="pt")
            ids, tm = t.input_ids.long(), t.attention_mask.bool()
            if ids.shape[1] == 0:                                # every text empty: one masked pad token
                ids = torch.full((len(flat), 1), self.decoder.tok.pad_token_id, dtype=torch.long)
                tm = torch.zeros(len(flat), 1, dtype=torch.bool)
            Lt = ids.shape[1]
            args["mem_text_ids"] = ids.view(B, E, Lt).to(dev) if E else torch.zeros(B, 0, Lt, dtype=torch.long, device=dev)
            args["mem_text_mask"] = tm.view(B, E, Lt).to(dev) if E else torch.zeros(B, 0, Lt, dtype=torch.bool, device=dev)
        tok, mask, info = self.memory(**args)
        E = args["mem_mask"].shape[1]
        n_p = 0 if self.memory.persistent is None else self.memory.persistent.shape[0]
        codes = [PERSISTENT] * n_p
        if E and self.memory.core is not None:
            codes.append(STATE)
        frame = [False] * len(codes)
        if E and self.memory.use_bank:
            if "bank_codes" in info:                                     # hybrid: older compressed, recent raw frames
                codes += info["bank_codes"]
                frame += info["bank_is_frame"]
            else:
                L = info.get("tokens_per_entry", self.memory.n_queries)
                bank = [e for e in range(E - 1, -1, -1) for _ in range(L)]   # farthest -> nearest, L tokens each
                codes += bank
                frame += [self.memory.entry_mode == "merge"] * len(bank)
        codes = torch.tensor(codes, device=dev, dtype=torch.long).unsqueeze(0).expand(tok.shape[0], -1)
        frame = torch.tensor(frame, device=dev, dtype=torch.bool).unsqueeze(0).expand(tok.shape[0], -1)
        marker = self.mem_type(frame)
        if "bank_kind" in info and (self.memory.entry_text or self.memory.entry_mode == "slots"):
            # words of the video-text memory and the saved slots (entry_mode slots): no type marker
            N = info["bank_kind"].shape[1]
            words = torch.zeros(frame.shape, dtype=torch.bool, device=dev)
            words[:, frame.shape[1] - N:] = info["bank_kind"] == 0
            marker = marker.masked_fill(words.unsqueeze(-1), 0.0)
        return tok + marker, mask, codes, info

    @staticmethod
    def entry_label(rel, dist):
        """Words before a memory entry's frames: who signed it (relative to the current signer) and how long ago."""
        who = "Partner" if int(rel) == 1 else "You"
        d = int(dist)
        when = "earlier in this turn" if d == 0 else ("1 turn ago" if d == 1 else f"{d} turns ago")
        return f"{who}, {when}:"

    def _entry_words(self, batch, rel, dist, mem_mask):
        """video-text memory -> (ids, mask) (B, E, L) of the label before each entry's frames and of its English after
        them: 'Partner, 14 turns ago:' [frames] ' Signed: "<English>"' + newline."""
        B, E = mem_mask.shape
        texts = batch.get("mem_texts") or [[] for _ in range(B)]
        cap = self.memory.entry_text_max_tokens
        pre, post = [], []
        for b in range(B):
            row = (list(texts[b]) + [""] * E)[:E]
            for e in range(E):
                pre.append(self.entry_label(rel[b, e], dist[b, e]) + " ")
                eng = self.decoder.tok(row[e], add_special_tokens=False, truncation=True, max_length=cap).input_ids
                post.append(' Signed: "' + self.decoder.tok.decode(eng) + '"\n')
        dev = self.device

        def ids(strings):
            if not strings:
                z = torch.zeros(B, E, 1, dtype=torch.long, device=dev)
                return z, z.bool()
            t = self.decoder.tok(strings, padding=True, add_special_tokens=False, return_tensors="pt")
            return (t.input_ids.long().view(B, E, -1).to(dev), t.attention_mask.bool().view(B, E, -1).to(dev))
        return ids(pre), ids(post)

    def _words(self, text, B):
        """A fixed phrase as decoder word embeddings (B, L, d) + mask, layout code WORDS."""
        ids = self.decoder.tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
        x = self.decoder.embed()(ids).expand(B, -1, -1)
        m = torch.ones(x.shape[:2], dtype=torch.bool, device=self.device)
        return x, m, torch.full(m.shape, WORDS, device=self.device, dtype=torch.long)

    def mem_type(self, is_frame):
        """Type marker for memory positions: the memory marker, except where a memory token is an earlier FRAME
        (entry_mode merge, and the raw recent turns of hybrid), which gets the video marker (it then looks like video;
        learned self/partner and distance markers tell them apart)."""
        t0, t1 = self.type_emb.weight[0], self.type_emb.weight[1]
        return torch.where(is_frame.unsqueeze(-1), t1, t0)

    def prefix(self, batch, video=None):
        """-> prefix (B, S, d), mask (B, S), layout codes (B, S), memory info. Real positions packed together:
        right-padded for T5, left-padded for Qwen. video: (frames, mask) already computed (ranking loss 2nd pass)."""
        v, vm = self._video(batch) if video is None else video
        self._last_video = (v, vm)
        parts = []
        info = {}
        if self.memory is not None:
            mt, mm, codes, info = self._memory(batch)
            parts.append((mt, mm, codes))
        words = self.memory is not None and self.memory.entry_text
        if words:                                                # video-text memory: the current clip is marked
            parts.append(self._words("Now: ", v.shape[0]))
        parts.append((v, vm, torch.full(vm.shape, VIDEO, device=v.device, dtype=torch.long)))
        if words:
            parts.append(self._words("\nEnglish:", v.shape[0]))
        X = torch.cat([p[0].to(v.dtype) for p in parts], 1)       # memory tokens are fp32, video may be bf16
        M = torch.cat([p[1] for p in parts], 1)
        C = torch.cat([p[2] for p in parts], 1)
        n = M.sum(1)
        S = int(n.max())
        left = self.decoder.kind == "qwen"
        rank = M.long().cumsum(1) - 1
        pos = rank + (S - n).unsqueeze(1) if left else rank
        pos = torch.where(M, pos, torch.full_like(pos, S))       # dropped positions go to a spare slot
        B, _, d = X.shape
        out = X.new_zeros(B, S + 1, d).scatter(1, pos.unsqueeze(-1).expand(-1, -1, d), X)[:, :S]
        mask = torch.zeros(B, S + 1, dtype=torch.bool, device=X.device).scatter(1, pos, M)[:, :S]
        code = torch.full((B, S + 1), PAD, dtype=torch.long, device=X.device).scatter(1, pos, C)[:, :S]
        return out, mask, code.masked_fill(~mask, PAD), info

    def encode_slots(self, batch):
        """-> (B, k, d) memory slots of each clip in the batch (the video path is frozen: no gradient into it)."""
        with torch.no_grad():
            v, vm = self._video(batch)
        return self.slot_enc(v, vm)

    def slot_prefix(self, batch):
        """slot_pretrain: the decoder's prefix is the clip's k slots only (no frames, no marker)."""
        s = self.encode_slots(batch)
        B, k = s.shape[:2]
        m = torch.ones(B, k, dtype=torch.bool, device=s.device)
        return s, m, torch.full((B, k), VIDEO, dtype=torch.long, device=s.device), {}

    def _text_logp(self, prefix, pmask, texts):
        """-> per-sample summed log-prob, token count, summed mean log-prob over the vocabulary (label smoothing)"""
        ids, idmask = self.decoder.labels(texts, self.cfg["max_target_tokens"])
        ids, idmask = ids.to(self.device), idmask.to(self.device)
        lp, _, lp_mean, _ = self.decoder.token_logp(prefix, pmask, ids, idmask)
        return lp.sum(1), idmask.sum(1), lp_mean.sum(1)

    def slot_forward(self, batch, label_smoothing=0.0):
        """slot_pretrain training loss: rebuild (the clip's English from its slots) + slot_next_weight x continue (the
        next unit's English from the same slots; clips without a next unit only rebuild). Both per reference token."""
        s = self.encode_slots(batch)
        B, k = s.shape[:2]
        m = torch.ones(B, k, dtype=torch.bool, device=s.device)

        def loss(lp, nt, lpm):
            n = nt.sum().clamp(min=1)
            nll = -lp.sum() / n
            return (nll if not label_smoothing else (1 - label_smoothing) * nll - label_smoothing * lpm.sum() / n), nll
        lp, nt, lpm = self._text_logp(s, m, batch["texts"])
        total, nll = loss(lp, nt, lpm)
        out = dict(loss=total, nll=nll, hf_nll=None, logp=lp, ntok=nt)
        nxt = batch.get("next_texts") or [""] * B
        sel = [i for i, t in enumerate(nxt) if t]
        if self.cfg["slot_next_weight"] and sel:
            idx = torch.tensor(sel, device=s.device)
            l2, n2 = loss(*self._text_logp(s[idx], m[idx], [nxt[i] for i in sel]))
            out["loss"] = total + self.cfg["slot_next_weight"] * l2
            out["next_nll"] = n2
        return out

    @torch.no_grad()
    def slot_eval(self, batch):
        """Step-2 evaluation, per kind -> (summed log-prob, tokens) over the batch:
        rebuild       the clip's English from its slots alone (what step 2 trains)
        frames        the same English from the clip's frames (the frozen 2a model as it is: the best the slots can do)
        empty         the same English with no input at all (the language prior: the worst)
        next          the next unit's English from the clip's slots (the "continue" task)
        next_empty    the next unit's English with no input"""
        s = self.encode_slots(batch)
        B, k = s.shape[:2]
        dev = s.device
        m = torch.ones(B, k, dtype=torch.bool, device=dev)
        none, nm = s.new_zeros(B, 0, s.shape[-1]), torch.zeros(B, 0, dtype=torch.bool, device=dev)
        v, vm = self._video(batch)
        out = {}
        for kind, (p, pm) in dict(rebuild=(s, m), frames=(v, vm), empty=(none, nm)).items():
            lp, nt, _ = self._text_logp(p, pm, batch["texts"])
            out[kind] = (float(lp.sum()), float(nt.sum()))
        nxt = batch.get("next_texts") or [""] * B
        sel = [i for i, t in enumerate(nxt) if t]
        for kind, (p, pm) in dict(next=(s, m), next_empty=(none, nm)).items():
            if sel:
                idx = torch.tensor(sel, device=dev)
                lp, nt, _ = self._text_logp(p[idx], pm[idx], [nxt[i] for i in sel])
                out[kind] = (float(lp.sum()), float(nt.sum()))
            else:
                out[kind] = (0.0, 0.0)
        return out

    # ------------------------------------------------------------------ calls
    def score(self, batch, attentions=False, video=None):
        prefix, pmask, layout, info = self.slot_prefix(batch) if self.slot_enc is not None else self.prefix(batch, video)
        ids, idmask = self.decoder.labels(batch["texts"], self.cfg["max_target_tokens"])
        ids, idmask = ids.to(self.device), idmask.to(self.device)
        lp, att, lp_mean, hf_loss = self.decoder.token_logp(prefix, pmask, ids, idmask, attentions)
        return dict(logp=lp.sum(1), ntok=idmask.sum(1), tok_logp=lp, ids=ids, idmask=idmask, attn=att,
                    layout=layout, info=info, logp_mean=lp_mean.sum(1), hf_loss=hf_loss)

    def forward(self, batch, label_smoothing=0.0):
        """Training loss per reference token. label_smoothing e: (1 - e) * NLL + e * mean over the vocabulary of
        -log p (as torch's CrossEntropyLoss(label_smoothing=e)). logp / ntok stay the plain likelihood."""
        if self.slot_enc is not None:
            return self.slot_forward(batch, label_smoothing)
        r = self.score(batch)
        n = r["ntok"].sum().clamp(min=1)
        nll = -r["logp"].sum() / n
        loss = nll if not label_smoothing else (1 - label_smoothing) * nll - label_smoothing * r["logp_mean"].sum() / n
        # hf_nll: Hugging Face's own loss for the same batch (T5 / ByT5; mean over target tokens, no smoothing):
        # must equal nll up to rounding; logged next to it as a check
        out = dict(loss=loss, nll=nll, hf_nll=r["hf_loss"], logp=r["logp"], ntok=r["ntok"])
        if self.cfg["rank_weight"] and self.training:
            rk = self.rank_loss(batch, r)
            if rk is not None:
                out["loss"] = out["loss"] + self.cfg["rank_weight"] * rk[0]
                out["rank_loss"], out["rank_targets"] = rk
        if self.cfg["recon_weight"] and self.training:
            rec = self.recon_nll(batch, r["info"])
            if rec is not None:
                out["loss"] = loss + self.cfg["recon_weight"] * rec
                out["recon_nll"] = rec
        return out

    def wrong_picks(self, batch, picks):
        """Ranking loss: per target the real picks with the retrieved OLDER turns replaced by as many random other older
        turns of the same conversation (not retrieved; with stream files); nearest turns kept. -> (picks, eligible)."""
        R = self.memory.raw_turns
        mm = batch["mem_mask"].tolist()
        have_units = set(batch["mem_unit_entry"].tolist())
        E = batch["mem_mask"].shape[1]
        out, ok = [], []
        for b, p in enumerate(picks):
            old = [e for e in p if e >= R]
            cand = [e for e in range(R, E) if mm[b][e] and (b * E + e) in have_units and e not in p]
            if old and cand:
                new = random.sample(cand, min(len(old), len(cand)))
                out.append(sorted([e for e in p if e < R] + new))
                ok.append(True)
            else:
                out.append(list(p))
                ok.append(False)
        return out, ok

    def rank_loss(self, batch, r):
        """-> (mean hinge over eligible targets, number eligible) or None (no target with older turns to swap)."""
        picks = r["info"].get("retrieved")
        if self.memory is None or self.memory.entry_mode != "retrieve" or picks is None:
            return None
        wrong, ok = self.wrong_picks(batch, picks)
        if not any(ok):
            self.memory._layer_cache = None
            return None
        self.memory._force_picks = wrong
        try:
            w = self.score(batch, video=self._last_video)
        finally:
            self.memory._force_picks, self.memory._layer_cache = None, None
        n = r["ntok"].clamp(min=1)
        real, bad = r["logp"] / n, w["logp"] / n                     # mean log-prob per reference token
        sel = torch.tensor(ok, device=real.device)
        hinge = torch.relu(self.cfg["rank_margin"] - (real - bad))[sel]
        return hinge.mean(), int(sel.sum())

    def recon_nll(self, batch, info):
        """Reconstruction (training objective; 2026-12-18, after the memory went unused in 2b): the K memory tokens of
        an earlier turn ALONE (no current clip, no other memory) -> that turn's English, scored by the decoder. The
        gold English is only a target, never an input, so at test the memory stays video-only (RQ1). Following BLIP-2
        (li2023blip2): the queries must carry what the text needs. -> NLL per token, or None if nothing to score."""
        vk, mm, texts = info.get("entry_tokens"), info.get("entry_mask"), batch.get("mem_texts")
        if vk is None or texts is None:
            return None
        R = self.cfg["recon_entries"]
        has = info["entry_token_mask"].any(-1) & mm                         # hybrid: only the compressed entries
        sel = []
        for b in range(vk.shape[0]):                                        # the R nearest usable entries per target
            es = [e for e in range(vk.shape[1]) if has[b, e] and e < len(texts[b]) and texts[b][e]]
            sel += [(b, e) for e in es[:R]]
        if not sel:
            return None
        bi = torch.tensor([b for b, _ in sel], device=vk.device)
        ei = torch.tensor([e for _, e in sel], device=vk.device)
        pmask = info["entry_token_mask"][bi, ei]                           # (N, L)
        frame = pmask if self.memory.entry_mode == "merge" else torch.zeros_like(pmask)
        prefix = vk[bi, ei] + self.mem_type(frame)                         # (N, L, d), as in the full prefix
        ids, idmask = self.decoder.labels([texts[b][e] for b, e in sel], self.cfg["max_target_tokens"])
        ids, idmask = ids.to(vk.device), idmask.to(vk.device)
        lp, _, _, _ = self.decoder.token_logp(prefix, pmask, ids, idmask)
        return -lp.sum() / idmask.sum().clamp(min=1)

    @torch.no_grad()
    def translate(self, batch, beams=None, max_new=None):
        prefix, pmask, _, _ = self.slot_prefix(batch) if self.slot_enc is not None else self.prefix(batch)
        return self.decoder.generate(prefix, pmask, beams or self.cfg["beams"], max_new or self.cfg["max_new_tokens"],
                                     self.cfg["no_repeat_ngram"])

    # ------------------------------------------------------------------ checkpoints
    def trainable_state(self):
        names = getattr(self, "_saved_names", None) or {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in names}

    def save(self, path, extra=None):
        os.makedirs(path, exist_ok=True)
        torch.save(dict(state=self.trainable_state(), cfg=self.cfg, extra=extra or {}), os.path.join(path, "model.pt"))

    def load(self, path, strict_shapes=True):
        """Load matching weights (e.g. from an earlier stage). -> (loaded, skipped) name lists."""
        ck = torch.load(os.path.join(path, "model.pt") if os.path.isdir(path) else path, map_location="cpu",
                        weights_only=False)
        own = self.state_dict()
        ok = {k: v for k, v in ck["state"].items() if k in own and own[k].shape == v.shape}
        self.load_state_dict(ok, strict=False)
        if self.slot_enc is not None and not any(k.startswith("slot_enc.") for k in ok):
            self.copy_decoder_lora_to_slot_encoder()
        return sorted(ok), sorted(set(ck["state"]) - set(ok))

    @torch.no_grad()
    def copy_decoder_lora_to_slot_encoder(self):
        """Start of step 2 (from 2a): the encoder's LoRA starts as the decoder's (2a's) LoRA, the model that already
        reads the signing frames; the base weights are the same Qwen. -> number of tensors copied."""
        dec = dict(self.decoder.model.named_parameters())
        n = 0
        for name, p in self.slot_enc.model.named_parameters():
            if "lora_" in name and name in dec and dec[name].shape == p.shape:
                p.copy_(dec[name])
                n += 1
        return n
