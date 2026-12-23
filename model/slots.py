"""ICAE-style memory slots (user 2026-12-23; Ge et al., ICLR 2024, In-context Autoencoder).

SlotEncoder: its own copy of the Qwen decoder (same base weights, frozen) with its own LoRA, plus k learned memory
tokens. Input = one clip's video tokens (SHuBERT layer mix + adapter + video marker, as the translator's current clip)
followed by the k memory tokens; the last hidden states (after Qwen's final norm, as ICAE) at the k memory-token
positions are the clip's k memory slots (k, d_model).

Step 2 (pretraining, model.slot_pretrain): the translator's decoder (stage 2a, frozen, as ICAE's fixed decoder) reads
ONLY the k slots of a clip and must write that clip's English; only the encoder LoRA and the memory tokens train.
Step 3 (dyadic): the slots of every dyadic unit are computed once (features/make_slots.py) and older turns enter the
memory as their slots (model/memory.py, entry_mode "slots").
"""
import torch
import torch.nn as nn


def build_qwen(cfg):
    """A Qwen model as the translator's decoder builds it (base frozen + LoRA), without gradient checkpointing."""
    from transformers import AutoConfig, AutoModelForCausalLM
    dtype = getattr(torch, cfg.get("decoder_dtype", "bfloat16"))
    if cfg.get("decoder_random_init"):
        m = AutoModelForCausalLM.from_config(AutoConfig.for_model("qwen3", **cfg["decoder_random_init"]),
                                             torch_dtype=dtype)
    else:
        m = AutoModelForCausalLM.from_pretrained(cfg["decoder_name"], torch_dtype=dtype,
                                                 attn_implementation=cfg.get("attn_impl", "sdpa"))
    for p in m.parameters():
        p.requires_grad_(False)
    if cfg.get("lora_r", 16):
        from peft import LoraConfig, TaskType, get_peft_model
        m = get_peft_model(m, LoraConfig(task_type=TaskType.CAUSAL_LM, r=cfg.get("lora_r", 16),
                                         lora_alpha=2 * cfg.get("lora_r", 16), lora_dropout=0.05,
                                         target_modules=cfg.get("lora_targets", ["q_proj", "k_proj", "v_proj", "o_proj"])))
    return m


class SlotEncoder(nn.Module):
    def __init__(self, cfg, n_slots=8):
        super().__init__()
        self.model = build_qwen(cfg)
        d = self.model.config.hidden_size
        self.n_slots = n_slots
        self.tokens = nn.Parameter(torch.randn(n_slots, d) * 0.02)

    def body(self):
        """The Qwen transformer (embeddings unused, layers with LoRA, final norm) without the word-prediction head."""
        m = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        return m.model

    def forward(self, x, mask):
        """x (B, T, d) video tokens, mask (B, T) -> slots (B, k, d). Each clip's real frames, then the k memory tokens,
        left-padded (real positions packed at the end), positions counted from the first real frame."""
        dt = self.model.get_input_embeddings().weight.dtype
        B, k = x.shape[0], self.n_slots
        X = torch.cat([x.to(dt), self.tokens.to(dt).unsqueeze(0).expand(B, -1, -1)], 1)
        M = torch.cat([mask, torch.ones(B, k, dtype=torch.bool, device=mask.device)], 1)
        n = M.sum(1)
        S = int(n.max())
        pos = M.long().cumsum(1) - 1 + (S - n).unsqueeze(1)
        pos = torch.where(M, pos, torch.full_like(pos, S))                 # padding goes to a spare position
        d = X.shape[-1]
        Xp = X.new_zeros(B, S + 1, d).scatter(1, pos.unsqueeze(-1).expand(-1, -1, d), X)[:, :S]
        Mp = torch.zeros(B, S + 1, dtype=torch.bool, device=X.device).scatter(1, pos, M)[:, :S]
        position_ids = (Mp.long().cumsum(1) - 1).clamp(min=0)
        h = self.body()(inputs_embeds=Xp, attention_mask=Mp.long(), position_ids=position_ids).last_hidden_state
        return h[:, -k:]                                                   # the memory tokens are the last k positions
