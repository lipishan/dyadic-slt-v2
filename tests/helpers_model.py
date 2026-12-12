"""Tiny offline models for tests: word-level tokenizer + small random T5 / Qwen3 configs + fake batches."""
import torch

WORDS = "hello world we are signing today the news is good my name alex thank you yes no".split()


def tokenizer(kind):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    specials = ["<pad>", "</s>", "<unk>"]
    vocab = {w: i for i, w in enumerate(specials + WORDS)}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    if kind == "t5":
        t.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    return PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="</s>", unk_token="<unk>")


def config(kind, **extra):
    V = 3 + len(WORDS)
    if kind == "t5":
        rnd = dict(vocab_size=V, d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=4, decoder_start_token_id=0,
                   pad_token_id=0, eos_token_id=1)
    else:
        rnd = dict(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                   num_key_value_heads=2, head_dim=8, pad_token_id=0, eos_token_id=1, bos_token_id=None,
                   tie_word_embeddings=True)
    c = dict(decoder=kind, decoder_random_init=rnd, decoder_dtype="float32", lora_r=4 if kind == "qwen" else 0,
             adapter_dropout=0.0, beams=2, max_new_tokens=6)
    c.update(extra)
    return c


def fake_batch(B=2, T=(7, 4), E=(3, 1), P=4, seed=0, texts=None):
    """A collate()-style batch with random 768-d SHuBERT features."""
    g = torch.Generator().manual_seed(seed)
    Tm, Em = max(T), max(E)
    target = torch.zeros(B, 12, Tm, 768)
    tmask = torch.zeros(B, Tm, dtype=torch.bool)
    mem = torch.zeros(B, Em, 12, P, 768)
    pmask = torch.zeros(B, Em, P, dtype=torch.bool)
    emask = torch.zeros(B, Em, dtype=torch.bool)
    for b in range(B):
        target[b, :, :T[b]] = torch.randn(12, T[b], 768, generator=g)
        tmask[b, :T[b]] = True
        for e in range(E[b]):
            mem[b, e] = torch.randn(12, P, 768, generator=g)
            pmask[b, e] = True
            emask[b, e] = True
    rel = torch.zeros(B, Em, dtype=torch.long)
    rel[:, 1::2] = 1
    dist = torch.arange(Em).unsqueeze(0).expand(B, -1).clone()
    texts = texts or ["hello world we are signing", "my name alex"][:B]
    return dict(ids=[f"u{b}" for b in range(B)], videos=[f"v{b}" for b in range(B)], texts=texts, target=target,
                target_mask=tmask, mem=mem, mem_piece_mask=pmask, mem_mask=emask, rel=rel, dist=dist,
                same_turn=torch.zeros(B, Em, dtype=torch.bool),
                mem_texts=[["thank you", "yes", "the news"][:E[b]] for b in range(B)])


def take(batch, i):
    """Sample i alone, with its own padding removed."""
    T = int(batch["target_mask"][i].sum())
    E = int(batch["mem_mask"][i].sum())
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            v = v[i:i + 1]
            if k in ("target",):
                v = v[:, :, :T]
            elif k == "target_mask":
                v = v[:, :T]
            elif k in ("mem", "mem_piece_mask", "mem_mask", "rel", "dist", "same_turn"):
                v = v[:, :E]
            out[k] = v
        else:
            out[k] = [v[i]] if k != "mem_texts" else [v[i][:E]]
    return out
