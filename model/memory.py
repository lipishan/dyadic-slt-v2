"""Interaction memory (decisions 2026-12-09/11/12): bank + compressed state + persistent tokens.

Input (from model/data.py collate), per earlier turn (entry), nearest turn first, with self/partner (rel) and turn
distance (dist; 0 = earlier units of the current turn):
  main (decision 2026-12-14): the stream inputs of the turn's units (mem_units); at every step they go through the
        CURRENT SHuBERT (shared with the current clip) without gradient and without dropout, so SHuBERT learns only
        from the current clip while the memory always matches it; ALL frames are kept (no 16-piece compression)
  ablation: precomputed pieces (B, E, L, P, D) from features/compress_memory.py (features made by a fixed SHuBERT)
Optionally the English of each earlier turn (token ids, B, E, Lt) for the text-memory ablations.

1. Frames go through the SAME layer mix + adapter as the current video (shared: memory and video in one space).
2. Entry vector per turn:
     content "video"       learned attention over all the turn's frames -> one vector (main system)
     content "video+text"  + attention-pooled embedding of the turn's English (predicted; gold only as oracle)
     content "text"        English only (text-history ablation)
   plus a self/partner embedding and a distance embedding.
3. Bank: the nearest `bank_cap` entries (None = all), read by the decoder's attention.
4. Compressed state: a running summary over ALL earlier turns (oldest -> newest), not capped by bank_cap.
   Cores (model/state_cores.py): mts, mamba, gru, titans; "none" turns it off.
5. Persistent tokens (behrouz2024titans): `n_persistent` learned tokens, the same for every input, placed first.
6. Memory dropout (training only): each earlier turn is dropped with probability `entry_dropout`.

n_queries K (default 1): K learned queries per earlier turn -> K bank tokens per turn (side by side); the compressed
state reads the mean of a turn's K vectors.

Output: tokens (B, N, d_model), mask (B, N) in the order [persistent][state][bank, farthest -> nearest], and info:
piece_attn (B, E, P), surprise (B, E; titans core), entry_vectors (B, E, d) - all nearest first, for the analyses.
"""
import os

import torch
import torch.nn as nn

from model.state_cores import make_core


class AttnPool(nn.Module):
    """Learned queries attend over a set (a turn's frames, pieces or tokens). n_queries 1 -> one vector (q of shape
    (d,), as in earlier checkpoints); n_queries K > 1 -> K vectors (q (K, d); Perceiver-Resampler / Q-Former style,
    alayrac2022flamingo, li2023blip2; user 2026-12-18 after one vector per turn went unused in 2b)."""

    def __init__(self, d, n_queries=1):
        super().__init__()
        self.n_queries = n_queries
        self.q = nn.Parameter(torch.randn(d) * d ** -0.5 if n_queries == 1 else torch.randn(n_queries, d) * d ** -0.5)
        self.k = nn.Linear(d, d)

    def forward(self, x, mask):                    # x (N, P, d), mask (N, P) -> (N, d) or (N, K, d); weights (N, [K,] P)
        q = self.q.view(-1, x.shape[-1]).to(x.dtype)                       # (K, d)
        s = (self.k(x) @ q.t() / x.shape[-1] ** 0.5).transpose(1, 2)      # (N, K, P)
        s = s.masked_fill(~mask.unsqueeze(1), float("-inf"))
        a = torch.softmax(s, -1).nan_to_num(0.0)                 # rows with nothing -> all zeros
        out = a @ x                                                        # (N, K, d)
        return (out[:, 0], a[:, 0]) if self.q.dim() == 1 else (out, a)


STREAM_KEYS = ("face", "left_hand", "right_hand", "body")


def segment_pool(pool, x, seg, n_seg):
    """Attention pooling over variable-length segments without padding: x (F, d) frames, seg (F,) segment index.
    Same maths as AttnPool (learned queries, softmax over a segment's frames). -> (n_seg, d) and weights (F,) for one
    query; (n_seg, K, d) and (F, K) for K queries."""
    x = x.float()                     # fp32 throughout (under bf16 autocast exp() returns fp32: mixed types, 2026-12-16)
    q = pool.q.float().view(-1, x.shape[-1])                                   # (K, d)
    K = q.shape[0]
    s = pool.k(x) @ q.t() / x.shape[-1] ** 0.5                                 # (F, K)
    m = torch.full((n_seg, K), float("-inf"), device=x.device, dtype=s.dtype).scatter_reduce(
        0, seg.unsqueeze(1).expand(-1, K), s, "amax")
    e = torch.exp(s - m[seg])
    z = torch.zeros(n_seg, K, device=x.device, dtype=e.dtype).index_add(0, seg, e)
    a = e / z[seg]                                                             # (F, K)
    out = torch.zeros(n_seg, K, x.shape[-1], device=x.device, dtype=x.dtype).index_add(
        0, seg, a.unsqueeze(-1) * x.unsqueeze(1))
    return (out[:, 0], a[:, 0]) if pool.q.dim() == 1 else (out, a)


def merge_segments(y, seg, n_seg, M):
    """No pooling (user 2026-12-18, after pooled memory went unused): each entry keeps its frames IN ORDER; with M set,
    an entry longer than M frames is cut at its M-1 weakest links (lowest cosine similarity between neighbouring
    frames) and each piece is averaged, so neighbouring frames that look alike merge while distinct moments stay
    (one-pass form of the similar-neighbour merging in MovieChat / MA-LMM; song2024moviechat, he2024malmm).
    M None = all frames (plain concatenation of the earlier sentence). y (F, d), seg (F,) entry index, entries
    contiguous. -> tokens (n_seg, L, d), mask (n_seg, L), L = longest entry after merging."""
    counts = torch.bincount(seg, minlength=n_seg) if seg.numel() else torch.zeros(n_seg, dtype=torch.long)
    if seg.numel() > 1 and not bool((seg[1:] >= seg[:-1]).all()):
        raise ValueError("merge_segments: frames must come entry by entry")
    parts, out = list(torch.split(y, counts.tolist())), []
    for x in parts:
        T = x.shape[0]
        if M is None or T <= M:
            out.append(x)
            continue
        sim = nn.functional.cosine_similarity(x[:-1], x[1:], dim=-1)          # (T-1) links between neighbours
        cut = torch.topk(-sim, M - 1).indices + 1                             # the M-1 weakest links
        piece = torch.zeros(T, dtype=torch.long, device=x.device)
        piece[cut] = 1
        piece = piece.cumsum(0)                                               # 0..M-1, in time order
        n = torch.bincount(piece, minlength=M).clamp(min=1).unsqueeze(1).to(x.dtype)
        out.append(torch.zeros(M, x.shape[1], device=x.device, dtype=x.dtype).index_add(0, piece, x) / n)
    L = max([o.shape[0] for o in out] + [1])
    tok = y.new_zeros(n_seg, L, y.shape[-1])
    mask = torch.zeros(n_seg, L, dtype=torch.bool, device=y.device)
    for i, o in enumerate(out):
        tok[i, :o.shape[0]] = o
        mask[i, :o.shape[0]] = True
    return tok, mask


class FrameCompressor(nn.Module):
    """Mamba over the FRAMES of the older earlier turns (user's design, 2026-12-19; BIMBA-style, islam2025bimba).
    Per target, the older turns are read in time order (oldest first). Inside each turn, M query tokens are
    interleaved at regular intervals among its frames (query i = mean of the i-th of M equal pieces + a learned query
    vector); a bidirectional selective scan (forward + backward over the whole sequence, residual, pre-LayerNorm)
    runs over frames and queries; the outputs at a turn's query positions are its M memory tokens. Every turn read
    here ended before the current unit, so looking backward inside this sequence stays causal.
    impl "ssd" = Mamba-2 in plain PyTorch with the chunked scan (model/ssd.py; fast on GPU, no install; main);
    "official" = mamba_ssm (needs its compiled kernel); "torch" = our step-by-step Mamba-1 block (tests only)."""

    def __init__(self, d_model, d=256, M=8, layers=1, d_state=16, impl="torch", bimba=False):
        """bimba=True (user 2026-12-20, as BIMBA): Mamba works directly on the encoder features at their own width
        (d == d_model; no input / output projection, no final LayerNorm); the caller sends the kept query outputs through
        the same adapter as the raw frames. bimba=False: the 2026-12-19 version (adapter output -> d -> back), kept only
        so runs trained with it still load and evaluate."""
        super().__init__()
        self.M = M
        if bimba and d != d_model:
            raise ValueError(f"bimba compressor works at the encoder width: compressor_dim must be {d_model}, not {d}")
        self.inp, self.out = (nn.Identity(), nn.Identity()) if bimba else (nn.Linear(d_model, d), nn.Linear(d, d_model))
        # queries: BIMBA = average pooling of each piece only (user 2026-12-20: as BIMBA); the 2026-12-19 version also
        # added a learned vector per query (kept only for runs trained with it)
        self.q = None if bimba else nn.Parameter(torch.randn(M, d) * 0.02)
        self.register_buffer("_ref", torch.zeros(1, d), persistent=False)      # device / dtype / width
        if impl == "official":
            try:
                from mamba_ssm import Mamba
            except ImportError as e:
                raise ImportError("compressor_impl 'official' needs the mamba_ssm package (pip install mamba-ssm)") from e
            mk = lambda: Mamba(d_model=d, d_state=d_state)                        # noqa: E731
        elif impl == "torch":
            from model.state_cores import MambaBlock
            mk = lambda: MambaBlock(d, d_state=d_state)                           # noqa: E731
        elif impl == "ssd":                     # Mamba-2 in plain PyTorch, chunked scan: fast on GPU, no install
            from model.ssd import Mamba2Block
            mk = lambda: Mamba2Block(d, d_state=d_state)                          # noqa: E731
        else:
            raise ValueError(f"unknown compressor impl {impl}")
        self.fwd = nn.ModuleList(mk() for _ in range(layers))
        self.bwd = nn.ModuleList(mk() for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.final = nn.Identity() if bimba else nn.LayerNorm(d)

    def interleave(self, x):
        """x (T, d) one turn -> sequence (T + M, d) with query i after piece i, and the M query positions."""
        T, M = x.shape[0], self.M
        bounds = [round(i * T / M) for i in range(M + 1)]
        pieces, qpos, n = [], [], 0
        for i in range(M):
            c = x[bounds[i]:bounds[i + 1]]
            q = c.mean(0) if len(c) else x.mean(0)                              # average pooling of piece i
            if self.q is not None:
                q = q + self.q[i]
            pieces += [c, q.unsqueeze(0)]
            n += len(c)
            qpos.append(n)
            n += 1
        return torch.cat(pieces), qpos

    def forward(self, seqs):
        """seqs: per target a list of frame tensors (T_e, d_model), oldest turn first -> per target a list of (M,
        d_model) token tensors, same order."""
        rows, qpos = [], []
        for turns in seqs:
            parts, pos, off = [], [], 0
            for x in turns:
                sq, p = self.interleave(self.inp(x))
                parts.append(sq)
                pos.append([off + j for j in p])
                off += len(sq)
            rows.append(torch.cat(parts) if parts else self._ref.new_zeros(0, self._ref.shape[1]))
            qpos.append(pos)
        lens = torch.tensor([len(r) for r in rows], device=self._ref.device)
        L = max(int(lens.max()) if len(rows) else 0, 1)
        X = self._ref.new_zeros(len(rows), L, self._ref.shape[1])
        for i, r in enumerate(rows):
            X[i, :len(r)] = r
        ar = torch.arange(L, device=X.device).unsqueeze(0)
        rev = torch.where(ar < lens.unsqueeze(1), lens.unsqueeze(1) - 1 - ar, ar)    # reverse inside each length
        idx = rev.unsqueeze(-1).expand(-1, -1, X.shape[-1])
        for f, b, ln in zip(self.fwd, self.bwd, self.norms):
            h = ln(X)
            X = X + f(h) + b(h.gather(1, idx)).gather(1, idx)       # padding stays after the real positions
        X = self.out(self.final(X))
        return [[X[i, p] for p in pos] for i, pos in enumerate(qpos)]


class Memory(nn.Module):
    def __init__(self, mix, adapter, d_model=768, state="mamba", use_bank=True, bank_cap=None, n_persistent=4,
                 max_dist=64, content="video", text_embed=None, text_dim=None, entry_dropout=0.0, encoder=None,
                 mem_chunk_frames=32000, n_queries=1, entry_mode="pool", merge_tokens=None, raw_turns=2,
                 compress_tokens=8, compressor_dim=256, compressor_layers=1, compressor_impl="torch",
                 compressor_input="adapter", retrieve_k=2, retrieve_window=60, retrieve_signer_mean=True, raw_drop=0.0, entry_text=False,
                 entry_text_max_tokens=128, slots_file=None, slot_tokens=8, rel_marker=True,
                 dist_marker=True, entry_frames=True, pick_drop=0.0, **core_kw):
        super().__init__()
        if not use_bank and state == "none":
            raise ValueError("bank and state both off: use memory 'none' instead")
        if content not in ("video", "video+text", "text"):
            raise ValueError(f"unknown memory content {content}")
        if content != "video" and text_embed is None:
            raise ValueError("text memory needs the decoder's token embedding (text_embed)")
        self.mix, self.adapter = mix, adapter
        self.encoder = encoder              # SHuBERT on stream inputs (shared with the current clip; not owned here)
        self.mem_chunk_frames = mem_chunk_frames
        self.content = content
        self.text_embed = text_embed                               # the decoder's embedding layer (not owned here)
        # vectors per earlier turn (video content); text content keeps one pooled vector per turn
        self.n_queries = n_queries if content != "text" else 1
        self.pool = AttnPool(d_model, self.n_queries)
        # entry_mode "merge" (2026-12-18): no pooling, an earlier turn's frames in order (merge_tokens M: merged down to
        # M by similarity; None = all frames). Its tokens look like video frames (video type marker in the translator)
        # plus learned self/partner and distance markers that start at zero (so at first: a longer video).
        # entry_mode "hybrid" (user, 2026-12-19): the raw_turns nearest turns as raw frames (as "merge" with all
        # frames); every OLDER turn compressed to compress_tokens tokens by FrameCompressor (Mamba over frames).
        # entry_mode "retrieve" (user, 2026-12-21): the raw_turns nearest turns + the retrieve_k OLDER turns most
        # similar to the current clip, all as raw frames, in time order with their true distance and self/partner
        # markers. The picks are made at every step with the CURRENT SHuBERT (no gradient; mean of its layers, as in
        # eval/retrieval_check.py): best cosine between retrieve_window-frame windows of the clip and of each older
        # turn, after subtracting each signer's mean (retrieve_signer_mean; worked out from the target's own earlier
        # turns, so no later unit is used). Picking gets no gradient; the picked turns go through the layer mix and
        # adapter as every raw turn.
        # entry_mode "slots" (user, 2026-12-23, ICAE-style): the raw_turns nearest turns as raw frames (as retrieve, through
        # the current SHuBERT, layer mix and adapter); EVERY older turn as the saved memory slots of its units
        # (slot_tokens per unit, features/make_slots.py, read from slots_file), oldest first, each with its own
        # zero-initialised self/partner and distance markers; no type marker on the slots (the decoder read them
        # without one in step 2). The slots are fixed (the encoder is frozen in step 3).
        if entry_mode not in ("pool", "merge", "hybrid", "retrieve", "slots"):
            raise ValueError(f"unknown entry_mode {entry_mode}")
        if entry_mode != "pool" and content != "video":
            raise ValueError(f"entry_mode '{entry_mode}' is for video memory only")
        self.entry_mode, self.merge_tokens = entry_mode, merge_tokens
        self.raw_turns, self.compress_tokens = raw_turns, compress_tokens
        # compressor_input "encoder" (user 2026-12-20, BIMBA): Mamba reads the SHuBERT layer-mix frames (768) of the
        # older turns and its kept query outputs go through the SAME adapter as the raw frames (no extra projections).
        # "adapter": the 2026-12-19 version (adapter output -> compressor_dim -> back), for runs trained with it.
        if compressor_input not in ("adapter", "encoder"):
            raise ValueError(f"unknown compressor_input {compressor_input}")
        self.compressor_input = compressor_input
        self.retrieve_k, self.retrieve_window, self.retrieve_signer_mean = retrieve_k, retrieve_window, retrieve_signer_mean
        # raw_drop (user, 2026-12-21: "active = 0" sometimes): in TRAINING, each target loses BOTH of its raw_turns
        # nearest turns with probability raw_drop, so its memory is only the retrieved older turns and the model must
        # use them. The picks are made first, with all turns (same picks as without the drop). Valid/test: no drop.
        self.raw_drop = raw_drop
        # entry_text (user, 2026-12-22: video-text memory): each kept entry = [label words][its frames][its English],
        # e.g. 'Partner, 14 turns ago:' [frames] ' Signed: "We moved to Austin."' - real decoder word embeddings (frozen),
        # no type marker on the words; the learned self/partner and distance markers are NOT added (the labels say it)
        self.entry_text, self.entry_text_max_tokens = entry_text, entry_text_max_tokens
        if entry_text and (entry_mode != "retrieve" or text_embed is None):
            raise ValueError("entry_text is built for entry_mode 'retrieve' and needs the decoder's word embedding")
        if raw_drop and entry_mode != "retrieve":
            raise ValueError("raw_drop is only built for entry_mode 'retrieve'")
        # entry_frames False (user 2026-12-25, ablation 4.8 text-only memory, option i): the memory turns are picked
        # exactly as the main model picks them (by video, through SHuBERT), but each kept turn is given only as its
        # label + English words ('Partner, 14 turns ago: Signed: "..."'), without its frames. Needs entry_text.
        self.entry_frames = entry_frames
        if not entry_frames and not entry_text:
            raise ValueError("entry_frames False (text-only memory) needs entry_text (the label and English words)")
        # pick_drop (user 2026-12-25, ablation 7.6, 'after picking'): in TRAINING, each kept turn (nearest or retrieved)
        # is hidden with probability pick_drop AFTER the picks are made with all turns, so the picks never change; only
        # fewer of them reach the model. Valid/test: no drop.
        self.pick_drop = pick_drop
        # shuffle_order (user 2026-12-26, test-time check 5.3; never in training, set by eval/evaluate.py
        # --shuffle_order): the kept turns are put in a random order (never the true one when there are >= 2).
        #   'order'          each turn keeps its OWN true self/partner and distance markers (only its position moves)
        #   'order_markers'  the markers stay with the positions, so a moved turn is told the wrong distance
        self.shuffle_order = None
        self._shuffle_gen = None
        if pick_drop and entry_mode != "retrieve":
            raise ValueError("pick_drop is only built for entry_mode 'retrieve'")
        if entry_mode == "retrieve" and bank_cap:
            raise ValueError("entry_mode 'retrieve' keeps raw_turns + retrieve_k entries; bank_cap is not used")
        if entry_mode == "hybrid":
            enc = compressor_input == "encoder"
            d_in = adapter.net[0].normalized_shape[0] if enc else d_model        # 768 = SHuBERT width
            self.compressor = FrameCompressor(d_in, compressor_dim, compress_tokens, compressor_layers,
                                              core_kw.get("mamba_d_state", 16), compressor_impl, bimba=enc)
        if entry_mode == "slots" and not slots_file:
            raise ValueError("entry_mode 'slots' needs slots_file (features/make_slots.py)")
        self.slots_file, self.slot_tokens, self._slot_bank, self.slots_missing = slots_file, slot_tokens, None, 0
        if entry_mode in ("merge", "hybrid", "retrieve", "slots"):
            self.merge_rel = nn.Embedding(2, d_model)
            self.merge_dist = nn.Embedding(max_dist, d_model)
            nn.init.zeros_(self.merge_rel.weight)
            nn.init.zeros_(self.merge_dist.weight)
        if content != "video":
            self.text_in = nn.Linear(text_dim or d_model, d_model)
            self.text_pool = AttnPool(d_model)
        self.rel = nn.Embedding(2, d_model)
        self.dist = nn.Embedding(max_dist, d_model)
        self.max_dist, self.use_bank, self.bank_cap, self.state_kind = max_dist, use_bank, bank_cap, state
        self.entry_dropout = entry_dropout
        # rel_marker False (user 2026-12-24, ablation 4.3): the self/partner marker is left out of the memory input, so
        # the model is not told who signed each turn; retrieval still uses who signed (each signer's mean removed)
        self.rel_marker = rel_marker
        # dist_marker False (user 2026-12-24, ablation 4.4 time pieces): no 'how many turns / pieces ago' marker either
        self.dist_marker = dist_marker
        self.norm = nn.LayerNorm(d_model)
        self.core = None if state == "none" else make_core(state, d_model, **core_kw)
        self.persistent = nn.Parameter(torch.randn(n_persistent, d_model) * 0.02) if n_persistent else None
        self.d_model = d_model
        self._amp = (False, torch.bfloat16)                        # caller's autocast, set in forward()

    def __setattr__(self, name, value):
        if name in ("text_embed", "encoder"):                      # keep a plain reference, not a submodule
            object.__setattr__(self, name, value)
        else:
            super().__setattr__(name, value)

    @torch.no_grad()
    def unit_layers(self, units):
        """Memory units' stream inputs -> SHuBERT layers per unit [(L, T_u, D)], with the CURRENT SHuBERT, without
        learning from them (no gradient) and without dropout. Units are run in chunks of similar length."""
        enc = self.encoder
        dev = next(enc.parameters()).device
        was_training = enc.training
        enc.eval()
        order = sorted(range(len(units)), key=lambda i: units[i]["face"].shape[0])
        out = [None] * len(units)
        i = 0
        while i < len(order):
            chunk, longest = [], 0
            while i < len(order):
                T = units[order[i]]["face"].shape[0]
                if chunk and max(longest, T) * (len(chunk) + 1) > self.mem_chunk_frames:
                    break
                chunk.append(order[i])
                longest = max(longest, T)
                i += 1
            n = len(chunk)
            x = {k: torch.zeros(n, longest, units[chunk[0]][k].shape[-1], device=dev) for k in STREAM_KEYS}
            mask = torch.zeros(n, longest, dtype=torch.bool, device=dev)
            for j, u in enumerate(chunk):
                T = units[u]["face"].shape[0]
                for k in STREAM_KEYS:
                    x[k][j, :T] = units[u][k].to(dev, torch.float32)
                mask[j, :T] = True
            # SHuBERT itself runs under the caller's autocast (bf16 on the GPU); the rest of the memory is fp32
            with torch.autocast(dev.type, dtype=self._amp[1], enabled=self._amp[0]):
                y = enc(x["face"], x["left_hand"], x["right_hand"], x["body"], mask)      # (n, L, T, D)
            for j, u in enumerate(chunk):
                out[u] = y[j, :, :units[u]["face"].shape[0]]
        enc.train(was_training)
        return out

    def frame_entries(self, units, unit_entry, n_entries):
        """Memory read through SHuBERT (decision 2026-12-14): all frames of an entry's units -> layer mix + adapter
        (trainable, shared with the current clip) -> attention over all frames -> one vector per entry."""
        dev = unit_entry.device
        if not units:
            if self.entry_mode == "merge":                             # no frames: one masked token per entry
                return (torch.zeros(n_entries, 1, self.d_model, device=dev),
                        torch.zeros(n_entries, 1, dtype=torch.bool, device=dev))
            return torch.zeros(n_entries, self.d_model, device=dev), None
        layers = self.unit_layers(units)
        X = torch.cat(layers, dim=1).float()                                   # (L, F, D), entry by entry
        seg = torch.cat([torch.full((l.shape[1],), int(e), dtype=torch.long, device=dev)
                         for l, e in zip(layers, unit_entry.tolist())])
        y = self.adapter(self.mix(X.unsqueeze(0)))[0]                          # (F, d)
        if self.entry_mode == "merge":
            return merge_segments(y, seg, n_entries, self.merge_tokens)       # tokens (n, L, d), mask (n, L)
        return segment_pool(self.pool, y, seg, n_entries)

    def hybrid_entries(self, mem_mask, rel, dist, units, unit_entry):
        """entry_mode hybrid -> dict: bank (B, N, d) farthest -> nearest [older: M tokens each][recent: frames each],
        bank_mask (B, N), codes / is_frame (per bank position), entry_vectors (B, E, d) (mean of an entry's tokens),
        older_tokens (B, E, M, d) + older_mask (B, E, M) (compressed entries only; used by the reconstruction loss)."""
        B, E = mem_mask.shape
        dev, d, M = mem_mask.device, self.d_model, self.compress_tokens
        R = min(self.raw_turns, E)
        marker = self._rel_mark(rel) + self._dist_mark(dist)      # (B, E, d)
        if units:
            layers = self.unit_layers(units)
            X = torch.cat(layers, dim=1).float()
            seg = torch.cat([torch.full((l.shape[1],), int(e), dtype=torch.long, device=dev)
                             for l, e in zip(layers, unit_entry.tolist())])
            xm = self.mix(X.unsqueeze(0))[0]                       # (frames, 768) SHuBERT layer mix
            sizes = torch.bincount(seg, minlength=B * E).tolist()
            parts = list(torch.split(self.adapter(xm), sizes))     # (frames, d) per entry: raw turns
            enc_parts = list(torch.split(xm, sizes)) if self.compressor_input == "encoder" else parts
        else:
            parts = [torch.zeros(0, d, device=dev)] * (B * E)
            enc_parts = parts
        real = mem_mask.tolist()
        Lr = max([parts[b * E + e].shape[0] for b in range(B) for e in range(R) if real[b][e]] + [1])
        raw = torch.zeros(B, R, Lr, d, device=dev)
        rmask = torch.zeros(B, R, Lr, dtype=torch.bool, device=dev)
        for b in range(B):
            for e in range(R):
                x = parts[b * E + e]
                if real[b][e] and len(x):
                    raw[b, e, :len(x)] = x
                    rmask[b, e, :len(x)] = True
        raw = (raw + marker[:, :R].unsqueeze(2)) * rmask.unsqueeze(-1)
        older = torch.zeros(B, E, M, d, device=dev)
        omask = torch.zeros(B, E, M, dtype=torch.bool, device=dev)
        order = [[e for e in range(E - 1, R - 1, -1) if real[b][e] and len(parts[b * E + e])] for b in range(B)]
        if any(order):
            out = self.compressor([[enc_parts[b * E + e] for e in order[b]] for b in range(B)])
            for b in range(B):
                for e, t in zip(order[b], out[b]):
                    if self.compressor_input == "encoder":
                        t = self.adapter(t)                        # (M, 768) -> (M, d): same adapter as raw frames
                    older[b, e] = t + marker[b, e]
                    omask[b, e] = True
        w_raw = rmask.unsqueeze(-1).float()
        vec = (older * omask.unsqueeze(-1)).sum(2) / omask.sum(2, keepdim=True).clamp(min=1)
        vec = torch.cat([(raw * w_raw).sum(2) / w_raw.sum(2).clamp(min=1), vec[:, R:]], 1)
        bank = torch.cat([older[:, R:].flip(1).reshape(B, -1, d), raw.flip(1).reshape(B, -1, d)], 1)
        bmask = torch.cat([omask[:, R:].flip(1).reshape(B, -1), rmask.flip(1).reshape(B, -1)], 1)
        codes = [e for e in range(E - 1, R - 1, -1) for _ in range(M)] + [e for e in range(R - 1, -1, -1) for _ in range(Lr)]
        return dict(bank=bank, bank_mask=bmask, codes=codes, is_frame=[False] * ((E - R) * M) + [True] * (R * Lr),
                    entry_vectors=vec, older_tokens=older, older_mask=omask)

    @staticmethod
    def _windows(x, w):
        """(T, D) -> (n, D) unit-length means of consecutive w-frame windows (the last one takes the rest), as
        eval/retrieval_check.windows."""
        n = max(1, x.shape[0] // w)
        sizes = [w] * (n - 1) + [x.shape[0] - w * (n - 1)]
        m = torch.stack([c.mean(0) for c in torch.split(x, sizes)])
        return m / (m.norm(dim=-1, keepdim=True) + 1e-8)

    def _dist_mark(self, dist):
        """Distance marker per entry (B, E, d); zeros when dist_marker is off (ablation 4.4)."""
        m = self.merge_dist(dist.clamp(max=self.max_dist - 1))
        return m if self.dist_marker else torch.zeros_like(m)

    def _rel_mark(self, rel):
        """Self/partner marker per entry (B, E, d); zeros when rel_marker is off (ablation 4.3)."""
        m = self.merge_rel(rel)
        return m if self.rel_marker else torch.zeros_like(m)

    @torch.no_grad()
    def retrieve_picks(self, mem_mask, rel, unit_frames, unit_entry, query):
        """-> per target the kept entry indices, nearest first: the raw_turns nearest real entries + the retrieve_k
        older ones whose best window cosine with the clip is highest. unit_frames: (T_u, D) per memory unit (mean of the
        SHuBERT layers); unit_entry: entry slot (b * E + e) per unit; query: (T, D) per target, same features."""
        B, E = mem_mask.shape
        R, k, w = self.raw_turns, self.retrieve_k, self.retrieve_window
        ent = unit_entry.tolist()
        by_entry = {}
        for x, slot in zip(unit_frames, ent):
            by_entry.setdefault(slot, []).append(x)
        real = mem_mask.tolist()
        out = []
        for b in range(B):
            have = [e for e in range(E) if real[b][e] and (b * E + e) in by_entry]
            near, older = [e for e in have if e < R], [e for e in have if e >= R]
            if len(older) > k:
                mean = {}
                if self.retrieve_signer_mean:                     # each signer's mean over its earlier units
                    for r in (0, 1):
                        us = [x.mean(0) for e in have if int(rel[b, e]) == r for x in by_entry[b * E + e]]
                        if us:
                            mean[r] = torch.stack(us).mean(0)
                q = query[b] - mean[0] if 0 in mean else query[b]       # the clip is the target's own signer (self)
                qw = self._windows(q, w)
                score = []
                for e in older:
                    x = torch.cat(by_entry[b * E + e])
                    r = int(rel[b, e])
                    xw = self._windows(x - mean[r] if r in mean else x, w)
                    score.append(float((qw @ xw.T).max()))
                older = sorted(sorted(range(len(older)), key=lambda j: -score[j])[:k])
                older = [[e for e in have if e >= R][j] for j in older]
            out.append(sorted(near + older))
        return out

    def _shuffled(self, picks):
        """-> (placed, mark_of): per target the kept entries in position order (position 0 = next to the clip) and,
        per position, the entry whose self/partner + distance markers it gets. Without shuffle_order (training and
        normal evaluation) both are the picks (nearest first). With it (eval only): a random order that differs from
        the true one whenever there are >= 2 turns; markers stay with each turn ('order') or with each position
        ('order_markers'). Seeded once, so a run is repeatable."""
        if not self.shuffle_order:
            return picks, picks
        if self.training:
            raise RuntimeError("shuffle_order is a test-time check only")
        if self.shuffle_order not in ("order", "order_markers"):
            raise ValueError(f"shuffle_order must be 'order' or 'order_markers', not {self.shuffle_order!r}")
        if self.entry_text:
            raise ValueError("shuffle_order is not built for video-text memory (its labels hold the distance)")
        if self._shuffle_gen is None:
            self._shuffle_gen = torch.Generator().manual_seed(0)
        placed = []
        for p in picks:
            q = list(p)
            while len(p) > 1 and q == list(p):
                q = [p[i] for i in torch.randperm(len(p), generator=self._shuffle_gen).tolist()]
            placed.append(q)
        return placed, (placed if self.shuffle_order == "order" else picks)

    def retrieve_entries(self, mem_mask, rel, dist, units, unit_entry, query_units, drop_raw=None, pre=None, post=None):
        """entry_mode retrieve -> dict as hybrid_entries: bank (B, N, d) farthest -> nearest, the kept entries' frames
        each (raw, + their own self/partner and distance markers); codes = rank of the kept entry (0 = nearest kept);
        entry_vectors / entry_mask over the E entries (only kept entries are real); picks (kept entry indices)."""
        B, E = mem_mask.shape
        dev, d = mem_mask.device, self.d_model
        ent = unit_entry.tolist()
        force = getattr(self, "_force_picks", None)        # ranking loss: 2nd pass with given picks, same SHuBERT layers
        if force is not None:
            layers, picks = self._layer_cache, force
        else:
            layers = self.unit_layers(units) if units else []
            q_layers = self.unit_layers(query_units)
            given = getattr(self, "given_picks", None)         # evaluation: the picks of another pass (2026-12-30)
            picks = [list(p) for p in given] if given is not None and not self.training else \
                self.retrieve_picks(mem_mask, rel, [l.float().mean(0) for l in layers], unit_entry,
                                    [l.float().mean(0) for l in q_layers])
            if getattr(self, "_keep_layers", False) and self.training:   # only for the training ranking loss
                self._layer_cache = layers
        if drop_raw is not None:                         # raw_drop: these targets keep only their retrieved older turns
            picks = [[e for e in p if e >= self.raw_turns] if d else p for p, d in zip(picks, drop_raw.tolist())]
        if self.training and self.pick_drop > 0 and force is None:   # pick_drop: hide kept turns AFTER picking
            picks = [[e for e in p if float(torch.rand(())) >= self.pick_drop] for p in picks]
        marker = self._rel_mark(rel) + self._dist_mark(dist)      # (B, E, d)
        S = max([len(p) for p in picks] + [1])
        placed, mark_of = self._shuffled(picks)               # position order and whose markers each position gets
        chosen = [(b, e) for b in range(B) for e in picks[b]]
        # the summary core (state) reads one vector per EARLIER TURN, all of them, not only the kept ones
        others = []
        if self.core is not None:
            real = mem_mask.tolist()
            kept = set(chosen)
            others = [(b, e) for b in range(B) for e in range(E) if real[b][e] and (b, e) not in kept
                      and any(s == b * E + e for s in ent)]
        chosen = [(b, e) for b in range(B) for e in placed[b]]      # frames in position order (= picks unless shuffled)
        need = (chosen if self.entry_frames else []) + others
        frames = [torch.cat([l for l, s in zip(layers, ent) if s == b * E + e], dim=1) for b, e in need]
        parts = []
        if frames:
            X = torch.cat(frames, dim=1).float()                                   # (L, F, D)
            parts = list(torch.split(self.adapter(self.mix(X.unsqueeze(0)))[0], [f.shape[1] for f in frames]))
        other_parts = parts[len(need) - len(others):]
        parts = parts[:len(need) - len(others)]
        seqs, kinds = [], []                                 # kind per position: 1 frame, 0 word (video-text memory)
        if self.entry_text:
            pre_e, post_e = self.text_embed(pre[0]).float(), self.text_embed(post[0]).float()   # (B, E, L, d)
        i = 0
        for b in range(B):
            for j, e in enumerate(placed[b]):
                if self.entry_frames:
                    x, k = parts[i], [1] * len(parts[i])
                    i += 1
                else:                                        # text-only memory: no frames, only the words below
                    x, k = torch.zeros(0, d, device=dev), []
                if self.entry_text:
                    a, z = pre_e[b, e][pre[1][b, e]], post_e[b, e][post[1][b, e]]
                    x = torch.cat([a, x, z])
                    k = [0] * len(a) + k + [0] * len(z)
                else:
                    x = x + marker[b, mark_of[b][j]]
                seqs.append(x)
                kinds.append(k)
        Lr = max([len(x) for x in seqs] + [1])
        raw = torch.zeros(B, S, Lr, d, device=dev)
        rmask = torch.zeros(B, S, Lr, dtype=torch.bool, device=dev)
        rkind = torch.ones(B, S, Lr, dtype=torch.long, device=dev)
        keep = torch.zeros(B, E, dtype=torch.bool, device=dev)
        vec = torch.zeros(B, E, d, device=dev)
        i = 0
        for b in range(B):
            for j, e in enumerate(placed[b]):
                x = seqs[i]
                raw[b, j, :len(x)] = x
                rmask[b, j, :len(x)] = True
                rkind[b, j, :len(x)] = torch.tensor(kinds[i], device=dev)
                keep[b, e] = True
                vec[b, e] = x.mean(0)
                i += 1
        bank = raw.flip(1).reshape(B, -1, d)                 # farthest kept entry first, nearest next to the video
        bmask = rmask.flip(1).reshape(B, -1)
        codes = [j for j in range(S - 1, -1, -1) for _ in range(Lr)]
        out = dict(bank=bank, bank_mask=bmask, codes=codes, is_frame=[True] * (S * Lr), entry_vectors=vec,
                   entry_mask=keep, picks=placed, bank_kind=rkind.flip(1).reshape(B, -1))
        if self.core is not None:                            # every earlier turn: mean of its frames + its markers
            allv = vec.clone()
            for (b, e), x in zip(others, other_parts):
                allv[b, e] = (x + marker[b, e]).mean(0)
            out["all_vectors"] = allv
        return out

    def slot_bank(self):
        """{unit id: (slot_tokens, d) slots}, read once from slots_file."""
        if self._slot_bank is None:
            bank = torch.load(self.slots_file, map_location="cpu", weights_only=False)
            if bank.get("__fake__") and os.environ.get("ECHO_ALLOW_FAKE_SLOTS") != "1":
                raise SystemExit(f"{self.slots_file} holds RANDOM slots (make_slots.py --fake, for the GPU memory check "
                                 f"only): run features/make_slots.py on the step-2 run first")
            object.__setattr__(self, "_slot_bank", bank)
        return self._slot_bank

    def slots_entries(self, mem_mask, rel, dist, units, unit_entry, unit_ids):
        """entry_mode slots -> dict as hybrid_entries: bank (B, N, d) farthest -> nearest [older entries: the slots of
        their units][nearest raw_turns entries: their frames]; codes / is_frame / bank_kind (0 slot, 1 frame) per bank
        position; entry_vectors (B, E, d) (mean of an entry's tokens) and entry_mask (entries with any token)."""
        B, E = mem_mask.shape
        dev, d = mem_mask.device, self.d_model
        R = min(self.raw_turns, E)
        marker = self._rel_mark(rel) + self._dist_mark(dist)      # (B, E, d)
        ent = unit_entry.tolist()
        real = mem_mask.tolist()
        raw_i = [i for i, slot in enumerate(ent) if slot % E < R and real[slot // E][slot % E]]
        toks = {}                                                  # entry slot -> list of token tensors, time order
        if raw_i:
            layers = self.unit_layers([units[i] for i in raw_i])  # SHuBERT only on the nearest turns' units
            X = torch.cat(layers, dim=1).float()
            ys = torch.split(self.adapter(self.mix(X.unsqueeze(0)))[0], [l.shape[1] for l in layers])
            for i, y in zip(raw_i, ys):
                toks.setdefault(ent[i], []).append(y)
        bank = self.slot_bank()
        for i, slot in enumerate(ent):
            b, e = divmod(slot, E)
            if e < R or not real[b][e]:
                continue
            s = bank.get(unit_ids[i]) if unit_ids[i] is not None else None
            if s is None:
                self.slots_missing += 1
                continue
            toks.setdefault(slot, []).append(s.to(dev, torch.float32))
        seq = {slot: torch.cat(v) + marker[slot // E, slot % E] for slot, v in toks.items()}
        Lo = max([len(x) for sl, x in seq.items() if sl % E >= R] + [1])
        Lr = max([len(x) for sl, x in seq.items() if sl % E < R] + [1])
        older = torch.zeros(B, max(E - R, 0), Lo, d, device=dev)
        omask = torch.zeros(B, max(E - R, 0), Lo, dtype=torch.bool, device=dev)
        raw = torch.zeros(B, R, Lr, d, device=dev)
        rmask = torch.zeros(B, R, Lr, dtype=torch.bool, device=dev)
        vec = torch.zeros(B, E, d, device=dev)
        keep = torch.zeros(B, E, dtype=torch.bool, device=dev)
        for slot, x in seq.items():
            b, e = divmod(slot, E)
            if e < R:
                raw[b, e, :len(x)], rmask[b, e, :len(x)] = x, True
            else:
                older[b, e - R, :len(x)], omask[b, e - R, :len(x)] = x, True
            vec[b, e], keep[b, e] = x.mean(0), True
        bank_t = torch.cat([older.flip(1).reshape(B, -1, d), raw.flip(1).reshape(B, -1, d)], 1)
        bmask = torch.cat([omask.flip(1).reshape(B, -1), rmask.flip(1).reshape(B, -1)], 1)
        n_old = max(E - R, 0) * Lo
        codes = [e for e in range(E - 1, R - 1, -1) for _ in range(Lo)] + [e for e in range(R - 1, -1, -1) for _ in range(Lr)]
        kind = torch.tensor([0] * n_old + [1] * (R * Lr), dtype=torch.long, device=dev).unsqueeze(0).expand(B, -1)
        return dict(bank=bank_t, bank_mask=bmask, codes=codes, is_frame=[False] * n_old + [True] * (R * Lr),
                    bank_kind=kind, entry_vectors=vec, entry_mask=keep)

    def entries(self, mem, piece_mask, mem_mask, rel, dist, text_ids=None, text_mask=None, units=None,
                unit_entry=None):
        """-> tokens (B, E, L, d), token mask (B, E, L), piece attention. L = K queries (pool) or merged frames."""
        B, E = mem_mask.shape
        if self.entry_mode == "merge":
            if units is None:
                raise ValueError("entry_mode 'merge' needs the stream files (memory read through SHuBERT)")
            tok, tm = self.frame_entries(units, unit_entry.to(mem_mask.device), B * E)
            L = tok.shape[1]
            tok, tm = tok.reshape(B, E, L, -1), tm.reshape(B, E, L) & mem_mask.unsqueeze(-1)
            tok = tok + (self._rel_mark(rel) + self._dist_mark(dist)).unsqueeze(2)
            return tok * tm.unsqueeze(-1), tm, None
        K = self.n_queries
        v = torch.zeros(B, E, K, self.d_model, device=mem_mask.device)    # K vectors per entry (K = 1: one)
        attn = None
        if self.content in ("video", "video+text") and units is not None:
            pv, attn = self.frame_entries(units, unit_entry.to(mem_mask.device), B * E)
            v = v + pv.reshape(B, E, K, -1).to(v.dtype)
        elif self.content in ("video", "video+text"):
            L, P, D = mem.shape[2:]
            x = self.adapter(self.mix(mem.reshape(B * E, L, P, D)))           # (B*E, P, d)
            pv, attn = self.pool(x, piece_mask.reshape(B * E, P))
            v = v + pv.reshape(B, E, K, -1)
            attn = attn.reshape(B, E, -1, P).mean(2)                          # (B, E, P): mean over the queries
        if self.content in ("video+text", "text"):
            if text_ids is None:
                raise ValueError(f"memory content '{self.content}' needs mem_text_ids in the batch")
            Lt = text_ids.shape[-1]
            t = self.text_in(self.text_embed(text_ids.reshape(B * E, Lt)).float())
            pt, _ = self.text_pool(t, text_mask.reshape(B * E, Lt))
            v = v + pt.reshape(B, E, 1, -1)
        v = v + (self.rel(rel) + self.dist(dist.clamp(max=self.max_dist - 1))).unsqueeze(2)
        return self.norm(v) * mem_mask[:, :, None, None], mem_mask.unsqueeze(-1).expand(-1, -1, K), attn

    def forward(self, mem_mask, rel, dist, mem=None, mem_piece_mask=None, mem_text_ids=None, mem_text_mask=None,
                mem_units=None, mem_unit_entry=None, query_units=None, mem_pre=None, mem_post=None, mem_unit_ids=None, **_):
        """The memory runs in fp32 with autocast switched off (bf16 autocast mixed fp32 and bf16 tensors inside the
        memory, 2026-12-16); only SHuBERT over the memory units keeps the caller's autocast (unit_layers)."""
        t = mem_mask.device.type
        self._amp = (torch.is_autocast_enabled(t), torch.get_autocast_dtype(t))
        with torch.autocast(t, enabled=False):
            return self._forward(mem_mask, rel, dist, None if mem is None else mem.float(), mem_piece_mask,
                                 mem_text_ids, mem_text_mask, mem_units, mem_unit_entry, query_units, mem_pre, mem_post,
                                 mem_unit_ids)

    def _forward(self, mem_mask, rel, dist, mem, mem_piece_mask, mem_text_ids, mem_text_mask, mem_units,
                 mem_unit_entry, query_units=None, mem_pre=None, mem_post=None, mem_unit_ids=None):
        B = mem_mask.shape[0]
        dev = mem_mask.device
        info = {}
        tokens, masks = [], []
        if self.persistent is not None:
            tokens.append(self.persistent.unsqueeze(0).expand(B, -1, -1))
            masks.append(torch.ones(B, self.persistent.shape[0], dtype=torch.bool, device=dev))
        if mem_mask.shape[1] > 0:
            if self.training and self.entry_dropout > 0:
                mem_mask = mem_mask & (torch.rand(mem_mask.shape, device=dev) >= self.entry_dropout)
            if self.entry_mode == "retrieve":
                if mem_units is None or query_units is None:
                    raise ValueError("entry_mode 'retrieve' needs the stream files (memory and clip read through SHuBERT)")
                drop = None
                if self.training and self.raw_drop > 0:
                    drop = torch.rand(mem_mask.shape[0]) < self.raw_drop
                if self.entry_text and (mem_pre is None or mem_post is None):
                    raise ValueError("entry_text needs the label / English word ids (mem_pre, mem_post)")
                hy = self.retrieve_entries(mem_mask, rel, dist, mem_units, mem_unit_entry.to(dev), query_units, drop,
                                           mem_pre, mem_post)
                v = hy["entry_vectors"]
                info.update(piece_attn=None, entry_vectors=v, entry_mask=hy["entry_mask"], bank_codes=hy["codes"],
                            bank_is_frame=hy["is_frame"], retrieved=hy["picks"], bank_kind=hy["bank_kind"])
                v = hy.get("all_vectors", v)               # the summary core reads every earlier turn
            elif self.entry_mode == "slots":
                if mem_units is None or mem_unit_ids is None:
                    raise ValueError("entry_mode 'slots' needs the stream files and the memory unit ids")
                hy = self.slots_entries(mem_mask, rel, dist, mem_units, mem_unit_entry.to(dev), mem_unit_ids)
                v = hy["entry_vectors"]
                info.update(piece_attn=None, entry_vectors=v, entry_mask=hy["entry_mask"], bank_codes=hy["codes"],
                            bank_is_frame=hy["is_frame"], bank_kind=hy["bank_kind"])
            elif self.entry_mode == "hybrid":
                if mem_units is None:
                    raise ValueError("entry_mode 'hybrid' needs the stream files (memory read through SHuBERT)")
                hy = self.hybrid_entries(mem_mask, rel, dist, mem_units, mem_unit_entry)
                v = hy["entry_vectors"]
                info.update(piece_attn=None, entry_vectors=v, entry_mask=mem_mask, entry_tokens=hy["older_tokens"],
                            entry_token_mask=hy["older_mask"], bank_codes=hy["codes"], bank_is_frame=hy["is_frame"])
            else:
                vk, tm, attn = self.entries(mem, mem_piece_mask, mem_mask, rel, dist, mem_text_ids, mem_text_mask,
                                            mem_units, mem_unit_entry)         # (B, E, L, d), (B, E, L)
                K = vk.shape[2]
                w = tm.unsqueeze(-1).to(vk.dtype)  # one vector per entry (mean of its tokens): state input, analyses
                v = (vk * w).sum(2) / w.sum(2).clamp(min=1)
                info.update(piece_attn=attn, entry_vectors=v, entry_mask=mem_mask, entry_tokens=vk,
                            entry_token_mask=tm, tokens_per_entry=K)
            if self.core is not None:
                E = v.shape[1]
                n = mem_mask.sum(1)
                order = mem_mask.long().cumsum(1) - 1                     # rank of each real entry, nearest = 0
                # oldest first, real entries at the start: position (n-1-rank)
                pos = torch.where(mem_mask, n.unsqueeze(1) - 1 - order, torch.full_like(order, E))
                u = torch.zeros(B, E + 1, v.shape[-1], device=dev, dtype=v.dtype)
                u.scatter_(1, pos.unsqueeze(-1).expand(-1, -1, v.shape[-1]), v)
                summary, extra = self.core(u[:, :E], n)
                tokens.append(summary.unsqueeze(1))
                masks.append((n > 0).unsqueeze(1))
                if "surprise" in extra:                                    # back to nearest-first entry order
                    s = torch.cat([extra["surprise"], extra["surprise"].new_zeros(B, 1)], 1)
                    info["surprise"] = s.gather(1, pos) * mem_mask
            if self.use_bank:
                keep = mem_mask.clone()
                if self.bank_cap:
                    keep &= (mem_mask.long().cumsum(1) <= self.bank_cap)    # nearest real entries first
                if self.entry_mode in ("retrieve", "slots"):
                    tokens.append(hy["bank"])
                    masks.append(hy["bank_mask"])
                elif self.entry_mode == "hybrid":
                    codes = torch.tensor(hy["codes"], dtype=torch.long, device=dev)
                    tokens.append(hy["bank"])
                    masks.append(hy["bank_mask"] & keep[:, codes] if len(codes) else hy["bank_mask"])
                else:
                    tokens.append(vk.flip(1).reshape(B, -1, vk.shape[-1]))  # farthest -> nearest (nearest next to video),
                    masks.append((keep.unsqueeze(-1) & tm).flip(1).reshape(B, -1))  # an entry's tokens side by side
        if not tokens:
            return torch.zeros(B, 0, self.d_model, device=dev), torch.zeros(B, 0, dtype=torch.bool, device=dev), info
        return torch.cat(tokens, 1), torch.cat(masks, 1), info
