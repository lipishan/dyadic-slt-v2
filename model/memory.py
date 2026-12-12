"""Interaction memory (decisions 2026-12-09/11/12): bank + compressed state + persistent tokens.

Input (from model/data.py collate): per earlier turn (entry) its compressed pieces (B, E, L, P, D), nearest turn first,
with self/partner (rel) and turn distance (dist; 0 = earlier units of the current turn).

1. Each piece goes through the SAME layer mix + adapter as the current video (shared, so memory and video live in
   one space).
2. Bank: a small learned attention over a turn's pieces -> one vector per turn, plus a self/partner embedding and a
   distance embedding. Only the nearest `bank_cap` turns are kept in the bank.
3. Compressed state: a running summary over ALL earlier turns (oldest -> newest), not capped. Core "gru" now;
   "mts" / "mamba" are named candidates still to build; "none" turns it off.
4. Persistent tokens (behrouz2024titans): `n_persistent` learned tokens, the same for every input, placed first.

Output: tokens (B, N, d_model) + mask (B, N) in the order [persistent][state][bank, farthest -> nearest], ready to put
before the current video in the decoder's prefix. Also `piece_attn` (B, E, P) for the attention analyses.
Ablations: bank only (state="none"), state only (use_bank=False), no persistent tokens (n_persistent=0), no memory
(the decoder simply gets no memory tokens).
"""
import torch
import torch.nn as nn


class AttnPool(nn.Module):
    """One learned query attends over a turn's pieces -> one vector."""

    def __init__(self, d):
        super().__init__()
        self.q = nn.Parameter(torch.randn(d) * d ** -0.5)
        self.k = nn.Linear(d, d)

    def forward(self, x, mask):                                   # x (N, P, d), mask (N, P)
        s = self.k(x) @ self.q / x.shape[-1] ** 0.5
        s = s.masked_fill(~mask, float("-inf"))
        a = torch.softmax(s, -1).nan_to_num(0.0)                 # rows with no pieces -> all zeros
        return (a.unsqueeze(-1) * x).sum(1), a


class Memory(nn.Module):
    def __init__(self, mix, adapter, d_model=768, state="gru", use_bank=True, bank_cap=None, n_persistent=4,
                 max_dist=64):
        super().__init__()
        if state not in ("gru", "none"):
            raise NotImplementedError(f"compressed state '{state}' is not built yet (built: gru, none)")
        if not use_bank and state == "none":
            raise ValueError("bank and state both off: use the no-memory setting instead")
        self.mix, self.adapter = mix, adapter
        self.pool = AttnPool(d_model)
        self.rel = nn.Embedding(2, d_model)
        self.dist = nn.Embedding(max_dist, d_model)
        self.max_dist, self.use_bank, self.bank_cap, self.state_kind = max_dist, use_bank, bank_cap, state
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True) if state == "gru" else None
        self.persistent = nn.Parameter(torch.randn(n_persistent, d_model) * 0.02) if n_persistent else None

    def entries(self, mem, piece_mask, mem_mask, rel, dist):
        B, E, L, P, D = mem.shape
        x = self.adapter(self.mix(mem.reshape(B * E, L, P, D)))           # (B*E, P, d)
        v, a = self.pool(x, piece_mask.reshape(B * E, P))
        v = v.reshape(B, E, -1) + self.rel(rel) + self.dist(dist.clamp(max=self.max_dist - 1))
        return self.norm(v) * mem_mask.unsqueeze(-1), a.reshape(B, E, P)

    def run_state(self, v, mem_mask):
        """GRU over the turns oldest -> newest; the final hidden state is the summary. Rows without memory -> 0."""
        B, E, d = v.shape
        n = mem_mask.sum(1)
        idx = (n.unsqueeze(1) - 1 - torch.arange(E, device=v.device)).clamp(min=0)   # reverse the valid part
        seq = v.gather(1, idx.unsqueeze(-1).expand(B, E, d))
        lengths = n.clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(seq, lengths, batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return h[-1] * (n > 0).unsqueeze(-1)

    def forward(self, mem, mem_piece_mask, mem_mask, rel, dist, **_):
        B = mem.shape[0]
        tokens, masks, piece_attn = [], [], None
        dev = mem.device
        if self.persistent is not None:
            tokens.append(self.persistent.unsqueeze(0).expand(B, -1, -1))
            masks.append(torch.ones(B, self.persistent.shape[0], dtype=torch.bool, device=dev))
        if mem.shape[1] > 0:
            v, piece_attn = self.entries(mem, mem_piece_mask, mem_mask, rel, dist)
            if self.gru is not None:
                tokens.append(self.run_state(v, mem_mask).unsqueeze(1))
                masks.append(mem_mask.any(1, keepdim=True))
            if self.use_bank:
                keep = mem_mask.clone()
                if self.bank_cap:
                    keep[:, self.bank_cap:] = False                         # nearest first in the lists
                tokens.append(v.flip(1))                                     # farthest -> nearest (nearest next to video)
                masks.append(keep.flip(1))
        if not tokens:
            d = self.norm.normalized_shape[0]
            return torch.zeros(B, 0, d, device=dev), torch.zeros(B, 0, dtype=torch.bool, device=dev), None
        return torch.cat(tokens, 1), torch.cat(masks, 1), piece_attn
