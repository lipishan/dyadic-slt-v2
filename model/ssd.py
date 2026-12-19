"""Mamba-2 block in plain PyTorch (2026-12-19): no mamba_ssm needed (the server has no nvcc, and mamba_ssm imports
its compiled CUDA kernel on load). The selective scan uses the chunked "state space duality" algorithm of Mamba-2
(Dao & Gu 2024, "Transformers are SSMs", the minimal SSD reference): inside chunks of `chunk` steps the scan is a few
matrix multiplications, between chunks a short recurrence, so it runs fast on a GPU and autograd gives the backward.
Exact: equals the step-by-step recurrence (tests/test_memory_streams.py checks it).

Recurrence per head h (scalar decay, as in Mamba-2):  s_t = exp(a_t) s_{t-1} + B_t x_t^T,   y_t = C_t s_t.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def segsum(x):
    """x (..., T) -> (..., T, T): out[i, j] = sum_{j < k <= i} x_k for j <= i, -inf above the diagonal."""
    T = x.shape[-1]
    c = torch.cumsum(x, -1)
    out = c.unsqueeze(-1) - c.unsqueeze(-2)                        # c_i - c_j
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
    return out.masked_fill(~mask, float("-inf"))


def ssd_scan(x, a, B, C, chunk=64):
    """x (b, l, h, p), a (b, l, h) log decay (<= 0), B / C (b, l, h, n) -> y (b, l, h, p). l padded to a multiple of
    chunk inside (padding after the real steps cannot change them)."""
    b, l, h, p = x.shape
    pad = (-l) % chunk
    if pad:
        x, a, B, C = (F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad)) for t in (x, a, B, C))
    c = (l + pad) // chunk
    x, B, C = (t.reshape(b, c, chunk, h, -1) for t in (x, B, C))
    a = a.reshape(b, c, chunk, h).permute(0, 3, 1, 2)              # (b, h, c, chunk)
    a_cum = torch.cumsum(a, -1)
    L = torch.exp(segsum(a))                                       # (b, h, c, chunk, chunk)
    y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, L, x)          # inside each chunk
    decay = torch.exp(a_cum[..., -1:] - a_cum)                                    # (b, h, c, chunk)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay, x)                 # state at each chunk's end
    states = torch.cat([torch.zeros_like(states[:, :1]), states], 1)
    decay_chunk = torch.exp(segsum(F.pad(a_cum[..., -1], (1, 0))))                # (b, h, c+1, c+1)
    states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)[:, :-1]      # state entering each chunk
    y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, torch.exp(a_cum))
    return (y_diag + y_off).reshape(b, c * chunk, h, p)[:, :l]


def ssd_scan_ref(x, a, B, C):
    """Step-by-step recurrence (tests only)."""
    b, l, h, p = x.shape
    s = x.new_zeros(b, h, p, B.shape[-1])
    ys = []
    for t in range(l):
        s = torch.exp(a[:, t])[..., None, None] * s + x[:, t, :, :, None] * B[:, t, :, None, :]
        ys.append((s * C[:, t, :, None, :]).sum(-1))
    return torch.stack(ys, 1)


class Mamba2Block(nn.Module):
    """Mamba-2 block (in_proj -> causal depthwise conv + SiLU -> SSD scan + D skip -> gate with SiLU(z) -> RMS norm ->
    out_proj), one group of B/C shared by all heads. (b, l, d) -> (b, l, d), causal."""

    def __init__(self, d, d_state=16, expand=2, headdim=64, d_conv=4, chunk=64, dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        di = expand * d
        if di % headdim:
            headdim = di                                           # small models (tests): one head
        self.di, self.n, self.h, self.p, self.chunk = di, d_state, di // headdim, headdim, chunk
        self.in_proj = nn.Linear(d, 2 * di + 2 * d_state + self.h)
        self.conv = nn.Conv1d(di + 2 * d_state, di + 2 * d_state, d_conv, groups=di + 2 * d_state,
                              padding=d_conv - 1)
        dt = torch.exp(torch.rand(self.h) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))             # inverse softplus (as in Mamba)
        self.A_log = nn.Parameter(torch.log(torch.empty(self.h).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(self.h))
        self.norm = nn.RMSNorm(di) if hasattr(nn, "RMSNorm") else nn.LayerNorm(di)
        self.out_proj = nn.Linear(di, d)

    def forward(self, u, ref=False):
        b, l, _ = u.shape
        z, xBC, dt = torch.split(self.in_proj(u), [self.di, self.di + 2 * self.n, self.h], -1)
        xBC = F.silu(self.conv(xBC.transpose(1, 2))[..., :l].transpose(1, 2))
        x, Bm, Cm = torch.split(xBC, [self.di, self.n, self.n], -1)
        dt = F.softplus(dt + self.dt_bias)                                           # (b, l, h)
        a = -torch.exp(self.A_log) * dt                                              # log decay, <= 0
        x = x.reshape(b, l, self.h, self.p)
        Bh, Ch = (t.unsqueeze(2).expand(-1, -1, self.h, -1) for t in (Bm, Cm))
        xs = x * dt.unsqueeze(-1)
        y = ssd_scan_ref(xs, a, Bh, Ch) if ref else ssd_scan(xs, a, Bh, Ch, self.chunk)
        y = (y + x * self.D[:, None]).reshape(b, l, self.di)
        return self.out_proj(self.norm(y * F.silu(z)))
