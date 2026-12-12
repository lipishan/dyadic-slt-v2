"""Compressed-state cores: fold the earlier turns (oldest -> newest) into one fixed-size summary.

Every core: forward(u (B, E, d) oldest first, valid part at the start; n (B,) number of real turns)
            -> (summary (B, d), extra dict). Rows with n = 0 give a zero summary.

  mts     multi-timescale selective state, copied from DyMem v1 (lipishan/dyadic-slt-memory, dyslt/memory.py,
          MultiTimescaleSSM): K banks with time constants 1, 2, 4, ... 64 turns, unit-gain updates.
  mamba   Mamba block (gu2023mamba): in_proj -> short causal depthwise conv -> SiLU -> selective SSM (input-dependent
          step size, B, C) -> gated by SiLU(z) -> out_proj; stacked `layers` times with residual + LayerNorm. The scan
          is pure PyTorch (sequences are tens of turns). impl="official" uses the mamba_ssm package (CUDA) instead.
          Based on DyMem v1's SelectiveSSM, plus the conv and the full-rank step size of the real Mamba block.
  gru     GRU (forget gates), as in DyMem v1.
  titans  neural long-term memory (behrouz2024titans): a small MLP whose weights are updated at every turn by a
          gradient step on an associative loss ||M(k) - v||^2, with momentum ("surprise") and a forget gate, all
          data-dependent. Read-out: M(q) for a learned query. extra["surprise"] = the loss per turn (RQ2 analysis).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def last_valid(y, n):
    """y (B, E, d), n (B,) -> y at position n-1 (zeros where n = 0)."""
    idx = (n - 1).clamp(min=0).view(-1, 1, 1).expand(-1, 1, y.shape[-1])
    return y.gather(1, idx).squeeze(1) * (n > 0).unsqueeze(-1).to(y.dtype)


def valid_mask(n, E):
    return torch.arange(E, device=n.device).unsqueeze(0) < n.unsqueeze(1)


class MTSCore(nn.Module):
    """DyMem v1 MultiTimescaleSSM (unchanged maths): h_k <- a_jk h_k + (1 - a_jk) g_j v_j, a_jk = exp(-s_j / tau_k)."""

    def __init__(self, d, n_banks=7):
        super().__init__()
        self.log_tau = nn.Parameter(torch.log(2.0 ** torch.arange(n_banks, dtype=torch.float32)))
        self.v = nn.Linear(d, d)
        self.g = nn.Linear(d, d)
        self.s = nn.Linear(d, 1)
        nn.init.zeros_(self.s.weight)
        nn.init.constant_(self.s.bias, math.log(math.e - 1))            # softplus -> 1.0 at init
        self.bank_norm = nn.LayerNorm(d)
        self.out = nn.Linear(n_banks * d, d)

    def forward(self, u, n):
        B, E, d = u.shape
        mask = valid_mask(n, E)
        tau = torch.exp(self.log_tau)
        v, g, s = self.v(u), torch.sigmoid(self.g(u)), F.softplus(self.s(u))
        h = u.new_zeros(B, tau.numel(), d)
        for j in range(E):
            m = mask[:, j].to(u.dtype)[:, None, None]
            a = torch.exp(-s[:, j, :, None] / tau[None, :, None])
            h = m * (a * h + (1 - a) * (g[:, j] * v[:, j])[:, None, :]) + (1 - m) * h
        out = self.out(self.bank_norm(h).reshape(B, -1))
        return out * (n > 0).unsqueeze(-1).to(out.dtype), {}


class MambaBlock(nn.Module):
    """One Mamba block (gu2023mamba, Fig. 3) with a sequential selective scan."""

    def __init__(self, d, expand=2, d_state=16, d_conv=4, dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        di = expand * d
        self.di, self.d_state = di, d_state
        self.dt_rank = math.ceil(d / 16)
        self.in_proj = nn.Linear(d, 2 * di)
        self.conv = nn.Conv1d(di, di, d_conv, groups=di, padding=d_conv - 1)
        self.x_proj = nn.Linear(di, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, di)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(di, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(di))
        self.out_proj = nn.Linear(di, d)
        dt = torch.exp(torch.rand(di) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))   # inverse softplus (as in Mamba)

    def forward(self, u):                                                  # u (B, E, d) -> (B, E, d), causal
        B, E, _ = u.shape
        x, z = self.in_proj(u).chunk(2, -1)
        x = F.silu(self.conv(x.transpose(1, 2))[..., :E].transpose(1, 2))
        p = self.x_proj(x)
        dt = F.softplus(self.dt_proj(p[..., :self.dt_rank]))              # (B, E, di)
        Bm, Cm = p[..., self.dt_rank:self.dt_rank + self.d_state], p[..., self.dt_rank + self.d_state:]
        A = -torch.exp(self.A_log)
        h = u.new_zeros(B, self.di, self.d_state)
        ys = []
        for j in range(E):
            h = torch.exp(dt[:, j, :, None] * A) * h + dt[:, j, :, None] * Bm[:, j, None, :] * x[:, j, :, None]
            ys.append((h * Cm[:, j, None, :]).sum(-1) + self.D * x[:, j])
        y = torch.stack(ys, 1) * F.silu(z)
        return self.out_proj(y)


class MambaCore(nn.Module):
    """Stack of Mamba blocks with residual + pre-LayerNorm; summary = output at the newest real turn. Causal, so
    padding after the real turns cannot change it."""

    def __init__(self, d, layers=2, d_state=16, impl="torch"):
        super().__init__()
        if impl == "official":
            try:
                from mamba_ssm import Mamba
            except ImportError as e:
                raise ImportError("state_impl 'official' needs the mamba_ssm package (pip install mamba-ssm); "
                                  "or use state_impl 'torch'") from e
            self.blocks = nn.ModuleList(Mamba(d_model=d, d_state=d_state) for _ in range(layers))
        elif impl == "torch":
            self.blocks = nn.ModuleList(MambaBlock(d, d_state=d_state) for _ in range(layers))
        else:
            raise ValueError(f"unknown mamba impl {impl}")
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.final = nn.LayerNorm(d)

    def forward(self, u, n):
        x = u
        for blk, ln in zip(self.blocks, self.norms):
            x = x + blk(ln(x))
        return last_valid(self.final(x), n), {}


class GRUCore(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.gru = nn.GRU(d, d, batch_first=True)

    def forward(self, u, n):
        packed = nn.utils.rnn.pack_padded_sequence(u, n.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return h[-1] * (n > 0).unsqueeze(-1).to(u.dtype), {}


class TitansCore(nn.Module):
    """Neural memory (behrouz2024titans, Eq. 8-14), one turn = one step.

    Memory M = 2-layer MLP (d_mem -> hidden -> d_mem), its weights per conversation. At turn t:
        k = W_k u_t, v = W_v u_t                     (keys/values)
        loss_t = ||M(k) - v||^2                      (how badly the memory predicts this turn: the surprise)
        S_t = eta_t * S_{t-1} - theta_t * grad loss_t   (momentum of surprise)
        M_t = (1 - alpha_t) * M_{t-1} + S_t            (forget gate alpha)
    eta, theta, alpha are data-dependent (sigmoid of a linear map of u_t). The gradient is written out by hand, so the
    outer training backpropagates through all updates. Read-out: M_T(W_q q) for a learned query q, projected to d.
    """

    def __init__(self, d, d_mem=128, hidden=256, theta_max=0.05):
        super().__init__()
        self.k, self.v = nn.Linear(d, d_mem), nn.Linear(d, d_mem)
        self.gates = nn.Linear(d, 3)                                 # eta, theta, alpha
        nn.init.zeros_(self.gates.weight)
        nn.init.constant_(self.gates.bias, 0.0)
        self.theta_max = theta_max
        self.W1_0 = nn.Parameter(torch.randn(hidden, d_mem) / math.sqrt(d_mem))
        self.W2_0 = nn.Parameter(torch.randn(d_mem, hidden) / math.sqrt(hidden))
        self.q = nn.Parameter(torch.randn(d_mem) / math.sqrt(d_mem))
        self.out = nn.Linear(d_mem, d)

    @staticmethod
    def _mlp(W1, W2, x):                                             # x (B, d_mem)
        h = torch.einsum("bhk,bk->bh", W1, x)
        a = F.silu(h)
        return torch.einsum("bkh,bh->bk", W2, a), h, a

    def forward(self, u, n):
        B, E, _ = u.shape
        mask = valid_mask(n, E).to(u.dtype)
        k = F.normalize(self.k(u), dim=-1)
        v = self.v(u)
        g = torch.sigmoid(self.gates(u))
        eta, theta, alpha = g[..., 0], g[..., 1] * self.theta_max, g[..., 2] * 0.1
        W1 = self.W1_0.unsqueeze(0).expand(B, -1, -1)
        W2 = self.W2_0.unsqueeze(0).expand(B, -1, -1)
        S1, S2 = torch.zeros_like(W1), torch.zeros_like(W2)
        surprise = []
        for t in range(E):
            y, h, a = self._mlp(W1, W2, k[:, t])
            e = y - v[:, t]                                          # d loss / d y = 2e
            surprise.append((e ** 2).mean(-1))
            gW2 = 2 * torch.einsum("bk,bh->bkh", e, a)
            dh = 2 * torch.einsum("bkh,bk->bh", W2, e) * (torch.sigmoid(h) * (1 + h * (1 - torch.sigmoid(h))))
            gW1 = torch.einsum("bh,bk->bhk", dh, k[:, t])
            m = mask[:, t, None, None]
            S1n = eta[:, t, None, None] * S1 - theta[:, t, None, None] * gW1
            S2n = eta[:, t, None, None] * S2 - theta[:, t, None, None] * gW2
            W1n = (1 - alpha[:, t, None, None]) * W1 + S1n
            W2n = (1 - alpha[:, t, None, None]) * W2 + S2n
            S1, S2 = m * S1n + (1 - m) * S1, m * S2n + (1 - m) * S2
            W1, W2 = m * W1n + (1 - m) * W1, m * W2n + (1 - m) * W2
        read, _, _ = self._mlp(W1, W2, self.q.unsqueeze(0).expand(B, -1))
        out = self.out(read) * (n > 0).unsqueeze(-1).to(u.dtype)
        sur = torch.stack(surprise, 1) * mask if E else u.new_zeros(B, 0)
        return out, {"surprise": sur}


def make_core(kind, d, **kw):
    if kind == "mts":
        return MTSCore(d, n_banks=kw.get("mts_banks", 7))
    if kind == "mamba":
        return MambaCore(d, layers=kw.get("mamba_layers", 2), d_state=kw.get("mamba_d_state", 16),
                         impl=kw.get("state_impl", "torch"))
    if kind == "gru":
        return GRUCore(d)
    if kind == "titans":
        return TitansCore(d, d_mem=kw.get("titans_dim", 128), hidden=kw.get("titans_hidden", 256))
    raise ValueError(f"unknown compressed state '{kind}' (mts, mamba, gru, titans, none)")
