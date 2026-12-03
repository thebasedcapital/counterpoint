"""Shared neural primitives: RMSNorm, tick-conditioned AdaRMSNorm, RoPE, and embeddings."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight).to(x.dtype)


class TickRMSNorm(nn.Module):
    """Per-tick affine RMSNorm: lets shared operator hardware read a tick-specialized
    channel scaling at each internal clock cycle (<0.1% params)."""

    def __init__(self, max_ticks: int, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weights = nn.Parameter(torch.ones(max_ticks, dim))

    def forward(self, x: torch.Tensor, tick: int) -> torch.Tensor:
        idx = min(tick, self.weights.shape[0] - 1)
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weights[idx]).to(x.dtype)


class FourierDepthFeatures(nn.Module):
    """Continuous Fourier feature map phi(s) in R^{2*num_freqs} for depth s in [0, inf)."""

    def __init__(self, num_freqs: int = 16, max_freq_pow: float = 4.0):
        super().__init__()
        self.num_freqs = num_freqs
        freqs = torch.pi * torch.logspace(0.0, max_freq_pow, num_freqs, base=2.0)
        self.register_buffer("freqs", freqs, persistent=False)

    @property
    def out_dim(self) -> int:
        return 2 * self.num_freqs

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        # s: arbitrary shape -> [..., 2 * num_freqs] float32
        ang = s.float().unsqueeze(-1) * self.freqs
        return torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1)


class ContinuousDepthRMSNorm(nn.Module):
    """MoLo/LiFT-style continuous-depth AdaRMSNorm: gamma(s) = 1 + MLP(phi(s)).

    Zero-initialized output projection => exact standard RMSNorm at init, smooth for all s >= 0.
    Supports scalar s (tensor []) or per-token s ([B, T]), plus optional secondary op-clock s_op.
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        num_freqs: int = 12,
        hidden: int = 64,
        dual_clock: bool = False,
    ):
        super().__init__()
        self.eps = eps
        self.dual_clock = dual_clock
        self.base_weight = nn.Parameter(torch.ones(dim))
        self.fourier = FourierDepthFeatures(num_freqs=num_freqs)
        in_dim = self.fourier.out_dim * (2 if dual_clock else 1)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden, bias=True),
            nn.SiLU(),
            nn.Linear(hidden, dim, bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        s: torch.Tensor,
        s_op: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.eps)
        feat = self.fourier(s)
        if self.dual_clock:
            op_feat = self.fourier(s_op if s_op is not None else torch.zeros_like(s))
            if feat.ndim < op_feat.ndim:
                feat = feat.view(*([1] * (op_feat.ndim - feat.ndim)), -1).expand(*op_feat.shape[:-1], -1)
            feat = torch.cat((feat, op_feat), dim=-1)
        delta_w = self.net(feat.to(self.net[0].weight.dtype)).float()
        w = self.base_weight.float() + delta_w
        return (y * w).to(x.dtype)


class ContinuousDepthScale(nn.Module):
    """Continuous-depth per-operator LayerScale: s_op(s) initialized at init_scale."""

    def __init__(
        self,
        num_ops: int,
        dim: int,
        init_scale: float,
        num_freqs: int = 12,
        hidden: int = 64,
    ):
        super().__init__()
        self.num_ops = num_ops
        self.dim = dim
        self.base = nn.Parameter(torch.full((num_ops, dim), float(init_scale)))
        self.fourier = FourierDepthFeatures(num_freqs=num_freqs)
        self.net = nn.Sequential(
            nn.Linear(self.fourier.out_dim, hidden, bias=True),
            nn.SiLU(),
            nn.Linear(hidden, num_ops * dim, bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        # Scalar s -> [num_ops, dim] float32
        feat = self.fourier(s).to(self.net[0].weight.dtype)
        delta = self.net(feat).float().view(self.num_ops, self.dim)
        return self.base.float() + delta


class TickProgramModulator(nn.Module):
    """Per-tick low-rank subspace modulator, optionally conditioned on the previous instruction.

    When `program_conditioned=True`, a 4-way gate from `prev_op` ([B, T, 4] one-hot) scales
    the rank-r bottleneck via `(1 + prev_op @ op_gate[idx])`, initialized at identity (zeros).
    """

    def __init__(
        self,
        max_ticks: int,
        d_model: int,
        rank: int,
        program_conditioned: bool = False,
    ):
        super().__init__()
        if max_ticks < 1 or d_model < 1 or rank < 1:
            raise ValueError("max_ticks, d_model, and rank must be positive")
        self.max_ticks = max_ticks
        self.d_model = d_model
        self.rank = rank
        self.program_conditioned = program_conditioned

        scale = d_model ** -0.5
        self.in_a = nn.Parameter(torch.randn(max_ticks, d_model, rank) * scale)
        self.in_b = nn.Parameter(torch.zeros(max_ticks, rank, d_model))
        self.out_a = nn.Parameter(torch.randn(max_ticks, d_model, rank) * scale)
        self.out_b = nn.Parameter(torch.zeros(max_ticks, rank, d_model))

        if program_conditioned:
            self.in_op_gate = nn.Parameter(torch.zeros(max_ticks, 4, rank))
            self.out_op_gate = nn.Parameter(torch.zeros(max_ticks, 4, rank))
        else:
            self.register_parameter("in_op_gate", None)
            self.register_parameter("out_op_gate", None)

    def _modulate(
        self,
        x: torch.Tensor,
        prev_op: torch.Tensor | None,
        tick: int,
        a: nn.Parameter,
        b: nn.Parameter,
        op_gate: nn.Parameter | None,
    ) -> torch.Tensor:
        idx = min(tick, self.max_ticks - 1)
        bottleneck = x @ a[idx].to(x.dtype)
        if op_gate is not None and prev_op is not None:
            gate = 1.0 + prev_op.to(x.dtype) @ op_gate[idx].to(x.dtype)
            bottleneck = bottleneck * gate
        return x + bottleneck @ b[idx].to(x.dtype)

    def apply_in(
        self, h: torch.Tensor, prev_op: torch.Tensor | None, tick: int
    ) -> torch.Tensor:
        return self._modulate(h, prev_op, tick, self.in_a, self.in_b, self.in_op_gate)

    def apply_out(
        self, delta: torch.Tensor, prev_op: torch.Tensor | None, tick: int
    ) -> torch.Tensor:
        return self._modulate(delta, prev_op, tick, self.out_a, self.out_b, self.out_op_gate)


class TokenEmbeddingHead(nn.Module):
    """Tied or untied token embedding + LM head, optionally low-rank factorized."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        *,
        tie_embeddings: bool = True,
        embed_rank: int = 0,
        init_std: float = 0.02,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.tie_embeddings = tie_embeddings
        self.embed_rank = embed_rank
        if embed_rank > 0:
            self.token_factor = nn.Parameter(torch.empty(vocab_size, embed_rank))
            self.channel_factor = nn.Parameter(torch.empty(embed_rank, d_model))
            nn.init.normal_(self.token_factor, std=init_std)
            nn.init.normal_(self.channel_factor, std=(embed_rank ** -0.5))
            if not tie_embeddings:
                self.out_token_factor = nn.Parameter(torch.empty(vocab_size, embed_rank))
                self.out_channel_factor = nn.Parameter(torch.empty(embed_rank, d_model))
                nn.init.normal_(self.out_token_factor, std=init_std)
                nn.init.normal_(self.out_channel_factor, std=(embed_rank ** -0.5))
        else:
            self.embed = nn.Embedding(vocab_size, d_model)
            nn.init.normal_(self.embed.weight, std=init_std)
            if not tie_embeddings:
                self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
                nn.init.normal_(self.lm_head.weight, std=init_std)

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.embed_rank > 0:
            return F.embedding(input_ids, self.token_factor) @ self.channel_factor
        return self.embed(input_ids)

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.embed_rank > 0:
            if self.tie_embeddings:
                return F.linear(F.linear(hidden, self.channel_factor), self.token_factor)
            return F.linear(F.linear(hidden, self.out_channel_factor), self.out_token_factor)
        if self.tie_embeddings:
            return F.linear(hidden, self.embed.weight)
        return self.lm_head(hidden)


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute fp32 RoPE cos/sin tables of shape [seq_len, head_dim // 2]."""
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = pos.unsqueeze(-1) * inv_freq.unsqueeze(0)
    return freqs.cos(), freqs.sin()


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply pairwise RoPE to [B, T, H, D] using cos/sin of shape [T, D/2] or [B, T, D/2]."""
    if cos.ndim == 2:
        cos_b = cos.unsqueeze(0).unsqueeze(2).to(x.dtype)
        sin_b = sin.unsqueeze(0).unsqueeze(2).to(x.dtype)
    else:
        cos_b = cos.unsqueeze(2).to(x.dtype)
        sin_b = sin.unsqueeze(2).to(x.dtype)
    even = x[..., 0::2]
    odd = x[..., 1::2]
    return torch.stack((even * cos_b - odd * sin_b, even * sin_b + odd * cos_b), dim=-1).flatten(-2)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
