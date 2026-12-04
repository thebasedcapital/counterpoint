"""HuggingFace-compatible Counterpoint continuous-ODE Neural VM for Qwen4-35B-A3B."""
from __future__ import annotations

from dataclasses import dataclass, field
import functools
import math
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from .configuration_counterpoint_qwen4 import CounterpointQwen4Config

try:
    from transformers import GenerationMixin, PreTrainedModel
    from transformers.modeling_outputs import CausalLMOutputWithPast

    _HAS_TRANSFORMERS = True
except ImportError:
    _HAS_TRANSFORMERS = False

    class _FallbackPreTrainedModel(nn.Module):
        config_class = CounterpointQwen4Config
        supports_gradient_checkpointing = True

        def __init__(self, config: CounterpointQwen4Config) -> None:
            super().__init__()
            self.config = config

        def post_init(self) -> None:
            self.init_weights()

        def init_weights(self) -> None:
            self.apply(self._init_weights)

        def _init_weights(self, module: nn.Module) -> None:
            pass

        def save_pretrained(self, save_directory: str | Path, **kwargs: Any) -> None:
            out_dir = Path(save_directory)
            out_dir.mkdir(parents=True, exist_ok=True)
            self.config.save_pretrained(out_dir)
            torch.save(self.state_dict(), out_dir / "pytorch_model.bin")

        @classmethod
        def from_pretrained(cls, pretrained_model_name_or_path: str | Path, **kwargs: Any):
            path = Path(pretrained_model_name_or_path)
            config = CounterpointQwen4Config.from_pretrained(path)
            model = cls(config)
            weights_path = path / "pytorch_model.bin"
            if weights_path.is_file():
                state = torch.load(weights_path, map_location="cpu", weights_only=True)
                model.load_state_dict(state, strict=False)
            return model

    class _FallbackGenerationMixin:
        pass

    @dataclass
    class _FallbackCausalLMOutputWithPast:
        loss: torch.FloatTensor | None = None
        logits: torch.FloatTensor | None = None
        past_key_values: Any = None
        hidden_states: tuple[torch.FloatTensor, ...] | None = None
        attentions: tuple[torch.FloatTensor, ...] | None = None

        def __getitem__(self, key: str) -> Any:
            return getattr(self, key)

        def __contains__(self, key: str) -> bool:
            return hasattr(self, key) and getattr(self, key) is not None

        def get(self, key: str, default: Any = None) -> Any:
            return getattr(self, key, default)

    PreTrainedModel = _FallbackPreTrainedModel  # type: ignore[assignment,misc]
    GenerationMixin = _FallbackGenerationMixin  # type: ignore[assignment,misc]
    CausalLMOutputWithPast = _FallbackCausalLMOutputWithPast  # type: ignore[assignment,misc]

try:
    from counterpoint.operators.gdn_triton import gdn_chunk_wy_triton as _gdn_chunk_wy_triton
except ImportError:
    _gdn_chunk_wy_triton = None


INSTRUCTIONS = ("local", "global", "refine", "commit")
LOCAL = 0
GLOBAL = 1
REFINE = 2
COMMIT = 3

# Native Qwen4 3x(L, R) + 1x(G, R) rhythm cycle (period 8)
QWEN4_NATIVE_RHYTHM = (LOCAL, REFINE, LOCAL, REFINE, LOCAL, REFINE, GLOBAL, REFINE)


def qwen4_rhythm_schedule(
    max_ticks: int,
    pattern: Iterable[int] = QWEN4_NATIVE_RHYTHM,
) -> list[int]:
    """Return a length-`max_ticks` schedule repeating Qwen4's native `3x(L,R) + 1x(G,R)` rhythm."""
    pat = [int(op) for op in pattern]
    if not pat:
        raise ValueError("pattern must be non-empty")
    return [pat[t % len(pat)] for t in range(max_ticks)]


def seed_rhythm_schedule(
    scheduler: "Qwen4CausalScheduler",
    *,
    strength: float = 4.0,
    halt_bias: float | None = None,
    pattern: Iterable[int] | None = None,
) -> list[int]:
    """Initialize `scheduler.tick_op_bias` to Qwen4's native `3x(L,R) + 1x(G,R)` rhythm."""
    ops = qwen4_rhythm_schedule(
        scheduler.max_ticks,
        pattern=QWEN4_NATIVE_RHYTHM if pattern is None else pattern,
    )
    with torch.no_grad():
        scheduler.tick_op_bias.zero_()
        for t, op in enumerate(ops):
            if 0 <= op < len(INSTRUCTIONS):
                scheduler.tick_op_bias[t, op] = float(strength)
        if halt_bias is not None:
            scheduler.net[-1].bias[COMMIT] = float(halt_bias)
    return ops


class Qwen4RMSNorm(nn.Module):
    """Zero-centered (and optional grouped) RMSNorm matching Qwen4ExpTextRMSNorm."""

    def __init__(self, dim: int, group_size: int | None = None, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.group_size = group_size
        if group_size is not None and dim % group_size != 0:
            raise ValueError(f"dim ({dim}) must be divisible by group_size ({group_size}).")
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        if self.group_size is not None:
            x = x.reshape(*x.shape[:-1], -1, self.group_size)
        out = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return out.flatten(-2) if self.group_size is not None else out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float())
        output = output * (1.0 + self.weight.float())
        return output.to(x.dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, group_size={self.group_size}, eps={self.eps}"


class Qwen4RMSNormGated(nn.Module):
    """Gated RMSNorm matching Qwen4ExpTextRMSNormGated (`norm(x) * weight * act(gate)`)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = "sigmoid") -> None:
        super().__init__()
        if activation not in ("sigmoid", "silu"):
            raise ValueError(f"Unsupported gated RMSNorm activation: {activation!r}")
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = float(eps)
        self.activation = activation

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        normed = (x * torch.rsqrt(variance + self.variance_epsilon)).to(input_dtype)
        normed = self.weight * normed
        gate_f = gate.float()
        act = torch.sigmoid(gate_f) if self.activation == "sigmoid" else F.silu(gate_f)
        return (normed * act).to(input_dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}, activation={self.activation!r}"


class _SchedulerRMSNorm(nn.Module):
    """Standard unit-initialized RMSNorm used inside Qwen4CausalScheduler."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class FourierDepthFeatures(nn.Module):
    """Continuous Fourier feature map phi(s) in R^{2*num_freqs} for depth s >= 0."""

    def __init__(self, num_freqs: int = 12, max_freq_pow: float = 4.0) -> None:
        super().__init__()
        self.num_freqs = int(num_freqs)
        freqs = torch.pi * torch.logspace(0.0, max_freq_pow, self.num_freqs, base=2.0)
        self.register_buffer("freqs", freqs, persistent=False)

    @property
    def out_dim(self) -> int:
        return 2 * self.num_freqs

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        ang = s.float().unsqueeze(-1) * self.freqs.to(device=s.device, dtype=torch.float32)
        return torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1)


class ContinuousDepthScale(nn.Module):
    """Continuous-depth per-operator LayerScale initialized at `init_scale`."""

    def __init__(
        self,
        num_ops: int,
        dim: int,
        init_scale: float = 1.0,
        num_freqs: int = 12,
        hidden: int = 64,
    ) -> None:
        super().__init__()
        self.num_ops = int(num_ops)
        self.dim = int(dim)
        self.init_scale = float(init_scale)
        self.base = nn.Parameter(torch.full((self.num_ops, self.dim), self.init_scale))
        self.fourier = FourierDepthFeatures(num_freqs=num_freqs)
        self.net = nn.Sequential(
            nn.Linear(self.fourier.out_dim, hidden, bias=True),
            nn.SiLU(),
            nn.Linear(hidden, self.num_ops * self.dim, bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        feat = self.fourier(s).to(self.net[0].weight.dtype)
        delta = self.net(feat).float().view(self.num_ops, self.dim)
        return self.base.float() + delta


class PerTickLoRA(nn.Module):
    """Zero-initialized per-tick low-rank adapter delta: `(x @ A[t].T) @ B[t].T * (alpha / rank)`."""

    def __init__(
        self,
        num_ticks: int,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.num_ticks = int(num_ticks)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.scaling = float(alpha) / float(max(rank, 1))
        self.lora_a = nn.Parameter(
            torch.randn(self.num_ticks, self.rank, self.in_features) * (self.in_features ** -0.5)
        )
        self.lora_b = nn.Parameter(torch.zeros(self.num_ticks, self.out_features, self.rank))

    def forward(self, x: torch.Tensor, tick: int) -> torch.Tensor:
        idx = min(max(int(tick), 0), self.num_ticks - 1)
        a = self.lora_a[idx].to(x.dtype)
        b = self.lora_b[idx].to(x.dtype)
        return F.linear(F.linear(x, a), b) * self.scaling


class HyperConnection(nn.Module):
    """Exact Qwen4 4-branch Hyper-Connection mixer (`Qwen4ExpTextGatedResidual`).

    Reads multi-register state `H` of shape `[B, T, hc_count, D]` (or `[B, T, hc_count * D]`),
    collapses to `[B, T, D]`, and (when `use_combine=True`) predicts per-register injection
    weights `[B, T, hc_count]` to write an operator delta back into `H`.
    """

    def __init__(self, config: CounterpointQwen4Config, use_combine: bool = True) -> None:
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = bool(use_combine)
        hc_hidden_size = self.hc_count * self.hidden_size

        self.hc_norm = Qwen4RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps
        )
        self.input_mix_weight_down = nn.Linear(hc_hidden_size, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, hc_hidden_size, bias=False)
        self.block_inject_weight = (
            nn.Linear(hc_hidden_size, self.hc_count, bias=False) if self.use_combine else None
        )

    def forward(
        self, hyper_state: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if hyper_state.ndim >= 2 and hyper_state.shape[-2:] == (self.hc_count, self.hidden_size):
            hyper_flat = hyper_state.flatten(-2)
        elif hyper_state.shape[-1] == self.hc_count * self.hidden_size:
            hyper_flat = hyper_state
        else:
            raise ValueError(
                f"Expected shape [..., {self.hc_count}, {self.hidden_size}] or "
                f"[..., {self.hc_count * self.hidden_size}], got {tuple(hyper_state.shape)}."
            )

        hyper_normed = self.hc_norm(hyper_flat)
        mix = F.silu(self.input_mix_weight_down(hyper_normed) / float(self.hc_count))
        mix = torch.sigmoid(self.input_mix_weight_up(mix))
        mix_4d = mix.unflatten(-1, (self.hc_count, self.hidden_size))
        normed_4d = hyper_normed.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed_input = (mix_4d * normed_4d).mean(dim=-2)

        if self.block_inject_weight is None:
            return mixed_input

        injection_weights = 2.0 * torch.sigmoid(
            self.block_inject_weight(hyper_normed) / float(self.hc_count)
        )
        return mixed_input, injection_weights

    @staticmethod
    def inject(
        op_out: torch.Tensor,
        injection_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Broadcast operator output `[..., D]` across registers `[..., hc_count, D]`."""
        return op_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x.float() * x.float()).sum(dim=dim, keepdim=True) + eps)
    return (x.float() * inv_norm).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
) -> torch.Tensor:
    """Apply fp32 RoPE to the first `rotary_dim` dims of `x` (`[..., T, D]`), leaving rest untouched."""
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    x_rot_f = x_rot.float()
    x_embed = ((x_rot_f * cos) + (_rotate_half(x_rot_f) * sin)).to(x.dtype)
    if x_pass.shape[-1] == 0:
        return x_embed
    return torch.cat((x_embed, x_pass), dim=-1)


def _gdn_chunk_wy_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch differentiable chunkwise WY Gated DeltaNet with float32 state."""
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    scale = Dk ** -0.5
    out_dtype = v.dtype

    C = min(chunk_size, max(T, 1))
    pad = (C - T % C) % C
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g = F.pad(g, (0, pad))
        beta = F.pad(beta, (0, pad))

    NC = q.shape[2] // C
    q_c = (q.float() * scale).reshape(B, H, NC, C, Dk)
    k_c = k.float().reshape(B, H, NC, C, Dk)
    v_c = v.float().reshape(B, H, NC, C, Dv)
    g_c = g.float().reshape(B, H, NC, C)
    b_c = beta.float().reshape(B, H, NC, C)

    g_cum = g_c.cumsum(dim=-1)
    diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
    idx = torch.arange(C, device=q.device)
    decay_strict = torch.where(
        idx.unsqueeze(1) > idx.unsqueeze(0),
        diff.clamp(-30.0, 0.0).exp(),
        torch.zeros_like(diff),
    )
    decay_incl = torch.where(
        idx.unsqueeze(1) >= idx.unsqueeze(0),
        diff.clamp(-30.0, 0.0).exp(),
        torch.zeros_like(diff),
    )

    kk = torch.matmul(k_c, k_c.transpose(-1, -2))
    A = torch.eye(C, device=q.device, dtype=torch.float32) + b_c.unsqueeze(-1) * decay_strict * kk
    rhs = torch.cat(
        [b_c.unsqueeze(-1) * v_c, (b_c * g_cum.clamp(-30.0, 0.0).exp()).unsqueeze(-1) * k_c],
        dim=-1,
    )
    sol = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)
    U, W = sol[..., :Dv], sol[..., Dv:]

    qk_attn = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_incl
    S = (
        torch.zeros(B, H, Dk, Dv, device=q.device, dtype=torch.float32)
        if initial_state is None
        else initial_state.float()
    )
    g_end = g_cum[..., -1:]
    k_dec = k_c * (g_end - g_cum).clamp(-30.0, 0.0).exp().unsqueeze(-1)
    q_dec = q_c * g_cum.clamp(-30.0, 0.0).exp().unsqueeze(-1)
    s_dec = g_end.squeeze(-1).clamp(-30.0, 0.0).exp()

    outs = []
    for c in range(NC):
        u_eff = U[:, :, c] - torch.matmul(W[:, :, c], S)
        outs.append(torch.matmul(qk_attn[:, :, c], u_eff) + torch.matmul(q_dec[:, :, c], S))
        S = S * s_dec[:, :, c].unsqueeze(-1).unsqueeze(-1) + torch.matmul(
            k_dec[:, :, c].transpose(-1, -2), u_eff
        )
    out = torch.cat(outs, dim=2)[:, :, :T]
    return out.to(out_dtype), S.float()


def _gdn_recurrent_step_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-step (and short-sequence) recurrent Gated DeltaNet update in fp32."""
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    scale = Dk ** -0.5
    S = (
        torch.zeros((B, H, Dk, Dv), device=q.device, dtype=torch.float32)
        if initial_state is None
        else initial_state.float()
    )
    outs = []
    for t in range(T):
        qt = q[:, :, t].float() * scale
        kt = k[:, :, t].float()
        vt = v[:, :, t].float()
        at = alpha[:, :, t].float().unsqueeze(-1).unsqueeze(-1)
        bt = beta[:, :, t].float().unsqueeze(-1)
        S = S * at
        pred = (S * kt.unsqueeze(-1)).sum(dim=-2)
        err = bt * (vt - pred)
        S = S + kt.unsqueeze(-1) * err.unsqueeze(-2)
        ot = (S * qt.unsqueeze(-1)).sum(dim=-2)
        outs.append(ot)
    out = torch.stack(outs, dim=2).to(v.dtype)
    return out, S


@dataclass
class LocalCache:
    """Constant-size incremental decode cache for one tick of `Qwen4LocalGDNOp`."""

    conv_buf: torch.Tensor  # [B, conv_dim, kernel_size - 1]
    state: torch.Tensor     # [B, H_v, D_k, D_v] float32


@dataclass
class GlobalCache:
    """Dynamically-growing KV + indexer-key cache for one KV bank (or tick) of `Qwen4GlobalAttnOp`."""

    k_buf: torch.Tensor       # [B, H_kv, cap, head_dim]
    v_buf: torch.Tensor       # [B, H_kv, cap, head_dim]
    idx_k_buf: torch.Tensor   # [B, cap, indexer_head_dim]
    pos_buf: torch.Tensor | None = None  # [B, cap] optional position_ids
    length: int = 0

    def append(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        idx_k_new: torch.Tensor,
        pos_new: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        t = k_new.shape[2]
        end = self.length + t
        cap = self.k_buf.shape[2]
        if end > cap:
            new_cap = max(cap * 2, end)
            B, H_kv, _, D = self.k_buf.shape
            D_idx = self.idx_k_buf.shape[2]
            k_big = torch.empty((B, H_kv, new_cap, D), device=self.k_buf.device, dtype=self.k_buf.dtype)
            v_big = torch.empty((B, H_kv, new_cap, D), device=self.v_buf.device, dtype=self.v_buf.dtype)
            idx_big = torch.empty((B, new_cap, D_idx), device=self.idx_k_buf.device, dtype=self.idx_k_buf.dtype)
            if self.length > 0:
                k_big[:, :, : self.length] = self.k_buf[:, :, : self.length]
                v_big[:, :, : self.length] = self.v_buf[:, :, : self.length]
                idx_big[:, : self.length] = self.idx_k_buf[:, : self.length]
            self.k_buf = k_big
            self.v_buf = v_big
            self.idx_k_buf = idx_big
            if self.pos_buf is not None:
                pos_big = torch.empty((B, new_cap), device=self.pos_buf.device, dtype=self.pos_buf.dtype)
                if self.length > 0:
                    pos_big[:, : self.length] = self.pos_buf[:, : self.length]
                self.pos_buf = pos_big

        self.k_buf[:, :, self.length : end] = k_new
        self.v_buf[:, :, self.length : end] = v_new
        self.idx_k_buf[:, self.length : end] = idx_k_new
        if self.pos_buf is not None and pos_new is not None:
            self.pos_buf[:, self.length : end] = pos_new
        self.length = end
        pos_full = self.pos_buf[:, :end] if self.pos_buf is not None else None
        return (
            self.k_buf[:, :, :end],
            self.v_buf[:, :, :end],
            self.idx_k_buf[:, :end],
            pos_full,
        )

    def active_bytes(self) -> int:
        b, h, _, d = self.k_buf.shape
        kv_bytes = 2 * b * h * self.length * d * self.k_buf.element_size()
        idx_bytes = b * self.length * self.idx_k_buf.shape[-1] * self.idx_k_buf.element_size()
        return kv_bytes + idx_bytes


@dataclass
class CounterpointQwen4Cache:
    """Exact incremental autoregressive decode cache for `CounterpointQwen4ForCausalLM`."""

    local_ticks: list[LocalCache | None] = field(default_factory=list)
    global_ticks: list[GlobalCache | None] = field(default_factory=list)
    global_banks: list[GlobalCache | None] = field(default_factory=list)

    @classmethod
    def empty(cls, num_ticks: int, num_kv_banks: int = 0) -> "CounterpointQwen4Cache":
        return cls(
            local_ticks=[None] * num_ticks,
            global_ticks=[None] * (0 if num_kv_banks > 0 else num_ticks),
            global_banks=[None] * num_kv_banks,
        )

    def seq_len(self) -> int:
        for gc in self.global_banks:
            if gc is not None:
                return gc.length
        for gc in self.global_ticks:
            if gc is not None:
                return gc.length
        return 0

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        return self.seq_len()

    def kv_bytes(self) -> int:
        total = 0
        for gc in self.global_banks:
            if gc is not None:
                total += gc.active_bytes()
        for gc in self.global_ticks:
            if gc is not None:
                total += gc.active_bytes()
        return total

    def local_state_bytes(self) -> int:
        total = 0
        for lc in self.local_ticks:
            if lc is not None:
                total += (
                    lc.state.numel() * lc.state.element_size()
                    + lc.conv_buf.numel() * lc.conv_buf.element_size()
                )
        return total


class Qwen4LocalGDNOp(nn.Module):
    """Exact Qwen4 Gated DeltaNet operator (`LOCAL` instruction) with optional per-tick LoRA."""

    def __init__(self, config: CounterpointQwen4Config) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_kernel = config.linear_conv_kernel_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.chunk_size = config.local_chunk_size

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel,
            groups=self.conv_dim,
            bias=False,
        )
        A = torch.empty(self.num_v_heads).uniform_(0.01, 16.0)
        self.A_log = nn.Parameter(torch.log(A))
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        gate_act = config.output_gate_type or config.hidden_act
        self.norm = Qwen4RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps, activation=gate_act)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        if config.use_per_tick_lora and config.lora_rank > 0:
            self.out_lora: PerTickLoRA | None = PerTickLoRA(
                config.max_ticks, self.value_dim, self.hidden_size, config.lora_rank, config.lora_alpha
            )
        else:
            self.out_lora = None

    def _causal_conv(
        self, mixed_qkv: torch.Tensor, conv_buf: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xt = mixed_qkv.transpose(1, 2)  # [B, conv_dim, T]
        pad_len = self.conv_kernel - 1
        if pad_len == 0:
            out = F.silu(self.conv1d(xt)).transpose(1, 2)
            return out, xt[:, :, :0].detach()
        if conv_buf is None:
            padded = F.pad(xt, (pad_len, 0))
        else:
            padded = torch.cat([conv_buf.to(xt.dtype), xt], dim=-1)
        new_buf = padded[:, :, -pad_len:].detach()
        out = F.silu(self.conv1d(padded)).transpose(1, 2)
        return out, new_buf

    def forward(
        self,
        x: torch.Tensor,
        *,
        tick: int = 0,
        selected_mask: torch.Tensor | None = None,
        cache: LocalCache | None = None,
        use_cache: bool = False,
        check_empty: bool = False,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, LocalCache | None]:
        B, T, _ = x.shape
        if check_empty and selected_mask is not None and not use_cache and not torch.is_grad_enabled():
            if not bool(selected_mask.any()):
                return torch.zeros_like(x), None

        if attention_mask is not None and attention_mask.ndim == 2:
            x_masked = x * attention_mask[:, -T:, None].to(x.dtype)
        else:
            x_masked = x

        mixed_qkv = self.in_proj_qkv(x_masked)
        conv_out, new_conv_buf = self._causal_conv(
            mixed_qkv, cache.conv_buf if cache is not None else None
        )
        q_raw, k_raw, v_raw = torch.split(
            conv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        q = _l2norm(q_raw.view(B, T, self.num_k_heads, self.head_k_dim).float(), dim=-1, eps=1e-6)
        k = _l2norm(k_raw.view(B, T, self.num_k_heads, self.head_k_dim).float(), dim=-1, eps=1e-6)
        v = v_raw.view(B, T, self.num_v_heads, self.head_v_dim)

        n_rep = self.num_v_heads // self.num_k_heads
        if n_rep > 1:
            q = q.repeat_interleave(n_rep, dim=2)
            k = k.repeat_interleave(n_rep, dim=2)

        a = self.in_proj_a(x_masked)
        b = self.in_proj_b(x_masked)
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
        beta = torch.sigmoid(b.float())

        q_h = q.transpose(1, 2)
        k_h = k.transpose(1, 2)
        v_h = v.transpose(1, 2)
        g_h = g.transpose(1, 2)
        alpha_h = g_h.clamp(-30.0, 0.0).exp()
        beta_h = beta.transpose(1, 2)

        init_state = cache.state if cache is not None else None
        if T == 1:
            raw, new_state = _gdn_recurrent_step_torch(
                q_h, k_h, v_h, alpha_h, beta_h, initial_state=init_state
            )
        elif (
            T >= 16
            and q_h.is_cuda
            and v_h.dtype in (torch.bfloat16, torch.float32)
            and _gdn_chunk_wy_triton is not None
        ):
            raw, new_state = _gdn_chunk_wy_triton(
                q_h.to(v_h.dtype),
                k_h.to(v_h.dtype),
                v_h,
                g_h.clamp(-30.0, 0.0),
                beta_h,
                chunk_size=self.chunk_size,
                initial_state=init_state,
            )
        else:
            raw, new_state = _gdn_chunk_wy_torch(
                q_h,
                k_h,
                v_h,
                g_h,
                beta_h,
                chunk_size=self.chunk_size,
                initial_state=init_state,
            )

        new_cache = LocalCache(conv_buf=new_conv_buf, state=new_state.float().detach()) if use_cache else None
        raw_t = raw.transpose(1, 2)  # [B, T, H_v, D_v]

        def _project(norm_in: torch.Tensor) -> torch.Tensor:
            out = self.out_proj(norm_in)
            if self.out_lora is not None:
                out = out + self.out_lora(norm_in, tick)
            return out

        if selected_mask is not None and not torch.is_grad_enabled():
            if T == 1:
                z = self.in_proj_z(x_masked).view(B, T, self.num_v_heads, self.head_v_dim)
                normed = self.norm(raw_t, z).reshape(B, T, self.value_dim)
                return _project(normed) * selected_mask.to(normed.dtype).unsqueeze(-1), new_cache
            if check_empty and not bool(selected_mask.any()):
                return torch.zeros_like(x), new_cache
            sel_x = x_masked[selected_mask]
            sel_z = self.in_proj_z(sel_x).view(-1, self.num_v_heads, self.head_v_dim)
            sel_raw = raw_t[selected_mask]
            sel_normed = self.norm(sel_raw, sel_z).reshape(-1, self.value_dim)
            sel_out = _project(sel_normed)
            delta = torch.zeros_like(x, dtype=sel_out.dtype)
            delta[selected_mask] = sel_out
            return delta, new_cache

        z = self.in_proj_z(x_masked).view(B, T, self.num_v_heads, self.head_v_dim)
        normed = self.norm(raw_t, z).reshape(B, T, self.value_dim)
        return _project(normed), new_cache


class Qwen4QSAIndexer(nn.Module):
    """Exact Qwen4 Sparse Attention token indexer (`Qwen4ExpTextQSAIndexer`)."""

    def __init__(self, config: CounterpointQwen4Config) -> None:
        super().__init__()
        self.index_n_heads = config.indexer_n_heads
        self.index_kv_heads = config.indexer_kv_heads
        self.index_head_dim = config.indexer_head_dim
        self.token_budget = config.indexer_budget
        self.compress_ratio = config.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.rotary_dim = int(config.head_dim * config.partial_rotary_factor)

        self.index_qk_proj = nn.Linear(
            config.hidden_size,
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4RMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = Qwen4RMSNorm(self.index_head_dim, eps=config.rms_norm_eps)

    def project_keys(self, x: torch.Tensor) -> torch.Tensor:
        """Project raw un-rotated indexer keys `[B, T, index_head_dim]`."""
        qk = self.index_qk_proj(x)
        _, raw_k = torch.split(
            qk,
            [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim],
            dim=-1,
        )
        return raw_k.view(x.shape[0], x.shape[1], self.index_head_dim)

    def project_qk(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project indexer queries `[B, T, H_idx, D_idx]` and raw keys `[B, T, D_idx]`."""
        B, T, _ = x.shape
        qk = self.index_qk_proj(x)
        q, raw_k = torch.split(
            qk,
            [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim],
            dim=-1,
        )
        q = self.q_layernorm(q.view(B, T, self.index_n_heads, self.index_head_dim))
        raw_k = raw_k.view(B, T, self.index_head_dim)
        return q, raw_k

    def select_mask(
        self,
        x: torch.Tensor,
        raw_keys_full: torch.Tensor,
        current_cos: torch.Tensor,
        current_sin: torch.Tensor,
        full_cos: torch.Tensor,
        full_sin: torch.Tensor,
        *,
        past_len: int = 0,
        visible_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute `[B, 1, T, kv_len]` boolean selection mask over top-`token_budget` positions."""
        B, T, _ = x.shape
        kv_len = raw_keys_full.shape[1]
        device = x.device
        R = self.compress_ratio

        q_idx, _ = self.project_qk(x)
        # current_cos/sin: [B or 1, 1, T, rotary_dim] -> squeeze/reshape to [B or 1, T, 1, rotary_dim]
        cur_c = current_cos.squeeze(1).unsqueeze(2)
        cur_s = current_sin.squeeze(1).unsqueeze(2)
        q_idx = _apply_partial_rope(q_idx, cur_c, cur_s, self.rotary_dim)  # [B, T, H_idx, D_idx]

        # Fast vectorized causal path when no arbitrary padding holes are present
        if visible_mask is None:
            num_blocks = kv_len // R
            selected = torch.zeros((B, T, kv_len), dtype=torch.bool, device=device)
            if num_blocks > 0:
                usable_len = num_blocks * R
                blocks = raw_keys_full[:, :usable_len].view(B, num_blocks, R, self.index_head_dim)
                pooled = self.k_layernorm(blocks.float().mean(dim=2).to(raw_keys_full.dtype))
                group_starts = torch.arange(0, usable_len, R, device=device, dtype=torch.long)
                fc = full_cos.squeeze(1)[:, group_starts]  # [B or 1, num_blocks, rotary_dim]
                fs = full_sin.squeeze(1)[:, group_starts]
                block_keys = _apply_partial_rope(pooled, fc, fs, self.rotary_dim)  # [B, num_blocks, D_idx]

                # scores: [B, T, H_idx, num_blocks] -> [B, T, num_blocks]
                scores = torch.einsum("bthd,bmd->bthm", q_idx.float(), block_keys.float())
                scores = torch.relu(scores).sum(dim=2) / math.sqrt(self.index_head_dim)

                q_pos = torch.arange(past_len, past_len + T, device=device).unsqueeze(1)  # [T, 1]
                block_end = (torch.arange(num_blocks, device=device) + 1) * R - 1  # [num_blocks]
                causal_block = (block_end.unsqueeze(0) <= q_pos).unsqueeze(0).expand(B, -1, -1)  # [B, T, M]
                scores = scores.masked_fill(~causal_block, float("-inf"))

                k_sel = min(self.block_topk, num_blocks)
                top_idx = scores.topk(k_sel, dim=-1).indices  # [B, T, k_sel]
                valid_top = causal_block.gather(-1, top_idx)

                sel_blocks = torch.zeros((B, T, num_blocks), dtype=torch.bool, device=device)
                sel_blocks.scatter_(-1, top_idx, valid_top)
                selected[:, :, :usable_len] = sel_blocks.repeat_interleave(R, dim=-1)

            # Include trailing incomplete block tokens [((q_pos + 1) // R) * R .. q_pos]
            k_pos = torch.arange(kv_len, device=device).unsqueeze(0)  # [1, kv_len]
            q_pos_1d = torch.arange(past_len, past_len + T, device=device).unsqueeze(1)  # [T, 1]
            tail_start = ((q_pos_1d + 1) // R) * R
            tail_mask = (k_pos >= tail_start) & (k_pos <= q_pos_1d)
            selected = selected | tail_mask.unsqueeze(0)
            return selected.unsqueeze(1)

        # Exact fallback for arbitrary 4D/2D masks (matches Qwen4ExpTextQSAIndexer)
        full_c = full_cos.squeeze(1)  # [B or 1, kv_len, rotary_dim]
        full_s = full_sin.squeeze(1)
        selected_indices = torch.full(
            (B, T, self.token_budget + R - 1),
            -1,
            dtype=torch.long,
            device=device,
        )
        for b_i in range(B):
            cos_b = full_c[0] if full_c.shape[0] == 1 else full_c[b_i]
            sin_b = full_s[0] if full_s.shape[0] == 1 else full_s[b_i]
            for q_i in range(T):
                vis = torch.nonzero(visible_mask[b_i, 0, q_i], as_tuple=False).flatten()
                n_blk = vis.shape[0] // R
                if n_blk > 0:
                    blk_tok = vis[: n_blk * R].view(n_blk, R)
                    grp = raw_keys_full[b_i].index_select(0, blk_tok.flatten()).view(n_blk, R, self.index_head_dim)
                    pooled = self.k_layernorm(grp.float().mean(dim=1).to(raw_keys_full.dtype))
                    starts = blk_tok[:, 0]
                    blk_k = _apply_partial_rope(
                        pooled, cos_b.index_select(0, starts), sin_b.index_select(0, starts), self.rotary_dim
                    )
                    sc = torch.matmul(q_idx[b_i, q_i].float(), blk_k.float().transpose(-1, -2)).transpose(-1, -2)
                    sc = torch.relu(sc).sum(dim=-1) / math.sqrt(self.index_head_dim)
                    top_b = sc.topk(min(self.block_topk, n_blk), dim=0).indices
                    sel_tok = blk_tok.index_select(0, top_b).flatten()
                else:
                    sel_tok = torch.empty(0, dtype=torch.long, device=device)
                tail = vis[n_blk * R :]
                comb = torch.cat((sel_tok, tail))
                keep = min(comb.numel(), selected_indices.shape[-1])
                selected_indices[b_i, q_i, :keep] = comb[:keep]

        out_mask = torch.zeros((B, T, kv_len + 1), dtype=torch.bool, device=device)
        scatter_idx = torch.where(selected_indices >= 0, selected_indices, kv_len)
        out_mask.scatter_(-1, scatter_idx, True)
        return out_mask[..., :kv_len].unsqueeze(1)


class Qwen4GlobalAttnOp(nn.Module):
    """Exact Qwen4 SparseAttention (`GLOBAL` instruction): GQA + 25% RoPE + QK-norm + sigmoid gate + QSA indexer."""

    def __init__(self, config: CounterpointQwen4Config) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.partial_rotary_factor = config.partial_rotary_factor
        self.rotary_dim = int(self.head_dim * self.partial_rotary_factor)
        self.rope_theta = config.rope_theta
        self.attention_dropout = config.attention_dropout
        self.output_gate_type = config.output_gate_type
        self.scaling = self.head_dim ** -0.5

        self.q_proj = nn.Linear(self.hidden_size, self.q_dim * 2, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.q_dim, self.hidden_size, bias=config.attention_bias)
        self.q_norm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.indexer = Qwen4QSAIndexer(config)

        if config.use_per_tick_lora and config.lora_rank > 0:
            self.o_lora: PerTickLoRA | None = PerTickLoRA(
                config.max_ticks, self.q_dim, self.hidden_size, config.lora_rank, config.lora_alpha
            )
        else:
            self.o_lora = None

        self._inv_freq_fp32: torch.Tensor | None = None

    def _get_inv_freq(self, device: torch.device) -> torch.Tensor:
        if self._inv_freq_fp32 is None or self._inv_freq_fp32.device != device:
            self._inv_freq_fp32 = 1.0 / (
                self.rope_theta
                ** (
                    torch.arange(0, self.rotary_dim, 2, dtype=torch.float32, device=device)
                    / float(self.rotary_dim)
                )
            )
        return self._inv_freq_fp32

    def _rope_cos_sin(
        self,
        seq_len: int,
        device: torch.device,
        past_len: int = 0,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self._get_inv_freq(device)
        if position_ids is not None:
            pos = position_ids
            if pos.ndim == 3:
                pos = pos[0]
            pos_f = pos.to(device=device, dtype=torch.float32)
            freqs = pos_f.unsqueeze(-1) * inv_freq
            emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)  # [B, 1, T, rotary_dim]
        else:
            pos_f = torch.arange(past_len, past_len + seq_len, device=device, dtype=torch.float32)
            freqs = pos_f.unsqueeze(-1) * inv_freq
            emb = torch.cat((freqs, freqs), dim=-1).view(1, 1, seq_len, self.rotary_dim)
        return emb.cos(), emb.sin()

    def _repeat_kv(self, kv: torch.Tensor) -> torch.Tensor:
        if self.num_kv_heads == self.num_heads:
            return kv
        return kv.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)

    def _build_visible_mask(
        self,
        B: int,
        T: int,
        kv_len: int,
        past_len: int,
        device: torch.device,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if attention_mask is None:
            return None
        if attention_mask.ndim == 2:
            causal = torch.arange(kv_len, device=device).unsqueeze(0) <= torch.arange(
                past_len, past_len + T, device=device
            ).unsqueeze(1)
            pad_ok = attention_mask[:, -kv_len:].to(torch.bool).view(B, 1, 1, kv_len)
            return causal.view(1, 1, T, kv_len) & pad_ok
        if attention_mask.is_floating_point():
            return attention_mask == 0
        return attention_mask.to(torch.bool)

    def write_kv(
        self,
        x: torch.Tensor,
        *,
        cache: GlobalCache | None = None,
        use_cache: bool = False,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, GlobalCache | None]:
        B, T, _ = x.shape
        past_len = cache.length if cache is not None else 0
        cos, sin = self._rope_cos_sin(T, x.device, past_len=past_len, position_ids=position_ids)

        k_new = self.k_norm(self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        k_new = _apply_partial_rope(k_new, cos, sin, self.rotary_dim)
        v_new = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        idx_k_new = self.indexer.project_keys(x)  # [B, T, indexer_head_dim]

        pos_new: torch.Tensor | None = None
        if position_ids is not None:
            pos_new = (position_ids[0] if position_ids.ndim == 3 else position_ids).to(
                device=x.device, dtype=torch.long
            )

        if use_cache:
            if cache is None:
                init_cap = max(256, 1 << (T - 1).bit_length())
                k_buf = torch.empty(
                    (B, self.num_kv_heads, init_cap, self.head_dim),
                    device=x.device,
                    dtype=k_new.dtype,
                )
                v_buf = torch.empty_like(k_buf)
                idx_buf = torch.empty(
                    (B, init_cap, self.indexer.index_head_dim),
                    device=x.device,
                    dtype=idx_k_new.dtype,
                )
                pos_buf = (
                    torch.empty((B, init_cap), device=x.device, dtype=torch.long)
                    if pos_new is not None
                    else None
                )
                cache = GlobalCache(
                    k_buf=k_buf, v_buf=v_buf, idx_k_buf=idx_buf, pos_buf=pos_buf, length=0
                )
            k_full, v_full, idx_k_full, pos_full = cache.append(
                k_new.detach(),
                v_new.detach(),
                idx_k_new.detach(),
                pos_new.detach() if pos_new is not None else None,
            )
            return k_full, v_full, idx_k_full, pos_full, cache
        return k_new, v_new, idx_k_new, pos_new, None

    def attend_with_kv(
        self,
        x: torch.Tensor,
        k_full: torch.Tensor,
        v_full: torch.Tensor,
        *,
        idx_k_full: torch.Tensor | None = None,
        pos_full: torch.Tensor | None = None,
        tick: int = 0,
        past_len: int = 0,
        selected_mask: torch.Tensor | None = None,
        check_empty: bool = False,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        kv_len = k_full.shape[2]
        if check_empty and selected_mask is not None and not torch.is_grad_enabled():
            if not bool(selected_mask.any()):
                return torch.zeros_like(x)

        cur_cos, cur_sin = self._rope_cos_sin(T, x.device, past_len=past_len, position_ids=position_ids)
        q_raw, gate = torch.chunk(
            self.q_proj(x).view(B, T, self.num_heads, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(B, T, self.q_dim)

        q = self.q_norm(q_raw).transpose(1, 2)
        q = _apply_partial_rope(q, cur_cos, cur_sin, self.rotary_dim)

        visible_mask = self._build_visible_mask(B, T, kv_len, past_len, x.device, attention_mask)

        # Invoke exact QSA indexer whenever context exceeds indexer_budget
        if idx_k_full is not None and kv_len > self.indexer.token_budget:
            if pos_full is not None:
                full_cos, full_sin = self._rope_cos_sin(kv_len, x.device, past_len=0, position_ids=pos_full)
            else:
                full_cos, full_sin = self._rope_cos_sin(kv_len, x.device, past_len=0, position_ids=None)
            qsa_mask = self.indexer.select_mask(
                x,
                idx_k_full,
                cur_cos,
                cur_sin,
                full_cos,
                full_sin,
                past_len=past_len,
                visible_mask=visible_mask,
            )
            if visible_mask is not None:
                allowed = visible_mask & qsa_mask
            else:
                allowed = qsa_mask
        else:
            allowed = visible_mask

        k_rep = self._repeat_kv(k_full)
        v_rep = self._repeat_kv(v_full)
        dropout_p = self.attention_dropout if self.training else 0.0

        if allowed is not None:
            attn_out = F.scaled_dot_product_attention(
                q,
                k_rep,
                v_rep,
                attn_mask=allowed,
                dropout_p=dropout_p,
                is_causal=False,
                scale=self.scaling,
            )
        elif past_len == 0 and kv_len == T:
            attn_out = F.scaled_dot_product_attention(
                q, k_rep, v_rep, dropout_p=dropout_p, is_causal=True, scale=self.scaling
            )
        elif T == 1 and kv_len == past_len + 1:
            attn_out = F.scaled_dot_product_attention(
                q, k_rep, v_rep, dropout_p=dropout_p, is_causal=False, scale=self.scaling
            )
        else:
            causal = torch.arange(kv_len, device=x.device).unsqueeze(0) <= torch.arange(
                past_len, past_len + T, device=x.device
            ).unsqueeze(1)
            attn_out = F.scaled_dot_product_attention(
                q,
                k_rep,
                v_rep,
                attn_mask=causal.unsqueeze(0).unsqueeze(0),
                dropout_p=dropout_p,
                is_causal=False,
                scale=self.scaling,
            )

        attn_out = attn_out.transpose(1, 2).reshape(B, T, self.q_dim).contiguous()
        attn_out = attn_out * torch.sigmoid(gate)

        def _project_o(inp: torch.Tensor) -> torch.Tensor:
            out = self.o_proj(inp)
            if self.o_lora is not None:
                out = out + self.o_lora(inp, tick)
            return out

        if selected_mask is not None and not torch.is_grad_enabled() and T > 1:
            sel_out = _project_o(attn_out[selected_mask])
            delta = torch.zeros_like(x, dtype=sel_out.dtype)
            delta[selected_mask] = sel_out
            return delta

        delta = _project_o(attn_out)
        if selected_mask is not None and not torch.is_grad_enabled():
            delta = delta * selected_mask.to(delta.dtype).unsqueeze(-1)
        return delta

    def forward(
        self,
        x: torch.Tensor,
        *,
        tick: int = 0,
        selected_mask: torch.Tensor | None = None,
        cache: GlobalCache | None = None,
        use_cache: bool = False,
        check_empty: bool = False,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, GlobalCache | None]:
        past_len = cache.length if cache is not None else 0
        if check_empty and selected_mask is not None and not use_cache and not torch.is_grad_enabled():
            if not bool(selected_mask.any()):
                return torch.zeros_like(x), None

        k_full, v_full, idx_k_full, pos_full, new_cache = self.write_kv(
            x, cache=cache, use_cache=use_cache, position_ids=position_ids
        )
        delta = self.attend_with_kv(
            x,
            k_full,
            v_full,
            idx_k_full=idx_k_full,
            pos_full=pos_full,
            tick=tick,
            past_len=past_len,
            selected_mask=selected_mask,
            check_empty=check_empty,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        return delta, new_cache


class Qwen4MLP(nn.Module):
    """SwiGLU MLP (used for the MoE shared expert, with optional per-tick LoRA)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        max_ticks: int = 16,
        lora_rank: int = 0,
        lora_alpha: float = 16.0,
        use_per_tick_lora: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

        if use_per_tick_lora and lora_rank > 0:
            self.gate_lora: PerTickLoRA | None = PerTickLoRA(
                max_ticks, self.hidden_size, self.intermediate_size, lora_rank, lora_alpha
            )
            self.up_lora: PerTickLoRA | None = PerTickLoRA(
                max_ticks, self.hidden_size, self.intermediate_size, lora_rank, lora_alpha
            )
            self.down_lora: PerTickLoRA | None = PerTickLoRA(
                max_ticks, self.intermediate_size, self.hidden_size, lora_rank, lora_alpha
            )
        else:
            self.gate_lora = None
            self.up_lora = None
            self.down_lora = None

    def forward(self, x: torch.Tensor, tick: int = 0) -> torch.Tensor:
        g = self.gate_proj(x)
        if self.gate_lora is not None:
            g = g + self.gate_lora(x, tick)
        u = self.up_proj(x)
        if self.up_lora is not None:
            u = u + self.up_lora(x, tick)
        act = F.silu(g) * u
        out = self.down_proj(act)
        if self.down_lora is not None:
            out = out + self.down_lora(act, tick)
        return out


class Qwen4TopKRouter(nn.Module):
    """Top-K MoE router matching `Qwen4ExpTextTopKRouter`."""

    def __init__(self, config: CounterpointQwen4Config) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.norm_topk_prob = config.norm_topk_prob
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(flat, self.weight)
        router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
        top_vals, top_idx = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return router_logits, top_vals.to(flat.dtype), top_idx


class Qwen4Experts(nn.Module):
    """Vectorized/grouped 3D-parameter MoE experts (`gate_up_proj`, `down_proj`)."""

    def __init__(self, config: CounterpointQwen4Config) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        N = hidden_states.shape[0]
        if N == 0:
            return torch.zeros_like(hidden_states)

        K = top_k_index.shape[1]
        flat_experts = top_k_index.reshape(-1)
        flat_weights = top_k_weights.reshape(-1)

        # Group token-expert assignments by expert id for zero one-hot memory overhead
        order = torch.argsort(flat_experts, stable=True)
        sorted_experts = flat_experts[order]
        sorted_tok = torch.div(order, K, rounding_mode="floor")
        sorted_w = flat_weights[order]
        x_sorted = hidden_states.index_select(0, sorted_tok)

        counts = torch.bincount(sorted_experts, minlength=self.num_experts)
        offsets = torch.zeros(self.num_experts + 1, dtype=torch.long, device=counts.device)
        offsets[1:] = counts.cumsum(dim=0)
        active_experts = torch.nonzero(counts, as_tuple=False).squeeze(-1).tolist()

        out = torch.zeros_like(hidden_states)
        offsets_list = offsets.tolist()
        for exp_idx in active_experts:
            start = offsets_list[exp_idx]
            end = offsets_list[exp_idx + 1]
            x_e = x_sorted[start:end]
            gate, up = F.linear(x_e, self.gate_up_proj[exp_idx]).chunk(2, dim=-1)
            act = F.silu(gate) * up
            y_e = F.linear(act, self.down_proj[exp_idx])
            y_e = y_e * sorted_w[start:end].unsqueeze(-1)
            out.index_add_(0, sorted_tok[start:end], y_e.to(out.dtype))

        return out


class Qwen4RefineMoEOp(nn.Module):
    """Exact Qwen4 256-expert MoE + shared expert (`REFINE` instruction)."""

    def __init__(self, config: CounterpointQwen4Config) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.gate = Qwen4TopKRouter(config)
        self.experts = Qwen4Experts(config)
        self.shared_expert = Qwen4MLP(
            config.hidden_size,
            config.shared_expert_intermediate_size,
            max_ticks=config.max_ticks,
            lora_rank=config.lora_rank,
            lora_alpha=config.lora_alpha,
            use_per_tick_lora=config.use_per_tick_lora,
        )
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def _apply_flat(self, x_flat: torch.Tensor, tick: int) -> torch.Tensor:
        if x_flat.shape[0] == 0:
            return torch.zeros_like(x_flat)
        shared_out = self.shared_expert(x_flat, tick=tick)
        shared_gate = torch.sigmoid(self.shared_expert_gate(x_flat))
        shared_out = shared_gate * shared_out
        _, routing_weights, selected_experts = self.gate(x_flat)
        expert_out = self.experts(x_flat, selected_experts, routing_weights)
        return expert_out + shared_out

    def forward(
        self,
        x: torch.Tensor,
        *,
        tick: int = 0,
        selected_mask: torch.Tensor | None = None,
        check_empty: bool = False,
    ) -> torch.Tensor:
        B, T, D = x.shape
        if selected_mask is not None and not torch.is_grad_enabled():
            if T == 1:
                out = self._apply_flat(x.reshape(-1, D), tick).view(B, T, D)
                return out * selected_mask.to(out.dtype).unsqueeze(-1)
            if check_empty and not bool(selected_mask.any()):
                return torch.zeros_like(x)
            sel_out = self._apply_flat(x[selected_mask], tick)
            delta = torch.zeros_like(x, dtype=sel_out.dtype)
            delta[selected_mask] = sel_out
            return delta
        return self._apply_flat(x.reshape(-1, D), tick).view(B, T, D)


class Qwen4VMCore(nn.Module):
    """One shared Counterpoint VM core containing Qwen4 `local_op`, `global_op`, `refine_op`, and `attn_hc`/`mlp_hc`."""

    def __init__(self, config: CounterpointQwen4Config) -> None:
        super().__init__()
        self.attn_hc = HyperConnection(config, use_combine=True)
        self.mlp_hc = HyperConnection(config, use_combine=True)
        self.local_op = Qwen4LocalGDNOp(config)
        self.global_op = Qwen4GlobalAttnOp(config)
        self.refine_op = Qwen4RefineMoEOp(config)


@dataclass
class SchedulerDecision:
    logits: torch.Tensor   # [B, T, 4] float32
    probs: torch.Tensor    # [B, T, 4] float32
    op: torch.Tensor       # [B, T] long in {0, 1, 2, 3}
    entropy: torch.Tensor  # scalar float32


class Qwen4CausalScheduler(nn.Module):
    """Counterpoint causal instruction scheduler with Fourier continuous depth, decoupled op clocks, and price dial."""

    def __init__(self, config: CounterpointQwen4Config) -> None:
        super().__init__()
        self.d_model = config.hidden_size
        self.max_ticks = config.max_ticks
        self.min_ticks = config.min_ticks
        self.min_global_tick = config.min_global_tick
        self.halt_bias = config.halt_bias
        self.temperature = config.scheduler_temperature
        self.gumbel_noise_std = config.gumbel_noise_std
        self.price_conditioned = config.price_conditioned
        self.use_residual_norm = config.use_residual_norm
        self.continuous_depth = config.continuous_depth
        self.decoupled_op_clocks = config.decoupled_op_clocks
        self.balance_bias_rate = config.balance_bias_rate
        self.balance_bias_decay = config.balance_bias_decay
        self.min_op_share = config.min_op_share

        self.state_norm = _SchedulerRMSNorm(self.d_model, eps=config.rms_norm_eps)
        self.delta_norm = _SchedulerRMSNorm(self.d_model, eps=config.rms_norm_eps)

        if self.continuous_depth:
            self.tick_embed: nn.Embedding | None = None
            self.depth_fourier: FourierDepthFeatures | None = FourierDepthFeatures(
                num_freqs=config.num_fourier_freqs
            )
            self.depth_proj: nn.Sequential | None = nn.Sequential(
                nn.Linear(self.depth_fourier.out_dim, config.scheduler_tick_embed_dim, bias=True),
                nn.SiLU(),
                nn.Linear(config.scheduler_tick_embed_dim, config.scheduler_tick_embed_dim, bias=True),
            )
        else:
            self.tick_embed = nn.Embedding(self.max_ticks, config.scheduler_tick_embed_dim)
            self.depth_fourier = None
            self.depth_proj = None

        in_dim = (
            2 * self.d_model
            + config.scheduler_tick_embed_dim
            + 8  # op_clocks (3) + prev_op (4) + budget (1)
            + (2 if self.price_conditioned else 0)
            + (1 if self.use_residual_norm else 0)
        )
        h_dim = config.scheduler_hidden_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, h_dim, bias=False),
            nn.SiLU(),
            nn.Linear(h_dim, h_dim, bias=False),
            nn.SiLU(),
            nn.Linear(h_dim, len(INSTRUCTIONS), bias=True),
        )
        self.tick_op_bias = nn.Parameter(torch.zeros(self.max_ticks, len(INSTRUCTIONS)))
        self.price_head: nn.Linear | None = (
            nn.Linear(2, len(INSTRUCTIONS), bias=False) if self.price_conditioned else None
        )
        self._reset_head()

        self._budgets_fp32: torch.Tensor | None = None
        self._commit_suppress_fp32: torch.Tensor | None = None
        self._global_suppress_fp32: torch.Tensor | None = None
        self._default_price_feats_fp32: torch.Tensor | None = None
        self._default_compute_price = float(config.default_compute_price)
        self.register_buffer(
            "balance_bias", torch.zeros(len(INSTRUCTIONS), dtype=torch.float32), persistent=True
        )
        self._balance_step = 0

    def _get_budgets(self, device: torch.device) -> torch.Tensor:
        if self._budgets_fp32 is None or self._budgets_fp32.device != device:
            self._budgets_fp32 = torch.tensor(
                [(self.max_ticks - t) / float(self.max_ticks) for t in range(self.max_ticks)],
                dtype=torch.float32,
                device=device,
            )
        return self._budgets_fp32

    def _get_commit_suppress(self, device: torch.device) -> torch.Tensor:
        if self._commit_suppress_fp32 is None or self._commit_suppress_fp32.device != device:
            self._commit_suppress_fp32 = torch.tensor(
                [0.0, 0.0, 0.0, -1e9], dtype=torch.float32, device=device
            )
        return self._commit_suppress_fp32

    def _get_global_suppress(self, device: torch.device) -> torch.Tensor:
        if self._global_suppress_fp32 is None or self._global_suppress_fp32.device != device:
            self._global_suppress_fp32 = torch.tensor(
                [0.0, -1e9, 0.0, 0.0], dtype=torch.float32, device=device
            )
        return self._global_suppress_fp32

    def _get_default_price_feats(self, device: torch.device) -> torch.Tensor:
        if self._default_price_feats_fp32 is None or self._default_price_feats_fp32.device != device:
            scaled_default = self._default_compute_price * 100.0
            self._default_price_feats_fp32 = torch.tensor(
                [[[math.log1p(max(scaled_default, 0.0)), scaled_default]]],
                dtype=torch.float32,
                device=device,
            )
        return self._default_price_feats_fp32

    def _reset_head(self) -> None:
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[COMMIT] = self.halt_bias
            if getattr(self, "price_head", None) is not None:
                self.price_head.weight.zero_()
                self.price_head.weight[COMMIT, 0] = 0.5

    def _price_features(
        self,
        compute_price: float | torch.Tensor | None,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        default_pf = self._get_default_price_feats(device)
        if compute_price is None:
            return default_pf.expand(batch_size, seq_len, 2)
        if isinstance(compute_price, torch.Tensor):
            p = compute_price.to(device=device, dtype=torch.float32)
            if p.ndim == 0:
                p = p.view(1, 1, 1)
            elif p.ndim == 1:
                p = p.view(1, 1, 1) if p.shape[0] == 1 else p.view(batch_size, 1, 1)
            elif p.ndim == 2:
                p = p.unsqueeze(-1)
            elif p.ndim != 3:
                raise ValueError(f"Unsupported compute_price shape: {tuple(compute_price.shape)}")
            scaled = p.expand(batch_size, seq_len, 1) * 100.0
            return torch.cat((torch.log1p(scaled.clamp_min(0.0)), scaled), dim=-1)
        scaled = float(compute_price) * 100.0
        f0 = default_pf.new_full((1, 1, 1), math.log1p(max(scaled, 0.0)))
        f1 = default_pf.new_full((1, 1, 1), scaled)
        return torch.cat((f0, f1), dim=-1).expand(batch_size, seq_len, 2)

    def forward(
        self,
        h_bar: torch.Tensor,
        h0: torch.Tensor,
        exec_counts: torch.Tensor,
        prev_op: torch.Tensor,
        alive: torch.Tensor,
        tick: int,
        *,
        noise_scale: float = 1.0,
        use_balance_bias: bool = True,
        compute_entropy: bool = True,
        compute_price: float | torch.Tensor | None = None,
        active_max_ticks: int | None = None,
        residual_ratio: torch.Tensor | None = None,
        depth_s: float | torch.Tensor | None = None,
        op_depths: torch.Tensor | None = None,
        allow_global: bool = True,
    ) -> SchedulerDecision:
        B, T, _ = h_bar.shape
        device = h_bar.device
        denom_ticks = float(active_max_ticks if active_max_ticks is not None else self.max_ticks)
        s_val_fallback = (tick + 1) / max(denom_ticks, 1.0)
        if depth_s is not None:
            s_float = float(depth_s.item()) if isinstance(depth_s, torch.Tensor) else float(depth_s)
        else:
            s_float = s_val_fallback

        if self.continuous_depth and active_max_ticks is not None and active_max_ticks != self.max_ticks:
            ds_approx = 1.0 / max(denom_ticks, 1.0)
            s_mid = max(s_float - 0.5 * ds_approx, 0.0)
            tick_idx = min(max(int(s_mid * self.max_ticks), 0), self.max_ticks - 1)
        else:
            tick_idx = min(tick, self.max_ticks - 1)

        with torch.autocast(device_type=device.type, enabled=False):
            h_f = self.state_norm(h_bar.float())
            diff_f = self.delta_norm((h_bar - h0).float())

            if self.continuous_depth and self.depth_proj is not None and self.depth_fourier is not None:
                s_tensor = (
                    depth_s.to(device=device, dtype=torch.float32)
                    if isinstance(depth_s, torch.Tensor)
                    else torch.tensor(s_float, dtype=torch.float32, device=device)
                )
                dp_dtype = self.depth_proj[0].weight.dtype
                phi_s = self.depth_fourier(s_tensor).to(dp_dtype)
                tick_emb = self.depth_proj(phi_s).view(1, 1, -1).expand(B, T, -1).float()
                budget = (1.0 - s_tensor).clamp(min=0.0).view(1, 1, 1).expand(B, T, 1)
            else:
                assert self.tick_embed is not None
                tick_emb = self.tick_embed.weight[tick_idx].view(1, 1, -1).expand(B, T, -1).float()
                budgets = self._get_budgets(device)
                if active_max_ticks is None or active_max_ticks == self.max_ticks:
                    budget = budgets[tick_idx].view(1, 1, 1).expand(B, T, 1)
                else:
                    budget_val = max(active_max_ticks - tick, 1) / float(active_max_ticks)
                    budget = budgets.new_full((1, 1, 1), budget_val).expand(B, T, 1)

            if self.decoupled_op_clocks and op_depths is not None:
                counts_norm = op_depths.float()
            else:
                denom_cnt = float(
                    active_max_ticks
                    if (self.continuous_depth and active_max_ticks is not None)
                    else max(self.max_ticks, 1)
                )
                counts_norm = exec_counts.float() * (1.0 / max(denom_cnt, 1.0))

            pieces = [h_f, diff_f, tick_emb, counts_norm, prev_op.float(), budget]
            price_feats: torch.Tensor | None = None
            if self.price_conditioned:
                price_feats = self._price_features(compute_price, B, T, device)
                pieces.append(price_feats)
            if self.use_residual_norm:
                r_feat = (
                    residual_ratio.float()
                    if residual_ratio is not None
                    else torch.zeros((B, T, 1), device=device, dtype=torch.float32)
                )
                pieces.append(r_feat)
            feats = torch.cat(pieces, dim=-1)

            net_dtype = self.net[0].weight.dtype
            logits = self.net(feats.to(net_dtype)).float()
            logits = logits + self.tick_op_bias[tick_idx].float()
            if self.price_conditioned and self.price_head is not None and price_feats is not None:
                logits = logits + self.price_head(price_feats.to(self.price_head.weight.dtype)).float()
            if tick < self.min_ticks:
                logits = logits + self._get_commit_suppress(device)
            if tick < self.min_global_tick or not allow_global:
                logits = logits + self._get_global_suppress(device)

            probs = F.softmax(logits * (1.0 / self.temperature), dim=-1)

            sel = logits
            if self.training and self.gumbel_noise_std > 0.0 and noise_scale > 0.0:
                u = torch.rand_like(sel).clamp_(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u))
                sel = sel + gumbel * (self.gumbel_noise_std * noise_scale)
            if self.training and use_balance_bias and self.balance_bias_rate > 0.0:
                sel = sel + self.balance_bias.float()

            op = sel.argmax(dim=-1)
            op = torch.where(alive, op, op.new_full((), COMMIT))

            if compute_entropy:
                p_safe = probs.clamp_min(1e-12)
                tok_ent = -(p_safe * p_safe.log()).sum(dim=-1)
                alive_f = alive.float()
                denom = alive_f.sum().clamp_min(1.0)
                entropy = (tok_ent * alive_f).sum() / denom
            else:
                entropy = probs.new_zeros(())

        return SchedulerDecision(logits=logits, probs=probs, op=op, entropy=entropy)

    @torch.no_grad()
    def update_balance_bias(self, op_counts: torch.Tensor) -> None:
        rate = self.balance_bias_rate
        if rate <= 0.0:
            return
        exec_counts = op_counts[:3].float()
        total = exec_counts.sum()
        if total <= 0:
            return
        shares = exec_counts / total
        decay = self.balance_bias_decay ** self._balance_step
        step = torch.zeros(len(INSTRUCTIONS), device=self.balance_bias.device)
        floor = self.min_op_share
        ceil = 1.0 - 2.0 * floor
        step[:3] = torch.where(
            shares < floor,
            torch.full_like(shares, rate * decay),
            torch.where(shares > ceil, torch.full_like(shares, -rate * decay), torch.zeros_like(shares)),
        )
        self.balance_bias.add_(step)
        self.balance_bias[:3].sub_(self.balance_bias[:3].mean())
        self.balance_bias[COMMIT] = 0.0
        self._balance_step += 1


@dataclass
class CounterpointQwen4CausalLMOutput(CausalLMOutputWithPast):
    """CausalLM output with Counterpoint VM auxiliary losses and execution trace."""

    task_loss: torch.FloatTensor | None = None
    compute_loss: torch.FloatTensor | None = None
    entropy_loss: torch.FloatTensor | None = None
    prior_loss: torch.FloatTensor | None = None
    global_floor_loss: torch.FloatTensor | None = None
    trace: dict[str, Any] | None = None


class CounterpointQwen4ForCausalLM(PreTrainedModel, GenerationMixin):
    """Counterpoint continuous-ODE Neural Virtual Machine upcycled from Qwen4-35B-A3B."""

    config_class = CounterpointQwen4Config
    base_model_prefix = ""
    supports_gradient_checkpointing = True
    _tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}
    _no_split_modules = ["Qwen4VMCore"]
    _skip_keys_device_placement = ["past_key_values"]

    def __init__(self, config: CounterpointQwen4Config) -> None:
        super().__init__(config)
        self.config = config
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.max_ticks = config.max_ticks
        self.num_cores = config.num_cores
        self._ticks_per_core = max(config.max_ticks // config.num_cores, 1)
        self.core_schedule = tuple(config.core_schedule) if config.core_schedule is not None else None
        self.kv_write_ticks = tuple(config.kv_write_ticks)
        self._kv_write_map = {t: i for i, t in enumerate(self.kv_write_ticks)}
        self.kv_write_depths = tuple(
            (float(t) + 0.5) / float(max(config.max_ticks, 1)) for t in self.kv_write_ticks
        )
        self.continuous_depth = bool(config.continuous_depth)
        self.ode_step_scaling = bool(config.ode_step_scaling)
        self.decoupled_op_clocks = bool(config.decoupled_op_clocks)

        d = config.hidden_size
        self.embed_tokens = nn.Embedding(config.vocab_size, d, padding_idx=config.pad_token_id)
        self.cores = nn.ModuleList([Qwen4VMCore(config) for _ in range(config.num_cores)])
        self.hyper_connection_mixer = HyperConnection(config, use_combine=False)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)

        if self.continuous_depth:
            self.depth_scale: ContinuousDepthScale | None = ContinuousDepthScale(
                3, d, init_scale=1.0, num_freqs=config.num_fourier_freqs
            )
            self.register_parameter("tick_scale", None)
        else:
            self.depth_scale = None
            self.tick_scale = nn.Parameter(torch.ones(config.max_ticks, 3, d))

        self.scheduler = Qwen4CausalScheduler(config)

        self._cost_weights_vals = (
            float(config.local_cost),
            float(config.global_cost),
            float(config.refine_cost),
            0.0,
        )
        self._cost_weights_fp32: torch.Tensor | None = None

        self._use_grad_checkpointing = False
        self.gradient_checkpointing = False
        self._gradient_checkpointing_func = functools.partial(torch_checkpoint, use_reentrant=False)

        self.post_init()
        if not _HAS_TRANSFORMERS and config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        std = getattr(self.config, "initializer_range", 0.02)
        if isinstance(module, Qwen4RMSNorm):
            nn.init.zeros_(module.weight)
        elif isinstance(module, (Qwen4RMSNormGated, _SchedulerRMSNorm)):
            nn.init.ones_(module.weight)
        elif isinstance(module, Qwen4LocalGDNOp):
            nn.init.ones_(module.dt_bias)
            module.A_log.copy_(
                torch.empty(module.num_v_heads, device=module.A_log.device).uniform_(0.01, 16.0).log_()
            )
        elif isinstance(module, Qwen4GlobalAttnOp):
            module._inv_freq_fp32 = None
        elif isinstance(module, Qwen4Experts):
            nn.init.normal_(module.gate_up_proj, mean=0.0, std=std)
            nn.init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, Qwen4TopKRouter):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, PerTickLoRA):
            nn.init.normal_(module.lora_a, mean=0.0, std=(module.in_features ** -0.5))
            nn.init.zeros_(module.lora_b)
        elif isinstance(module, ContinuousDepthScale):
            module.base.fill_(module.init_scale)
            nn.init.zeros_(module.net[-1].weight)
            nn.init.zeros_(module.net[-1].bias)
        elif isinstance(module, Qwen4CausalScheduler):
            module._reset_head()
        elif isinstance(module, CounterpointQwen4ForCausalLM):
            if module.tick_scale is not None:
                nn.init.ones_(module.tick_scale)
        elif isinstance(module, nn.Linear):
            if module is self.scheduler.net[-1] or module is getattr(self.scheduler, "price_head", None):
                self.scheduler._reset_head()
            elif self.depth_scale is not None and module is self.depth_scale.net[-1]:
                nn.init.zeros_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            else:
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight[module.padding_idx].zero_()
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs: dict[str, Any] | None = None
    ) -> None:
        kwargs = (
            {"use_reentrant": False}
            if gradient_checkpointing_kwargs is None
            else dict(gradient_checkpointing_kwargs)
        )
        if "use_reentrant" not in kwargs:
            kwargs["use_reentrant"] = False
        self._gradient_checkpointing_func = functools.partial(torch_checkpoint, **kwargs)
        self._use_grad_checkpointing = True
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self._use_grad_checkpointing = False
        self.gradient_checkpointing = False

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed_tokens = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.lm_head = new_embeddings

    def core_of_tick(self, tick: int) -> int:
        if self.core_schedule is not None:
            return self.core_schedule[min(tick, len(self.core_schedule) - 1)]
        if self.num_cores == 1:
            return 0
        return min(tick // self._ticks_per_core, self.num_cores - 1)

    def core_of_depth(self, depth_mid: float) -> int:
        if self.core_schedule is not None:
            idx = min(max(int(depth_mid * len(self.core_schedule)), 0), len(self.core_schedule) - 1)
            return self.core_schedule[idx]
        if self.num_cores == 1:
            return 0
        return min(max(int(depth_mid * self.num_cores), 0), self.num_cores - 1)

    def kv_bank_for_tick(self, tick: int) -> int | None:
        bank = None
        for idx, wt in enumerate(self.kv_write_ticks):
            if tick >= wt:
                bank = idx
        return bank

    def _run_tick_stateless(
        self,
        tick: int,
        s_val: float,
        ds_val: float,
        active_max_ticks: int,
        H: torch.Tensor,
        h0: torch.Tensor,
        H0_full: torch.Tensor,
        exec_counts: torch.Tensor,
        op_depths: torch.Tensor | None,
        prev_op: torch.Tensor,
        alive: torch.Tensor,
        residual_ratio: torch.Tensor | None,
        survival: torch.Tensor,
        expected_compute: torch.Tensor,
        k_read_in: torch.Tensor | None,
        v_read_in: torch.Tensor | None,
        idx_k_read_in: torch.Tensor | None,
        pos_read_in: torch.Tensor | None,
        *,
        write_kv_now: bool,
        has_kv_ready: bool,
        same_tick_write_read: bool,
        spring_k: float,
        noise_scale: float,
        use_balance_bias: bool,
        need_entropy: bool,
        compute_price: float | torch.Tensor | None,
        force_program: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Single VM tick body with pure tensor inputs/outputs for gradient checkpointing."""
        device = H.device
        tick_idx = min(tick, self.max_ticks - 1)
        s_mid = s_val - 0.5 * ds_val
        s_tensor = H.new_tensor(s_val, dtype=torch.float32) if self.continuous_depth else None
        step_ratio = (ds_val * float(self.max_ticks)) if self.ode_step_scaling else 1.0

        core_idx = self.core_of_depth(s_mid) if self.continuous_depth else self.core_of_tick(tick)
        core = self.cores[core_idx]

        h_bar = H.mean(dim=-2)  # [B, T, D]
        decision = self.scheduler(
            h_bar,
            h0,
            exec_counts,
            prev_op,
            alive,
            tick,
            noise_scale=noise_scale,
            use_balance_bias=use_balance_bias,
            compute_entropy=need_entropy,
            compute_price=compute_price,
            active_max_ticks=active_max_ticks,
            residual_ratio=residual_ratio,
            depth_s=s_tensor,
            op_depths=op_depths,
            allow_global=has_kv_ready,
        )

        op = decision.op
        if force_program is not None:
            op = torch.where(
                alive,
                force_program[min(tick, force_program.shape[0] - 1)].to(device),
                op.new_full((), COMMIT),
            )
        probs = decision.probs
        commit_now = alive & (op == COMMIT)

        if self._cost_weights_fp32 is None or self._cost_weights_fp32.device != device:
            self._cost_weights_fp32 = torch.tensor(
                self._cost_weights_vals, dtype=torch.float32, device=device
            )
        expected_compute = (
            expected_compute + survival * (probs * self._cost_weights_fp32).sum(dim=-1) * step_ratio
        )
        survival = survival * (1.0 - probs[..., COMMIT])

        if self.continuous_depth and self.depth_scale is not None and s_tensor is not None:
            scales = self.depth_scale(s_tensor).to(H.dtype)
            s_local, s_global, s_refine = scales[LOCAL], scales[GLOBAL], scales[REFINE]
        else:
            assert self.tick_scale is not None
            s_local = self.tick_scale[tick_idx, LOCAL].to(H.dtype)
            s_global = self.tick_scale[tick_idx, GLOBAL].to(H.dtype)
            s_refine = self.tick_scale[tick_idx, REFINE].to(H.dtype)

        x_attn, inj_attn = core.attn_hc(H)
        x_mlp, inj_mlp = core.mlp_hc(H)

        d_local, _ = core.local_op(
            x_attn, tick=tick, use_cache=False, attention_mask=attention_mask
        )
        inj_local = HyperConnection.inject(d_local * s_local, inj_attn)

        k_written: torch.Tensor | None = None
        v_written: torch.Tensor | None = None
        idx_k_written: torch.Tensor | None = None
        pos_written: torch.Tensor | None = None

        use_kv_banks = len(self.kv_write_ticks) > 0
        if use_kv_banks:
            if write_kv_now:
                k_written, v_written, idx_k_written, pos_written, _ = core.global_op.write_kv(
                    x_attn, use_cache=False, position_ids=position_ids
                )
            if same_tick_write_read and k_written is not None and v_written is not None:
                k_use, v_use, idx_k_use, pos_use = k_written, v_written, idx_k_written, pos_written
            elif k_read_in is not None and v_read_in is not None:
                k_use, v_use, idx_k_use, pos_use = k_read_in, v_read_in, idx_k_read_in, pos_read_in
            else:
                k_use = v_use = idx_k_use = pos_use = None

            if k_use is None or v_use is None:
                d_global = torch.zeros_like(x_attn)
            else:
                d_global = (
                    core.global_op.attend_with_kv(
                        x_attn,
                        k_use,
                        v_use,
                        idx_k_full=idx_k_use,
                        pos_full=pos_use,
                        tick=tick,
                        past_len=0,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                    )
                    * s_global
                )
        else:
            d_global, _ = core.global_op(
                x_attn,
                tick=tick,
                use_cache=False,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
            d_global = d_global * s_global
        inj_global = HyperConnection.inject(d_global, inj_attn)

        d_refine = core.refine_op(x_mlp, tick=tick) * s_refine
        inj_refine = HyperConnection.inject(d_refine, inj_mlp)

        # Hard 1-of-4 dispatch + straight-through counterfactual credit across all 3 ops
        stacked = torch.stack((inj_local, inj_global, inj_refine), dim=-3)  # [B, T, 3, hc, D]
        alive_f = alive.to(stacked.dtype).unsqueeze(-1)  # [B, T, 1]
        y_hard_ops = F.one_hot(op, num_classes=4)[..., :3].to(stacked.dtype) * alive_f
        hard_delta = (y_hard_ops[..., None, None] * stacked).sum(dim=-3)
        p_ops = probs[..., :3].to(stacked.dtype) * alive_f
        st_credit = ((p_ops - p_ops.detach())[..., None, None] * stacked.detach()).sum(dim=-3)
        delta = hard_delta + st_credit

        if spring_k > 0.0:
            active_mask = alive & (~commit_now)
            spring_pull = torch.where(
                active_mask[..., None, None],
                spring_k * (H.float() - H0_full.float()),
                0.0,
            )
            eff_delta = (delta.float() - spring_pull).to(delta.dtype)
        else:
            eff_delta = delta

        step_delta = eff_delta * step_ratio if self.ode_step_scaling else eff_delta
        H = H + step_delta

        if residual_ratio is not None:
            d_rms = eff_delta.detach().float().square().mean(dim=(-2, -1)).unsqueeze(-1).sqrt()
            h_rms = H.detach().float().square().mean(dim=(-2, -1)).unsqueeze(-1).sqrt()
            residual_ratio_out: torch.Tensor | None = torch.log((d_rms + 1e-4) / (h_rms + 1e-4))
        else:
            residual_ratio_out = None

        op_onehot = F.one_hot(op, num_classes=4).float()
        alive_mask_f = alive.float().unsqueeze(-1)
        exec_counts = exec_counts + op_onehot[..., :3] * alive_mask_f
        if op_depths is not None:
            op_depths = op_depths + op_onehot[..., :3] * (alive_mask_f * ds_val)
        prev_op = torch.where(alive.unsqueeze(-1), op_onehot, prev_op)
        next_alive = alive & ~commit_now

        return (
            H,
            exec_counts,
            op_depths,
            prev_op,
            next_alive,
            residual_ratio_out,
            survival,
            expected_compute,
            decision.logits,
            decision.probs,
            decision.entropy,
            op,
            k_written,
            v_written,
            idx_k_written,
            pos_written,
        )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        labels: torch.LongTensor | None = None,
        past_key_values: CounterpointQwen4Cache | None = None,
        use_cache: bool | None = None,
        compute_price: float | torch.Tensor | None = None,
        active_max_ticks: int | None = None,
        force_program: torch.Tensor | None = None,
        return_trace: bool = False,
        schedule_prior: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        noise_scale: float = 1.0,
        use_balance_bias: bool = True,
        logits_to_keep: int | torch.Tensor = 0,
        min_global_share: float = 0.0,
        global_floor_coef: float = 0.0,
        h0_spring_k: float | None = None,
        loopcd_omega: float | None = None,
        **kwargs: Any,
    ) -> CounterpointQwen4CausalLMOutput:
        if inputs_embeds is not None:
            h0 = inputs_embeds
            B, T, _ = h0.shape
            device = h0.device
        elif input_ids is not None:
            if input_ids.ndim != 2:
                raise ValueError(f"input_ids must have shape [B, T], got {tuple(input_ids.shape)}")
            B, T = input_ids.shape
            device = input_ids.device
            h0 = self.embed_tokens(input_ids)
        else:
            raise ValueError("Either input_ids or inputs_embeds must be provided")

        spring_k = float(self.config.h0_spring_k if h0_spring_k is None else h0_spring_k)
        if spring_k < 0.0:
            raise ValueError("h0_spring_k must be non-negative")
        omega = float(self.config.loopcd_omega if loopcd_omega is None else loopcd_omega)

        use_cache = bool(self.config.use_cache if use_cache is None else use_cache)
        num_ticks = self.max_ticks if active_max_ticks is None else int(active_max_ticks)
        if num_ticks < 1:
            raise ValueError("active_max_ticks must be >= 1")

        ds_val = 1.0 / float(num_ticks)
        s_vals = [(t + 1) * ds_val for t in range(num_ticks)]
        s_vals[-1] = 1.0

        # Initialize 4-register Hyper-Connection VM state H: [B, T, hc_count, D]
        H0_full = h0.unsqueeze(-2).expand(B, T, self.hc_count, self.hidden_size)
        H = H0_full.clone()

        alive = torch.ones((B, T), dtype=torch.bool, device=device)
        exec_counts = torch.zeros((B, T, 3), dtype=torch.float32, device=device)
        op_depths = (
            torch.zeros((B, T, 3), dtype=torch.float32, device=device)
            if self.decoupled_op_clocks
            else None
        )
        prev_op = torch.zeros((B, T, 4), dtype=torch.float32, device=device)
        residual_ratio: torch.Tensor | None = (
            torch.zeros((B, T, 1), dtype=torch.float32, device=device)
            if self.config.use_residual_norm
            else None
        )
        halt_step = torch.full((B, T), num_ticks, dtype=torch.long, device=device)
        survival = torch.ones((B, T), dtype=torch.float32, device=device)
        expected_compute = torch.zeros((B, T), dtype=torch.float32, device=device)

        entropies: list[torch.Tensor] = []
        prior_losses: list[torch.Tensor] = []
        op_totals = torch.zeros(len(INSTRUCTIONS), device=device, dtype=torch.long)
        need_g_floor = float(min_global_share) > 0.0 and float(global_floor_coef) > 0.0
        g_prob_sum = torch.zeros((), dtype=torch.float32, device=device)
        g_alive_sum = torch.zeros((), dtype=torch.float32, device=device)

        use_kv_banks = len(self.kv_write_ticks) > 0
        if use_cache:
            if past_key_values is not None:
                next_cache = past_key_values
                if len(next_cache.local_ticks) < num_ticks:
                    next_cache.local_ticks.extend([None] * (num_ticks - len(next_cache.local_ticks)))
            else:
                next_cache = CounterpointQwen4Cache.empty(
                    num_ticks, num_kv_banks=len(self.kv_write_ticks)
                )
            bank_past_len = (
                past_key_values.seq_len() if (use_kv_banks and past_key_values is not None) else 0
            )
        else:
            next_cache = None
            bank_past_len = 0

        bank_kv: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None
        ] = [None] * len(self.kv_write_ticks)
        bank_written: list[bool] = [False] * len(self.kv_write_ticks)

        sparse_eval = not torch.is_grad_enabled()
        check_empty = sparse_eval and T > 1
        need_entropy = self.training or return_trace
        use_ckpt = (
            (self._use_grad_checkpointing or self.gradient_checkpointing)
            and self.training
            and torch.is_grad_enabled()
            and not use_cache
        )

        use_loopcd = (omega != 0.0) and (num_ticks >= 2)
        lcd_early = max(0, min(num_ticks - 2, num_ticks // 2 - 1))
        H_loopcd_early: torch.Tensor | None = None

        programs_trace: list[torch.Tensor] = []
        alive_trace: list[torch.Tensor] = []
        probs_trace: list[torch.Tensor] = []
        ticks_executed = 0

        for tick in range(num_ticks):
            if sparse_eval and not use_cache and not bool(alive.any()):
                break
            ticks_executed = tick + 1
            tick_idx = min(tick, self.max_ticks - 1)
            s_val = s_vals[tick]
            s_mid = s_val - 0.5 * ds_val
            step_ratio = (ds_val * float(self.max_ticks)) if self.ode_step_scaling else 1.0

            # Resolve KV bank write/read eligibility for continuous vs discrete grids
            write_banks_now: list[int] = []
            if use_kv_banks:
                if self.continuous_depth:
                    for b_idx, d_thresh in enumerate(self.kv_write_depths):
                        if not bank_written[b_idx] and (s_val >= d_thresh or tick == num_ticks - 1):
                            write_banks_now.append(b_idx)
                    has_kv_ready = any(bank_written) or len(write_banks_now) > 0
                else:
                    wb = self._kv_write_map.get(tick)
                    if wb is not None:
                        write_banks_now.append(wb)
                    has_kv_ready = True
            else:
                has_kv_ready = True

            if not sparse_eval and not use_cache:
                write_bank = write_banks_now[-1] if write_banks_now else None
                if self.continuous_depth:
                    read_bank = write_bank
                    if read_bank is None:
                        for b_idx, written in enumerate(bank_written):
                            if written:
                                read_bank = b_idx
                else:
                    read_bank = self.kv_bank_for_tick(tick)

                same_tick_write_read = write_bank is not None and read_bank == write_bank
                if (
                    read_bank is not None
                    and not same_tick_write_read
                    and bank_kv[read_bank] is not None
                ):
                    k_read_in, v_read_in, idx_k_read_in, pos_read_in = bank_kv[read_bank]  # type: ignore[misc]
                else:
                    k_read_in = v_read_in = idx_k_read_in = pos_read_in = None

                if use_ckpt:
                    (
                        H,
                        exec_counts,
                        op_depths,
                        prev_op,
                        next_alive,
                        residual_ratio,
                        survival,
                        expected_compute,
                        sched_logits,
                        probs,
                        entropy,
                        op,
                        k_written,
                        v_written,
                        idx_k_written,
                        pos_written,
                    ) = self._gradient_checkpointing_func(
                        lambda *_args, _t=tick, _sv=s_val, _ds=ds_val, _amt=num_ticks, _w=write_bank is not None, _hkr=has_kv_ready, _stwr=same_tick_write_read: self._run_tick_stateless(
                            _t,
                            _sv,
                            _ds,
                            _amt,
                            *_args,
                            write_kv_now=_w,
                            has_kv_ready=_hkr,
                            same_tick_write_read=_stwr,
                            spring_k=spring_k,
                            noise_scale=noise_scale,
                            use_balance_bias=use_balance_bias,
                            need_entropy=need_entropy,
                            compute_price=compute_price,
                            force_program=force_program,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                        ),
                        H,
                        h0,
                        H0_full,
                        exec_counts,
                        op_depths,
                        prev_op,
                        alive,
                        residual_ratio,
                        survival,
                        expected_compute,
                        k_read_in,
                        v_read_in,
                        idx_k_read_in,
                        pos_read_in,
                    )
                else:
                    (
                        H,
                        exec_counts,
                        op_depths,
                        prev_op,
                        next_alive,
                        residual_ratio,
                        survival,
                        expected_compute,
                        sched_logits,
                        probs,
                        entropy,
                        op,
                        k_written,
                        v_written,
                        idx_k_written,
                        pos_written,
                    ) = self._run_tick_stateless(
                        tick,
                        s_val,
                        ds_val,
                        num_ticks,
                        H,
                        h0,
                        H0_full,
                        exec_counts,
                        op_depths,
                        prev_op,
                        alive,
                        residual_ratio,
                        survival,
                        expected_compute,
                        k_read_in,
                        v_read_in,
                        idx_k_read_in,
                        pos_read_in,
                        write_kv_now=write_bank is not None,
                        has_kv_ready=has_kv_ready,
                        same_tick_write_read=same_tick_write_read,
                        spring_k=spring_k,
                        noise_scale=noise_scale,
                        use_balance_bias=use_balance_bias,
                        need_entropy=need_entropy,
                        compute_price=compute_price,
                        force_program=force_program,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                    )

                if k_written is not None and v_written is not None and idx_k_written is not None:
                    for wb in write_banks_now:
                        bank_kv[wb] = (k_written, v_written, idx_k_written, pos_written)
                        bank_written[wb] = True

                commit_now = alive & (op == COMMIT)
                if need_g_floor and (not use_kv_banks or read_bank is not None):
                    al_f = alive.float()
                    g_prob_sum = g_prob_sum + (probs[..., GLOBAL] * al_f).sum()
                    g_alive_sum = g_alive_sum + al_f.sum()
                if need_entropy:
                    entropies.append(entropy)
                if self.training and use_balance_bias and self.config.balance_bias_rate > 0.0:
                    op_totals += torch.bincount(op[alive], minlength=len(INSTRUCTIONS))
                if schedule_prior is not None:
                    prior_losses.append(
                        self._tick_prior_loss(sched_logits, schedule_prior, tick, alive)
                    )
                if return_trace:
                    halt_step = torch.where(commit_now, halt_step.new_full((), tick + 1), halt_step)
                    programs_trace.append(op.detach())
                    alive_trace.append(alive.detach())
                    probs_trace.append(probs.detach())
                if use_loopcd and tick == lcd_early:
                    H_loopcd_early = H
                alive = next_alive
                continue

            # Eval / cached inference path: true sparse execution + persistent KV banks
            s_tensor = H.new_tensor(s_val, dtype=torch.float32) if self.continuous_depth else None
            core_idx = self.core_of_depth(s_mid) if self.continuous_depth else self.core_of_tick(tick)
            core = self.cores[core_idx]

            h_bar = H.mean(dim=-2)
            decision = self.scheduler(
                h_bar,
                h0,
                exec_counts,
                prev_op,
                alive,
                tick,
                noise_scale=noise_scale,
                use_balance_bias=use_balance_bias,
                compute_entropy=need_entropy,
                compute_price=compute_price,
                active_max_ticks=num_ticks,
                residual_ratio=residual_ratio,
                depth_s=s_tensor,
                op_depths=op_depths,
                allow_global=has_kv_ready,
            )

            op = decision.op
            if force_program is not None:
                op = torch.where(
                    alive,
                    force_program[min(tick, force_program.shape[0] - 1)].to(device),
                    op.new_full((), COMMIT),
                )
            probs = decision.probs
            commit_now = alive & (op == COMMIT)
            local_mask = alive & (op == LOCAL)
            global_mask = alive & (op == GLOBAL)
            refine_mask = alive & (op == REFINE)

            if self.training:
                if self._cost_weights_fp32 is None or self._cost_weights_fp32.device != device:
                    self._cost_weights_fp32 = torch.tensor(
                        self._cost_weights_vals, dtype=torch.float32, device=device
                    )
                expected_compute = (
                    expected_compute
                    + survival * (probs * self._cost_weights_fp32).sum(dim=-1) * step_ratio
                )
                survival = survival * (1.0 - probs[..., COMMIT])
            if need_g_floor and (not use_kv_banks or has_kv_ready):
                al_f = alive.float()
                g_prob_sum = g_prob_sum + (probs[..., GLOBAL] * al_f).sum()
                g_alive_sum = g_alive_sum + al_f.sum()
            if need_entropy:
                entropies.append(decision.entropy)
            if self.training and use_balance_bias and self.config.balance_bias_rate > 0.0:
                op_totals += torch.bincount(op[alive], minlength=len(INSTRUCTIONS))
            if schedule_prior is not None:
                prior_losses.append(
                    self._tick_prior_loss(decision.logits, schedule_prior, tick, alive)
                )

            if self.continuous_depth and self.depth_scale is not None and s_tensor is not None:
                scales = self.depth_scale(s_tensor).to(H.dtype)
                s_local, s_global, s_refine = scales[LOCAL], scales[GLOBAL], scales[REFINE]
            else:
                assert self.tick_scale is not None
                s_local = self.tick_scale[tick_idx, LOCAL].to(H.dtype)
                s_global = self.tick_scale[tick_idx, GLOBAL].to(H.dtype)
                s_refine = self.tick_scale[tick_idx, REFINE].to(H.dtype)

            need_attn_hc = (
                bool(local_mask.any())
                or bool(global_mask.any())
                or (use_kv_banks and len(write_banks_now) > 0)
                or use_cache
                or not sparse_eval
            )
            if need_attn_hc:
                x_attn, inj_attn = core.attn_hc(H)
            else:
                x_attn = inj_attn = None

            need_mlp_hc = bool(refine_mask.any()) or not sparse_eval
            if need_mlp_hc:
                x_mlp, inj_mlp = core.mlp_hc(H)
            else:
                x_mlp = inj_mlp = None

            # LOCAL
            l_cache_in = (
                next_cache.local_ticks[tick]
                if (next_cache is not None and tick < len(next_cache.local_ticks))
                else None
            )
            if sparse_eval and not use_cache and not bool(local_mask.any()):
                inj_local = torch.zeros_like(H)
                l_cache_out = None
            else:
                assert x_attn is not None and inj_attn is not None
                d_local, l_cache_out = core.local_op(
                    x_attn,
                    tick=tick,
                    selected_mask=local_mask if sparse_eval else None,
                    cache=l_cache_in,
                    use_cache=use_cache,
                    check_empty=check_empty,
                    attention_mask=attention_mask,
                )
                inj_local = HyperConnection.inject(d_local * s_local, inj_attn)
            if use_cache and next_cache is not None and tick < len(next_cache.local_ticks):
                next_cache.local_ticks[tick] = l_cache_out

            # GLOBAL
            if use_kv_banks:
                for wb in write_banks_now:
                    assert x_attn is not None
                    b_cache_in = next_cache.global_banks[wb] if next_cache is not None else None
                    k_b, v_b, idx_k_b, pos_b, b_cache_out = core.global_op.write_kv(
                        x_attn, cache=b_cache_in, use_cache=use_cache, position_ids=position_ids
                    )
                    bank_kv[wb] = (k_b, v_b, idx_k_b, pos_b)
                    bank_written[wb] = True
                    if use_cache and next_cache is not None:
                        next_cache.global_banks[wb] = b_cache_out

                if self.continuous_depth:
                    read_bank = None
                    for b_idx, written in enumerate(bank_written):
                        if written:
                            read_bank = b_idx
                else:
                    read_bank = self.kv_bank_for_tick(tick)

                if read_bank is None or bank_kv[read_bank] is None:
                    inj_global = torch.zeros_like(H)
                elif sparse_eval and not bool(global_mask.any()):
                    inj_global = torch.zeros_like(H)
                else:
                    assert x_attn is not None and inj_attn is not None
                    k_full, v_full, idx_k_full, pos_full = bank_kv[read_bank]  # type: ignore[misc]
                    d_global = (
                        core.global_op.attend_with_kv(
                            x_attn,
                            k_full,
                            v_full,
                            idx_k_full=idx_k_full,
                            pos_full=pos_full,
                            tick=tick,
                            past_len=bank_past_len,
                            selected_mask=global_mask if sparse_eval else None,
                            check_empty=check_empty,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                        )
                        * s_global
                    )
                    inj_global = HyperConnection.inject(d_global, inj_attn)
            else:
                g_cache_in = (
                    next_cache.global_ticks[tick]
                    if (next_cache is not None and tick < len(next_cache.global_ticks))
                    else None
                )
                if sparse_eval and not use_cache and not bool(global_mask.any()):
                    inj_global = torch.zeros_like(H)
                    g_cache_out = None
                else:
                    assert x_attn is not None and inj_attn is not None
                    d_global, g_cache_out = core.global_op(
                        x_attn,
                        tick=tick,
                        selected_mask=global_mask if sparse_eval else None,
                        cache=g_cache_in,
                        use_cache=use_cache,
                        check_empty=check_empty,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                    )
                    inj_global = HyperConnection.inject(d_global * s_global, inj_attn)
                if use_cache and next_cache is not None and tick < len(next_cache.global_ticks):
                    next_cache.global_ticks[tick] = g_cache_out

            # REFINE
            if sparse_eval and not bool(refine_mask.any()):
                inj_refine = torch.zeros_like(H)
            else:
                assert x_mlp is not None and inj_mlp is not None
                d_refine = (
                    core.refine_op(
                        x_mlp,
                        tick=tick,
                        selected_mask=refine_mask if sparse_eval else None,
                        check_empty=check_empty,
                    )
                    * s_refine
                )
                inj_refine = HyperConnection.inject(d_refine, inj_mlp)

            if sparse_eval:
                delta = inj_local + inj_global + inj_refine
            else:
                stacked = torch.stack((inj_local, inj_global, inj_refine), dim=-3)
                alive_f = alive.to(stacked.dtype).unsqueeze(-1)
                y_hard_ops = F.one_hot(op, num_classes=4)[..., :3].to(stacked.dtype) * alive_f
                hard_delta = (y_hard_ops[..., None, None] * stacked).sum(dim=-3)
                p_ops = probs[..., :3].to(stacked.dtype) * alive_f
                st_credit = ((p_ops - p_ops.detach())[..., None, None] * stacked.detach()).sum(dim=-3)
                delta = hard_delta + st_credit

            if spring_k > 0.0:
                active_mask = alive & (~commit_now)
                spring_pull = torch.where(
                    active_mask[..., None, None],
                    spring_k * (H.float() - H0_full.float()),
                    0.0,
                )
                eff_delta = (delta.float() - spring_pull).to(delta.dtype)
            else:
                eff_delta = delta

            step_delta = eff_delta * step_ratio if self.ode_step_scaling else eff_delta
            H = H + step_delta

            if residual_ratio is not None:
                d_rms = eff_delta.detach().float().square().mean(dim=(-2, -1)).unsqueeze(-1).sqrt()
                h_rms = H.detach().float().square().mean(dim=(-2, -1)).unsqueeze(-1).sqrt()
                residual_ratio = torch.log((d_rms + 1e-4) / (h_rms + 1e-4))

            op_onehot = F.one_hot(op, num_classes=4).float()
            alive_mask_f = alive.float().unsqueeze(-1)
            exec_counts = exec_counts + op_onehot[..., :3] * alive_mask_f
            if op_depths is not None:
                op_depths = op_depths + op_onehot[..., :3] * (alive_mask_f * ds_val)
            prev_op = torch.where(alive.unsqueeze(-1), op_onehot, prev_op)

            if return_trace:
                halt_step = torch.where(commit_now, halt_step.new_full((), tick + 1), halt_step)
                programs_trace.append(op.detach())
                alive_trace.append(alive.detach())
                probs_trace.append(probs.detach())
            if use_loopcd and tick == lcd_early:
                H_loopcd_early = H

            alive = alive & ~commit_now

        if self.training and use_balance_bias and self.config.balance_bias_rate > 0.0:
            self.scheduler.update_balance_bias(op_totals)

        hidden_out = self.hyper_connection_mixer(H)
        if use_loopcd and H_loopcd_early is not None:
            early_out = self.hyper_connection_mixer(H_loopcd_early)
            hidden_out = hidden_out + omega * (hidden_out - early_out)

        if isinstance(logits_to_keep, int):
            hidden_for_logits = hidden_out[:, -logits_to_keep:, :] if logits_to_keep > 0 else hidden_out
        else:
            hidden_for_logits = hidden_out[:, logits_to_keep, :]
        logits = self.lm_head(hidden_for_logits)

        price_coef = (
            float(compute_price.mean().item())
            if isinstance(compute_price, torch.Tensor)
            else float(compute_price)
            if compute_price is not None
            else self.config.compute_cost_coef
        )
        compute_loss = expected_compute.mean() * price_coef
        mean_entropy = (
            torch.stack(entropies).mean()
            if entropies
            else logits.new_zeros((), dtype=torch.float32)
        )
        entropy_loss = (
            F.relu(mean_entropy.new_tensor(self.config.entropy_floor) - mean_entropy)
            * self.config.entropy_coef
            if self.config.entropy_coef > 0.0
            else logits.new_zeros((), dtype=torch.float32)
        )

        prior_loss: torch.Tensor | None = None
        if prior_losses:
            prior_loss = torch.stack(prior_losses).mean()

        if need_g_floor and float(g_alive_sum.detach().item()) > 0.0:
            g_share = g_prob_sum / g_alive_sum.clamp_min(1.0)
            global_floor_loss = (
                F.relu(g_share.new_tensor(float(min_global_share)) - g_share)
                * float(global_floor_coef)
            )
        else:
            global_floor_loss = logits.new_zeros((), dtype=torch.float32)

        task_loss: torch.Tensor | None = None
        loss: torch.Tensor | None = None
        if labels is not None:
            if T > 1:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                valid = shift_labels != -100
                if bool(valid.any()):
                    task_loss = F.cross_entropy(
                        shift_logits.float().view(-1, shift_logits.shape[-1]),
                        shift_labels.view(-1),
                        ignore_index=-100,
                    )
                else:
                    task_loss = logits.new_zeros((), dtype=torch.float32)
            else:
                task_loss = logits.new_zeros((), dtype=torch.float32)
            loss = task_loss + compute_loss + entropy_loss + global_floor_loss

        trace_dict: dict[str, Any] | None = None
        if return_trace:
            trace_dict = {
                "programs": programs_trace,
                "alive_masks": alive_trace,
                "probs": probs_trace,
                "halt_step": halt_step.detach(),
                "exec_counts": exec_counts.detach(),
                "ticks_executed": ticks_executed,
                "mean_entropy": float(mean_entropy.detach().item()),
            }

        return CounterpointQwen4CausalLMOutput(
            loss=loss,
            logits=logits,
            past_key_values=next_cache,
            task_loss=task_loss,
            compute_loss=compute_loss,
            entropy_loss=entropy_loss,
            prior_loss=prior_loss,
            global_floor_loss=global_floor_loss,
            trace=trace_dict,
        )

    @staticmethod
    def _tick_prior_loss(
        sched_logits: torch.Tensor,
        schedule_prior: torch.Tensor,
        tick: int,
        alive: torch.Tensor,
    ) -> torch.Tensor:
        B, T, _ = sched_logits.shape
        device = sched_logits.device
        if schedule_prior.ndim == 1:
            idx = min(tick, schedule_prior.shape[0] - 1)
            target = schedule_prior[idx].to(device=device, dtype=torch.long).expand(B, T)
        elif schedule_prior.ndim == 2:
            idx = min(tick, schedule_prior.shape[0] - 1)
            target = schedule_prior[idx].to(device=device, dtype=torch.long).view(1, -1).expand(B, T)
        elif schedule_prior.ndim == 3:
            if schedule_prior.shape[:2] == (B, T):
                idx = min(tick, schedule_prior.shape[2] - 1)
                target = schedule_prior[:, :, idx].to(device=device, dtype=torch.long)
            else:
                idx = min(tick, schedule_prior.shape[0] - 1)
                target = schedule_prior[idx].to(device=device, dtype=torch.long)
        else:
            raise ValueError(f"Unsupported schedule_prior shape: {tuple(schedule_prior.shape)}")

        ce = F.cross_entropy(
            sched_logits[..., :3].float().reshape(-1, 3),
            target.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(B, T)
        mask = alive & (target != -100)
        if not bool(mask.any()):
            return sched_logits.new_zeros((), dtype=torch.float32)
        return (ce * mask.float()).sum() / mask.float().sum().clamp_min(1.0)

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: CounterpointQwen4Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if past_key_values is not None and past_key_values.seq_len() > 0:
            input_ids = input_ids[:, -1:]
        model_inputs: dict[str, Any] = {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache", True),
            "attention_mask": attention_mask,
        }
        for key in ("compute_price", "active_max_ticks", "force_program", "h0_spring_k", "loopcd_omega"):
            if key in kwargs:
                model_inputs[key] = kwargs[key]
        return model_inputs

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 32,
        *,
        compute_price: float | torch.Tensor | None = None,
        active_max_ticks: int | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        force_program: torch.Tensor | None = None,
        eos_token_id: int | None = None,
        attention_mask: torch.Tensor | None = None,
        h0_spring_k: float | None = None,
        loopcd_omega: float | None = None,
    ) -> torch.LongTensor:
        out = self.forward(
            input_ids,
            use_cache=True,
            compute_price=compute_price,
            active_max_ticks=active_max_ticks,
            force_program=force_program,
            attention_mask=attention_mask,
            logits_to_keep=1,
            h0_spring_k=h0_spring_k,
            loopcd_omega=loopcd_omega,
        )
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
        generated = [input_ids]
        cur_mask = attention_mask

        for _ in range(max_new_tokens):
            step_logits = logits.float()
            if repetition_penalty != 1.0:
                seen = torch.cat(generated, dim=1)
                for b_i in range(step_logits.shape[0]):
                    uniq = torch.unique(seen[b_i])
                    vals = step_logits[b_i, uniq]
                    step_logits[b_i, uniq] = torch.where(
                        vals > 0.0, vals / float(repetition_penalty), vals * float(repetition_penalty)
                    )
            if temperature <= 0.0:
                next_tok = step_logits.argmax(dim=-1, keepdim=True)
            else:
                scaled = step_logits / float(temperature)
                if top_k is not None and top_k > 0:
                    k_val = min(top_k, scaled.shape[-1])
                    thresh = torch.topk(scaled, k_val, dim=-1).values[..., -1, None]
                    scaled = scaled.masked_fill(scaled < thresh, float("-inf"))
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    remove = cum_probs - F.softmax(sorted_logits, dim=-1) > top_p
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    scaled = torch.empty_like(scaled).scatter_(-1, sorted_idx, sorted_logits)
                probs = F.softmax(scaled, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)

            generated.append(next_tok)
            if eos_token_id is not None and bool((next_tok == eos_token_id).all()):
                break

            if cur_mask is not None and cur_mask.ndim == 2:
                cur_mask = torch.cat(
                    [
                        cur_mask,
                        torch.ones(
                            (cur_mask.shape[0], 1), device=cur_mask.device, dtype=cur_mask.dtype
                        ),
                    ],
                    dim=1,
                )

            step = self.forward(
                next_tok,
                past_key_values=cache,
                use_cache=True,
                compute_price=compute_price,
                active_max_ticks=active_max_ticks,
                force_program=force_program,
                attention_mask=cur_mask,
                h0_spring_k=h0_spring_k,
                loopcd_omega=loopcd_omega,
            )
            cache = step.past_key_values
            logits = step.logits[:, -1, :]

        return torch.cat(generated, dim=1)  # type: ignore[return-value]


__all__ = [
    "COMMIT",
    "ContinuousDepthScale",
    "CounterpointQwen4Cache",
    "CounterpointQwen4CausalLMOutput",
    "CounterpointQwen4ForCausalLM",
    "FourierDepthFeatures",
    "GLOBAL",
    "GlobalCache",
    "HyperConnection",
    "INSTRUCTIONS",
    "LOCAL",
    "LocalCache",
    "PerTickLoRA",
    "QWEN4_NATIVE_RHYTHM",
    "Qwen4CausalScheduler",
    "Qwen4Experts",
    "Qwen4GlobalAttnOp",
    "Qwen4LocalGDNOp",
    "Qwen4MLP",
    "Qwen4QSAIndexer",
    "Qwen4RMSNorm",
    "Qwen4RMSNormGated",
    "Qwen4RefineMoEOp",
    "Qwen4TopKRouter",
    "Qwen4VMCore",
    "REFINE",
    "SchedulerDecision",
    "qwen4_rhythm_schedule",
    "seed_rhythm_schedule",
]
