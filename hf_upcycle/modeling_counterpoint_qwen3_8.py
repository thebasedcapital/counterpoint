"""HuggingFace-compatible Counterpoint Neural VM architecture for Qwen3.8-27B (qwen3_5_text)."""
from __future__ import annotations

import functools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from .configuration_counterpoint_qwen3_8 import CounterpointQwen3_8Config

try:
    from transformers import GenerationMixin, PreTrainedModel
    from transformers.modeling_outputs import CausalLMOutputWithPast

    _HAS_TRANSFORMERS = True
except ImportError:
    _HAS_TRANSFORMERS = False

    class _FallbackPreTrainedModel(nn.Module):
        config_class = CounterpointQwen3_8Config
        supports_gradient_checkpointing = True

        def __init__(self, config: CounterpointQwen3_8Config) -> None:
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
            config = CounterpointQwen3_8Config.from_pretrained(path)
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

_MIN_LOG_DECAY = math.log(1e-4)


def default_rhythm_schedule(
    max_ticks: int,
    num_cores: int,
    kv_write_ticks: Iterable[int] = (),
) -> list[int]:
    """Return the pretrained Qwen3.8 per-tick operator rhythm (LOCAL/GLOBAL/REFINE)."""
    ticks_per_core = max(max_ticks // max(num_cores, 1), 1)
    kv_write_set = {int(t) for t in kv_write_ticks}
    ops: list[int] = []
    for t in range(max_ticks):
        if ticks_per_core == 2:
            if t % 2 == 1:
                op = REFINE
            elif kv_write_set and len(kv_write_set) < num_cores:
                op = GLOBAL if t in kv_write_set else LOCAL
            else:
                op = LOCAL if ((t // 2) % 2 == 0) else GLOBAL
        elif ticks_per_core > 2 and t in kv_write_set:
            op = GLOBAL
        else:
            op = (LOCAL, GLOBAL, REFINE)[t % 3]
        ops.append(op)
    return ops


class QwenZeroCenteredRMSNorm(nn.Module):
    """Zero-centered RMSNorm matching Qwen3.5 / Qwen3.8: `(1.0 + weight) * norm(x)`."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = y * (1.0 + self.weight.float())
        return y.to(x.dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class QwenRMSNormGated(nn.Module):
    """Gated RMSNorm matching Qwen3.5 / Qwen3.8 GDN output norm: `norm(x) * weight * silu(gate)`."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = (y * self.weight.float()) * F.silu(gate.float())
        return y.to(x.dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class _SchedulerRMSNorm(nn.Module):
    """Standard unit-initialized RMSNorm used inside CausalInstructionScheduler."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x.float() * x.float()).sum(dim=dim, keepdim=True) + eps)
    return (x.float() * inv_norm).to(x.dtype)


def _apply_partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
) -> torch.Tensor:
    """Apply fp32 RoPE to the first `rotary_dim` dims of `[B, H, T, D]`, passing the rest untouched."""
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    x_rot_f = x_rot.float()
    half = rotary_dim // 2
    rot_half = torch.cat((-x_rot_f[..., half:], x_rot_f[..., :half]), dim=-1)
    x_embed = ((x_rot_f * cos) + (rot_half * sin)).to(x.dtype)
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
    """Pure-PyTorch differentiable chunkwise WY Gated DeltaNet.

    Args:
        q, k: [B, H, T, Dk] (L2-normalized; q unscaled — scaled by Dk**-0.5 here)
        v: [B, H, T, Dv]
        g: [B, H, T] log-decay <= 0
        beta: [B, H, T] write/reflection gate
    """
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    scale = Dk ** -0.5
    cdtype = v.dtype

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
    U, W = sol[..., :Dv].to(cdtype), sol[..., Dv:].to(cdtype)

    qk_attn = (torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_incl).to(cdtype)
    S = (
        torch.zeros(B, H, Dk, Dv, device=q.device, dtype=cdtype)
        if initial_state is None
        else initial_state.to(cdtype)
    )
    g_end = g_cum[..., -1:]
    k_dec = (k_c * (g_end - g_cum).clamp(-30.0, 0.0).exp().unsqueeze(-1)).to(cdtype)
    q_dec = (q_c * g_cum.clamp(-30.0, 0.0).exp().unsqueeze(-1)).to(cdtype)
    s_dec = g_end.squeeze(-1).clamp(-30.0, 0.0).exp().to(cdtype)

    outs = []
    for c in range(NC):
        u_eff = U[:, :, c] - torch.matmul(W[:, :, c], S)
        outs.append(torch.matmul(qk_attn[:, :, c], u_eff) + torch.matmul(q_dec[:, :, c], S))
        S = S * s_dec[:, :, c].unsqueeze(-1).unsqueeze(-1) + torch.matmul(
            k_dec[:, :, c].transpose(-1, -2), u_eff
        )
    out = torch.cat(outs, dim=2)[:, :, :T]
    return out.to(cdtype), S.float()


def _gdn_recurrent_step_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-step (T=1) recurrent Gated DeltaNet update in fp32."""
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
    """Constant-size incremental decode cache for one tick of Qwen3_8LocalGDNOp."""

    conv_buf: torch.Tensor  # [B, conv_dim, kernel_size - 1]
    state: torch.Tensor     # [B, H_v, D_k, D_v] float32


@dataclass
class GlobalCache:
    """Dynamically-growing KV cache for one KV bank (or tick) of Qwen3_8GlobalAttnOp."""

    k_buf: torch.Tensor  # [B, H_kv, cap, head_dim]
    v_buf: torch.Tensor  # [B, H_kv, cap, head_dim]
    length: int = 0

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = k_new.shape[2]
        end = self.length + t
        cap = self.k_buf.shape[2]
        if end > cap:
            new_cap = max(cap * 2, end)
            B, H_kv, _, D = self.k_buf.shape
            k_big = torch.empty((B, H_kv, new_cap, D), device=self.k_buf.device, dtype=self.k_buf.dtype)
            v_big = torch.empty((B, H_kv, new_cap, D), device=self.v_buf.device, dtype=self.v_buf.dtype)
            if self.length > 0:
                k_big[:, :, : self.length] = self.k_buf[:, :, : self.length]
                v_big[:, :, : self.length] = self.v_buf[:, :, : self.length]
            self.k_buf = k_big
            self.v_buf = v_big
        self.k_buf[:, :, self.length : end] = k_new
        self.v_buf[:, :, self.length : end] = v_new
        self.length = end
        return self.k_buf[:, :, :end], self.v_buf[:, :, :end]

    def active_bytes(self) -> int:
        b, h, _, d = self.k_buf.shape
        return 2 * b * h * self.length * d * self.k_buf.element_size()


@dataclass
class CounterpointQwenCache:
    """Exact incremental autoregressive decode cache for CounterpointQwen3_8ForCausalLM."""

    local_ticks: list[LocalCache | None] = field(default_factory=list)
    global_ticks: list[GlobalCache | None] = field(default_factory=list)
    global_banks: list[GlobalCache | None] = field(default_factory=list)

    @classmethod
    def empty(cls, num_ticks: int, num_kv_banks: int = 0) -> "CounterpointQwenCache":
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


class Qwen3_8LocalGDNOp(nn.Module):
    """Qwen3.8-compatible Gated DeltaNet operator (`LOCAL` instruction)."""

    def __init__(self, config: CounterpointQwen3_8Config) -> None:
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
        self.signed_beta = config.signed_beta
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
        self.norm = QwenRMSNormGated(self.head_v_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        if self.signed_beta:
            self.beta_ext = nn.Parameter(torch.full((self.num_v_heads,), -4.0))
        else:
            self.register_parameter("beta_ext", None)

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
            x_masked = (x * attention_mask[:, -T:, None].to(x.dtype))
        else:
            x_masked = x

        mixed_qkv = self.in_proj_qkv(x_masked)
        conv_out, new_conv_buf = self._causal_conv(
            mixed_qkv, cache.conv_buf if cache is not None else None
        )
        q_raw, k_raw, v_raw = torch.split(
            conv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        q = _l2norm(q_raw.view(B, T, self.num_k_heads, self.head_k_dim), dim=-1, eps=1e-6)
        k = _l2norm(k_raw.view(B, T, self.num_k_heads, self.head_k_dim), dim=-1, eps=1e-6)
        v = v_raw.view(B, T, self.num_v_heads, self.head_v_dim)

        n_rep = self.num_v_heads // self.num_k_heads
        if n_rep > 1:
            q = q.repeat_interleave(n_rep, dim=2)
            k = k.repeat_interleave(n_rep, dim=2)

        a = self.in_proj_a(x_masked)
        b = self.in_proj_b(x_masked)
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
        alpha = g.exp().clamp(1e-4, 1.0)
        g_clamped = alpha.log()

        beta = torch.sigmoid(b.float())
        if self.signed_beta and self.beta_ext is not None:
            beta = (1.0 + torch.sigmoid(self.beta_ext.float())) * beta

        q_h = q.transpose(1, 2)
        k_h = k.transpose(1, 2)
        v_h = v.transpose(1, 2)
        g_h = g_clamped.transpose(1, 2)
        alpha_h = alpha.transpose(1, 2)
        beta_h = beta.transpose(1, 2)

        init_state = cache.state if cache is not None else None
        if T == 1:
            raw, new_state = _gdn_recurrent_step_torch(
                q_h, k_h, v_h, alpha_h, beta_h, initial_state=init_state
            )
        elif (
            T >= 16
            and q_h.is_cuda
            and q_h.dtype in (torch.bfloat16, torch.float32)
            and _gdn_chunk_wy_triton is not None
        ):
            raw, new_state = _gdn_chunk_wy_triton(
                q_h,
                k_h,
                v_h,
                g_h,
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

        new_cache = LocalCache(conv_buf=new_conv_buf, state=new_state.detach()) if use_cache else None

        raw_t = raw.transpose(1, 2)  # [B, T, H_v, D_v]
        if selected_mask is not None and not torch.is_grad_enabled():
            if T == 1:
                z = self.in_proj_z(x).view(B, T, self.num_v_heads, self.head_v_dim)
                normed = self.norm(raw_t, z).reshape(B, T, self.value_dim)
                delta = self.out_proj(normed) * selected_mask.to(normed.dtype).unsqueeze(-1)
                return delta, new_cache
            if check_empty and not bool(selected_mask.any()):
                return torch.zeros_like(x), new_cache
            sel_x = x[selected_mask]
            sel_z = self.in_proj_z(sel_x).view(-1, self.num_v_heads, self.head_v_dim)
            sel_raw = raw_t[selected_mask]
            sel_normed = self.norm(sel_raw, sel_z).reshape(-1, self.value_dim)
            sel_out = self.out_proj(sel_normed)
            delta = torch.zeros_like(x, dtype=sel_out.dtype)
            delta[selected_mask] = sel_out
            return delta, new_cache

        z = self.in_proj_z(x).view(B, T, self.num_v_heads, self.head_v_dim)
        normed = self.norm(raw_t, z).reshape(B, T, self.value_dim)
        delta = self.out_proj(normed)
        return delta, new_cache


class Qwen3_8GlobalAttnOp(nn.Module):
    """Qwen3.8-compatible GQA + Partial RoPE + Zero-Centered QK-Norm + Gate + Hymba Sinks."""

    def __init__(self, config: CounterpointQwen3_8Config) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.attn_output_gate = config.attn_output_gate
        self.output_gate_type = config.output_gate_type
        self.partial_rotary_factor = config.partial_rotary_factor
        self.rotary_dim = int(self.head_dim * self.partial_rotary_factor)
        self.rope_theta = config.rope_theta
        self.num_sink_tokens = config.num_sink_tokens
        self.attention_dropout = config.attention_dropout
        self.scaling = self.head_dim ** -0.5

        q_out = self.q_dim * 2 if self.attn_output_gate else self.q_dim
        self.q_proj = nn.Linear(self.hidden_size, q_out, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, self.hidden_size, bias=False)
        self.q_norm = QwenZeroCenteredRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = QwenZeroCenteredRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        if self.num_sink_tokens > 0:
            self.sink_k = nn.Parameter(
                torch.randn(1, self.num_kv_heads, self.num_sink_tokens, self.head_dim) * 0.02
            )
            self.sink_v = nn.Parameter(
                torch.zeros(1, self.num_kv_heads, self.num_sink_tokens, self.head_dim)
            )
        else:
            self.register_parameter("sink_k", None)
            self.register_parameter("sink_v", None)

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
            pos = position_ids.to(device=device, dtype=torch.float32)
            # [B, T, rotary_dim // 2] -> [B, 1, T, rotary_dim]
            freqs = pos.unsqueeze(-1) * inv_freq
            emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)
        else:
            pos = torch.arange(past_len, past_len + seq_len, device=device, dtype=torch.float32)
            freqs = pos.unsqueeze(-1) * inv_freq
            emb = torch.cat((freqs, freqs), dim=-1).view(1, 1, seq_len, self.rotary_dim)
        return emb.cos(), emb.sin()

    def _repeat_kv(self, kv: torch.Tensor) -> torch.Tensor:
        if self.num_kv_heads == self.num_heads:
            return kv
        return kv.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)

    def _gate_act(self, gate: torch.Tensor) -> torch.Tensor:
        if self.output_gate_type == "swish":
            return F.silu(gate)
        return torch.sigmoid(gate)

    def _finish_attention(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        gate: torch.Tensor | None,
        k_full: torch.Tensor,
        v_full: torch.Tensor,
        *,
        past_len: int = 0,
        selected_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        kv_len = k_full.shape[2]
        S = self.num_sink_tokens
        if S > 0 and self.sink_k is not None and self.sink_v is not None:
            sk = self.sink_k.to(k_full.dtype).expand(B, -1, -1, -1)
            sv = self.sink_v.to(v_full.dtype).expand(B, -1, -1, -1)
            k_eff = torch.cat((sk, k_full), dim=2)
            v_eff = torch.cat((sv, v_full), dim=2)
        else:
            k_eff, v_eff = k_full, v_full

        k_rep = self._repeat_kv(k_eff)
        v_rep = self._repeat_kv(v_eff)
        dropout_p = self.attention_dropout if self.training else 0.0

        if attention_mask is not None:
            if attention_mask.ndim == 2:
                causal = torch.arange(kv_len, device=x.device).unsqueeze(0) <= torch.arange(
                    past_len, past_len + T, device=x.device
                ).unsqueeze(1)
                pad_ok = attention_mask[:, -kv_len:].to(torch.bool).view(B, 1, 1, kv_len)
                allowed = causal.view(1, 1, T, kv_len) & pad_ok
            else:
                allowed = attention_mask.to(torch.bool)
            if S > 0:
                sink_allow = torch.ones(
                    (*allowed.shape[:-1], S), device=x.device, dtype=torch.bool
                )
                allowed = torch.cat((sink_allow, allowed), dim=-1)
            attn_out = F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=allowed, dropout_p=dropout_p, is_causal=False, scale=self.scaling
            )
        elif past_len == 0 and kv_len == T and S == 0:
            attn_out = F.scaled_dot_product_attention(
                q, k_rep, v_rep, dropout_p=dropout_p, is_causal=True, scale=self.scaling
            )
        elif T == 1 and kv_len == past_len + 1:
            attn_out = F.scaled_dot_product_attention(
                q, k_rep, v_rep, dropout_p=dropout_p, is_causal=False, scale=self.scaling
            )
        else:
            allowed = torch.arange(kv_len, device=x.device).unsqueeze(0) <= torch.arange(
                past_len, past_len + T, device=x.device
            ).unsqueeze(1)
            if S > 0:
                sink_allow = torch.ones((T, S), device=x.device, dtype=torch.bool)
                allowed = torch.cat((sink_allow, allowed), dim=-1)
            attn_out = F.scaled_dot_product_attention(
                q,
                k_rep,
                v_rep,
                attn_mask=allowed.unsqueeze(0).unsqueeze(0),
                dropout_p=dropout_p,
                is_causal=False,
                scale=self.scaling,
            )

        attn_out = attn_out.transpose(1, 2).reshape(B, T, self.q_dim)
        if gate is not None:
            attn_out = attn_out * self._gate_act(gate)

        if selected_mask is not None and not torch.is_grad_enabled() and T > 1:
            sel_out = self.o_proj(attn_out[selected_mask])
            delta = torch.zeros_like(x, dtype=sel_out.dtype)
            delta[selected_mask] = sel_out
            return delta

        delta = self.o_proj(attn_out)
        if selected_mask is not None and not torch.is_grad_enabled():
            delta = delta * selected_mask.to(delta.dtype).unsqueeze(-1)
        return delta

    def write_kv(
        self,
        x: torch.Tensor,
        *,
        cache: GlobalCache | None = None,
        use_cache: bool = False,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, GlobalCache | None]:
        B, T, _ = x.shape
        past_len = cache.length if cache is not None else 0
        cos, sin = self._rope_cos_sin(T, x.device, past_len=past_len, position_ids=position_ids)

        k_new = self.k_norm(self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        k_new = _apply_partial_rope(k_new, cos, sin, self.rotary_dim)
        v_new = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if use_cache:
            if cache is None:
                init_cap = max(256, 1 << (T - 1).bit_length())
                k_buf = torch.empty(
                    (B, self.num_kv_heads, init_cap, self.head_dim),
                    device=x.device,
                    dtype=k_new.dtype,
                )
                v_buf = torch.empty_like(k_buf)
                cache = GlobalCache(k_buf=k_buf, v_buf=v_buf, length=0)
            k_full, v_full = cache.append(k_new.detach(), v_new.detach())
            return k_full, v_full, cache
        return k_new, v_new, None

    def attend_with_kv(
        self,
        x: torch.Tensor,
        k_full: torch.Tensor,
        v_full: torch.Tensor,
        *,
        past_len: int = 0,
        selected_mask: torch.Tensor | None = None,
        check_empty: bool = False,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        if check_empty and selected_mask is not None and not torch.is_grad_enabled():
            if not bool(selected_mask.any()):
                return torch.zeros_like(x)

        cos, sin = self._rope_cos_sin(T, x.device, past_len=past_len, position_ids=position_ids)
        if self.attn_output_gate:
            q_raw, gate = torch.chunk(
                self.q_proj(x).view(B, T, self.num_heads, self.head_dim * 2), 2, dim=-1
            )
            gate = gate.reshape(B, T, self.q_dim)
        else:
            q_raw = self.q_proj(x).view(B, T, self.num_heads, self.head_dim)
            gate = None

        q = self.q_norm(q_raw).transpose(1, 2)
        q = _apply_partial_rope(q, cos, sin, self.rotary_dim)

        return self._finish_attention(
            x,
            q,
            gate,
            k_full,
            v_full,
            past_len=past_len,
            selected_mask=selected_mask,
            attention_mask=attention_mask,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        selected_mask: torch.Tensor | None = None,
        cache: GlobalCache | None = None,
        use_cache: bool = False,
        check_empty: bool = False,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, GlobalCache | None]:
        B, T, _ = x.shape
        past_len = cache.length if cache is not None else 0
        if check_empty and selected_mask is not None and not use_cache and not torch.is_grad_enabled():
            if not bool(selected_mask.any()):
                return torch.zeros_like(x), None

        k_full, v_full, new_cache = self.write_kv(
            x, cache=cache, use_cache=use_cache, position_ids=position_ids
        )
        delta = self.attend_with_kv(
            x,
            k_full,
            v_full,
            past_len=past_len,
            selected_mask=selected_mask,
            check_empty=check_empty,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        return delta, new_cache


class Qwen3_8RefineOp(nn.Module):
    """Qwen3.8-compatible SwiGLU MLP operator (`REFINE` instruction)."""

    def __init__(self, config: CounterpointQwen3_8Config) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def _apply_dense(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def forward(
        self,
        x: torch.Tensor,
        *,
        selected_mask: torch.Tensor | None = None,
        check_empty: bool = False,
    ) -> torch.Tensor:
        if selected_mask is not None and not torch.is_grad_enabled():
            if x.shape[1] == 1:
                return self._apply_dense(x) * selected_mask.to(x.dtype).unsqueeze(-1)
            if check_empty and not bool(selected_mask.any()):
                return torch.zeros_like(x)
            sel_out = self._apply_dense(x[selected_mask])
            delta = torch.zeros_like(x, dtype=sel_out.dtype)
            delta[selected_mask] = sel_out
            return delta
        return self._apply_dense(x)


class TickProgramModulator(nn.Module):
    """Per-tick low-rank subspace modulator, optionally conditioned on previous op."""

    def __init__(
        self,
        max_ticks: int,
        d_model: int,
        rank: int,
        program_conditioned: bool = False,
    ) -> None:
        super().__init__()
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

    def apply_in(self, h: torch.Tensor, prev_op: torch.Tensor | None, tick: int) -> torch.Tensor:
        return self._modulate(h, prev_op, tick, self.in_a, self.in_b, self.in_op_gate)

    def apply_out(self, delta: torch.Tensor, prev_op: torch.Tensor | None, tick: int) -> torch.Tensor:
        return self._modulate(delta, prev_op, tick, self.out_a, self.out_b, self.out_op_gate)


@dataclass
class SchedulerDecision:
    logits: torch.Tensor   # [B, T, 4] float32
    probs: torch.Tensor    # [B, T, 4] float32
    op: torch.Tensor       # [B, T] long in {0, 1, 2, 3}
    entropy: torch.Tensor  # scalar float32


class CausalInstructionScheduler(nn.Module):
    """Causal O(1)-per-token VM instruction scheduler selecting LOCAL, GLOBAL, REFINE, or COMMIT."""

    def __init__(self, config: CounterpointQwen3_8Config) -> None:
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
        self.balance_bias_rate = config.balance_bias_rate
        self.balance_bias_decay = config.balance_bias_decay
        self.min_op_share = config.min_op_share

        self.state_norm = _SchedulerRMSNorm(self.d_model, eps=config.rms_norm_eps)
        self.delta_norm = _SchedulerRMSNorm(self.d_model, eps=config.rms_norm_eps)
        self.tick_embed = nn.Embedding(self.max_ticks, config.scheduler_tick_embed_dim)

        in_dim = (
            2 * self.d_model
            + config.scheduler_tick_embed_dim
            + 8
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
        self.register_buffer("balance_bias", torch.zeros(len(INSTRUCTIONS), dtype=torch.float32), persistent=True)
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
        h: torch.Tensor,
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
    ) -> SchedulerDecision:
        B, T, _ = h.shape
        device = h.device
        tick_idx = min(tick, self.max_ticks - 1)
        with torch.autocast(device_type=device.type, enabled=False):
            h_f = self.state_norm(h.float())
            diff_f = self.delta_norm((h - h0).float())
            tick_emb = self.tick_embed.weight[tick_idx].view(1, 1, -1).expand(B, T, -1).float()
            counts_norm = exec_counts.float() * (1.0 / float(max(self.max_ticks, 1)))
            budgets = self._get_budgets(device)
            if active_max_ticks is None or active_max_ticks == self.max_ticks:
                budget = budgets[tick_idx].view(1, 1, 1).expand(B, T, 1)
            else:
                budget_val = max(active_max_ticks - tick, 1) / float(active_max_ticks)
                budget = budgets.new_full((1, 1, 1), budget_val).expand(B, T, 1)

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
            if tick < self.min_global_tick:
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
class CounterpointQwenCausalLMOutput(CausalLMOutputWithPast):
    """CausalLM output with Counterpoint VM auxiliary losses and execution trace."""

    task_loss: torch.FloatTensor | None = None
    compute_loss: torch.FloatTensor | None = None
    entropy_loss: torch.FloatTensor | None = None
    prior_loss: torch.FloatTensor | None = None
    global_floor_loss: torch.FloatTensor | None = None
    trace: dict[str, Any] | None = None


class CounterpointQwen3_8ForCausalLM(PreTrainedModel, GenerationMixin):
    """Counterpoint Neural VM for Qwen3.8-27B and all qwen3_5_text siblings."""

    config_class = CounterpointQwen3_8Config
    base_model_prefix = ""
    supports_gradient_checkpointing = True
    _tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}
    _no_split_modules = ["Qwen3_8LocalGDNOp", "Qwen3_8GlobalAttnOp", "Qwen3_8RefineOp"]
    _skip_keys_device_placement = ["past_key_values"]

    def __init__(self, config: CounterpointQwen3_8Config) -> None:
        super().__init__(config)
        self.config = config
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.max_ticks = config.max_ticks
        self.num_cores = config.num_cores
        self._ticks_per_core = max(config.max_ticks // config.num_cores, 1)
        self.kv_write_ticks = tuple(config.kv_write_ticks)
        self._kv_write_map = {t: i for i, t in enumerate(self.kv_write_ticks)}

        d = config.hidden_size
        self.embed_tokens = nn.Embedding(config.vocab_size, d)
        self.final_norm = QwenZeroCenteredRMSNorm(d, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)

        self.local_ops = nn.ModuleList([Qwen3_8LocalGDNOp(config) for _ in range(config.num_cores)])
        self.global_ops = nn.ModuleList([Qwen3_8GlobalAttnOp(config) for _ in range(config.num_cores)])
        self.refine_ops = nn.ModuleList([Qwen3_8RefineOp(config) for _ in range(config.num_cores)])

        self.local_norms = nn.ModuleList(
            [QwenZeroCenteredRMSNorm(d, eps=config.rms_norm_eps) for _ in range(config.max_ticks)]
        )
        self.global_norms = nn.ModuleList(
            [QwenZeroCenteredRMSNorm(d, eps=config.rms_norm_eps) for _ in range(config.max_ticks)]
        )
        self.refine_norms = nn.ModuleList(
            [QwenZeroCenteredRMSNorm(d, eps=config.rms_norm_eps) for _ in range(config.max_ticks)]
        )

        self.tick_lora_rank = config.tick_lora_rank
        self.tick_modulator = (
            TickProgramModulator(
                config.max_ticks,
                d,
                config.tick_lora_rank,
                program_conditioned=config.program_conditioned_lora,
            )
            if config.tick_lora_rank > 0
            else None
        )

        self.use_h0_recall = config.h0_recall_init > 0.0
        if self.use_h0_recall:
            self.h0_norm = QwenZeroCenteredRMSNorm(d, eps=config.rms_norm_eps)
            self.h0_recall = nn.Parameter(torch.full((config.max_ticks,), config.h0_recall_init))
        else:
            self.h0_norm = None
            self.register_parameter("h0_recall", None)

        self.tick_scale = nn.Parameter(torch.ones(config.max_ticks, 3, d))
        self.scheduler = CausalInstructionScheduler(config)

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
        if isinstance(module, QwenZeroCenteredRMSNorm):
            nn.init.zeros_(module.weight)
        elif isinstance(module, (QwenRMSNormGated, _SchedulerRMSNorm)):
            nn.init.ones_(module.weight)
        elif isinstance(module, Qwen3_8LocalGDNOp):
            nn.init.ones_(module.dt_bias)
            module.A_log.copy_(
                torch.empty(module.num_v_heads, device=module.A_log.device).uniform_(0.01, 16.0).log_()
            )
            if module.beta_ext is not None:
                module.beta_ext.fill_(-4.0)
        elif isinstance(module, Qwen3_8GlobalAttnOp):
            if module.sink_k is not None:
                nn.init.normal_(module.sink_k, mean=0.0, std=0.02)
            if module.sink_v is not None:
                nn.init.zeros_(module.sink_v)
            module._inv_freq_fp32 = None
        elif isinstance(module, TickProgramModulator):
            scale = module.d_model ** -0.5
            nn.init.normal_(module.in_a, mean=0.0, std=scale)
            nn.init.zeros_(module.in_b)
            nn.init.normal_(module.out_a, mean=0.0, std=scale)
            nn.init.zeros_(module.out_b)
            if module.in_op_gate is not None:
                nn.init.zeros_(module.in_op_gate)
            if module.out_op_gate is not None:
                nn.init.zeros_(module.out_op_gate)
        elif isinstance(module, CausalInstructionScheduler):
            module._reset_head()
        elif isinstance(module, CounterpointQwen3_8ForCausalLM):
            nn.init.ones_(module.tick_scale)
            if module.h0_recall is not None:
                module.h0_recall.fill_(self.config.h0_recall_init)
        elif isinstance(module, nn.Linear):
            if module is self.scheduler.net[-1] or module is getattr(self.scheduler, "price_head", None):
                self.scheduler._reset_head()
            else:
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict[str, Any] | None = None) -> None:
        kwargs = {"use_reentrant": False} if gradient_checkpointing_kwargs is None else dict(gradient_checkpointing_kwargs)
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
        if self.num_cores == 1:
            return 0
        return min(tick // self._ticks_per_core, self.num_cores - 1)

    def kv_bank_for_tick(self, tick: int) -> int | None:
        bank = None
        for idx, wt in enumerate(self.kv_write_ticks):
            if tick >= wt:
                bank = idx
        return bank

    def _run_tick_stateless(
        self,
        tick: int,
        h: torch.Tensor,
        h0: torch.Tensor,
        h0_anchor: torch.Tensor | None,
        exec_counts: torch.Tensor,
        prev_op: torch.Tensor,
        alive: torch.Tensor,
        residual_ratio: torch.Tensor | None,
        survival: torch.Tensor,
        expected_compute: torch.Tensor,
        k_read_in: torch.Tensor | None,
        v_read_in: torch.Tensor | None,
        *,
        noise_scale: float,
        use_balance_bias: bool,
        need_entropy: bool,
        compute_price: float | torch.Tensor | None,
        active_max_ticks: int | None,
        force_program: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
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
    ]:
        """Single VM tick body with pure tensor inputs/outputs for gradient checkpointing."""
        B, T, _ = h.shape
        device = h.device
        tick_idx = min(tick, self.max_ticks - 1)
        core = self.core_of_tick(tick)
        local_op = self.local_ops[core]
        global_op = self.global_ops[core]
        refine_op = self.refine_ops[core]

        decision = self.scheduler(
            h,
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
        )

        op = decision.op
        if force_program is not None:
            op = torch.where(alive, force_program[min(tick, force_program.shape[0] - 1)].to(device), op.new_full((), COMMIT))
        probs = decision.probs
        commit_now = alive & (op == COMMIT)

        if self._cost_weights_fp32 is None or self._cost_weights_fp32.device != h.device:
            self._cost_weights_fp32 = torch.tensor(
                self._cost_weights_vals, dtype=torch.float32, device=h.device
            )
        expected_compute = expected_compute + survival * (probs * self._cost_weights_fp32).sum(dim=-1)
        survival = survival * (1.0 - probs[..., COMMIT])

        h_in = self.tick_modulator.apply_in(h, prev_op, tick) if self.tick_modulator is not None else h
        if h0_anchor is not None and tick > 0 and self.h0_recall is not None:
            h_in = h_in + self.h0_recall[tick_idx].to(h_in.dtype) * h0_anchor

        u_local = self.local_norms[tick_idx](h_in)
        u_global = self.global_norms[tick_idx](h_in)
        u_refine = self.refine_norms[tick_idx](h_in)

        s_local = self.tick_scale[tick_idx, LOCAL].to(h.dtype)
        s_global = self.tick_scale[tick_idx, GLOBAL].to(h.dtype)
        s_refine = self.tick_scale[tick_idx, REFINE].to(h.dtype)

        d_local, _ = local_op(u_local, use_cache=False, attention_mask=attention_mask)
        d_local = d_local * s_local

        use_kv_banks = len(self.kv_write_ticks) > 0
        k_written: torch.Tensor | None = None
        v_written: torch.Tensor | None = None
        if use_kv_banks:
            write_bank = self._kv_write_map.get(tick)
            read_bank = self.kv_bank_for_tick(tick)
            if write_bank is not None:
                k_written, v_written, _ = global_op.write_kv(
                    u_global, use_cache=False, position_ids=position_ids
                )
            if read_bank is None:
                d_global = torch.zeros_like(h)
            else:
                if read_bank == write_bank and k_written is not None and v_written is not None:
                    k_use, v_use = k_written, v_written
                elif k_read_in is not None and v_read_in is not None:
                    k_use, v_use = k_read_in, v_read_in
                else:
                    k_use, v_use = None, None
                if k_use is None or v_use is None:
                    d_global = torch.zeros_like(h)
                else:
                    d_global = (
                        global_op.attend_with_kv(
                            u_global,
                            k_use,
                            v_use,
                            past_len=0,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                        )
                        * s_global
                    )
        else:
            d_global, _ = global_op(
                u_global, use_cache=False, attention_mask=attention_mask, position_ids=position_ids
            )
            d_global = d_global * s_global

        d_refine = refine_op(u_refine) * s_refine

        stacked = torch.stack((d_local, d_global, d_refine), dim=-2)
        alive_f = alive.to(stacked.dtype).unsqueeze(-1)
        y_hard_ops = F.one_hot(op, num_classes=4)[..., :3].to(stacked.dtype) * alive_f
        hard_delta = (y_hard_ops.unsqueeze(-1) * stacked).sum(dim=-2)
        p_ops = probs[..., :3].to(stacked.dtype) * alive_f
        st_credit = ((p_ops - p_ops.detach()).unsqueeze(-1) * stacked.detach()).sum(dim=-2)
        delta = hard_delta + st_credit

        if self.tick_modulator is not None:
            delta = self.tick_modulator.apply_out(delta, prev_op, tick)

        h = h + delta

        if residual_ratio is not None:
            d_rms = delta.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
            h_rms = h.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
            residual_ratio_out = torch.log((d_rms + 1e-4) / (h_rms + 1e-4))
        else:
            residual_ratio_out = None

        op_onehot = F.one_hot(op, num_classes=4).float()
        alive_mask_f = alive.float().unsqueeze(-1)
        exec_counts = exec_counts + op_onehot[..., :3] * alive_mask_f
        prev_op = torch.where(alive.unsqueeze(-1), op_onehot, prev_op)
        next_alive = alive & ~commit_now

        return (
            h,
            exec_counts,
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
        )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        labels: torch.LongTensor | None = None,
        past_key_values: CounterpointQwenCache | None = None,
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
        **kwargs: Any,
    ) -> CounterpointQwenCausalLMOutput:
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

        use_cache = bool(self.config.use_cache if use_cache is None else use_cache)
        num_ticks = self.max_ticks if active_max_ticks is None else int(active_max_ticks)
        if num_ticks < 1:
            raise ValueError("active_max_ticks must be >= 1")

        h0_anchor = self.h0_norm(h0) if (self.use_h0_recall and self.h0_norm is not None) else None
        h = h0
        alive = torch.ones((B, T), dtype=torch.bool, device=device)
        exec_counts = torch.zeros((B, T, 3), dtype=torch.float32, device=device)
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
                next_cache = CounterpointQwenCache.empty(num_ticks, num_kv_banks=len(self.kv_write_ticks))
            bank_past_len = past_key_values.seq_len() if (use_kv_banks and past_key_values is not None) else 0
        else:
            next_cache = None
            bank_past_len = 0

        bank_kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.kv_write_ticks)

        sparse_eval = not torch.is_grad_enabled()
        check_empty = sparse_eval and T > 1
        need_entropy = self.training or return_trace
        use_ckpt = (
            (self._use_grad_checkpointing or self.gradient_checkpointing)
            and self.training
            and torch.is_grad_enabled()
            and not use_cache
        )

        programs_trace: list[torch.Tensor] = []
        alive_trace: list[torch.Tensor] = []
        probs_trace: list[torch.Tensor] = []
        ticks_executed = 0

        for tick in range(num_ticks):
            if check_empty and not use_cache and not bool(alive.any()):
                break
            ticks_executed = tick + 1
            tick_idx = min(tick, self.max_ticks - 1)

            if not sparse_eval and not use_cache:
                write_bank = self._kv_write_map.get(tick)
                read_bank = self.kv_bank_for_tick(tick)
                if read_bank is not None and read_bank != write_bank and bank_kv[read_bank] is not None:
                    k_read_in, v_read_in = bank_kv[read_bank]  # type: ignore[misc]
                else:
                    k_read_in, v_read_in = None, None

                if use_ckpt:
                    (
                        h,
                        exec_counts,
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
                    ) = self._gradient_checkpointing_func(
                        lambda *_args, _tick=tick: self._run_tick_stateless(
                            _tick,
                            *_args,
                            noise_scale=noise_scale,
                            use_balance_bias=use_balance_bias,
                            need_entropy=need_entropy,
                            compute_price=compute_price,
                            active_max_ticks=active_max_ticks,
                            force_program=force_program,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                        ),
                        h,
                        h0,
                        h0_anchor,
                        exec_counts,
                        prev_op,
                        alive,
                        residual_ratio,
                        survival,
                        expected_compute,
                        k_read_in,
                        v_read_in,
                    )
                else:
                    (
                        h,
                        exec_counts,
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
                    ) = self._run_tick_stateless(
                        tick,
                        h,
                        h0,
                        h0_anchor,
                        exec_counts,
                        prev_op,
                        alive,
                        residual_ratio,
                        survival,
                        expected_compute,
                        k_read_in,
                        v_read_in,
                        noise_scale=noise_scale,
                        use_balance_bias=use_balance_bias,
                        need_entropy=need_entropy,
                        compute_price=compute_price,
                        active_max_ticks=active_max_ticks,
                        force_program=force_program,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                    )

                if write_bank is not None and k_written is not None and v_written is not None:
                    bank_kv[write_bank] = (k_written, v_written)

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
                alive = next_alive
                continue

            # Eval / cached inference path (sparse packed execution + incremental cache)
            core = self.core_of_tick(tick)
            local_op = self.local_ops[core]
            global_op = self.global_ops[core]
            refine_op = self.refine_ops[core]

            decision = self.scheduler(
                h,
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
                if self._cost_weights_fp32 is None or self._cost_weights_fp32.device != h.device:
                    self._cost_weights_fp32 = torch.tensor(
                        self._cost_weights_vals, dtype=torch.float32, device=h.device
                    )
                expected_compute = expected_compute + survival * (probs * self._cost_weights_fp32).sum(dim=-1)
                survival = survival * (1.0 - probs[..., COMMIT])
            if need_g_floor and (not use_kv_banks or self.kv_bank_for_tick(tick) is not None):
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

            h_in = self.tick_modulator.apply_in(h, prev_op, tick) if self.tick_modulator is not None else h
            if h0_anchor is not None and tick > 0 and self.h0_recall is not None:
                h_in = h_in + self.h0_recall[tick_idx].to(h_in.dtype) * h0_anchor

            u_local = self.local_norms[tick_idx](h_in)
            u_global = self.global_norms[tick_idx](h_in)
            u_refine = self.refine_norms[tick_idx](h_in)

            s_local = self.tick_scale[tick_idx, LOCAL].to(h.dtype)
            s_global = self.tick_scale[tick_idx, GLOBAL].to(h.dtype)
            s_refine = self.tick_scale[tick_idx, REFINE].to(h.dtype)

            l_cache_in = (
                next_cache.local_ticks[tick]
                if (next_cache is not None and tick < len(next_cache.local_ticks))
                else None
            )
            if sparse_eval and not use_cache and check_empty and not bool(local_mask.any()):
                d_local, l_cache_out = torch.zeros_like(h), None
            else:
                d_local, l_cache_out = local_op(
                    u_local,
                    selected_mask=local_mask if sparse_eval else None,
                    cache=l_cache_in,
                    use_cache=use_cache,
                    check_empty=check_empty,
                    attention_mask=attention_mask,
                )
                d_local = d_local * s_local

            if use_cache and next_cache is not None and tick < len(next_cache.local_ticks):
                next_cache.local_ticks[tick] = l_cache_out

            if use_kv_banks:
                write_bank = self._kv_write_map.get(tick)
                if write_bank is not None:
                    b_cache_in = next_cache.global_banks[write_bank] if next_cache is not None else None
                    k_b, v_b, b_cache_out = global_op.write_kv(
                        u_global, cache=b_cache_in, use_cache=use_cache, position_ids=position_ids
                    )
                    bank_kv[write_bank] = (k_b, v_b)
                    if use_cache and next_cache is not None:
                        next_cache.global_banks[write_bank] = b_cache_out

                read_bank = self.kv_bank_for_tick(tick)
                if read_bank is None or bank_kv[read_bank] is None:
                    d_global = torch.zeros_like(h)
                elif sparse_eval and check_empty and not bool(global_mask.any()):
                    d_global = torch.zeros_like(h)
                else:
                    k_full, v_full = bank_kv[read_bank]  # type: ignore[misc]
                    d_global = (
                        global_op.attend_with_kv(
                            u_global,
                            k_full,
                            v_full,
                            past_len=bank_past_len,
                            selected_mask=global_mask if sparse_eval else None,
                            check_empty=check_empty,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                        )
                        * s_global
                    )
            else:
                g_cache_in = (
                    next_cache.global_ticks[tick]
                    if (next_cache is not None and tick < len(next_cache.global_ticks))
                    else None
                )
                if sparse_eval and not use_cache and check_empty and not bool(global_mask.any()):
                    d_global, g_cache_out = torch.zeros_like(h), None
                else:
                    d_global, g_cache_out = global_op(
                        u_global,
                        selected_mask=global_mask if sparse_eval else None,
                        cache=g_cache_in,
                        use_cache=use_cache,
                        check_empty=check_empty,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                    )
                    d_global = d_global * s_global
                if use_cache and next_cache is not None and tick < len(next_cache.global_ticks):
                    next_cache.global_ticks[tick] = g_cache_out

            d_refine = (
                refine_op(
                    u_refine,
                    selected_mask=refine_mask if sparse_eval else None,
                    check_empty=check_empty,
                )
                * s_refine
            )

            if sparse_eval:
                delta = d_local + d_global + d_refine
            else:
                stacked = torch.stack((d_local, d_global, d_refine), dim=-2)
                alive_f = alive.to(stacked.dtype).unsqueeze(-1)
                y_hard_ops = F.one_hot(op, num_classes=4)[..., :3].to(stacked.dtype) * alive_f
                hard_delta = (y_hard_ops.unsqueeze(-1) * stacked).sum(dim=-2)
                p_ops = probs[..., :3].to(stacked.dtype) * alive_f
                st_credit = ((p_ops - p_ops.detach()).unsqueeze(-1) * stacked.detach()).sum(dim=-2)
                delta = hard_delta + st_credit

            if self.tick_modulator is not None:
                delta = self.tick_modulator.apply_out(delta, prev_op, tick)
                if sparse_eval:
                    delta = delta * (alive & ~commit_now).to(delta.dtype).unsqueeze(-1)

            h = h + delta

            if residual_ratio is not None:
                d_rms = delta.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
                h_rms = h.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
                residual_ratio = torch.log((d_rms + 1e-4) / (h_rms + 1e-4))

            op_onehot = F.one_hot(op, num_classes=4).float()
            alive_mask_f = alive.float().unsqueeze(-1)
            exec_counts = exec_counts + op_onehot[..., :3] * alive_mask_f
            prev_op = torch.where(alive.unsqueeze(-1), op_onehot, prev_op)
            if return_trace:
                halt_step = torch.where(commit_now, halt_step.new_full((), tick + 1), halt_step)
                programs_trace.append(op.detach())
                alive_trace.append(alive.detach())
                probs_trace.append(probs.detach())

            alive = alive & ~commit_now

        if self.training and use_balance_bias and self.config.balance_bias_rate > 0.0:
            self.scheduler.update_balance_bias(op_totals)

        hidden_out = self.final_norm(h)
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
        mean_entropy = torch.stack(entropies).mean() if entropies else logits.new_zeros((), dtype=torch.float32)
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
            global_floor_loss = F.relu(g_share.new_tensor(float(min_global_share)) - g_share) * float(global_floor_coef)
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

        return CounterpointQwenCausalLMOutput(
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

        # Supervise continuation ops {LOCAL, GLOBAL, REFINE} ONLY (3-way CE) so the
        # rhythm prior never crushes the COMMIT logit into vanishing softmax gradient.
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
    ) -> torch.LongTensor:
        out = self.forward(
            input_ids,
            use_cache=True,
            compute_price=compute_price,
            active_max_ticks=active_max_ticks,
            force_program=force_program,
            attention_mask=attention_mask,
            logits_to_keep=1,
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
                    [cur_mask, torch.ones((cur_mask.shape[0], 1), device=cur_mask.device, dtype=cur_mask.dtype)],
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
            )
            cache = step.past_key_values
            logits = step.logits[:, -1, :]

        return torch.cat(generated, dim=1)  # type: ignore[return-value]


__all__ = [
    "CausalInstructionScheduler",
    "CounterpointQwen3_8ForCausalLM",
    "CounterpointQwenCache",
    "CounterpointQwenCausalLMOutput",
    "GlobalCache",
    "LocalCache",
    "Qwen3_8GlobalAttnOp",
    "Qwen3_8LocalGDNOp",
    "Qwen3_8RefineOp",
    "QwenRMSNormGated",
    "QwenZeroCenteredRMSNorm",
    "TickProgramModulator",
    "default_rhythm_schedule",
]
