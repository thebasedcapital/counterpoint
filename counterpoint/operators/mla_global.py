"""MLA GLOBAL operator: DeepSeek-style Multi-Head Latent Attention with decoupled RoPE and static latent cache."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from counterpoint.config import OperatorConfig
from counterpoint.nn import RMSNorm, apply_rope, build_rope_cache


@dataclass
class MLATickCache:
    """Preallocated static latent KV cache for one tick/bank of MLA global attention."""

    latent_buf: torch.Tensor  # [B, 1, max_seq_len, kv_latent_dim + rope_head_dim]
    length: int = 0

    def append(self, latent_new: torch.Tensor) -> torch.Tensor:
        """Append `[B, 1, T, D_lat]` entries and return the active `[B, 1, end, D_lat]` slice."""
        t = latent_new.shape[2]
        end = self.length + t
        self.latent_buf[:, :, self.length : end] = latent_new
        self.length = end
        return self.latent_buf[:, :, :end]

    def write_at(self, pos: int | torch.Tensor, latent_new: torch.Tensor) -> torch.Tensor:
        """Write latent entries at `pos` (int or 0-D/1-D index tensor for CUDA Graph safety)."""
        t = latent_new.shape[2]
        if isinstance(pos, torch.Tensor):
            if pos.ndim == 0:
                idx = (
                    pos.view(1)
                    if t == 1
                    else pos.view(1) + torch.arange(t, device=pos.device, dtype=torch.long)
                )
            else:
                idx = pos.to(dtype=torch.long)
            self.latent_buf.index_copy_(2, idx, latent_new)
            return self.latent_buf
        end = pos + t
        self.latent_buf[:, :, pos:end] = latent_new
        self.length = max(self.length, end)
        return self.latent_buf[:, :, : self.length]

    def active_bytes(self) -> int:
        """Return exact active cache memory in bytes: `B * length * (kv_latent_dim + rope_head_dim) * element_size`."""
        b, h, _, d = self.latent_buf.shape
        return b * h * self.length * d * self.latent_buf.element_size()


class MLAGlobalAttentionOp(nn.Module):
    """DeepSeek-style Multi-Head Latent Attention drop-in replacement for `GlobalAttentionOp`."""

    def __init__(
        self,
        d_model: int,
        cfg: OperatorConfig,
        max_seq_len: int,
        max_ticks: int,
        kv_latent_dim: int = 48,
        rope_head_dim: int = 16,
    ):
        super().__init__()
        if kv_latent_dim < 1:
            raise ValueError(f"kv_latent_dim must be positive, got {kv_latent_dim}")
        if rope_head_dim < 2 or rope_head_dim % 2 != 0 or rope_head_dim >= cfg.head_dim:
            raise ValueError(
                f"rope_head_dim must be even, >= 2, and < head_dim ({cfg.head_dim}), got {rope_head_dim}"
            )

        self.d_model = d_model
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_heads
        self.head_dim = cfg.head_dim
        self.kv_latent_dim = kv_latent_dim
        self.rope_head_dim = rope_head_dim
        self.nope_head_dim = self.head_dim - self.rope_head_dim
        self.latent_dim = self.kv_latent_dim + self.rope_head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.rope_theta = cfg.rope_theta
        self.max_seq_len = max_seq_len
        self.use_output_gate = cfg.global_output_gate
        self.kv_write_ticks = tuple(cfg.kv_write_ticks)
        self.num_sink_tokens = cfg.num_sink_tokens
        self.dropout_p = cfg.dropout

        self.q_proj = nn.Linear(d_model, self.q_dim, bias=False)
        if self.use_output_gate:
            self.gate_proj: nn.Linear | None = nn.Linear(d_model, self.q_dim, bias=False)
        else:
            self.register_module("gate_proj", None)

        self.kv_down_proj = nn.Linear(d_model, self.latent_dim, bias=False)
        self.kv_norm = RMSNorm(self.kv_latent_dim, cfg.rms_eps)
        self.k_up_proj = nn.Linear(
            self.kv_latent_dim, self.num_heads * self.nope_head_dim, bias=False
        )
        self.v_up_proj = nn.Linear(
            self.kv_latent_dim, self.num_heads * self.head_dim, bias=False
        )

        self.q_norm = RMSNorm(self.rope_head_dim, cfg.rms_eps)
        self.k_rope_norm = RMSNorm(self.rope_head_dim, cfg.rms_eps)
        self.out_proj = nn.Linear(self.q_dim, d_model, bias=False)
        self.tick_head_scale = nn.Parameter(torch.ones(max_ticks, self.num_heads))

        if self.num_sink_tokens > 0:
            self.sink_k = nn.Parameter(
                torch.randn(1, self.num_heads, self.num_sink_tokens, self.head_dim) * 0.02
            )
            self.sink_v = nn.Parameter(
                torch.zeros(1, self.num_heads, self.num_sink_tokens, self.head_dim)
            )
        else:
            self.register_parameter("sink_k", None)
            self.register_parameter("sink_v", None)

        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._rope_cos is None
            or self._rope_cos.shape[0] < seq_len
            or self._rope_cos.device != device
        ):
            length = max(self.max_seq_len, seq_len)
            self._rope_cos, self._rope_sin = build_rope_cache(
                length, self.rope_head_dim, self.rope_theta, device
            )
        return self._rope_cos, self._rope_sin

    def _rope_for_pos(
        self, T: int, device: torch.device, pos: int | torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(pos, torch.Tensor):
            cos_all, sin_all = self._get_rope(self.max_seq_len, device)
            if pos.ndim == 0:
                idx = (
                    pos.view(1)
                    if T == 1
                    else pos.view(1) + torch.arange(T, device=device, dtype=torch.long)
                )
            else:
                idx = pos.to(dtype=torch.long)
            return cos_all[idx], sin_all[idx]
        total_len = pos + T
        if total_len > self.max_seq_len:
            raise ValueError(f"total sequence length {total_len} exceeds max_seq_len={self.max_seq_len}")
        cos_all, sin_all = self._get_rope(total_len, device)
        return cos_all[pos:total_len], sin_all[pos:total_len]

    def _project_latent(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project `x` into compressed latent `c_kv` and normalized, RoPE-rotated `k_rope`."""
        B, T, _ = x.shape
        c_kv, k_rope_raw = self.kv_down_proj(x).split(
            (self.kv_latent_dim, self.rope_head_dim), dim=-1
        )
        k_rope = self.k_rope_norm(k_rope_raw).view(B, T, 1, self.rope_head_dim)
        k_rope = apply_rope(k_rope, cos, sin).transpose(1, 2)
        return c_kv.unsqueeze(1), k_rope

    def _update_cache(
        self,
        cache: MLATickCache | None,
        c_kv_new: torch.Tensor,
        k_rope_new: torch.Tensor,
        pos_offset: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, MLATickCache]:
        """Store `[c_kv_new, k_rope_new]` in `MLATickCache` and return unpacked full views."""
        latent_new = torch.cat((c_kv_new, k_rope_new), dim=-1)
        if cache is None:
            B = latent_new.shape[0]
            latent_buf = torch.empty(
                (B, 1, self.max_seq_len, self.latent_dim),
                device=latent_new.device,
                dtype=latent_new.dtype,
            )
            cache = MLATickCache(latent_buf=latent_buf, length=0)
        latent_full = (
            cache.write_at(pos_offset, latent_new)
            if pos_offset is not None
            else cache.append(latent_new)
        )
        c_kv_full, k_rope_full = latent_full.split(
            (self.kv_latent_dim, self.rope_head_dim), dim=-1
        )
        return c_kv_full, k_rope_full, cache

    def _expand_kv(
        self, c_kv_full: torch.Tensor, k_rope_full: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Up-project cached latent `(c_kv_full, k_rope_full)` into full multi-head K/V tensors."""
        c_kv = c_kv_full.squeeze(1) if c_kv_full.ndim == 4 else c_kv_full
        k_rope = k_rope_full.unsqueeze(1) if k_rope_full.ndim == 3 else k_rope_full
        B, kv_len, _ = c_kv.shape

        c_norm = self.kv_norm(c_kv)
        k_nope = (
            self.k_up_proj(c_norm)
            .view(B, kv_len, self.num_heads, self.nope_head_dim)
            .transpose(1, 2)
        )
        k_rope_exp = k_rope.expand(B, self.num_heads, kv_len, self.rope_head_dim)
        k_full = torch.cat((k_nope, k_rope_exp), dim=-1)
        v_full = (
            self.v_up_proj(c_norm)
            .view(B, kv_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        return k_full, v_full

    def _finish_attention(
        self,
        x: torch.Tensor,
        q_raw: torch.Tensor,
        gate_raw: torch.Tensor | None,
        c_kv_full: torch.Tensor,
        k_rope_full: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        tick: int,
        past_len: int = 0,
        selected_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        k_full, v_full = self._expand_kv(c_kv_full, k_rope_full)
        kv_len = k_full.shape[2]
        S = self.num_sink_tokens
        if S > 0:
            sk = self.sink_k.to(k_full.dtype).expand(B, -1, -1, -1)
            sv = self.sink_v.to(v_full.dtype).expand(B, -1, -1, -1)
            k_eff = torch.cat((sk, k_full), dim=2)
            v_eff = torch.cat((sv, v_full), dim=2)
        else:
            k_eff, v_eff = k_full, v_full

        q_nope, q_rope = q_raw.view(B, T, self.num_heads, self.head_dim).split(
            (self.nope_head_dim, self.rope_head_dim), dim=-1
        )
        q_rope = apply_rope(self.q_norm(q_rope), cos, sin)
        q = torch.cat((q_nope, q_rope), dim=-1).transpose(1, 2)

        if attn_mask is not None:
            if S > 0:
                sink_allow = torch.ones(
                    (*attn_mask.shape[:-1], S), device=attn_mask.device, dtype=attn_mask.dtype
                )
                eff_mask = torch.cat((sink_allow, attn_mask), dim=-1)
            else:
                eff_mask = attn_mask
            attn_out = F.scaled_dot_product_attention(
                q, k_eff, v_eff,
                attn_mask=eff_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False,
            )
        elif past_len == 0 and kv_len == T and S == 0:
            attn_out = F.scaled_dot_product_attention(
                q, k_eff, v_eff,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=True,
            )
        elif T == 1 and kv_len == past_len + 1:
            attn_out = F.scaled_dot_product_attention(q, k_eff, v_eff, is_causal=False)
        else:
            allowed = torch.arange(kv_len, device=x.device).unsqueeze(0) <= torch.arange(
                past_len, past_len + T, device=x.device
            ).unsqueeze(1)
            if S > 0:
                sink_allow = torch.ones((T, S), device=x.device, dtype=torch.bool)
                allowed = torch.cat((sink_allow, allowed), dim=-1)
            attn_out = F.scaled_dot_product_attention(
                q, k_eff, v_eff,
                attn_mask=allowed.unsqueeze(0).unsqueeze(0),
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False,
            )

        tick_idx = min(tick, self.tick_head_scale.shape[0] - 1)
        head_scale = self.tick_head_scale[tick_idx].to(attn_out.dtype).view(1, self.num_heads, 1, 1)
        attn_out = (attn_out * head_scale).transpose(1, 2).reshape(B, T, self.q_dim)
        if gate_raw is not None:
            attn_out = attn_out * torch.sigmoid(gate_raw)

        if selected_mask is not None and not torch.is_grad_enabled() and T > 1:
            sel_out = self.out_proj(attn_out[selected_mask])
            delta = torch.zeros_like(x, dtype=sel_out.dtype)
            delta[selected_mask] = sel_out
            return delta

        delta = self.out_proj(attn_out)
        if selected_mask is not None and not torch.is_grad_enabled():
            delta = delta * selected_mask.to(delta.dtype).unsqueeze(-1)
        return delta

    def write_kv(
        self,
        x: torch.Tensor,
        *,
        cache: MLATickCache | None = None,
        use_cache: bool = False,
        pos_offset: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, MLATickCache | None]:
        """Compute compressed latent `(c_kv, k_rope)` (zero Q/gate compute) and update cache if requested."""
        _, T, _ = x.shape
        pos: int | torch.Tensor = (
            (cache.length if cache is not None else 0) if pos_offset is None else pos_offset
        )
        cos, sin = self._rope_for_pos(T, x.device, pos)
        c_kv_new, k_rope_new = self._project_latent(x, cos, sin)

        if use_cache:
            return self._update_cache(cache, c_kv_new, k_rope_new, pos_offset=pos_offset)
        return c_kv_new, k_rope_new, None

    def attend_with_kv(
        self,
        x: torch.Tensor,
        k_full: torch.Tensor,
        v_full: torch.Tensor,
        *,
        tick: int,
        past_len: int = 0,
        selected_mask: torch.Tensor | None = None,
        check_empty: bool = False,
        attn_mask: torch.Tensor | None = None,
        pos_idx: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute Q (+gate), expand cached `(c_kv_full, k_rope_full)` into multi-head K/V, and attend."""
        _, T, _ = x.shape
        if check_empty and selected_mask is not None and not torch.is_grad_enabled():
            if not bool(selected_mask.any()):
                return torch.zeros_like(x)

        pos: int | torch.Tensor = past_len if pos_idx is None else pos_idx
        cos, sin = self._rope_for_pos(T, x.device, pos)
        q_raw = self.q_proj(x)
        gate_raw = self.gate_proj(x) if self.gate_proj is not None else None
        return self._finish_attention(
            x,
            q_raw,
            gate_raw,
            k_full,
            v_full,
            cos,
            sin,
            tick=tick,
            past_len=past_len,
            selected_mask=selected_mask,
            attn_mask=attn_mask,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        tick: int,
        selected_mask: torch.Tensor | None = None,
        cache: MLATickCache | None = None,
        use_cache: bool = False,
        check_empty: bool = False,
    ) -> tuple[torch.Tensor, MLATickCache | None]:
        """Run MLA global attention with optional static latent KV caching."""
        _, T, _ = x.shape
        past_len = cache.length if cache is not None else 0

        if check_empty and selected_mask is not None and not use_cache and not torch.is_grad_enabled():
            if not bool(selected_mask.any()):
                return torch.zeros_like(x), None

        cos, sin = self._rope_for_pos(T, x.device, past_len)
        c_kv_new, k_rope_new = self._project_latent(x, cos, sin)

        if use_cache:
            c_kv_full, k_rope_full, new_cache = self._update_cache(cache, c_kv_new, k_rope_new)
        else:
            c_kv_full, k_rope_full = c_kv_new, k_rope_new
            new_cache = None

        q_raw = self.q_proj(x)
        gate_raw = self.gate_proj(x) if self.gate_proj is not None else None
        delta = self._finish_attention(
            x,
            q_raw,
            gate_raw,
            c_kv_full,
            k_rope_full,
            cos,
            sin,
            tick=tick,
            past_len=past_len,
            selected_mask=selected_mask,
        )
        return delta, new_cache
