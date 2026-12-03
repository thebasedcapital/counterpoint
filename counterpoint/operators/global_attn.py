"""GLOBAL operator: GQA/MQA + fp32 RoPE + QK-RMSNorm + Output Gate + Flash SDPA + preallocated KV cache."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from counterpoint.config import OperatorConfig
from counterpoint.nn import RMSNorm, apply_rope, build_rope_cache


@dataclass
class GlobalTickCache:
    """Preallocated static KV cache for one tick of GLOBAL attention (zero torch.cat copies)."""
    k_buf: torch.Tensor  # [B, H_kv, max_seq_len, D]
    v_buf: torch.Tensor  # [B, H_kv, max_seq_len, D]
    length: int = 0

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = k_new.shape[2]
        end = self.length + t
        self.k_buf[:, :, self.length : end] = k_new
        self.v_buf[:, :, self.length : end] = v_new
        self.length = end
        return self.k_buf[:, :, :end], self.v_buf[:, :, :end]

    def write_at(
        self, pos: int | torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write KV entries at `pos` (int or 0-D/1-D index tensor for CUDA Graph safety)."""
        t = k_new.shape[2]
        if isinstance(pos, torch.Tensor):
            if pos.ndim == 0:
                idx = (
                    pos.view(1)
                    if t == 1
                    else pos.view(1) + torch.arange(t, device=pos.device, dtype=torch.long)
                )
            else:
                idx = pos.to(dtype=torch.long)
            self.k_buf.index_copy_(2, idx, k_new)
            self.v_buf.index_copy_(2, idx, v_new)
            return self.k_buf, self.v_buf
        end = pos + t
        self.k_buf[:, :, pos:end] = k_new
        self.v_buf[:, :, pos:end] = v_new
        self.length = max(self.length, end)
        return self.k_buf[:, :, : self.length], self.v_buf[:, :, : self.length]

    def active_bytes(self) -> int:
        b, h, _, d = self.k_buf.shape
        return 2 * b * h * self.length * d * self.k_buf.element_size()


class GlobalAttentionOp(nn.Module):
    """Shared GLOBAL attention hardware operator with fused QKV+Gate projections and Flash SDPA."""

    def __init__(self, d_model: int, cfg: OperatorConfig, max_seq_len: int, max_ticks: int):
        super().__init__()
        self.d_model = d_model
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.rope_theta = cfg.rope_theta
        self.max_seq_len = max_seq_len
        self.use_output_gate = cfg.global_output_gate
        self.kv_write_ticks = tuple(cfg.kv_write_ticks)
        self.num_sink_tokens = cfg.num_sink_tokens

        proj_out = self.q_dim + 2 * self.kv_dim + (self.q_dim if self.use_output_gate else 0)
        self.qkvg_proj = nn.Linear(d_model, proj_out, bias=False)
        self.out_proj = nn.Linear(self.q_dim, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_eps)
        self.dropout_p = cfg.dropout
        self.tick_head_scale = nn.Parameter(torch.ones(max_ticks, self.num_heads))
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
                length, self.head_dim, self.rope_theta, device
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

    def _repeat_kv(self, kv: torch.Tensor) -> torch.Tensor:
        if self.num_kv_heads == self.num_heads:
            return kv
        return kv.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)

    def _finish_attention(
        self,
        x: torch.Tensor,
        q_raw: torch.Tensor,
        gate_raw: torch.Tensor | None,
        k_full: torch.Tensor,
        v_full: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        tick: int,
        past_len: int = 0,
        selected_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        kv_len = k_full.shape[2]
        S = self.num_sink_tokens
        if S > 0:
            sk = self.sink_k.to(k_full.dtype).expand(B, -1, -1, -1)
            sv = self.sink_v.to(v_full.dtype).expand(B, -1, -1, -1)
            k_eff = torch.cat((sk, k_full), dim=2)
            v_eff = torch.cat((sv, v_full), dim=2)
        else:
            k_eff, v_eff = k_full, v_full

        k_rep = self._repeat_kv(k_eff)
        v_rep = self._repeat_kv(v_eff)
        q = self.q_norm(q_raw.view(B, T, self.num_heads, self.head_dim))
        q = apply_rope(q, cos, sin).transpose(1, 2)

        if attn_mask is not None:
            if S > 0:
                sink_allow = torch.ones(
                    (*attn_mask.shape[:-1], S), device=attn_mask.device, dtype=attn_mask.dtype
                )
                eff_mask = torch.cat((sink_allow, attn_mask), dim=-1)
            else:
                eff_mask = attn_mask
            attn_out = F.scaled_dot_product_attention(
                q, k_rep, v_rep,
                attn_mask=eff_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False,
            )
        elif past_len == 0 and kv_len == T and S == 0:
            attn_out = F.scaled_dot_product_attention(
                q, k_rep, v_rep,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=True,
            )
        elif T == 1 and kv_len == past_len + 1:
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False)
        else:
            allowed = torch.arange(kv_len, device=x.device).unsqueeze(0) <= torch.arange(
                past_len, past_len + T, device=x.device
            ).unsqueeze(1)
            if S > 0:
                sink_allow = torch.ones((T, S), device=x.device, dtype=torch.bool)
                allowed = torch.cat((sink_allow, allowed), dim=-1)
            attn_out = F.scaled_dot_product_attention(
                q, k_rep, v_rep,
                attn_mask=allowed.unsqueeze(0).unsqueeze(0),
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False,
            )

        tick_idx = min(tick, self.tick_head_scale.shape[0] - 1)
        head_scale = self.tick_head_scale[tick_idx].to(attn_out.dtype).view(1, self.num_heads, 1, 1)
        attn_out = (attn_out * head_scale).transpose(1, 2).reshape(B, T, self.q_dim)
        if gate_raw is not None:
            attn_out = attn_out * torch.sigmoid(gate_raw)

        # In eval with sparse mask (T > 1), only project out_proj on selected tokens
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
        cache: GlobalTickCache | None = None,
        use_cache: bool = False,
        pos_offset: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, GlobalTickCache | None]:
        """Compute only K/V (zero Q/gate compute), apply k_norm + RoPE, and update cache if requested."""
        B, T, _ = x.shape
        pos: int | torch.Tensor = (cache.length if cache is not None else 0) if pos_offset is None else pos_offset
        cos, sin = self._rope_for_pos(T, x.device, pos)

        kv_weight = self.qkvg_proj.weight[self.q_dim : self.q_dim + 2 * self.kv_dim]
        k_raw, v_raw = F.linear(x, kv_weight).split(self.kv_dim, dim=-1)
        k_new = self.k_norm(k_raw.view(B, T, self.num_kv_heads, self.head_dim))
        k_new = apply_rope(k_new, cos, sin).transpose(1, 2)
        v_new = v_raw.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if use_cache:
            if cache is None:
                k_buf = torch.empty(
                    (B, self.num_kv_heads, self.max_seq_len, self.head_dim),
                    device=x.device, dtype=k_new.dtype,
                )
                v_buf = torch.empty_like(k_buf)
                cache = GlobalTickCache(k_buf=k_buf, v_buf=v_buf, length=0)
            if pos_offset is not None:
                k_full, v_full = cache.write_at(pos_offset, k_new, v_new)
            else:
                k_full, v_full = cache.append(k_new, v_new)
            return k_full, v_full, cache
        return k_new, v_new, None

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
        """Compute only Q (+gate) and attend against externally supplied (k_full, v_full)."""
        B, T, _ = x.shape
        if check_empty and selected_mask is not None and not torch.is_grad_enabled():
            if not bool(selected_mask.any()):
                return torch.zeros_like(x)

        pos: int | torch.Tensor = past_len if pos_idx is None else pos_idx
        cos, sin = self._rope_for_pos(T, x.device, pos)

        q_raw = F.linear(x, self.qkvg_proj.weight[: self.q_dim])
        gate_raw = F.linear(x, self.qkvg_proj.weight[-self.q_dim :]) if self.use_output_gate else None
        return self._finish_attention(
            x, q_raw, gate_raw, k_full, v_full, cos, sin,
            tick=tick, past_len=past_len, selected_mask=selected_mask, attn_mask=attn_mask,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        tick: int,
        selected_mask: torch.Tensor | None = None,
        cache: GlobalTickCache | None = None,
        use_cache: bool = False,
        check_empty: bool = False,
    ) -> tuple[torch.Tensor, GlobalTickCache | None]:
        """Run GLOBAL attention using fast Flash/SDPA (zero Python batch loops or sync stalls).

        When `check_empty=True` (used for prefill/eval when `not use_cache`), skips the entire
        operator if no token selected GLOBAL on this tick.
        """
        B, T, _ = x.shape
        past_len = cache.length if cache is not None else 0

        if check_empty and selected_mask is not None and not use_cache and not torch.is_grad_enabled():
            if not bool(selected_mask.any()):
                return torch.zeros_like(x), None

        cos, sin = self._rope_for_pos(T, x.device, past_len)

        proj = self.qkvg_proj(x)
        if self.use_output_gate:
            q_raw, k_raw, v_raw, gate_raw = torch.split(
                proj, [self.q_dim, self.kv_dim, self.kv_dim, self.q_dim], dim=-1
            )
        else:
            q_raw, k_raw, v_raw = torch.split(proj, [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
            gate_raw = None

        k_new = self.k_norm(k_raw.view(B, T, self.num_kv_heads, self.head_dim))
        k_new = apply_rope(k_new, cos, sin).transpose(1, 2)  # [B, H_kv, T, Dh]
        v_new = v_raw.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if use_cache:
            if cache is None:
                k_buf = torch.empty(
                    (B, self.num_kv_heads, self.max_seq_len, self.head_dim),
                    device=x.device, dtype=k_new.dtype,
                )
                v_buf = torch.empty_like(k_buf)
                cache = GlobalTickCache(k_buf=k_buf, v_buf=v_buf, length=0)
            k_full, v_full = cache.append(k_new, v_new)
            new_cache = cache
        else:
            k_full, v_full = k_new, v_new
            new_cache = None

        delta = self._finish_attention(
            x, q_raw, gate_raw, k_full, v_full, cos, sin,
            tick=tick, past_len=past_len, selected_mask=selected_mask,
        )
        return delta, new_cache
