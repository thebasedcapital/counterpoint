"""LOCAL v5 operator: EnhancedGatedDeltaNetOp.

Upgrades GatedDeltaNetOp with late-2026 linear-attention primitives while staying
100% compatible with existing `gdn_chunk_wy_triton`, `gdn_decode_step_triton`,
and native C++20 AVX-512 (`libgdn_cpu.so`) kernels:

1. Short-conv residual bypass (`local_conv_skip`): preserves direct token gradient
   flow around the causal depthwise short-convolution.
2. OSDN diagonal right-preconditioned keys (`k_scale`) + KLA L2-normalization
   (`arXiv:2605.13473`, `arXiv:2605.08587`): learns a positive diagonal key
   scaling `(0.5 + sigmoid(k_scale(u)))` before unit-norm projection, rotating/
   stretching keys into task-optimal subspaces while maintaining exact `||k||_2 = 1`
   for Householder stability.
3. GDN-2 decoupled value-write gate (`v_gate`, `arXiv:2605.22791`): per-head
   input-dependent write strength `sigmoid(v_gate(u))` decoupled from the
   erase/reflection gate `beta in (0, 2)` (`signed_beta`).
4. Optional multi-step DeltaProduct (`delta_steps = 2`): interleaves `S` rank-1
   Householder updates per token along `[B, H, T * S, D]` and reads the final
   substep `[S - 1 :: S]`, giving rank-S state transitions with exact chunkwise
   WY and exact 1-token incremental cache equivalence.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from counterpoint.config import OperatorConfig
from counterpoint.nn import RMSNorm
from counterpoint.operators.gdn_triton import gdn_chunk_wy_triton
from counterpoint.operators.local import LocalTickCache, _gdn_infer_fast, gdn_chunk_wy


class EnhancedGatedDeltaNetOp(nn.Module):
    """Drop-in v5 upgrade to GatedDeltaNetOp with OSDN key scaling, GDN-2 write gate, and optional DeltaProduct."""

    def __init__(
        self,
        d_model: int,
        cfg: OperatorConfig,
        max_ticks: int,
        *,
        delta_steps: int | None = None,
        conv_skip: bool | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = cfg.local_heads
        self.key_head_dim = cfg.local_key_head_dim
        self.value_head_dim = cfg.local_value_head_dim
        self.key_dim = self.num_heads * self.key_head_dim
        self.value_dim = self.num_heads * self.value_head_dim
        self.conv_kernel = cfg.local_conv_kernel
        self.chunk_size = cfg.local_chunk_size
        self.use_triton_wy = cfg.use_triton_wy
        self.signed_beta = cfg.signed_beta

        self.delta_steps = int(getattr(cfg, "local_delta_steps", 1) if delta_steps is None else delta_steps)
        if self.delta_steps < 1:
            raise ValueError(f"delta_steps must be >= 1, got {self.delta_steps}")
        self.use_conv_skip = bool(getattr(cfg, "local_conv_skip", True) if conv_skip is None else conv_skip)

        self.conv = nn.Conv1d(
            d_model, d_model, kernel_size=self.conv_kernel, groups=d_model, bias=True
        )
        if self.use_conv_skip:
            self.conv_skip = nn.Parameter(torch.full((d_model,), 0.25))
        else:
            self.register_parameter("conv_skip", None)

        # Fused Q / K*S / V*S / alpha / beta*S projection
        S = self.delta_steps
        self._proj_splits = [
            self.key_dim,
            S * self.key_dim,
            S * self.value_dim,
            self.num_heads,
            S * self.num_heads,
        ]
        self.qkvab_proj = nn.Linear(d_model, sum(self._proj_splits), bias=True)

        # OSDN positive diagonal key scaling + GDN-2 decoupled per-head value write gate
        self.k_scale_proj = nn.Linear(d_model, S * self.key_dim, bias=True)
        self.v_gate_proj = nn.Linear(d_model, S * self.num_heads, bias=True)

        self.output_gate = nn.Linear(d_model, self.value_dim, bias=False)
        self.out_proj = nn.Linear(self.value_dim, d_model, bias=False)
        self.q_norm = RMSNorm(self.key_head_dim, cfg.rms_eps)
        self.k_norm = RMSNorm(self.key_head_dim, cfg.rms_eps)
        self.out_norm = RMSNorm(self.value_head_dim, cfg.rms_eps)
        self.dropout = nn.Dropout(cfg.dropout)
        self.tick_head_scale = nn.Parameter(torch.ones(max_ticks, self.num_heads))
        self._alpha_bias = cfg.local_alpha_bias
        self._beta_bias = cfg.local_beta_bias
        self._v_gate_bias = float(getattr(cfg, "local_v_gate_bias", 2.0))
        self.reset_gate_biases()

    def reset_gate_biases(self) -> None:
        with torch.no_grad():
            self.qkvab_proj.bias.zero_()
            a_start = self._proj_splits[0] + self._proj_splits[1] + self._proj_splits[2]
            b_start = a_start + self.num_heads
            self.qkvab_proj.bias[a_start:b_start].fill_(self._alpha_bias)
            self.qkvab_proj.bias[b_start:].fill_(self._beta_bias)
            # 0.5 + sigmoid(0) = 1.0 (identity diagonal key scaling at init)
            self.k_scale_proj.bias.zero_()
            # sigmoid(2.0) ~= 0.88 (near-full write at init, free to suppress to 0)
            self.v_gate_proj.bias.fill_(self._v_gate_bias)

    def _causal_conv(
        self, x: torch.Tensor, conv_buf: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xt = x.transpose(1, 2)  # [B, D, T]
        pad_len = self.conv_kernel - 1
        if pad_len == 0:
            return self.conv(xt).transpose(1, 2), xt[:, :, :0]
        if conv_buf is None:
            padded = F.pad(xt, (pad_len, 0))
        else:
            padded = torch.cat([conv_buf.to(xt.dtype), xt], dim=-1)
        new_buf = padded[:, :, -pad_len:].detach()
        out = self.conv(padded).transpose(1, 2)
        return out, new_buf

    def _run_gdn(
        self,
        q_h: torch.Tensor,
        k_h: torch.Tensor,
        v_h: torch.Tensor,
        g_h: torch.Tensor,
        b_h: torch.Tensor,
        init_state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not torch.is_grad_enabled():
            return _gdn_infer_fast(q_h, k_h, v_h, g_h, b_h, initial_state=init_state)
        if self.use_triton_wy and q_h.is_cuda:
            return gdn_chunk_wy_triton(
                q_h, k_h, v_h, g_h, b_h, chunk_size=self.chunk_size, initial_state=init_state
            )
        return gdn_chunk_wy(
            q_h, k_h, v_h, g_h, b_h, chunk_size=self.chunk_size, initial_state=init_state
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        tick: int,
        selected_mask: torch.Tensor | None = None,
        cache: LocalTickCache | None = None,
        use_cache: bool = False,
        check_empty: bool = False,
    ) -> tuple[torch.Tensor, LocalTickCache | None]:
        B, T, _ = x.shape
        if check_empty and selected_mask is not None and not use_cache and not torch.is_grad_enabled():
            if not bool(selected_mask.any()):
                return torch.zeros_like(x), None

        conv_out, new_conv_buf = self._causal_conv(x, cache.conv_buf if cache is not None else None)
        u = F.silu(conv_out)
        if self.conv_skip is not None:
            u = u + self.conv_skip.to(u.dtype) * x

        proj = self.qkvab_proj(u)
        q_raw, k_raw, v_raw, a_raw, b_raw = torch.split(proj, self._proj_splits, dim=-1)

        H = self.num_heads
        Dk = self.key_head_dim
        Dv = self.value_head_dim
        S = self.delta_steps

        q = self.q_norm(q_raw.view(B, T, H, Dk))
        q = q * torch.rsqrt(q.float().square().sum(dim=-1, keepdim=True) + 1e-6).to(q.dtype)

        k_precond = (0.5 + torch.sigmoid(self.k_scale_proj(u))).to(q.dtype)
        v_write_gate = torch.sigmoid(self.v_gate_proj(u)).to(v_raw.dtype)
        g_tok = -F.softplus(-a_raw.float())  # [B, T, H]
        beta_raw = (2.0 * torch.sigmoid(b_raw)) if self.signed_beta else torch.sigmoid(b_raw)

        if S == 1:
            k = self.k_norm(k_raw.view(B, T, H, Dk))
            k = k * k_precond.view(B, T, H, Dk)
            k = k * torch.rsqrt(k.float().square().sum(dim=-1, keepdim=True) + 1e-6).to(k.dtype)
            v = v_raw.view(B, T, H, Dv) * v_write_gate.view(B, T, H, 1)

            q_h = q.transpose(1, 2)
            k_h = k.transpose(1, 2)
            v_h = v.transpose(1, 2)
            g_h = g_tok.transpose(1, 2)
            b_h = beta_raw.transpose(1, 2)
        else:
            k = self.k_norm(k_raw.view(B, T, S, H, Dk))
            k = k * k_precond.view(B, T, S, H, Dk)
            k = k * torch.rsqrt(k.float().square().sum(dim=-1, keepdim=True) + 1e-6).to(k.dtype)
            v = v_raw.view(B, T, S, H, Dv) * v_write_gate.view(B, T, S, H, 1)

            q_full = q.new_zeros(B, T, S, H, Dk)
            q_full[:, :, -1, :, :] = q

            g_full = g_tok.new_zeros(B, T, S, H)
            g_full[:, :, 0, :] = g_tok
            beta_full = beta_raw.view(B, T, S, H)

            q_h = q_full.permute(0, 3, 1, 2, 4).reshape(B, H, T * S, Dk)
            k_h = k.permute(0, 3, 1, 2, 4).reshape(B, H, T * S, Dk)
            v_h = v.permute(0, 3, 1, 2, 4).reshape(B, H, T * S, Dv)
            g_h = g_full.permute(0, 3, 1, 2).reshape(B, H, T * S)
            b_h = beta_full.permute(0, 3, 1, 2).reshape(B, H, T * S)

        init_state = cache.state if cache is not None else None
        raw, new_state = self._run_gdn(q_h, k_h, v_h, g_h, b_h, init_state)
        if S > 1:
            raw = raw[:, :, S - 1 :: S, :]

        new_cache = LocalTickCache(conv_buf=new_conv_buf, state=new_state) if use_cache else None

        raw = self.out_norm(raw.transpose(1, 2))
        tick_idx = min(tick, self.tick_head_scale.shape[0] - 1)
        head_scale = self.tick_head_scale[tick_idx].to(raw.dtype).view(1, 1, H, 1)
        raw = (raw * head_scale).reshape(B, T, self.value_dim)

        if selected_mask is not None and not torch.is_grad_enabled():
            if T == 1:
                gate = F.silu(self.output_gate(x))
                delta = self.out_proj(raw * gate) * selected_mask.to(raw.dtype).unsqueeze(-1)
                return delta, new_cache
            sel_raw = raw[selected_mask]
            sel_gate = F.silu(self.output_gate(x[selected_mask]))
            sel_out = self.out_proj(sel_raw * sel_gate)
            delta = torch.zeros_like(x, dtype=sel_out.dtype)
            delta[selected_mask] = sel_out
            return delta, new_cache

        gate = F.silu(self.output_gate(x))
        delta = self.dropout(self.out_proj(raw * gate))
        return delta, new_cache


__all__ = ["EnhancedGatedDeltaNetOp", "LocalTickCache"]
