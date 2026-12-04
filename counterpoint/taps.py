"""TAPS: Trajectory-Adaptive Progress-vs-Fluctuation Step Scaling.

Implements causal online step-size scheduling from:
  "Scheduling Recursive Reasoning in Looped Transformers" (arXiv:2609.36653, Sep 2026).

At each reasoning tick t >= 1, decomposes each token's residual update delta_t
against its causal exponential moving average ema_delta_{t-1} into:
  - persistent progress:    progress    = <delta_t, ema_delta_{t-1}>
  - centered fluctuation:   fluctuation = ||delta_t - ema_delta_{t-1}||^2
  - signal-to-noise ratio:  snr         = progress / (fluctuation + eps_rel)

Produces a bounded contractive step multiplier eta_t in [min_scale, max_scale]
that preserves aligned progress while smoothly damping oscillatory steps during
training and 8 -> 32 tick test-time extrapolation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class TAPSState:
    """Causal per-token EMA state tracked across reasoning ticks."""

    ema_delta: torch.Tensor  # [B, T, D] float32
    tick: int = 0


def _compute_taps_step(
    delta: torch.Tensor,
    state: TAPSState | torch.Tensor | None,
    *,
    gamma: float,
    min_scale: float,
    max_scale: float,
    slope: torch.Tensor | float,
    bias: torch.Tensor | float,
    eps: float,
    tick: int | None,
    alive_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, TAPSState, dict[str, torch.Tensor]]:
    if delta.ndim < 2:
        raise ValueError(f"delta must have at least 2 dims [..., D], got {tuple(delta.shape)}")
    if not 0.0 <= gamma < 1.0:
        raise ValueError(f"gamma must be in [0, 1), got {gamma}")
    if not 0.0 < min_scale < max_scale:
        raise ValueError(f"require 0 < min_scale < max_scale, got ({min_scale}, {max_scale})")

    if state is None:
        ema_prev: torch.Tensor | None = None
        cur_tick = 0 if tick is None else int(tick)
    elif isinstance(state, TAPSState):
        ema_prev = state.ema_delta
        cur_tick = (state.tick + 1) if tick is None else int(tick)
    else:
        ema_prev = state
        cur_tick = 1 if tick is None else int(tick)

    delta_f = delta.float()
    scalar_shape = (*delta.shape[:-1], 1)

    if ema_prev is None or cur_tick < 1:
        eta = torch.ones(scalar_shape, device=delta.device, dtype=delta.dtype)
        ema_next = (1.0 - gamma) * delta_f
        if alive_mask is not None:
            ema_next = torch.where(alive_mask.unsqueeze(-1), ema_next, torch.zeros_like(ema_next))
        zeros = torch.zeros(scalar_shape, device=delta.device, dtype=torch.float32)
        metrics = {"progress": zeros, "fluctuation": zeros, "snr": zeros}
        return eta, TAPSState(ema_delta=ema_next, tick=cur_tick), metrics

    ema_prev_f = ema_prev.float()
    progress = (delta_f * ema_prev_f).sum(dim=-1, keepdim=True)
    fluctuation = (delta_f - ema_prev_f).square().sum(dim=-1, keepdim=True)
    energy = delta_f.square().sum(dim=-1, keepdim=True) + ema_prev_f.square().sum(dim=-1, keepdim=True)
    snr = progress / (fluctuation + eps * energy + 1e-12)

    snr_clamped = snr.clamp(-1.0, 16.0)
    eta_f = min_scale + (max_scale - min_scale) * torch.sigmoid(slope * snr_clamped + bias)
    ema_candidate = gamma * ema_prev_f + (1.0 - gamma) * delta_f

    if alive_mask is not None:
        mask = alive_mask.unsqueeze(-1)
        ema_next = torch.where(mask, ema_candidate, ema_prev_f)
        eta_f = torch.where(mask, eta_f, torch.ones_like(eta_f))
    else:
        ema_next = ema_candidate

    metrics = {"progress": progress, "fluctuation": fluctuation, "snr": snr}
    return eta_f.to(delta.dtype), TAPSState(ema_delta=ema_next, tick=cur_tick), metrics


class TAPSController(nn.Module):
    """Trainable causal progress-vs-fluctuation step controller across ticks."""

    def __init__(
        self,
        gamma: float = 0.6,
        min_scale: float = 0.25,
        max_scale: float = 1.25,
        init_slope: float = 20.0,
        init_bias: float | None = None,
        eps: float = 1e-6,
    ):
        super().__init__()
        if not 0.0 <= gamma < 1.0:
            raise ValueError(f"gamma must be in [0, 1), got {gamma}")
        if not 0.0 < min_scale < max_scale:
            raise ValueError(f"require 0 < min_scale < max_scale, got ({min_scale}, {max_scale})")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")

        self.gamma = float(gamma)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.eps = float(eps)

        if init_bias is None:
            target_p = (1.0 - self.min_scale) / (self.max_scale - self.min_scale)
            target_p = min(max(target_p, 0.05), 0.95)
            init_bias = math.log(target_p / (1.0 - target_p))

        self.scale_slope = nn.Parameter(torch.tensor(float(init_slope), dtype=torch.float32))
        self.scale_bias = nn.Parameter(torch.tensor(float(init_bias), dtype=torch.float32))

    def forward(
        self,
        delta: torch.Tensor,
        state: TAPSState | torch.Tensor | None = None,
        *,
        tick: int | None = None,
        alive_mask: torch.Tensor | None = None,
        return_metrics: bool = False,
    ) -> tuple[torch.Tensor, TAPSState] | tuple[torch.Tensor, TAPSState, dict[str, torch.Tensor]]:
        eta, next_state, metrics = _compute_taps_step(
            delta,
            state,
            gamma=self.gamma,
            min_scale=self.min_scale,
            max_scale=self.max_scale,
            slope=self.scale_slope,
            bias=self.scale_bias,
            eps=self.eps,
            tick=tick,
            alive_mask=alive_mask,
        )
        if return_metrics:
            return eta, next_state, metrics
        return eta, next_state

    def apply(
        self,
        delta: torch.Tensor,
        state: TAPSState | torch.Tensor | None = None,
        *,
        tick: int | None = None,
        alive_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, TAPSState]:
        """Compute eta_t and return (eta_t * delta, next_state)."""
        eta, next_state, _ = _compute_taps_step(
            delta,
            state,
            gamma=self.gamma,
            min_scale=self.min_scale,
            max_scale=self.max_scale,
            slope=self.scale_slope,
            bias=self.scale_bias,
            eps=self.eps,
            tick=tick,
            alive_mask=alive_mask,
        )
        return delta * eta, next_state


def apply_taps_damping(
    delta: torch.Tensor,
    state: TAPSState | torch.Tensor | None = None,
    *,
    gamma: float = 0.6,
    min_scale: float = 0.25,
    max_scale: float = 1.0,
    slope: float = 20.0,
    bias: float = 1.0,
    eps: float = 1e-6,
    tick: int | None = None,
    alive_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, TAPSState]:
    """Zero-shot inference damping helper returning (eta_t * delta, next_state)."""
    eta, next_state, _ = _compute_taps_step(
        delta,
        state,
        gamma=gamma,
        min_scale=min_scale,
        max_scale=max_scale,
        slope=slope,
        bias=bias,
        eps=eps,
        tick=tick,
        alive_mask=alive_mask,
    )
    return delta * eta, next_state


__all__ = ["TAPSController", "TAPSState", "apply_taps_damping"]
