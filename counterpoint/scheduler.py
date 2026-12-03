"""Stateful O(1)-per-token causal instruction scheduler for LOCAL, GLOBAL, REFINE, and COMMIT."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from counterpoint.config import SchedulerConfig
from counterpoint.nn import FourierDepthFeatures, RMSNorm

INSTRUCTIONS = ("local", "global", "refine", "commit")
LOCAL = 0
GLOBAL = 1
REFINE = 2
COMMIT = 3


@dataclass
class SchedulerDecision:
    logits: torch.Tensor        # [B, T, 4] float32 (masked if tick < min_ticks)
    probs: torch.Tensor         # [B, T, 4] float32
    op: torch.Tensor            # [B, T] long in {0, 1, 2, 3}
    entropy: torch.Tensor       # scalar float32


class CausalInstructionScheduler(nn.Module):
    """Causal VM control unit with zero CPU-GPU syncs in the hot loop.

    Reads strictly per-token causal state (zero sequence-wide cummax/cumsum scans):
      - RMSNorm(h): current token machine state
      - RMSNorm(h - h0): cumulative transformation from initial embedding
      - tick_embed[tick]: internal clock cycle embedding (indexed directly from weight)
      - exec_counts / max_ticks: [3] normalized count of LOCAL/GLOBAL/REFINE executed so far
      - prev_op: [4] one-hot of previous tick's instruction
      - budget[tick]: [1] fraction of remaining ticks (preallocated buffer)
      - optional price features [log1p(price * 100), price * 100] when price_conditioned=True
    """

    def __init__(self, d_model: int, max_ticks: int, cfg: SchedulerConfig):
        super().__init__()
        self.cfg = cfg
        self.d_model = d_model
        self.max_ticks = max_ticks
        self.state_norm = RMSNorm(d_model)
        self.delta_norm = RMSNorm(d_model)
        self.continuous_depth = bool(cfg.continuous_depth)
        self.decoupled_op_clocks = bool(cfg.decoupled_op_clocks)
        if self.continuous_depth:
            self.tick_embed = None
            self.depth_fourier = FourierDepthFeatures(num_freqs=12)
            self.depth_proj = nn.Sequential(
                nn.Linear(self.depth_fourier.out_dim, cfg.tick_embed_dim, bias=True),
                nn.SiLU(),
                nn.Linear(cfg.tick_embed_dim, cfg.tick_embed_dim, bias=True),
            )
        else:
            self.tick_embed = nn.Embedding(max_ticks, cfg.tick_embed_dim)
            self.depth_fourier = None
            self.depth_proj = None
        in_dim = (
            2 * d_model
            + cfg.tick_embed_dim
            + 8
            + (2 if cfg.price_conditioned else 0)
            + (1 if cfg.use_residual_norm else 0)
        )
        self.net = nn.Sequential(
            nn.Linear(in_dim, cfg.hidden_dim, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, len(INSTRUCTIONS), bias=True),
        )
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[COMMIT] = cfg.halt_bias

        self.halt_head: nn.Sequential | None = None
        if cfg.state_only_halt:
            halt_in_dim = (
                2 * d_model
                + (2 if cfg.price_conditioned else 0)
                + (1 if cfg.use_residual_norm else 0)
            )
            halt_hid = max(cfg.hidden_dim // 2, 32)
            self.halt_head = nn.Sequential(
                nn.Linear(halt_in_dim, halt_hid, bias=False),
                nn.SiLU(),
                nn.Linear(halt_hid, 1, bias=True),
            )
            nn.init.normal_(self.halt_head[-1].weight, mean=0.0, std=0.01)
            with torch.no_grad():
                self.halt_head[-1].bias.fill_(cfg.halt_bias)

        # Preallocated device-resident buffers (zero per-tick H2D copies!)
        budgets = torch.tensor(
            [(max_ticks - t) / float(max_ticks) for t in range(max_ticks)],
            dtype=torch.float32,
        )
        self.register_buffer("budgets", budgets, persistent=False)
        commit_suppress = torch.tensor([0.0, 0.0, 0.0, -1e9], dtype=torch.float32)
        self.register_buffer("commit_suppress", commit_suppress, persistent=False)
        global_suppress = torch.tensor([0.0, -1e9, 0.0, 0.0], dtype=torch.float32)
        self.register_buffer("global_suppress", global_suppress, persistent=False)
        default_price = float(cfg.compute_cost_coef)
        scaled_default = default_price * 100.0
        default_price_feats = torch.tensor(
            [[[math.log1p(scaled_default), scaled_default]]],
            dtype=torch.float32,
        )
        self.register_buffer("default_price_feats", default_price_feats, persistent=False)
        self.register_buffer("balance_bias", torch.zeros(len(INSTRUCTIONS)), persistent=False)
        self._balance_step = 0

    def _price_features(
        self,
        compute_price: float | torch.Tensor | None,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        if compute_price is None:
            return self.default_price_feats.expand(batch_size, seq_len, 2)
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
            return torch.cat((torch.log1p(scaled), scaled), dim=-1)
        scaled = float(compute_price) * 100.0
        f0 = self.default_price_feats.new_full((1, 1, 1), math.log1p(scaled))
        f1 = self.default_price_feats.new_full((1, 1, 1), scaled)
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
        depth_s: float | torch.Tensor | None = None,
        op_depths: torch.Tensor | None = None,
        allow_global: bool = True,
    ) -> SchedulerDecision:
        B, T, _ = h.shape
        device = h.device
        tick_idx = min(tick, self.max_ticks - 1)
        with torch.autocast(device_type=device.type, enabled=False):
            h_f = self.state_norm(h.float())
            diff_f = self.delta_norm((h - h0).float())
            if self.continuous_depth and self.depth_proj is not None and self.depth_fourier is not None:
                if depth_s is None:
                    denom = float(active_max_ticks if active_max_ticks is not None else self.max_ticks)
                    s_tensor = self.budgets.new_tensor((tick + 1) / max(denom, 1.0))
                elif isinstance(depth_s, torch.Tensor):
                    s_tensor = depth_s.to(device=device, dtype=torch.float32)
                else:
                    s_tensor = self.budgets.new_tensor(float(depth_s))
                dp_dtype = self.depth_proj[0].weight.dtype
                tick_emb = self.depth_proj(self.depth_fourier(s_tensor).to(dp_dtype)).view(1, 1, -1).expand(B, T, -1).float()
                budget = (1.0 - s_tensor).clamp(min=0.0).view(1, 1, 1).expand(B, T, 1)
            else:
                tick_emb = self.tick_embed.weight[tick_idx].view(1, 1, -1).expand(B, T, -1).float()  # type: ignore[union-attr]
                if active_max_ticks is None or active_max_ticks == self.max_ticks:
                    budget = self.budgets[tick_idx].view(1, 1, 1).expand(B, T, 1)
                else:
                    budget_val = max(active_max_ticks - tick, 1) / float(active_max_ticks)
                    budget = self.budgets.new_full((1, 1, 1), budget_val).expand(B, T, 1)

            if self.decoupled_op_clocks and op_depths is not None:
                counts_norm = op_depths.float()
            else:
                denom_cnt = float(active_max_ticks if (self.continuous_depth and active_max_ticks is not None) else max(self.max_ticks, 1))
                counts_norm = exec_counts.float() * (1.0 / max(denom_cnt, 1.0))

            pieces = [h_f, diff_f, tick_emb, counts_norm, prev_op.float(), budget]
            p_feat: torch.Tensor | None = None
            if self.cfg.price_conditioned:
                p_feat = self._price_features(compute_price, B, T, device)
                pieces.append(p_feat)
            r_feat: torch.Tensor | None = None
            if self.cfg.use_residual_norm:
                r_feat = (
                    residual_ratio.float()
                    if residual_ratio is not None
                    else torch.zeros((B, T, 1), device=device, dtype=torch.float32)
                )
                pieces.append(r_feat)
            feats = torch.cat(pieces, dim=-1)
            net_dtype = self.net[0].weight.dtype

            logits = self.net(feats.to(net_dtype)).float()
            if self.halt_head is not None:
                # Clock-blind fixed-point halting: COMMIT reads ONLY state + convergence + price
                # (zero tick_embed, zero exec_counts, zero budget) so halting generalizes to OOD horizons.
                halt_pieces = [h_f, diff_f]
                if p_feat is not None:
                    halt_pieces.append(p_feat)
                if r_feat is not None:
                    halt_pieces.append(r_feat)
                hh_dtype = self.halt_head[0].weight.dtype
                halt_logit = self.halt_head(torch.cat(halt_pieces, dim=-1).to(hh_dtype)).float()
                logits = torch.cat((logits[..., :3], halt_logit), dim=-1)
            if tick < self.cfg.min_ticks:
                logits = logits + self.commit_suppress
            if tick < self.cfg.min_global_tick or not allow_global:
                logits = logits + self.global_suppress

            probs = F.softmax(logits * (1.0 / self.cfg.temperature), dim=-1)

            sel = logits
            if self.training and self.cfg.gumbel_noise_std > 0.0 and noise_scale > 0.0:
                u = torch.rand_like(sel).clamp_(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u))
                sel = sel + gumbel * (self.cfg.gumbel_noise_std * noise_scale)
            if self.training and use_balance_bias and self.cfg.balance_bias_rate > 0.0:
                sel = sel + self.balance_bias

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
        rate = self.cfg.balance_bias_rate
        if rate <= 0.0:
            return
        exec_counts = op_counts[:3].float()
        total = exec_counts.sum()
        if total <= 0:
            return
        shares = exec_counts / total
        decay = self.cfg.balance_bias_decay ** self._balance_step
        step = torch.zeros(len(INSTRUCTIONS), device=self.balance_bias.device)
        floor = self.cfg.min_op_share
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
