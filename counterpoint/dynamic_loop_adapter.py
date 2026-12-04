"""Counterpoint Dynamic Loop Adapter: Non-Destructive Zero-Init Loop + Per-Token COMMIT Gate.

Fuses:
  1. Jason Titus's non-destructive loop scaffold (WorkspaceEntry + per-pass conditioning +
     RMS-matched LoopCD-Hidden + bit-exact T=1 stock identity + detached prelude/pass-0 stem).
  2. Counterpoint's per-token LoopCommitScheduler (fp32 master weights, Straight-Through
     counterfactual credit, elastic compute_price dial, and FP-Cos contraction signal) —
     directly solving the open "when to spend an extra recurrent pass per token" problem!

Works with ANY frozen HuggingFace-style decoder layer stack (prelude, core, coda) without
mutating a single frozen base weight.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DynamicLoopAdapterConfig:
    d_model: int
    max_passes: int = 3
    entry_rank: int = 64
    scheduler_hidden: int = 256
    halt_bias_init: float = -2.0
    price_head_init: float = 0.5
    rms_eps: float = 1e-6


class ZeroInitWorkspaceEntry(nn.Module):
    """Exact fp32-internal zero-init gated workspace entry (`x_0^(p) == anchor` bit-for-bit at step 0)."""

    def __init__(self, d_model: int, max_extra_passes: int = 3, rank: int = 64, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.max_extra = max(1, int(max_extra_passes))
        self.eps = float(eps)

        self.norm_s = nn.RMSNorm(d_model, eps=eps)
        self.norm_a = nn.RMSNorm(d_model, eps=eps)
        self.entry_a = nn.Parameter(torch.randn(rank, 2 * d_model, dtype=torch.float32) * ((2 * d_model) ** -0.5))
        self.entry_b = nn.Parameter(torch.randn(d_model, rank, dtype=torch.float32) * 1e-4)

        # Zero-init gates -> exact bit-for-bit anchor passthrough at step 0, full-rank dL/dgs != 0!
        self.g_state_base = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        self.g_mix_base = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        self.g_state_pass = nn.Parameter(torch.zeros(self.max_extra, d_model, dtype=torch.float32))
        self.g_mix_pass = nn.Parameter(torch.zeros(self.max_extra, d_model, dtype=torch.float32))

    def gate_parameters(self) -> list[nn.Parameter]:
        return [self.g_state_base, self.g_mix_base, self.g_state_pass, self.g_mix_pass]

    def forward(self, anchor: torch.Tensor, prev_state: torch.Tensor, extra_pass_idx: int) -> torch.Tensor:
        pi = max(0, min(self.max_extra - 1, int(extra_pass_idx)))
        gs = self.g_state_base + self.g_state_pass[pi]
        gm = self.g_mix_base + self.g_mix_pass[pi]

        a_f = anchor.float()
        s_f = prev_state.float()
        s_tilde = self.norm_s(s_f)
        a_tilde = self.norm_a(a_f)

        rms_a = a_f.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(self.eps)
        rms_s = s_tilde.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(self.eps)
        s_hat = s_tilde * (rms_a / rms_s)

        cat = torch.cat([s_tilde, a_tilde], dim=-1)  # [B, S, 2*D]
        delta_mix = (cat @ self.entry_a.T) @ self.entry_b.T
        out = a_f + torch.tanh(gs) * (s_hat - a_f) + gm * delta_mix
        return out.to(anchor.dtype)


class LoopCommitScheduler(nn.Module):
    """Counterpoint per-token COMMIT vs LOOP scheduler with elastic compute_price dial (fp32 master)."""

    def __init__(self, cfg: DynamicLoopAdapterConfig) -> None:
        super().__init__()
        d = cfg.d_model
        h = cfg.scheduler_hidden
        self.max_extra = max(1, cfg.max_passes - 1)
        self.eps = cfg.rms_eps

        self.state_norm = nn.RMSNorm(d, eps=cfg.rms_eps)
        self.delta_norm = nn.RMSNorm(d, eps=cfg.rms_eps)
        self.pass_embed = nn.Embedding(self.max_extra, 32)
        # Features: [state_norm(s), delta_norm(s - anchor), step_ratio(1), cos_prev(1), pass_emb(32), budget(1), price(2)]
        in_dim = 2 * d + 37
        self.net = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.SiLU(),
            nn.Linear(h, h),
            nn.SiLU(),
            nn.Linear(h, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

        self.pass_halt_bias = nn.Parameter(torch.full((self.max_extra,), float(cfg.halt_bias_init), dtype=torch.float32))
        self.price_head = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.price_head.weight.copy_(torch.tensor([[float(cfg.price_head_init), 0.0]], dtype=torch.float32))

    def forward(
        self,
        state: torch.Tensor,
        anchor: torch.Tensor,
        prev_state: torch.Tensor | None,
        *,
        extra_pass_idx: int,
        max_passes: int,
        compute_price: float | torch.Tensor = 0.0,
        noise_scale: float = 0.0,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(p_commit [B, S, 1], hard_commit [B, S, 1] bool)` in fp32."""
        B, S, _ = state.shape
        device = state.device
        pi = max(0, min(self.max_extra - 1, int(extra_pass_idx)))

        sf = state.float()
        af = anchor.float()
        sn = self.state_norm(sf)
        dn = self.delta_norm(sf - af)

        if prev_state is not None:
            sf_d = sf.detach()
            pf_d = pf = prev_state.detach().float()
            d_rms = (sf_d - pf_d).square().mean(dim=-1, keepdim=True).add(1e-8).sqrt()
            s_rms = sf_d.square().mean(dim=-1, keepdim=True).add(1e-8).sqrt()
            step_ratio = torch.log((d_rms + 1e-4) / (s_rms + 1e-4))
            cos_prev = F.cosine_similarity(sf_d, pf_d, dim=-1, eps=1e-6).unsqueeze(-1)
        else:
            step_ratio = torch.zeros((B, S, 1), device=device, dtype=torch.float32)
            cos_prev = torch.zeros((B, S, 1), device=device, dtype=torch.float32)

        pe = self.pass_embed.weight[pi].view(1, 1, -1).expand(B, S, -1)
        budget = torch.full((B, S, 1), float(max_passes - 1 - pi) / float(max(max_passes, 1)), device=device, dtype=torch.float32)

        if isinstance(compute_price, torch.Tensor):
            p_val = compute_price.to(device=device, dtype=torch.float32).reshape(1, 1, 1).expand(B, S, 1)
        else:
            p_val = torch.full((B, S, 1), float(compute_price), device=device, dtype=torch.float32)
        price_feats = torch.cat([torch.log1p(100.0 * p_val), 100.0 * p_val], dim=-1)

        feats = torch.cat([sn, dn, step_ratio, cos_prev, pe, budget, price_feats], dim=-1)
        logit = self.net(feats) + self.pass_halt_bias[pi] + self.price_head(price_feats)
        p_commit = torch.sigmoid(logit / float(max(temperature, 1e-3)))

        if self.training and noise_scale > 0.0:
            u = torch.rand_like(logit).clamp(1e-5, 1.0 - 1e-5)
            gumbel_logistic = torch.log(u) - torch.log1p(-u)
            hard_commit = (logit + float(noise_scale) * gumbel_logistic) > 0.0
        else:
            hard_commit = logit > 0.0
        return p_commit, hard_commit


class DynamicLoopAdapter(nn.Module):
    """Wraps any frozen (prelude_fn, core_fn, coda_fn) with non-destructive dynamic per-token looping."""

    def __init__(self, cfg: DynamicLoopAdapterConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.workspace = ZeroInitWorkspaceEntry(
            cfg.d_model, max_extra_passes=max(1, cfg.max_passes - 1), rank=cfg.entry_rank, eps=cfg.rms_eps
        )
        # Zero-init nonlinear per-pass core adapter (exact 0 at step 0; non-zero gradient via SiLU(x @ A^T)!)
        self.core_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.core_a = nn.Parameter(torch.randn(cfg.entry_rank, cfg.d_model, dtype=torch.float32) * (cfg.d_model ** -0.5))
        self.core_b = nn.Parameter(torch.zeros(cfg.d_model, cfg.entry_rank, dtype=torch.float32))
        self.scheduler = LoopCommitScheduler(cfg)

    def param_groups(self, base_lr: float = 1e-4, gate_lr_mult: float = 20.0, sched_lr_mult: float = 5.0) -> list[dict]:
        """Jason's 20x zero-init gate LR + Counterpoint fp32 scheduler LR grouping."""
        gate_ids = {id(p) for p in self.workspace.gate_parameters()}
        sched_ids = {id(p) for p in self.scheduler.parameters()}
        gates, sched, rest = [], [], []
        for p in self.parameters():
            if id(p) in gate_ids:
                gates.append(p)
            elif id(p) in sched_ids:
                sched.append(p)
            else:
                rest.append(p)
        return [
            {"params": gates, "lr": base_lr * gate_lr_mult, "weight_decay": 0.0},
            {"params": sched, "lr": base_lr * sched_lr_mult, "weight_decay": 0.0},
            {"params": rest, "lr": base_lr, "weight_decay": 0.01},
        ]

    @staticmethod
    def apply_loopcd_rms(final_state: torch.Tensor, ref_state: torch.Tensor, omega: float, eps: float = 1e-6) -> torch.Tensor:
        """Jason Titus RMS-matched LoopCD-Hidden."""
        if omega == 0.0:
            return final_state
        ff, rf = final_state.float(), ref_state.float()
        push = ff + float(omega) * (ff - rf)
        rms_f = ff.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(eps)
        rms_p = push.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(eps)
        return (push * (rms_f / rms_p)).to(final_state.dtype)

    def forward_from_stem(
        self,
        anchor: torch.Tensor,
        s0: torch.Tensor,
        core_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        max_passes: int | None = None,
        compute_price: float | torch.Tensor = 0.0,
        noise_scale: float = 0.0,
        force_passes: int | None = None,
        loopcd_omega: float = 0.0,
        shuffle_exits: bool = False,
    ) -> dict[str, Any]:
        """Run dynamic per-token passes `1..T-1` from detached `(anchor, s0)` stem.

        Guarantees `max_passes == 1` returns `s0` bit-for-bit identically!
        """
        T = int(self.cfg.max_passes if max_passes is None else max_passes)
        B, S, D = s0.shape
        if T <= 1:
            return {
                "state": s0,
                "expected_extra_passes": s0.new_zeros((), dtype=torch.float32),
                "mean_passes": 1.0,
                "token_passes": torch.ones((B, S), device=s0.device, dtype=torch.float32),
            }

        h = s0
        prev_h: torch.Tensor | None = None
        last_ref = s0
        alive = torch.ones((B, S, 1), device=s0.device, dtype=torch.bool)
        survival = torch.ones((B, S, 1), device=s0.device, dtype=torch.float32)
        expected_extra = torch.zeros((B, S, 1), device=s0.device, dtype=torch.float32)
        token_passes = torch.ones((B, S), device=s0.device, dtype=torch.float32)

        for p in range(1, T):
            if force_passes is not None:
                hard_commit = torch.full((B, S, 1), p >= force_passes, device=s0.device, dtype=torch.bool)
                p_commit = hard_commit.float()
            else:
                p_commit, hard_commit = self.scheduler(
                    h,
                    anchor,
                    prev_h,
                    extra_pass_idx=p - 1,
                    max_passes=T,
                    compute_price=compute_price,
                    noise_scale=noise_scale,
                )
                if shuffle_exits and S > 1:
                    perm = torch.randperm(S, device=s0.device)
                    hard_commit = hard_commit[:, perm, :]

            loop_now = alive & (~hard_commit)
            p_loop = (1.0 - p_commit) * alive.float()
            expected_extra = expected_extra + survival * (1.0 - p_commit)
            survival = survival * (1.0 - p_commit)

            if not self.training and not bool(loop_now.any()):
                break

            x_in = self.workspace(anchor, h, extra_pass_idx=p - 1)
            s_next_base = core_fn(x_in)
            u_ad = self.core_norm(s_next_base.float())
            delta_lora = (F.silu(u_ad @ self.core_a.T) @ self.core_b.T).to(s_next_base.dtype)
            s_next = s_next_base + delta_lora

            # Hard forward selection + Counterpoint Straight-Through counterfactual credit!
            h_hard = torch.where(loop_now, s_next, h)
            if self.training and force_passes is None:
                st_credit = (p_loop - p_loop.detach()) * (s_next.detach() - h.detach()).float()
                h_next = h_hard + st_credit.to(h_hard.dtype)
            else:
                h_next = h_hard

            last_ref = torch.where(loop_now, h, last_ref)
            prev_h = h
            h = h_next
            token_passes = token_passes + loop_now.squeeze(-1).float()
            alive = loop_now

        if loopcd_omega != 0.0:
            # Apply LoopCD-Hidden ONLY to tokens that executed >= 2 passes (tokens at pass 1 stay bit-exact!)
            looped_mask = (token_passes > 1.0).unsqueeze(-1)
            h_cd = self.apply_loopcd_rms(h, last_ref, loopcd_omega, eps=self.cfg.rms_eps)
            h = torch.where(looped_mask, h_cd, h)

        return {
            "state": h,
            "expected_extra_passes": expected_extra.mean(),
            "mean_passes": float(token_passes.mean().item()),
            "token_passes": token_passes,
        }
