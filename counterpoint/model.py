"""CounterpointLM (v4): Multi-Core Neural Virtual Machine with learned causal scheduling.

Core mechanics:
- Shared operator hardware per VM core (`num_cores` = 1 or 2+):
  - `LOCAL`: Gated DeltaNet (signed Householder `beta in (0, 2)`, Triton WY + C++20 AVX-512)
  - `GLOBAL`: MQA/GQA + RoPE + QK-Norm + Output Gate + Hymba learnable sink tokens + Persistent K-Bank KV
  - `REFINE`: SwiGLU with physically sparse packed eval dispatch
- Per-tick TickRMSNorm + LayerScale + head gates + optional TickProgramModulator
  (`tick_lora_rank`, `program_conditioned_lora`) + optional `h0` input recall (`h0_recall_init`).
- Variance-preserving fan-in output init guarantees Var(Delta_L) == Var(Delta_G) == Var(Delta_R)
  at initialization so the scheduler learns genuine content/context routing.
- Every active token executes EXACTLY ONE instruction per tick: LOCAL, GLOBAL, REFINE, or COMMIT.
- COMMIT permanently halts that token, freezing its hidden state for all remaining ticks.
- Training uses exact hard forward + Straight-Through Counterfactual Credit (ST-GS),
  giving ALL 4 instructions (including unchosen ops and COMMIT) direct first-order
  directional-derivative gradients from the final next-token task loss.
- Supports price-conditioned elastic COMMIT (`compute_price`), fixed-point residual convergence
  sensing (`use_residual_norm`), and test-time clock extrapolation (`active_max_ticks`).
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint as _grad_ckpt

from counterpoint.config import CounterpointConfig
from counterpoint.nn import (
    ContinuousDepthRMSNorm,
    ContinuousDepthScale,
    RMSNorm,
    TickProgramModulator,
    TickRMSNorm,
    TokenEmbeddingHead,
)
from counterpoint.operators import (
    GatedDeltaNetOp,
    GlobalAttentionOp,
    MLAGlobalAttentionOp,
    MLATickCache,
    RefineOp,
)
from counterpoint.operators.global_attn import GlobalTickCache
from counterpoint.operators.local import LocalTickCache
from counterpoint.operators.local_v5 import EnhancedGatedDeltaNetOp
from counterpoint.scheduler import (
    COMMIT,
    GLOBAL,
    INSTRUCTIONS,
    LOCAL,
    REFINE,
    CausalInstructionScheduler,
)
from counterpoint.taps import TAPSController, TAPSState


class _ScaleGrad(torch.autograd.Function):
    """Identity in forward; multiplies the adjoint gradient by `scale` in backward."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad_output * ctx.scale, None


def _detach_cache_in_place(cache: CounterpointCache) -> None:
    """Detach all tensor buffers inside a `CounterpointCache` at an implicit-adjoint boundary."""
    for i, lc in enumerate(cache.local_ticks):
        if lc is not None:
            cache.local_ticks[i] = LocalTickCache(
                conv_buf=lc.conv_buf.detach(),
                state=lc.state.detach(),
                state_traj=lc.state_traj.detach() if lc.state_traj is not None else None,
                conv_hist=lc.conv_hist.detach() if lc.conv_hist is not None else None,
            )
    for i, gc in enumerate(cache.global_ticks):
        if gc is not None:
            if isinstance(gc, MLATickCache):
                cache.global_ticks[i] = MLATickCache(latent_buf=gc.latent_buf.detach(), length=gc.length)
            else:
                cache.global_ticks[i] = GlobalTickCache(
                    k_buf=gc.k_buf.detach(), v_buf=gc.v_buf.detach(), length=gc.length
                )
    for i, gc in enumerate(cache.global_banks):
        if gc is not None:
            if isinstance(gc, MLATickCache):
                cache.global_banks[i] = MLATickCache(latent_buf=gc.latent_buf.detach(), length=gc.length)
            else:
                cache.global_banks[i] = GlobalTickCache(
                    k_buf=gc.k_buf.detach(), v_buf=gc.v_buf.detach(), length=gc.length
                )


@dataclass
class CounterpointCache:
    """Exact incremental autoregressive decode cache for CounterpointLM."""
    local_ticks: list[LocalTickCache | None] = field(default_factory=list)
    global_ticks: list[GlobalTickCache | MLATickCache | None] = field(default_factory=list)
    global_banks: list[GlobalTickCache | MLATickCache | None] = field(default_factory=list)

    @classmethod
    def empty(cls, num_ticks: int, num_kv_banks: int = 0) -> "CounterpointCache":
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


class CounterpointLM(nn.Module):
    def __init__(self, cfg: CounterpointConfig):
        super().__init__()
        self.cfg = cfg
        self.max_ticks = cfg.max_ticks
        self.num_cores = cfg.num_cores
        self._ticks_per_core = max(cfg.max_ticks // cfg.num_cores, 1)
        self.kv_write_ticks = tuple(cfg.operators.kv_write_ticks)
        self._kv_write_map = {t: i for i, t in enumerate(self.kv_write_ticks)}
        self.continuous_depth = bool(cfg.continuous_depth)
        self.ode_step_scaling = bool(cfg.ode_step_scaling)
        self.molo_h0_reinject = bool(cfg.molo_h0_reinject)
        self.decoupled_op_clocks = bool(cfg.decoupled_op_clocks)
        self.kv_write_depths = tuple((float(t) + 0.5) / float(max(cfg.max_ticks, 1)) for t in self.kv_write_ticks)
        d = cfg.d_model

        self.embed = TokenEmbeddingHead(
            cfg.vocab_size,
            d,
            tie_embeddings=cfg.tie_embeddings,
            embed_rank=cfg.embed_rank,
            init_std=cfg.init_std,
        )
        # Per-tick or continuous-depth pre-norm clock registers (< 0.1% params)
        if self.continuous_depth:
            self.local_norm = ContinuousDepthRMSNorm(d, cfg.operators.rms_eps, dual_clock=self.decoupled_op_clocks)
            self.global_norm = ContinuousDepthRMSNorm(d, cfg.operators.rms_eps, dual_clock=self.decoupled_op_clocks)
            self.refine_norm = ContinuousDepthRMSNorm(d, cfg.operators.rms_eps, dual_clock=self.decoupled_op_clocks)
        else:
            self.local_norm = TickRMSNorm(cfg.max_ticks, d, cfg.operators.rms_eps)
            self.global_norm = TickRMSNorm(cfg.max_ticks, d, cfg.operators.rms_eps)
            self.refine_norm = TickRMSNorm(cfg.max_ticks, d, cfg.operators.rms_eps)

        # Optional h0 input recall (NeurIPS 2026 looped-stability anchoring) or MoLo Eq. 6 Norm(h)+h0
        self.use_h0_recall = cfg.h0_recall_init > 0.0
        if self.use_h0_recall or self.molo_h0_reinject:
            self.h0_norm = RMSNorm(d, cfg.operators.rms_eps)
            if self.use_h0_recall:
                self.h0_recall = nn.Parameter(torch.full((cfg.max_ticks,), cfg.h0_recall_init))
            else:
                self.register_parameter("h0_recall", None)
            if self.molo_h0_reinject:
                self.molo_in_norm = RMSNorm(d, cfg.operators.rms_eps)
                self.molo_reinject_gate = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
            else:
                self.molo_in_norm = None
                self.register_parameter("molo_reinject_gate", None)
        else:
            self.h0_norm = None
            self.molo_in_norm = None
            self.register_parameter("h0_recall", None)
            self.register_parameter("molo_reinject_gate", None)

        # Optional lightweight per-tick (+ optional prev_op-conditioned) low-rank modulator
        self.tick_lora_rank = cfg.tick_lora_rank
        self.tick_modulator = (
            TickProgramModulator(
                cfg.max_ticks,
                d,
                cfg.tick_lora_rank,
                program_conditioned=cfg.program_conditioned_lora,
            )
            if cfg.tick_lora_rank > 0
            else None
        )

        # Shared VM operator hardware per core
        local_cls = EnhancedGatedDeltaNetOp if cfg.operators.enhanced_local else GatedDeltaNetOp
        self.local_ops = nn.ModuleList(
            [local_cls(d, cfg.operators, cfg.max_ticks) for _ in range(cfg.num_cores)]
        )
        self.global_ops = nn.ModuleList(
            [
                MLAGlobalAttentionOp(
                    d,
                    cfg.operators,
                    cfg.max_seq_len,
                    cfg.max_ticks,
                    kv_latent_dim=cfg.operators.mla_kv_latent_dim,
                    rope_head_dim=cfg.operators.mla_rope_head_dim,
                )
                if cfg.operators.use_mla
                else GlobalAttentionOp(d, cfg.operators, cfg.max_seq_len, cfg.max_ticks)
                for _ in range(cfg.num_cores)
            ]
        )
        self.refine_ops = nn.ModuleList(
            [RefineOp(d, cfg.operators) for _ in range(cfg.num_cores)]
        )
        self.taps = TAPSController() if cfg.use_taps else None
        self.gradient_checkpointing: bool = False

        # Per-tick or continuous-depth residual LayerScale gates (equal initial scale across all 3 operators)
        init_scale = float((2.0 * cfg.max_ticks) ** -0.5)
        if self.continuous_depth:
            self.depth_scale = ContinuousDepthScale(3, d, init_scale)
            self.register_parameter("tick_scale", None)
        else:
            self.depth_scale = None
            self.tick_scale = nn.Parameter(torch.full((cfg.max_ticks, 3, d), init_scale))

        # Causal VM control unit
        sched_cfg = cfg.scheduler
        if (self.continuous_depth and not sched_cfg.continuous_depth) or (
            self.decoupled_op_clocks and not sched_cfg.decoupled_op_clocks
        ):
            sched_cfg = replace(
                sched_cfg,
                continuous_depth=bool(self.continuous_depth or sched_cfg.continuous_depth),
                decoupled_op_clocks=bool(self.decoupled_op_clocks or sched_cfg.decoupled_op_clocks),
            )
        self.scheduler = CausalInstructionScheduler(d, cfg.max_ticks, sched_cfg)
        self.final_norm = RMSNorm(d, cfg.operators.rms_eps)
        scfg = cfg.scheduler
        self.register_buffer(
            "cost_weights",
            torch.tensor([scfg.local_cost, scfg.global_cost, scfg.refine_cost, 0.0], dtype=torch.float32),
            persistent=False,
        )

        self._init_weights()

    @property
    def local_op(self) -> GatedDeltaNetOp:
        return self.local_ops[0]  # type: ignore[return-value]

    @property
    def global_op(self) -> GlobalAttentionOp | MLAGlobalAttentionOp:
        return self.global_ops[0]  # type: ignore[return-value]

    @property
    def refine_op(self) -> RefineOp:
        return self.refine_ops[0]  # type: ignore[return-value]

    def core_of_tick(self, tick: int) -> int:
        if self.num_cores == 1:
            return 0
        return min(tick // self._ticks_per_core, self.num_cores - 1)

    def core_of_depth(self, depth_mid: float) -> int:
        if self.num_cores == 1:
            return 0
        return min(max(int(depth_mid * self.num_cores), 0), self.num_cores - 1)

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if name in (
                    "scheduler.net.4",
                    "scheduler.halt_head.2",
                    "local_norm.net.2",
                    "global_norm.net.2",
                    "refine_norm.net.2",
                    "depth_scale.net.2",
                ):
                    continue
                if name.endswith((".out_proj", ".down_proj")):
                    in_f = module.weight.shape[1]
                    nn.init.normal_(module.weight, mean=0.0, std=(in_f ** -0.5))
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None and not name.endswith(("qkvab_proj", "qkvab_step_proj", "k_scale_proj", "v_gate_proj")):
                    nn.init.zeros_(module.bias)
        for op in self.local_ops:
            op.reset_gate_biases()

    def kv_bank_for_tick(self, tick: int) -> int | None:
        bank = None
        for idx, wt in enumerate(self.kv_write_ticks):
            if tick >= wt:
                bank = idx
        return bank

    def _build_depth_grid(
        self,
        num_ticks: int,
        device: torch.device,
        depth_grid: list[float] | tuple[float, ...] | torch.Tensor | None = None,
    ) -> tuple[list[float], list[float]]:
        """Return (s_vals, ds_vals) of length K where s_vals[-1] == 1.0 and sum(ds_vals) == s_vals[-1]."""
        if depth_grid is not None:
            if isinstance(depth_grid, torch.Tensor):
                s_list = [float(x) for x in depth_grid.detach().cpu().tolist()]
            else:
                s_list = [float(x) for x in depth_grid]
            ds_list = [s_list[0]] + [max(s_list[i] - s_list[i - 1], 1e-4) for i in range(1, len(s_list))]
            return s_list, ds_list

        if self.training and self.cfg.random_depth_grid:
            k_min = self.cfg.depth_grid_k_min if self.cfg.depth_grid_k_min > 0 else (
                self.cfg.max_train_ticks_min if self.cfg.max_train_ticks_min > 0 else num_ticks
            )
            k_max = self.cfg.depth_grid_k_max if self.cfg.depth_grid_k_max > 0 else num_ticks
            k_min = max(1, min(k_min, k_max))
            k = int(torch.randint(k_min, k_max + 1, (1,)).item())
            # 25% exact uniform grid so uniform eval is always strictly in-distribution
            if k == 1 or float(torch.rand(()).item()) < 0.25:
                ds_list = [1.0 / float(k)] * k
            else:
                alpha = float(max(self.cfg.depth_grid_alpha, 0.5))
                raw = torch.distributions.Gamma(alpha, 1.0).sample((k,))
                ds = (raw / raw.sum().clamp_min(1e-6)).tolist()
                ds_list = [max(float(d), 1e-3) for d in ds]
                tot = sum(ds_list)
                ds_list = [d / tot for d in ds_list]
            s_list = []
            acc = 0.0
            for d in ds_list:
                acc += d
                s_list.append(acc)
            s_list[-1] = 1.0
            return s_list, ds_list

        ds = 1.0 / float(num_ticks)
        s_list = [(t + 1) * ds for t in range(num_ticks)]
        s_list[-1] = 1.0
        return s_list, [ds] * num_ticks

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        cache: CounterpointCache | None = None,
        use_cache: bool = False,
        noise_scale: float = 1.0,
        use_balance_bias: bool = True,
        compute_price: float | torch.Tensor | None = None,
        active_max_ticks: int | None = None,
        return_trace: bool = False,
        global_active_ticks: set[int] | None = None,
        local_active_ticks: set[int] | None = None,
        force_program: torch.Tensor | None = None,
        fp_cos_halt_thresh: float | None = None,
        deep_supervision_ticks: tuple[int, ...] | None = None,
        detach_every: int = 0,
        depth_grid: list[float] | tuple[float, ...] | torch.Tensor | None = None,
        token_max_ticks: torch.Tensor | None = None,
        return_tick_logits: tuple[int, ...] | None = None,
        return_tick_states: tuple[int, ...] | None = None,
        record_local_traj: bool = False,
        loopcd_omega: float = 0.0,
        loopcd_early_tick: int | None = None,
        loopcd_mode: str = "hidden_postnorm",
        return_final_hidden: bool = False,
        h0_spring_k: float | None = None,
        implicit_adjoint_tail_ticks: int | None = None,
    ) -> dict[str, Any]:
        """Forward pass of CounterpointLM."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [B, T]")
        spring_k = float(self.cfg.h0_spring_k if h0_spring_k is None else h0_spring_k)
        if spring_k < 0.0:
            raise ValueError("h0_spring_k must be non-negative")
        tail_m = int(
            self.cfg.implicit_adjoint_tail_ticks
            if implicit_adjoint_tail_ticks is None
            else implicit_adjoint_tail_ticks
        )
        if tail_m < 0:
            raise ValueError("implicit_adjoint_tail_ticks must be non-negative")
        B, T = input_ids.shape
        device = input_ids.device
        num_ticks = self.max_ticks if active_max_ticks is None else int(active_max_ticks)
        if num_ticks < 1:
            raise ValueError("active_max_ticks must be >= 1")

        use_cont = self.continuous_depth or self.ode_step_scaling or self.cfg.random_depth_grid or self.cfg.lift_ce_coef > 0.0
        if use_cont:
            s_vals, ds_vals = self._build_depth_grid(num_ticks, device, depth_grid=depth_grid)
            num_ticks = len(s_vals)
        else:
            s_vals = [(t + 1) / float(num_ticks) for t in range(num_ticks)]
            ds_vals = [1.0 / float(num_ticks)] * num_ticks

        use_implicit_adjoint = (
            tail_m > 0
            and self.training
            and torch.is_grad_enabled()
            and num_ticks > tail_m
        )
        prefix_ticks = (num_ticks - tail_m) if use_implicit_adjoint else 0
        dh_prev: torch.Tensor | None = None
        dh_last: torch.Tensor | None = None

        h0 = self.embed.embed_tokens(input_ids)
        h0_anchor = self.h0_norm(h0) if ((self.use_h0_recall or self.molo_h0_reinject) and self.h0_norm is not None) else None
        h = h0
        alive = torch.ones((B, T), dtype=torch.bool, device=device)
        exec_counts = torch.zeros((B, T, 3), dtype=torch.float32, device=device)
        op_depths = torch.zeros((B, T, 3), dtype=torch.float32, device=device) if self.decoupled_op_clocks else None
        prev_op = torch.zeros((B, T, 4), dtype=torch.float32, device=device)
        residual_ratio = (
            torch.zeros((B, T, 1), dtype=torch.float32, device=device)
            if self.cfg.scheduler.use_residual_norm
            else None
        )
        taps_state: TAPSState | None = None
        halt_step = torch.full((B, T), num_ticks, dtype=torch.long, device=device)
        survival = torch.ones((B, T), dtype=torch.float32, device=device)

        scfg = self.cfg.scheduler
        cost_weights = self.cost_weights
        expected_compute = torch.zeros((B, T), dtype=torch.float32, device=device)
        entropies: list[torch.Tensor] = []
        op_totals = torch.zeros(len(INSTRUCTIONS), device=device, dtype=torch.long)
        prob_op_sum = torch.zeros(3, device=device, dtype=torch.float32)
        prob_alive_sum = torch.zeros((), device=device, dtype=torch.float32)
        ds_tick_set = set(int(t) for t in deep_supervision_ticks) if deep_supervision_ticks else set()
        ds_losses: list[tuple[float, torch.Tensor]] = []
        capture_ticks = set(int(t) for t in return_tick_logits) if return_tick_logits else set()
        captured_logits: dict[int, torch.Tensor] = {}
        capture_state_ticks = set(int(t) for t in return_tick_states) if return_tick_states else set()
        captured_states: dict[int, torch.Tensor] = {}
        use_loopcd = (float(loopcd_omega) != 0.0) and (num_ticks >= 2)
        lcd_early = (
            max(0, min(num_ticks - 2, int(loopcd_early_tick)))
            if loopcd_early_tick is not None
            else max(0, num_ticks // 2 - 1)
        )
        h_loopcd_early: torch.Tensor | None = None

        # Discrete LiFT-CE Probability-Geodesic Path Supervision (MoLo Eq. 7 for discrete tokens)
        use_lift_ce = (self.cfg.lift_ce_coef > 0.0) and (targets is not None) and self.training and (num_ticks >= 2)
        lift_anchor_probs: torch.Tensor | None = None
        lift_anchor_ce: torch.Tensor | None = None
        lift_path_losses: list[torch.Tensor] = []
        lift_eval_ticks: set[int] = set()
        if use_lift_ce:
            mid_ticks = list(range(1, num_ticks - 1))
            if self.cfg.vocab_size <= 2048 or len(mid_ticks) <= 2:
                lift_eval_ticks = set(mid_ticks)
            else:
                perm = torch.randperm(len(mid_ticks))[:2].tolist()
                lift_eval_ticks = {mid_ticks[i] for i in perm}

        use_kv_banks = len(self.kv_write_ticks) > 0
        next_cache = (
            cache
            if (use_cache and cache is not None)
            else CounterpointCache.empty(num_ticks, num_kv_banks=len(self.kv_write_ticks))
            if use_cache
            else None
        )
        bank_kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.kv_write_ticks)
        bank_written: list[bool] = [False] * len(self.kv_write_ticks)
        bank_past_len = cache.seq_len() if (use_kv_banks and cache is not None) else 0

        sparse_eval = not torch.is_grad_enabled()
        check_empty = sparse_eval and T > 1
        need_entropy = self.training or return_trace
        programs_trace: list[torch.Tensor] = []
        alive_trace: list[torch.Tensor] = []
        probs_trace: list[torch.Tensor] = []
        ticks_executed = 0

        tok_cap = token_max_ticks.to(device=device) if token_max_ticks is not None else None

        prev_grad_enabled = torch.is_grad_enabled()
        try:
          for tick in range(num_ticks):
            if use_implicit_adjoint:
                if tick < prefix_ticks:
                    if torch.is_grad_enabled():
                        torch.set_grad_enabled(False)
                elif tick == prefix_ticks:
                    torch.set_grad_enabled(prev_grad_enabled)
                    h = h.detach()
                    exec_counts = exec_counts.detach()
                    if op_depths is not None:
                        op_depths = op_depths.detach()
                    prev_op = prev_op.detach()
                    if residual_ratio is not None:
                        residual_ratio = residual_ratio.detach()
                    survival = survival.detach()
                    expected_compute = expected_compute.detach()
                    prob_op_sum = prob_op_sum.detach()
                    prob_alive_sum = prob_alive_sum.detach()
                    if taps_state is not None:
                        taps_state = TAPSState(
                            ema_delta=taps_state.ema_delta.detach(),
                            tick=taps_state.tick,
                        )
                    if use_kv_banks:
                        bank_kv = [
                            (kv[0].detach(), kv[1].detach()) if kv is not None else None
                            for kv in bank_kv
                        ]
                    if next_cache is not None:
                        _detach_cache_in_place(next_cache)
            if tok_cap is not None:
                alive = alive & (tick < tok_cap)
            if check_empty and not use_cache and not bool(alive.any()):
                break
            ticks_executed = tick + 1
            tick_idx = min(tick, self.max_ticks - 1)
            s_val = s_vals[tick]
            ds_val = ds_vals[tick]
            s_mid = s_val - 0.5 * ds_val
            s_tensor = h.new_tensor(s_val, dtype=torch.float32) if self.continuous_depth else None
            step_ratio = (ds_val * float(self.max_ticks)) if self.ode_step_scaling else 1.0

            core = self.core_of_depth(s_mid) if self.continuous_depth else self.core_of_tick(tick)
            local_op = self.local_ops[core]
            global_op = self.global_ops[core]
            refine_op = self.refine_ops[core]

            # Determine KV bank write/read eligibility for continuous vs discrete grids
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

            decision = self.scheduler(
                h, h0, exec_counts, prev_op, alive, tick,
                noise_scale=noise_scale,
                use_balance_bias=use_balance_bias,
                compute_entropy=need_entropy,
                compute_price=compute_price,
                active_max_ticks=num_ticks if (active_max_ticks is not None or self.cfg.random_depth_grid) else None,
                residual_ratio=residual_ratio,
                depth_s=s_tensor,
                op_depths=op_depths,
                allow_global=has_kv_ready,
            )

            op = decision.op
            if force_program is not None:
                op = torch.where(alive, force_program[tick].to(device), op.new_full((), COMMIT))
            probs = decision.probs

            commit_now = alive & (op == COMMIT)
            local_mask = alive & (op == LOCAL)
            global_mask = alive & (op == GLOBAL)
            refine_mask = alive & (op == REFINE)

            if self.training:
                expected_compute = expected_compute + survival * (probs * cost_weights).sum(dim=-1) * step_ratio
                survival = survival * (1.0 - probs[..., COMMIT])
                alive_w = alive.float().unsqueeze(-1)
                prob_op_sum = prob_op_sum + (probs[..., :3] * alive_w).sum(dim=(0, 1))
                prob_alive_sum = prob_alive_sum + alive_w.sum()
            if need_entropy:
                entropies.append(decision.entropy)

            if self.training and use_balance_bias and scfg.balance_bias_rate > 0.0:
                op_totals += torch.bincount(op[alive], minlength=len(INSTRUCTIONS))

            # Optional lightweight low-rank clock/program subspace modulator + h0 recall / MoLo Eq. 6 reinject
            h_in = self.tick_modulator.apply_in(h, prev_op, tick) if self.tick_modulator is not None else h
            if self.molo_h0_reinject and tick > 0 and h0_anchor is not None and self.molo_in_norm is not None:
                h_in = self.molo_in_norm(h_in) + self.molo_reinject_gate.to(h_in.dtype) * h0_anchor  # type: ignore[union-attr]
            elif h0_anchor is not None and tick > 0 and self.h0_recall is not None:
                h_in = h_in + self.h0_recall[tick_idx].to(h_in.dtype) * h0_anchor

            if self.continuous_depth and s_tensor is not None:
                if self.decoupled_op_clocks and op_depths is not None:
                    u_local = self.local_norm(h_in, s_tensor, op_depths[..., LOCAL])  # type: ignore[call-arg]
                    u_global = self.global_norm(h_in, s_tensor, op_depths[..., GLOBAL])  # type: ignore[call-arg]
                    u_refine = self.refine_norm(h_in, s_tensor, op_depths[..., REFINE])  # type: ignore[call-arg]
                else:
                    u_local = self.local_norm(h_in, s_tensor)  # type: ignore[call-arg]
                    u_global = self.global_norm(h_in, s_tensor)  # type: ignore[call-arg]
                    u_refine = self.refine_norm(h_in, s_tensor)  # type: ignore[call-arg]
                scales = self.depth_scale(s_tensor).to(h.dtype)  # type: ignore[misc]
                s_local = scales[LOCAL]
                s_global = scales[GLOBAL]
                s_refine = scales[REFINE]
            else:
                u_local = self.local_norm(h_in, tick)
                u_global = self.global_norm(h_in, tick)
                u_refine = self.refine_norm(h_in, tick)
                s_local = self.tick_scale[tick_idx, LOCAL].to(h.dtype)  # type: ignore[index]
                s_global = self.tick_scale[tick_idx, GLOBAL].to(h.dtype)  # type: ignore[index]
                s_refine = self.tick_scale[tick_idx, REFINE].to(h.dtype)  # type: ignore[index]

            l_cache_in = (
                next_cache.local_ticks[tick]
                if (next_cache is not None and tick < len(next_cache.local_ticks))
                else None
            )
            allow_local_cache = use_cache and (
                local_active_ticks is None or tick in local_active_ticks
            )

            if sparse_eval and not allow_local_cache and (
                (local_active_ticks is not None and tick not in local_active_ticks)
                or (check_empty and not bool(local_mask.any()))
            ):
                d_local, l_cache_out = torch.zeros_like(h), None
            else:
                if self.training and self.gradient_checkpointing and torch.is_grad_enabled() and not allow_local_cache:
                    def _run_local(_u: torch.Tensor, _op=local_op, _t=tick) -> torch.Tensor:
                        return _op(_u, tick=_t, selected_mask=None, cache=None, use_cache=False, check_empty=False)[0]
                    d_local = _grad_ckpt(_run_local, u_local, use_reentrant=False) * s_local
                    l_cache_out = None
                else:
                    d_local, l_cache_out = local_op(
                        u_local,
                        tick=tick,
                        selected_mask=local_mask if sparse_eval else None,
                        cache=l_cache_in,
                        use_cache=allow_local_cache,
                        check_empty=check_empty,
                        record_traj=record_local_traj,
                    )
                    d_local = d_local * s_local

            if use_cache and next_cache is not None and tick < len(next_cache.local_ticks):
                next_cache.local_ticks[tick] = l_cache_out

            if use_kv_banks:
                for wb in write_banks_now:
                    b_cache_in = next_cache.global_banks[wb] if next_cache is not None else None
                    k_b, v_b, b_cache_out = global_op.write_kv(
                        u_global, cache=b_cache_in, use_cache=use_cache
                    )
                    bank_kv[wb] = (k_b, v_b)
                    bank_written[wb] = True
                    if use_cache and next_cache is not None:
                        next_cache.global_banks[wb] = b_cache_out

                if self.continuous_depth:
                    read_bank = None
                    for b_idx in range(len(bank_written)):
                        if bank_written[b_idx]:
                            read_bank = b_idx
                else:
                    read_bank = self.kv_bank_for_tick(tick)
                if read_bank is None or bank_kv[read_bank] is None:
                    d_global = torch.zeros_like(h)
                elif sparse_eval and check_empty and not bool(global_mask.any()):
                    d_global = torch.zeros_like(h)
                else:
                    k_full, v_full = bank_kv[read_bank]  # type: ignore[misc]
                    if self.training and self.gradient_checkpointing and torch.is_grad_enabled() and not use_cache:
                        def _run_global(_u: torch.Tensor, _k: torch.Tensor, _v: torch.Tensor, _op=global_op, _t=tick, _p=bank_past_len) -> torch.Tensor:
                            return _op.attend_with_kv(_u, _k, _v, tick=_t, past_len=_p, selected_mask=None, check_empty=False)
                        d_global = _grad_ckpt(_run_global, u_global, k_full, v_full, use_reentrant=False) * s_global
                    else:
                        d_global = global_op.attend_with_kv(
                            u_global,
                            k_full,
                            v_full,
                            tick=tick,
                            past_len=bank_past_len,
                            selected_mask=global_mask if sparse_eval else None,
                            check_empty=check_empty,
                        ) * s_global
            else:
                g_cache_in = (
                    next_cache.global_ticks[tick]
                    if (next_cache is not None and tick < len(next_cache.global_ticks))
                    else None
                )
                allow_global_cache = use_cache and (
                    global_active_ticks is None or tick in global_active_ticks
                )
                if sparse_eval and not allow_global_cache and (
                    (global_active_ticks is not None and tick not in global_active_ticks)
                    or (check_empty and not bool(global_mask.any()))
                ):
                    d_global, g_cache_out = torch.zeros_like(h), None
                else:
                    d_global, g_cache_out = global_op(
                        u_global,
                        tick=tick,
                        selected_mask=global_mask if sparse_eval else None,
                        cache=g_cache_in,
                        use_cache=allow_global_cache,
                        check_empty=check_empty,
                    )
                    d_global = d_global * s_global
                if use_cache and next_cache is not None and tick < len(next_cache.global_ticks):
                    next_cache.global_ticks[tick] = g_cache_out

            if self.training and self.gradient_checkpointing and torch.is_grad_enabled() and not sparse_eval:
                def _run_refine(_u: torch.Tensor, _op=refine_op) -> torch.Tensor:
                    return _op(_u, selected_mask=None, check_empty=False)
                d_refine = _grad_ckpt(_run_refine, u_refine, use_reentrant=False) * s_refine
            else:
                d_refine = refine_op(
                    u_refine,
                    selected_mask=refine_mask if sparse_eval else None,
                    check_empty=check_empty,
                ) * s_refine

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

            if self.taps is not None:
                delta, taps_state = self.taps.apply(delta, taps_state, tick=tick, alive_mask=(alive & ~commit_now))

            h_prev = h
            if spring_k > 0.0:
                active_update_mask = alive & (~commit_now)
                spring_pull = torch.where(
                    active_update_mask.unsqueeze(-1),
                    spring_k * (h.float() - h0.float()),
                    0.0,
                )
                eff_delta = (delta.float() - spring_pull).to(delta.dtype)
                step_delta = eff_delta * step_ratio if self.ode_step_scaling else eff_delta
                h = h + step_delta
            else:
                eff_delta = delta
                step_delta = delta * step_ratio if self.ode_step_scaling else delta
                h = h + step_delta

            if use_implicit_adjoint and self.cfg.implicit_adjoint_neumann and tail_m >= 2:
                if tick == num_ticks - 2:
                    dh_prev = step_delta.detach()
                elif tick == num_ticks - 1:
                    dh_last = step_delta.detach()

            fp_halt = torch.zeros_like(commit_now)
            if (
                fp_cos_halt_thresh is not None
                and not self.training
                and tick >= scfg.min_ticks
            ):
                # Velocity-invariant FP-Cos check: compare unit-step state (h_prev + eff_delta) when ODE-scaled
                h_check = (h_prev + eff_delta) if self.ode_step_scaling else h
                cos_sim = F.cosine_similarity(h_check.detach().float(), h_prev.detach().float(), dim=-1)
                fp_halt = alive & (~commit_now) & (cos_sim >= float(fp_cos_halt_thresh))

            if residual_ratio is not None:
                # Velocity RMS (before step_ratio) is invariant to integration grid density
                d_rms = eff_delta.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
                h_rms = h.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
                residual_ratio = torch.log((d_rms + 1e-4) / (h_rms + 1e-4))

            op_onehot = F.one_hot(op, num_classes=4).float()
            alive_mask_f = alive.float().unsqueeze(-1)
            exec_counts = exec_counts + op_onehot[..., :3] * alive_mask_f
            if op_depths is not None:
                op_depths = op_depths + op_onehot[..., :3] * (alive_mask_f * ds_val)
            prev_op = torch.where(alive.unsqueeze(-1), op_onehot, prev_op)
            halt_now = commit_now | fp_halt
            if return_trace:
                halt_step = torch.where(halt_now, halt_step.new_full((), tick + 1), halt_step)
                programs_trace.append(op.detach())
                alive_trace.append(alive.detach())
                probs_trace.append(probs.detach())

            alive = alive & ~halt_now

            if tick in capture_ticks:
                captured_logits[tick] = self.embed.project_logits(self.final_norm(h))
            if tick in capture_state_ticks:
                captured_states[tick] = h
            if use_loopcd and tick == lcd_early:
                h_loopcd_early = h

            # Discrete LiFT-CE Probability-Geodesic Path Supervision (MoLo Eq. 7)
            if use_lift_ce and targets is not None:
                if tick == 0:
                    z0 = self.embed.project_logits(self.final_norm(h))
                    lift_anchor_probs = F.softmax(z0.detach().float(), dim=-1)
                    if self.cfg.lift_ce_anchor_coef > 0.0:
                        lift_anchor_ce = F.cross_entropy(z0.float().reshape(-1, z0.shape[-1]), targets.reshape(-1))
                elif tick in lift_eval_ticks and lift_anchor_probs is not None:
                    zk = self.embed.project_logits(self.final_norm(h))
                    log_pk = F.log_softmax(zk.float(), dim=-1)
                    ce_target = F.cross_entropy(zk.float().reshape(-1, zk.shape[-1]), targets.reshape(-1))
                    # Exact cross-entropy against linear probability path (1 - s) * p0 + s * e_y*
                    ce_anchor = -(lift_anchor_probs * log_pk).sum(dim=-1)
                    valid = (targets != -100)
                    ce_anchor = (ce_anchor * valid.float()).sum() / valid.float().sum().clamp_min(1.0)
                    lift_path_losses.append((1.0 - s_val) * ce_anchor + s_val * ce_target)

            # TRMP-style Deep Supervision at intermediate ticks + optional detached outer-loop truncation
            if targets is not None and tick in ds_tick_set and tick < num_ticks - 1:
                ds_logits = self.embed.project_logits(self.final_norm(h))
                ds_ce = F.cross_entropy(ds_logits.float().reshape(-1, ds_logits.shape[-1]), targets.reshape(-1))
                ds_losses.append((float(tick + 1), ds_ce))

            if (
                detach_every > 0
                and self.training
                and (tick + 1) % detach_every == 0
                and tick < num_ticks - 1
            ):
                h = h.detach()
                if use_kv_banks:
                    bank_kv = [
                        (kv[0].detach(), kv[1].detach()) if kv is not None else None
                        for kv in bank_kv
                    ]
        finally:
            if use_implicit_adjoint:
                torch.set_grad_enabled(prev_grad_enabled)

        if self.training and use_balance_bias and scfg.balance_bias_rate > 0.0:
            self.scheduler.update_balance_bias(op_totals)

        if (
            use_implicit_adjoint
            and self.cfg.implicit_adjoint_neumann
            and tail_m >= 2
            and dh_prev is not None
            and dh_last is not None
        ):
            dh_p = dh_prev.float()
            dh_l = dh_last.float()
            dot = (dh_l * dh_p).sum(dim=-1)
            norm_sq = dh_p.square().sum(dim=-1)
            alpha_t = (dot / (norm_sq + 1e-6)).mean().clamp(-0.5, 0.85)
            neumann_scale = float(max(0.5, min(4.0, 1.0 / (1.0 - float(alpha_t.item())))))
            h = _ScaleGrad.apply(h, neumann_scale)  # type: ignore[assignment]

        if use_loopcd and h_loopcd_early is not None:
            om = float(loopcd_omega)
            if loopcd_mode == "hidden_prenorm":
                logits = self.embed.project_logits(self.final_norm(h + om * (h - h_loopcd_early)))
            elif loopcd_mode == "hidden_rms":
                hf_f, he_f = h.float(), h_loopcd_early.float()
                push = hf_f + om * (hf_f - he_f)
                rms_f = hf_f.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                rms_p = push.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                logits = self.embed.project_logits(self.final_norm((push * (rms_f / rms_p)).to(h.dtype)))
            elif loopcd_mode == "logits_adaptive":
                zf = self.embed.project_logits(self.final_norm(h)).float()
                ze = self.embed.project_logits(self.final_norm(h_loopcd_early)).float()
                pf = F.softmax(zf, dim=-1)
                top2 = torch.topk(pf, k=2, dim=-1).values
                margin = (top2[..., 0] - top2[..., 1]).unsqueeze(-1)
                logits = (zf + (om * (1.0 - margin)) * (zf - ze)).to(h.dtype)
            else:
                # Default "hidden_postnorm": zero extra LM-head GEMMs, proven optimal on Counterpoint
                uf = self.final_norm(h)
                ue = self.final_norm(h_loopcd_early)
                logits = self.embed.project_logits(uf + om * (uf - ue))
        else:
            logits = self.embed.project_logits(self.final_norm(h))

        price_coef = (
            float(compute_price.item())
            if isinstance(compute_price, torch.Tensor)
            else float(compute_price)
            if compute_price is not None
            else scfg.compute_cost_coef
        )
        compute_loss = expected_compute.mean() * price_coef
        mean_entropy = torch.stack(entropies).mean() if entropies else logits.new_zeros(())
        entropy_loss = (
            F.relu(mean_entropy.new_tensor(scfg.entropy_floor) - mean_entropy) * scfg.entropy_coef
            if scfg.entropy_coef > 0.0
            else logits.new_zeros(())
        )
        if self.training and scfg.min_op_share > 0.0:
            mean_op_p = prob_op_sum / prob_alive_sum.clamp_min(1.0)
            op_floor_loss = 15.0 * F.relu(mean_op_p.new_tensor(scfg.min_op_share) - mean_op_p).square().sum()
            entropy_loss = entropy_loss + op_floor_loss

        out: dict[str, Any] = {
            "logits": logits,
            "compute_loss": compute_loss,
            "entropy_loss": entropy_loss,
            "cache": next_cache,
        }
        if captured_logits:
            out["tick_logits"] = captured_logits
        if captured_states:
            out["tick_states"] = captured_states
        if return_final_hidden:
            out["final_hidden"] = h
        if targets is not None:
            final_ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
            if ds_losses:
                ds_losses.append((float(num_ticks), final_ce))
                w_sum = sum(w for w, _ in ds_losses)
                task_loss = sum((w / w_sum) * l for w, l in ds_losses)
                out["final_task_loss"] = final_ce.detach()
            else:
                task_loss = final_ce
            lift_loss = logits.new_zeros((), dtype=torch.float32)
            if lift_path_losses:
                lift_loss = lift_loss + torch.stack(lift_path_losses).mean() * float(self.cfg.lift_ce_coef)
            if lift_anchor_ce is not None:
                lift_loss = lift_loss + lift_anchor_ce * float(self.cfg.lift_ce_anchor_coef) * float(self.cfg.lift_ce_coef)
            if use_lift_ce:
                out["lift_loss"] = lift_loss.detach()
            out["task_loss"] = task_loss
            out["loss"] = task_loss + lift_loss + compute_loss + entropy_loss
        if return_trace:
            out["trace"] = {
                "programs": programs_trace,
                "alive_masks": alive_trace,
                "probs": probs_trace,
                "halt_step": halt_step.detach(),
                "exec_counts": exec_counts.detach(),
                "ticks_executed": ticks_executed,
                "mean_entropy": float(mean_entropy.detach().item()),
            }
        return out

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        compute_price: float | torch.Tensor | None = None,
        active_max_ticks: int | None = None,
        global_active_ticks: set[int] | None = None,
        local_active_ticks: set[int] | None = None,
    ) -> torch.Tensor:
        out = self.forward(
            prompt_ids,
            use_cache=True,
            compute_price=compute_price,
            active_max_ticks=active_max_ticks,
            global_active_ticks=global_active_ticks,
            local_active_ticks=local_active_ticks,
        )
        cache = out["cache"]
        logits = out["logits"][:, -1, :]
        generated = [prompt_ids]
        for _ in range(max_new_tokens):
            if temperature <= 0.0:
                next_tok = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits.float() / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            generated.append(next_tok)
            step = self.forward(
                next_tok,
                cache=cache,
                use_cache=True,
                compute_price=compute_price,
                active_max_ticks=active_max_ticks,
                global_active_ticks=global_active_ticks,
                local_active_ticks=local_active_ticks,
            )
            cache = step["cache"]
            logits = step["logits"][:, -1, :]
        return torch.cat(generated, dim=1)
