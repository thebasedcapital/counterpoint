"""PENNe Section S1.6.5 Diagonal-Hessian / Envelope-Theorem Implicit Differentiation for Counterpoint.

Evaluates memory/compute scaling and gradient fidelity across deep continuous-ODE
Counterpoint loops (K in [8, 16, 32, 64]) comparing 4 backward modes:
  - full_bptt:             Exact backprop through all K ticks (O(K) activation VRAM).
  - phantom_m2:            No-grad first K-2 ticks, attach gradients on last m=2 ticks.
  - phantom_m4:            No-grad first K-4 ticks, attach gradients on last m=4 ticks.
  - penne_diag_adjoint_m2: No-grad first K-2 ticks, attach gradients on last m=2 ticks,
                           plus PENNe S1.6.5 diagonal-curvature Neumann scaling 1/(1-alpha)
                           estimated from alpha = clamp(mean(<dh_last, dh_prev> / (||dh_prev||^2 + 1e-6)), -0.5, 0.85).

Part 1: Memory, wall-clock, gradient cosine similarity (VM core & scheduler), and norm ratio
        for K in [8, 16, 32, 64] on a ~30M continuous-ODE CounterpointLM (B=4, T=256, BF16).
Part 2: Controlled 150-step training at K=24 on real DCLM uint16 tokens, comparing disjoint
        held-out Val NLL / PPL, peak VRAM, and total wall-clock time.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from counterpoint.config import CounterpointConfig, OperatorConfig, SchedulerConfig  # noqa: E402
from counterpoint.model import CounterpointLM  # noqa: E402
from counterpoint.nn import count_parameters  # noqa: E402
from counterpoint.scheduler import COMMIT, GLOBAL, INSTRUCTIONS, LOCAL, REFINE  # noqa: E402
from train.data import Uint16TokenDataset  # noqa: E402

MODES = ("full_bptt", "phantom_m2", "phantom_m4", "penne_diag_adjoint_m2")
DEFAULT_DATA_CANDIDATES = (
    "/home/dell/data/counterpoint/dclm_part0_33m.bin",
    "/home/dell/data/counterpoint/dclm_part0_12m.bin",
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_data_path(user_path: str | None = None) -> Path:
    if user_path:
        p = Path(user_path)
        if not p.is_file():
            raise FileNotFoundError(f"Dataset not found: {p}")
        return p
    for cand in DEFAULT_DATA_CANDIDATES:
        p = Path(cand)
        if p.is_file():
            return p
    raise FileNotFoundError(f"None of default datasets found: {DEFAULT_DATA_CANDIDATES}")


def resolve_amp_dtype(name: str) -> torch.dtype:
    key = name.lower()
    if key in ("bf16", "bfloat16"):
        return torch.bfloat16
    if key in ("fp16", "float16"):
        return torch.float16
    if key in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


class _ScaleGrad(torch.autograd.Function):
    """Identity in forward; multiplies adjoint gradient by `scale` in backward."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad_output * ctx.scale, None


def build_continuous_ode_config(
    *,
    d_model: int = 448,
    max_seq_len: int = 512,
    max_ticks: int = 16,
    refine_hidden_dim: int = 2464,
    local_heads: int = 7,
    num_heads: int = 14,
    num_kv_heads: int = 2,
    head_dim: int = 64,
) -> CounterpointConfig:
    """Build a 1-core continuous-ODE CounterpointLM config with per-tick KV."""
    return CounterpointConfig(
        vocab_size=50304,
        d_model=d_model,
        max_seq_len=max_seq_len,
        max_ticks=max_ticks,
        num_cores=1,
        max_train_ticks_min=0,
        tie_embeddings=True,
        embed_rank=0,
        tick_lora_rank=0,
        program_conditioned_lora=False,
        h0_recall_init=0.0,
        use_taps=False,
        safebridge_kl_coef=0.0,
        continuous_depth=True,
        ode_step_scaling=True,
        molo_h0_reinject=True,
        decoupled_op_clocks=False,
        random_depth_grid=False,
        lift_ce_coef=0.0,
        init_std=0.02,
        operators=OperatorConfig(
            local_heads=local_heads,
            local_key_head_dim=head_dim,
            local_value_head_dim=head_dim,
            local_conv_kernel=4,
            local_alpha_bias=3.0,
            local_beta_bias=-1.5,
            local_chunk_size=64,
            use_triton_wy=True,
            signed_beta=True,
            enhanced_local=False,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rope_theta=10000.0,
            global_output_gate=True,
            num_sink_tokens=2,
            kv_write_ticks=(),
            use_mla=False,
            refine_hidden_dim=refine_hidden_dim,
            rms_eps=1e-6,
            dropout=0.0,
        ),
        scheduler=SchedulerConfig(
            hidden_dim=256,
            tick_embed_dim=32,
            temperature=1.0,
            gumbel_noise_std=0.25,
            min_ticks=2,
            min_global_tick=0,
            halt_bias=-2.0,
            compute_cost_coef=0.001,
            local_cost=0.5,
            global_cost=0.8,
            refine_cost=0.5,
            price_conditioned=False,
            use_residual_norm=True,
            balance_bias_rate=0.01,
            balance_bias_decay=0.995,
            min_op_share=0.15,
            entropy_floor=0.0,
            entropy_coef=0.0,
            continuous_depth=True,
            decoupled_op_clocks=False,
        ),
    )


def _mode_suffix_len(mode: str, num_ticks: int) -> int:
    if mode == "full_bptt":
        return num_ticks
    if mode in ("phantom_m2", "penne_diag_adjoint_m2"):
        return min(2, num_ticks)
    if mode == "phantom_m4":
        return min(4, num_ticks)
    raise ValueError(f"Unknown backward mode: {mode}")


def _run_tick(
    model: CounterpointLM,
    *,
    tick: int,
    num_ticks: int,
    s_val: float,
    ds_val: float,
    h: torch.Tensor,
    h0: torch.Tensor,
    h0_anchor: torch.Tensor | None,
    exec_counts: torch.Tensor,
    op_depths: torch.Tensor | None,
    prev_op: torch.Tensor,
    alive: torch.Tensor,
    residual_ratio: torch.Tensor | None,
    expected_compute: torch.Tensor,
    survival: torch.Tensor,
    prob_op_sum: torch.Tensor,
    prob_alive_sum: torch.Tensor,
    entropies: list[torch.Tensor],
    op_totals: torch.Tensor,
    cost_weights: torch.Tensor,
    noise_scale: float,
    use_balance_bias: bool,
    sparse_dispatch: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Execute one Counterpoint continuous-ODE tick matching CounterpointLM.forward."""
    tick_idx = min(tick, model.max_ticks - 1)
    s_mid = s_val - 0.5 * ds_val
    s_tensor = h.new_tensor(s_val, dtype=torch.float32) if model.continuous_depth else None
    step_ratio = (ds_val * float(model.max_ticks)) if model.ode_step_scaling else 1.0

    core = model.core_of_depth(s_mid) if model.continuous_depth else model.core_of_tick(tick)
    local_op = model.local_ops[core]
    global_op = model.global_ops[core]
    refine_op = model.refine_ops[core]

    scfg = model.cfg.scheduler
    decision = model.scheduler(
        h,
        h0,
        exec_counts,
        prev_op,
        alive,
        tick,
        noise_scale=noise_scale,
        use_balance_bias=use_balance_bias,
        compute_entropy=model.training,
        compute_price=None,
        active_max_ticks=num_ticks,
        residual_ratio=residual_ratio,
        depth_s=s_tensor,
        op_depths=op_depths,
        allow_global=True,
    )
    op = decision.op
    probs = decision.probs

    commit_now = alive & (op == COMMIT)
    local_mask = alive & (op == LOCAL)
    global_mask = alive & (op == GLOBAL)
    refine_mask = alive & (op == REFINE)

    if model.training:
        expected_compute = expected_compute + survival * (probs * cost_weights).sum(dim=-1) * step_ratio
        survival = survival * (1.0 - probs[..., COMMIT])
        alive_w = alive.float().unsqueeze(-1)
        prob_op_sum = prob_op_sum + (probs[..., :3] * alive_w).sum(dim=(0, 1))
        prob_alive_sum = prob_alive_sum + alive_w.sum()
        entropies.append(decision.entropy)
        if use_balance_bias and scfg.balance_bias_rate > 0.0:
            op_totals += torch.bincount(op[alive], minlength=len(INSTRUCTIONS))

    h_in = model.tick_modulator.apply_in(h, prev_op, tick) if model.tick_modulator is not None else h
    if model.molo_h0_reinject and tick > 0 and h0_anchor is not None and model.molo_in_norm is not None:
        h_in = model.molo_in_norm(h_in) + model.molo_reinject_gate.to(h_in.dtype) * h0_anchor
    elif h0_anchor is not None and tick > 0 and model.h0_recall is not None:
        h_in = h_in + model.h0_recall[tick_idx].to(h_in.dtype) * h0_anchor

    if model.continuous_depth and s_tensor is not None:
        if model.decoupled_op_clocks and op_depths is not None:
            u_local = model.local_norm(h_in, s_tensor, op_depths[..., LOCAL])
            u_global = model.global_norm(h_in, s_tensor, op_depths[..., GLOBAL])
            u_refine = model.refine_norm(h_in, s_tensor, op_depths[..., REFINE])
        else:
            u_local = model.local_norm(h_in, s_tensor)
            u_global = model.global_norm(h_in, s_tensor)
            u_refine = model.refine_norm(h_in, s_tensor)
        scales = model.depth_scale(s_tensor).to(h.dtype)
        s_local, s_global, s_refine = scales[LOCAL], scales[GLOBAL], scales[REFINE]
    else:
        u_local = model.local_norm(h_in, tick)
        u_global = model.global_norm(h_in, tick)
        u_refine = model.refine_norm(h_in, tick)
        s_local = model.tick_scale[tick_idx, LOCAL].to(h.dtype)
        s_global = model.tick_scale[tick_idx, GLOBAL].to(h.dtype)
        s_refine = model.tick_scale[tick_idx, REFINE].to(h.dtype)

    d_local, _ = local_op(
        u_local,
        tick=tick,
        selected_mask=local_mask if sparse_dispatch else None,
        cache=None,
        use_cache=False,
        check_empty=sparse_dispatch,
    )
    d_local = d_local * s_local

    d_global, _ = global_op(
        u_global,
        tick=tick,
        selected_mask=global_mask if sparse_dispatch else None,
        cache=None,
        use_cache=False,
        check_empty=sparse_dispatch,
    )
    d_global = d_global * s_global

    d_refine = refine_op(
        u_refine,
        selected_mask=refine_mask if sparse_dispatch else None,
        check_empty=sparse_dispatch,
    ) * s_refine

    if sparse_dispatch:
        delta = d_local + d_global + d_refine
    else:
        stacked = torch.stack((d_local, d_global, d_refine), dim=-2)
        alive_f = alive.to(stacked.dtype).unsqueeze(-1)
        y_hard_ops = F.one_hot(op, num_classes=4)[..., :3].to(stacked.dtype) * alive_f
        hard_delta = (y_hard_ops.unsqueeze(-1) * stacked).sum(dim=-2)
        p_ops = probs[..., :3].to(stacked.dtype) * alive_f
        st_credit = ((p_ops - p_ops.detach()).unsqueeze(-1) * stacked.detach()).sum(dim=-2)
        delta = hard_delta + st_credit

    if model.tick_modulator is not None:
        delta = model.tick_modulator.apply_out(delta, prev_op, tick)
        if sparse_dispatch:
            delta = delta * (alive & ~commit_now).to(delta.dtype).unsqueeze(-1)

    step_delta = delta * step_ratio if model.ode_step_scaling else delta
    h_next = h + step_delta

    if residual_ratio is not None:
        d_rms = delta.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
        h_rms = h_next.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
        residual_ratio = torch.log((d_rms + 1e-4) / (h_rms + 1e-4))

    op_onehot = F.one_hot(op, num_classes=4).float()
    alive_mask_f = alive.float().unsqueeze(-1)
    exec_counts = exec_counts + op_onehot[..., :3] * alive_mask_f
    if op_depths is not None:
        op_depths = op_depths + op_onehot[..., :3] * (alive_mask_f * ds_val)
    prev_op = torch.where(alive.unsqueeze(-1), op_onehot, prev_op)
    alive = alive & ~commit_now

    return (
        h_next,
        step_delta,
        exec_counts,
        op_depths,
        prev_op,
        residual_ratio,
        alive,
        expected_compute,
        survival,
        prob_op_sum,
        prob_alive_sum,
    )


def forward_counterpoint_with_mode(
    model: CounterpointLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    *,
    num_ticks: int,
    mode: str,
    noise_scale: float = 1.0,
    use_balance_bias: bool = True,
) -> dict[str, Any]:
    """Forward pass supporting full_bptt, phantom_m2, phantom_m4, and penne_diag_adjoint_m2."""
    if model.kv_write_ticks:
        raise ValueError("forward_counterpoint_with_mode expects per-tick KV (kv_write_ticks=())")
    B, T = input_ids.shape
    device = input_ids.device

    s_vals, ds_vals = model._build_depth_grid(num_ticks, device)
    num_ticks = len(s_vals)
    suffix_m = _mode_suffix_len(mode, num_ticks)
    prefix_ticks = max(num_ticks - suffix_m, 0)

    h0 = model.embed.embed_tokens(input_ids)
    has_h0_anchor = (model.use_h0_recall or model.molo_h0_reinject) and model.h0_norm is not None

    h = h0.detach() if prefix_ticks > 0 else h0
    alive = torch.ones((B, T), dtype=torch.bool, device=device)
    exec_counts = torch.zeros((B, T, 3), dtype=torch.float32, device=device)
    op_depths = torch.zeros((B, T, 3), dtype=torch.float32, device=device) if model.decoupled_op_clocks else None
    prev_op = torch.zeros((B, T, 4), dtype=torch.float32, device=device)
    residual_ratio = (
        torch.zeros((B, T, 1), dtype=torch.float32, device=device)
        if model.cfg.scheduler.use_residual_norm
        else None
    )

    scfg = model.cfg.scheduler
    cost_weights = model.cost_weights
    expected_compute = torch.zeros((B, T), dtype=torch.float32, device=device)
    survival = torch.ones((B, T), dtype=torch.float32, device=device)
    entropies: list[torch.Tensor] = []
    op_totals = torch.zeros(len(INSTRUCTIONS), device=device, dtype=torch.long)
    prob_op_sum = torch.zeros(3, device=device, dtype=torch.float32)
    prob_alive_sum = torch.zeros((), device=device, dtype=torch.float32)

    dh_prev: torch.Tensor | None = None
    dh_last: torch.Tensor | None = None

    if prefix_ticks > 0:
        with torch.no_grad():
            h0_ng = h0.detach()
            h0_anchor_ng = model.h0_norm(h0_ng) if has_h0_anchor and model.h0_norm is not None else None
            for tick in range(prefix_ticks):
                (
                    h,
                    step_delta,
                    exec_counts,
                    op_depths,
                    prev_op,
                    residual_ratio,
                    alive,
                    expected_compute,
                    survival,
                    prob_op_sum,
                    prob_alive_sum,
                ) = _run_tick(
                    model,
                    tick=tick,
                    num_ticks=num_ticks,
                    s_val=s_vals[tick],
                    ds_val=ds_vals[tick],
                    h=h,
                    h0=h0_ng,
                    h0_anchor=h0_anchor_ng,
                    exec_counts=exec_counts,
                    op_depths=op_depths,
                    prev_op=prev_op,
                    alive=alive,
                    residual_ratio=residual_ratio,
                    expected_compute=expected_compute,
                    survival=survival,
                    prob_op_sum=prob_op_sum,
                    prob_alive_sum=prob_alive_sum,
                    entropies=entropies,
                    op_totals=op_totals,
                    cost_weights=cost_weights,
                    noise_scale=noise_scale,
                    use_balance_bias=use_balance_bias,
                    sparse_dispatch=True,
                )
                if tick == num_ticks - 2:
                    dh_prev = step_delta.detach()
        h = h.detach()

    h0_anchor = model.h0_norm(h0) if has_h0_anchor and model.h0_norm is not None else None
    for tick in range(prefix_ticks, num_ticks):
        (
            h,
            step_delta,
            exec_counts,
            op_depths,
            prev_op,
            residual_ratio,
            alive,
            expected_compute,
            survival,
            prob_op_sum,
            prob_alive_sum,
        ) = _run_tick(
            model,
            tick=tick,
            num_ticks=num_ticks,
            s_val=s_vals[tick],
            ds_val=ds_vals[tick],
            h=h,
            h0=h0,
            h0_anchor=h0_anchor,
            exec_counts=exec_counts,
            op_depths=op_depths,
            prev_op=prev_op,
            alive=alive,
            residual_ratio=residual_ratio,
            expected_compute=expected_compute,
            survival=survival,
            prob_op_sum=prob_op_sum,
            prob_alive_sum=prob_alive_sum,
            entropies=entropies,
            op_totals=op_totals,
            cost_weights=cost_weights,
            noise_scale=noise_scale,
            use_balance_bias=use_balance_bias,
            sparse_dispatch=False,
        )
        if tick == num_ticks - 2:
            dh_prev = step_delta.detach()
        elif tick == num_ticks - 1:
            dh_last = step_delta.detach()

    if model.training and use_balance_bias and scfg.balance_bias_rate > 0.0:
        model.scheduler.update_balance_bias(op_totals)

    alpha_est: float | None = None
    neumann_scale = 1.0
    if mode == "penne_diag_adjoint_m2" and dh_prev is not None and dh_last is not None:
        dh_p = dh_prev.float()
        dh_l = dh_last.float()
        dot = (dh_l * dh_p).sum(dim=-1)
        norm_sq = dh_p.square().sum(dim=-1)
        alpha_t = (dot / (norm_sq + 1e-6)).mean().clamp(-0.5, 0.85)
        alpha_est = float(alpha_t.item())
        neumann_scale = float(max(0.5, min(4.0, 1.0 / (1.0 - alpha_est))))
        h = _ScaleGrad.apply(h, neumann_scale)  # type: ignore[assignment]

    logits = model.embed.project_logits(model.final_norm(h))
    task_loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
    compute_loss = expected_compute.mean() * scfg.compute_cost_coef
    mean_entropy = torch.stack(entropies).mean() if entropies else logits.new_zeros(())
    entropy_loss = (
        F.relu(mean_entropy.new_tensor(scfg.entropy_floor) - mean_entropy) * scfg.entropy_coef
        if scfg.entropy_coef > 0.0
        else logits.new_zeros(())
    )
    if model.training and scfg.min_op_share > 0.0:
        mean_op_p = prob_op_sum / prob_alive_sum.clamp_min(1.0)
        op_floor_loss = 15.0 * F.relu(mean_op_p.new_tensor(scfg.min_op_share) - mean_op_p).square().sum()
        entropy_loss = entropy_loss + op_floor_loss

    loss = task_loss + compute_loss + entropy_loss
    return {
        "loss": loss,
        "task_loss": task_loss.detach(),
        "alpha": alpha_est,
        "neumann_scale": neumann_scale,
    }


def _partition_params(model: CounterpointLM) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Return (vm_core_params, scheduler_params) lists in deterministic order."""
    vm_core: list[nn.Parameter] = []
    sched: list[nn.Parameter] = []
    core_prefixes = (
        "local_ops.",
        "global_ops.",
        "refine_ops.",
        "local_norm.",
        "global_norm.",
        "refine_norm.",
        "depth_scale.",
        "tick_scale.",
        "h0_norm.",
        "molo_in_norm.",
        "molo_reinject_gate",
        "h0_recall",
        "tick_modulator.",
    )
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("scheduler."):
            sched.append(p)
        elif name.startswith(core_prefixes):
            vm_core.append(p)
    return vm_core, sched


def _flatten_grads_cpu(params: list[nn.Parameter]) -> torch.Tensor:
    parts = [
        (p.grad.detach().cpu().float().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), dtype=torch.float32))
        for p in params
    ]
    return torch.cat(parts) if parts else torch.zeros(1, dtype=torch.float32)


def _grad_metrics(vec: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    ref_norm = float(ref.norm().item())
    vec_norm = float(vec.norm().item())
    if ref_norm < 1e-12 or vec_norm < 1e-12:
        return 0.0, 0.0
    cos = float(F.cosine_similarity(vec.unsqueeze(0), ref.unsqueeze(0), dim=-1).item())
    return cos, vec_norm / ref_norm


def run_part1_scaling_benchmark(
    *,
    data_path: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
    ks: tuple[int, ...],
    batch_size: int,
    seq_len: int,
    bench_iters: int,
    seed: int,
) -> dict[str, Any]:
    """Part 1: Peak VRAM, step time, and gradient fidelity vs full_bptt across K."""
    ds = Uint16TokenDataset(data_path, start_token=0, end_token=1_000_000)
    x, y = ds.get_batch(0, batch_size=batch_size, seq_len=seq_len, device=device)

    set_seed(seed)
    cfg = build_continuous_ode_config(
        d_model=448,
        max_seq_len=max(512, seq_len),
        max_ticks=16,
        refine_hidden_dim=2464,
        local_heads=7,
        num_heads=14,
        num_kv_heads=2,
        head_dim=64,
    )
    model = CounterpointLM(cfg).to(device)
    n_params = count_parameters(model)
    init_state = copy.deepcopy(model.state_dict())
    init_balance_bias = model.scheduler.balance_bias.clone()
    vm_core_params, sched_params = _partition_params(model)

    print(
        f"\n=== PART 1: PENNe Implicit Adjoint Scaling Benchmark "
        f"(params={n_params:,}, B={batch_size}, T={seq_len}, dtype={amp_dtype}) ===",
        flush=True,
    )
    header = (
        f"{'K':>3} | {'Mode':<22} | {'VRAM(MiB)':>9} | {'Step(ms)':>8} | "
        f"{'CoreCos':>7} | {'CoreNorm':>8} | {'SchedCos':>8} | {'SchedNorm':>9} | {'alpha':>6} | {'1/(1-a)':>7}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    records: list[dict[str, Any]] = []
    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

    for K in ks:
        ref_core_cpu: torch.Tensor | None = None
        ref_sched_cpu: torch.Tensor | None = None
        for mode in MODES:
            model.load_state_dict(init_state, strict=True)
            model.scheduler.balance_bias.copy_(init_balance_bias)
            model.scheduler._balance_step = 0
            model.train()
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            try:
                # Warmup (compile Triton / cuBLAS / allocator before timing)
                set_seed(seed + 100)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out_w = forward_counterpoint_with_mode(model, x, y, num_ticks=K, mode=mode, noise_scale=1.0)
                out_w["loss"].backward()
                model.zero_grad(set_to_none=True)
                del out_w

                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()

                times_ms: list[float] = []
                last_alpha: float | None = None
                last_scale: float = 1.0
                for it in range(bench_iters):
                    model.load_state_dict(init_state, strict=True)
                    model.scheduler.balance_bias.copy_(init_balance_bias)
                    model.scheduler._balance_step = 0
                    model.zero_grad(set_to_none=True)
                    set_seed(seed + 200)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                        out = forward_counterpoint_with_mode(model, x, y, num_ticks=K, mode=mode, noise_scale=1.0)
                    out["loss"].backward()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
                    last_alpha = out["alpha"]
                    last_scale = float(out["neumann_scale"])
                    if it < bench_iters - 1:
                        del out

                peak_mib = (
                    float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
                    if device.type == "cuda"
                    else 0.0
                )
                step_ms = float(np.mean(times_ms))
                g_core = _flatten_grads_cpu(vm_core_params)
                g_sched = _flatten_grads_cpu(sched_params)

                if mode == "full_bptt":
                    ref_core_cpu = g_core
                    ref_sched_cpu = g_sched

                core_cos, core_ratio = _grad_metrics(g_core, ref_core_cpu) if ref_core_cpu is not None else (0.0, 0.0)
                sched_cos, sched_ratio = _grad_metrics(g_sched, ref_sched_cpu) if ref_sched_cpu is not None else (0.0, 0.0)

                rec = {
                    "K": K,
                    "mode": mode,
                    "oom": False,
                    "peak_vram_mib": round(peak_mib, 2),
                    "step_ms": round(step_ms, 2),
                    "core_cos_vs_bptt": round(core_cos, 4),
                    "core_norm_ratio_vs_bptt": round(core_ratio, 4),
                    "sched_cos_vs_bptt": round(sched_cos, 4),
                    "sched_norm_ratio_vs_bptt": round(sched_ratio, 4),
                    "alpha": round(last_alpha, 4) if last_alpha is not None else None,
                    "neumann_scale": round(last_scale, 4),
                }
                records.append(rec)
                a_str = f"{last_alpha:6.3f}" if last_alpha is not None else "   n/a"
                s_str = f"{last_scale:7.3f}" if last_alpha is not None else "    n/a"
                print(
                    f"{K:>3} | {mode:<22} | {peak_mib:9.1f} | {step_ms:8.2f} | "
                    f"{core_cos:7.4f} | {core_ratio:8.4f} | {sched_cos:8.4f} | {sched_ratio:9.4f} | {a_str} | {s_str}",
                    flush=True,
                )
                del out, g_core, g_sched
            except torch.cuda.OutOfMemoryError:
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                rec = {"K": K, "mode": mode, "oom": True}
                records.append(rec)
                print(f"{K:>3} | {mode:<22} |       OOM |      OOM |     n/a |      n/a |      n/a |       n/a |    n/a |     n/a", flush=True)

    del model, init_state
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "params": n_params,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "dtype": str(amp_dtype),
        "ks": list(ks),
        "records": records,
    }


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


@torch.no_grad()
def _evaluate_val_nll(
    model: CounterpointLM,
    val_data: Uint16TokenDataset,
    *,
    num_ticks: int,
    eval_batches: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[float, float]:
    model.eval()
    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)
    losses: list[float] = []
    for b in range(eval_batches):
        x, y = val_data.get_batch(b, batch_size=batch_size, seq_len=seq_len, device=device)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(
                x,
                targets=y,
                noise_scale=0.0,
                use_balance_bias=False,
                active_max_ticks=num_ticks,
            )
        losses.append(float(out["task_loss"].item()))
    mean_nll = float(np.mean(losses))
    ppl = math.exp(min(mean_nll, 20.0))
    return mean_nll, ppl


def run_part2_training_verification(
    *,
    data_path: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
    num_ticks: int,
    steps: int,
    batch_size: int,
    seq_len: int,
    eval_batches: int,
    lr: float,
    d_model: int,
    seed: int,
) -> dict[str, Any]:
    """Part 2: Identical-seed 150-step K=24 training on real tokens & disjoint val NLL/PPL."""
    train_data = Uint16TokenDataset(data_path, start_token=0, end_token=10_000_000)
    val_data = Uint16TokenDataset(data_path, start_token=10_500_000, end_token=12_500_000)

    if d_model == 256:
        cfg = build_continuous_ode_config(
            d_model=256,
            max_seq_len=max(512, seq_len),
            max_ticks=16,
            refine_hidden_dim=1024,
            local_heads=4,
            num_heads=8,
            num_kv_heads=2,
            head_dim=64,
        )
    elif d_model == 384:
        cfg = build_continuous_ode_config(
            d_model=384,
            max_seq_len=max(512, seq_len),
            max_ticks=16,
            refine_hidden_dim=2464,
            local_heads=6,
            num_heads=12,
            num_kv_heads=2,
            head_dim=64,
        )
    else:
        raise ValueError(f"Unsupported train d_model={d_model}; use 256 or 384")

    set_seed(seed)
    base_model = CounterpointLM(cfg)
    n_params = count_parameters(base_model)
    base_state = copy.deepcopy(base_model.state_dict())
    del base_model

    print(
        f"\n=== PART 2: Controlled Training Verification "
        f"(K={num_ticks}, steps={steps}, params={n_params:,}, B={batch_size}, T={seq_len}, dtype={amp_dtype}) ===",
        flush=True,
    )
    header = f"{'Mode':<22} | {'Val NLL':>8} | {'Val PPL':>9} | {'FinalTrain':>10} | {'VRAM(MiB)':>9} | {'Time(s)':>7} | {'MeanAlpha':>9}"
    print(header, flush=True)
    print("-" * len(header), flush=True)

    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    warmup_steps = max(1, steps // 10)
    records: list[dict[str, Any]] = []

    for mode in MODES:
        set_seed(seed)
        model = CounterpointLM(cfg).to(device)
        model.load_state_dict(base_state, strict=True)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        model.train()
        train_losses: list[float] = []
        alphas: list[float] = []

        for step in range(steps):
            cur_lr = _cosine_lr(step, steps, warmup_steps, lr, min_ratio=0.1)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            x, y = train_data.get_batch(step, batch_size=batch_size, seq_len=seq_len, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                out = forward_counterpoint_with_mode(
                    model, x, y, num_ticks=num_ticks, mode=mode, noise_scale=1.0
                )
            if use_scaler:
                scaler.scale(out["loss"]).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            train_losses.append(float(out["task_loss"].item()))
            if out["alpha"] is not None:
                alphas.append(float(out["alpha"]))

        if device.type == "cuda":
            torch.cuda.synchronize()
        wall_sec = time.perf_counter() - t0
        peak_mib = (
            float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
            if device.type == "cuda"
            else 0.0
        )

        val_nll, val_ppl = _evaluate_val_nll(
            model,
            val_data,
            num_ticks=num_ticks,
            eval_batches=eval_batches,
            batch_size=batch_size,
            seq_len=seq_len,
            device=device,
            amp_dtype=amp_dtype,
        )
        final_train = float(np.mean(train_losses[-min(20, len(train_losses)) :]))
        mean_alpha = float(np.mean(alphas)) if alphas else None

        rec = {
            "mode": mode,
            "val_nll": round(val_nll, 4),
            "val_ppl": round(val_ppl, 2),
            "final_train_loss_last20": round(final_train, 4),
            "peak_vram_mib": round(peak_mib, 2),
            "wall_sec": round(wall_sec, 2),
            "mean_alpha": round(mean_alpha, 4) if mean_alpha is not None else None,
        }
        records.append(rec)
        ma_str = f"{mean_alpha:9.4f}" if mean_alpha is not None else "      n/a"
        print(
            f"{mode:<22} | {val_nll:8.4f} | {val_ppl:9.2f} | {final_train:10.4f} | "
            f"{peak_mib:9.1f} | {wall_sec:7.2f} | {ma_str}",
            flush=True,
        )

        del model, opt, scaler
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "params": n_params,
        "num_ticks": num_ticks,
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "eval_batches": eval_batches,
        "lr": lr,
        "dtype": str(amp_dtype),
        "data_path": str(data_path),
        "records": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="PENNe S1.6.5 Implicit Adjoint Benchmark for CounterpointLM")
    ap.add_argument("--data-path", type=str, default=None)
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "bf16", "float16", "fp16", "float32", "fp32"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--part1-ks", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--part1-batch-size", type=int, default=4)
    ap.add_argument("--part1-seq-len", type=int, default=256)
    ap.add_argument("--part1-iters", type=int, default=3)
    ap.add_argument("--part2-k", type=int, default=24)
    ap.add_argument("--part2-steps", type=int, default=150)
    ap.add_argument("--part2-batch-size", type=int, default=4)
    ap.add_argument("--part2-seq-len", type=int, default=128)
    ap.add_argument("--part2-eval-batches", type=int, default=32)
    ap.add_argument("--part2-d-model", type=int, default=256, choices=(256, 384))
    ap.add_argument("--part2-lr", type=float, default=6e-4)
    ap.add_argument("--out", type=str, default="/home/dell/Projects/counterpoint/runs/exp_penne_implicit_adjoint.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_amp_dtype(args.dtype)
    data_path = resolve_data_path(args.data_path)

    t_start = time.perf_counter()
    part1 = run_part1_scaling_benchmark(
        data_path=data_path,
        device=device,
        amp_dtype=amp_dtype,
        ks=tuple(args.part1_ks),
        batch_size=args.part1_batch_size,
        seq_len=args.part1_seq_len,
        bench_iters=args.part1_iters,
        seed=args.seed,
    )
    part2 = run_part2_training_verification(
        data_path=data_path,
        device=device,
        amp_dtype=amp_dtype,
        num_ticks=args.part2_k,
        steps=args.part2_steps,
        batch_size=args.part2_batch_size,
        seq_len=args.part2_seq_len,
        eval_batches=args.part2_eval_batches,
        lr=args.part2_lr,
        d_model=args.part2_d_model,
        seed=args.seed,
    )

    payload = {
        "experiment": "penne_s165_implicit_adjoint",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "total_sec": round(time.perf_counter() - t_start, 2),
        "part1_scaling": part1,
        "part2_training": part2,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path} (total {payload['total_sec']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
