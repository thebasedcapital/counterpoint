"""Experiment: Zero-Shot PENNe Displacement Cap & QMPFF Confining Spring Tether on Counterpoint v7.

Tests whether PENNe's bounded virtual-site displacement cap (S1.5) and QMPFF anharmonic
confining spring (Eq. S16) around initial embedding h_0 prevent hidden-state drift and
rescue OOD depth extrapolation (K in [16, 20, 32, 48, 64]) on hf_base_v7 and hf_instruct_v7.

Usage:
  /home/dell/Projects/counterpoint/.venv-cuda/bin/python eval/exp_penne_qmpff_tether.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from counterpoint.hf_export import CounterpointHFForCausalLM
from counterpoint.scheduler import COMMIT, GLOBAL, LOCAL, REFINE
from eval.exp_loopcd_quant import DOMAIN_TEXTS, metrics_from_logits

MODELS: list[tuple[str, str]] = [
    ("hf_base_v7", "/home/dell/data/counterpoint/hf_models/hf_base_v7"),
    ("hf_instruct_v7", "/home/dell/data/counterpoint/hf_models/hf_instruct_v7"),
]

DEPTHS: tuple[int, ...] = (16, 20, 32, 48, 64)
METHOD_A_MULTS: tuple[float, ...] = (1.0, 1.25, 1.5, 2.0)
METHOD_B_MULTS: tuple[float, ...] = (1.1, 1.35, 1.75)
METHOD_C_KS: tuple[float, ...] = (0.01, 0.03, 0.05, 0.10)
OUT_PATH = REPO_ROOT / "runs" / "exp_penne_qmpff_tether.json"


def apply_penne_cap(h: torch.Tensor, h0: torch.Tensor, radius: float) -> torch.Tensor:
    """PENNe S1.5 bounded displacement cap: d_capped = R * tanh(||d|| / R) * d / (||d|| + 1e-6)."""
    d = (h - h0).float()
    d_norm = d.norm(dim=-1, keepdim=True)
    scale = (float(radius) * torch.tanh(d_norm / float(radius))) / (d_norm + 1e-6)
    return (h0.float() + d * scale).to(h.dtype)


def apply_qmpff_damping(
    delta: torch.Tensor,
    h: torch.Tensor,
    h0: torch.Tensor,
    t_radius: float,
    mode: str = "radial",
) -> torch.Tensor:
    """PENNe Eq. S16 QMPFF anharmonic factor: sqrt(max(1 - (||h - h_0|| / t)^2, 0.05))."""
    d = (h - h0).float()
    d_norm = d.norm(dim=-1, keepdim=True)
    factor = torch.sqrt(torch.clamp(1.0 - (d_norm / float(t_radius)).square(), min=0.05))
    delta_f = delta.float()
    if mode == "radial":
        u = d / (d_norm + 1e-6)
        rad_proj = (delta_f * u).sum(dim=-1, keepdim=True)
        out = torch.where(
            rad_proj > 0.0,
            delta_f - (1.0 - factor) * rad_proj * u,
            delta_f,
        )
        return out.to(delta.dtype)
    if mode == "total":
        return (delta_f * factor).to(delta.dtype)
    raise ValueError(f"Unknown QMPFF damping mode: {mode}")


@torch.no_grad()
def forward_penne_tether(
    cp: Any,
    input_ids: torch.Tensor,
    *,
    active_max_ticks: int,
    tether_mode: str = "none",
    tether_param: float = 0.0,
    record_traj: bool = False,
    return_states: bool = False,
) -> dict[str, Any]:
    """Mirror CounterpointLM.forward in eval mode with optional PENNe/QMPFF tether interventions.

    tether_mode:
      - "none": exact stock CounterpointLM.forward behavior
      - "cap_per_tick": Method A applied after each tick update (active tokens)
      - "qmpff_radial": Method B scaling radial outward component of delta before step
      - "qmpff_total": Method B scaling total delta before step
      - "spring_linear": Method C h_{k+1} = h_k + eta_ode * (delta - k_s * (h_k - h_0))
    """
    B, T = input_ids.shape
    device = input_ids.device
    num_ticks = int(active_max_ticks)

    use_cont = (
        cp.continuous_depth
        or cp.ode_step_scaling
        or cp.cfg.random_depth_grid
        or cp.cfg.lift_ce_coef > 0.0
    )
    if use_cont:
        s_vals, ds_vals = cp._build_depth_grid(num_ticks, device, depth_grid=None)
        num_ticks = len(s_vals)
    else:
        s_vals = [(t + 1) / float(num_ticks) for t in range(num_ticks)]
        ds_vals = [1.0 / float(num_ticks)] * num_ticks

    h0 = cp.embed.embed_tokens(input_ids)
    h0_anchor = (
        cp.h0_norm(h0)
        if ((cp.use_h0_recall or cp.molo_h0_reinject) and cp.h0_norm is not None)
        else None
    )
    h = h0
    alive = torch.ones((B, T), dtype=torch.bool, device=device)
    exec_counts = torch.zeros((B, T, 3), dtype=torch.float32, device=device)
    op_depths = (
        torch.zeros((B, T, 3), dtype=torch.float32, device=device)
        if cp.decoupled_op_clocks
        else None
    )
    prev_op = torch.zeros((B, T, 4), dtype=torch.float32, device=device)
    residual_ratio = (
        torch.zeros((B, T, 1), dtype=torch.float32, device=device)
        if cp.cfg.scheduler.use_residual_norm
        else None
    )
    taps_state = None

    use_kv_banks = len(cp.kv_write_ticks) > 0
    bank_kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(cp.kv_write_ticks)
    bank_written: list[bool] = [False] * len(cp.kv_write_ticks)
    bank_past_len = 0

    sparse_eval = True
    check_empty = T > 1

    h0_norms = h0.float().norm(dim=-1).clamp_min(1e-6) if record_traj else None
    traj_records: list[dict[str, float]] = []

    for tick in range(num_ticks):
        if check_empty and not bool(alive.any()):
            if record_traj:
                disp = (h - h0).float().norm(dim=-1)
                hn = h.float().norm(dim=-1)
                traj_records.append(
                    {
                        "tick": tick,
                        "alive_frac": 0.0,
                        "disp_abs_mean": float(disp.mean().item()),
                        "disp_abs_p95": float(torch.quantile(disp.reshape(-1), 0.95).item()),
                        "disp_rel_mean": float((disp / h0_norms).mean().item()),  # type: ignore[operator]
                        "disp_rel_p95": float(torch.quantile((disp / h0_norms).reshape(-1), 0.95).item()),  # type: ignore[operator]
                        "norm_rel_mean": float((hn / h0_norms).mean().item()),  # type: ignore[operator]
                        "norm_rel_p95": float(torch.quantile((hn / h0_norms).reshape(-1), 0.95).item()),  # type: ignore[operator]
                    }
                )
            continue

        tick_idx = min(tick, cp.max_ticks - 1)
        s_val = s_vals[tick]
        ds_val = ds_vals[tick]
        s_mid = s_val - 0.5 * ds_val
        s_tensor = h.new_tensor(s_val, dtype=torch.float32) if cp.continuous_depth else None
        step_ratio = (ds_val * float(cp.max_ticks)) if cp.ode_step_scaling else 1.0

        core = cp.core_of_depth(s_mid) if cp.continuous_depth else cp.core_of_tick(tick)
        local_op = cp.local_ops[core]
        global_op = cp.global_ops[core]
        refine_op = cp.refine_ops[core]

        write_banks_now: list[int] = []
        if use_kv_banks:
            if cp.continuous_depth:
                for b_idx, d_thresh in enumerate(cp.kv_write_depths):
                    if not bank_written[b_idx] and (s_val >= d_thresh or tick == num_ticks - 1):
                        write_banks_now.append(b_idx)
                has_kv_ready = any(bank_written) or len(write_banks_now) > 0
            else:
                wb = cp._kv_write_map.get(tick)
                if wb is not None:
                    write_banks_now.append(wb)
                has_kv_ready = True
        else:
            has_kv_ready = True

        decision = cp.scheduler(
            h,
            h0,
            exec_counts,
            prev_op,
            alive,
            tick,
            noise_scale=0.0,
            use_balance_bias=False,
            compute_entropy=False,
            compute_price=0.0,
            active_max_ticks=num_ticks,
            residual_ratio=residual_ratio,
            depth_s=s_tensor,
            op_depths=op_depths,
            allow_global=has_kv_ready,
        )

        op = decision.op
        commit_now = alive & (op == COMMIT)
        local_mask = alive & (op == LOCAL)
        global_mask = alive & (op == GLOBAL)
        refine_mask = alive & (op == REFINE)

        h_in = cp.tick_modulator.apply_in(h, prev_op, tick) if cp.tick_modulator is not None else h
        if cp.molo_h0_reinject and tick > 0 and h0_anchor is not None and cp.molo_in_norm is not None:
            h_in = cp.molo_in_norm(h_in) + cp.molo_reinject_gate.to(h_in.dtype) * h0_anchor
        elif h0_anchor is not None and tick > 0 and cp.h0_recall is not None:
            h_in = h_in + cp.h0_recall[tick_idx].to(h_in.dtype) * h0_anchor

        if cp.continuous_depth and s_tensor is not None:
            if cp.decoupled_op_clocks and op_depths is not None:
                u_local = cp.local_norm(h_in, s_tensor, op_depths[..., LOCAL])
                u_global = cp.global_norm(h_in, s_tensor, op_depths[..., GLOBAL])
                u_refine = cp.refine_norm(h_in, s_tensor, op_depths[..., REFINE])
            else:
                u_local = cp.local_norm(h_in, s_tensor)
                u_global = cp.global_norm(h_in, s_tensor)
                u_refine = cp.refine_norm(h_in, s_tensor)
            scales = cp.depth_scale(s_tensor).to(h.dtype)
            s_local = scales[LOCAL]
            s_global = scales[GLOBAL]
            s_refine = scales[REFINE]
        else:
            u_local = cp.local_norm(h_in, tick)
            u_global = cp.global_norm(h_in, tick)
            u_refine = cp.refine_norm(h_in, tick)
            s_local = cp.tick_scale[tick_idx, LOCAL].to(h.dtype)
            s_global = cp.tick_scale[tick_idx, GLOBAL].to(h.dtype)
            s_refine = cp.tick_scale[tick_idx, REFINE].to(h.dtype)

        if check_empty and not bool(local_mask.any()):
            d_local = torch.zeros_like(h)
        else:
            d_local, _ = local_op(
                u_local,
                tick=tick,
                selected_mask=local_mask,
                cache=None,
                use_cache=False,
                check_empty=check_empty,
                record_traj=False,
            )
            d_local = d_local * s_local

        if use_kv_banks:
            for wb in write_banks_now:
                k_b, v_b, _ = global_op.write_kv(u_global, cache=None, use_cache=False)
                bank_kv[wb] = (k_b, v_b)
                bank_written[wb] = True

            if cp.continuous_depth:
                read_bank = None
                for b_idx in range(len(bank_written)):
                    if bank_written[b_idx]:
                        read_bank = b_idx
            else:
                read_bank = cp.kv_bank_for_tick(tick)

            if read_bank is None or bank_kv[read_bank] is None:
                d_global = torch.zeros_like(h)
            elif check_empty and not bool(global_mask.any()):
                d_global = torch.zeros_like(h)
            else:
                k_full, v_full = bank_kv[read_bank]  # type: ignore[misc]
                d_global = global_op.attend_with_kv(
                    u_global,
                    k_full,
                    v_full,
                    tick=tick,
                    past_len=bank_past_len,
                    selected_mask=global_mask,
                    check_empty=check_empty,
                ) * s_global
        else:
            if check_empty and not bool(global_mask.any()):
                d_global = torch.zeros_like(h)
            else:
                d_global, _ = global_op(
                    u_global,
                    tick=tick,
                    selected_mask=global_mask,
                    cache=None,
                    use_cache=False,
                    check_empty=check_empty,
                )
                d_global = d_global * s_global

        d_refine = refine_op(
            u_refine,
            selected_mask=refine_mask,
            check_empty=check_empty,
        ) * s_refine

        delta = d_local + d_global + d_refine

        if cp.tick_modulator is not None:
            delta = cp.tick_modulator.apply_out(delta, prev_op, tick)
            delta = delta * (alive & ~commit_now).to(delta.dtype).unsqueeze(-1)

        if cp.taps is not None:
            delta, taps_state = cp.taps.apply(
                delta, taps_state, tick=tick, alive_mask=(alive & ~commit_now)
            )

        active_step_mask = alive & (~commit_now)

        if tether_mode == "qmpff_radial":
            eff_delta = apply_qmpff_damping(delta, h, h0, tether_param, mode="radial")
        elif tether_mode == "qmpff_total":
            eff_delta = apply_qmpff_damping(delta, h, h0, tether_param, mode="total")
        elif tether_mode == "spring_linear":
            spring_pull = float(tether_param) * (h.float() - h0.float())
            eff_delta = torch.where(
                active_step_mask.unsqueeze(-1),
                delta.float() - spring_pull,
                torch.zeros_like(delta.float()),
            ).to(delta.dtype)
        else:
            eff_delta = delta

        h = h + (eff_delta * step_ratio if cp.ode_step_scaling else eff_delta)

        if tether_mode == "cap_per_tick":
            h_capped = apply_penne_cap(h, h0, tether_param)
            h = torch.where(active_step_mask.unsqueeze(-1), h_capped, h)

        if residual_ratio is not None:
            d_rms = eff_delta.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
            h_rms = h.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
            residual_ratio = torch.log((d_rms + 1e-4) / (h_rms + 1e-4))

        op_onehot = F.one_hot(op, num_classes=4).float()
        alive_mask_f = alive.float().unsqueeze(-1)
        exec_counts = exec_counts + op_onehot[..., :3] * alive_mask_f
        if op_depths is not None:
            op_depths = op_depths + op_onehot[..., :3] * (alive_mask_f * ds_val)
        prev_op = torch.where(alive.unsqueeze(-1), op_onehot, prev_op)
        alive = alive & (~commit_now)

        if record_traj:
            disp = (h - h0).float().norm(dim=-1)
            hn = h.float().norm(dim=-1)
            traj_records.append(
                {
                    "tick": tick,
                    "alive_frac": float(alive.float().mean().item()),
                    "disp_abs_mean": float(disp.mean().item()),
                    "disp_abs_p95": float(torch.quantile(disp.reshape(-1), 0.95).item()),
                    "disp_rel_mean": float((disp / h0_norms).mean().item()),  # type: ignore[operator]
                    "disp_rel_p95": float(torch.quantile((disp / h0_norms).reshape(-1), 0.95).item()),  # type: ignore[operator]
                    "norm_rel_mean": float((hn / h0_norms).mean().item()),  # type: ignore[operator]
                    "norm_rel_p95": float(torch.quantile((hn / h0_norms).reshape(-1), 0.95).item()),  # type: ignore[operator]
                }
            )

    logits = cp.embed.project_logits(cp.final_norm(h))
    res: dict[str, Any] = {"logits": logits}
    if record_traj:
        res["traj"] = traj_records
    if return_states:
        res["h0"] = h0
        res["final_hidden"] = h
    return res


@torch.no_grad()
def evaluate_condition(
    cp: Any,
    encoded: dict[str, torch.Tensor],
    *,
    K: int,
    tether_mode: str = "none",
    tether_param: float = 0.0,
) -> dict[str, Any]:
    """Run the 5-domain eval for a single (K, tether_mode, tether_param) setting."""
    nlls, accs = [], []
    dom_ppls: dict[str, float] = {}
    for name, ids in encoded.items():
        x, y = ids[:, :-1], ids[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = forward_penne_tether(
                cp,
                x,
                active_max_ticks=K,
                tether_mode=tether_mode,
                tether_param=tether_param,
            )
        nll, ppl, acc = metrics_from_logits(out["logits"], y)
        nlls.append(nll)
        accs.append(acc)
        dom_ppls[name] = round(ppl, 2)
    mean_nll = sum(nlls) / len(nlls)
    mean_acc = sum(accs) / len(accs)
    return {
        "nll": round(mean_nll, 4),
        "ppl": round(math.exp(min(mean_nll, 20.0)), 2),
        "acc_pct": round(mean_acc * 100.0, 2),
        "domains": dom_ppls,
    }


def print_comparison_table(label: str, model_res: dict[str, Any]) -> None:
    """Print crisp comparison tables for a model across K=16, 20, 32, 48, 64."""
    r16_p95 = model_res["R_16"]["p95"]
    r16_mean = model_res["R_16"]["mean"]
    print(f"\n=== Summary Table: {label} (R_16 p95={r16_p95:.3f}, mean={r16_mean:.3f}) ===", flush=True)
    header = f"{'Method':28s} | " + " | ".join(f"{'K=' + str(k):>12s}" for k in DEPTHS)
    print(header, flush=True)
    print("-" * len(header), flush=True)

    def _fmt_row(title: str, series: dict[str, dict[str, Any]]) -> None:
        cells = []
        for k in DEPTHS:
            rec = series[str(k)]
            cells.append(f"{rec['ppl']:6.2f}/{rec['acc_pct']:4.1f}%")
        print(f"{title:28s} | " + " | ".join(f"{c:>12s}" for c in cells), flush=True)

    _fmt_row("Stock (no tether)", model_res["diagnostic"]["stock"])
    for mult in METHOD_A_MULTS:
        _fmt_row(f"A:cap_tick ({mult:.2f}*R16)", model_res["method_a_per_tick"][f"{mult:.2f}x"])
    for mult in METHOD_A_MULTS:
        _fmt_row(f"A:cap_final ({mult:.2f}*R16)", model_res["method_a_final_only"][f"{mult:.2f}x"])
    for mult in METHOD_B_MULTS:
        _fmt_row(f"B:qmpff_rad ({mult:.2f}*R16)", model_res["method_b_radial"][f"{mult:.2f}x"])
    for mult in METHOD_B_MULTS:
        _fmt_row(f"B:qmpff_tot ({mult:.2f}*R16)", model_res["method_b_total"][f"{mult:.2f}x"])
    for ks in METHOD_C_KS:
        _fmt_row(f"C:spring (ks={ks:.2f})", model_res["method_c_spring"][f"{ks:.2f}"])


@torch.no_grad()
def run_model_experiment(label: str, path: str) -> dict[str, Any]:
    print(f"\n==================== {label} ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    hf = CounterpointHFForCausalLM.from_pretrained(path).to(device="cuda", dtype=torch.bfloat16).eval()
    cp = hf.vm
    encoded = {k: tok(v, return_tensors="pt")["input_ids"].cuda() for k, v in DOMAIN_TEXTS.items()}

    # Sanity check: forward_penne_tether(..., tether_mode="none") == cp(...)
    x0 = next(iter(encoded.values()))[:, :-1]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ref_out = cp(x0, compute_price=0.0, noise_scale=0.0, use_balance_bias=False, active_max_ticks=16)
        chk_out = forward_penne_tether(cp, x0, active_max_ticks=16, tether_mode="none")
    max_diff = float((ref_out["logits"].float() - chk_out["logits"].float()).abs().max().item())
    print(f"  [Sanity] stock vs forward_penne_tether('none') max |diff| = {max_diff:.2e}", flush=True)
    if max_diff > 1e-2:
        raise RuntimeError(f"Mismatch between CounterpointLM.forward and forward_penne_tether: {max_diff}")

    # 1. Diagnostic across K in [16, 20, 32, 48, 64]
    stock_metrics: dict[str, Any] = {}
    trajectories: dict[str, Any] = {}
    saved_states: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    r16_disps: list[torch.Tensor] = []

    for K in DEPTHS:
        nlls, accs, dom_ppls = [], [], {}
        dom_trajs: dict[str, list[dict[str, float]]] = {}
        saved_states[K] = {}
        disp_k_all: list[torch.Tensor] = []
        rel_disp_k_all: list[torch.Tensor] = []
        rel_norm_k_all: list[torch.Tensor] = []

        for name, ids in encoded.items():
            x, y = ids[:, :-1], ids[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = forward_penne_tether(
                    cp,
                    x,
                    active_max_ticks=K,
                    tether_mode="none",
                    record_traj=True,
                    return_states=True,
                )
            nll, ppl, acc = metrics_from_logits(out["logits"], y)
            nlls.append(nll)
            accs.append(acc)
            dom_ppls[name] = round(ppl, 2)
            dom_trajs[name] = out["traj"]

            h0 = out["h0"]
            hf_state = out["final_hidden"]
            saved_states[K][name] = (h0, hf_state, y)

            d_vec = (hf_state - h0).float().norm(dim=-1).reshape(-1)
            h0_n = h0.float().norm(dim=-1).clamp_min(1e-6).reshape(-1)
            hf_n = hf_state.float().norm(dim=-1).reshape(-1)
            disp_k_all.append(d_vec)
            rel_disp_k_all.append(d_vec / h0_n)
            rel_norm_k_all.append(hf_n / h0_n)
            if K == 16:
                r16_disps.append(d_vec)

        mean_nll = sum(nlls) / len(nlls)
        mean_acc = sum(accs) / len(accs)
        cat_disp = torch.cat(disp_k_all, dim=0)
        cat_rel_disp = torch.cat(rel_disp_k_all, dim=0)
        cat_rel_norm = torch.cat(rel_norm_k_all, dim=0)
        rec = {
            "nll": round(mean_nll, 4),
            "ppl": round(math.exp(min(mean_nll, 20.0)), 2),
            "acc_pct": round(mean_acc * 100.0, 2),
            "domains": dom_ppls,
            "terminal_disp_abs_mean": round(float(cat_disp.mean().item()), 4),
            "terminal_disp_abs_p95": round(float(torch.quantile(cat_disp, 0.95).item()), 4),
            "terminal_disp_rel_mean": round(float(cat_rel_disp.mean().item()), 4),
            "terminal_disp_rel_p95": round(float(torch.quantile(cat_rel_disp, 0.95).item()), 4),
            "terminal_norm_rel_mean": round(float(cat_rel_norm.mean().item()), 4),
            "terminal_norm_rel_p95": round(float(torch.quantile(cat_rel_norm, 0.95).item()), 4),
        }
        stock_metrics[str(K)] = rec

        # Aggregate per-tick trajectory mean across the 5 domains
        agg_traj: list[dict[str, float]] = []
        for t_idx in range(K):
            row: dict[str, float] = {"tick": t_idx}
            for key in (
                "alive_frac",
                "disp_abs_mean",
                "disp_abs_p95",
                "disp_rel_mean",
                "disp_rel_p95",
                "norm_rel_mean",
                "norm_rel_p95",
            ):
                row[key] = round(
                    sum(dom_trajs[d][t_idx][key] for d in encoded) / len(encoded), 4
                )
            agg_traj.append(row)
        trajectories[str(K)] = {"mean_across_domains": agg_traj, "per_domain": dom_trajs}

        print(
            f"  [Diag K={K:2d}] PPL={rec['ppl']:6.2f} Acc={rec['acc_pct']:5.2f}% | "
            f"||h_K-h_0||/||h_0||={rec['terminal_disp_rel_mean']:.3f} (p95={rec['terminal_disp_rel_p95']:.3f}) | "
            f"||h_K||/||h_0||={rec['terminal_norm_rel_mean']:.3f} (p95={rec['terminal_norm_rel_p95']:.3f})",
            flush=True,
        )

    all_r16 = torch.cat(r16_disps, dim=0)
    r16_p95 = float(torch.quantile(all_r16, 0.95).item())
    r16_mean = float(all_r16.mean().item())
    print(f"  [R_16] mean(||h_16 - h_0||) = {r16_mean:.4f}, p95(||h_16 - h_0||) = {r16_p95:.4f} (using p95 as R_16)", flush=True)

    # 2. Method A: Zero-Shot PENNe Displacement Cap around h_0
    #    (a) Final-tick cap (zero extra forward passes, reuses saved diagnostic h_K & h_0)
    method_a_final: dict[str, dict[str, Any]] = {}
    for mult in METHOD_A_MULTS:
        tag = f"{mult:.2f}x"
        radius = mult * r16_p95
        method_a_final[tag] = {}
        for K in DEPTHS:
            nlls, accs, dom_ppls = [], [], {}
            for name in encoded:
                h0, hf_state, y = saved_states[K][name]
                h_capped = apply_penne_cap(hf_state, h0, radius)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = cp.embed.project_logits(cp.final_norm(h_capped))
                nll, ppl, acc = metrics_from_logits(logits, y)
                nlls.append(nll)
                accs.append(acc)
                dom_ppls[name] = round(ppl, 2)
            mean_nll = sum(nlls) / len(nlls)
            mean_acc = sum(accs) / len(accs)
            method_a_final[tag][str(K)] = {
                "nll": round(mean_nll, 4),
                "ppl": round(math.exp(min(mean_nll, 20.0)), 2),
                "acc_pct": round(mean_acc * 100.0, 2),
                "domains": dom_ppls,
            }
        print(
            f"  [Method A final  R={mult:.2f}*R16={radius:6.2f}] "
            + " ".join(f"K={k}:{method_a_final[tag][str(k)]['ppl']:.2f}" for k in DEPTHS),
            flush=True,
        )

    del saved_states

    #    (b) Per-tick cap
    method_a_tick: dict[str, dict[str, Any]] = {}
    for mult in METHOD_A_MULTS:
        tag = f"{mult:.2f}x"
        radius = mult * r16_p95
        method_a_tick[tag] = {}
        for K in DEPTHS:
            method_a_tick[tag][str(K)] = evaluate_condition(
                cp, encoded, K=K, tether_mode="cap_per_tick", tether_param=radius
            )
        print(
            f"  [Method A tick   R={mult:.2f}*R16={radius:6.2f}] "
            + " ".join(f"K={k}:{method_a_tick[tag][str(k)]['ppl']:.2f}" for k in DEPTHS),
            flush=True,
        )

    # 3. Method B: Zero-Shot QMPFF Anharmonic Velocity Damping (radial outward & total step)
    method_b_radial: dict[str, dict[str, Any]] = {}
    method_b_total: dict[str, dict[str, Any]] = {}
    for mult in METHOD_B_MULTS:
        tag = f"{mult:.2f}x"
        t_rad = mult * r16_p95
        method_b_radial[tag] = {}
        method_b_total[tag] = {}
        for K in DEPTHS:
            method_b_radial[tag][str(K)] = evaluate_condition(
                cp, encoded, K=K, tether_mode="qmpff_radial", tether_param=t_rad
            )
            method_b_total[tag][str(K)] = evaluate_condition(
                cp, encoded, K=K, tether_mode="qmpff_total", tether_param=t_rad
            )
        print(
            f"  [Method B radial t={mult:.2f}*R16={t_rad:6.2f}] "
            + " ".join(f"K={k}:{method_b_radial[tag][str(k)]['ppl']:.2f}" for k in DEPTHS),
            flush=True,
        )
        print(
            f"  [Method B total  t={mult:.2f}*R16={t_rad:6.2f}] "
            + " ".join(f"K={k}:{method_b_total[tag][str(k)]['ppl']:.2f}" for k in DEPTHS),
            flush=True,
        )

    # 4. Method C: Zero-Shot Linear Restoring Spring Pull Toward h_0
    method_c_spring: dict[str, dict[str, Any]] = {}
    for ks in METHOD_C_KS:
        tag = f"{ks:.2f}"
        method_c_spring[tag] = {}
        for K in DEPTHS:
            method_c_spring[tag][str(K)] = evaluate_condition(
                cp, encoded, K=K, tether_mode="spring_linear", tether_param=ks
            )
        print(
            f"  [Method C spring ks={ks:.2f}]             "
            + " ".join(f"K={k}:{method_c_spring[tag][str(k)]['ppl']:.2f}" for k in DEPTHS),
            flush=True,
        )

    model_res = {
        "model_path": path,
        "R_16": {
            "mean": round(r16_mean, 4),
            "p95": round(r16_p95, 4),
            "used_for_sweeps": "p95",
        },
        "diagnostic": {
            "stock": stock_metrics,
            "trajectories": trajectories,
        },
        "method_a_per_tick": method_a_tick,
        "method_a_final_only": method_a_final,
        "method_b_radial": method_b_radial,
        "method_b_total": method_b_total,
        "method_c_spring": method_c_spring,
    }
    print_comparison_table(label, model_res)

    del hf, cp
    torch.cuda.empty_cache()
    return model_res


def main() -> None:
    t0 = time.time()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "meta": {
            "depths": list(DEPTHS),
            "method_a_multipliers": list(METHOD_A_MULTS),
            "method_b_multipliers": list(METHOD_B_MULTS),
            "method_c_ks": list(METHOD_C_KS),
            "domains": list(DOMAIN_TEXTS.keys()),
        },
        "models": {},
    }
    for label, path in MODELS:
        results["models"][label] = run_model_experiment(label, path)

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved PENNe/QMPFF tether experiment results to {OUT_PATH} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
