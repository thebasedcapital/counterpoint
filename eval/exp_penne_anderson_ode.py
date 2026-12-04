"""PENNe Anderson Acceleration (arXiv:2612.04288 Eq. 4 / Table S1) & Zero-Shot Residual-Norm Halting on Counterpoint v7.

Evaluates `hf_base_v7` and `hf_instruct_v7` with ZERO retraining on the 5-domain benchmark
(`prose`, `code`, `math`, `retrieval`, `chat` from `eval.exp_loopcd_quant.DOMAIN_TEXTS`):
  1. Stock baselines at K in [8, 10, 12, 16, 20, 32].
  2. Per-tick relative step residual r_k = ||h_{k+1} - h_k|| / (||h_k|| + 1e-6) across ticks 0..K-1
     (mean/min/max per tick and per core).
  3. Method A: Global Anderson Acceleration (m in [2, 4], beta in [0.5, 0.8, 1.0], reg=1e-4)
     at K in [8, 10, 12, 16].
  4. Method B: Intra-Core Anderson Acceleration (reset history when core c(k) changes)
     at K in [8, 12, 16, 20, 32].
  5. Method C: Zero-Shot Residual-Norm Adaptive Halting (halt at tick k >= 6 if r_k < eps)
     for eps in [0.05, 0.10, 0.15, 0.20, 0.30] at K=16.

Saves structured JSON results to `/home/dell/Projects/counterpoint/runs/exp_penne_anderson_ode.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from counterpoint.hf_export import CounterpointHFForCausalLM
from counterpoint.model import CounterpointLM
from counterpoint.scheduler import COMMIT, GLOBAL, LOCAL, REFINE
from eval.exp_loopcd_quant import DOMAIN_TEXTS, metrics_from_logits

DEFAULT_MODELS: list[tuple[str, str]] = [
    ("hf_base_v7", "/home/dell/data/counterpoint/hf_models/hf_base_v7"),
    ("hf_instruct_v7", "/home/dell/data/counterpoint/hf_models/hf_instruct_v7"),
]
DEFAULT_OUTPUT = "/home/dell/Projects/counterpoint/runs/exp_penne_anderson_ode.json"

STOCK_KS = (8, 10, 12, 16, 20, 32)
METHOD_A_KS = (8, 10, 12, 16)
METHOD_B_KS = (8, 12, 16, 20, 32)
AA_DEPTHS = (2, 4)
AA_BETAS = (0.5, 0.8, 1.0)
AA_REG = 1e-4
METHOD_C_K = 16
METHOD_C_MIN_TICK = 6
METHOD_C_EPSILONS = (0.05, 0.10, 0.15, 0.20, 0.30)


class AndersonAccelerator:
    """Per-token Type-II Anderson Acceleration in difference form with Tikhonov regularization."""

    def __init__(self, m: int, beta: float, reg: float = 1e-4) -> None:
        if m < 1:
            raise ValueError(f"Anderson mixing depth m must be >= 1, got {m}")
        self.m = int(m)
        self.beta = float(beta)
        self.reg = float(reg)
        self.prev_x: torch.Tensor | None = None
        self.prev_f: torch.Tensor | None = None
        self.dx_hist: list[torch.Tensor] = []
        self.df_hist: list[torch.Tensor] = []

    def reset(self) -> None:
        self.prev_x = None
        self.prev_f = None
        self.dx_hist.clear()
        self.df_hist.clear()

    def step(self, x_k: torch.Tensor, f_k: torch.Tensor) -> torch.Tensor:
        """Return accelerated next state from current state x_k and residual f_k = G(x_k) - x_k."""
        orig_dtype = x_k.dtype
        orig_shape = x_k.shape
        d_model = orig_shape[-1]

        xk = x_k.detach().float().reshape(-1, d_model)
        fk = f_k.detach().float().reshape(-1, d_model)

        if self.prev_x is None or self.prev_f is None:
            self.prev_x = xk
            self.prev_f = fk
            return (xk + fk).view(orig_shape).to(orig_dtype)

        dx = xk - self.prev_x
        df = fk - self.prev_f
        self.prev_x = xk
        self.prev_f = fk

        self.dx_hist.append(dx)
        self.df_hist.append(df)
        if len(self.df_hist) > self.m:
            self.dx_hist.pop(0)
            self.df_hist.pop(0)

        mk = len(self.df_hist)
        dX = torch.stack(self.dx_hist, dim=-1)  # [N, D, mk]
        dF = torch.stack(self.df_hist, dim=-1)  # [N, D, mk]

        with torch.amp.autocast(device_type=xk.device.type, enabled=False):
            gram = torch.bmm(dF.transpose(1, 2), dF).float()  # [N, mk, mk]
            eye = torch.eye(mk, device=xk.device, dtype=torch.float32).unsqueeze(0)
            gram = gram + self.reg * eye
            rhs = torch.bmm(dF.transpose(1, 2), fk.unsqueeze(-1)).float()  # [N, mk, 1]
            gamma = torch.linalg.solve(gram, rhs)  # [N, mk, 1]

            x_bar = xk - torch.bmm(dX, gamma).squeeze(-1)
            f_bar = fk - torch.bmm(dF, gamma).squeeze(-1)
            x_next = x_bar + self.beta * f_bar
        return x_next.view(orig_shape).to(orig_dtype)


@torch.no_grad()
def forward_with_penne(
    cp: CounterpointLM,
    input_ids: torch.Tensor,
    *,
    active_max_ticks: int,
    aa_mode: str = "none",
    aa_m: int = 2,
    aa_beta: float = 1.0,
    aa_reg: float = 1e-4,
    res_halt_eps: float | None = None,
    res_halt_min_tick: int = 6,
    collect_residuals: bool = False,
) -> dict[str, Any]:
    """Mirror CounterpointLM.forward eval ODE tick loop with optional PENNe AA & residual halting."""
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape [B, T]")
    if aa_mode not in ("none", "global", "intracore"):
        raise ValueError(f"Unsupported aa_mode: {aa_mode}")

    B, T = input_ids.shape
    device = input_ids.device
    num_ticks = int(active_max_ticks)
    if num_ticks < 1:
        raise ValueError("active_max_ticks must be >= 1")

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

    sparse_eval = not torch.is_grad_enabled()
    check_empty = sparse_eval and T > 1

    aa = AndersonAccelerator(m=aa_m, beta=aa_beta, reg=aa_reg) if aa_mode != "none" else None
    prev_core: int | None = None

    alive_trace: list[torch.Tensor] = []
    tick_residuals: list[dict[str, Any]] = []

    for tick in range(num_ticks):
        if check_empty and not bool(alive.any()):
            if collect_residuals:
                s_val = s_vals[tick]
                ds_val = ds_vals[tick]
                s_mid = s_val - 0.5 * ds_val
                core = cp.core_of_depth(s_mid) if cp.continuous_depth else cp.core_of_tick(tick)
                tick_residuals.append(
                    {
                        "tick": tick,
                        "core": int(core),
                        "active_vals": torch.empty(0, dtype=torch.float32),
                        "all_vals": torch.zeros(B * T, dtype=torch.float32),
                        "active_count": 0,
                        "total_count": B * T,
                    }
                )
            break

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
        active_update = alive & (~commit_now)

        h_in = cp.tick_modulator.apply_in(h, prev_op, tick) if cp.tick_modulator is not None else h
        if cp.molo_h0_reinject and tick > 0 and h0_anchor is not None and cp.molo_in_norm is not None:
            h_in = cp.molo_in_norm(h_in) + cp.molo_reinject_gate.to(h_in.dtype) * h0_anchor  # type: ignore[union-attr]
        elif h0_anchor is not None and tick > 0 and cp.h0_recall is not None:
            h_in = h_in + cp.h0_recall[tick_idx].to(h_in.dtype) * h0_anchor

        if cp.continuous_depth and s_tensor is not None:
            if cp.decoupled_op_clocks and op_depths is not None:
                u_local = cp.local_norm(h_in, s_tensor, op_depths[..., LOCAL])  # type: ignore[call-arg]
                u_global = cp.global_norm(h_in, s_tensor, op_depths[..., GLOBAL])  # type: ignore[call-arg]
                u_refine = cp.refine_norm(h_in, s_tensor, op_depths[..., REFINE])  # type: ignore[call-arg]
            else:
                u_local = cp.local_norm(h_in, s_tensor)  # type: ignore[call-arg]
                u_global = cp.global_norm(h_in, s_tensor)  # type: ignore[call-arg]
                u_refine = cp.refine_norm(h_in, s_tensor)  # type: ignore[call-arg]
            scales = cp.depth_scale(s_tensor).to(h.dtype)  # type: ignore[misc]
            s_local = scales[LOCAL]
            s_global = scales[GLOBAL]
            s_refine = scales[REFINE]
        else:
            u_local = cp.local_norm(h_in, tick)
            u_global = cp.global_norm(h_in, tick)
            u_refine = cp.refine_norm(h_in, tick)
            s_local = cp.tick_scale[tick_idx, LOCAL].to(h.dtype)  # type: ignore[index]
            s_global = cp.tick_scale[tick_idx, GLOBAL].to(h.dtype)  # type: ignore[index]
            s_refine = cp.tick_scale[tick_idx, REFINE].to(h.dtype)  # type: ignore[index]

        if check_empty and not bool(local_mask.any()):
            d_local = torch.zeros_like(h)
        else:
            d_local, _ = local_op(
                u_local,
                tick=tick,
                selected_mask=local_mask if sparse_eval else None,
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
            elif sparse_eval and check_empty and not bool(global_mask.any()):
                d_global = torch.zeros_like(h)
            else:
                k_full, v_full = bank_kv[read_bank]  # type: ignore[misc]
                d_global = (
                    global_op.attend_with_kv(
                        u_global,
                        k_full,
                        v_full,
                        tick=tick,
                        past_len=bank_past_len,
                        selected_mask=global_mask if sparse_eval else None,
                        check_empty=check_empty,
                    )
                    * s_global
                )
        else:
            if check_empty and not bool(global_mask.any()):
                d_global = torch.zeros_like(h)
            else:
                d_global, _ = global_op(
                    u_global,
                    tick=tick,
                    selected_mask=global_mask if sparse_eval else None,
                    cache=None,
                    use_cache=False,
                    check_empty=check_empty,
                )
                d_global = d_global * s_global

        d_refine = (
            refine_op(
                u_refine,
                selected_mask=refine_mask if sparse_eval else None,
                check_empty=check_empty,
            )
            * s_refine
        )

        delta = d_local + d_global + d_refine

        if cp.tick_modulator is not None:
            delta = cp.tick_modulator.apply_out(delta, prev_op, tick)
            if sparse_eval:
                delta = delta * active_update.to(delta.dtype).unsqueeze(-1)

        if cp.taps is not None:
            delta, taps_state = cp.taps.apply(delta, taps_state, tick=tick, alive_mask=active_update)

        h_prev = h
        delta_eff = delta * step_ratio if cp.ode_step_scaling else delta
        h_euler = h_prev + delta_eff

        diff_norm = (h_euler.detach().float() - h_prev.detach().float()).norm(dim=-1)
        h_norm = h_prev.detach().float().norm(dim=-1)
        rel_res = diff_norm / (h_norm + 1e-6)

        if collect_residuals:
            tick_residuals.append(
                {
                    "tick": tick,
                    "core": int(core),
                    "active_vals": rel_res[active_update].detach().cpu(),
                    "all_vals": rel_res.reshape(-1).detach().cpu(),
                    "active_count": int(active_update.sum().item()),
                    "total_count": B * T,
                }
            )

        if aa is not None:
            if aa_mode == "intracore" and (prev_core is None or core != prev_core):
                aa.reset()
            prev_core = core
            h_aa = aa.step(h_prev, delta_eff)
            h = torch.where(active_update.unsqueeze(-1), h_aa, h_prev)
        else:
            h = h_euler

        res_halt = torch.zeros_like(commit_now)
        if res_halt_eps is not None and tick >= res_halt_min_tick:
            res_halt = active_update & (rel_res < float(res_halt_eps))

        if residual_ratio is not None:
            d_rms = delta.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
            h_rms = h.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
            residual_ratio = torch.log((d_rms + 1e-4) / (h_rms + 1e-4))

        op_onehot = F.one_hot(op, num_classes=4).float()
        alive_mask_f = alive.float().unsqueeze(-1)
        exec_counts = exec_counts + op_onehot[..., :3] * alive_mask_f
        if op_depths is not None:
            op_depths = op_depths + op_onehot[..., :3] * (alive_mask_f * ds_val)
        prev_op = torch.where(alive.unsqueeze(-1), op_onehot, prev_op)

        alive_trace.append(alive.detach())
        halt_now = commit_now | res_halt
        alive = alive & (~halt_now)

    logits = cp.embed.project_logits(cp.final_norm(h))
    alive_stack = torch.stack(alive_trace, dim=0)  # [ticks_run, B, T]
    mean_alive_ticks = float(alive_stack.float().sum(dim=0).mean().item())
    mean_exec_ops = float(exec_counts.sum(dim=-1).mean().item())
    return {
        "logits": logits,
        "mean_alive_ticks": mean_alive_ticks,
        "mean_exec_ops": mean_exec_ops,
        "tick_residuals": tick_residuals,
    }


def _summarize_residuals(
    per_domain_tick_res: list[list[dict[str, Any]]],
    K: int,
    num_cores: int,
) -> dict[str, Any]:
    """Aggregate per-tick and per-core relative step residual stats across all 5 domains."""
    per_tick: list[dict[str, Any]] = []
    core_buckets: dict[int, list[torch.Tensor]] = {c: [] for c in range(num_cores)}

    for t in range(K):
        act_chunks: list[torch.Tensor] = []
        all_chunks: list[torch.Tensor] = []
        core_id: int | None = None
        total_cnt = 0
        act_cnt = 0
        for dom_list in per_domain_tick_res:
            if t >= len(dom_list):
                continue
            entry = dom_list[t]
            core_id = entry["core"]
            act_cnt += entry["active_count"]
            total_cnt += entry["total_count"]
            all_chunks.append(entry["all_vals"])
            if entry["active_vals"].numel() > 0:
                act_chunks.append(entry["active_vals"])
                core_buckets[core_id].append(entry["active_vals"])

        if act_chunks:
            act_cat = torch.cat(act_chunks)
            act_mean = round(float(act_cat.mean().item()), 6)
            act_min = round(float(act_cat.min().item()), 6)
            act_max = round(float(act_cat.max().item()), 6)
        else:
            act_mean = act_min = act_max = None

        if all_chunks:
            all_cat = torch.cat(all_chunks)
            all_mean = round(float(all_cat.mean().item()), 6)
            all_min = round(float(all_cat.min().item()), 6)
            all_max = round(float(all_cat.max().item()), 6)
        else:
            all_mean = all_min = all_max = None

        per_tick.append(
            {
                "tick": t,
                "core": core_id,
                "active_count": act_cnt,
                "total_count": total_cnt,
                "active_frac": round(act_cnt / max(total_cnt, 1), 4),
                "active_mean": act_mean,
                "active_min": act_min,
                "active_max": act_max,
                "all_mean": all_mean,
                "all_min": all_min,
                "all_max": all_max,
            }
        )

    per_core: dict[str, Any] = {}
    for c in range(num_cores):
        if core_buckets[c]:
            cat = torch.cat(core_buckets[c])
            per_core[str(c)] = {
                "count": int(cat.numel()),
                "mean": round(float(cat.mean().item()), 6),
                "min": round(float(cat.min().item()), 6),
                "max": round(float(cat.max().item()), 6),
            }
        else:
            per_core[str(c)] = {"count": 0, "mean": None, "min": None, "max": None}

    return {"per_tick": per_tick, "per_core": per_core}


@torch.no_grad()
def eval_5domains(
    cp: CounterpointLM,
    encoded: dict[str, torch.Tensor],
    *,
    K: int,
    aa_mode: str = "none",
    aa_m: int = 2,
    aa_beta: float = 1.0,
    aa_reg: float = 1e-4,
    res_halt_eps: float | None = None,
    res_halt_min_tick: int = 6,
    collect_residuals: bool = False,
) -> dict[str, Any]:
    """Evaluate a configuration across all 5 domains using audit_135m_v7 metrics."""
    nlls: list[float] = []
    accs: list[float] = []
    alive_ticks_l: list[float] = []
    exec_ops_l: list[float] = []
    domains: dict[str, Any] = {}
    per_domain_tick_res: list[list[dict[str, Any]]] = []

    for name, ids in encoded.items():
        x, y = ids[:, :-1], ids[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = forward_with_penne(
                cp,
                x,
                active_max_ticks=K,
                aa_mode=aa_mode,
                aa_m=aa_m,
                aa_beta=aa_beta,
                aa_reg=aa_reg,
                res_halt_eps=res_halt_eps,
                res_halt_min_tick=res_halt_min_tick,
                collect_residuals=collect_residuals,
            )
        nll, ppl, acc = metrics_from_logits(out["logits"], y)
        nlls.append(nll)
        accs.append(acc)
        alive_ticks_l.append(out["mean_alive_ticks"])
        exec_ops_l.append(out["mean_exec_ops"])
        domains[name] = {
            "nll": round(nll, 4),
            "ppl": round(ppl, 2),
            "acc_pct": round(acc * 100.0, 2),
            "alive_ticks": round(out["mean_alive_ticks"], 3),
            "exec_ops": round(out["mean_exec_ops"], 3),
        }
        if collect_residuals:
            per_domain_tick_res.append(out["tick_residuals"])

    mean_nll = sum(nlls) / len(nlls)
    mean_ppl = math.exp(min(mean_nll, 20.0))
    mean_acc_pct = (sum(accs) / len(accs)) * 100.0
    res: dict[str, Any] = {
        "nll": round(mean_nll, 4),
        "ppl": round(mean_ppl, 2),
        "acc_pct": round(mean_acc_pct, 2),
        "mean_alive_ticks": round(sum(alive_ticks_l) / len(alive_ticks_l), 3),
        "mean_exec_ops": round(sum(exec_ops_l) / len(exec_ops_l), 3),
        "domains": domains,
    }
    if collect_residuals:
        res["residuals"] = _summarize_residuals(per_domain_tick_res, K, cp.num_cores)
    return res


@torch.no_grad()
def evaluate_model(label: str, path: str, device: str, reg: float) -> dict[str, Any]:
    print(f"\n==================== {label} ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    hf = CounterpointHFForCausalLM.from_pretrained(path).to(device=device, dtype=torch.bfloat16).eval()
    cp: CounterpointLM = hf.vm
    encoded = {k: tok(v, return_tensors="pt")["input_ids"].to(device) for k, v in DOMAIN_TEXTS.items()}

    # Sanity check: verify mirrored forward matches stock CounterpointLM.forward at K=16
    first_dom, first_ids = next(iter(encoded.items()))
    x_chk = first_ids[:, :-1]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ref_out = cp(x_chk, compute_price=0.0, noise_scale=0.0, use_balance_bias=False, active_max_ticks=16)
        mir_out = forward_with_penne(cp, x_chk, active_max_ticks=16, aa_mode="none")
    max_logit_diff = float((ref_out["logits"].float() - mir_out["logits"].float()).abs().max().item())
    print(f"  [Equivalence Check vs stock forward @ K=16 ({first_dom})] max_abs_logit_diff={max_logit_diff:.2e}", flush=True)

    # 1 & 2. Stock Baselines + Per-Tick / Per-Core Step Residuals
    print("\n  --- 1 & 2. Stock Baselines & Relative Step Residuals ---", flush=True)
    stock_baselines: dict[str, Any] = {}
    step_residuals: dict[str, Any] = {}
    for K in STOCK_KS:
        rec = eval_5domains(cp, encoded, K=K, aa_mode="none", collect_residuals=True)
        res_summary = rec.pop("residuals")
        stock_baselines[str(K)] = rec
        step_residuals[str(K)] = res_summary
        dom_str = {d: v["ppl"] for d, v in rec["domains"].items()}
        print(
            f"  [Stock K={K:2d}] NLL={rec['nll']:.4f} PPL={rec['ppl']:6.2f} Acc={rec['acc_pct']:5.2f}% "
            f"Ticks={rec['mean_alive_ticks']:5.2f} | {dom_str}",
            flush=True,
        )

    print("\n  --- Per-Core Residuals @ K=16 (active tokens) ---", flush=True)
    for c_str, c_stats in step_residuals["16"]["per_core"].items():
        print(
            f"    Core {c_str}: mean={c_stats['mean']} min={c_stats['min']} max={c_stats['max']} (n={c_stats['count']})",
            flush=True,
        )
    print("  --- Per-Tick Residuals @ K=16 (active tokens) ---", flush=True)
    for t_stats in step_residuals["16"]["per_tick"]:
        print(
            f"    tick={t_stats['tick']:2d} (core={t_stats['core']}) frac={t_stats['active_frac']:.2f} "
            f"mean={t_stats['active_mean']} min={t_stats['active_min']} max={t_stats['active_max']}",
            flush=True,
        )

    # 3. Method A: Global Anderson Acceleration
    print("\n  --- 3. Method A: Global Anderson Acceleration ---", flush=True)
    method_a: dict[str, Any] = {}
    for K in METHOD_A_KS:
        base_ppl = stock_baselines[str(K)]["ppl"]
        base_acc = stock_baselines[str(K)]["acc_pct"]
        for m in AA_DEPTHS:
            for beta in AA_BETAS:
                tag = f"K={K}_m={m}_beta={beta}"
                rec = eval_5domains(cp, encoded, K=K, aa_mode="global", aa_m=m, aa_beta=beta, aa_reg=reg)
                rec["K"] = K
                rec["m"] = m
                rec["beta"] = beta
                rec["reg"] = reg
                rec["delta_ppl_vs_stock"] = round(rec["ppl"] - base_ppl, 2)
                rec["delta_acc_vs_stock"] = round(rec["acc_pct"] - base_acc, 2)
                method_a[tag] = rec
                print(
                    f"  [Method A {tag:18s}] PPL={rec['ppl']:6.2f} ({rec['delta_ppl_vs_stock']:+6.2f}) "
                    f"Acc={rec['acc_pct']:5.2f}% ({rec['delta_acc_vs_stock']:+5.2f}%) Ticks={rec['mean_alive_ticks']:5.2f}",
                    flush=True,
                )

    # 4. Method B: Intra-Core Anderson Acceleration
    print("\n  --- 4. Method B: Intra-Core Anderson Acceleration ---", flush=True)
    method_b: dict[str, Any] = {}
    for K in METHOD_B_KS:
        base_ppl = stock_baselines[str(K)]["ppl"]
        base_acc = stock_baselines[str(K)]["acc_pct"]
        for m in AA_DEPTHS:
            for beta in AA_BETAS:
                tag = f"K={K}_m={m}_beta={beta}"
                rec = eval_5domains(cp, encoded, K=K, aa_mode="intracore", aa_m=m, aa_beta=beta, aa_reg=reg)
                rec["K"] = K
                rec["m"] = m
                rec["beta"] = beta
                rec["reg"] = reg
                rec["delta_ppl_vs_stock"] = round(rec["ppl"] - base_ppl, 2)
                rec["delta_acc_vs_stock"] = round(rec["acc_pct"] - base_acc, 2)
                method_b[tag] = rec
                print(
                    f"  [Method B {tag:18s}] PPL={rec['ppl']:6.2f} ({rec['delta_ppl_vs_stock']:+6.2f}) "
                    f"Acc={rec['acc_pct']:5.2f}% ({rec['delta_acc_vs_stock']:+5.2f}%) Ticks={rec['mean_alive_ticks']:5.2f}",
                    flush=True,
                )

    # 5. Method C: Zero-Shot Residual-Norm Adaptive Halting at K=16
    print(f"\n  --- 5. Method C: Residual-Norm Halting (K={METHOD_C_K}, tick >= {METHOD_C_MIN_TICK}) ---", flush=True)
    stock16 = stock_baselines[str(METHOD_C_K)]
    method_c: dict[str, Any] = {
        "stock_reference": {
            "eps": None,
            "min_tick": METHOD_C_MIN_TICK,
            "nll": stock16["nll"],
            "ppl": stock16["ppl"],
            "acc_pct": stock16["acc_pct"],
            "mean_alive_ticks": stock16["mean_alive_ticks"],
            "mean_exec_ops": stock16["mean_exec_ops"],
            "tick_savings_pct": 0.0,
            "delta_ppl_vs_stock": 0.0,
            "delta_acc_vs_stock": 0.0,
            "domains": stock16["domains"],
        },
        "sweeps": {},
    }
    print(
        f"  [Stock  K=16 ref      ] PPL={stock16['ppl']:6.2f} Acc={stock16['acc_pct']:5.2f}% "
        f"AliveTicks={stock16['mean_alive_ticks']:5.2f} ExecOps={stock16['mean_exec_ops']:5.2f}",
        flush=True,
    )
    for eps in METHOD_C_EPSILONS:
        rec = eval_5domains(
            cp,
            encoded,
            K=METHOD_C_K,
            aa_mode="none",
            res_halt_eps=eps,
            res_halt_min_tick=METHOD_C_MIN_TICK,
        )
        rec["eps"] = eps
        rec["min_tick"] = METHOD_C_MIN_TICK
        rec["delta_ppl_vs_stock"] = round(rec["ppl"] - stock16["ppl"], 2)
        rec["delta_acc_vs_stock"] = round(rec["acc_pct"] - stock16["acc_pct"], 2)
        rec["tick_savings_pct"] = round(
            100.0 * (1.0 - rec["mean_alive_ticks"] / max(stock16["mean_alive_ticks"], 1e-6)),
            2,
        )
        method_c["sweeps"][str(eps)] = rec
        print(
            f"  [Method C eps={eps:4.2f}    ] PPL={rec['ppl']:6.2f} ({rec['delta_ppl_vs_stock']:+6.2f}) "
            f"Acc={rec['acc_pct']:5.2f}% ({rec['delta_acc_vs_stock']:+5.2f}%) "
            f"AliveTicks={rec['mean_alive_ticks']:5.2f} (-{rec['tick_savings_pct']:4.1f}%) "
            f"ExecOps={rec['mean_exec_ops']:5.2f}",
            flush=True,
        )

    model_cfg_summary = {
        "num_cores": int(cp.num_cores),
        "max_ticks": int(cp.max_ticks),
        "continuous_depth": bool(cp.continuous_depth),
        "ode_step_scaling": bool(cp.ode_step_scaling),
        "kv_write_ticks": list(cp.kv_write_ticks),
    }

    del hf, cp
    torch.cuda.empty_cache()
    return {
        "path": path,
        "model_config": model_cfg_summary,
        "equivalence_check_max_logit_diff_k16": max_logit_diff,
        "stock_baselines": stock_baselines,
        "step_residuals": step_residuals,
        "method_a_global_aa": method_a,
        "method_b_intracore_aa": method_b,
        "method_c_residual_halting": method_c,
    }


def print_summary_table(results: dict[str, Any]) -> None:
    print("\n================================================================================")
    print("SUMMARY: PENNe Anderson Acceleration & Zero-Shot Residual Halting (Counterpoint v7)")
    print("================================================================================")
    for label, mres in results["models"].items():
        print(f"\n[{label}]")
        print(
            f"  {'Method / Config':<28s} | {'K':>2s} | {'PPL':>6s} | {'dPPL':>6s} | {'Acc%':>6s} | {'dAcc':>6s} | {'Ticks':>5s}"
        )
        print("  " + "-" * 77)
        for K in STOCK_KS:
            s = mres["stock_baselines"][str(K)]
            print(
                f"  {'Stock baseline':<28s} | {K:2d} | {s['ppl']:6.2f} | {0.0:+6.2f} | "
                f"{s['acc_pct']:6.2f} | {0.0:+6.2f} | {s['mean_alive_ticks']:5.2f}"
            )
            if K in METHOD_A_KS:
                best_a = min(
                    (v for v in mres["method_a_global_aa"].values() if v["K"] == K),
                    key=lambda r: r["nll"],
                )
                cfg_a = f"Best Global AA (m={best_a['m']},b={best_a['beta']})"
                print(
                    f"  {cfg_a:<28s} | {K:2d} | {best_a['ppl']:6.2f} | {best_a['delta_ppl_vs_stock']:+6.2f} | "
                    f"{best_a['acc_pct']:6.2f} | {best_a['delta_acc_vs_stock']:+6.2f} | {best_a['mean_alive_ticks']:5.2f}"
                )
            if K in METHOD_B_KS:
                best_b = min(
                    (v for v in mres["method_b_intracore_aa"].values() if v["K"] == K),
                    key=lambda r: r["nll"],
                )
                cfg_b = f"Best IntraCore AA (m={best_b['m']},b={best_b['beta']})"
                print(
                    f"  {cfg_b:<28s} | {K:2d} | {best_b['ppl']:6.2f} | {best_b['delta_ppl_vs_stock']:+6.2f} | "
                    f"{best_b['acc_pct']:6.2f} | {best_b['delta_acc_vs_stock']:+6.2f} | {best_b['mean_alive_ticks']:5.2f}"
                )
        print("  " + "-" * 77)
        for eps_str, c in mres["method_c_residual_halting"]["sweeps"].items():
            cfg_c = f"Res-Halt eps={eps_str} (k>={METHOD_C_MIN_TICK})"
            print(
                f"  {cfg_c:<28s} | {METHOD_C_K:2d} | {c['ppl']:6.2f} | {c['delta_ppl_vs_stock']:+6.2f} | "
                f"{c['acc_pct']:6.2f} | {c['delta_acc_vs_stock']:+6.2f} | {c['mean_alive_ticks']:5.2f}"
            )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PENNe Anderson Acceleration & Residual Halting on Counterpoint v7")
    p.add_argument(
        "--models",
        nargs="+",
        default=["hf_base_v7", "hf_instruct_v7"],
        choices=[m[0] for m in DEFAULT_MODELS],
        help="Models to evaluate",
    )
    p.add_argument("--output", default=DEFAULT_OUTPUT, help="Output JSON path")
    p.add_argument("--device", default="cuda", help="Torch device (default: cuda)")
    p.add_argument("--reg", type=float, default=AA_REG, help="Tikhonov regularization (default: 1e-4)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    model_map = dict(DEFAULT_MODELS)
    out: dict[str, Any] = {
        "metadata": {
            "experiment": "penne_anderson_ode_and_residual_halting",
            "reference": "PENNe arXiv:2612.04288 Eq. 4 / Table S1",
            "device": args.device,
            "dtype": "bfloat16",
            "domains": list(DOMAIN_TEXTS.keys()),
            "stock_ks": list(STOCK_KS),
            "method_a_ks": list(METHOD_A_KS),
            "method_b_ks": list(METHOD_B_KS),
            "aa_depths": list(AA_DEPTHS),
            "aa_betas": list(AA_BETAS),
            "tikhonov_reg": args.reg,
            "method_c_k": METHOD_C_K,
            "method_c_min_tick": METHOD_C_MIN_TICK,
            "method_c_epsilons": list(METHOD_C_EPSILONS),
        },
        "models": {},
    }
    for label in args.models:
        out["models"][label] = evaluate_model(label, model_map[label], device=args.device, reg=args.reg)

    out["metadata"]["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print_summary_table(out)
    print(f"\nSaved results to {out_path} in {out['metadata']['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
