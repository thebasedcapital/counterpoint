"""MoLo / LiFT-inspired Counterpoint Experiment Lab (v14, max <= 15 runs).

Tests continuous Fourier depth s in [0, 1], ODE step-size scaling, random Dirichlet
depth grids, discrete LiFT-CE probability-geodesic path supervision, MoLo Eq. 6
Norm(h)+h0 reinjection, MoLo asymmetric shallow-read/deep-write token depth,
decoupled per-operator continuous clocks, and zero-extra-param self-speculative
coarse->fine decoding across three testbeds:
  - Track B (`pointer`): PointerToSink OOD depth extrapolation (d=1..12 / d=1..16)
  - Track C (`sudoku`):  Raw-sequence 6x6 Sudoku CSP (8K fast / 40K full)
  - Track A (`lm`):      29M DataDecide DCLM language modeling + DCG + self-spec decode
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from counterpoint.config import CounterpointConfig, OperatorConfig, SchedulerConfig
from counterpoint.model import CounterpointLM
from eval.ood_clock_extrap import (
    PTS_NODE_OFFSET,
    build_counterpoint_cfg,
    sample_pointer_to_sink_batch,
)


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Track B: PointerToSink OOD Depth Extrapolation (d=1..12 / d=1..16)
# ---------------------------------------------------------------------------
def _make_pts_token_cap(
    x: torch.Tensor, num_nodes: int, ctx_ticks: int, max_t: int
) -> torch.Tensor:
    B, T = x.shape
    ctx_len = 1 + 3 * num_nodes
    cap = torch.full((B, T), max_t, dtype=torch.long, device=x.device)
    cap[:, :ctx_len] = ctx_ticks
    return cap


@torch.no_grad()
def eval_pointer_suite(
    model: CounterpointLM,
    *,
    num_nodes: int,
    max_eval_d: int,
    ticks_list: tuple[int, ...],
    eval_samples_per_d: int,
    device: torch.device,
    ctx_ticks: int = 0,
    fp_thresh: float | None = 0.995,
    seed: int = 999,
) -> dict[str, Any]:
    model.eval()
    rng = np.random.default_rng(seed)
    eval_batches: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for d in range(1, max_eval_d + 1):
        eval_batches[d] = sample_pointer_to_sink_batch(
            batch_size=eval_samples_per_d,
            num_nodes=num_nodes,
            depths=[d],
            num_queries=6,
            num_trees=2,
            rng=rng,
            device=device,
            exact_eval_depth=d,
        )

    def _run_one(active_t: int, use_fp: bool) -> dict[str, Any]:
        by_d: dict[int, float] = {}
        ops_by_d: dict[int, float] = {}
        for d in range(1, max_eval_d + 1):
            x, y, q_pos, q_dep = eval_batches[d]
            tok_cap = _make_pts_token_cap(x, num_nodes, ctx_ticks, active_t) if ctx_ticks > 0 else None
            out = model(
                x,
                noise_scale=0.0,
                use_balance_bias=False,
                compute_price=0.0,
                active_max_ticks=active_t,
                return_trace=True,
                fp_cos_halt_thresh=(fp_thresh if use_fp else None),
                token_max_ticks=tok_cap,
            )
            preds = out["logits"].argmax(dim=-1)
            alives = torch.stack(out["trace"]["alive_masks"], dim=0).float().sum(dim=0)  # [B, T]
            corr = 0
            tot = 0
            ops_sum = 0.0
            for b in range(x.shape[0]):
                for qi in range(q_pos.shape[1]):
                    if int(q_dep[b, qi].item()) == d:
                        pos = int(q_pos[b, qi].item())
                        corr += int(preds[b, pos].item() == y[b, pos].item())
                        ops_sum += float(alives[b, pos].item())
                        tot += 1
            by_d[d] = corr / max(tot, 1)
            ops_by_d[d] = ops_sum / max(tot, 1)
        id_acc = float(np.mean([by_d[d] for d in range(1, 4)]))
        ood_acc = float(np.mean([by_d[d] for d in range(4, max_eval_d + 1)]))
        deep_acc = float(np.mean([by_d[d] for d in range(max(7, max_eval_d - 3), max_eval_d + 1)]))
        return {
            "id_acc": round(id_acc, 4),
            "ood_acc": round(ood_acc, 4),
            "deep_acc": round(deep_acc, 4),
            "by_d": {str(k): round(v, 4) for k, v in by_d.items()},
            "q_ops_by_d": {str(k): round(v, 2) for k, v in ops_by_d.items()},
        }

    res: dict[str, Any] = {}
    for t in ticks_list:
        res[f"T={t}"] = _run_one(t, use_fp=False)
    if fp_thresh is not None:
        max_t = max(ticks_list)
        res[f"FP{fp_thresh}_T={max_t}"] = _run_one(max_t, use_fp=True)
    return res


def run_pointer_exp(
    name: str,
    *,
    num_nodes: int = 26,
    max_eval_d: int = 12,
    steps: int = 2000,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    seed: int = 7,
    continuous_depth: bool = False,
    ode_step_scaling: bool = False,
    molo_h0_reinject: bool = False,
    decoupled_op_clocks: bool = False,
    random_depth_grid: bool = False,
    depth_grid_k_min: int = 4,
    depth_grid_k_max: int = 10,
    lift_ce_coef: float = 0.0,
    ctx_ticks: int = 0,
    ticks_list: tuple[int, ...] = (8, 12, 16, 24, 32),
    out_dir: Path,
) -> dict[str, Any]:
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = PTS_NODE_OFFSET + num_nodes
    max_seq_len = 1 + 3 * num_nodes + 12 + 4
    base_cfg = build_counterpoint_cfg(
        vocab_size=vocab_size,
        d_model=128,
        max_seq_len=max_seq_len,
        use_cuda=(device.type == "cuda"),
        state_only_halt=True,
    )
    cfg = replace(
        base_cfg,
        continuous_depth=continuous_depth,
        ode_step_scaling=ode_step_scaling,
        molo_h0_reinject=molo_h0_reinject,
        decoupled_op_clocks=decoupled_op_clocks,
        random_depth_grid=random_depth_grid,
        depth_grid_k_min=depth_grid_k_min if random_depth_grid else 0,
        depth_grid_k_max=depth_grid_k_max if random_depth_grid else 0,
        lift_ce_coef=lift_ce_coef,
        scheduler=replace(
            base_cfg.scheduler,
            continuous_depth=continuous_depth,
            decoupled_op_clocks=decoupled_op_clocks,
        ),
    )
    model = CounterpointLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        frac = step / float(steps)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        if frac <= 0.25:
            cur_depths, cur_trees = [1], 5
        elif frac <= 0.50:
            cur_depths, cur_trees = [1, 2], 2
        else:
            cur_depths, cur_trees = [1, 2, 3], 2

        x, y, _, _ = sample_pointer_to_sink_batch(
            batch_size=batch_size,
            num_nodes=num_nodes,
            depths=cur_depths,
            num_queries=6,
            num_trees=cur_trees,
            rng=rng,
            device=device,
        )
        if random_depth_grid:
            active_t = None  # handled by _build_depth_grid
            cap_max = depth_grid_k_max
        else:
            active_t = int(rng.integers(cfg.max_train_ticks_min, cfg.max_ticks + 1))
            cap_max = active_t
        tok_cap = _make_pts_token_cap(x, num_nodes, ctx_ticks, cap_max) if ctx_ticks > 0 else None
        price = float(rng.uniform(0.0, cfg.scheduler.price_sample_max)) if step > steps // 4 else 0.0
        noise = max(0.1, 1.0 - 0.8 * frac)

        opt.zero_grad(set_to_none=True)
        out = model(
            x,
            targets=y,
            noise_scale=noise,
            compute_price=price,
            active_max_ticks=active_t,
            token_max_ticks=tok_cap,
        )
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (500, 1000, 1500, steps):
            tl = float(out["task_loss"].item())
            ll = float(out.get("lift_loss", torch.tensor(0.0)).item())
            print(f"  [{name}] step {step:4d}/{steps} task_loss={tl:.4f} lift={ll:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    train_sec = time.perf_counter() - t0
    eval_res = eval_pointer_suite(
        model,
        num_nodes=num_nodes,
        max_eval_d=max_eval_d,
        ticks_list=ticks_list,
        eval_samples_per_d=192,
        device=device,
        ctx_ticks=ctx_ticks,
    )
    record = {
        "name": name,
        "params": n_params,
        "num_nodes": num_nodes,
        "max_eval_d": max_eval_d,
        "steps": steps,
        "seed": seed,
        "train_sec": round(train_sec, 1),
        "flags": {
            "continuous_depth": continuous_depth,
            "ode_step_scaling": ode_step_scaling,
            "molo_h0_reinject": molo_h0_reinject,
            "decoupled_op_clocks": decoupled_op_clocks,
            "random_depth_grid": random_depth_grid,
            "lift_ce_coef": lift_ce_coef,
            "ctx_ticks": ctx_ticks,
        },
        "eval": eval_res,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), out_dir / f"{name}.pt")

    best_key = max(eval_res.keys(), key=lambda k: eval_res[k]["ood_acc"])
    b = eval_res[best_key]
    print(
        f"==> [{name}] {train_sec:.1f}s | best={best_key}: ID={b['id_acc']*100:.1f}% "
        f"OOD(d4..{max_eval_d})={b['ood_acc']*100:.1f}% deep={b['deep_acc']*100:.1f}% "
        f"| d10={b['by_d'].get('10', 0)*100:.0f}% d12={b['by_d'].get('12', 0)*100:.0f}%",
        flush=True,
    )
    return record


# ---------------------------------------------------------------------------
# Track C: Raw-Sequence 6x6 Sudoku CSP (MoLo Shallow-Read / Deep-Write + LiFT-CE)
# ---------------------------------------------------------------------------
def run_sudoku_exp(
    name: str,
    *,
    num_train: int = 8192,
    steps: int = 2000,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    seed: int = 7,
    continuous_depth: bool = False,
    ode_step_scaling: bool = False,
    molo_h0_reinject: bool = False,
    decoupled_op_clocks: bool = False,
    random_depth_grid: bool = False,
    depth_grid_k_min: int = 8,
    depth_grid_k_max: int = 16,
    lift_ce_coef: float = 0.0,
    ctx_ticks: int = 0,
    use_trmp_ds: bool = True,
    out_dir: Path,
) -> dict[str, Any]:
    from eval.sudoku_vm_bench import (
        build_counterpoint_cfg as build_sdk_cp_cfg,
        build_puzzle_pool,
        make_sudoku_tensors,
    )

    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    tr_puz, tr_sol, _ = build_puzzle_pool(num_train, list(range(8, 15)), seed=seed)
    eval_sets = {
        "id_10": build_puzzle_pool(256, [10], seed=101)[:2],
        "id_14": build_puzzle_pool(256, [14], seed=102)[:2],
        "ood_18": build_puzzle_pool(256, [18], seed=103)[:2],
        "ood_20": build_puzzle_pool(256, [20], seed=104)[:2],
        "ood_22": build_puzzle_pool(256, [22], seed=105)[:2],
    }

    base_cfg = build_sdk_cp_cfg(d_model=128, use_cuda=(device.type == "cuda"))
    cfg = replace(
        base_cfg,
        continuous_depth=continuous_depth,
        ode_step_scaling=ode_step_scaling,
        molo_h0_reinject=molo_h0_reinject,
        decoupled_op_clocks=decoupled_op_clocks,
        random_depth_grid=random_depth_grid,
        depth_grid_k_min=depth_grid_k_min if random_depth_grid else 0,
        depth_grid_k_max=depth_grid_k_max if random_depth_grid else 0,
        lift_ce_coef=lift_ce_coef,
        scheduler=replace(
            base_cfg.scheduler,
            continuous_depth=continuous_depth,
            decoupled_op_clocks=decoupled_op_clocks,
            min_ticks=1 if (ctx_ticks > 0 or random_depth_grid) else base_cfg.scheduler.min_ticks,
        ),
    )
    model = CounterpointLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    # Sequence layout: [BOS(1), puzzle(36), SEP(1), puzzle(36)] -> context len = 38
    CTX_LEN = 38

    t0 = time.perf_counter()
    model.train()
    ds_ticks = (3, 7, 11) if (use_trmp_ds and not random_depth_grid) else None
    det_every = 4 if (use_trmp_ds and not random_depth_grid) else 0

    for step in range(1, steps + 1):
        frac = step / float(steps)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        idxs = rng.integers(0, num_train, size=batch_size)
        x, y, _ = make_sudoku_tensors(tr_puz[idxs], tr_sol[idxs], device)
        tok_cap = None
        if ctx_ticks > 0:
            cap_hi = depth_grid_k_max if random_depth_grid else cfg.max_ticks
            tok_cap = torch.full((x.shape[0], x.shape[1]), cap_hi, dtype=torch.long, device=device)
            tok_cap[:, :CTX_LEN] = ctx_ticks
        opt.zero_grad(set_to_none=True)
        out = model(
            x,
            targets=y,
            noise_scale=max(0.1, 1.0 - 0.8 * frac),
            compute_price=0.0,
            deep_supervision_ticks=ds_ticks,
            detach_every=det_every,
            token_max_ticks=tok_cap,
        )
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in (500, 1000, 1500, steps):
            tl = float(out["task_loss"].item())
            ll = float(out.get("lift_loss", torch.tensor(0.0)).item())
            print(f"  [{name}] step {step:4d}/{steps} task_loss={tl:.4f} lift={ll:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    train_sec = time.perf_counter() - t0
    model.eval()
    eval_res: dict[str, Any] = {}
    with torch.no_grad():
        for label, t_eval, fp in [("T=8", 8, None), ("T=16", 16, None), ("T=24", 24, None), ("T=32", 32, None), ("FP0.995_T=32", 32, 0.995)]:
            split_res: dict[str, Any] = {}
            for sname, (ep, es) in eval_sets.items():
                x, y, blank_mask = make_sudoku_tensors(ep, es, device)
                tok_cap = None
                if ctx_ticks > 0:
                    tok_cap = torch.full((x.shape[0], x.shape[1]), t_eval, dtype=torch.long, device=device)
                    tok_cap[:, :CTX_LEN] = ctx_ticks
                out = model(
                    x,
                    noise_scale=0.0,
                    use_balance_bias=False,
                    compute_price=0.0,
                    active_max_ticks=t_eval,
                    fp_cos_halt_thresh=fp,
                    token_max_ticks=tok_cap,
                    return_trace=True,
                )
                preds = out["logits"][:, CTX_LEN:, :].argmax(dim=-1)
                gold = y[:, CTX_LEN:]
                correct_blank = (preds == gold) | (~blank_mask)
                cell_acc = float(((preds == gold) & blank_mask).float().sum().item() / blank_mask.float().sum().clamp_min(1.0).item())
                board_acc = float(correct_blank.all(dim=-1).float().mean().item())
                alives = torch.stack(out["trace"]["alive_masks"], dim=0).float().sum(dim=0)
                mean_ops = float(alives[:, CTX_LEN:].mean().item())
                split_res[sname] = {"board": round(board_acc, 4), "cell": round(cell_acc, 4), "solve_ops": round(mean_ops, 2)}
            eval_res[label] = split_res

    record = {
        "name": name,
        "params": n_params,
        "num_train": num_train,
        "steps": steps,
        "seed": seed,
        "train_sec": round(train_sec, 1),
        "flags": {
            "continuous_depth": continuous_depth,
            "ode_step_scaling": ode_step_scaling,
            "molo_h0_reinject": molo_h0_reinject,
            "decoupled_op_clocks": decoupled_op_clocks,
            "random_depth_grid": random_depth_grid,
            "lift_ce_coef": lift_ce_coef,
            "ctx_ticks": ctx_ticks,
            "use_trmp_ds": use_trmp_ds,
        },
        "eval": eval_res,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), out_dir / f"{name}.pt")

    for k in ("T=16", "T=32", "FP0.995_T=32"):
        r = eval_res[k]
        print(
            f"==> [{name}] {k:12s} | id14={r['id_14']['board']*100:5.1f}% "
            f"ood18={r['ood_18']['board']*100:5.1f}% ood20={r['ood_20']['board']*100:5.1f}% "
            f"ood22={r['ood_22']['board']*100:5.1f}% (ops={r['ood_18']['solve_ops']:.1f})",
            flush=True,
        )
    return record


# ---------------------------------------------------------------------------
# Track A: 29M Language Modeling (DCLM 12M) + Test-Time Scaling + Self-Spec Decode
# ---------------------------------------------------------------------------
def run_lm_exp(
    name: str,
    *,
    steps: int = 1000,
    seed: int = 7,
    continuous_depth: bool = True,
    ode_step_scaling: bool = True,
    molo_h0_reinject: bool = False,
    decoupled_op_clocks: bool = False,
    random_depth_grid: bool = True,
    depth_grid_k_min: int = 6,
    depth_grid_k_max: int = 12,
    lift_ce_coef: float = 0.0,
    price_sample_max: float | None = None,
    out_dir: Path,
) -> dict[str, Any]:
    import gc
    import yaml

    _set_seed(seed)
    device = torch.device("cuda")
    raw = yaml.safe_load(open("configs/counterpoint_v10_30m.yaml"))
    base_cfg = CounterpointConfig.from_dict(raw.get("counterpoint", raw))
    cfg = replace(
        base_cfg,
        continuous_depth=continuous_depth,
        ode_step_scaling=ode_step_scaling,
        molo_h0_reinject=molo_h0_reinject,
        decoupled_op_clocks=decoupled_op_clocks,
        random_depth_grid=random_depth_grid,
        depth_grid_k_min=depth_grid_k_min if random_depth_grid else 0,
        depth_grid_k_max=depth_grid_k_max if random_depth_grid else 0,
        lift_ce_coef=lift_ce_coef,
        scheduler=replace(
            base_cfg.scheduler,
            continuous_depth=continuous_depth,
            decoupled_op_clocks=decoupled_op_clocks,
            price_sample_max=(price_sample_max if price_sample_max is not None else base_cfg.scheduler.price_sample_max),
        ),
    )
    model = CounterpointLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    decay_p, nodecay_p = [], []
    for pn, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in pn or "bias" in pn or "scale" in pn:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=6e-4,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda")

    arr = np.memmap("/home/dell/data/counterpoint/dclm_part0_12m.bin", dtype=np.uint16, mode="r")
    B, T = 16, 256  # 4096 tok/step matching benchmark.py
    micro_B = 4 if lift_ce_coef > 0.0 else 8
    grad_accum = B // micro_B
    val_off = 10_500_000
    n_full_mb = (64 * 16) // micro_B
    n_pair_mb = (16 * 16) // micro_B
    val_batches = [
        torch.from_numpy(np.array(arr[val_off + i * micro_B * (T + 1) : val_off + (i + 1) * micro_B * (T + 1)], dtype=np.int64)).view(micro_B, T + 1)
        for i in range(n_full_mb)
    ]

    t0 = time.perf_counter()
    model.train()
    warmup = min(150, steps // 5)
    rng = np.random.default_rng(seed)

    for step in range(1, steps + 1):
        if step <= warmup:
            cur_lr = 6e-4 * step / float(warmup)
        else:
            frac = (step - warmup) / float(max(steps - warmup, 1))
            cur_lr = 6e-4 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        st = (step - 1) * B * (T + 1)
        chunk_full = torch.from_numpy(np.array(arr[st : st + B * (T + 1)], dtype=np.int64)).view(B, T + 1)
        price = float(rng.uniform(0.0, cfg.scheduler.price_sample_max)) if step > warmup else 0.0
        noise = max(0.15, 1.0 - 0.85 * (step / float(steps)))

        opt.zero_grad(set_to_none=True)
        tl_acc = 0.0
        ll_acc = 0.0
        for ga in range(grad_accum):
            mb = chunk_full[ga * micro_B : (ga + 1) * micro_B].to(device)
            x, y = mb[:, :-1], mb[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(x, targets=y, compute_price=price, noise_scale=noise)
                loss = out["loss"] / float(grad_accum)
            scaler.scale(loss).backward()
            tl_acc += float(out["task_loss"].item()) / float(grad_accum)
            ll_acc += float(out.get("lift_loss", torch.tensor(0.0)).item()) / float(grad_accum)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step in (250, 500, 750, 1000, 1500, steps):
            ms = 1000.0 * (time.perf_counter() - t0) / step
            print(f"  [{name}] step {step:4d}/{steps} task_nll={tl_acc:.4f} lift={ll_acc:.4f} ({ms:.0f} ms/step)", flush=True)

    train_sec = time.perf_counter() - t0
    model.eval()

    # 1. Exact paired 65,536-tok holdout eval across all K + full 262,144-tok at K=10 & K=14
    grid_eval: dict[str, Any] = {}
    with torch.no_grad():
        for K in (4, 6, 8, 10, 14, 16):
            n_batches_k = n_pair_mb
            nll_sum = 0.0
            ops_sum = 0.0
            for bi in range(n_batches_k):
                ch = val_batches[bi].to(device)
                x, y = ch[:, :-1], ch[:, 1:]
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    o = model(x, compute_price=0.0, noise_scale=0.0, active_max_ticks=K, return_trace=True)
                nll_sum += F.cross_entropy(o["logits"].float().reshape(-1, o["logits"].shape[-1]), y.reshape(-1)).item()
                al = torch.stack(o["trace"]["alive_masks"], dim=0).float().sum(dim=0).mean().item()
                ops_sum += al
            mn = nll_sum / n_batches_k
            grid_eval[f"K={K}"] = {"nll": round(mn, 4), "ppl": round(math.exp(mn), 2), "ops": round(ops_sum / n_batches_k, 2)}

        # Full 262,144-tok apples-to-apples holdout at K=10 & K=14 matching benchmark.py
        for K_full in (10, 14):
            full_nll = 0.0
            full_ops = 0.0
            for bi in range(n_full_mb):
                ch = val_batches[bi].to(device)
                x, y = ch[:, :-1], ch[:, 1:]
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    o = model(x, compute_price=0.0, noise_scale=0.0, active_max_ticks=K_full, return_trace=True)
                full_nll += F.cross_entropy(o["logits"].float().reshape(-1, o["logits"].shape[-1]), y.reshape(-1)).item()
                full_ops += torch.stack(o["trace"]["alive_masks"], dim=0).float().sum(dim=0).mean().item()
            grid_eval[f"K={K_full}_full262k"] = {"nll": round(full_nll / n_full_mb, 4), "ppl": round(math.exp(full_nll / n_full_mb), 2), "ops": round(full_ops / n_full_mb, 2)}

        # 2. Zero-extra-param Self-Speculative Decoding Acceptance Rate (K_draft=4 -> K_target=10)
        accept_prob_sum = 0.0
        top1_match_sum = 0.0
        dcg_nll_sum = 0.0
        base_64_nll = 0.0
        n_spec = n_pair_mb
        for bi in range(n_spec):
            ch = val_batches[bi].to(device)
            x, y = ch[:, :-1], ch[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z_d = model(x, compute_price=0.0, noise_scale=0.0, active_max_ticks=4)["logits"].float()
                z_t = model(x, compute_price=0.0, noise_scale=0.0, active_max_ticks=10)["logits"].float()
            p_d = F.softmax(z_d, dim=-1)
            p_t = F.softmax(z_t, dim=-1)
            accept_prob_sum += torch.minimum(p_d, p_t).sum(dim=-1).mean().item()
            top1_match_sum += (z_d.argmax(dim=-1) == z_t.argmax(dim=-1)).float().mean().item()
            z_dcg = z_t + 0.15 * (z_t - z_d)
            dcg_nll_sum += F.cross_entropy(z_dcg.reshape(-1, z_dcg.shape[-1]), y.reshape(-1)).item()
            base_64_nll += F.cross_entropy(z_t.reshape(-1, z_t.shape[-1]), y.reshape(-1)).item()

        alpha_spec = accept_prob_sum / float(n_spec)
        spec_len = (1.0 - alpha_spec ** 5) / max(1.0 - alpha_spec, 1e-6)
        self_spec = {
            "draft_K": 4,
            "target_K": 10,
            "accept_prob": round(alpha_spec, 4),
            "top1_match": round(top1_match_sum / float(n_spec), 4),
            "expected_toks_per_verify_L4": round(spec_len, 2),
            "dcg_alpha015_nll": round(dcg_nll_sum / float(n_spec), 4),
            "base_64mb_nll": round(base_64_nll / float(n_spec), 4),
        }

    record = {
        "name": name,
        "params": n_params,
        "steps": steps,
        "seed": seed,
        "train_sec": round(train_sec, 1),
        "flags": {
            "continuous_depth": continuous_depth,
            "ode_step_scaling": ode_step_scaling,
            "molo_h0_reinject": molo_h0_reinject,
            "decoupled_op_clocks": decoupled_op_clocks,
            "random_depth_grid": random_depth_grid,
            "lift_ce_coef": lift_ce_coef,
            "price_sample_max": cfg.scheduler.price_sample_max,
        },
        "grid_eval": grid_eval,
        "self_spec_and_dcg": self_spec,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), out_dir / f"{name}.pt")

    print(
        f"==> [{name}] {train_sec:.1f}s | K=4:{grid_eval['K=4']['nll']:.4f} K=6:{grid_eval['K=6']['nll']:.4f} "
        f"K=10:{grid_eval['K=10']['nll']:.4f} (full262k={grid_eval['K=10_full262k']['nll']:.4f}, PPL {grid_eval['K=10_full262k']['ppl']:.1f}, {grid_eval['K=10_full262k']['ops']:.2f}op) "
        f"K=14:{grid_eval['K=14']['nll']:.4f} K=16:{grid_eval['K=16']['nll']:.4f} | "
        f"spec_alpha={self_spec['accept_prob']:.3f} top1={self_spec['top1_match']:.3f} DCG={self_spec['dcg_alpha015_nll']:.4f}",
        flush=True,
    )
    del model, opt, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["pointer_1", "pointer_2", "sudoku_1", "sudoku_40k", "lm_screen", "lm_full"], required=True)
    ap.add_argument("--out-dir", type=str, default="runs/v14_molo_lift")
    ap.add_argument("--winner", type=str, default="B2")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    if args.phase == "pointer_1":
        # Exps 2-5: B0 (baseline), B1 (cont+ODE+randgrid+reinject), B2 (cont+LiFT-CE+reinject), B3 (MoLo shallow-read/deep-write+LiFT-CE)
        run_pointer_exp("exp02_B0_discrete_d12", out_dir=out_dir)
        run_pointer_exp(
            "exp03_B1_cont_ode_randgrid",
            continuous_depth=True, ode_step_scaling=True, molo_h0_reinject=True,
            random_depth_grid=True, depth_grid_k_min=4, depth_grid_k_max=10,
            out_dir=out_dir,
        )
        run_pointer_exp(
            "exp04_B2_cont_liftce_reinject",
            continuous_depth=True, ode_step_scaling=False, molo_h0_reinject=True,
            random_depth_grid=False, lift_ce_coef=0.4,
            out_dir=out_dir,
        )
        run_pointer_exp(
            "exp05_B3_molo_shallow_read_deep_write",
            continuous_depth=True, ode_step_scaling=False, molo_h0_reinject=True,
            decoupled_op_clocks=True, lift_ce_coef=0.3, ctx_ticks=2,
            out_dir=out_dir,
        )
    elif args.phase == "pointer_2":
        # Exp 6: Push best architecture to N=34, d=1..16 (5.3x training depth!)
        presets = {
            "B0": dict(),
            "B1": dict(continuous_depth=True, ode_step_scaling=True, molo_h0_reinject=True, random_depth_grid=True, depth_grid_k_min=4, depth_grid_k_max=10),
            "B2": dict(continuous_depth=True, ode_step_scaling=False, molo_h0_reinject=True, lift_ce_coef=0.4),
            "B3": dict(continuous_depth=True, ode_step_scaling=False, molo_h0_reinject=True, decoupled_op_clocks=True, lift_ce_coef=0.3, ctx_ticks=2),
            "B3_no_lift": dict(continuous_depth=True, ode_step_scaling=False, molo_h0_reinject=True, decoupled_op_clocks=True, lift_ce_coef=0.0, ctx_ticks=2),
        }
        kw = presets[args.winner]
        run_pointer_exp(
            f"exp06_B4_d16_{args.winner}",
            num_nodes=34, max_eval_d=16, steps=2000,
            ticks_list=(8, 16, 24, 32, 48),
            out_dir=out_dir,
            **kw,
        )
    elif args.phase == "sudoku_1":
        # Exps 7-9: C1 (cont+ODE+randgrid), C2 (cont+LiFT-CE+reinject), C3 (MoLo shallow-read/deep-write + decoupled op clocks)
        run_sudoku_exp(
            "exp07_C1_sudoku_cont_ode_randgrid",
            continuous_depth=True, ode_step_scaling=True, molo_h0_reinject=True,
            random_depth_grid=True, depth_grid_k_min=8, depth_grid_k_max=16,
            use_trmp_ds=False, out_dir=out_dir,
        )
        run_sudoku_exp(
            "exp08_C2_sudoku_cont_liftce_trmp",
            continuous_depth=True, ode_step_scaling=False, molo_h0_reinject=True,
            lift_ce_coef=0.4, use_trmp_ds=True, out_dir=out_dir,
        )
        run_sudoku_exp(
            "exp09_C3_sudoku_molo_asymmetric_opclocks",
            continuous_depth=True, ode_step_scaling=False, molo_h0_reinject=True,
            decoupled_op_clocks=True, lift_ce_coef=0.3, ctx_ticks=3, use_trmp_ds=True,
            out_dir=out_dir,
        )
    elif args.phase == "sudoku_40k":
        presets = {
            "C1": dict(continuous_depth=True, ode_step_scaling=True, molo_h0_reinject=True, random_depth_grid=True, depth_grid_k_min=8, depth_grid_k_max=16, use_trmp_ds=False),
            "C2": dict(continuous_depth=True, ode_step_scaling=False, molo_h0_reinject=True, lift_ce_coef=0.4, use_trmp_ds=True),
            "C3": dict(continuous_depth=True, ode_step_scaling=False, molo_h0_reinject=True, decoupled_op_clocks=True, lift_ce_coef=0.3, ctx_ticks=3, use_trmp_ds=True),
        }
        run_sudoku_exp(
            f"exp10_C4_sudoku40k_{args.winner}",
            num_train=40000, steps=3000, out_dir=out_dir, **presets[args.winner],
        )
    elif args.phase == "lm_screen":
        # Exps 12-13 (L1 already completed): gentle h0_recall=0.05 (no molo_in_norm) + price_sample_max=0.012
        run_lm_exp(
            "exp12_L2_lm_cont_ode_liftce",
            steps=1000, continuous_depth=True, ode_step_scaling=True, molo_h0_reinject=False,
            random_depth_grid=True, depth_grid_k_min=6, depth_grid_k_max=12, lift_ce_coef=0.20,
            price_sample_max=0.012,
            out_dir=out_dir,
        )
        run_lm_exp(
            "exp13_L3_lm_cont_ode_opclocks",
            steps=1000, continuous_depth=True, ode_step_scaling=True, molo_h0_reinject=False,
            decoupled_op_clocks=True, random_depth_grid=True, depth_grid_k_min=6, depth_grid_k_max=12,
            lift_ce_coef=0.0, price_sample_max=0.012,
            out_dir=out_dir,
        )
    elif args.phase == "lm_full":
        presets = {
            "L1": dict(continuous_depth=True, ode_step_scaling=True, molo_h0_reinject=False, random_depth_grid=True, depth_grid_k_min=6, depth_grid_k_max=12, lift_ce_coef=0.0, price_sample_max=0.012),
            "L2": dict(continuous_depth=True, ode_step_scaling=True, molo_h0_reinject=False, random_depth_grid=True, depth_grid_k_min=6, depth_grid_k_max=12, lift_ce_coef=0.20, price_sample_max=0.012),
            "L3": dict(continuous_depth=True, ode_step_scaling=True, molo_h0_reinject=False, decoupled_op_clocks=True, random_depth_grid=True, depth_grid_k_min=6, depth_grid_k_max=12, lift_ce_coef=0.0, price_sample_max=0.006),
            "L2L3": dict(continuous_depth=True, ode_step_scaling=True, molo_h0_reinject=False, decoupled_op_clocks=True, random_depth_grid=True, depth_grid_k_min=6, depth_grid_k_max=12, lift_ce_coef=0.20, price_sample_max=0.012),
        }
        run_lm_exp(
            f"exp14_L4_lm2k_{args.winner}",
            steps=2000, out_dir=out_dir, **presets[args.winner],
        )


if __name__ == "__main__":
    main()
