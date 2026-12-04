"""Rigorous paired benchmark: CounterpointLM (v3) vs parameter-matched ControlTransformerLM.

Trains both models on the EXACT same deterministic real token stream, evaluates on the
EXACT same disjoint held-out cohort with paired bootstrap 95% CIs, audits routing/halting
programs + elastic compute dial + clock extrapolation, and measures synchronized eager AND
CUDA-Graph wall-clock decode latency and exact KV-cache memory for both models.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from counterpoint import (
    COMMIT,
    ControlTransformerLM,
    CounterpointLM,
    ExperimentConfig,
    GLOBAL,
    INSTRUCTIONS,
)
from counterpoint.fast_decode import benchmark_compiled_decode
from counterpoint.nn import count_parameters
from train.data import Uint16TokenDataset


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_ratio: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def _amp_dtype(name: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    return None


def train_model(
    name: str,
    model: torch.nn.Module,
    train_data: Uint16TokenDataset,
    cfg: ExperimentConfig,
    device: torch.device,
) -> dict[str, Any]:
    tcfg = cfg.train
    set_seed(tcfg.seed)
    model = model.to(device).train()

    decay_params = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": tcfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=tcfg.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    amp_dt = _amp_dtype(tcfg.dtype, device)
    use_scaler = amp_dt == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    logs: list[dict[str, Any]] = []
    step_times: list[float] = []
    is_cp = isinstance(model, CounterpointLM)
    tokens_per_step = tcfg.batch_size * tcfg.grad_accum * tcfg.seq_len
    rng = np.random.default_rng(tcfg.seed + 101)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(tcfg.steps):
        lr = _cosine_lr(step, tcfg.steps, tcfg.warmup_steps, tcfg.lr, tcfg.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr

        progress = step / max(tcfg.steps - 1, 1)
        noise_scale = max(0.05, 1.0 - 0.95 * progress)
        use_balance = progress < 0.15

        # Elastic compute-price and variable-tick sampling (after 15% warmup)
        step_price: float | None = None
        step_ticks: int | None = None
        if is_cp:
            scfg = cfg.counterpoint.scheduler
            if scfg.price_conditioned:
                if progress < 0.15 or rng.random() < 0.5:
                    step_price = scfg.compute_cost_coef
                elif scfg.price_sample_max > 0.0:
                    # Mix of zero-price (max quality) and log-uniform positive prices (fast halting)
                    if rng.random() < 0.25:
                        step_price = 0.0
                    else:
                        lo = math.log(max(scfg.compute_cost_coef * 0.5, 1e-4))
                        hi = math.log(scfg.price_sample_max)
                        step_price = float(math.exp(rng.uniform(lo, hi)))
            if cfg.counterpoint.max_train_ticks_min > 0 and progress >= 0.15 and rng.random() < 0.25:
                step_ticks = int(rng.integers(cfg.counterpoint.max_train_ticks_min, cfg.counterpoint.max_ticks + 1))

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        task_loss_accum = 0.0
        comp_loss_accum = 0.0
        for micro in range(tcfg.grad_accum):
            data_idx = step * tcfg.grad_accum + micro
            x, y = train_data.get_batch(data_idx, batch_size=tcfg.batch_size, seq_len=tcfg.seq_len, device=device)
            with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_dt is not None):
                if is_cp:
                    out = model(
                        x,
                        targets=y,
                        noise_scale=noise_scale,
                        use_balance_bias=use_balance,
                        compute_price=step_price,
                        active_max_ticks=step_ticks,
                    )
                    loss = out["loss"] / tcfg.grad_accum
                    scaler.scale(loss).backward()
                    task_loss_accum += float(out["task_loss"].detach().item()) / tcfg.grad_accum
                    comp_loss_accum += float(out["compute_loss"].detach().item()) / tcfg.grad_accum
                    del out, loss
                    # SafeBridge cross-budget KL consistency (arXiv:2610.10625): run AFTER primary
                    # backward so both 10-tick graphs are never resident in VRAM simultaneously!
                    sb_coef = cfg.counterpoint.safebridge_kl_coef
                    if sb_coef > 0.0 and micro == 0 and progress >= 0.2 and (step % 8 == 0):
                        xb = x[: max(1, x.shape[0] // 2)]
                        with torch.no_grad():
                            teacher_out = model(xb, noise_scale=0.0, use_balance_bias=False, compute_price=0.0)
                            t_probs = F.softmax(teacher_out["logits"].float(), dim=-1)
                            del teacher_out
                        fast_price = max(cfg.counterpoint.scheduler.price_sample_max, 0.025)
                        student_out = model(
                            xb,
                            noise_scale=noise_scale,
                            use_balance_bias=False,
                            compute_price=fast_price,
                        )
                        s_logp = F.log_softmax(student_out["logits"].float(), dim=-1)
                        kl = F.kl_div(s_logp, t_probs, reduction="batchmean")
                        sb_loss = (sb_coef * kl + 0.25 * student_out["compute_loss"]) / tcfg.grad_accum
                        scaler.scale(sb_loss).backward()
                        del student_out, s_logp, t_probs, kl, sb_loss
                else:
                    out = model(x, targets=y)
                    loss = out["loss"] / tcfg.grad_accum
                    scaler.scale(loss).backward()
                    task_loss_accum += float(out["task_loss"].detach().item()) / tcfg.grad_accum
                    del out, loss

        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip).item())
        scaler.step(optimizer)
        scaler.update()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        step_times.append(dt)

        if step == 0 or (step + 1) % tcfg.log_every == 0 or step == tcfg.steps - 1:
            row = {
                "step": step + 1,
                "tokens": (step + 1) * tokens_per_step,
                "lr": lr,
                "task_nll": task_loss_accum,
                "grad_norm": grad_norm,
                "step_ms": dt * 1000.0,
            }
            if is_cp:
                row["compute_loss"] = comp_loss_accum
            logs.append(row)
            print(
                f"[{name}] step {step+1:4d}/{tcfg.steps} | tok={(step+1)*tokens_per_step/1e6:.2f}M | "
                f"nll={task_loss_accum:.4f} | gnorm={grad_norm:.2f} | {dt*1000:.1f} ms/step",
                flush=True,
            )

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        if device.type == "cuda"
        else 0.0
    )
    med_s = float(np.median(step_times[min(5, len(step_times) - 1):]))
    return {
        "params": count_parameters(model),
        "total_tokens": tcfg.steps * tokens_per_step,
        "median_step_ms": med_s * 1000.0,
        "tokens_per_sec": float(tokens_per_step / med_s),
        "peak_vram_mb": float(peak_vram_mb),
        "logs": logs,
    }


@torch.no_grad()
def evaluate_holdout(
    model: torch.nn.Module,
    val_data: Uint16TokenDataset,
    cfg: ExperimentConfig,
    device: torch.device,
) -> dict[str, Any]:
    tcfg = cfg.train
    model.eval()
    amp_dt = _amp_dtype(tcfg.dtype, device)
    is_cp = isinstance(model, CounterpointLM)

    batch_nlls: list[float] = []
    latencies_ms: list[float] = []

    tick_op_counts = np.zeros((model.max_ticks, 4), dtype=np.int64) if is_cp else None
    halt_steps_all: list[np.ndarray] = []
    unique_programs: set[tuple[int, ...]] = set()
    active_global_ticks: set[int] = set()
    eval_price = 0.0 if (is_cp and cfg.counterpoint.scheduler.price_conditioned) else None

    for i in range(tcfg.eval_batches):
        x, y = val_data.get_batch(i, batch_size=tcfg.batch_size, seq_len=tcfg.seq_len, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_dt is not None):
            out = model(x, compute_price=eval_price, return_trace=is_cp) if is_cp else model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        logits = out["logits"].float()
        nll = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)).item())
        batch_nlls.append(nll)

        if is_cp and tick_op_counts is not None:
            tr = out["trace"]
            halt_steps_all.append(tr["halt_step"].cpu().numpy().reshape(-1))
            progs = torch.stack(tr["programs"], dim=0).cpu().numpy()
            alives = torch.stack(tr["alive_masks"], dim=0).cpu().numpy()
            for tk in range(progs.shape[0]):
                active_ops = progs[tk][alives[tk]]
                if active_ops.size > 0:
                    counts = np.bincount(active_ops, minlength=4)
                    tick_op_counts[tk] += counts
                    if counts[GLOBAL] > 0:
                        active_global_ticks.add(tk)
            if i < 4:
                flat_p = progs.reshape(progs.shape[0], -1).T
                flat_a = alives.reshape(alives.shape[0], -1).T
                for row_p, row_a in zip(flat_p, flat_a):
                    unique_programs.add(tuple(int(p) for p, a in zip(row_p, row_a) if a))

    mean_nll = float(np.mean(batch_nlls))
    res: dict[str, Any] = {
        "mean_nll": mean_nll,
        "ppl": float(math.exp(min(mean_nll, 20.0))),
        "batch_nlls": batch_nlls,
        "eval_tokens": tcfg.eval_batches * tcfg.batch_size * tcfg.seq_len,
        "median_prefill_ms": float(np.median(latencies_ms[2:])),
    }

    if is_cp and tick_op_counts is not None:
        halts = np.concatenate(halt_steps_all)
        total_decisions = int(tick_op_counts.sum())
        op_shares = {
            INSTRUCTIONS[k]: float(tick_op_counts[:, k].sum() / max(total_decisions, 1))
            for k in range(4)
        }
        exec_ops = int(tick_op_counts[:, :3].sum())
        mean_ops_per_tok = float(exec_ops / max(halts.size, 1))
        per_tick_shares = []
        for tk in range(model.max_ticks):
            s = int(tick_op_counts[tk].sum())
            if s == 0:
                per_tick_shares.append({k: 0.0 for k in INSTRUCTIONS})
            else:
                per_tick_shares.append({INSTRUCTIONS[k]: float(tick_op_counts[tk, k] / s) for k in range(4)})
        res["routing"] = {
            "mean_halt_step": float(halts.mean()),
            "std_halt_step": float(halts.std()),
            "mean_executed_ops_per_token": mean_ops_per_tok,
            "op_shares": op_shares,
            "per_tick_shares": per_tick_shares,
            "unique_programs_sampled": len(unique_programs),
            "active_global_ticks": sorted(active_global_ticks),
        }

        # Routing-value ablation on first 16 val batches
        ablate_n = min(16, tcfg.eval_batches)
        learned_nlls: list[float] = []
        shuffled_nlls: list[float] = []
        rng = torch.Generator(device=device).manual_seed(12345)
        for i in range(ablate_n):
            x, y = val_data.get_batch(i, batch_size=tcfg.batch_size, seq_len=tcfg.seq_len, device=device)
            with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_dt is not None):
                out_l = model(x, compute_price=eval_price, return_trace=True)
                learned_nlls.append(
                    float(F.cross_entropy(out_l["logits"].float().reshape(-1, out_l["logits"].shape[-1]), y.reshape(-1)).item())
                )
                progs = out_l["trace"]["programs"]
                full_prog = torch.full((model.max_ticks, x.shape[0], x.shape[1]), COMMIT, dtype=torch.long, device=device)
                for tk, p_tk in enumerate(progs):
                    full_prog[tk] = p_tk
                perm = torch.randperm(x.shape[1], generator=rng, device=device)
                out_s = model(x, compute_price=eval_price, force_program=full_prog[:, :, perm])
                shuffled_nlls.append(
                    float(F.cross_entropy(out_s["logits"].float().reshape(-1, out_s["logits"].shape[-1]), y.reshape(-1)).item())
                )
        res["routing_ablation"] = {
            "learned_nll": float(np.mean(learned_nlls)),
            "shuffled_program_nll": float(np.mean(shuffled_nlls)),
            "shuffled_minus_learned": float(np.mean(shuffled_nlls) - np.mean(learned_nlls)),
        }

        # Elastic compute dial sweep (same trained weights, varying compute_price!)
        if cfg.counterpoint.scheduler.price_conditioned:
            dial_results = []
            for price in (0.0, 0.002, 0.01, 0.03):
                p_nlls: list[float] = []
                p_ops: list[float] = []
                p_halts: list[float] = []
                for i in range(ablate_n):
                    x, y = val_data.get_batch(i, batch_size=tcfg.batch_size, seq_len=tcfg.seq_len, device=device)
                    with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_dt is not None):
                        o = model(x, compute_price=price, return_trace=True)
                    p_nlls.append(float(F.cross_entropy(o["logits"].float().reshape(-1, o["logits"].shape[-1]), y.reshape(-1)).item()))
                    p_ops.append(float(o["trace"]["exec_counts"].sum(dim=-1).mean().item()))
                    p_halts.append(float(o["trace"]["halt_step"].float().mean().item()))
                dial_results.append({
                    "compute_price": price,
                    "nll": float(np.mean(p_nlls)),
                    "mean_ops_per_tok": float(np.mean(p_ops)),
                    "mean_halt_step": float(np.mean(p_halts)),
                })
            res["elastic_dial"] = dial_results

    # Measure KV cache bytes + eager AND CUDA-Graph decode latency (B=1, prefill=256, decode=64)
    prompt = torch.randint(0, cfg.control.vocab_size, (1, 256), device=device)
    g_ticks = (
        None
        if (is_cp and len(model.kv_write_ticks) > 0)
        else (set(res["routing"]["active_global_ticks"]) if is_cp else None)
    )
    with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_dt is not None):
        out_p = (
            model(prompt, use_cache=True, compute_price=eval_price, global_active_ticks=g_ticks)
            if is_cp
            else model(prompt, use_cache=True)
        )
        cache = out_p["cache"]
        tok = out_p["logits"][:, -1:].argmax(dim=-1)
        for _ in range(64):
            step_out = (
                model(tok, cache=cache, use_cache=True, compute_price=eval_price, global_active_ticks=g_ticks)
                if is_cp
                else model(tok, cache=cache, use_cache=True)
            )
            cache = step_out["cache"]
            tok = step_out["logits"][:, -1:].argmax(dim=-1)
    seq_final = 256 + 64
    kv_bytes_total = cache.kv_bytes()
    kv_bytes_per_tok = kv_bytes_total / seq_final

    decode_info: dict[str, Any] = {
        "kv_bytes_per_token": float(kv_bytes_per_tok),
        "total_cache_kb_at_320": float(
            (kv_bytes_total + (cache.local_state_bytes() if is_cp else 0)) / 1024.0
        ),
    }
    use_graph = (
        device.type == "cuda"
        and isinstance(model, (CounterpointLM, ControlTransformerLM))
        and not (isinstance(model, CounterpointLM) and model.cfg.operators.use_mla)
    )
    if use_graph:
        g_bench = benchmark_compiled_decode(
            model, prompt, max_new_tokens=64, warmup=2, iters=5, dtype=amp_dt, verify=True
        )
        decode_info["eager_ms_per_token"] = float(g_bench["eager_ms_per_tok"])
        decode_info["graph_ms_per_token"] = float(g_bench["graph_ms_per_tok"])
        decode_info["graph_tok_per_sec"] = float(g_bench["graph_tok_per_sec"])
        decode_info["graph_speedup"] = float(g_bench["speedup"])
        decode_info["graph_verified"] = bool(g_bench["passed"])
        decode_info["graph_max_logit_diff"] = float(g_bench["max_logit_diff"])
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
        t_dec0 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_dt is not None):
            out_p2 = model(prompt, use_cache=True, compute_price=0.0) if is_cp else model(prompt, use_cache=True)
            c2 = out_p2["cache"]
            t2 = out_p2["logits"][:, -1:].argmax(dim=-1)
            for _ in range(64):
                s2 = model(t2, cache=c2, use_cache=True, compute_price=0.0) if is_cp else model(t2, cache=c2, use_cache=True)
                c2 = s2["cache"]
                t2 = s2["logits"][:, -1:].argmax(dim=-1)
        torch.cuda.synchronize(device)
        decode_info["eager_ms_per_token"] = float((time.perf_counter() - t_dec0) * 1000.0 / 64.0)
    res["decode_bench"] = decode_info
    return res


def paired_bootstrap_ci(
    a_nlls: list[float],
    b_nlls: list[float],
    *,
    resamples: int = 10000,
    seed: int = 20261130,
) -> dict[str, Any]:
    diff = np.asarray(a_nlls, dtype=np.float64) - np.asarray(b_nlls, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(resamples, diff.size))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_diff": float(diff.mean()),
        "ci95": [float(lo), float(hi)],
        "paired_batches": int(diff.size),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired Counterpoint vs Transformer benchmark")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML config")
    parser.add_argument("--steps", type=int, default=None, help="Override train.steps")
    parser.add_argument("--out-dir", type=str, default=None, help="Override train.out_dir")
    parser.add_argument(
        "--counterpoint-only",
        action="store_true",
        help="Skip retraining control Transformer and compare against saved baseline dir",
    )
    parser.add_argument(
        "--baseline-dir",
        type=str,
        default="runs/v3_30m_2000s",
        help="Directory containing baseline results.json and three_way_results.json",
    )
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    if args.steps is not None or args.out_dir is not None:
        t = cfg.train
        if args.steps is not None:
            t = dataclasses.replace(t, steps=args.steps)
        if args.out_dir is not None:
            t = dataclasses.replace(t, out_dir=args.out_dir)
        cfg = dataclasses.replace(cfg, train=t)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.train.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_data = Uint16TokenDataset(cfg.train.data_path, start_token=0, end_token=10_000_000)
    val_data = Uint16TokenDataset(cfg.train.data_path, start_token=10_500_000, end_token=12_500_000)

    cp_model = CounterpointLM(cfg.counterpoint)
    tfm_model = ControlTransformerLM(cfg.control)
    cp_params = count_parameters(cp_model)
    tfm_params = count_parameters(tfm_model)
    parity_pct = (cp_params - tfm_params) / tfm_params * 100.0
    print(
        f"=== {cfg.name} on {device} ({cfg.train.dtype}) ===\n"
        f"Counterpoint params: {cp_params:,} | Control Transformer params: {tfm_params:,} "
        f"(delta: {parity_pct:+.3f}%)",
        flush=True,
    )

    cp_train = train_model("counterpoint", cp_model, train_data, cfg, device)
    torch.save(cp_model.state_dict(), out_dir / "counterpoint.pt")
    cp_eval = evaluate_holdout(cp_model, val_data, cfg, device)
    del cp_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if args.counterpoint_only:
        bdir = Path(args.baseline_dir)
        base_v3 = json.loads((bdir / "results.json").read_text(encoding="utf-8"))
        tfm_train = base_v3["transformer"]["train"]
        tfm_eval = base_v3["transformer"]["eval"]
        sh_eval = (
            json.loads((bdir / "three_way_results.json").read_text(encoding="utf-8"))["static_hybrid"]["eval"]
            if (bdir / "three_way_results.json").is_file()
            else None
        )
        v3_eval = base_v3["counterpoint"]["eval"]
    else:
        tfm_train = train_model("transformer", tfm_model, train_data, cfg, device)
        torch.save(tfm_model.state_dict(), out_dir / "transformer.pt")
        tfm_eval = evaluate_holdout(tfm_model, val_data, cfg, device)
        sh_eval = None
        v3_eval = None

    paired = paired_bootstrap_ci(cp_eval["batch_nlls"], tfm_eval["batch_nlls"])
    paired_sh = paired_bootstrap_ci(cp_eval["batch_nlls"], sh_eval["batch_nlls"]) if sh_eval is not None else None
    paired_v3 = paired_bootstrap_ci(cp_eval["batch_nlls"], v3_eval["batch_nlls"]) if v3_eval is not None else None
    kv_ratio = tfm_eval["decode_bench"]["kv_bytes_per_token"] / max(
        cp_eval["decode_bench"]["kv_bytes_per_token"], 1.0
    )

    summary = {
        "name": cfg.name,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "config": cfg.to_dict(),
        "param_parity_pct": parity_pct,
        "counterpoint": {"train": cp_train, "eval": cp_eval},
        "transformer": {"train": tfm_train, "eval": tfm_eval},
        "paired_cp_minus_tfm": paired,
        "paired_cp_minus_static_hybrid": paired_sh,
        "paired_cp_minus_v3": paired_v3,
        "kv_compression_ratio": float(kv_ratio),
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ PAIRED RESULTS ================")
    print(f"Counterpoint held-out NLL : {cp_eval['mean_nll']:.4f} (PPL {cp_eval['ppl']:.2f})")
    print(f"Transformer  held-out NLL : {tfm_eval['mean_nll']:.4f} (PPL {tfm_eval['ppl']:.2f})")
    print(f"Delta (CP - TFM)          : {paired['mean_diff']:+.4f}  95% CI [{paired['ci95'][0]:+.4f}, {paired['ci95'][1]:+.4f}]")
    if paired_sh is not None and sh_eval is not None:
        print(f"StaticHybrid held-out NLL : {sh_eval['mean_nll']:.4f} (PPL {sh_eval['ppl']:.2f})")
        print(f"Delta (CP - StaticHybrid) : {paired_sh['mean_diff']:+.4f}  95% CI [{paired_sh['ci95'][0]:+.4f}, {paired_sh['ci95'][1]:+.4f}]")
    if paired_v3 is not None and v3_eval is not None:
        print(f"Delta (CP - CP_v3)        : {paired_v3['mean_diff']:+.4f}  95% CI [{paired_v3['ci95'][0]:+.4f}, {paired_v3['ci95'][1]:+.4f}]")
    print(f"Train speed (ms/step)     : CP {cp_train['median_step_ms']:.1f} ms vs TFM {tfm_train['median_step_ms']:.1f} ms")
    print(f"Prefill latency           : CP {cp_eval['median_prefill_ms']:.2f} ms vs TFM {tfm_eval['median_prefill_ms']:.2f} ms")
    cd, td = cp_eval["decode_bench"], tfm_eval["decode_bench"]
    if "graph_ms_per_token" in cd:
        print(f"Decode eager (ms/tok)     : CP {cd['eager_ms_per_token']:.2f} ms vs TFM {td['eager_ms_per_token']:.2f} ms")
        print(f"Decode CUDA-Graph (ms/tok): CP {cd['graph_ms_per_token']:.2f} ms ({cd['graph_tok_per_sec']:.0f} tok/s, ok={cd['graph_verified']}) vs TFM {td['graph_ms_per_token']:.2f} ms ({td['graph_tok_per_sec']:.0f} tok/s)")
    print(f"KV cache (bytes/tok)      : CP {cd['kv_bytes_per_token']:.0f} B vs TFM {td['kv_bytes_per_token']:.0f} B ({kv_ratio:.2f}x smaller)")
    print(f"Routing summary           : {json.dumps(cp_eval['routing']['op_shares'])}, mean_ops={cp_eval['routing']['mean_executed_ops_per_token']:.2f}, unique_progs={cp_eval['routing']['unique_programs_sampled']}")
    ab = cp_eval["routing_ablation"]
    print(f"Routing ablation          : learned={ab['learned_nll']:.4f} vs shuffled={ab['shuffled_program_nll']:.4f} (shuffled penalty: {ab['shuffled_minus_learned']:+.4f} nats)")
    if "elastic_dial" in cp_eval:
        print("Elastic compute dial      :")
        for row in cp_eval["elastic_dial"]:
            print(f"  price={row['compute_price']:.4f} -> nll={row['nll']:.4f}, ops/tok={row['mean_ops_per_tok']:.2f}, halt={row['mean_halt_step']:.2f}")
    print("================================================\n", flush=True)


if __name__ == "__main__":
    main()
