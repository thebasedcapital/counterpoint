"""v9 Long-Horizon 3-Way Endurance Benchmark (25M real DataDecide DCLM tokens).

Trains and evaluates up to three parameter-matched arms on the EXACT same deterministic
token stream and disjoint holdout cohort:
  1. CounterpointLM (2-core learned causal VM, MQA/MLA)
  2. StaticHybridLM (matched-param, matched-KV Gated DeltaNet + 2-MQA + SwiGLU control)
  3. ControlTransformerLM (matched-param Modern GQA + SwiGLU + RoPE + QK-Norm baseline)

Captures the multi-horizon scaling curve (e.g. 8M -> 16M -> 25M tokens at steps 2000,
4000, 6000), paired bootstrap 95% CIs, Counterpoint shuffled-program ablation, elastic
compute price sweep (0.0, 0.01, 0.025), and exact KV-cache bytes/token.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from counterpoint import (  # noqa: E402
    COMMIT,
    GLOBAL,
    INSTRUCTIONS,
    ControlTransformerLM,
    CounterpointLM,
    ExperimentConfig,
    StaticHybridConfig,
    StaticHybridLM,
)
from counterpoint.nn import count_parameters  # noqa: E402
from train.benchmark import (  # noqa: E402
    _amp_dtype,
    _cosine_lr,
    paired_bootstrap_ci,
    set_seed,
)
from train.data import Uint16TokenDataset  # noqa: E402

MODEL_ORDER = ("counterpoint", "static_hybrid", "transformer")
ELASTIC_PRICES = (0.0, 0.01, 0.025)


def build_static_hybrid_config(cfg: ExperimentConfig) -> StaticHybridConfig:
    """Build the exact parameter-matched (~29.04M) Static GDN-Hybrid control config."""
    c_ops = cfg.counterpoint.operators
    return StaticHybridConfig(
        vocab_size=cfg.counterpoint.vocab_size,
        d_model=cfg.counterpoint.d_model,
        n_layers=cfg.control.n_layers,
        attn_layers=(1, 4),
        max_seq_len=cfg.counterpoint.max_seq_len,
        tie_embeddings=cfg.counterpoint.tie_embeddings,
        local_heads=c_ops.local_heads,
        local_key_head_dim=c_ops.local_key_head_dim,
        local_value_head_dim=64,
        local_conv_kernel=c_ops.local_conv_kernel,
        local_alpha_bias=c_ops.local_alpha_bias,
        local_beta_bias=c_ops.local_beta_bias,
        local_chunk_size=c_ops.local_chunk_size,
        use_triton_wy=c_ops.use_triton_wy,
        num_heads=c_ops.num_heads,
        num_kv_heads=c_ops.num_kv_heads,
        head_dim=c_ops.head_dim,
        rope_theta=c_ops.rope_theta,
        global_output_gate=True,
        ffn_hidden_dim=704,
        rms_eps=c_ops.rms_eps,
        dropout=0.0,
    )


def build_model(name: str, cfg: ExperimentConfig) -> torch.nn.Module:
    if name == "counterpoint":
        return CounterpointLM(cfg.counterpoint)
    if name == "static_hybrid":
        return StaticHybridLM(build_static_hybrid_config(cfg))
    if name == "transformer":
        return ControlTransformerLM(cfg.control)
    raise ValueError(f"Unknown model arm {name!r}; expected one of {MODEL_ORDER}")


def resolve_token_splits(
    data_path: str | Path,
    *,
    train_end_token: int,
    batch_size: int,
    seq_len: int,
) -> tuple[Uint16TokenDataset, Uint16TokenDataset, dict[str, int]]:
    """Construct strictly disjoint train and validation datasets.

    For >= 33M-token shards (DataDecide DCLM), holds out [27_000_000, 33_000_000) and
    clamps training to <= 26_000_000. For smaller shards (e.g. smoke tests), uses the
    last 15% as disjoint validation and clamps train_end_token cleanly.
    """
    raw = np.memmap(data_path, dtype="<u2", mode="r")
    total_tokens = int(raw.shape[0])
    del raw

    min_stride = batch_size * (seq_len + 1)
    if total_tokens >= 33_000_000:
        val_start = 27_000_000
        val_end = 33_000_000
        train_end = min(train_end_token, 26_000_000, val_start)
    else:
        val_len = max(int(total_tokens * 0.15), min_stride + 1)
        if val_len >= total_tokens:
            raise ValueError(f"Shard too small ({total_tokens} tokens) for train+val split")
        val_start = total_tokens - val_len
        val_end = total_tokens
        train_end = min(train_end_token, val_start)

    if not (0 < train_end <= val_start < val_end <= total_tokens):
        raise ValueError(
            f"Invalid split bounds: train=[0, {train_end}), val=[{val_start}, {val_end}), total={total_tokens}"
        )

    train_data = Uint16TokenDataset(data_path, start_token=0, end_token=train_end)
    val_data = Uint16TokenDataset(data_path, start_token=val_start, end_token=val_end)
    meta = {
        "total_file_tokens": total_tokens,
        "train_start_token": 0,
        "train_end_token": train_end,
        "val_start_token": val_start,
        "val_end_token": val_end,
    }
    return train_data, val_data, meta


@torch.no_grad()
def evaluate_checkpoint(
    name: str,
    model: torch.nn.Module,
    val_data: Uint16TokenDataset,
    cfg: ExperimentConfig,
    device: torch.device,
    *,
    step: int,
    tokens_seen: int,
) -> dict[str, Any]:
    """Evaluate a model on the disjoint holdout cohort, KV bytes/tok, and CP diagnostics."""
    tcfg = cfg.train
    was_training = model.training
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
    lat_slice = latencies_ms[2:] if len(latencies_ms) > 2 else latencies_ms
    res: dict[str, Any] = {
        "step": step,
        "tokens": tokens_seen,
        "mean_nll": mean_nll,
        "ppl": float(math.exp(min(mean_nll, 20.0))),
        "batch_nlls": batch_nlls,
        "eval_tokens": tcfg.eval_batches * tcfg.batch_size * tcfg.seq_len,
        "median_prefill_ms": float(np.median(lat_slice)),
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
        res["ops_per_tok"] = mean_ops_per_tok
        res["routing"] = {
            "mean_halt_step": float(halts.mean()),
            "std_halt_step": float(halts.std()),
            "mean_executed_ops_per_token": mean_ops_per_tok,
            "op_shares": op_shares,
            "per_tick_shares": per_tick_shares,
            "unique_programs_sampled": len(unique_programs),
            "active_global_ticks": sorted(active_global_ticks),
        }

        ablate_n = min(16, tcfg.eval_batches)
        learned_nlls: list[float] = []
        shuffled_nlls: list[float] = []
        rng = torch.Generator(device=device).manual_seed(12345)
        for i in range(ablate_n):
            x, y = val_data.get_batch(i, batch_size=tcfg.batch_size, seq_len=tcfg.seq_len, device=device)
            with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_dt is not None):
                out_l = model(x, compute_price=eval_price, return_trace=True)
                learned_nlls.append(
                    float(
                        F.cross_entropy(
                            out_l["logits"].float().reshape(-1, out_l["logits"].shape[-1]),
                            y.reshape(-1),
                        ).item()
                    )
                )
                progs = out_l["trace"]["programs"]
                full_prog = torch.full(
                    (model.max_ticks, x.shape[0], x.shape[1]),
                    COMMIT,
                    dtype=torch.long,
                    device=device,
                )
                for tk, p_tk in enumerate(progs):
                    full_prog[tk] = p_tk
                perm = torch.randperm(x.shape[1], generator=rng, device=device)
                out_s = model(x, compute_price=eval_price, force_program=full_prog[:, :, perm])
                shuffled_nlls.append(
                    float(
                        F.cross_entropy(
                            out_s["logits"].float().reshape(-1, out_s["logits"].shape[-1]),
                            y.reshape(-1),
                        ).item()
                    )
                )
        res["routing_ablation"] = {
            "ablate_batches": ablate_n,
            "learned_nll": float(np.mean(learned_nlls)),
            "shuffled_program_nll": float(np.mean(shuffled_nlls)),
            "shuffled_minus_learned": float(np.mean(shuffled_nlls) - np.mean(learned_nlls)),
        }

        dial_results = []
        for price in ELASTIC_PRICES:
            p_nlls: list[float] = []
            p_ops: list[float] = []
            p_halts: list[float] = []
            for i in range(ablate_n):
                x, y = val_data.get_batch(i, batch_size=tcfg.batch_size, seq_len=tcfg.seq_len, device=device)
                with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_dt is not None):
                    o = model(x, compute_price=price, return_trace=True)
                p_nlls.append(
                    float(
                        F.cross_entropy(
                            o["logits"].float().reshape(-1, o["logits"].shape[-1]),
                            y.reshape(-1),
                        ).item()
                    )
                )
                p_ops.append(float(o["trace"]["exec_counts"].sum(dim=-1).mean().item()))
                p_halts.append(float(o["trace"]["halt_step"].float().mean().item()))
            dial_mean_nll = float(np.mean(p_nlls))
            dial_results.append({
                "compute_price": float(price),
                "nll": dial_mean_nll,
                "ppl": float(math.exp(min(dial_mean_nll, 20.0))),
                "mean_ops_per_tok": float(np.mean(p_ops)),
                "mean_halt_step": float(np.mean(p_halts)),
            })
        res["elastic_dial"] = dial_results
    else:
        n_layers = model.cfg.n_layers  # type: ignore[union-attr]
        res["ops_per_tok"] = float(2 * n_layers)

    # Exact KV-cache bytes/token measurement via use_cache=True
    max_seq = int(cfg.counterpoint.max_seq_len)
    prefill_len = min(256, max(max_seq // 2, 16))
    decode_len = min(64, max(max_seq - prefill_len, 1))
    prompt = torch.randint(0, cfg.control.vocab_size, (1, prefill_len), device=device)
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
        for _ in range(decode_len):
            step_out = (
                model(tok, cache=cache, use_cache=True, compute_price=eval_price, global_active_ticks=g_ticks)
                if is_cp
                else model(tok, cache=cache, use_cache=True)
            )
            cache = step_out["cache"]
            tok = step_out["logits"][:, -1:].argmax(dim=-1)

    seq_final = prefill_len + decode_len
    kv_bytes_total = int(cache.kv_bytes())
    kv_bytes_per_tok = float(kv_bytes_total / seq_final)
    elem_bytes = 2 if amp_dt in (torch.float16, torch.bfloat16) else 4
    kv_bytes_per_tok_fp16 = kv_bytes_per_tok * (2.0 / elem_bytes)
    res["decode_bench"] = {
        "prefill_len": prefill_len,
        "decode_len": decode_len,
        "kv_dtype": "float16" if amp_dt == torch.float16 else ("bfloat16" if amp_dt == torch.bfloat16 else "float32"),
        "kv_bytes_per_token": kv_bytes_per_tok,
        "kv_bytes_per_token_fp16": float(kv_bytes_per_tok_fp16),
        "total_cache_kb": float(
            (kv_bytes_total + (cache.local_state_bytes() if hasattr(cache, "local_state_bytes") else 0)) / 1024.0
        ),
    }

    if was_training:
        model.train()
    return res


def train_and_eval_arm(
    name: str,
    model: torch.nn.Module,
    train_data: Uint16TokenDataset,
    val_data: Uint16TokenDataset,
    cfg: ExperimentConfig,
    device: torch.device,
    *,
    eval_every: int,
) -> dict[str, Any]:
    """Train one arm and evaluate disjoint holdout at eval_every milestones."""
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
    eval_history: list[dict[str, Any]] = []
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

        step_price: float | None = None
        step_ticks: int | None = None
        if is_cp:
            scfg = cfg.counterpoint.scheduler
            if scfg.price_conditioned:
                if progress < 0.15 or rng.random() < 0.5:
                    step_price = scfg.compute_cost_coef
                elif scfg.price_sample_max > 0.0:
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

        step_num = step + 1
        tokens_seen = step_num * tokens_per_step
        if step == 0 or step_num % tcfg.log_every == 0 or step_num == tcfg.steps:
            row: dict[str, Any] = {
                "step": step_num,
                "tokens": tokens_seen,
                "lr": lr,
                "task_nll": task_loss_accum,
                "grad_norm": grad_norm,
                "step_ms": dt * 1000.0,
            }
            if is_cp:
                row["compute_loss"] = comp_loss_accum
            logs.append(row)
            print(
                f"[{name}] step {step_num:4d}/{tcfg.steps} | tok={tokens_seen/1e6:.2f}M | "
                f"nll={task_loss_accum:.4f} | gnorm={grad_norm:.2f} | {dt*1000:.1f} ms/step",
                flush=True,
            )

        if (eval_every > 0 and step_num % eval_every == 0) or step_num == tcfg.steps:
            ev = evaluate_checkpoint(
                name,
                model,
                val_data,
                cfg,
                device,
                step=step_num,
                tokens_seen=tokens_seen,
            )
            eval_history.append(ev)
            print(
                f"[{name} EVAL @ step {step_num}] val_nll={ev['mean_nll']:.4f} | "
                f"ppl={ev['ppl']:.2f} | ops/tok={ev['ops_per_tok']:.2f} | "
                f"kv={ev['decode_bench']['kv_bytes_per_token']:.0f} B/tok",
                flush=True,
            )

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        if device.type == "cuda"
        else 0.0
    )
    med_s = float(np.median(step_times[min(5, len(step_times) - 1) :]))
    train_summary = {
        "params": count_parameters(model),
        "total_tokens": tcfg.steps * tokens_per_step,
        "median_step_ms": med_s * 1000.0,
        "tokens_per_sec": float(tokens_per_step / max(med_s, 1e-9)),
        "peak_vram_mb": float(peak_vram_mb),
        "logs": logs,
    }
    return {
        "model": name,
        "params": train_summary["params"],
        "train": train_summary,
        "eval_history": eval_history,
        "final_eval": eval_history[-1],
    }


def build_combined_report(
    arm_results: dict[str, dict[str, Any]],
    *,
    cfg: ExperimentConfig,
    split_meta: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    """Assemble 3-way horizon curve, paired bootstrap 95% CIs, and KV/speed summary."""
    steps_seen: set[int] = set()
    by_model_step: dict[str, dict[int, dict[str, Any]]] = {}
    for mname, res in arm_results.items():
        smap = {int(ev["step"]): ev for ev in res["eval_history"]}
        by_model_step[mname] = smap
        steps_seen.update(smap.keys())

    horizon_curve: list[dict[str, Any]] = []
    for step in sorted(steps_seen):
        row: dict[str, Any] = {"step": step, "models": {}}
        tokens_val: int | None = None
        for mname in MODEL_ORDER:
            ev = by_model_step.get(mname, {}).get(step)
            if ev is not None:
                tokens_val = int(ev["tokens"])
                row["models"][mname] = {
                    "mean_nll": ev["mean_nll"],
                    "ppl": ev["ppl"],
                    "ops_per_tok": ev["ops_per_tok"],
                    "kv_bytes_per_token": ev["decode_bench"]["kv_bytes_per_token"],
                    "kv_bytes_per_token_fp16": ev["decode_bench"]["kv_bytes_per_token_fp16"],
                }
                if "routing_ablation" in ev:
                    row["models"][mname]["routing_ablation"] = ev["routing_ablation"]
                if "elastic_dial" in ev:
                    row["models"][mname]["elastic_dial"] = ev["elastic_dial"]
        row["tokens"] = tokens_val

        paired: dict[str, Any] = {}
        cp_ev = by_model_step.get("counterpoint", {}).get(step)
        sh_ev = by_model_step.get("static_hybrid", {}).get(step)
        tf_ev = by_model_step.get("transformer", {}).get(step)
        if cp_ev is not None and tf_ev is not None:
            paired["cp_minus_transformer"] = paired_bootstrap_ci(cp_ev["batch_nlls"], tf_ev["batch_nlls"])
        if cp_ev is not None and sh_ev is not None:
            paired["cp_minus_static_hybrid"] = paired_bootstrap_ci(cp_ev["batch_nlls"], sh_ev["batch_nlls"])
        if sh_ev is not None and tf_ev is not None:
            paired["static_hybrid_minus_transformer"] = paired_bootstrap_ci(sh_ev["batch_nlls"], tf_ev["batch_nlls"])
        row["paired_bootstrap_ci95"] = paired
        horizon_curve.append(row)

    final_summary: dict[str, Any] = {"models": {}, "paired_bootstrap_ci95": {}}
    for mname in MODEL_ORDER:
        if mname not in arm_results:
            continue
        res = arm_results[mname]
        fe = res["final_eval"]
        tr = res["train"]
        final_summary["models"][mname] = {
            "params": res["params"],
            "mean_nll": fe["mean_nll"],
            "ppl": fe["ppl"],
            "ops_per_tok": fe["ops_per_tok"],
            "kv_bytes_per_token": fe["decode_bench"]["kv_bytes_per_token"],
            "kv_bytes_per_token_fp16": fe["decode_bench"]["kv_bytes_per_token_fp16"],
            "tokens_per_sec": tr["tokens_per_sec"],
            "median_step_ms": tr["median_step_ms"],
            "peak_vram_mb": tr["peak_vram_mb"],
        }

    cp_res = arm_results.get("counterpoint")
    sh_res = arm_results.get("static_hybrid")
    tf_res = arm_results.get("transformer")
    if cp_res is not None and tf_res is not None:
        final_summary["paired_bootstrap_ci95"]["cp_minus_transformer"] = paired_bootstrap_ci(
            cp_res["final_eval"]["batch_nlls"], tf_res["final_eval"]["batch_nlls"]
        )
        tf_kv = tf_res["final_eval"]["decode_bench"]["kv_bytes_per_token"]
        cp_kv = cp_res["final_eval"]["decode_bench"]["kv_bytes_per_token"]
        final_summary["kv_compression_cp_vs_tfm"] = float(tf_kv / max(cp_kv, 1.0))
    if cp_res is not None and sh_res is not None:
        final_summary["paired_bootstrap_ci95"]["cp_minus_static_hybrid"] = paired_bootstrap_ci(
            cp_res["final_eval"]["batch_nlls"], sh_res["final_eval"]["batch_nlls"]
        )
    if sh_res is not None and tf_res is not None:
        final_summary["paired_bootstrap_ci95"]["static_hybrid_minus_transformer"] = paired_bootstrap_ci(
            sh_res["final_eval"]["batch_nlls"], tf_res["final_eval"]["batch_nlls"]
        )

    return {
        "name": cfg.name,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "config": cfg.to_dict(),
        "split": split_meta,
        "horizon_curve": horizon_curve,
        "final_summary": final_summary,
        "models": arm_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v9 3-way 25M-token endurance benchmark")
    parser.add_argument("--cp-config", type=str, default="configs/counterpoint_v4_30m.yaml")
    parser.add_argument("--data-path", type=str, default="/home/dell/data/counterpoint/dclm_part0_33m.bin")
    parser.add_argument("--out-dir", type=str, default="runs/v9_endurance_25m")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--eval-batches", type=int, default=64)
    parser.add_argument("--train-end-token", type=int, default=26_000_000)
    parser.add_argument("--models", type=str, default="counterpoint,static_hybrid,transformer")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    requested_models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in requested_models:
        if m not in MODEL_ORDER:
            raise ValueError(f"Unsupported model {m!r}; choose from {MODEL_ORDER}")

    cfg = ExperimentConfig.from_yaml(args.cp_config)
    cfg = dataclasses.replace(
        cfg,
        train=dataclasses.replace(
            cfg.train,
            seed=args.seed,
            steps=args.steps,
            eval_batches=args.eval_batches,
            warmup_steps=args.warmup_steps,
            log_every=args.log_every,
            data_path=args.data_path,
            out_dir=args.out_dir,
        ),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_data, val_data, split_meta = resolve_token_splits(
        args.data_path,
        train_end_token=args.train_end_token,
        batch_size=cfg.train.batch_size,
        seq_len=cfg.train.seq_len,
    )
    print(
        f"=== v9 Endurance Benchmark on {device} ({cfg.train.dtype}) ===\n"
        f"Config: {args.cp_config} | Data: {args.data_path}\n"
        f"Train tokens: [{split_meta['train_start_token']:,}, {split_meta['train_end_token']:,}) | "
        f"Val tokens: [{split_meta['val_start_token']:,}, {split_meta['val_end_token']:,})\n"
        f"Steps: {args.steps} ({args.steps * cfg.train.batch_size * cfg.train.grad_accum * cfg.train.seq_len / 1e6:.2f}M tok) | "
        f"Eval every: {args.eval_every} ({args.eval_batches} batches) | Models: {requested_models}",
        flush=True,
    )

    for name in requested_models:
        res_file = out_dir / f"results_{name}.json"
        if res_file.is_file() and not args.overwrite:
            print(f"[{name}] Found existing {res_file}; skipping training (pass --overwrite to retrain).", flush=True)
            continue
        model = build_model(name, cfg)
        print(f"[{name}] Built model with {count_parameters(model):,} params", flush=True)
        res = train_and_eval_arm(
            name,
            model,
            train_data,
            val_data,
            cfg,
            device,
            eval_every=args.eval_every,
        )
        torch.save(model.state_dict(), out_dir / f"{name}.pt")
        res_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    arm_results: dict[str, dict[str, Any]] = {}
    for name in MODEL_ORDER:
        res_file = out_dir / f"results_{name}.json"
        if res_file.is_file():
            arm_results[name] = json.loads(res_file.read_text(encoding="utf-8"))

    combined = build_combined_report(arm_results, cfg=cfg, split_meta=split_meta, device=device)
    combined_path = out_dir / "v9_endurance_results.json"
    combined_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    print("\n================ v9 ENDURANCE HORIZON CURVE ================")
    for row in combined["horizon_curve"]:
        tok_m = (row["tokens"] or 0) / 1e6
        parts = [f"step {row['step']:4d} ({tok_m:5.2f}M tok)"]
        for mname in MODEL_ORDER:
            if mname in row["models"]:
                m = row["models"][mname]
                parts.append(f"{mname}={m['mean_nll']:.4f} (ppl {m['ppl']:.2f}, {m['ops_per_tok']:.2f} ops)")
        print(" | ".join(parts))
        for k, ci in row["paired_bootstrap_ci95"].items():
            print(f"    {k}: {ci['mean_diff']:+.4f} 95% CI [{ci['ci95'][0]:+.4f}, {ci['ci95'][1]:+.4f}]")

    if "counterpoint" in arm_results:
        cp_fe = arm_results["counterpoint"]["final_eval"]
        ab = cp_fe["routing_ablation"]
        print(
            f"CP shuffled-program ablation: learned={ab['learned_nll']:.4f} vs "
            f"shuffled={ab['shuffled_program_nll']:.4f} (penalty={ab['shuffled_minus_learned']:+.4f})"
        )
        print(
            "CP elastic dial: "
            + ", ".join(
                f"p={d['compute_price']}: nll={d['nll']:.4f}, ops={d['mean_ops_per_tok']:.2f}"
                for d in cp_fe["elastic_dial"]
            )
        )
    print(f"Saved combined report -> {combined_path}")
    print("============================================================\n", flush=True)


if __name__ == "__main__":
    main()
