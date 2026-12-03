"""Algorithmic State-Tracking & Test-Time Compute Extrapolation Suite.

Inspired by StateBench (arXiv:2611.03094) and Fixed-Point Reasoners (NeurIPS 2026):
1. `S3GroupTracking`: Non-abelian S_3 permutation state tracking across sequence positions.
   Tests whether `signed_beta=True` (beta in (0, 2), negative Householder eigenvalues)
   unlocks non-aperiodic Krohn-Rhodes state tracking in Counterpoint's `LOCAL` (GDN)
   compared against `signed_beta=False`, `StaticHybridLM`, and `ControlTransformerLM`.
2. `MultiHopRecall`: Variable-depth pointer chasing for test-time clock extrapolation.
   Trains Counterpoint (with `max_train_ticks_min=4, max_ticks=8`, `h0_recall_init>0`,
   `use_residual_norm=True`, and 2-bank persistent MQA KV at `kv_write_ticks=(0, 3)`),
   `StaticHybridLM`, and `ControlTransformerLM` on hops d in {1, 2, 3}. Evaluates the
   EXACT SAME frozen Counterpoint checkpoint on both in-distribution (d in {1, 2, 3})
   and OOD deeper hops (d in {4, 5}) across `active_max_ticks in [4, 6, 8, 12, 16]`
   (plus zero-shot `TAPSController` at `12, 16`), while verifying constant KV cache
   bytes/tok across tick extrapolation.
"""
from __future__ import annotations

import argparse
import json
import math
import random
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

from counterpoint import (  # noqa: E402
    COMMIT,
    GLOBAL,
    INSTRUCTIONS,
    LOCAL,
    REFINE,
    ControlTransformerConfig,
    ControlTransformerLM,
    CounterpointConfig,
    CounterpointLM,
    OperatorConfig,
    SchedulerConfig,
    StaticHybridConfig,
    StaticHybridLM,
)
from counterpoint.nn import count_parameters  # noqa: E402
from counterpoint.taps import TAPSController  # noqa: E402

# ---------------------------------------------------------------------------
# S_3 non-abelian group definition (6 permutations of {0, 1, 2})
# ---------------------------------------------------------------------------
S3_PERMS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),  # 0: identity e
    (1, 0, 2),  # 1: (0 1)
    (0, 2, 1),  # 2: (1 2)
    (2, 1, 0),  # 3: (0 2)
    (1, 2, 0),  # 4: (0 1 2)
    (2, 0, 1),  # 5: (0 2 1)
)


def _build_s3_mul_table() -> list[list[int]]:
    perm_to_id = {p: i for i, p in enumerate(S3_PERMS)}
    table: list[list[int]] = []
    for a in S3_PERMS:
        row = []
        for b in S3_PERMS:
            composed = tuple(b[a[k]] for k in range(3))
            row.append(perm_to_id[composed])
        table.append(row)
    return table


S3_MUL: list[list[int]] = _build_s3_mul_table()
S3_MUL_NP = np.asarray(S3_MUL, dtype=np.int64)

# ---------------------------------------------------------------------------
# MultiHopRecall token vocabulary
# ---------------------------------------------------------------------------
MH_PAD = 0
MH_BOS = 1
MH_ARROW = 2
MH_START = 3
MH_HOPS = 4
MH_STEP = 5
MH_ANS = 6
MH_NOOP = 7
MH_HOPS_OFFSET = 8
MH_KEY_OFFSET = 16


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _round_mult(val: float, mult: int = 16) -> int:
    return max(mult, int(round(val / mult)) * mult)


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def _build_counterpoint_cfg(
    *,
    vocab_size: int,
    d_model: int,
    max_seq_len: int,
    max_ticks: int,
    max_train_ticks_min: int,
    signed_beta: bool,
    kv_write_ticks: tuple[int, ...],
    min_ticks: int,
    min_global_tick: int,
    use_cuda: bool,
    compute_cost_coef: float = 0.0005,
) -> CounterpointConfig:
    num_heads = max(d_model // 32, 2)
    head_dim = d_model // num_heads
    refine_dim = _round_mult(6.5 * d_model, 16)
    return CounterpointConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        max_seq_len=max_seq_len,
        max_ticks=max_ticks,
        num_cores=2,
        max_train_ticks_min=max_train_ticks_min,
        tie_embeddings=True,
        tick_lora_rank=16,
        program_conditioned_lora=True,
        h0_recall_init=0.05,
        operators=OperatorConfig(
            local_heads=num_heads,
            local_key_head_dim=head_dim,
            local_value_head_dim=head_dim,
            local_conv_kernel=4,
            local_chunk_size=64,
            use_triton_wy=use_cuda,
            signed_beta=signed_beta,
            num_heads=num_heads,
            num_kv_heads=1,
            head_dim=head_dim,
            num_sink_tokens=2,
            kv_write_ticks=kv_write_ticks,
            refine_hidden_dim=refine_dim,
        ),
        scheduler=SchedulerConfig(
            hidden_dim=max(d_model, 64),
            tick_embed_dim=16,
            gumbel_noise_std=0.35,
            min_ticks=min_ticks,
            min_global_tick=min_global_tick,
            halt_bias=-4.0 if compute_cost_coef == 0.0 else -2.0,
            compute_cost_coef=compute_cost_coef,
            local_cost=0.5,
            global_cost=0.8,
            refine_cost=0.5,
            price_conditioned=True,
            price_sample_max=0.0 if compute_cost_coef == 0.0 else 0.01,
            use_residual_norm=True,
            balance_bias_rate=0.01,
            balance_bias_decay=0.995,
            min_op_share=0.15,
        ),
    )


def _build_control_cfg(*, vocab_size: int, d_model: int, max_seq_len: int) -> ControlTransformerConfig:
    num_heads = max(d_model // 32, 2)
    head_dim = d_model // num_heads
    num_kv_heads = max(num_heads // 2, 1)
    while num_heads % num_kv_heads != 0 and num_kv_heads > 1:
        num_kv_heads -= 1
    return ControlTransformerConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=6,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        ffn_hidden_dim=_round_mult(2.5 * d_model, 16),
        max_seq_len=max_seq_len,
        tie_embeddings=True,
        qk_norm=True,
    )


def _build_static_hybrid_cfg(
    *, vocab_size: int, d_model: int, max_seq_len: int, use_cuda: bool
) -> StaticHybridConfig:
    num_heads = max(d_model // 32, 2)
    head_dim = d_model // num_heads
    return StaticHybridConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=6,
        attn_layers=(1, 4),
        max_seq_len=max_seq_len,
        tie_embeddings=True,
        local_heads=num_heads,
        local_key_head_dim=head_dim,
        local_value_head_dim=head_dim,
        local_conv_kernel=4,
        local_chunk_size=64,
        use_triton_wy=use_cuda,
        num_heads=num_heads,
        num_kv_heads=1,
        head_dim=head_dim,
        global_output_gate=True,
        ffn_hidden_dim=_round_mult(1.875 * d_model, 16),
    )


def _summarize_trace(trace: dict[str, Any]) -> dict[str, Any]:
    programs: list[torch.Tensor] = trace["programs"]
    alive_masks: list[torch.Tensor] = trace["alive_masks"]
    counts = torch.zeros(len(INSTRUCTIONS), dtype=torch.long)
    for op_t, alive_t in zip(programs, alive_masks):
        active_ops = op_t[alive_t].cpu()
        if active_ops.numel() > 0:
            counts += torch.bincount(active_ops, minlength=len(INSTRUCTIONS))
    total = max(int(counts.sum().item()), 1)
    shares = {name: float(counts[idx].item()) / total for idx, name in enumerate(INSTRUCTIONS)}
    halt_step = trace["halt_step"].float()
    return {
        "avg_ticks_all": float(halt_step.mean().item()),
        "avg_ticks_last_tok": float(halt_step[:, -1].mean().item()),
        "op_shares": shares,
    }


def _train_model(
    name: str,
    model: nn.Module,
    batch_fn,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    log_every: int,
) -> dict[str, Any]:
    model.to(device).train()
    is_cp = isinstance(model, CounterpointLM)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup_steps = max(1, min(steps // 10, 50))
    rng = np.random.default_rng(seed + 999)

    t0 = time.perf_counter()
    final_loss = float("nan")
    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, warmup_steps, lr, min_ratio=0.1)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        progress = step / max(steps - 1, 1)
        noise_scale = max(0.05, 1.0 - 0.95 * progress)
        use_balance = progress < 0.2

        x, y = batch_fn(step, batch_size, rng, device)
        optimizer.zero_grad(set_to_none=True)

        if is_cp:
            scfg = model.cfg.scheduler
            step_price: float | None = None
            if scfg.price_conditioned:
                r = rng.random()
                if progress < 0.15 or r < 0.35:
                    step_price = scfg.compute_cost_coef
                elif r < 0.70 or scfg.price_sample_max <= 0.0:
                    step_price = 0.0
                else:
                    lo = math.log(max(scfg.compute_cost_coef * 0.5, 1e-4))
                    hi = math.log(scfg.price_sample_max)
                    step_price = float(math.exp(rng.uniform(lo, hi)))

            step_ticks: int | None = None
            if model.cfg.max_train_ticks_min > 0 and progress >= 0.15 and rng.random() < 0.45:
                step_ticks = int(rng.integers(model.cfg.max_train_ticks_min, model.cfg.max_ticks + 1))

            out = model(
                x,
                targets=y,
                noise_scale=noise_scale,
                use_balance_bias=use_balance,
                compute_price=step_price,
                active_max_ticks=step_ticks,
            )
        else:
            out = model(x, targets=y)

        loss = out["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss encountered in {name} at step {step + 1}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        final_loss = float(out["task_loss"].detach().item())
        if step == 0 or (log_every > 0 and (step + 1) % log_every == 0) or step == steps - 1:
            print(
                f"  [{name}] step {step + 1:4d}/{steps} | task_loss={final_loss:.4f} | lr={cur_lr:.2e}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    return {
        "params": count_parameters(model),
        "train_final_task_loss": final_loss,
        "train_time_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Task 1: S3GroupTracking
# ---------------------------------------------------------------------------
def sample_s3_batch(
    batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    x_np = rng.integers(0, 6, size=(batch_size, seq_len), dtype=np.int64)
    y_np = np.empty_like(x_np)
    state = x_np[:, 0].copy()
    y_np[:, 0] = state
    for t in range(1, seq_len):
        state = S3_MUL_NP[state, x_np[:, t]]
        y_np[:, t] = state
    return torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)


@torch.no_grad()
def evaluate_s3(
    model: nn.Module,
    *,
    seq_lens: list[int],
    eval_samples: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    is_cp = isinstance(model, CounterpointLM)
    results: dict[str, Any] = {}
    for seq_len in seq_lens:
        rng = np.random.default_rng(seed + 10_000 + seq_len)
        total_correct = 0
        total_tokens = 0
        final_correct = 0
        final_count = 0
        late_correct = 0
        late_tokens = 0
        nll_sum = 0.0
        trace_ticks: list[float] = []
        op_counts = torch.zeros(len(INSTRUCTIONS), dtype=torch.float64)

        remaining = eval_samples
        while remaining > 0:
            bs = min(batch_size, remaining)
            remaining -= bs
            x, y = sample_s3_batch(bs, seq_len, rng, device)
            if is_cp:
                out = model(x, compute_price=0.0, return_trace=True)
                tr = _summarize_trace(out["trace"])
                trace_ticks.append(tr["avg_ticks_all"])
                for idx, op_name in enumerate(INSTRUCTIONS):
                    op_counts[idx] += tr["op_shares"][op_name]
            else:
                out = model(x)

            logits = out["logits"][:, :, :6].float()
            loss = F.cross_entropy(logits.reshape(-1, 6), y.reshape(-1), reduction="sum")
            nll_sum += float(loss.item())

            preds = logits.argmax(dim=-1)
            correct = preds == y
            total_correct += int(correct.sum().item())
            total_tokens += bs * seq_len
            final_correct += int(correct[:, -1].sum().item())
            final_count += bs
            half = seq_len // 2
            late_correct += int(correct[:, half:].sum().item())
            late_tokens += bs * (seq_len - half)

        entry: dict[str, Any] = {
            "seq_len": seq_len,
            "nll": nll_sum / max(total_tokens, 1),
            "token_acc": total_correct / max(total_tokens, 1),
            "late_half_acc": late_correct / max(late_tokens, 1),
            "final_pos_acc": final_correct / max(final_count, 1),
        }
        if is_cp and trace_ticks:
            op_shares = op_counts / max(float(op_counts.sum().item()), 1e-12)
            entry["avg_ticks"] = float(np.mean(trace_ticks))
            entry["op_shares"] = {
                name: float(op_shares[idx].item()) for idx, name in enumerate(INSTRUCTIONS)
            }
        results[str(seq_len)] = entry
    return results


def run_s3_task(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    print("\n=== Task 1: S3GroupTracking (Non-Abelian Permutation State Tracking) ===", flush=True)
    use_cuda = device.type == "cuda"
    vocab_size = 8
    train_len = args.s3_seq_len
    eval_lens = [train_len, train_len * 2]
    max_seq_len = max(256, max(eval_lens))

    def _batch_fn(_step: int, bs: int, rng: np.random.Generator, dev: torch.device):
        return sample_s3_batch(bs, train_len, rng, dev)

    models: dict[str, nn.Module] = {
        "cp_signed_beta": CounterpointLM(
            _build_counterpoint_cfg(
                vocab_size=vocab_size,
                d_model=args.d_model,
                max_seq_len=max_seq_len,
                max_ticks=6,
                max_train_ticks_min=0,
                signed_beta=True,
                kv_write_ticks=(1, 3),
                min_ticks=1,
                min_global_tick=1,
                use_cuda=use_cuda,
                compute_cost_coef=0.0,
            )
        ),
        "cp_unsigned_beta": CounterpointLM(
            _build_counterpoint_cfg(
                vocab_size=vocab_size,
                d_model=args.d_model,
                max_seq_len=max_seq_len,
                max_ticks=6,
                max_train_ticks_min=0,
                signed_beta=False,
                kv_write_ticks=(1, 3),
                min_ticks=1,
                min_global_tick=1,
                use_cuda=use_cuda,
                compute_cost_coef=0.0,
            )
        ),
        "static_hybrid": StaticHybridLM(
            _build_static_hybrid_cfg(
                vocab_size=vocab_size,
                d_model=args.d_model,
                max_seq_len=max_seq_len,
                use_cuda=use_cuda,
            )
        ),
        "control_tfm": ControlTransformerLM(
            _build_control_cfg(
                vocab_size=vocab_size,
                d_model=args.d_model,
                max_seq_len=max_seq_len,
            )
        ),
    }

    report: dict[str, Any] = {
        "train_seq_len": train_len,
        "eval_seq_lens": eval_lens,
        "models": {},
    }
    for idx, (m_name, model) in enumerate(models.items()):
        set_seed(args.seed + idx * 17)
        print(f"\n-- Training {m_name} (params={count_parameters(model):,}) --", flush=True)
        train_stats = _train_model(
            m_name,
            model,
            _batch_fn,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed + idx * 17,
            device=device,
            log_every=args.log_every,
        )
        eval_stats = evaluate_s3(
            model,
            seq_lens=eval_lens,
            eval_samples=args.eval_samples,
            batch_size=args.batch_size,
            seed=args.seed,
            device=device,
        )
        report["models"][m_name] = {
            **train_stats,
            "eval": eval_stats,
        }
        for sl in eval_lens:
            e = eval_stats[str(sl)]
            extra = (
                f" | ticks={e['avg_ticks']:.2f} local={e['op_shares']['local']:.2f}"
                if "avg_ticks" in e
                else ""
            )
            print(
                f"  [{m_name} @ T={sl}] acc={e['token_acc']:.3f} "
                f"late={e['late_half_acc']:.3f} final={e['final_pos_acc']:.3f} nll={e['nll']:.4f}{extra}",
                flush=True,
            )

    return report


# ---------------------------------------------------------------------------
# Task 2: MultiHopRecall (test-time clock extrapolation)
# ---------------------------------------------------------------------------
def sample_multihop_batch(
    batch_size: int,
    num_keys: int,
    hops_choices: list[int],
    rng: np.random.Generator,
    device: torch.device,
    *,
    random_prefix_pad: int = 0,
    num_queries: int = 6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate shuffled pointer-chasing table + packed latent multi-hop queries.

    Each query is `[MH_START, MH_KEY_OFFSET + k0_q, MH_HOPS_OFFSET + d_q, MH_ANS]`
    with target `MH_KEY_OFFSET + f^{d_q}(k0_q)` placed at the `MH_ANS` position.
    Returns `(input_ids, targets, ans_positions, hop_depths)` where
    `ans_positions` and `hop_depths` have shape `(batch_size, num_queries)`.
    """
    seqs: list[list[int]] = []
    ans_toks: list[list[int]] = []
    ans_pos: list[list[int]] = []
    hop_depths: list[list[int]] = []

    for _ in range(batch_size):
        cycle = rng.permutation(num_keys)
        next_ptr = np.empty(num_keys, dtype=np.int64)
        for i in range(num_keys):
            next_ptr[cycle[i]] = cycle[(i + 1) % num_keys]

        pair_order = rng.permutation(num_keys)
        prefix_n = int(rng.integers(0, random_prefix_pad + 1)) if random_prefix_pad > 0 else 0
        seq: list[int] = [MH_BOS] + [MH_NOOP] * prefix_n
        for k in pair_order:
            seq.extend((MH_KEY_OFFSET + int(k), MH_ARROW, MH_KEY_OFFSET + int(next_ptr[k])))

        k0_choices = rng.choice(num_keys, size=num_queries, replace=(num_queries > num_keys))
        q_pos: list[int] = []
        q_toks: list[int] = []
        q_hops: list[int] = []
        for q_idx in range(num_queries):
            d_q = int(rng.choice(hops_choices))
            if MH_HOPS_OFFSET + d_q >= MH_KEY_OFFSET:
                raise ValueError(
                    f"Hop depth {d_q} collides with key tokens (MH_HOPS_OFFSET={MH_HOPS_OFFSET}, MH_KEY_OFFSET={MH_KEY_OFFSET})"
                )
            k0_q = int(k0_choices[q_idx])
            cur = k0_q
            for _ in range(d_q):
                cur = int(next_ptr[cur])
            kd_q = cur

            seq.extend((MH_START, MH_KEY_OFFSET + k0_q, MH_HOPS_OFFSET + d_q, MH_ANS))
            q_pos.append(len(seq) - 1)
            q_toks.append(MH_KEY_OFFSET + kd_q)
            q_hops.append(d_q)

        ans_pos.append(q_pos)
        ans_toks.append(q_toks)
        hop_depths.append(q_hops)
        seqs.append(seq)

    max_len = max(len(s) for s in seqs)
    x_np = np.full((batch_size, max_len), MH_PAD, dtype=np.int64)
    y_np = np.full((batch_size, max_len), -100, dtype=np.int64)
    for b, seq in enumerate(seqs):
        x_np[b, : len(seq)] = seq
        for pos, tok in zip(ans_pos[b], ans_toks[b]):
            y_np[b, pos] = tok

    return (
        torch.from_numpy(x_np).to(device),
        torch.from_numpy(y_np).to(device),
        torch.tensor(ans_pos, dtype=torch.long, device=device),
        torch.tensor(hop_depths, dtype=torch.long, device=device),
    )


@torch.no_grad()
def evaluate_multihop(
    model: nn.Module,
    *,
    num_keys: int,
    hop_depths: list[int],
    eval_samples: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    active_max_ticks: int | None = None,
    num_queries: int = 6,
) -> dict[str, Any]:
    model.eval()
    is_cp = isinstance(model, CounterpointLM)
    per_hop: dict[str, Any] = {}
    kv_bytes_list: list[float] = []

    for d in hop_depths:
        rng = np.random.default_rng(seed + 20_000 + d)
        correct = 0
        total = 0
        nll_sum = 0.0
        ans_ticks: list[float] = []
        all_ticks: list[float] = []
        op_counts = torch.zeros(len(INSTRUCTIONS), dtype=torch.float64)

        remaining = eval_samples
        while remaining > 0:
            bs = min(batch_size, remaining)
            remaining -= bs
            x, y, ans_pos, _ = sample_multihop_batch(
                bs, num_keys, [d], rng, device, random_prefix_pad=0, num_queries=num_queries
            )
            T = x.shape[1]
            if is_cp:
                out = model(
                    x,
                    use_cache=True,
                    compute_price=0.0,
                    active_max_ticks=active_max_ticks,
                    return_trace=True,
                )
                tr = _summarize_trace(out["trace"])
                all_ticks.append(tr["avg_ticks_all"])
                b_idx = torch.arange(bs, device=device).unsqueeze(1).expand_as(ans_pos)
                ans_halt = out["trace"]["halt_step"].float()[b_idx, ans_pos]
                ans_ticks.append(float(ans_halt.mean().item()))
                for idx, op_name in enumerate(INSTRUCTIONS):
                    op_counts[idx] += tr["op_shares"][op_name]
            else:
                out = model(x, use_cache=True)
                b_idx = torch.arange(bs, device=device).unsqueeze(1).expand_as(ans_pos)

            kv_bytes_list.append(float(out["cache"].kv_bytes()) / float(bs * T))

            ans_logits = out["logits"][b_idx, ans_pos].float().reshape(-1, out["logits"].shape[-1])
            ans_targets = y[b_idx, ans_pos].reshape(-1)
            nll_sum += float(F.cross_entropy(ans_logits, ans_targets, reduction="sum").item())
            preds = ans_logits.argmax(dim=-1)
            correct += int((preds == ans_targets).sum().item())
            total += int(ans_targets.numel())

        hop_entry: dict[str, Any] = {
            "acc": correct / max(total, 1),
            "nll": nll_sum / max(total, 1),
        }
        if is_cp and ans_ticks:
            op_shares = op_counts / max(float(op_counts.sum().item()), 1e-12)
            hop_entry["avg_ticks_ans"] = float(np.mean(ans_ticks))
            hop_entry["avg_ticks_all"] = float(np.mean(all_ticks))
            hop_entry["op_shares"] = {
                name: float(op_shares[idx].item()) for idx, name in enumerate(INSTRUCTIONS)
            }
        per_hop[str(d)] = hop_entry

    id_hops = [d for d in hop_depths if d <= 3]
    ood_hops = [d for d in hop_depths if d >= 4]
    return {
        "active_max_ticks": active_max_ticks,
        "id_acc": float(np.mean([per_hop[str(d)]["acc"] for d in id_hops])) if id_hops else 0.0,
        "ood_acc": float(np.mean([per_hop[str(d)]["acc"] for d in ood_hops])) if ood_hops else 0.0,
        "kv_bytes_per_tok": float(np.mean(kv_bytes_list)) if kv_bytes_list else 0.0,
        "per_hop": per_hop,
    }


def run_multihop_task(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    print("\n=== Task 2: MultiHopRecall (Test-Time Clock Extrapolation) ===", flush=True)
    use_cuda = device.type == "cuda"
    num_keys = args.num_keys
    num_queries = 6
    vocab_size = max(64, MH_KEY_OFFSET + num_keys + 4)
    train_hops = [1, 2, 3]
    eval_hops = [1, 2, 3, 4, 5]
    tick_sweep = [4, 6, 8, 12, 16]
    taps_ticks = [12, 16]
    max_seq_len = max(256, 1 + 3 * num_keys + 4 * num_queries + 16)

    def _batch_fn(_step: int, bs: int, rng: np.random.Generator, dev: torch.device):
        x, y, _, _ = sample_multihop_batch(
            bs, num_keys, train_hops, rng, dev, random_prefix_pad=5, num_queries=num_queries
        )
        return x, y

    cp_model = CounterpointLM(
        _build_counterpoint_cfg(
            vocab_size=vocab_size,
            d_model=args.d_model,
            max_seq_len=max_seq_len,
            max_ticks=8,
            max_train_ticks_min=4,
            signed_beta=True,
            kv_write_ticks=(0, 3),
            min_ticks=2,
            min_global_tick=0,
            use_cuda=use_cuda,
        )
    )
    sh_model = StaticHybridLM(
        _build_static_hybrid_cfg(
            vocab_size=vocab_size,
            d_model=args.d_model,
            max_seq_len=max_seq_len,
            use_cuda=use_cuda,
        )
    )
    tfm_model = ControlTransformerLM(
        _build_control_cfg(
            vocab_size=vocab_size,
            d_model=args.d_model,
            max_seq_len=max_seq_len,
        )
    )

    models: dict[str, nn.Module] = {
        "counterpoint": cp_model,
        "static_hybrid": sh_model,
        "control_tfm": tfm_model,
    }

    report: dict[str, Any] = {
        "num_keys": num_keys,
        "num_queries_per_seq": num_queries,
        "train_hops": train_hops,
        "eval_hops": eval_hops,
        "tick_sweep": tick_sweep,
        "taps_ticks": taps_ticks,
        "models": {},
    }

    for idx, (m_name, model) in enumerate(models.items()):
        set_seed(args.seed + 100 + idx * 17)
        print(f"\n-- Training {m_name} (params={count_parameters(model):,}) --", flush=True)
        train_stats = _train_model(
            m_name,
            model,
            _batch_fn,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed + 100 + idx * 17,
            device=device,
            log_every=args.log_every,
        )

        if isinstance(model, CounterpointLM):
            sweep_results: dict[str, Any] = {}
            for t_max in tick_sweep:
                ev = evaluate_multihop(
                    model,
                    num_keys=num_keys,
                    hop_depths=eval_hops,
                    eval_samples=args.eval_samples,
                    batch_size=args.batch_size,
                    seed=args.seed,
                    device=device,
                    active_max_ticks=t_max,
                    num_queries=num_queries,
                )
                sweep_results[str(t_max)] = ev
                print(
                    f"  [counterpoint @ ticks={t_max:2d}] "
                    f"ID(1-3)={ev['id_acc']:.3f} OOD(4-5)={ev['ood_acc']:.3f} "
                    f"KV={ev['kv_bytes_per_tok']:.1f} B/tok",
                    flush=True,
                )

            taps_results: dict[str, Any] = {}
            orig_taps = model.taps
            try:
                model.taps = TAPSController().to(device)
                for t_max in taps_ticks:
                    ev = evaluate_multihop(
                        model,
                        num_keys=num_keys,
                        hop_depths=eval_hops,
                        eval_samples=args.eval_samples,
                        batch_size=args.batch_size,
                        seed=args.seed,
                        device=device,
                        active_max_ticks=t_max,
                        num_queries=num_queries,
                    )
                    taps_results[str(t_max)] = ev
                    print(
                        f"  [counterpoint+TAPS @ ticks={t_max:2d}] "
                        f"ID(1-3)={ev['id_acc']:.3f} OOD(4-5)={ev['ood_acc']:.3f} "
                        f"KV={ev['kv_bytes_per_tok']:.1f} B/tok",
                        flush=True,
                    )
            finally:
                model.taps = orig_taps

            kv_8 = sweep_results["8"]["kv_bytes_per_tok"]
            kv_16 = sweep_results["16"]["kv_bytes_per_tok"]
            report["models"][m_name] = {
                **train_stats,
                "kv_bytes_per_tok_8": kv_8,
                "kv_bytes_per_tok_16": kv_16,
                "kv_constant_8_to_16": abs(kv_8 - kv_16) < 1e-6,
                "tick_sweep": sweep_results,
                "taps_sweep": taps_results,
            }
        else:
            ev = evaluate_multihop(
                model,
                num_keys=num_keys,
                hop_depths=eval_hops,
                eval_samples=args.eval_samples,
                batch_size=args.batch_size,
                seed=args.seed,
                device=device,
                num_queries=num_queries,
            )
            report["models"][m_name] = {
                **train_stats,
                "eval": ev,
            }
            print(
                f"  [{m_name}] ID(1-3)={ev['id_acc']:.3f} OOD(4-5)={ev['ood_acc']:.3f} "
                f"KV={ev['kv_bytes_per_tok']:.1f} B/tok",
                flush=True,
            )

    return report


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="StateBench-inspired S_3 & MultiHop Clock Extrapolation Suite"
    )
    parser.add_argument("--task", choices=["s3", "multihop", "all"], default="all")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out-json", type=str, default="runs/statebench_extrap/results.json")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-samples", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--s3-seq-len", type=int, default=48)
    parser.add_argument("--num-keys", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available")
    device = torch.device(args.device)
    set_seed(args.seed)

    results: dict[str, Any] = {
        "config": {
            "task": args.task,
            "steps": args.steps,
            "device": args.device,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "eval_samples": args.eval_samples,
            "lr": args.lr,
            "d_model": args.d_model,
            "s3_seq_len": args.s3_seq_len,
            "num_keys": args.num_keys,
        }
    }

    if args.task in ("s3", "all"):
        results["s3"] = run_s3_task(args, device)
    if args.task in ("multihop", "all"):
        results["multihop"] = run_multihop_task(args, device)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
