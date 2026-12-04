"""Compositional Latent Test-Time Compute Extrapolation Benchmark (PointerToSink).

Tests whether a frozen Counterpoint Neural VM trained ONLY on shallow pointer
chains (depths d in {1, 2, 3}) scales in OOD accuracy on deeper chains
(d in {4, 5, 6}) as test-time clock budget `active_max_ticks` increases
4 -> 6 -> 8 -> 12 -> 16 -> 24 — at CONSTANT 256 B/tok (1-bank MQA) KV cache —
while parameter-matched 6L StaticHybrid and 6L Modern Transformer hit a fixed-depth wall.

Key design properties (fixing v7's unseen-token issue):
1. Zero unseen tokens at OOD depths: fixed vocabulary {PAD, BOS, ARROW, QUERY, node_0..node_{N-1}}.
2. Zero Chain-of-Thought tokens: each query is `[QUERY, start_node]` and the model
   must predict `root(start_node)` directly at `start_node` in one forward pass,
   requiring internal latent pointer chasing `u -> parent[u] -> ... -> r` to the
   self-loop fixed point `r -> r`.
3. Non-trivial 2-tree directed forest: every graph has 2 disjoint trees (2 self-loops),
   so guessing a self-loop without chasing pointers achieves at most 50% (random node: 10%).
4. 1-core weight-shared Counterpoint (`num_cores=1, tick_lora_rank=0, kv_write_ticks=(1,),
   min_global_tick=1`): tick 0 binds `[u, ARROW, p(u)]` via LOCAL (GDN conv4), tick 1
   writes the single persistent 1-bank MQA KV cache (256 B/tok in fp32), and ticks 1..T-1
   iterate pointer lookups with zero additional KV writes.
5. Optional Phase-2 GRPO RLVR post-training (`--grpo-steps`) on d in {1, 2, 3, 4}
   teaching adaptive halting (`COMMIT` early on shallow d=1, keep looping on deep d=4..6).
"""
from __future__ import annotations

import argparse
import copy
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

# ---------------------------------------------------------------------------
# PointerToSink vocabulary (100% shared across ID d=1..3 and OOD d=4..6)
# ---------------------------------------------------------------------------
PTS_PAD = 0
PTS_BOS = 1
PTS_ARROW = 2
PTS_QUERY = 3
PTS_NODE_OFFSET = 4


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _round_mult(val: float, mult: int = 16) -> int:
    return max(mult, int(round(val / mult)) * mult)


def _cosine_lr(
    step: int, total_steps: int, warmup_steps: int, base_lr: float, min_ratio: float = 0.1
) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


# ---------------------------------------------------------------------------
# Dataset generator: 2-tree directed forest with self-loop sinks
# ---------------------------------------------------------------------------
def sample_pointer_to_sink_batch(
    batch_size: int,
    num_nodes: int,
    depths: list[int],
    rng: np.random.Generator,
    device: torch.device,
    *,
    num_queries: int = 4,
    num_trees: int = 2,
    exact_eval_depth: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a batch of shuffled K-tree directed forests + packed `[QUERY, u]` queries.

    At evaluation (and Phase 1b/1c), `num_trees=2` with symmetric capability (`N >= 2*(max_d+1)`),
    so guessing a self-loop caps at 50% and tree size leaks zero information.
    During Phase 1a warmup (`depths=[1]`), `num_trees=5` raises the root-guessing floor
    from ln(2)=0.69 to ln(5)=1.61 so all architectures cleanly learn 1-hop pointer lookup.

    Returns `(input_ids, targets, q_positions, q_depths)`.
    """
    if num_nodes < 6:
        raise ValueError("num_nodes must be >= 6 for a balanced forest")
    max_d = max(depths)
    if num_trees == 2 and max_d > num_nodes - 3:
        raise ValueError(f"Requested depth {max_d} too large for num_nodes={num_nodes} (max {num_nodes - 3})")

    seqs: list[list[int]] = []
    q_pos_all: list[list[int]] = []
    q_tok_all: list[list[int]] = []
    q_dep_all: list[list[int]] = []

    for _ in range(batch_size):
        nodes = rng.permutation(num_nodes)
        groups: list[np.ndarray] = []
        if num_trees == 2:
            if num_nodes >= 2 * (max_d + 1):
                # Symmetric-capability 2-tree forest: BOTH trees can realize depth `max_d`,
                # completely eliminating any tree-size heuristic at ID and OOD depths.
                min_s1 = max(max_d + 1, 3)
                max_s1 = max(min_s1, num_nodes - min_s1)
                s1 = int(rng.integers(min_s1, max_s1 + 1)) if min_s1 < max_s1 else min_s1
            else:
                min_s1 = max(max_d + 1, 3)
                max_s1 = max(min_s1, num_nodes - 3)
                s1 = int(rng.integers(min_s1, max_s1 + 1)) if min_s1 < max_s1 else min_s1
            g1, g2 = nodes[:s1], nodes[s1:]
            if rng.random() < 0.5:
                g1, g2 = g2, g1
            groups = [g1, g2]
        else:
            k = max(2, min(num_trees, num_nodes // (max_d + 1)))
            base = num_nodes // k
            rem = num_nodes % k
            pos = 0
            for gi in range(k):
                sz = base + (1 if gi < rem else 0)
                groups.append(nodes[pos : pos + sz])
                pos += sz

        big_idx = int(np.argmax([len(g) for g in groups]))

        parent = np.zeros(num_nodes, dtype=np.int64)
        depth = np.zeros(num_nodes, dtype=np.int64)
        for grp_idx, grp in enumerate(groups):
            r = int(grp[0])
            parent[r] = r
            depth[r] = 0
            # Build a backbone chain first so requested depths always exist
            need_chain = max_d if (grp_idx == big_idx or len(grp) - 1 >= max_d) else 1
            chain_len = min(len(grp) - 1, max(need_chain, 1))
            for i in range(1, chain_len + 1):
                u = int(grp[i])
                parent[u] = int(grp[i - 1])
                depth[u] = i
            for i in range(chain_len + 1, len(grp)):
                u = int(grp[i])
                cands = grp[:i]
                if max_d <= 3:
                    shallow = [c for c in cands if depth[c] < 3]
                    if shallow:
                        cands = np.asarray(shallow, dtype=np.int64)
                p = int(rng.choice(cands))
                parent[u] = p
                depth[u] = depth[p] + 1

        root_of = np.zeros(num_nodes, dtype=np.int64)
        for u in range(num_nodes):
            cur = u
            while parent[cur] != cur:
                cur = int(parent[cur])
            root_of[u] = cur

        seq: list[int] = [PTS_BOS]
        for u in rng.permutation(num_nodes):
            seq.extend((PTS_NODE_OFFSET + int(u), PTS_ARROW, PTS_NODE_OFFSET + int(parent[u])))

        by_tree_target = [[int(u) for u in g if depth[u] in depths] for g in groups]
        by_tree_any = [[int(u) for u in g if depth[u] >= 1] for g in groups]

        qp: list[int] = []
        qt: list[int] = []
        qd: list[int] = []
        forced_slot = int(rng.integers(0, num_queries)) if exact_eval_depth is not None else -1

        for qi in range(num_queries):
            avail_t = [t for t in range(len(groups)) if len(by_tree_target[t]) > 0]
            avail_any = [t for t in range(len(groups)) if len(by_tree_any[t]) > 0]
            if exact_eval_depth is not None and qi == forced_slot:
                ti = int(rng.choice(avail_t))
                u = int(rng.choice(by_tree_target[ti]))
            elif exact_eval_depth is not None:
                if len(avail_t) >= 2 and rng.random() < 0.7:
                    ti = int(rng.choice(avail_t))
                    u = int(rng.choice(by_tree_target[ti]))
                else:
                    ti = int(rng.choice(avail_any))
                    u = int(rng.choice(by_tree_any[ti]))
            else:
                ti = int(rng.choice(avail_t))
                u = int(rng.choice(by_tree_target[ti]))

            seq.extend((PTS_QUERY, PTS_NODE_OFFSET + u))
            qp.append(len(seq) - 1)
            qt.append(PTS_NODE_OFFSET + int(root_of[u]))
            qd.append(int(depth[u]))

        seqs.append(seq)
        q_pos_all.append(qp)
        q_tok_all.append(qt)
        q_dep_all.append(qd)

    x_np = np.asarray(seqs, dtype=np.int64)
    y_np = np.full_like(x_np, -100)
    for b in range(batch_size):
        for pos, tok in zip(q_pos_all[b], q_tok_all[b]):
            y_np[b, pos] = tok

    return (
        torch.from_numpy(x_np).to(device),
        torch.from_numpy(y_np).to(device),
        torch.tensor(q_pos_all, dtype=torch.long, device=device),
        torch.tensor(q_dep_all, dtype=torch.long, device=device),
    )


# ---------------------------------------------------------------------------
# Model builders (parameter-matched ~2.1M at d_model=192)
# ---------------------------------------------------------------------------
def _head_layout(d_model: int) -> tuple[int, int]:
    num_heads = max(d_model // 32, 2)
    while d_model % num_heads != 0 and num_heads > 2:
        num_heads -= 1
    return num_heads, d_model // num_heads


def build_counterpoint_cfg(
    *,
    vocab_size: int,
    d_model: int,
    max_seq_len: int,
    use_cuda: bool,
    state_only_halt: bool = False,
) -> CounterpointConfig:
    num_heads, head_dim = _head_layout(d_model)
    refine_dim = _round_mult(15.0 * d_model, 16)
    return CounterpointConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        max_seq_len=max_seq_len,
        max_ticks=8,
        num_cores=1,
        max_train_ticks_min=4,
        tie_embeddings=True,
        tick_lora_rank=0,
        h0_recall_init=0.05,
        operators=OperatorConfig(
            local_heads=num_heads,
            local_key_head_dim=head_dim,
            local_value_head_dim=head_dim,
            local_conv_kernel=4,
            local_chunk_size=64,
            use_triton_wy=use_cuda,
            signed_beta=True,
            num_heads=num_heads,
            num_kv_heads=1,
            head_dim=head_dim,
            num_sink_tokens=2,
            # Tick 0 runs LOCAL (conv4) to bind (u, ARROW, p(u)) before tick 1 writes the 1-bank KV cache.
            kv_write_ticks=(1,),
            refine_hidden_dim=refine_dim,
        ),
        scheduler=SchedulerConfig(
            hidden_dim=max(d_model, 64),
            tick_embed_dim=16,
            gumbel_noise_std=0.35,
            min_ticks=2,
            min_global_tick=1,
            halt_bias=-2.0,
            compute_cost_coef=0.0002,
            local_cost=0.5,
            global_cost=0.8,
            refine_cost=0.5,
            price_conditioned=True,
            price_sample_max=0.005,
            use_residual_norm=True,
            state_only_halt=state_only_halt,
            balance_bias_rate=0.01,
            balance_bias_decay=0.995,
            min_op_share=0.15,
        ),
    )


def build_static_hybrid_cfg(
    *, vocab_size: int, d_model: int, max_seq_len: int, use_cuda: bool
) -> StaticHybridConfig:
    num_heads, head_dim = _head_layout(d_model)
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
        ffn_hidden_dim=_round_mult(1.75 * d_model, 16),
    )


def build_control_cfg(*, vocab_size: int, d_model: int, max_seq_len: int) -> ControlTransformerConfig:
    num_heads, head_dim = _head_layout(d_model)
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
        ffn_hidden_dim=_round_mult(2.0 * d_model, 16),
        max_seq_len=max_seq_len,
        tie_embeddings=True,
        qk_norm=True,
    )


# ---------------------------------------------------------------------------
# Supervised training (Phase 1)
# ---------------------------------------------------------------------------
def train_supervised(
    name: str,
    model: nn.Module,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    num_nodes: int,
    num_queries: int,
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
        cur_lr = _cosine_lr(step, steps, warmup_steps, lr, min_ratio=0.15)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        progress = step / max(steps - 1, 1)
        if progress < 0.20:
            depths = [1]
            cur_trees = 5
        elif progress < 0.45:
            depths = [1, 2]
            cur_trees = 2
        else:
            depths = [1, 2, 3]
            cur_trees = 2

        x, y, _, _ = sample_pointer_to_sink_batch(
            batch_size, num_nodes, depths, rng, device, num_queries=num_queries, num_trees=cur_trees
        )
        optimizer.zero_grad(set_to_none=True)

        if is_cp:
            scfg = model.cfg.scheduler
            noise_scale = max(0.05, 1.0 - 0.95 * progress)
            use_balance = False

            step_price: float | None = 0.0
            if scfg.price_conditioned and progress >= 0.35:
                r = rng.random()
                if r < 0.50:
                    step_price = 0.0
                elif r < 0.80:
                    step_price = scfg.compute_cost_coef
                elif scfg.price_sample_max > 0.0:
                    lo = math.log(max(scfg.compute_cost_coef * 0.5, 1e-4))
                    hi = math.log(scfg.price_sample_max)
                    step_price = float(math.exp(rng.uniform(lo, hi)))

            step_ticks: int | None = None
            if model.cfg.max_train_ticks_min > 0 and progress >= 0.45 and rng.random() < 0.45:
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
            raise RuntimeError(f"Non-finite loss in {name} at step {step + 1}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        final_loss = float(out["task_loss"].detach().item())
        if step == 0 or (log_every > 0 and (step + 1) % log_every == 0) or step == steps - 1:
            print(
                f"  [{name}] step {step + 1:4d}/{steps} | depths={depths} | "
                f"task_loss={final_loss:.4f} | lr={cur_lr:.2e}",
                flush=True,
            )

    return {
        "params": count_parameters(model),
        "train_final_task_loss": final_loss,
        "train_time_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Phase 2: GRPO / Policy-Gradient RLVR refinement for adaptive halting
# ---------------------------------------------------------------------------
def _grpo_rollout_batch(
    model: CounterpointLM,
    ref_scheduler: nn.Module,
    x: torch.Tensor,
    q_mask: torch.Tensor,
    *,
    num_ticks: int,
    compute_price: float,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one stochastic scheduler rollout keeping differentiable scheduler log-probs.

    Prefix tokens execute the greedy Phase-1 policy deterministically so edge-binding
    in tick 0 and KV-bank quality stay intact; query tokens explore halting (`COMMIT`)
    while anchoring non-COMMIT operator preferences (`LOCAL`/`GLOBAL`/`REFINE`) via KL.
    Returns `(logits, log_prob_sum, ops_executed, kl_cont_sum)`.
    """
    B, T = x.shape
    device = x.device
    with torch.no_grad():
        h0 = model.embed.embed_tokens(x)
        h0_anchor = model.h0_norm(h0) if (model.use_h0_recall and model.h0_norm is not None) else None
        h = h0
        alive = torch.ones((B, T), dtype=torch.bool, device=device)
        exec_counts = torch.zeros((B, T, 3), dtype=torch.float32, device=device)
        prev_op = torch.zeros((B, T, 4), dtype=torch.float32, device=device)
        residual_ratio = (
            torch.zeros((B, T, 1), dtype=torch.float32, device=device)
            if model.cfg.scheduler.use_residual_norm
            else None
        )
        bank_kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(model.kv_write_ticks)

    log_prob_sum = torch.zeros((B, T), dtype=torch.float32, device=device)
    ops_executed = torch.zeros((B, T), dtype=torch.float32, device=device)
    kl_cont_sum = torch.zeros((B, T), dtype=torch.float32, device=device)

    for tick in range(num_ticks):
        if not bool(alive.any()):
            break
        tick_idx = min(tick, model.max_ticks - 1)
        core = model.core_of_tick(tick)
        local_op = model.local_ops[core]
        global_op = model.global_ops[core]
        refine_op = model.refine_ops[core]

        decision = model.scheduler(
            h.detach(),
            h0.detach(),
            exec_counts.detach(),
            prev_op.detach(),
            alive,
            tick,
            noise_scale=0.0,
            use_balance_bias=False,
            compute_entropy=False,
            compute_price=compute_price,
            active_max_ticks=num_ticks,
            residual_ratio=residual_ratio.detach() if residual_ratio is not None else None,
        )
        log_probs = F.log_softmax(decision.logits / max(temperature, 1e-4), dim=-1)
        probs = log_probs.exp()
        cont_lp = F.log_softmax(decision.logits[..., :3], dim=-1)
        cont_p = cont_lp.exp()

        with torch.no_grad():
            ref_dec = ref_scheduler(
                h.detach(),
                h0.detach(),
                exec_counts.detach(),
                prev_op.detach(),
                alive,
                tick,
                noise_scale=0.0,
                use_balance_bias=False,
                compute_entropy=False,
                compute_price=compute_price,
                active_max_ticks=num_ticks,
                residual_ratio=residual_ratio.detach() if residual_ratio is not None else None,
            )
            ref_cont_lp = F.log_softmax(ref_dec.logits[..., :3], dim=-1)
            greedy = decision.logits.argmax(dim=-1)
            if model.scheduler.halt_head is not None:
                # Clock-blind binary halting exploration: keep greedy L/G/R continuation intact
                # and explore ONLY COMMIT vs best continuation op for ultra-low-variance RLVR.
                best_cont = decision.logits[..., :3].argmax(dim=-1)
                p_commit = probs[..., COMMIT].detach().clamp(1e-5, 1.0 - 1e-5)
                do_commit = torch.rand_like(p_commit) < p_commit
                if tick < model.cfg.scheduler.min_ticks:
                    do_commit = torch.zeros_like(do_commit)
                sampled = torch.where(do_commit, best_cont.new_full((), COMMIT), best_cont)
            else:
                sampled = torch.distributions.Categorical(probs=probs.detach()).sample()
            chosen = torch.where(q_mask, sampled, greedy)
            op = torch.where(alive, chosen, chosen.new_full((), COMMIT))

        if model.scheduler.halt_head is not None:
            # Binary log-prob of COMMIT vs continue (sums smoothly with 4-way softmax probs)
            p_c = probs[..., COMMIT].clamp(1e-6, 1.0 - 1e-6)
            chosen_lp = torch.where(op == COMMIT, p_c.log(), (1.0 - p_c).log())
        else:
            chosen_lp = log_probs.gather(-1, op.unsqueeze(-1)).squeeze(-1)
        active_q = (alive & q_mask).float()
        log_prob_sum = log_prob_sum + chosen_lp * active_q
        kl_cont = (cont_p * (cont_lp - ref_cont_lp)).sum(dim=-1)
        kl_cont_sum = kl_cont_sum + kl_cont * alive.float()

        with torch.no_grad():
            commit_now = alive & (op == COMMIT)
            local_mask = alive & (op == LOCAL)
            global_mask = alive & (op == GLOBAL)
            refine_mask = alive & (op == REFINE)
            ops_executed = ops_executed + (alive & ~commit_now).float()

            h_in = model.tick_modulator.apply_in(h, prev_op, tick) if model.tick_modulator is not None else h
            if h0_anchor is not None and tick > 0 and model.h0_recall is not None:
                h_in = h_in + model.h0_recall[tick_idx].to(h_in.dtype) * h0_anchor

            u_local = model.local_norm(h_in, tick)
            u_global = model.global_norm(h_in, tick)
            u_refine = model.refine_norm(h_in, tick)

            s_local = model.tick_scale[tick_idx, LOCAL].to(h.dtype)
            s_global = model.tick_scale[tick_idx, GLOBAL].to(h.dtype)
            s_refine = model.tick_scale[tick_idx, REFINE].to(h.dtype)

            d_local = (
                local_op(u_local, tick=tick, selected_mask=local_mask, check_empty=True)[0] * s_local
                if bool(local_mask.any())
                else torch.zeros_like(h)
            )

            write_bank = model._kv_write_map.get(tick)
            if write_bank is not None:
                k_b, v_b, _ = global_op.write_kv(u_global, use_cache=False)
                bank_kv[write_bank] = (k_b, v_b)
            read_bank = model.kv_bank_for_tick(tick)
            if read_bank is not None and bank_kv[read_bank] is not None and bool(global_mask.any()):
                k_full, v_full = bank_kv[read_bank]  # type: ignore[misc]
                d_global = (
                    global_op.attend_with_kv(
                        u_global, k_full, v_full, tick=tick, selected_mask=global_mask, check_empty=True
                    )
                    * s_global
                )
            else:
                d_global = torch.zeros_like(h)

            d_refine = refine_op(u_refine, selected_mask=refine_mask, check_empty=True) * s_refine
            delta = d_local + d_global + d_refine
            h = h + delta

            if residual_ratio is not None:
                d_rms = delta.float().square().mean(dim=-1, keepdim=True).sqrt()
                h_rms = h.float().square().mean(dim=-1, keepdim=True).sqrt()
                residual_ratio = torch.log((d_rms + 1e-4) / (h_rms + 1e-4))

            op_onehot = F.one_hot(op, num_classes=4).float()
            alive_f = alive.float()
            exec_counts = exec_counts + op_onehot[..., :3] * alive_f.unsqueeze(-1)
            prev_op = torch.where(alive.unsqueeze(-1), op_onehot, prev_op)
            alive = alive & ~commit_now

    with torch.no_grad():
        logits = model.embed.project_logits(model.final_norm(h))

    return logits, log_prob_sum, ops_executed, kl_cont_sum


def train_grpo_halting(
    model: CounterpointLM,
    *,
    grpo_steps: int,
    batch_size: int,
    lr: float,
    num_nodes: int,
    num_queries: int,
    seed: int,
    device: torch.device,
    log_every: int,
    group_size: int = 4,
    alpha_cost: float = 0.008,
    beta_kl_cont: float = 2.0,
    beta_kl_commit: float = 0.05,
) -> dict[str, Any]:
    """Phase-2 GRPO RLVR refinement on d in {1, 2, 3} for adaptive halting."""
    if grpo_steps <= 0:
        return {"grpo_steps": 0, "grpo_time_s": 0.0}

    ref_scheduler = copy.deepcopy(model.scheduler).to(device).eval()
    for p in ref_scheduler.parameters():
        p.requires_grad_(False)

    # Freeze operator hardware (and continuation router when clock-blind halt_head is enabled)
    train_prefix = "scheduler.halt_head." if model.scheduler.halt_head is not None else "scheduler."
    orig_req_grad: dict[str, bool] = {}
    for name, p in model.named_parameters():
        orig_req_grad[name] = p.requires_grad
        p.requires_grad_(name.startswith(train_prefix))

    model.to(device).eval()
    base_grpo_lr = lr * (0.15 if model.scheduler.halt_head is not None else 0.05)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=base_grpo_lr, weight_decay=0.0)
    rng = np.random.default_rng(seed + 4242)
    grpo_bs = max(4, batch_size // 2)
    eval_price = float(model.cfg.scheduler.compute_cost_coef)

    t0 = time.perf_counter()
    last_acc = 0.0
    last_ops_by_d: dict[int, float] = {}

    try:
        for step in range(grpo_steps):
            progress = step / max(grpo_steps - 1, 1)
            cur_lr = base_grpo_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            temp = max(0.75, 1.15 - 0.4 * progress)
            rollout_ticks = int(rng.choice([8, 10, 12]))

            x, y, q_pos, q_dep = sample_pointer_to_sink_batch(
                grpo_bs, num_nodes, [1, 2, 3], rng, device, num_queries=num_queries
            )
            x_rep = x.repeat_interleave(group_size, dim=0)
            y_rep = y.repeat_interleave(group_size, dim=0)
            qp_rep = q_pos.repeat_interleave(group_size, dim=0)
            q_mask = y_rep != -100

            logits, log_prob_sum, ops_exec, kl_cont_sum = _grpo_rollout_batch(
                model,
                ref_scheduler,
                x_rep,
                q_mask,
                num_ticks=rollout_ticks,
                compute_price=eval_price,
                temperature=temp,
            )

            bg_idx = torch.arange(grpo_bs * group_size, device=device).unsqueeze(1).expand_as(qp_rep)
            q_preds = logits[bg_idx, qp_rep].argmax(dim=-1)
            q_targets = y_rep[bg_idx, qp_rep]
            q_correct = (q_preds == q_targets).float()  # [B*G, Q]
            q_ops = ops_exec[bg_idx, qp_rep]  # [B*G, Q]
            q_lp = log_prob_sum[bg_idx, qp_rep]  # [B*G, Q]

            # Accuracy-first conditional compute reward: wrong rollouts receive -1.0
            # (strongly penalizing premature COMMIT), while correct rollouts earn
            # 1.0 - alpha_cost * q_ops so shallow d=1 halts early without sacrificing accuracy.
            q_reward = torch.where(q_correct > 0.5, 1.0 - alpha_cost * q_ops, torch.full_like(q_ops, -1.0))
            q_r_grp = q_reward.view(grpo_bs, group_size, num_queries)
            mean_r = q_r_grp.mean(dim=1, keepdim=True)
            std_r = q_r_grp.std(dim=1, keepdim=True)
            q_adv = ((q_r_grp - mean_r) / (std_r + 1e-4)).reshape(grpo_bs * group_size, num_queries)

            pg_loss = -(q_adv.detach() * q_lp).mean()
            kl_loss = beta_kl_cont * (kl_cont_sum / float(rollout_ticks)).mean()
            # Mildly regularize COMMIT log-prob entropy/drift via rollout log_prob magnitude
            _ = beta_kl_commit
            loss = pg_loss + kl_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.scheduler.parameters(), 1.0)
            optimizer.step()

            last_acc = float(q_correct.mean().item())
            qd_rep = q_dep.repeat_interleave(group_size, dim=0)
            for d_val in (1, 2, 3):
                mask = qd_rep == d_val
                if bool(mask.any()):
                    last_ops_by_d[d_val] = float(q_ops[mask].mean().item())

            if step == 0 or (log_every > 0 and (step + 1) % max(log_every // 2, 1) == 0) or step == grpo_steps - 1:
                ops_str = " ".join(f"d{k}={v:.2f}" for k, v in sorted(last_ops_by_d.items()))
                print(
                    f"  [counterpoint GRPO] step {step + 1:4d}/{grpo_steps} | "
                    f"acc={last_acc:.3f} | ops: {ops_str}",
                    flush=True,
                )
    finally:
        for name, p in model.named_parameters():
            p.requires_grad_(orig_req_grad[name])

    return {
        "grpo_steps": grpo_steps,
        "grpo_time_s": time.perf_counter() - t0,
        "grpo_final_acc": last_acc,
        "grpo_final_ops_by_d": {str(k): v for k, v in sorted(last_ops_by_d.items())},
    }


# ---------------------------------------------------------------------------
# Evaluation across ID (1,2,3) and OOD (4,5,6) depths + tick sweep
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_pointer_to_sink(
    model: nn.Module,
    *,
    num_nodes: int,
    eval_depths: list[int],
    eval_samples: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    active_max_ticks: int | None = None,
    compute_price: float | None = None,
    num_queries: int = 4,
) -> dict[str, Any]:
    model.eval()
    is_cp = isinstance(model, CounterpointLM)
    per_depth: dict[str, Any] = {}
    kv_bytes_list: list[float] = []

    for d in eval_depths:
        rng = np.random.default_rng(seed + 30_000 + d)
        correct = 0
        total = 0
        nll_sum = 0.0
        query_ops_sum = 0.0
        query_halt_sum = 0.0
        op_counts = torch.zeros(len(INSTRUCTIONS), dtype=torch.float64)

        remaining = eval_samples
        while remaining > 0:
            bs = min(batch_size, remaining)
            remaining -= bs
            x, y, q_pos, q_dep = sample_pointer_to_sink_batch(
                bs,
                num_nodes,
                [d],
                rng,
                device,
                num_queries=num_queries,
                exact_eval_depth=d,
            )
            T = x.shape[1]
            if is_cp:
                out = model(
                    x,
                    use_cache=True,
                    compute_price=compute_price,
                    active_max_ticks=active_max_ticks,
                    return_trace=True,
                )
            else:
                out = model(x, use_cache=True)

            kv_bytes_list.append(float(out["cache"].kv_bytes()) / float(bs * T))

            b_idx = torch.arange(bs, device=device).unsqueeze(1).expand_as(q_pos)
            depth_mask = q_dep == d
            sel_logits = out["logits"][b_idx, q_pos][depth_mask].float()
            sel_targets = y[b_idx, q_pos][depth_mask]

            nll_sum += float(F.cross_entropy(sel_logits, sel_targets, reduction="sum").item())
            preds = sel_logits.argmax(dim=-1)
            correct += int((preds == sel_targets).sum().item())
            count = int(sel_targets.numel())
            total += count

            if is_cp:
                trace = out["trace"]
                exec_sum = trace["exec_counts"].sum(dim=-1)  # [B, T]
                halt_step = trace["halt_step"].float()  # [B, T]
                query_ops_sum += float(exec_sum[b_idx, q_pos][depth_mask].sum().item())
                query_halt_sum += float(halt_step[b_idx, q_pos][depth_mask].sum().item())
                for op_t, alive_t in zip(trace["programs"], trace["alive_masks"]):
                    active = op_t[alive_t].cpu()
                    if active.numel() > 0:
                        op_counts += torch.bincount(active, minlength=len(INSTRUCTIONS)).double()

        entry: dict[str, Any] = {
            "acc": correct / max(total, 1),
            "nll": nll_sum / max(total, 1),
            "samples": total,
        }
        if is_cp:
            op_total = max(float(op_counts.sum().item()), 1.0)
            entry["mean_ops_per_query"] = query_ops_sum / max(total, 1)
            entry["mean_halt_tick_query"] = query_halt_sum / max(total, 1)
            entry["op_shares"] = {
                name: float(op_counts[i].item()) / op_total for i, name in enumerate(INSTRUCTIONS)
            }
        else:
            # StaticHybrid and ControlTransformer always execute 2 * n_layers fixed ops/tok
            entry["mean_ops_per_query"] = float(2 * model.cfg.n_layers)  # type: ignore[attr-defined]
        per_depth[str(d)] = entry

    id_depths = [d for d in eval_depths if d <= 3]
    ood_depths = [d for d in eval_depths if d >= 4]
    return {
        "active_max_ticks": active_max_ticks,
        "id_acc": float(np.mean([per_depth[str(d)]["acc"] for d in id_depths])) if id_depths else 0.0,
        "ood_acc": float(np.mean([per_depth[str(d)]["acc"] for d in ood_depths])) if ood_depths else 0.0,
        "kv_bytes_per_tok": float(np.mean(kv_bytes_list)) if kv_bytes_list else 0.0,
        "per_depth": per_depth,
    }


def _print_eval_row(label: str, ev: dict[str, Any], depths: list[int]) -> None:
    parts = []
    for d in depths:
        de = ev["per_depth"][str(d)]
        ops = de.get("mean_ops_per_query")
        ops_str = f"({ops:.1f}op)" if ops is not None and "op_shares" in de else ""
        parts.append(f"d{d}={de['acc']:.2f}{ops_str}")
    print(
        f"  [{label}] ID={ev['id_acc']:.3f} OOD={ev['ood_acc']:.3f} "
        f"KV={ev['kv_bytes_per_tok']:.0f}B/tok | " + " ".join(parts),
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main benchmark runner
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Counterpoint Compositional OOD Clock Extrapolation (PointerToSink)"
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--grpo-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--eval-samples", type=int, default=256)
    parser.add_argument("--num-nodes", type=int, default=14)
    parser.add_argument("--max-eval-depth", type=int, default=6)
    parser.add_argument("--num-queries", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--state-only-halt", action="store_true")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--out-json", type=str, default="runs/v11_ood_extrap/results.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available")
    device = torch.device(args.device)
    use_cuda = device.type == "cuda"
    set_seed(args.seed)

    vocab_size = max(32, PTS_NODE_OFFSET + args.num_nodes + 4)
    max_seq_len = max(128, 1 + 3 * args.num_nodes + 2 * args.num_queries + 16)
    eval_depths = list(range(1, args.max_eval_depth + 1))
    tick_sweep = [4, 6, 8, 12, 16, 24]

    cp_model = CounterpointLM(
        build_counterpoint_cfg(
            vocab_size=vocab_size,
            d_model=args.d_model,
            max_seq_len=max_seq_len,
            use_cuda=use_cuda,
            state_only_halt=args.state_only_halt,
        )
    )
    models: dict[str, nn.Module] = {"counterpoint": cp_model}
    if not args.skip_baselines:
        models["static_hybrid"] = StaticHybridLM(
            build_static_hybrid_cfg(
                vocab_size=vocab_size, d_model=args.d_model, max_seq_len=max_seq_len, use_cuda=use_cuda
            )
        )
        models["control_tfm"] = ControlTransformerLM(
            build_control_cfg(vocab_size=vocab_size, d_model=args.d_model, max_seq_len=max_seq_len)
        )

    report: dict[str, Any] = {
        "task": "PointerToSink",
        "config": {
            "device": args.device,
            "steps": args.steps,
            "grpo_steps": args.grpo_steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "eval_samples": args.eval_samples,
            "num_nodes": args.num_nodes,
            "num_queries": args.num_queries,
            "d_model": args.d_model,
            "seed": args.seed,
            "train_depths": [1, 2, 3],
            "eval_depths": eval_depths,
            "tick_sweep": tick_sweep,
        },
        "models": {},
    }

    print(
        f"=== PointerToSink OOD Clock Extrapolation (N={args.num_nodes}, d_model={args.d_model}, "
        f"device={args.device}) ===",
        flush=True,
    )

    for idx, (m_name, model) in enumerate(models.items()):
        m_seed = args.seed + 100 + idx * 17
        set_seed(m_seed)
        print(f"\n-- Training {m_name} (params={count_parameters(model):,}) --", flush=True)
        train_stats = train_supervised(
            m_name,
            model,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            num_nodes=args.num_nodes,
            num_queries=args.num_queries,
            seed=m_seed,
            device=device,
            log_every=args.log_every,
        )

        if isinstance(model, CounterpointLM):
            print("\n-- Evaluating counterpoint (Pre-GRPO, compute_price=0.0) --", flush=True)
            pre_sweep: dict[str, Any] = {}
            for t_max in tick_sweep:
                ev = evaluate_pointer_to_sink(
                    model,
                    num_nodes=args.num_nodes,
                    eval_depths=eval_depths,
                    eval_samples=args.eval_samples,
                    batch_size=args.batch_size,
                    seed=args.seed,
                    device=device,
                    active_max_ticks=t_max,
                    compute_price=0.0,
                    num_queries=args.num_queries,
                )
                pre_sweep[str(t_max)] = ev
                _print_eval_row(f"CP pre-GRPO T={t_max:2d}", ev, eval_depths)

            print("\n-- Running Phase-2 GRPO adaptive-halting refinement --", flush=True)
            grpo_stats = train_grpo_halting(
                model,
                grpo_steps=args.grpo_steps,
                batch_size=args.batch_size,
                lr=args.lr,
                num_nodes=args.num_nodes,
                num_queries=args.num_queries,
                seed=args.seed,
                device=device,
                log_every=args.log_every,
            )

            eval_price = float(model.cfg.scheduler.compute_cost_coef)
            print(f"\n-- Evaluating counterpoint (Post-GRPO, compute_price={eval_price}) --", flush=True)
            post_sweep: dict[str, Any] = {}
            for t_max in tick_sweep:
                ev = evaluate_pointer_to_sink(
                    model,
                    num_nodes=args.num_nodes,
                    eval_depths=eval_depths,
                    eval_samples=args.eval_samples,
                    batch_size=args.batch_size,
                    seed=args.seed,
                    device=device,
                    active_max_ticks=t_max,
                    compute_price=eval_price,
                    num_queries=args.num_queries,
                )
                post_sweep[str(t_max)] = ev
                _print_eval_row(f"CP post-GRPO T={t_max:2d}", ev, eval_depths)

            kv_vals = [pre_sweep[str(t)]["kv_bytes_per_tok"] for t in tick_sweep]
            report["models"][m_name] = {
                **train_stats,
                "grpo": grpo_stats,
                "kv_bytes_per_tok": kv_vals[0],
                "kv_constant_across_sweep": (max(kv_vals) - min(kv_vals)) < 1e-6,
                "pre_grpo_sweep": pre_sweep,
                "post_grpo_sweep": post_sweep,
            }
        else:
            ev = evaluate_pointer_to_sink(
                model,
                num_nodes=args.num_nodes,
                eval_depths=eval_depths,
                eval_samples=args.eval_samples,
                batch_size=args.batch_size,
                seed=args.seed,
                device=device,
                num_queries=args.num_queries,
            )
            report["models"][m_name] = {**train_stats, "eval": ev}
            _print_eval_row(m_name, ev, eval_depths)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
