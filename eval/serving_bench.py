"""Batched & Long-Context Serving Benchmark for Counterpoint v3 vs ControlTransformerLM & StaticHybridLM.

Measures real synchronized wall-clock decode throughput (tokens/sec), latency (ms/step),
peak CUDA VRAM (MB), exact KV-cache memory (MB), active ops/token, and REFINE sparsity:
1. GPU Batched & Long-Context Sweep:
   - True token-compacted batched decode (`compacted_counterpoint_decode_step`):
     * Only `alive` tokens run the scheduler; breaks early if `not alive.any()`.
     * Only `refine_mask` tokens are gathered and run through `RefineOp` (6000-wide SwiGLU).
     * Only `global_mask` tokens run `GLOBAL` attention queries against the 2 persistent MQA KV banks
       (using a Split-K Triton MQA kernel with indirect batch indexing for sparse batches, and
       zero-copy `.expand()` SDPA for dense batches).
     * `LOCAL` updates its O(1) recurrent state via `gdn_decode_step_triton` and projects outputs
       only for `local_mask` tokens.
   - Verifies numerical equivalence against `CounterpointLM.forward(..., use_cache=True)`.
   - Sweeps `T_ctx in [512, 2048, 4096]`, `B in [16, 32, 64]`, `compute_price in [0.0, 0.03]`,
     catching `torch.cuda.OutOfMemoryError` cleanly and reporting `"OOM"`.
2. CPU `B=1, T=1` True Conditional Branching Comparison:
   - Uses native C++20 AVX-512 GDN + true `if op == LOCAL / GLOBAL / REFINE / COMMIT: break`
     branching vs `ControlTransformerLM`, `StaticHybridLM`, and unbranched eager `CounterpointLM`.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from counterpoint import (
    COMMIT,
    GLOBAL,
    LOCAL,
    REFINE,
    ControlTransformerLM,
    CounterpointLM,
    ExperimentConfig,
)
from counterpoint.model import CounterpointCache
from counterpoint.nn import apply_rope
from counterpoint.operators.global_attn import GlobalTickCache
from counterpoint.operators.local import LocalTickCache, _gdn_infer_fast, gdn_decode_step_triton
from counterpoint.static_hybrid import StaticHybridConfig, StaticHybridLM

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _mqa_splitk_stage1(
        Q_ptr,
        K_ptr,
        V_ptr,
        IDX_ptr,
        PART_O_ptr,
        PART_M_ptr,
        PART_L_ptr,
        stride_qb,
        stride_qh,
        stride_kb,
        stride_kt,
        stride_vb,
        stride_vt,
        stride_pob,
        stride_pos,
        stride_poh,
        stride_pmb,
        stride_pms,
        KV_LEN,
        scale,
        HQ: tl.constexpr,
        DH: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_IDX: tl.constexpr,
    ):
        """Split-K MQA decode stage 1: reads 1 KV head directly for `IDX[pid_b]` with zero KV copy."""
        pid_b = tl.program_id(0)
        pid_s = tl.program_id(1)
        b_orig = tl.load(IDX_ptr + pid_b) if HAS_IDX else pid_b

        offs_h = tl.arange(0, BLOCK_H)
        offs_d = tl.arange(0, DH)
        mask_h = offs_h < HQ

        q = (
            tl.load(
                Q_ptr + pid_b * stride_qb + offs_h[:, None] * stride_qh + offs_d[None, :],
                mask=mask_h[:, None],
                other=0.0,
            ).to(tl.float32)
            * scale
        )

        chunk = tl.cdiv(KV_LEN, SPLIT_K)
        s_start = pid_s * chunk
        s_end = tl.minimum(s_start + chunk, KV_LEN)

        m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, DH), dtype=tl.float32)

        k_base = K_ptr + b_orig * stride_kb
        v_base = V_ptr + b_orig * stride_vb

        for start_n in range(s_start, s_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < s_end
            k = tl.load(
                k_base + offs_n[None, :] * stride_kt + offs_d[:, None],
                mask=mask_n[None, :],
                other=0.0,
            )
            qk = tl.dot(q.to(k.dtype), k).to(tl.float32)
            qk = tl.where(mask_n[None, :], qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(
                v_base + offs_n[:, None] * stride_vt + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
            m_i = m_ij

        tl.store(PART_M_ptr + pid_b * stride_pmb + pid_s * stride_pms + offs_h, m_i, mask=mask_h)
        tl.store(PART_L_ptr + pid_b * stride_pmb + pid_s * stride_pms + offs_h, l_i, mask=mask_h)
        tl.store(
            PART_O_ptr
            + pid_b * stride_pob
            + pid_s * stride_pos
            + offs_h[:, None] * stride_poh
            + offs_d[None, :],
            acc,
            mask=mask_h[:, None],
        )

    @triton.jit
    def _mqa_splitk_stage2(
        PART_O_ptr,
        PART_M_ptr,
        PART_L_ptr,
        O_ptr,
        stride_pob,
        stride_pos,
        stride_poh,
        stride_pmb,
        stride_pms,
        stride_ob,
        stride_oh,
        HQ: tl.constexpr,
        DH: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Split-K MQA decode reduction across K-splits."""
        pid_b = tl.program_id(0)
        offs_h = tl.arange(0, BLOCK_H)
        offs_d = tl.arange(0, DH)
        mask_h = offs_h < HQ

        m_max = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        for s in range(SPLIT_K):
            ms = tl.load(
                PART_M_ptr + pid_b * stride_pmb + s * stride_pms + offs_h,
                mask=mask_h,
                other=-float("inf"),
            )
            m_max = tl.maximum(m_max, ms)

        l_sum = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, DH), dtype=tl.float32)
        for s in range(SPLIT_K):
            ms = tl.load(
                PART_M_ptr + pid_b * stride_pmb + s * stride_pms + offs_h,
                mask=mask_h,
                other=-float("inf"),
            )
            ls = tl.load(
                PART_L_ptr + pid_b * stride_pmb + s * stride_pms + offs_h,
                mask=mask_h,
                other=0.0,
            )
            os = tl.load(
                PART_O_ptr
                + pid_b * stride_pob
                + s * stride_pos
                + offs_h[:, None] * stride_poh
                + offs_d[None, :],
                mask=mask_h[:, None],
                other=0.0,
            )
            w = tl.where(ls > 0.0, tl.exp(ms - m_max), 0.0)
            l_sum += ls * w
            acc += os * w[:, None]

        out = acc / l_sum[:, None]
        tl.store(
            O_ptr + pid_b * stride_ob + offs_h[:, None] * stride_oh + offs_d[None, :],
            out.to(O_ptr.dtype.element_ty),
            mask=mask_h[:, None],
        )

    _HAS_TRITON_MQA = True
except Exception:
    _HAS_TRITON_MQA = False


def _mqa_decode_triton(
    q: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    glb_idx: torch.Tensor | None,
) -> torch.Tensor:
    """Run Split-K MQA decode for `q` [ng, HQ, DH] against `k_full, v_full` [B, 1, kv_len, DH]."""
    ng, hq, dh = q.shape
    kv_len = k_full.shape[2]
    k2 = k_full.squeeze(1)
    v2 = v_full.squeeze(1)
    split_k = (8 if ng < 16 else 4) if kv_len >= 1024 else 2
    part_o = torch.empty((ng, split_k, hq, dh), device=q.device, dtype=torch.float32)
    part_m = torch.empty((ng, split_k, hq), device=q.device, dtype=torch.float32)
    part_l = torch.empty((ng, split_k, hq), device=q.device, dtype=torch.float32)
    out = torch.empty_like(q)
    has_idx = glb_idx is not None
    idx_arg = glb_idx if has_idx else q
    block_h = 16 if hq <= 16 else 32
    _mqa_splitk_stage1[(ng, split_k)](
        q,
        k2,
        v2,
        idx_arg,
        part_o,
        part_m,
        part_l,
        q.stride(0),
        q.stride(1),
        k2.stride(0),
        k2.stride(1),
        v2.stride(0),
        v2.stride(1),
        part_o.stride(0),
        part_o.stride(1),
        part_o.stride(2),
        part_m.stride(0),
        part_m.stride(1),
        KV_LEN=kv_len,
        scale=dh ** -0.5,
        HQ=hq,
        DH=dh,
        SPLIT_K=split_k,
        BLOCK_N=64,
        BLOCK_H=block_h,
        HAS_IDX=has_idx,
        num_warps=4,
    )
    _mqa_splitk_stage2[(ng,)](
        part_o,
        part_m,
        part_l,
        out,
        part_o.stride(0),
        part_o.stride(1),
        part_o.stride(2),
        part_m.stride(0),
        part_m.stride(1),
        out.stride(0),
        out.stride(1),
        HQ=hq,
        DH=dh,
        SPLIT_K=split_k,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


def _autocast_ctx(device: torch.device, dtype: torch.dtype | None):
    if device.type == "cuda" and dtype is not None:
        return torch.autocast(device_type=device.type, dtype=dtype)
    return contextlib.nullcontext()


def _clone_cp_cache(cache: CounterpointCache) -> CounterpointCache:
    return CounterpointCache(
        local_ticks=[
            LocalTickCache(lc.conv_buf.clone(), lc.state.clone()) if lc is not None else None
            for lc in cache.local_ticks
        ],
        global_ticks=[
            GlobalTickCache(gc.k_buf.clone(), gc.v_buf.clone(), gc.length)
            if gc is not None
            else None
            for gc in cache.global_ticks
        ],
        global_banks=[
            GlobalTickCache(gc.k_buf.clone(), gc.v_buf.clone(), gc.length)
            if gc is not None
            else None
            for gc in cache.global_banks
        ],
    )


@torch.no_grad()
def compacted_counterpoint_decode_step(
    model: CounterpointLM,
    input_ids: torch.Tensor,
    cache: CounterpointCache,
    *,
    compute_price: float | torch.Tensor | None = None,
    active_max_ticks: int | None = None,
    global_active_ticks: set[int] | None = None,
    local_active_ticks: set[int] | None = None,
    return_stats: bool = False,
) -> dict[str, Any]:
    """True token-compacted batched decode step for `CounterpointLM` (`T == 1`).

    Compacts alive tokens for scheduling, breaks early when `not alive.any()`, gathers only
    `refine_mask` tokens for `RefineOp`, gathers only `global_mask` tokens for `GLOBAL` queries
    against persistent MQA KV banks, and updates `LOCAL` O(1) state via `gdn_decode_step_triton`.
    """
    if input_ids.ndim != 2 or input_ids.shape[1] != 1:
        raise ValueError(f"Expected input_ids shape [B, 1], got {tuple(input_ids.shape)}")

    B = input_ids.shape[0]
    device = input_ids.device
    num_ticks = model.max_ticks if active_max_ticks is None else int(active_max_ticks)
    if num_ticks < 1:
        raise ValueError("active_max_ticks must be >= 1")

    h0 = model.embed.embed_tokens(input_ids)
    h = h0
    exec_counts = torch.zeros((B, 1, 3), dtype=torch.float32, device=device)
    prev_op = torch.zeros((B, 1, 4), dtype=torch.float32, device=device)

    use_kv_banks = len(model.kv_write_ticks) > 0
    bank_kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(model.kv_write_ticks)
    bank_past_len = cache.seq_len() if use_kv_banks else 0

    g_op = model.global_op
    l_op = model.local_op
    r_op = model.refine_op
    cos_g, sin_g = (
        g_op._rope_for_pos(1, device, bank_past_len) if use_kv_banks else (None, None)
    )

    alive_idx: torch.Tensor | None = None  # None means all B sequences are alive
    n_alive = B
    ops_total = 0
    local_total = 0
    global_total = 0
    refine_total = 0
    ticks_executed = 0

    for tick in range(num_ticks):
        if n_alive == 0:
            # All sequences committed early; still sync any unvisited persistent KV bank writes
            # so subsequent decode tokens never observe misaligned bank lengths.
            if use_kv_banks:
                for wt in model.kv_write_ticks:
                    if wt >= tick:
                        wb = model._kv_write_map[wt]
                        hi = (
                            model.tick_modulator.apply_in(h, prev_op, wt)
                            if model.tick_modulator is not None
                            else h
                        )
                        ug = model.global_norm(hi, wt)
                        _, _, b_out = g_op.write_kv(
                            ug, cache=cache.global_banks[wb], use_cache=True
                        )
                        cache.global_banks[wb] = b_out
            break

        ticks_executed = tick + 1
        tick_idx = min(tick, model.max_ticks - 1)

        if alive_idx is None:
            h_a, h0_a, ec_a, po_a = h, h0, exec_counts, prev_op
            al_a = torch.ones((B, 1), dtype=torch.bool, device=device)
        else:
            h_a = h[alive_idx]
            h0_a = h0[alive_idx]
            ec_a = exec_counts[alive_idx]
            po_a = prev_op[alive_idx]
            al_a = torch.ones((n_alive, 1), dtype=torch.bool, device=device)

        decision = model.scheduler(
            h_a,
            h0_a,
            ec_a,
            po_a,
            al_a,
            tick,
            noise_scale=0.0,
            use_balance_bias=False,
            compute_entropy=False,
            compute_price=compute_price,
            active_max_ticks=active_max_ticks,
        )
        op_a = decision.op.squeeze(-1)  # [n_alive]

        # Single D2H sync per tick for exact compacted index slicing
        n_loc, n_glb, n_ref, n_com = torch.bincount(op_a, minlength=4).tolist()
        n_exec = n_loc + n_glb + n_ref
        ops_total += n_exec
        local_total += n_loc
        global_total += n_glb
        refine_total += n_ref

        order = torch.argsort(op_a)
        sorted_idx = order if alive_idx is None else alive_idx[order]
        loc_idx = sorted_idx[:n_loc]
        glb_idx = sorted_idx[n_loc : n_loc + n_glb]
        ref_idx = sorted_idx[n_loc + n_glb : n_exec]
        exec_idx = sorted_idx[:n_exec]

        h_in = (
            model.tick_modulator.apply_in(h, prev_op, tick)
            if model.tick_modulator is not None
            else h
        )
        s_local = model.tick_scale[tick_idx, LOCAL].to(h.dtype)
        s_global = model.tick_scale[tick_idx, GLOBAL].to(h.dtype)
        s_refine = model.tick_scale[tick_idx, REFINE].to(h.dtype)

        delta: torch.Tensor | None = None

        # 1) LOCAL: update O(1) recurrent state via gdn_decode_step_triton; project only for loc_idx
        allow_local = local_active_ticks is None or tick in local_active_ticks
        if allow_local:
            u_local = model.local_norm(h_in, tick)
            lc = cache.local_ticks[tick] if tick < len(cache.local_ticks) else None
            conv_out, new_conv_buf = l_op._causal_conv(
                u_local, lc.conv_buf if lc is not None else None
            )
            proj = l_op.qkvab_proj(F.silu(conv_out))
            q_raw, k_raw, v_raw, a_raw, b_raw = torch.split(
                proj,
                [l_op.key_dim, l_op.key_dim, l_op.value_dim, l_op.num_heads, l_op.num_heads],
                dim=-1,
            )
            q = l_op.q_norm(q_raw.view(B, 1, l_op.num_heads, l_op.key_head_dim))
            k = l_op.k_norm(k_raw.view(B, 1, l_op.num_heads, l_op.key_head_dim))
            v = v_raw.view(B, 1, l_op.num_heads, l_op.value_head_dim)
            q = q * torch.rsqrt(q.float().square().sum(dim=-1, keepdim=True) + 1e-6).to(q.dtype)
            k = k * torch.rsqrt(k.float().square().sum(dim=-1, keepdim=True) + 1e-6).to(k.dtype)
            g = -F.softplus(-a_raw.float())
            beta = torch.sigmoid(b_raw)
            raw, new_state = _gdn_infer_fast(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                g.transpose(1, 2),
                beta.transpose(1, 2),
                initial_state=lc.state if lc is not None else None,
            )
            if tick < len(cache.local_ticks):
                cache.local_ticks[tick] = LocalTickCache(conv_buf=new_conv_buf, state=new_state)

            if n_loc > 0:
                raw_sel = raw if n_loc == B else raw[loc_idx]
                u_sel = u_local if n_loc == B else u_local[loc_idx]
                raw_sel = l_op.out_norm(raw_sel.transpose(1, 2))
                hs = l_op.tick_head_scale[tick_idx].to(raw_sel.dtype).view(1, 1, l_op.num_heads, 1)
                raw_sel = (raw_sel * hs).reshape(n_loc, 1, l_op.value_dim)
                d_loc = l_op.out_proj(raw_sel * F.silu(l_op.output_gate(u_sel))) * s_local
                if n_loc == B:
                    delta = d_loc
                else:
                    delta = torch.zeros((B, 1, h.shape[-1]), device=device, dtype=d_loc.dtype)
                    delta.index_copy_(0, loc_idx, d_loc)

        # 2) GLOBAL: persistent 2-bank MQA KV (or per-tick fallback), attending ONLY on glb_idx
        if use_kv_banks:
            write_bank = model._kv_write_map.get(tick)
            u_global_all = None
            if write_bank is not None:
                u_global_all = model.global_norm(h_in, tick)
                k_b, v_b, b_out = g_op.write_kv(
                    u_global_all, cache=cache.global_banks[write_bank], use_cache=True
                )
                bank_kv[write_bank] = (k_b, v_b)
                cache.global_banks[write_bank] = b_out

            read_bank = model.kv_bank_for_tick(tick)
            if n_glb > 0 and read_bank is not None and bank_kv[read_bank] is not None:
                k_full, v_full = bank_kv[read_bank]  # type: ignore[misc]
                if u_global_all is not None:
                    u_g = u_global_all if n_glb == B else u_global_all[glb_idx]
                else:
                    u_g = model.global_norm(h_in if n_glb == B else h_in[glb_idx], tick)
                q_raw = F.linear(u_g, g_op.qkvg_proj.weight[: g_op.q_dim])
                gate_raw = (
                    F.linear(u_g, g_op.qkvg_proj.weight[-g_op.q_dim :])
                    if g_op.use_output_gate
                    else None
                )
                qg = apply_rope(
                    g_op.q_norm(q_raw.view(n_glb, 1, g_op.num_heads, g_op.head_dim)),
                    cos_g,  # type: ignore[arg-type]
                    sin_g,  # type: ignore[arg-type]
                )

                use_triton_mqa = (
                    _HAS_TRITON_MQA
                    and device.type == "cuda"
                    and g_op.num_kv_heads == 1
                    and g_op.head_dim in (32, 64, 128)
                    and 0 < n_glb <= 24
                )
                if use_triton_mqa:
                    attn_out = _mqa_decode_triton(
                        qg.squeeze(1).contiguous(), k_full, v_full, glb_idx
                    )
                    hs = (
                        g_op.tick_head_scale[tick_idx]
                        .to(attn_out.dtype)
                        .view(1, g_op.num_heads, 1)
                    )
                    attn_out = (attn_out * hs).reshape(n_glb, 1, g_op.q_dim)
                else:
                    qg_h = qg.transpose(1, 2)
                    k_g = k_full if n_glb == B else k_full[glb_idx]
                    v_g = v_full if n_glb == B else v_full[glb_idx]
                    if g_op.num_kv_heads != g_op.num_heads:
                        k_g = k_g.expand(-1, g_op.num_heads, -1, -1)
                        v_g = v_g.expand(-1, g_op.num_heads, -1, -1)
                    attn_h = F.scaled_dot_product_attention(qg_h, k_g, v_g, is_causal=False)
                    hs = (
                        g_op.tick_head_scale[tick_idx]
                        .to(attn_h.dtype)
                        .view(1, g_op.num_heads, 1, 1)
                    )
                    attn_out = (attn_h * hs).transpose(1, 2).reshape(n_glb, 1, g_op.q_dim)

                if gate_raw is not None:
                    attn_out = attn_out * torch.sigmoid(gate_raw)
                d_glb = g_op.out_proj(attn_out) * s_global
                if n_glb == B:
                    delta = d_glb
                else:
                    if delta is None:
                        delta = torch.zeros((B, 1, h.shape[-1]), device=device, dtype=d_glb.dtype)
                    delta.index_copy_(0, glb_idx, d_glb)
        else:
            allow_global = global_active_ticks is None or tick in global_active_ticks
            if allow_global and tick < len(cache.global_ticks):
                u_global_all = model.global_norm(h_in, tick)
                g_mask = torch.zeros((B, 1), dtype=torch.bool, device=device)
                if n_glb > 0:
                    g_mask[glb_idx] = True
                d_glb_full, g_out = g_op(
                    u_global_all,
                    tick=tick,
                    selected_mask=g_mask,
                    cache=cache.global_ticks[tick],
                    use_cache=True,
                )
                cache.global_ticks[tick] = g_out
                if n_glb > 0:
                    d_glb_full = d_glb_full * s_global
                    if delta is None:
                        delta = d_glb_full
                    else:
                        delta.index_copy_(0, glb_idx, d_glb_full[glb_idx])

        # 3) REFINE: physically gather ONLY `ref_idx` tokens for the 6000-wide SwiGLU!
        if n_ref > 0:
            h_r = h_in if n_ref == B else h_in[ref_idx]
            u_r = model.refine_norm(h_r, tick)
            d_ref = r_op._apply_dense(u_r) * s_refine
            if n_ref == B:
                delta = d_ref
            else:
                if delta is None:
                    delta = torch.zeros((B, 1, h.shape[-1]), device=device, dtype=d_ref.dtype)
                delta.index_copy_(0, ref_idx, d_ref)

        if delta is not None:
            if model.tick_modulator is not None:
                if n_exec == B:
                    delta = model.tick_modulator.apply_out(delta, prev_op, tick)
                elif n_exec > 0:
                    d_ex = model.tick_modulator.apply_out(
                        delta[exec_idx], prev_op[exec_idx], tick
                    )
                    delta.index_copy_(0, exec_idx, d_ex)
            h = h + delta

        op_onehot = F.one_hot(op_a, num_classes=4).float().unsqueeze(1)
        if alive_idx is None:
            exec_counts = exec_counts + op_onehot[..., :3]
            prev_op = op_onehot
        else:
            exec_counts[alive_idx] = exec_counts[alive_idx] + op_onehot[..., :3]
            prev_op[alive_idx] = op_onehot

        if n_exec < n_alive:
            alive_idx = exec_idx
            n_alive = n_exec

    logits = model.embed.project_logits(model.final_norm(h))
    out: dict[str, Any] = {"logits": logits, "cache": cache}
    if return_stats:
        out["stats"] = {
            "ops_executed": ops_total,
            "local_executed": local_total,
            "global_executed": global_total,
            "refine_executed": refine_total,
            "ticks_executed": ticks_executed,
            "total_slots": B * num_ticks,
        }
    return out


@torch.no_grad()
def cpu_branched_counterpoint_decode_step(
    model: CounterpointLM,
    input_ids: torch.Tensor,
    cache: CounterpointCache,
    *,
    compute_price: float | torch.Tensor | None = None,
    active_max_ticks: int | None = None,
    return_stats: bool = False,
) -> dict[str, Any]:
    """CPU `B=1, T=1` decode with true Python conditional branching (`if op == ...` / `COMMIT: break`).

    Uses the native C++20 AVX-512 Gated DeltaNet kernel for LOCAL state updates.
    """
    if input_ids.shape != (1, 1):
        raise ValueError(f"Expected input_ids shape (1, 1), got {tuple(input_ids.shape)}")

    device = input_ids.device
    num_ticks = model.max_ticks if active_max_ticks is None else int(active_max_ticks)
    h0 = model.embed.embed_tokens(input_ids)
    h = h0
    alive = torch.ones((1, 1), dtype=torch.bool, device=device)
    exec_counts = torch.zeros((1, 1, 3), dtype=torch.float32, device=device)
    prev_op = torch.zeros((1, 1, 4), dtype=torch.float32, device=device)

    use_kv_banks = len(model.kv_write_ticks) > 0
    bank_kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(model.kv_write_ticks)
    bank_past_len = cache.seq_len() if use_kv_banks else 0
    g_op = model.global_op
    l_op = model.local_op
    r_op = model.refine_op

    ops_exec = 0
    local_exec = 0
    global_exec = 0
    refine_exec = 0
    ticks_exec = 0

    for tick in range(num_ticks):
        tick_idx = min(tick, model.max_ticks - 1)
        dec = model.scheduler(
            h,
            h0,
            exec_counts,
            prev_op,
            alive,
            tick,
            noise_scale=0.0,
            use_balance_bias=False,
            compute_entropy=False,
            compute_price=compute_price,
            active_max_ticks=active_max_ticks,
        )
        op = int(dec.op.item())
        ticks_exec = tick + 1

        if op == COMMIT:
            if use_kv_banks:
                for wt in model.kv_write_ticks:
                    if wt >= tick:
                        wb = model._kv_write_map[wt]
                        hi = (
                            model.tick_modulator.apply_in(h, prev_op, wt)
                            if model.tick_modulator is not None
                            else h
                        )
                        ug = model.global_norm(hi, wt)
                        _, _, bo = g_op.write_kv(ug, cache=cache.global_banks[wb], use_cache=True)
                        cache.global_banks[wb] = bo
            break

        ops_exec += 1
        h_in = (
            model.tick_modulator.apply_in(h, prev_op, tick)
            if model.tick_modulator is not None
            else h
        )

        ug_cached = None
        if use_kv_banks:
            wb = model._kv_write_map.get(tick)
            if wb is not None:
                ug_cached = model.global_norm(h_in, tick)
                kb, vb, bo = g_op.write_kv(ug_cached, cache=cache.global_banks[wb], use_cache=True)
                bank_kv[wb] = (kb, vb)
                cache.global_banks[wb] = bo

        # Update O(1) LOCAL state via C++20 AVX-512 GDN kernel; skip out_gate/out_proj unless op == LOCAL
        u_local = model.local_norm(h_in, tick)
        lc = cache.local_ticks[tick] if tick < len(cache.local_ticks) else None
        conv_out, new_conv_buf = l_op._causal_conv(u_local, lc.conv_buf if lc is not None else None)
        proj = l_op.qkvab_proj(F.silu(conv_out))
        qr, kr, vr, ar, br = torch.split(
            proj, [l_op.key_dim, l_op.key_dim, l_op.value_dim, l_op.num_heads, l_op.num_heads], dim=-1
        )
        q = l_op.q_norm(qr.view(1, 1, l_op.num_heads, l_op.key_head_dim))
        k = l_op.k_norm(kr.view(1, 1, l_op.num_heads, l_op.key_head_dim))
        v = vr.view(1, 1, l_op.num_heads, l_op.value_head_dim)
        q = q * torch.rsqrt(q.float().square().sum(dim=-1, keepdim=True) + 1e-6).to(q.dtype)
        k = k * torch.rsqrt(k.float().square().sum(dim=-1, keepdim=True) + 1e-6).to(k.dtype)
        g = -F.softplus(-ar.float())
        beta = torch.sigmoid(br)
        raw, new_state = _gdn_infer_fast(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            g.transpose(1, 2),
            beta.transpose(1, 2),
            initial_state=lc.state if lc is not None else None,
        )
        if tick < len(cache.local_ticks):
            cache.local_ticks[tick] = LocalTickCache(conv_buf=new_conv_buf, state=new_state)

        if op == LOCAL:
            local_exec += 1
            raw_o = l_op.out_norm(raw.transpose(1, 2))
            hs = l_op.tick_head_scale[tick_idx].to(raw_o.dtype).view(1, 1, l_op.num_heads, 1)
            raw_o = (raw_o * hs).reshape(1, 1, l_op.value_dim)
            delta = l_op.out_proj(raw_o * F.silu(l_op.output_gate(u_local))) * model.tick_scale[tick_idx, LOCAL]
        elif op == GLOBAL:
            global_exec += 1
            if use_kv_banks:
                rb = model.kv_bank_for_tick(tick)
                if rb is not None and bank_kv[rb] is not None:
                    kf, vf = bank_kv[rb]  # type: ignore[misc]
                    ug = ug_cached if ug_cached is not None else model.global_norm(h_in, tick)
                    delta = (
                        g_op.attend_with_kv(ug, kf, vf, tick=tick, past_len=bank_past_len)
                        * model.tick_scale[tick_idx, GLOBAL]
                    )
                else:
                    delta = torch.zeros_like(h)
            else:
                ug = model.global_norm(h_in, tick)
                d_g, g_out = g_op(ug, tick=tick, cache=cache.global_ticks[tick], use_cache=True)
                cache.global_ticks[tick] = g_out
                delta = d_g * model.tick_scale[tick_idx, GLOBAL]
        else:  # REFINE
            refine_exec += 1
            ur = model.refine_norm(h_in, tick)
            delta = r_op._apply_dense(ur) * model.tick_scale[tick_idx, REFINE]

        if model.tick_modulator is not None:
            delta = model.tick_modulator.apply_out(delta, prev_op, tick)
        h = h + delta

        oh = F.one_hot(dec.op, num_classes=4).float()
        exec_counts = exec_counts + oh[..., :3]
        prev_op = oh

    logits = model.embed.project_logits(model.final_norm(h))
    out: dict[str, Any] = {"logits": logits, "cache": cache}
    if return_stats:
        out["stats"] = {
            "ops_executed": ops_exec,
            "local_executed": local_exec,
            "global_executed": global_exec,
            "refine_executed": refine_exec,
            "ticks_executed": ticks_exec,
            "total_slots": num_ticks,
        }
    return out


@torch.no_grad()
def _chunked_prefill(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    *,
    chunk_size: int = 128,
    dtype: torch.dtype | None = None,
    compute_price: float | None = None,
) -> tuple[Any, torch.Tensor]:
    """Populate KV/local caches up to `prompt_ids.shape[1]` in chunks to avoid `[B, T, V]` OOM."""
    T = prompt_ids.shape[1]
    is_cp = isinstance(model, CounterpointLM)
    cache = None
    last_logits = None
    for start in range(0, T, chunk_size):
        chunk = prompt_ids[:, start : start + chunk_size]
        with _autocast_ctx(prompt_ids.device, dtype):
            if is_cp:
                out = model(chunk, cache=cache, use_cache=True, compute_price=compute_price)
            else:
                out = model(chunk, cache=cache, use_cache=True)
        cache = out["cache"]
        last_logits = out["logits"][:, -1:]
        del out
    assert last_logits is not None
    return cache, last_logits


@torch.no_grad()
def verify_compacted_equivalence(
    model: CounterpointLM,
    *,
    device: torch.device,
    batch_size: int = 16,
    prompt_len: int = 64,
    decode_steps: int = 8,
    prices: tuple[float, ...] = (0.0, 0.03),
) -> list[dict[str, Any]]:
    """Verify `compacted_counterpoint_decode_step` matches `CounterpointLM.forward(..., use_cache=True)`."""
    results: list[dict[str, Any]] = []
    torch.manual_seed(42)
    prompt = torch.randint(0, model.cfg.vocab_size, (batch_size, prompt_len), device=device)

    for price in prices:
        # 1) fp16 autocast equivalence (if CUDA)
        if device.type == "cuda":
            with _autocast_ctx(device, torch.float16):
                pre = model(prompt, use_cache=True, compute_price=price)
                c_ref = pre["cache"]
                c_cmp = _clone_cp_cache(c_ref)
                tok = pre["logits"][:, -1:].argmax(dim=-1)
                fp16_step1_diff = 0.0
                fp16_max_diff = 0.0
                tokens_match = True
                for s in range(decode_steps):
                    r_ref = model(tok, cache=c_ref, use_cache=True, compute_price=price)
                    c_ref = r_ref["cache"]
                    r_cmp = compacted_counterpoint_decode_step(
                        model, tok, c_cmp, compute_price=price
                    )
                    c_cmp = r_cmp["cache"]
                    diff = float((r_ref["logits"] - r_cmp["logits"]).abs().max().item())
                    if s == 0:
                        fp16_step1_diff = diff
                    fp16_max_diff = max(fp16_max_diff, diff)
                    t_ref = r_ref["logits"][:, -1:].argmax(dim=-1)
                    t_cmp = r_cmp["logits"][:, -1:].argmax(dim=-1)
                    if not torch.equal(t_ref, t_cmp):
                        tokens_match = False
                    tok = t_ref
                # In fp16 at |logit|~10, 1 ULP = 2^-7 = 0.0078125; check rtol=1e-3, atol=5e-3
                fp16_close = bool(
                    torch.allclose(r_ref["logits"], r_cmp["logits"], atol=5e-3, rtol=1e-3)
                )
        else:
            fp16_step1_diff = 0.0
            fp16_max_diff = 0.0
            fp16_close = True
            tokens_match = True

        # 2) fp32 exactness check (proves zero algorithmic discrepancy)
        pre_f32 = model(prompt, use_cache=True, compute_price=price)
        c_ref32 = pre_f32["cache"]
        c_cmp32 = _clone_cp_cache(c_ref32)
        tok32 = pre_f32["logits"][:, -1:].argmax(dim=-1)
        fp32_max_diff = 0.0
        for _ in range(min(4, decode_steps)):
            r_ref32 = model(tok32, cache=c_ref32, use_cache=True, compute_price=price)
            c_ref32 = r_ref32["cache"]
            r_cmp32 = compacted_counterpoint_decode_step(
                model, tok32, c_cmp32, compute_price=price
            )
            c_cmp32 = r_cmp32["cache"]
            fp32_max_diff = max(
                fp32_max_diff, float((r_ref32["logits"] - r_cmp32["logits"]).abs().max().item())
            )
            tok32 = r_ref32["logits"][:, -1:].argmax(dim=-1)

        passed = (fp32_max_diff < 1e-4) and (
            fp16_close or fp16_max_diff < 5e-3
        )
        results.append(
            {
                "price": price,
                "fp16_step1_max_diff": fp16_step1_diff,
                "fp16_multi_max_diff": fp16_max_diff,
                "fp16_allclose": fp16_close,
                "fp16_tokens_match": tokens_match,
                "fp32_max_diff": fp32_max_diff,
                "passed": passed,
            }
        )
    return results


def _load_ckpt_if_present(model: torch.nn.Module, ckpt_path: Path | None, device: torch.device) -> bool:
    if ckpt_path is not None and ckpt_path.is_file():
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
        return True
    return False


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


@torch.no_grad()
def benchmark_gpu_cell(
    kind: str,
    cfg: ExperimentConfig,
    *,
    batch_size: int,
    t_ctx: int,
    decode_steps: int,
    warmup_steps: int,
    compute_price: float | None = None,
    ckpt_path: Path | None = None,
    include_eager_cp: bool = False,
) -> dict[str, Any]:
    """Run one `(model, B, T_ctx, price)` serving benchmark cell with clean OOM handling."""
    device = torch.device("cuda")
    n_warm = min(warmup_steps, 4)
    max_seq = t_ctx + n_warm + decode_steps + 8
    vocab_size = cfg.counterpoint.vocab_size
    model = None
    cache = None

    _cleanup_cuda()
    try:
        if kind == "transformer":
            m_cfg = dataclasses.replace(cfg.control, max_seq_len=max_seq)
            model = ControlTransformerLM(m_cfg).to(device).eval()
            label = "Transformer-6L"
        elif kind == "static_hybrid":
            m_cfg = StaticHybridConfig(
                vocab_size=vocab_size,
                d_model=cfg.control.d_model,
                n_layers=cfg.control.n_layers,
                attn_layers=tuple(cfg.counterpoint.operators.kv_write_ticks) or (1, 4),
                max_seq_len=max_seq,
                tie_embeddings=cfg.control.tie_embeddings,
                embed_rank=cfg.control.embed_rank,
                local_heads=cfg.counterpoint.operators.local_heads,
                local_key_head_dim=cfg.counterpoint.operators.local_key_head_dim,
                local_value_head_dim=cfg.counterpoint.operators.local_value_head_dim,
                local_conv_kernel=cfg.counterpoint.operators.local_conv_kernel,
                local_alpha_bias=cfg.counterpoint.operators.local_alpha_bias,
                local_beta_bias=cfg.counterpoint.operators.local_beta_bias,
                local_chunk_size=cfg.counterpoint.operators.local_chunk_size,
                use_triton_wy=cfg.counterpoint.operators.use_triton_wy,
                num_heads=cfg.counterpoint.operators.num_heads,
                num_kv_heads=cfg.counterpoint.operators.num_kv_heads,
                head_dim=cfg.counterpoint.operators.head_dim,
                rope_theta=cfg.counterpoint.operators.rope_theta,
                global_output_gate=cfg.counterpoint.operators.global_output_gate,
                ffn_hidden_dim=cfg.control.ffn_hidden_dim,
                rms_eps=cfg.control.rms_eps,
                dropout=0.0,
            )
            model = StaticHybridLM(m_cfg).to(device).eval()
            label = "StaticHybrid-6L"
        elif kind in ("counterpoint_compacted", "counterpoint_eager"):
            m_cfg = dataclasses.replace(cfg.counterpoint, max_seq_len=max_seq)
            model = CounterpointLM(m_cfg).to(device).eval()
            label = (
                f"CP-v3-Compact(p={compute_price:.2f})"
                if kind == "counterpoint_compacted"
                else f"CP-v3-Eager(p={compute_price:.2f})"
            )
        else:
            raise ValueError(f"Unknown model kind: {kind}")

        loaded = _load_ckpt_if_present(model, ckpt_path, device)
        prompt = torch.randint(0, vocab_size, (batch_size, t_ctx), device=device)
        cache, last_logits = _chunked_prefill(
            model, prompt, chunk_size=128, dtype=torch.float16, compute_price=compute_price
        )
        tok = last_logits[:, -1:].argmax(dim=-1)
        del prompt, last_logits

        # Reset peak stats AFTER chunked prefill so PeakVRAM measures true serving decode memory
        # (weights + KV/local caches + decode workspace, not prefill `[B, chunk, V]` logits).
        torch.cuda.reset_peak_memory_stats(device)

        def run_step(t_in: torch.Tensor, c_in: Any, stats: bool = False):
            if kind == "counterpoint_compacted":
                return compacted_counterpoint_decode_step(
                    model, t_in, c_in, compute_price=compute_price, return_stats=stats
                )
            if kind == "counterpoint_eager":
                return model(t_in, cache=c_in, use_cache=True, compute_price=compute_price)
            return model(t_in, cache=c_in, use_cache=True)

        # Warmup steps (headroom already includes n_warm + decode_steps)
        with _autocast_ctx(device, torch.float16):
            for _ in range(n_warm):
                res = run_step(tok, cache, stats=False)
                cache = res["cache"]
                tok = res["logits"][:, -1:].argmax(dim=-1)

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        ops_sum = 0
        refine_sum = 0
        slots_sum = 0
        with _autocast_ctx(device, torch.float16):
            for _ in range(decode_steps):
                res = run_step(tok, cache, stats=(kind == "counterpoint_compacted"))
                cache = res["cache"]
                tok = res["logits"][:, -1:].argmax(dim=-1)
                if "stats" in res:
                    ops_sum += res["stats"]["ops_executed"]
                    refine_sum += res["stats"]["refine_executed"]
                    slots_sum += res["stats"]["total_slots"]
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        kv_mb = cache.kv_bytes() / (1024.0 * 1024.0)
        local_mb = (
            cache.local_state_bytes() / (1024.0 * 1024.0)
            if hasattr(cache, "local_state_bytes")
            else 0.0
        )
        ms_per_step = (elapsed * 1000.0) / decode_steps
        tok_per_sec = (batch_size * decode_steps) / elapsed

        row: dict[str, Any] = {
            "status": "OK",
            "model": label,
            "kind": kind,
            "loaded_ckpt": loaded,
            "B": batch_size,
            "T_ctx": t_ctx,
            "decode_steps": decode_steps,
            "compute_price": compute_price,
            "ms_per_step": ms_per_step,
            "tok_per_sec": tok_per_sec,
            "peak_vram_mb": peak_vram_mb,
            "kv_cache_mb": kv_mb,
            "local_state_mb": local_mb,
        }
        if kind == "counterpoint_compacted" and slots_sum > 0:
            row["mean_ops_per_tok"] = ops_sum / float(batch_size * decode_steps)
            row["refine_exec_frac"] = refine_sum / float(slots_sum)
            row["refine_sparsity_frac"] = 1.0 - row["refine_exec_frac"]
        elif kind == "transformer":
            row["mean_ops_per_tok"] = float(cfg.control.n_layers * 2)
            row["refine_exec_frac"] = 1.0
            row["refine_sparsity_frac"] = 0.0
        elif kind == "static_hybrid":
            row["mean_ops_per_tok"] = float(cfg.control.n_layers * 2)
            row["refine_exec_frac"] = 1.0
            row["refine_sparsity_frac"] = 0.0
        return row

    except torch.cuda.OutOfMemoryError:
        return {
            "status": "OOM",
            "model": kind,
            "kind": kind,
            "B": batch_size,
            "T_ctx": t_ctx,
            "compute_price": compute_price,
        }
    finally:
        del cache, model
        _cleanup_cuda()


@torch.no_grad()
def benchmark_cpu_b1(
    cfg: ExperimentConfig,
    *,
    t_ctx: int = 256,
    decode_steps: int = 32,
    cp_ckpt: Path | None = None,
    tfm_ckpt: Path | None = None,
    prices: tuple[float, ...] = (0.0, 0.03),
) -> list[dict[str, Any]]:
    """CPU `B=1, T=1` decode benchmark comparing true conditional branching + AVX-512 GDN."""
    cpu = torch.device("cpu")
    max_seq = t_ctx + decode_steps + 16
    vocab_size = cfg.counterpoint.vocab_size
    prompt = torch.randint(0, vocab_size, (1, t_ctx), device=cpu)
    rows: list[dict[str, Any]] = []

    # 1) ControlTransformerLM on CPU
    tfm = ControlTransformerLM(dataclasses.replace(cfg.control, max_seq_len=max_seq)).eval()
    _load_ckpt_if_present(tfm, tfm_ckpt, cpu)
    c_t, l_t = _chunked_prefill(tfm, prompt, chunk_size=128)
    tok = l_t[:, -1:].argmax(dim=-1)
    for _ in range(2):
        r = tfm(tok, cache=c_t, use_cache=True)
        c_t = r["cache"]
        tok = r["logits"][:, -1:].argmax(dim=-1)
    t0 = time.perf_counter()
    for _ in range(decode_steps):
        r = tfm(tok, cache=c_t, use_cache=True)
        c_t = r["cache"]
        tok = r["logits"][:, -1:].argmax(dim=-1)
    dt = time.perf_counter() - t0
    rows.append(
        {
            "model": "Transformer-6L",
            "ms_per_tok": dt * 1000.0 / decode_steps,
            "tok_per_sec": decode_steps / dt,
            "ops_per_tok": float(cfg.control.n_layers * 2),
            "refine_exec_frac": 1.0,
            "kv_kb": c_t.kv_bytes() / 1024.0,
        }
    )
    del tfm, c_t

    # 2) StaticHybridLM on CPU
    sh = StaticHybridLM(
        StaticHybridConfig(
            vocab_size=vocab_size,
            d_model=cfg.control.d_model,
            n_layers=cfg.control.n_layers,
            attn_layers=tuple(cfg.counterpoint.operators.kv_write_ticks) or (1, 4),
            max_seq_len=max_seq,
            local_heads=cfg.counterpoint.operators.local_heads,
            local_key_head_dim=cfg.counterpoint.operators.local_key_head_dim,
            local_value_head_dim=cfg.counterpoint.operators.local_value_head_dim,
            num_heads=cfg.counterpoint.operators.num_heads,
            num_kv_heads=cfg.counterpoint.operators.num_kv_heads,
            head_dim=cfg.counterpoint.operators.head_dim,
            ffn_hidden_dim=cfg.control.ffn_hidden_dim,
        )
    ).eval()
    c_s, l_s = _chunked_prefill(sh, prompt, chunk_size=128)
    tok = l_s[:, -1:].argmax(dim=-1)
    for _ in range(2):
        r = sh(tok, cache=c_s, use_cache=True)
        c_s = r["cache"]
        tok = r["logits"][:, -1:].argmax(dim=-1)
    t0 = time.perf_counter()
    for _ in range(decode_steps):
        r = sh(tok, cache=c_s, use_cache=True)
        c_s = r["cache"]
        tok = r["logits"][:, -1:].argmax(dim=-1)
    dt = time.perf_counter() - t0
    rows.append(
        {
            "model": "StaticHybrid-6L",
            "ms_per_tok": dt * 1000.0 / decode_steps,
            "tok_per_sec": decode_steps / dt,
            "ops_per_tok": float(cfg.control.n_layers * 2),
            "refine_exec_frac": 1.0,
            "kv_kb": c_s.kv_bytes() / 1024.0,
        }
    )
    del sh, c_s

    # 3) Counterpoint v3: Eager vs True Conditional Branching (`if op == ... / COMMIT: break`)
    cp = CounterpointLM(dataclasses.replace(cfg.counterpoint, max_seq_len=max_seq)).eval()
    _load_ckpt_if_present(cp, cp_ckpt, cpu)

    # Eager baseline at p=0.0
    c_e, l_e = _chunked_prefill(cp, prompt, chunk_size=128, compute_price=0.0)
    tok = l_e[:, -1:].argmax(dim=-1)
    for _ in range(2):
        r = cp(tok, cache=c_e, use_cache=True, compute_price=0.0)
        c_e = r["cache"]
        tok = r["logits"][:, -1:].argmax(dim=-1)
    t0 = time.perf_counter()
    for _ in range(decode_steps):
        r = cp(tok, cache=c_e, use_cache=True, compute_price=0.0)
        c_e = r["cache"]
        tok = r["logits"][:, -1:].argmax(dim=-1)
    dt = time.perf_counter() - t0
    rows.append(
        {
            "model": "CP-v3-Eager(p=0.00)",
            "ms_per_tok": dt * 1000.0 / decode_steps,
            "tok_per_sec": decode_steps / dt,
            "ops_per_tok": float(cfg.counterpoint.max_ticks),
            "refine_exec_frac": 1.0,
            "kv_kb": c_e.kv_bytes() / 1024.0,
        }
    )
    del c_e

    for price in prices:
        c_b, l_b = _chunked_prefill(cp, prompt, chunk_size=128, compute_price=price)
        tok = l_b[:, -1:].argmax(dim=-1)
        for _ in range(2):
            r = cpu_branched_counterpoint_decode_step(cp, tok, c_b, compute_price=price)
            tok = r["logits"][:, -1:].argmax(dim=-1)
        t0 = time.perf_counter()
        ops_sum = 0
        ref_sum = 0
        slots_sum = 0
        for _ in range(decode_steps):
            r = cpu_branched_counterpoint_decode_step(
                cp, tok, c_b, compute_price=price, return_stats=True
            )
            tok = r["logits"][:, -1:].argmax(dim=-1)
            ops_sum += r["stats"]["ops_executed"]
            ref_sum += r["stats"]["refine_executed"]
            slots_sum += r["stats"]["total_slots"]
        dt = time.perf_counter() - t0
        rows.append(
            {
                "model": f"CP-v3-Branched(p={price:.2f})",
                "ms_per_tok": dt * 1000.0 / decode_steps,
                "tok_per_sec": decode_steps / dt,
                "ops_per_tok": ops_sum / float(decode_steps),
                "refine_exec_frac": ref_sum / float(max(slots_sum, 1)),
                "kv_kb": c_b.kv_bytes() / 1024.0,
            }
        )
        del c_b

    return rows


def _print_gpu_table(rows: list[dict[str, Any]]) -> None:
    print("\n=== GPU Batched & Long-Context Serving Benchmark ===")
    hdr = (
        f"{'T_ctx':>5} {'B':>3}  {'Model':<26} {'Status':<6} "
        f"{'ms/step':>8} {'tok/s':>8} {'PeakVRAM':>9} {'KV_MB':>7} {'Ops/tok':>7} {'RefSparse':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if r["status"] != "OK":
            print(
                f"{r['T_ctx']:5d} {r['B']:3d}  {r['model']:<26} {r['status']:<6} "
                f"{'-':>8} {'-':>8} {'-':>9} {'-':>7} {'-':>7} {'-':>9}"
            )
        else:
            ops_s = f"{r['mean_ops_per_tok']:.2f}" if "mean_ops_per_tok" in r else "-"
            ref_s = (
                f"{r['refine_sparsity_frac']*100:.1f}%"
                if "refine_sparsity_frac" in r
                else "-"
            )
            print(
                f"{r['T_ctx']:5d} {r['B']:3d}  {r['model']:<26} {'OK':<6} "
                f"{r['ms_per_step']:8.2f} {r['tok_per_sec']:8.0f} "
                f"{r['peak_vram_mb']:8.1f}M {r['kv_cache_mb']:6.1f}M {ops_s:>7} {ref_s:>9}"
            )


def _print_cpu_table(rows: list[dict[str, Any]], t_ctx: int) -> None:
    print(f"\n=== CPU B=1, T=1 Conditional-Branching Decode (T_ctx={t_ctx}, AVX-512 GDN) ===")
    hdr = f"{'Model':<26} {'ms/tok':>8} {'tok/s':>8} {'Ops/tok':>8} {'RefExec':>8} {'KV_KB':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['model']:<26} {r['ms_per_tok']:8.2f} {r['tok_per_sec']:8.1f} "
            f"{r['ops_per_tok']:8.2f} {r['refine_exec_frac']*100:7.1f}% {r['kv_kb']:7.1f}K"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Batched & Long-Context Serving Benchmark")
    parser.add_argument("--config", type=str, default="configs/counterpoint_v3_30m.yaml")
    parser.add_argument("--cp-ckpt", type=str, default="runs/v3_30m_2000s/counterpoint.pt")
    parser.add_argument("--tfm-ckpt", type=str, default="runs/v3_30m_2000s/transformer.pt")
    parser.add_argument("--ctx-lens", type=int, nargs="+", default=[512, 2048, 4096])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--prices", type=float, nargs="+", default=[0.0, 0.03])
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--include-hybrid", action="store_true", default=True)
    parser.add_argument("--no-hybrid", dest="include_hybrid", action="store_false")
    parser.add_argument("--include-eager-cp", action="store_true", default=False)
    parser.add_argument("--skip-cpu", action="store_true", default=False)
    parser.add_argument("--quick", action="store_true", help="Fast ~5s smoke test")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    cp_ckpt = Path(args.cp_ckpt) if args.cp_ckpt else None
    tfm_ckpt = Path(args.tfm_ckpt) if args.tfm_ckpt else None

    if args.quick:
        ctx_lens = [512]
        batch_sizes = [16]
        prices = tuple(args.prices)
        decode_steps = 8
        warmup_steps = 2
        cpu_ctx = 128
        cpu_steps = 8
    else:
        ctx_lens = list(args.ctx_lens)
        batch_sizes = list(args.batch_sizes)
        prices = tuple(args.prices)
        decode_steps = int(args.decode_steps)
        warmup_steps = int(args.warmup_steps)
        cpu_ctx = 256
        cpu_steps = 32

    summary: dict[str, Any] = {
        "config": args.config,
        "cp_ckpt": str(cp_ckpt) if cp_ckpt and cp_ckpt.is_file() else None,
        "tfm_ckpt": str(tfm_ckpt) if tfm_ckpt and tfm_ckpt.is_file() else None,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }

    if torch.cuda.is_available():
        # 1) Exactness verification
        device = torch.device("cuda")
        ver_cfg = dataclasses.replace(cfg.counterpoint, max_seq_len=256)
        cp_ver = CounterpointLM(ver_cfg).to(device).eval()
        loaded = _load_ckpt_if_present(cp_ver, cp_ckpt, device)
        ver_rows = verify_compacted_equivalence(
            cp_ver,
            device=device,
            batch_size=16,
            prompt_len=64,
            decode_steps=8,
            prices=prices,
        )
        del cp_ver
        _cleanup_cuda()

        print(f"=== Exactness Verification (ckpt_loaded={loaded}) ===")
        for vr in ver_rows:
            print(
                f"  price={vr['price']:.2f}: fp16_step1={vr['fp16_step1_max_diff']:.6f}, "
                f"fp16_multi={vr['fp16_multi_max_diff']:.6f}, "
                f"fp32_max={vr['fp32_max_diff']:.6e}, "
                f"tok_match={vr['fp16_tokens_match']}, passed={vr['passed']}"
            )
            if not vr["passed"]:
                raise RuntimeError(f"Compacted decode equivalence check failed: {vr}")
        summary["equivalence"] = ver_rows

        # 2) GPU Serving Sweep
        gpu_rows: list[dict[str, Any]] = []
        for t_ctx in ctx_lens:
            for b in batch_sizes:
                gpu_rows.append(
                    benchmark_gpu_cell(
                        "transformer",
                        cfg,
                        batch_size=b,
                        t_ctx=t_ctx,
                        decode_steps=decode_steps,
                        warmup_steps=warmup_steps,
                        ckpt_path=tfm_ckpt,
                    )
                )
                if args.include_hybrid:
                    gpu_rows.append(
                        benchmark_gpu_cell(
                            "static_hybrid",
                            cfg,
                            batch_size=b,
                            t_ctx=t_ctx,
                            decode_steps=decode_steps,
                            warmup_steps=warmup_steps,
                        )
                    )
                for p in prices:
                    gpu_rows.append(
                        benchmark_gpu_cell(
                            "counterpoint_compacted",
                            cfg,
                            batch_size=b,
                            t_ctx=t_ctx,
                            decode_steps=decode_steps,
                            warmup_steps=warmup_steps,
                            compute_price=p,
                            ckpt_path=cp_ckpt,
                        )
                    )
                if args.include_eager_cp:
                    gpu_rows.append(
                        benchmark_gpu_cell(
                            "counterpoint_eager",
                            cfg,
                            batch_size=b,
                            t_ctx=t_ctx,
                            decode_steps=decode_steps,
                            warmup_steps=warmup_steps,
                            compute_price=prices[0],
                            ckpt_path=cp_ckpt,
                        )
                    )
        _print_gpu_table(gpu_rows)
        summary["gpu_sweep"] = gpu_rows
    else:
        print("CUDA not available; skipping GPU sweep.")

    if not args.skip_cpu:
        cpu_rows = benchmark_cpu_b1(
            cfg,
            t_ctx=cpu_ctx,
            decode_steps=cpu_steps,
            cp_ckpt=cp_ckpt,
            tfm_ckpt=tfm_ckpt,
            prices=prices,
        )
        _print_cpu_table(cpu_rows, t_ctx=cpu_ctx)
        summary["cpu_b1"] = cpu_rows

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved results to {out_p}")


if __name__ == "__main__":
    main()
