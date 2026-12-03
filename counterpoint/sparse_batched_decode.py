"""Active-Token Bucketed Sparse Batched Decode Runner for CounterpointLM.

Closes the gap vs `StaticHybridLM` in batched serving by executing Counterpoint's learned
conditional routing physically at runtime instead of running all 3 operators densely:
1. Zero-copy Hymba sinks preallocated in static `[B, H_kv, S + max_seq_len, D]` KV buffers
   (plus compressed static `[B, 1, max_seq_len, D_lat]` buffers for MLA v8).
2. Chunked prefill (`chunk_size=128`) directly populating static KV and local state caches.
3. Active-row compaction for `CausalInstructionScheduler` and early exit when all rows `COMMIT`
   (syncing only remaining KV-bank writes and unbroken causal local states for exactness).
4. Disjoint active-token bucketing `(idx_L, idx_G, idx_R)` via one `bincount` sync per tick:
   - Empty buckets (`n_L == 0`, `n_G == 0`, `n_R == 0`) skip projection/attention/SwiGLU work.
   - `GLOBAL` runs `Q/gate` + SDPA (or indirect-indexed Split-K Triton MQA with zero KV copy) +
     `out_proj` ONLY on `[n_G, 1, d]`, slicing KV to `sink_len + cur_pos + 1` with no mask.
   - `REFINE` runs `refine_norm` + SwiGLU `gate_up/down_proj` ONLY on `[n_R, 1, d]`.
   - `LOCAL` preserves unbroken causal GDN state (`conv_buf` + recurrent `state`) and runs
     `out_norm` + `output_gate` + `out_proj` ONLY on `[n_L, 1, d]`.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from counterpoint.config import ExperimentConfig
from counterpoint.fast_batched_decode import (
    BatchedGraphDecodeRunner,
    _autocast_ctx,
    _build_static_kv_with_sinks,
    _cleanup_cuda,
    _expand_kv_for_sdpa,
    _instantiate_model_for_cell,
    _parse_dtype,
    _parse_float_csv,
    _parse_int_csv,
    _resolve_autocast_dtype,
    _zero_kv_slots,
    benchmark_grid_cell,
)
from counterpoint.model import CounterpointCache, CounterpointLM
from counterpoint.nn import apply_rope
from counterpoint.operators.global_attn import GlobalAttentionOp, GlobalTickCache
from counterpoint.operators.local import GatedDeltaNetOp, LocalTickCache, _gdn_infer_fast
from counterpoint.operators.local_v5 import EnhancedGatedDeltaNetOp
from counterpoint.operators.mla_global import MLAGlobalAttentionOp, MLATickCache
from counterpoint.scheduler import COMMIT, GLOBAL, LOCAL, REFINE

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
        """Split-K MQA decode stage 1 reading `[B, 1, KV_LEN, DH]` via `IDX[pid_b]` with zero KV copy."""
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
        """Split-K MQA decode log-sum-exp reduction across K-splits."""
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
    k_active: torch.Tensor,
    v_active: torch.Tensor,
    glb_idx: torch.Tensor | None,
) -> torch.Tensor:
    """Run indirect-indexed Split-K MQA decode for `q` `[n_G, HQ, DH]` against `[B, 1, kv_len, DH]`."""
    ng, hq, dh = q.shape
    kv_len = k_active.shape[2]
    k2 = k_active.squeeze(1)
    v2 = v_active.squeeze(1)
    if kv_len < 256:
        split_k = 2
    elif ng <= 16:
        split_k = 8
    elif ng <= 32:
        split_k = 4
    else:
        split_k = 2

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


def _slice_price_for_alive(
    price_buf: torch.Tensor | None, alive_idx: torch.Tensor | None
) -> torch.Tensor | None:
    if price_buf is None or alive_idx is None or price_buf.ndim == 0 or price_buf.shape[0] == 1:
        return price_buf
    return price_buf.index_select(0, alive_idx)


def _compute_h_in(
    model: CounterpointLM,
    h: torch.Tensor,
    prev_op: torch.Tensor,
    h0_anchor: torch.Tensor | None,
    tick: int,
    tick_idx: int,
) -> torch.Tensor:
    h_in = model.tick_modulator.apply_in(h, prev_op, tick) if model.tick_modulator is not None else h
    if h0_anchor is not None and tick > 0 and model.h0_recall is not None:
        h_in = h_in + model.h0_recall[tick_idx].to(h_in.dtype) * h0_anchor
    return h_in


def _local_state_step(
    local_op: GatedDeltaNetOp | EnhancedGatedDeltaNetOp,
    u_local: torch.Tensor,
    c_buf: torch.Tensor,
    l_state: torch.Tensor,
) -> torch.Tensor:
    """Update `(c_buf, l_state)` in-place across all `B` rows and return raw `[B, H, 1, Dv]`."""
    B = u_local.shape[0]
    H = local_op.num_heads
    Dk = local_op.key_head_dim
    Dv = local_op.value_head_dim

    conv_out, new_conv_buf = local_op._causal_conv(u_local, c_buf)
    u = F.silu(conv_out)
    if isinstance(local_op, EnhancedGatedDeltaNetOp):
        if local_op.conv_skip is not None:
            u = u + local_op.conv_skip.to(u.dtype) * u_local
        proj = local_op.qkvab_proj(u)
        q_raw, k_raw, v_raw, a_raw, b_raw = torch.split(proj, local_op._proj_splits, dim=-1)
        S = local_op.delta_steps
        q = local_op.q_norm(q_raw.view(B, 1, H, Dk))
        q = q * torch.rsqrt(q.float().square().sum(dim=-1, keepdim=True) + 1e-6).to(q.dtype)
        k_precond = (0.5 + torch.sigmoid(local_op.k_scale_proj(u))).to(q.dtype)
        v_write_gate = torch.sigmoid(local_op.v_gate_proj(u)).to(v_raw.dtype)
        g_tok = -F.softplus(-a_raw.float())
        beta_raw = (2.0 * torch.sigmoid(b_raw)) if local_op.signed_beta else torch.sigmoid(b_raw)

        if S == 1:
            k = local_op.k_norm(k_raw.view(B, 1, H, Dk)) * k_precond.view(B, 1, H, Dk)
            k = k * torch.rsqrt(k.float().square().sum(dim=-1, keepdim=True) + 1e-6).to(k.dtype)
            v = v_raw.view(B, 1, H, Dv) * v_write_gate.view(B, 1, H, 1)
            q_h = q.transpose(1, 2)
            k_h = k.transpose(1, 2)
            v_h = v.transpose(1, 2)
            g_h = g_tok.transpose(1, 2)
            b_h = beta_raw.transpose(1, 2)
        else:
            k = local_op.k_norm(k_raw.view(B, 1, S, H, Dk)) * k_precond.view(B, 1, S, H, Dk)
            k = k * torch.rsqrt(k.float().square().sum(dim=-1, keepdim=True) + 1e-6).to(k.dtype)
            v = v_raw.view(B, 1, S, H, Dv) * v_write_gate.view(B, 1, S, H, 1)
            q_full = q.new_zeros(B, 1, S, H, Dk)
            q_full[:, :, -1, :, :] = q
            g_full = g_tok.new_zeros(B, 1, S, H)
            g_full[:, :, 0, :] = g_tok
            beta_full = beta_raw.view(B, 1, S, H)
            q_h = q_full.permute(0, 3, 1, 2, 4).reshape(B, H, S, Dk)
            k_h = k.permute(0, 3, 1, 2, 4).reshape(B, H, S, Dk)
            v_h = v.permute(0, 3, 1, 2, 4).reshape(B, H, S, Dv)
            g_h = g_full.permute(0, 3, 1, 2).reshape(B, H, S)
            b_h = beta_full.permute(0, 3, 1, 2).reshape(B, H, S)

        raw, new_state = _gdn_infer_fast(q_h, k_h, v_h, g_h, b_h, initial_state=l_state)
        if S > 1:
            raw = raw[:, :, S - 1 :: S, :]
    else:
        proj = local_op.qkvab_proj(u)
        q_raw, k_raw, v_raw, a_raw, b_raw = torch.split(
            proj,
            [local_op.key_dim, local_op.key_dim, local_op.value_dim, H, H],
            dim=-1,
        )
        q = local_op.q_norm(q_raw.view(B, 1, H, Dk))
        k = local_op.k_norm(k_raw.view(B, 1, H, Dk))
        v = v_raw.view(B, 1, H, Dv)
        q = q * torch.rsqrt(q.float().square().sum(dim=-1, keepdim=True) + 1e-6).to(q.dtype)
        k = k * torch.rsqrt(k.float().square().sum(dim=-1, keepdim=True) + 1e-6).to(k.dtype)
        g = -F.softplus(-a_raw.float())
        beta = (2.0 * torch.sigmoid(b_raw)) if local_op.signed_beta else torch.sigmoid(b_raw)
        raw, new_state = _gdn_infer_fast(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            g.transpose(1, 2),
            beta.transpose(1, 2),
            initial_state=l_state,
        )

    if new_conv_buf.numel() > 0:
        c_buf.copy_(new_conv_buf)
    l_state.copy_(new_state)
    return raw


def _local_sparse_out(
    local_op: GatedDeltaNetOp | EnhancedGatedDeltaNetOp,
    raw: torch.Tensor,
    u_local: torch.Tensor,
    idx_L: torch.Tensor | None,
    tick_idx: int,
    s_local: torch.Tensor,
) -> torch.Tensor:
    """Run `out_norm`, `output_gate`, and `out_proj` ONLY on the `n_L` rows in `idx_L`."""
    if idx_L is None:
        raw_sel = raw
        u_sel = u_local
    else:
        raw_sel = raw.index_select(0, idx_L)
        u_sel = u_local.index_select(0, idx_L)
    n_L = raw_sel.shape[0]
    raw_sel = local_op.out_norm(raw_sel.transpose(1, 2))
    hs = local_op.tick_head_scale[tick_idx].to(raw_sel.dtype).view(1, 1, local_op.num_heads, 1)
    raw_sel = (raw_sel * hs).reshape(n_L, 1, local_op.value_dim)
    gate_sel = F.silu(local_op.output_gate(u_sel))
    return local_op.out_proj(raw_sel * gate_sel) * s_local


class SparseBatchedDecodeRunner:
    """Active-token bucketed batched decode runner for `CounterpointLM` (v3/v4/v5/v8/v10)."""

    def __init__(
        self,
        model: CounterpointLM,
        *,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype | None = torch.float16,
        chunk_size: int = 128,
        global_active_ticks: set[int] | None = None,
        local_active_ticks: set[int] | None = None,
        active_max_ticks: int | None = None,
        compute_price: float | torch.Tensor | None = None,
    ) -> None:
        if not isinstance(model, CounterpointLM):
            raise TypeError(
                f"SparseBatchedDecodeRunner supports CounterpointLM, got {type(model).__name__}"
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

        param = next(model.parameters())
        self.model = model
        self.device = param.device
        self.batch_size = int(batch_size)
        self.max_seq_len = int(max_seq_len if max_seq_len is not None else model.cfg.max_seq_len)
        self.chunk_size = int(chunk_size)
        self.global_active_ticks = global_active_ticks
        self.local_active_ticks = local_active_ticks
        self.active_max_ticks = active_max_ticks
        self.num_ticks = (
            int(active_max_ticks) if active_max_ticks is not None else int(model.max_ticks)
        )
        self.autocast_dtype = _resolve_autocast_dtype(param.dtype, self.device, dtype)

        self.compute_price_buf: torch.Tensor | None = None
        if compute_price is not None:
            if isinstance(compute_price, torch.Tensor):
                p = compute_price.to(device=self.device, dtype=torch.float32).clone()
                if p.ndim == 1 and p.shape[0] > 1:
                    p = p.view(-1, 1, 1)
                elif p.ndim == 2:
                    p = p.unsqueeze(-1)
                self.compute_price_buf = p
            else:
                self.compute_price_buf = torch.full(
                    (1, 1, 1), float(compute_price), device=self.device, dtype=torch.float32
                )

        self.is_mla = isinstance(model.global_op, MLAGlobalAttentionOp)
        self.use_kv_banks = len(model.kv_write_ticks) > 0
        self.num_sink_tokens = 0
        self.k_bufs: list[torch.Tensor | None] = []
        self.v_bufs: list[torch.Tensor | None] = []
        self.latent_bufs: list[torch.Tensor | None] = []
        self.k_sink_lens: list[int] = []
        self._bank_primary_core: list[int] = []
        self.conv_bufs: list[torch.Tensor | None] = []
        self.local_states: list[torch.Tensor | None] = []

        self._init_static_caches()

        # Preallocated tiny boolean/zero buffers reused on every decode step
        self._ones_bool = torch.ones((self.batch_size, 1), dtype=torch.bool, device=self.device)
        self._pos = 0
        self._last_stats: dict[str, Any] | None = None
        self._total_stats: dict[str, int] = {
            "steps": 0,
            "ops_executed": 0,
            "local_executed": 0,
            "global_executed": 0,
            "refine_executed": 0,
            "ticks_executed": 0,
            "total_slots": 0,
        }

    @torch.no_grad()
    def _init_static_caches(self) -> None:
        model = self.model
        B = self.batch_size
        M = self.max_seq_len
        param_dtype = next(model.parameters()).dtype
        kv_dtype = self.autocast_dtype or param_dtype
        conv_dtype = kv_dtype

        for gop in model.global_ops:
            gop._get_rope(M, self.device)

        sink_lens = [gop.num_sink_tokens for gop in model.global_ops]
        if len(set(sink_lens)) != 1:
            raise ValueError(f"All cores must share num_sink_tokens, got {sink_lens}")
        self.num_sink_tokens = int(sink_lens[0])

        if self.is_mla:
            if self.use_kv_banks:
                for bank_idx, wt in enumerate(model.kv_write_ticks):
                    gop = model.global_ops[model.core_of_tick(wt)]
                    assert isinstance(gop, MLAGlobalAttentionOp)
                    self._bank_primary_core.append(model.core_of_tick(wt))
                    self.latent_bufs.append(
                        torch.zeros((B, 1, M, gop.latent_dim), device=self.device, dtype=kv_dtype)
                    )
            else:
                for tick in range(self.num_ticks):
                    allow_g = self.global_active_ticks is None or tick in self.global_active_ticks
                    if allow_g:
                        gop = model.global_ops[model.core_of_tick(tick)]
                        assert isinstance(gop, MLAGlobalAttentionOp)
                        self.latent_bufs.append(
                            torch.zeros((B, 1, M, gop.latent_dim), device=self.device, dtype=kv_dtype)
                        )
                    else:
                        self.latent_bufs.append(None)
        elif self.use_kv_banks:
            for bank_idx, wt in enumerate(model.kv_write_ticks):
                reader_cores = sorted(
                    {model.core_of_tick(t) for t in range(self.num_ticks) if model.kv_bank_for_tick(t) == bank_idx}
                )
                primary_core = reader_cores[0] if reader_cores else model.core_of_tick(wt)
                self._bank_primary_core.append(primary_core)
                gop = model.global_ops[primary_core]
                assert isinstance(gop, GlobalAttentionOp)
                kb, vb, slen = _build_static_kv_with_sinks(
                    B,
                    gop.num_kv_heads,
                    M,
                    gop.head_dim,
                    device=self.device,
                    dtype=kv_dtype,
                    sink_k=gop.sink_k,
                    sink_v=gop.sink_v,
                )
                self.k_bufs.append(kb)
                self.v_bufs.append(vb)
                self.k_sink_lens.append(slen)
        else:
            for tick in range(self.num_ticks):
                allow_g = self.global_active_ticks is None or tick in self.global_active_ticks
                if allow_g:
                    gop = model.global_ops[model.core_of_tick(tick)]
                    assert isinstance(gop, GlobalAttentionOp)
                    kb, vb, slen = _build_static_kv_with_sinks(
                        B,
                        gop.num_kv_heads,
                        M,
                        gop.head_dim,
                        device=self.device,
                        dtype=kv_dtype,
                        sink_k=gop.sink_k,
                        sink_v=gop.sink_v,
                    )
                    self.k_bufs.append(kb)
                    self.v_bufs.append(vb)
                    self.k_sink_lens.append(slen)
                else:
                    self.k_bufs.append(None)
                    self.v_bufs.append(None)
                    self.k_sink_lens.append(0)

        pad_len = max(model.local_op.conv_kernel - 1, 0)
        for tick in range(self.num_ticks):
            allow_l = self.local_active_ticks is None or tick in self.local_active_ticks
            if allow_l:
                lop = model.local_ops[model.core_of_tick(tick)]
                self.conv_bufs.append(
                    torch.zeros((B, lop.d_model, pad_len), device=self.device, dtype=conv_dtype)
                )
                self.local_states.append(
                    torch.zeros(
                        (B, lop.num_heads, lop.key_head_dim, lop.value_head_dim),
                        device=self.device,
                        dtype=torch.float32,
                    )
                )
            else:
                self.conv_bufs.append(None)
                self.local_states.append(None)

    def _zero_state_buffers(self) -> None:
        for kb, vb, slen in zip(self.k_bufs, self.v_bufs, self.k_sink_lens):
            _zero_kv_slots(kb, vb, slen)
        for lb in self.latent_bufs:
            if lb is not None:
                lb.zero_()
        for cb, ls in zip(self.conv_bufs, self.local_states):
            if cb is not None:
                cb.zero_()
            if ls is not None:
                ls.zero_()

    @torch.no_grad()
    def set_compute_price(self, price: float) -> None:
        if self.compute_price_buf is None:
            self.compute_price_buf = torch.full(
                (1, 1, 1), float(price), device=self.device, dtype=torch.float32
            )
        else:
            self.compute_price_buf.fill_(float(price))

    def reset_stats(self) -> None:
        self._last_stats = None
        for k in self._total_stats:
            self._total_stats[k] = 0

    def get_stats(self) -> dict[str, Any]:
        steps = max(self._total_stats["steps"], 1)
        slots = max(self._total_stats["total_slots"], 1)
        B = self.batch_size
        return {
            **self._total_stats,
            "mean_ops_per_tok": self._total_stats["ops_executed"] / (steps * B),
            "mean_local_per_tok": self._total_stats["local_executed"] / (steps * B),
            "mean_global_per_tok": self._total_stats["global_executed"] / (steps * B),
            "mean_refine_per_tok": self._total_stats["refine_executed"] / (steps * B),
            "mean_ticks_executed": self._total_stats["ticks_executed"] / steps,
            "op_density": self._total_stats["ops_executed"] / slots,
        }

    def kv_bytes(self, *, active_only: bool = True) -> int:
        total = 0
        if self.is_mla:
            for lb in self.latent_bufs:
                if lb is not None:
                    b, h, cap, d = lb.shape
                    seq = self._pos if active_only else cap
                    total += b * h * seq * d * lb.element_size()
            return total
        for kb, slen in zip(self.k_bufs, self.k_sink_lens):
            if kb is not None:
                b, h, cap, d = kb.shape
                seq = (slen + self._pos) if active_only else cap
                total += 2 * b * h * seq * d * kb.element_size()
        return total

    def allocated_kv_bytes(self) -> int:
        return self.kv_bytes(active_only=False)

    def local_state_bytes(self) -> int:
        total = 0
        for cb, ls in zip(self.conv_bufs, self.local_states):
            if cb is not None:
                total += cb.numel() * cb.element_size()
            if ls is not None:
                total += ls.numel() * ls.element_size()
        return total

    @torch.no_grad()
    def prefill(
        self,
        prompt_ids: torch.Tensor,
        *,
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        """Chunked prefill directly into static KV/latent and local state caches."""
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != self.batch_size:
            raise ValueError(
                f"Expected prompt_ids shape [{self.batch_size}, prompt_len], got {tuple(prompt_ids.shape)}"
            )
        prompt_len = prompt_ids.shape[1]
        if prompt_len < 1 or prompt_len > self.max_seq_len:
            raise ValueError(f"prompt_len={prompt_len} must be in [1, {self.max_seq_len}]")

        csize = int(self.chunk_size if chunk_size is None else chunk_size)
        if csize < 1:
            raise ValueError(f"chunk_size must be >= 1, got {csize}")

        self._zero_state_buffers()
        self._pos = prompt_len
        model = self.model
        last_logits: torch.Tensor | None = None

        with _autocast_ctx(self.device, self.autocast_dtype):
            local_views: list[LocalTickCache | None] = [
                LocalTickCache(conv_buf=cb, state=ls) if (cb is not None and ls is not None) else None
                for cb, ls in zip(self.conv_bufs, self.local_states)
            ]
            if self.is_mla:
                mla_views: list[GlobalTickCache | MLATickCache | None] = [
                    MLATickCache(latent_buf=lb, length=0) if lb is not None else None
                    for lb in self.latent_bufs
                ]
                cache = CounterpointCache(
                    local_ticks=local_views,
                    global_ticks=[] if self.use_kv_banks else mla_views,
                    global_banks=mla_views if self.use_kv_banks else [],
                )
            else:
                gv_views: list[GlobalTickCache | MLATickCache | None] = [
                    GlobalTickCache(k_buf=kb[:, :, slen:], v_buf=vb[:, :, slen:], length=0)
                    if (kb is not None and vb is not None)
                    else None
                    for kb, vb, slen in zip(self.k_bufs, self.v_bufs, self.k_sink_lens)
                ]
                cache = CounterpointCache(
                    local_ticks=local_views,
                    global_ticks=[] if self.use_kv_banks else gv_views,
                    global_banks=gv_views if self.use_kv_banks else [],
                )

            for start in range(0, prompt_len, csize):
                chunk = prompt_ids[:, start : start + csize]
                out = model(
                    chunk,
                    cache=cache,
                    use_cache=True,
                    noise_scale=0.0,
                    use_balance_bias=False,
                    compute_price=self.compute_price_buf,
                    active_max_ticks=self.active_max_ticks,
                    global_active_ticks=self.global_active_ticks,
                    local_active_ticks=self.local_active_ticks,
                )
                cache = out["cache"]
                last_logits = out["logits"][:, -1, :].clone()
                del out

            for tick in range(min(self.num_ticks, len(cache.local_ticks))):
                lc = cache.local_ticks[tick]
                cb = self.conv_bufs[tick]
                ls = self.local_states[tick]
                if lc is not None and cb is not None and ls is not None:
                    if lc.conv_buf.numel() > 0:
                        cb.copy_(lc.conv_buf)
                    ls.copy_(lc.state)

        assert last_logits is not None
        return last_logits

    def _write_kv_slot(
        self,
        gop: GlobalAttentionOp | MLAGlobalAttentionOp,
        u_global_all: torch.Tensor,
        slot_idx: int,
        cur_pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> None:
        """Write K/V (or MLA latent) for all `B` rows into static buffer `slot_idx` at `cur_pos`."""
        B = self.batch_size
        if isinstance(gop, MLAGlobalAttentionOp):
            lb = self.latent_bufs[slot_idx]
            assert lb is not None
            c_kv_new, k_rope_new = gop._project_latent(u_global_all, cos, sin)
            latent_new = torch.cat((c_kv_new, k_rope_new), dim=-1)
            lb[:, :, cur_pos : cur_pos + 1].copy_(latent_new)
            return

        kv_pos = cur_pos + self.k_sink_lens[slot_idx]
        kb = self.k_bufs[slot_idx]
        vb = self.v_bufs[slot_idx]
        assert kb is not None and vb is not None
        kv_weight = gop.qkvg_proj.weight[gop.q_dim : gop.q_dim + 2 * gop.kv_dim]
        k_raw, v_raw = F.linear(u_global_all, kv_weight).split(gop.kv_dim, dim=-1)
        k_new = apply_rope(
            gop.k_norm(k_raw.view(B, 1, gop.num_kv_heads, gop.head_dim)), cos, sin
        ).transpose(1, 2)
        v_new = v_raw.view(B, 1, gop.num_kv_heads, gop.head_dim).transpose(1, 2)
        kb[:, :, kv_pos : kv_pos + 1].copy_(k_new)
        vb[:, :, kv_pos : kv_pos + 1].copy_(v_new)

    def _attend_sparse(
        self,
        gop: GlobalAttentionOp | MLAGlobalAttentionOp,
        u_g: torch.Tensor,
        slot_idx: int,
        idx_G: torch.Tensor | None,
        cur_pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        tick_idx: int,
        *,
        override_sinks: bool = False,
    ) -> torch.Tensor:
        """Run Q/gate + attention + out_proj ONLY on `n_G` selected rows."""
        n_G = u_g.shape[0]
        if isinstance(gop, MLAGlobalAttentionOp):
            lb = self.latent_bufs[slot_idx]
            assert lb is not None
            lat_sel = lb[:, :, : cur_pos + 1]
            if idx_G is not None:
                lat_sel = lat_sel.index_select(0, idx_G)
            c_kv_sel, k_rope_sel = lat_sel.split((gop.kv_latent_dim, gop.rope_head_dim), dim=-1)
            q_raw = gop.q_proj(u_g)
            gate_raw = gop.gate_proj(u_g) if gop.gate_proj is not None else None
            return gop._finish_attention(
                u_g,
                q_raw,
                gate_raw,
                c_kv_sel,
                k_rope_sel,
                cos,
                sin,
                tick=tick_idx,
                past_len=cur_pos,
            )

        q_raw = F.linear(u_g, gop.qkvg_proj.weight[: gop.q_dim])
        gate_raw = (
            F.linear(u_g, gop.qkvg_proj.weight[-gop.q_dim :])
            if gop.use_output_gate
            else None
        )
        return self._finish_global_attn(
            gop,
            q_raw,
            gate_raw,
            slot_idx,
            idx_G,
            cur_pos,
            cos,
            sin,
            tick_idx,
            override_sinks=override_sinks,
        )

    def _finish_global_attn(
        self,
        gop: GlobalAttentionOp,
        q_raw: torch.Tensor,
        gate_raw: torch.Tensor | None,
        slot_idx: int,
        idx_G: torch.Tensor | None,
        cur_pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        tick_idx: int,
        *,
        override_sinks: bool = False,
    ) -> torch.Tensor:
        n_G = q_raw.shape[0]
        sink_len = self.k_sink_lens[slot_idx]
        kv_active_len = sink_len + cur_pos + 1
        k_buf = self.k_bufs[slot_idx]
        v_buf = self.v_bufs[slot_idx]
        assert k_buf is not None and v_buf is not None

        q = apply_rope(gop.q_norm(q_raw.view(n_G, 1, gop.num_heads, gop.head_dim)), cos, sin)

        use_triton_mqa = (
            not override_sinks
            and _HAS_TRITON_MQA
            and q.is_cuda
            and gop.num_kv_heads == 1
            and gop.head_dim in (32, 64, 128)
            and q.dtype in (torch.float16, torch.bfloat16)
            and k_buf.dtype == q.dtype
        )
        if use_triton_mqa:
            attn_out = _mqa_decode_triton(
                q.squeeze(1).contiguous(),
                k_buf[:, :, :kv_active_len],
                v_buf[:, :, :kv_active_len],
                idx_G,
            )
            hs = gop.tick_head_scale[tick_idx].to(attn_out.dtype).view(1, gop.num_heads, 1)
            attn_out = (attn_out * hs).reshape(n_G, 1, gop.q_dim)
        else:
            q_h = q.transpose(1, 2)
            if override_sinks and gop.num_sink_tokens > 0:
                assert gop.sink_k is not None and gop.sink_v is not None
                k_tok = k_buf[:, :, sink_len:kv_active_len]
                v_tok = v_buf[:, :, sink_len:kv_active_len]
                if idx_G is not None:
                    k_tok = k_tok.index_select(0, idx_G)
                    v_tok = v_tok.index_select(0, idx_G)
                sk = gop.sink_k.to(k_buf.dtype).expand(n_G, -1, -1, -1)
                sv = gop.sink_v.to(v_buf.dtype).expand(n_G, -1, -1, -1)
                k_sel = torch.cat((sk, k_tok), dim=2)
                v_sel = torch.cat((sv, v_tok), dim=2)
            else:
                k_sel = k_buf[:, :, :kv_active_len]
                v_sel = v_buf[:, :, :kv_active_len]
                if idx_G is not None:
                    k_sel = k_sel.index_select(0, idx_G)
                    v_sel = v_sel.index_select(0, idx_G)
            k_rep, v_rep = _expand_kv_for_sdpa(k_sel, v_sel, gop.num_heads, gop.num_kv_heads)
            attn_h = F.scaled_dot_product_attention(q_h, k_rep, v_rep, is_causal=False)
            hs = gop.tick_head_scale[tick_idx].to(attn_h.dtype).view(1, gop.num_heads, 1, 1)
            attn_out = (attn_h * hs).transpose(1, 2).reshape(n_G, 1, gop.q_dim)

        if gate_raw is not None:
            attn_out = attn_out * torch.sigmoid(gate_raw)
        return gop.out_proj(attn_out)

    def _sync_caches_after_halt(
        self,
        start_tick: int,
        h: torch.Tensor,
        prev_op: torch.Tensor,
        h0_anchor: torch.Tensor | None,
        cur_pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> None:
        """Update remaining KV writes and causal local states when all rows have `COMMIT`ted."""
        model = self.model
        for tick in range(start_tick, self.num_ticks):
            tick_idx = min(tick, model.max_ticks - 1)
            core = model.core_of_tick(tick)
            allow_local = self.local_active_ticks is None or tick in self.local_active_ticks
            if self.use_kv_banks:
                write_slot = model._kv_write_map.get(tick)
            else:
                write_slot = (
                    tick
                    if (self.global_active_ticks is None or tick in self.global_active_ticks)
                    else None
                )
            if not allow_local and write_slot is None:
                continue

            h_in = _compute_h_in(model, h, prev_op, h0_anchor, tick, tick_idx)
            if allow_local:
                c_buf = self.conv_bufs[tick]
                l_state = self.local_states[tick]
                assert c_buf is not None and l_state is not None
                u_local = model.local_norm(h_in, tick)
                _local_state_step(model.local_ops[core], u_local, c_buf, l_state)
            if write_slot is not None:
                u_global_all = model.global_norm(h_in, tick)
                self._write_kv_slot(
                    model.global_ops[core], u_global_all, write_slot, cur_pos, cos, sin
                )

    @torch.no_grad()
    def step(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Execute one active-token bucketed sparse decode step for `token_ids` `[B, 1]`."""
        if self._pos >= self.max_seq_len:
            raise ValueError(f"Decode position {self._pos} reached max_seq_len={self.max_seq_len}")
        if token_ids.numel() != self.batch_size:
            raise ValueError(f"Expected {self.batch_size} tokens, got {token_ids.numel()}")

        model = self.model
        B = self.batch_size
        cur_pos = self._pos
        ids = token_ids.view(B, 1)

        with _autocast_ctx(self.device, self.autocast_dtype):
            h0 = model.embed.embed_tokens(ids)
            h0_anchor = model.h0_norm(h0) if (model.use_h0_recall and model.h0_norm is not None) else None
            h = h0
            exec_counts = torch.zeros((B, 1, 3), dtype=torch.float32, device=self.device)
            prev_op = torch.zeros((B, 1, 4), dtype=torch.float32, device=self.device)
            residual_ratio = (
                torch.zeros((B, 1, 1), dtype=torch.float32, device=self.device)
                if model.cfg.scheduler.use_residual_norm
                else None
            )
            taps_state = None

            cos_all, sin_all = model.global_op._get_rope(self.max_seq_len, self.device)
            cos = cos_all[cur_pos : cur_pos + 1]
            sin = sin_all[cur_pos : cur_pos + 1]

            alive_idx: torch.Tensor | None = None
            n_alive = B
            ops_step = 0
            loc_step = 0
            glb_step = 0
            ref_step = 0
            ticks_exec = 0

            for tick in range(self.num_ticks):
                if n_alive == 0:
                    self._sync_caches_after_halt(tick, h, prev_op, h0_anchor, cur_pos, cos, sin)
                    break

                ticks_exec = tick + 1
                tick_idx = min(tick, model.max_ticks - 1)
                core = model.core_of_tick(tick)
                local_op = model.local_ops[core]
                global_op = model.global_ops[core]
                refine_op = model.refine_ops[core]

                if alive_idx is None:
                    h_a, h0_a, ec_a, po_a, rr_a = h, h0, exec_counts, prev_op, residual_ratio
                    al_a = self._ones_bool
                    price_a = self.compute_price_buf
                else:
                    h_a = h.index_select(0, alive_idx)
                    h0_a = h0.index_select(0, alive_idx)
                    ec_a = exec_counts.index_select(0, alive_idx)
                    po_a = prev_op.index_select(0, alive_idx)
                    rr_a = residual_ratio.index_select(0, alive_idx) if residual_ratio is not None else None
                    al_a = self._ones_bool[:n_alive]
                    price_a = _slice_price_for_alive(self.compute_price_buf, alive_idx)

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
                    compute_price=price_a,
                    active_max_ticks=self.active_max_ticks,
                    residual_ratio=rr_a,
                )
                op_a = decision.op.squeeze(-1)

                # Single D2H sync per tick for exact sparse bucketing
                n_L, n_G, n_R, n_C = torch.bincount(op_a, minlength=4).tolist()
                n_exec = n_L + n_G + n_R
                ops_step += n_exec
                loc_step += n_L
                glb_step += n_G
                ref_step += n_R

                order = torch.argsort(op_a, stable=True)
                sorted_idx = order if alive_idx is None else alive_idx.index_select(0, order)
                idx_L = None if n_L == B else sorted_idx[:n_L]
                idx_G = None if n_G == B else sorted_idx[n_L : n_L + n_G]
                idx_R = None if n_R == B else sorted_idx[n_L + n_G : n_exec]
                exec_idx = None if n_exec == B else sorted_idx[:n_exec]

                allow_local = self.local_active_ticks is None or tick in self.local_active_ticks
                if self.use_kv_banks:
                    write_bank = model._kv_write_map.get(tick)
                    read_bank = model.kv_bank_for_tick(tick)
                    need_write_kv = write_bank is not None
                    need_attend_g = n_G > 0 and read_bank is not None
                else:
                    allow_global = self.global_active_ticks is None or tick in self.global_active_ticks
                    write_bank = tick if allow_global else None
                    read_bank = tick if allow_global else None
                    need_write_kv = allow_global
                    need_attend_g = n_G > 0 and allow_global

                need_full_hin = allow_local or need_write_kv or (n_exec == B)
                if need_full_hin:
                    h_in = _compute_h_in(model, h, prev_op, h0_anchor, tick, tick_idx)
                elif n_exec > 0:
                    assert exec_idx is not None
                    h_exec_raw = h.index_select(0, exec_idx)
                    po_exec_raw = prev_op.index_select(0, exec_idx)
                    anc_exec = None if h0_anchor is None else h0_anchor.index_select(0, exec_idx)
                    h_in_exec = _compute_h_in(model, h_exec_raw, po_exec_raw, anc_exec, tick, tick_idx)
                else:
                    h_in = h  # unused

                s_local = model.tick_scale[tick_idx, LOCAL].to(h.dtype)
                s_global = model.tick_scale[tick_idx, GLOBAL].to(h.dtype)
                s_refine = model.tick_scale[tick_idx, REFINE].to(h.dtype)

                d_L: torch.Tensor | None = None
                d_G: torch.Tensor | None = None
                d_R: torch.Tensor | None = None

                # 1) LOCAL: update unbroken causal state, run out_proj ONLY on idx_L
                if allow_local:
                    c_buf = self.conv_bufs[tick]
                    l_state = self.local_states[tick]
                    assert c_buf is not None and l_state is not None
                    u_local = model.local_norm(h_in, tick)
                    raw_local = _local_state_step(local_op, u_local, c_buf, l_state)
                    if n_L > 0:
                        d_L = _local_sparse_out(local_op, raw_local, u_local, idx_L, tick_idx, s_local)

                # 2) GLOBAL: write KV if scheduled, run Q + SDPA/MQA + out_proj ONLY on idx_G
                u_global_all: torch.Tensor | None = None
                if (
                    need_write_kv
                    and need_attend_g
                    and write_bank == read_bank
                    and n_G == B
                    and isinstance(global_op, GlobalAttentionOp)
                ):
                    # Dense single-tick fast path: fused qkvg_proj once for all B rows
                    assert write_bank is not None
                    u_global_all = model.global_norm(h_in, tick)
                    proj = global_op.qkvg_proj(u_global_all)
                    if global_op.use_output_gate:
                        q_raw, k_raw, v_raw, gate_raw = torch.split(
                            proj,
                            [global_op.q_dim, global_op.kv_dim, global_op.kv_dim, global_op.q_dim],
                            dim=-1,
                        )
                    else:
                        q_raw, k_raw, v_raw = torch.split(
                            proj, [global_op.q_dim, global_op.kv_dim, global_op.kv_dim], dim=-1
                        )
                        gate_raw = None

                    kv_pos = cur_pos + self.k_sink_lens[write_bank]
                    kb = self.k_bufs[write_bank]
                    vb = self.v_bufs[write_bank]
                    assert kb is not None and vb is not None
                    k_new = apply_rope(
                        global_op.k_norm(
                            k_raw.view(B, 1, global_op.num_kv_heads, global_op.head_dim)
                        ),
                        cos,
                        sin,
                    ).transpose(1, 2)
                    v_new = v_raw.view(B, 1, global_op.num_kv_heads, global_op.head_dim).transpose(1, 2)
                    kb[:, :, kv_pos : kv_pos + 1].copy_(k_new)
                    vb[:, :, kv_pos : kv_pos + 1].copy_(v_new)

                    override = self.use_kv_banks and (core != self._bank_primary_core[write_bank])
                    d_G = (
                        self._finish_global_attn(
                            global_op,
                            q_raw,
                            gate_raw,
                            write_bank,
                            None,
                            cur_pos,
                            cos,
                            sin,
                            tick_idx,
                            override_sinks=override,
                        )
                        * s_global
                    )
                else:
                    if need_write_kv:
                        assert write_bank is not None
                        u_global_all = model.global_norm(h_in, tick)
                        self._write_kv_slot(global_op, u_global_all, write_bank, cur_pos, cos, sin)

                    if need_attend_g:
                        assert read_bank is not None
                        if u_global_all is not None:
                            u_g = u_global_all if idx_G is None else u_global_all.index_select(0, idx_G)
                        elif need_full_hin:
                            h_g = h_in if idx_G is None else h_in.index_select(0, idx_G)
                            u_g = model.global_norm(h_g, tick)
                        else:
                            # Map idx_G within exec_idx when h_in_exec was computed sparsely
                            if idx_G is None:
                                h_g = h_in_exec
                            else:
                                h_g = h_in_exec[n_L : n_L + n_G]
                            u_g = model.global_norm(h_g, tick)

                        override = self.use_kv_banks and (core != self._bank_primary_core[read_bank])
                        d_G = (
                            self._attend_sparse(
                                global_op,
                                u_g,
                                read_bank,
                                idx_G,
                                cur_pos,
                                cos,
                                sin,
                                tick_idx,
                                override_sinks=override,
                            )
                            * s_global
                        )

                    # 3) REFINE: SwiGLU ONLY on idx_R
                if n_R > 0:
                    if need_full_hin:
                        h_r = h_in if idx_R is None else h_in.index_select(0, idx_R)
                    elif idx_R is None:
                        h_r = h_in_exec
                    else:
                        h_r = h_in_exec[n_L + n_G : n_exec]
                    u_r = model.refine_norm(h_r, tick)
                    d_R = refine_op._apply_dense(u_r) * s_refine

                # Scatter non-empty disjoint buckets into delta
                delta: torch.Tensor | None = None
                if n_L == B:
                    delta = d_L
                elif n_G == B:
                    delta = d_G
                elif n_R == B:
                    delta = d_R
                elif n_exec > 0:
                    sample_d = d_L if d_L is not None else (d_G if d_G is not None else d_R)
                    assert sample_d is not None
                    delta = sample_d.new_zeros((B, 1, h.shape[-1]))
                    if d_L is not None:
                        assert idx_L is not None
                        delta.index_copy_(0, idx_L, d_L)
                    if d_G is not None:
                        assert idx_G is not None
                        delta.index_copy_(0, idx_G, d_G)
                    if d_R is not None:
                        assert idx_R is not None
                        delta.index_copy_(0, idx_R, d_R)

                if delta is not None:
                    if model.tick_modulator is not None:
                        if exec_idx is None:
                            delta = model.tick_modulator.apply_out(delta, prev_op, tick)
                        else:
                            d_ex = model.tick_modulator.apply_out(
                                delta.index_select(0, exec_idx),
                                prev_op.index_select(0, exec_idx),
                                tick,
                            )
                            delta.index_copy_(0, exec_idx, d_ex)
                    if model.taps is not None:
                        alive_after_commit = torch.zeros((B, 1), dtype=torch.bool, device=self.device)
                        if exec_idx is None:
                            alive_after_commit.fill_(True)
                        else:
                            alive_after_commit[exec_idx] = True
                        delta, taps_state = model.taps.apply(
                            delta, taps_state, tick=tick, alive_mask=alive_after_commit
                        )
                    h = h + delta
                elif model.taps is not None:
                    alive_after_commit = torch.zeros((B, 1), dtype=torch.bool, device=self.device)
                    delta_z = torch.zeros_like(h)
                    _, taps_state = model.taps.apply(
                        delta_z, taps_state, tick=tick, alive_mask=alive_after_commit
                    )

                if residual_ratio is not None and n_exec > 0:
                    assert delta is not None
                    if exec_idx is None:
                        d_rms = delta.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
                        h_rms = h.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
                        residual_ratio = torch.log((d_rms + 1e-4) / (h_rms + 1e-4))
                    else:
                        d_rms = (
                            delta.index_select(0, exec_idx)
                            .detach()
                            .float()
                            .square()
                            .mean(dim=-1, keepdim=True)
                            .sqrt()
                        )
                        h_rms = (
                            h.index_select(0, exec_idx)
                            .detach()
                            .float()
                            .square()
                            .mean(dim=-1, keepdim=True)
                            .sqrt()
                        )
                        residual_ratio.index_copy_(
                            0, exec_idx, torch.log((d_rms + 1e-4) / (h_rms + 1e-4))
                        )

                op_onehot = F.one_hot(op_a, num_classes=4).float().unsqueeze(1)
                if alive_idx is None:
                    exec_counts = exec_counts + op_onehot[..., :3]
                    prev_op = op_onehot
                else:
                    exec_counts.index_add_(0, alive_idx, op_onehot[..., :3])
                    prev_op.index_copy_(0, alive_idx, op_onehot)

                if n_C > 0:
                    alive_idx = exec_idx
                    n_alive = n_exec

            logits = model.embed.project_logits(model.final_norm(h))

        self._pos += 1
        self._last_stats = {
            "ops_executed": ops_step,
            "local_executed": loc_step,
            "global_executed": glb_step,
            "refine_executed": ref_step,
            "ticks_executed": ticks_exec,
            "total_slots": B * self.num_ticks,
        }
        self._total_stats["steps"] += 1
        self._total_stats["ops_executed"] += ops_step
        self._total_stats["local_executed"] += loc_step
        self._total_stats["global_executed"] += glb_step
        self._total_stats["refine_executed"] += ref_step
        self._total_stats["ticks_executed"] += ticks_exec
        self._total_stats["total_slots"] += B * self.num_ticks
        return logits[:, -1, :]

    @torch.no_grad()
    def step_greedy(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.step(token_ids).argmax(dim=-1, keepdim=True)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        prompt_len = prompt_ids.shape[1]
        if prompt_len + max_new_tokens > self.max_seq_len:
            raise ValueError(
                f"prompt_len ({prompt_len}) + max_new_tokens ({max_new_tokens}) "
                f"exceeds max_seq_len ({self.max_seq_len})"
            )
        out_tokens = torch.empty(
            (self.batch_size, prompt_len + max_new_tokens), device=self.device, dtype=torch.long
        )
        out_tokens[:, :prompt_len].copy_(prompt_ids)
        if max_new_tokens == 0:
            return out_tokens

        logits = self.prefill(prompt_ids, chunk_size=chunk_size)
        if temperature <= 0.0:
            next_tok = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits.float() / temperature, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)

        for i in range(max_new_tokens):
            out_tokens[:, prompt_len + i : prompt_len + i + 1].copy_(next_tok)
            if i + 1 < max_new_tokens:
                if temperature <= 0.0:
                    next_tok = self.step_greedy(next_tok)
                else:
                    logits = self.step(next_tok)
                    probs = F.softmax(logits.float() / temperature, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)
        return out_tokens

    def close(self) -> None:
        self.k_bufs.clear()
        self.v_bufs.clear()
        self.latent_bufs.clear()
        self.conv_bufs.clear()
        self.local_states.clear()


@torch.no_grad()
def verify_sparse_batched_decode(
    model: CounterpointLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 8,
    *,
    dtype: torch.dtype | None = torch.float16,
    chunk_size: int = 128,
    compute_price: float | None = None,
    atol: float | None = None,
) -> dict[str, Any]:
    """Verify `SparseBatchedDecodeRunner` matches eager `CounterpointLM` across prefill + multi-step decode."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    B, prompt_len = prompt_ids.shape
    device = prompt_ids.device
    max_seq = max(model.cfg.max_seq_len, prompt_len + max_new_tokens)

    runner = SparseBatchedDecodeRunner(
        model,
        batch_size=B,
        max_seq_len=max_seq,
        dtype=dtype,
        chunk_size=chunk_size,
        compute_price=compute_price,
    )
    eff_dtype = runner.autocast_dtype or next(model.parameters()).dtype
    eff_atol = (
        float(atol)
        if atol is not None
        else (1e-2 if eff_dtype in (torch.float16, torch.bfloat16) else 1e-4)
    )
    try:
        with _autocast_ctx(device, runner.autocast_dtype):
            eager_out = model(
                prompt_ids,
                use_cache=True,
                noise_scale=0.0,
                use_balance_bias=False,
                compute_price=compute_price,
            )
            eager_cache = eager_out["cache"]
            eager_logits = eager_out["logits"][:, -1, :]
            eager_step_logits = [eager_logits]
            tok = eager_logits.argmax(dim=-1, keepdim=True)
            eager_tokens = [prompt_ids, tok]
            for _ in range(max_new_tokens - 1):
                step_res = model(
                    tok,
                    cache=eager_cache,
                    use_cache=True,
                    noise_scale=0.0,
                    use_balance_bias=False,
                    compute_price=compute_price,
                )
                eager_cache = step_res["cache"]
                step_l = step_res["logits"][:, -1, :]
                eager_step_logits.append(step_l)
                tok = step_l.argmax(dim=-1, keepdim=True)
                eager_tokens.append(tok)
            eager_seq = torch.cat(eager_tokens, dim=1)

        sparse_prefill_logits = runner.prefill(prompt_ids, chunk_size=chunk_size)
        max_prefill_diff = float((sparse_prefill_logits - eager_step_logits[0]).abs().max().item())

        max_step_diff = 0.0
        for step_idx in range(max_new_tokens - 1):
            feed_tok = eager_tokens[1 + step_idx]
            step_l = runner.step(feed_tok)
            diff = float((step_l - eager_step_logits[1 + step_idx]).abs().max().item())
            if diff > max_step_diff:
                max_step_diff = diff

        max_diff = max(max_prefill_diff, max_step_diff)
        runner.reset_stats()
        sparse_seq = runner.generate(prompt_ids, max_new_tokens, temperature=0.0, chunk_size=chunk_size)
        tokens_match = bool(torch.equal(sparse_seq, eager_seq))
        stats = runner.get_stats()
        return {
            "model_type": type(model).__name__,
            "device": str(device),
            "dtype": str(eff_dtype),
            "B": B,
            "prompt_len": prompt_len,
            "max_new_tokens": max_new_tokens,
            "compute_price": compute_price,
            "num_sink_tokens": runner.num_sink_tokens,
            "max_prefill_diff": max_prefill_diff,
            "max_step_diff": max_step_diff,
            "max_diff": max_diff,
            "tokens_match": tokens_match,
            "mean_ops_per_tok": stats["mean_ops_per_tok"],
            "passed": (max_diff < eff_atol) and tokens_match,
        }
    finally:
        runner.close()
        del runner


@torch.no_grad()
def benchmark_sparse_grid_cell(
    cfg: ExperimentConfig,
    *,
    batch_size: int,
    t_ctx: int,
    decode_steps: int = 32,
    warmup_steps: int = 3,
    chunk_size: int = 128,
    dtype: torch.dtype | None = torch.float16,
    compute_price: float | None = None,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Benchmark `SparseBatchedDecodeRunner` on one `(B, T_ctx, compute_price)` cell."""
    device = torch.device("cuda")
    n_warm = max(2, warmup_steps)
    max_seq = t_ctx + n_warm + decode_steps + 8
    model: CounterpointLM | None = None
    runner: SparseBatchedDecodeRunner | None = None
    label = (
        f"SparseCP(p={compute_price:.3f})" if compute_price is not None else "SparseCP"
    )

    _cleanup_cuda()
    try:
        m, _, loaded = _instantiate_model_for_cell(
            "counterpoint", cfg, max_seq=max_seq, device=device, ckpt_path=ckpt_path
        )
        assert isinstance(m, CounterpointLM)
        model = m
        runner = SparseBatchedDecodeRunner(
            model,
            batch_size=batch_size,
            max_seq_len=max_seq,
            dtype=dtype,
            chunk_size=chunk_size,
            compute_price=compute_price,
        )

        prompt = torch.randint(0, model.cfg.vocab_size, (batch_size, t_ctx), device=device)
        last_logits = runner.prefill(prompt, chunk_size=chunk_size)
        tok = last_logits.argmax(dim=-1, keepdim=True)
        del prompt, last_logits

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        for _ in range(n_warm):
            tok = runner.step_greedy(tok)

        runner.reset_stats()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(decode_steps):
            tok = runner.step_greedy(tok)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

        stats = runner.get_stats()
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        kv_mb = runner.kv_bytes(active_only=True) / (1024.0 * 1024.0)
        kv_alloc_mb = runner.allocated_kv_bytes() / (1024.0 * 1024.0)
        local_mb = runner.local_state_bytes() / (1024.0 * 1024.0)
        ms_per_step = (elapsed * 1000.0) / decode_steps
        tok_per_sec = (batch_size * decode_steps) / elapsed

        return {
            "status": "OK",
            "model": label,
            "kind": "sparse_counterpoint",
            "loaded_ckpt": loaded,
            "B": batch_size,
            "T_ctx": t_ctx,
            "decode_steps": decode_steps,
            "compute_price": compute_price,
            "num_sink_tokens": runner.num_sink_tokens,
            "ms_per_step": ms_per_step,
            "tok_per_sec": tok_per_sec,
            "peak_vram_mb": peak_vram_mb,
            "kv_cache_mb": kv_mb,
            "kv_allocated_mb": kv_alloc_mb,
            "local_state_mb": local_mb,
            "mean_ops_per_tok": stats["mean_ops_per_tok"],
            "mean_local_per_tok": stats["mean_local_per_tok"],
            "mean_global_per_tok": stats["mean_global_per_tok"],
            "mean_refine_per_tok": stats["mean_refine_per_tok"],
            "op_density": stats["op_density"],
        }
    except torch.cuda.OutOfMemoryError:
        return {
            "status": "OOM",
            "model": label,
            "kind": "sparse_counterpoint",
            "B": batch_size,
            "T_ctx": t_ctx,
            "compute_price": compute_price,
        }
    finally:
        if runner is not None:
            runner.close()
        del runner, model
        _cleanup_cuda()


def _print_benchmark_table(rows: list[dict[str, Any]]) -> None:
    print("\n=== Sparse Bucketed vs CUDA-Graph Batched Decode Benchmark ===")
    hdr = (
        f"{'T_ctx':>5} {'B':>3}  {'Model':<26} {'Status':<6} "
        f"{'ms/step':>8} {'tok/s':>9} {'Ops/tok':>8} {'PeakVRAM':>10} {'KV (MB)':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if r["status"] != "OK":
            print(
                f"{r['T_ctx']:5d} {r['B']:3d}  {r['model']:<26} {r['status']:<6} "
                f"{'-':>8} {'-':>9} {'-':>8} {'-':>10} {'-':>9}"
            )
        else:
            ops_str = f"{r['mean_ops_per_tok']:8.2f}" if "mean_ops_per_tok" in r else f"{'-':>8}"
            print(
                f"{r['T_ctx']:5d} {r['B']:3d}  {r['model']:<26} {'OK':<6} "
                f"{r['ms_per_step']:8.2f} {r['tok_per_sec']:9.0f} {ops_str} "
                f"{r['peak_vram_mb']:9.1f}M {r['kv_cache_mb']:8.2f}M"
            )


def _run_equivalence_suite(
    cfg: ExperimentConfig,
    *,
    device: torch.device,
    dtype: torch.dtype | None,
    chunk_size: int,
    prices: list[float],
    cp_ckpt: Path | None,
    batch_size: int = 4,
    prompt_len: int = 140,
    decode_steps: int = 8,
) -> list[dict[str, Any]]:
    max_seq = max(cfg.counterpoint.max_seq_len, prompt_len + decode_steps + 8)
    torch.manual_seed(42)
    prompt = torch.randint(0, cfg.counterpoint.vocab_size, (batch_size, prompt_len), device=device)
    atol = 2.5e-2 if dtype in (torch.float16, torch.bfloat16) and device.type == "cuda" else 1e-4

    model, label, _ = _instantiate_model_for_cell(
        "counterpoint", cfg, max_seq=max_seq, device=device, ckpt_path=cp_ckpt
    )
    assert isinstance(model, CounterpointLM)
    ver_rows: list[dict[str, Any]] = []
    try:
        for price in prices:
            res = verify_sparse_batched_decode(
                model,
                prompt,
                decode_steps,
                dtype=dtype,
                chunk_size=chunk_size,
                compute_price=price,
                atol=atol,
            )
            res["label"] = f"{label}(p={price:.3f})"
            ver_rows.append(res)
    finally:
        del model
        if device.type == "cuda":
            _cleanup_cuda()
    return ver_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sparse Active-Token Bucketed vs CUDA-Graph Batched Decode Benchmark"
    )
    parser.add_argument("--config", type=str, default="configs/counterpoint_v10_30m.yaml")
    parser.add_argument("--cp-ckpt", type=str, default=None)
    parser.add_argument("--tfm-ckpt", type=str, default=None)
    parser.add_argument("--sh-ckpt", type=str, default=None)
    parser.add_argument("--T", type=str, default="512,2048,4096,8192", help="Comma-separated context lengths")
    parser.add_argument("--B", type=str, default="16,32,64", help="Comma-separated batch sizes")
    parser.add_argument(
        "--prices",
        type=str,
        default="0.0,0.01,0.025",
        help="Comma-separated compute prices for SparseBatchedDecodeRunner",
    )
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--skip-verify", action="store_true", default=False)
    parser.add_argument("--verify-only", action="store_true", default=False)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    t_list = _parse_int_csv(args.T)
    b_list = _parse_int_csv(args.B)
    prices = _parse_float_csv(args.prices)
    dtype = _parse_dtype(args.dtype)

    cp_ckpt = Path(args.cp_ckpt) if args.cp_ckpt else None
    tfm_ckpt = Path(args.tfm_ckpt) if args.tfm_ckpt else None
    sh_ckpt = Path(args.sh_ckpt) if args.sh_ckpt else None

    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    summary: dict[str, Any] = {
        "config": args.config,
        "device": torch.cuda.get_device_name(0) if has_cuda else "cpu",
        "dtype": str(dtype),
        "T": t_list,
        "B": b_list,
        "prices": prices,
    }

    if not args.skip_verify:
        ver_dtype = dtype if has_cuda else torch.float32
        ver_rows = _run_equivalence_suite(
            cfg,
            device=device,
            dtype=ver_dtype,
            chunk_size=args.chunk_size,
            prices=prices,
            cp_ckpt=cp_ckpt,
        )
        print(f"=== Sparse Decode Numerical Equivalence (device={device.type}, dtype={ver_dtype}) ===")
        for vr in ver_rows:
            print(
                f"  {vr['label']:<28}: max_prefill_diff={vr['max_prefill_diff']:.6f}, "
                f"max_step_diff={vr['max_step_diff']:.6f}, max_diff={vr['max_diff']:.6f}, "
                f"tok_match={vr['tokens_match']}, ops={vr['mean_ops_per_tok']:.2f}, passed={vr['passed']}"
            )
            if not vr["passed"]:
                raise RuntimeError(f"Equivalence verification failed for {vr['label']}: {vr}")
        summary["equivalence"] = ver_rows

    if not args.verify_only:
        if has_cuda:
            rows: list[dict[str, Any]] = []
            for t_ctx in t_list:
                for b in b_list:
                    rows.append(
                        benchmark_grid_cell(
                            "control",
                            cfg,
                            batch_size=b,
                            t_ctx=t_ctx,
                            decode_steps=args.decode_steps,
                            warmup_steps=args.warmup_steps,
                            chunk_size=args.chunk_size,
                            dtype=dtype,
                            ckpt_path=tfm_ckpt,
                        )
                    )
                    rows.append(
                        benchmark_grid_cell(
                            "static_hybrid",
                            cfg,
                            batch_size=b,
                            t_ctx=t_ctx,
                            decode_steps=args.decode_steps,
                            warmup_steps=args.warmup_steps,
                            chunk_size=args.chunk_size,
                            dtype=dtype,
                            ckpt_path=sh_ckpt,
                        )
                    )
                    rows.append(
                        benchmark_grid_cell(
                            "counterpoint",
                            cfg,
                            batch_size=b,
                            t_ctx=t_ctx,
                            decode_steps=args.decode_steps,
                            warmup_steps=args.warmup_steps,
                            chunk_size=args.chunk_size,
                            dtype=dtype,
                            compute_price=0.0,
                            ckpt_path=cp_ckpt,
                        )
                    )
                    for price in prices:
                        rows.append(
                            benchmark_sparse_grid_cell(
                                cfg,
                                batch_size=b,
                                t_ctx=t_ctx,
                                decode_steps=args.decode_steps,
                                warmup_steps=args.warmup_steps,
                                chunk_size=args.chunk_size,
                                dtype=dtype,
                                compute_price=price,
                                ckpt_path=cp_ckpt,
                            )
                        )
            _print_benchmark_table(rows)
            summary["grid"] = rows
        else:
            print("CUDA not available; skipping GPU benchmark sweep.")

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved results to {out_path}")


__all__ = [
    "SparseBatchedDecodeRunner",
    "benchmark_sparse_grid_cell",
    "verify_sparse_batched_decode",
]


if __name__ == "__main__":
    main()
