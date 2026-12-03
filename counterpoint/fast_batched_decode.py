"""Unified zero-sync CUDA-Graph Batched Decode Runner for CounterpointLM, ControlTransformerLM, and StaticHybridLM.

Key optimizations over `StaticDecodeRunner`:
1. Zero-copy Hymba sinks inside CUDA Graphs: when `S = num_sink_tokens > 0`, preallocates
   `k_buf`/`v_buf` with length `S + max_seq_len`, prefills slots `0..S-1` ONCE with `sink_k`/`sink_v`,
   sets `static_attn_mask[..., :S] = True`, and writes token `pos` at `pos + S`. SDPA runs
   directly on `(k_buf, v_buf)` with zero `torch.cat` memory copies.
2. Zero-copy MQA view expansion (`.expand(-1, H_q, -1, -1)` when `num_kv_heads == 1`).
3. Supports all three model families (`CounterpointLM` v3/v4/v5 including multi-core,
   `EnhancedGatedDeltaNetOp`, `TAPSController`, and Hymba sinks; `ControlTransformerLM`;
   `StaticHybridLM`) across arbitrary batch sizes and long contexts (`max_seq_len` up to 8192+).
4. In-place chunked prefill (`chunk_size=128`) directly into static KV buffers so large `B * T_ctx`
   never allocates a duplicate KV cache or `[B, T_ctx, V]` logits tensor.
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

from counterpoint.config import ExperimentConfig
from counterpoint.control import ControlTransformerLM, TransformerKVCache
from counterpoint.model import CounterpointCache, CounterpointLM
from counterpoint.nn import apply_rope
from counterpoint.operators.global_attn import GlobalAttentionOp, GlobalTickCache
from counterpoint.operators.local import LocalTickCache
from counterpoint.scheduler import COMMIT, GLOBAL, LOCAL, REFINE
from counterpoint.static_hybrid import StaticHybridCache, StaticHybridConfig, StaticHybridLM

ModelType = CounterpointLM | ControlTransformerLM | StaticHybridLM


def _autocast_ctx(device: torch.device, dtype: torch.dtype | None):
    if dtype is not None:
        return torch.autocast(device_type=device.type, dtype=dtype)
    return contextlib.nullcontext()


def _resolve_autocast_dtype(
    param_dtype: torch.dtype,
    device: torch.device,
    dtype: torch.dtype | None,
) -> torch.dtype | None:
    if dtype is None:
        if device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda")
        return None
    if param_dtype == dtype or dtype == torch.float32:
        return None
    if device.type == "cpu" and dtype == torch.float16:
        # CPU autocast does not support float16; caller should pass dtype=None/float32/bfloat16 on CPU.
        return None
    return dtype


def _build_static_kv_with_sinks(
    batch_size: int,
    num_kv_heads: int,
    max_seq_len: int,
    head_dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Allocate static `[B, H_kv, S + max_seq_len, D]` KV buffers with sinks prefilled in `0..S-1`."""
    if (sink_k is None) != (sink_v is None):
        raise ValueError("sink_k and sink_v must either both be provided or both be None")
    sink_len = int(sink_k.shape[2]) if sink_k is not None else 0
    total_len = sink_len + int(max_seq_len)
    k_buf = torch.zeros(
        (batch_size, num_kv_heads, total_len, head_dim),
        device=device,
        dtype=dtype,
    )
    v_buf = torch.zeros_like(k_buf)
    if sink_len > 0:
        assert sink_k is not None and sink_v is not None
        expected_shape = (1, num_kv_heads, sink_len, head_dim)
        if tuple(sink_k.shape) != expected_shape or tuple(sink_v.shape) != expected_shape:
            raise ValueError(
                f"Expected sink shapes {expected_shape}, got {tuple(sink_k.shape)} and {tuple(sink_v.shape)}"
            )
        k_buf[:, :, :sink_len].copy_(sink_k.to(device=device, dtype=dtype).expand(batch_size, -1, -1, -1))
        v_buf[:, :, :sink_len].copy_(sink_v.to(device=device, dtype=dtype).expand(batch_size, -1, -1, -1))
    return k_buf, v_buf, sink_len


def _build_static_attn_mask(
    batch_size: int,
    max_seq_len: int,
    sink_len: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Allocate static `[B, 1, 1, sink_len + max_seq_len]` bool mask with sink slots enabled."""
    mask = torch.zeros(
        (batch_size, 1, 1, sink_len + max_seq_len),
        device=device,
        dtype=torch.bool,
    )
    if sink_len > 0:
        mask[:, :, :, :sink_len].fill_(True)
    return mask


def _zero_kv_slots(k_buf: torch.Tensor | None, v_buf: torch.Tensor | None, sink_len: int) -> None:
    """Zero token KV slots `[sink_len:]` while preserving prefilled sink slots `[0:sink_len]`."""
    if k_buf is not None:
        k_buf[:, :, sink_len:].zero_()
    if v_buf is not None:
        v_buf[:, :, sink_len:].zero_()


def _expand_kv_for_sdpa(
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return KV views broadcast to `num_heads` (zero-copy for MHA and MQA)."""
    if num_kv_heads == num_heads:
        return k_buf, v_buf
    if num_kv_heads == 1:
        return k_buf.expand(-1, num_heads, -1, -1), v_buf.expand(-1, num_heads, -1, -1)
    g = num_heads // num_kv_heads
    return k_buf.repeat_interleave(g, dim=1), v_buf.repeat_interleave(g, dim=1)


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _mqa_predicated_splitk_stage1(
        Q_ptr,
        K_ptr,
        V_ptr,
        SEL_MASK_ptr,
        VALID_LEN_ptr,
        PART_O_ptr,
        PART_M_ptr,
        PART_L_ptr,
        stride_qb,
        stride_qh,
        stride_kb,
        stride_kt,
        stride_vb,
        stride_vt,
        stride_sel,
        stride_pob,
        stride_pos,
        stride_poh,
        stride_pmb,
        stride_pms,
        scale,
        HQ: tl.constexpr,
        DH: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Zero-sync GPU-predicated Split-K MQA stage 1; exits immediately if `selected_mask[b] == 0`."""
        pid_b = tl.program_id(0)
        is_sel = tl.load(SEL_MASK_ptr + pid_b * stride_sel)
        if is_sel == 0:
            return

        pid_s = tl.program_id(1)
        kv_len = tl.load(VALID_LEN_ptr).to(tl.int32)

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

        chunk = tl.cdiv(kv_len, SPLIT_K)
        s_start = pid_s * chunk
        s_end = tl.minimum(s_start + chunk, kv_len)

        m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, DH), dtype=tl.float32)

        k_base = K_ptr + pid_b * stride_kb
        v_base = V_ptr + pid_b * stride_vb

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
    def _mqa_predicated_splitk_stage2(
        PART_O_ptr,
        PART_M_ptr,
        PART_L_ptr,
        SEL_MASK_ptr,
        HS_ptr,
        O_ptr,
        stride_pob,
        stride_pos,
        stride_poh,
        stride_pmb,
        stride_pms,
        stride_sel,
        stride_hs,
        stride_ob,
        stride_oh,
        HQ: tl.constexpr,
        DH: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_HEAD_SCALE: tl.constexpr,
    ):
        """Zero-sync GPU-predicated Split-K MQA reduction; writes zeros when `selected_mask[b] == 0`."""
        pid_b = tl.program_id(0)
        is_sel = tl.load(SEL_MASK_ptr + pid_b * stride_sel)
        offs_h = tl.arange(0, BLOCK_H)
        offs_d = tl.arange(0, DH)
        mask_h = offs_h < HQ

        if is_sel == 0:
            tl.store(
                O_ptr + pid_b * stride_ob + offs_h[:, None] * stride_oh + offs_d[None, :],
                tl.zeros((BLOCK_H, DH), dtype=O_ptr.dtype.element_ty),
                mask=mask_h[:, None],
            )
            return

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

        out = tl.where(l_sum[:, None] > 0.0, acc / l_sum[:, None], 0.0)
        if HAS_HEAD_SCALE:
            hs = tl.load(HS_ptr + offs_h * stride_hs, mask=mask_h, other=1.0).to(tl.float32)
            out = out * hs[:, None]
        tl.store(
            O_ptr + pid_b * stride_ob + offs_h[:, None] * stride_oh + offs_d[None, :],
            out.to(O_ptr.dtype.element_ty),
            mask=mask_h[:, None],
        )

    _HAS_TRITON_MQA = True
except Exception:
    _HAS_TRITON_MQA = False


def _mqa_predicated_decode_triton(
    q: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    selected_mask: torch.Tensor,
    valid_len_tensor: torch.Tensor,
    head_scale: torch.Tensor | None = None,
    *,
    split_k: int | None = None,
) -> torch.Tensor:
    """Zero-sync GPU-predicated Split-K MQA decode for `q` `[B, H_q, 1, D]` against `[B, 1, max_total_len, D]`."""
    squeeze_q = q.ndim == 4
    q3 = q.squeeze(2) if squeeze_q else q
    if q3.stride(-1) != 1:
        q3 = q3.contiguous()
    B, hq, dh = q3.shape

    k2 = k_buf.squeeze(1) if k_buf.ndim == 4 else k_buf
    v2 = v_buf.squeeze(1) if v_buf.ndim == 4 else v_buf
    max_total_len = k2.shape[1]

    sel = selected_mask.squeeze(1) if selected_mask.ndim == 2 else selected_mask

    if split_k is None:
        if max_total_len < 256:
            split_k = 2
        elif B <= 64:
            split_k = 8
        else:
            split_k = 4

    has_head_scale = head_scale is not None
    if has_head_scale:
        assert head_scale is not None
        hs = head_scale.reshape(hq)
        hs_stride = hs.stride(0)
    else:
        hs = q3
        hs_stride = 0

    part_o = torch.empty((B, split_k, hq, dh), device=q3.device, dtype=torch.float32)
    part_m = torch.empty((B, split_k, hq), device=q3.device, dtype=torch.float32)
    part_l = torch.empty((B, split_k, hq), device=q3.device, dtype=torch.float32)
    out3 = torch.empty_like(q3)

    block_h = 16 if hq <= 16 else (32 if hq <= 32 else 1 << (hq - 1).bit_length())
    _mqa_predicated_splitk_stage1[(B, split_k)](
        q3,
        k2,
        v2,
        sel,
        valid_len_tensor,
        part_o,
        part_m,
        part_l,
        q3.stride(0),
        q3.stride(1),
        k2.stride(0),
        k2.stride(1),
        v2.stride(0),
        v2.stride(1),
        sel.stride(0),
        part_o.stride(0),
        part_o.stride(1),
        part_o.stride(2),
        part_m.stride(0),
        part_m.stride(1),
        scale=dh ** -0.5,
        HQ=hq,
        DH=dh,
        SPLIT_K=split_k,
        BLOCK_N=64,
        BLOCK_H=block_h,
        num_warps=4,
    )
    _mqa_predicated_splitk_stage2[(B,)](
        part_o,
        part_m,
        part_l,
        sel,
        hs,
        out3,
        part_o.stride(0),
        part_o.stride(1),
        part_o.stride(2),
        part_m.stride(0),
        part_m.stride(1),
        sel.stride(0),
        hs_stride,
        out3.stride(0),
        out3.stride(1),
        HQ=hq,
        DH=dh,
        SPLIT_K=split_k,
        BLOCK_H=block_h,
        HAS_HEAD_SCALE=has_head_scale,
        num_warps=4,
    )
    return out3.unsqueeze(2) if squeeze_q else out3


def _global_sdpa_from_static_kv(
    gop: GlobalAttentionOp,
    q_raw: torch.Tensor,
    gate_raw: torch.Tensor | None,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    attn_mask: torch.Tensor,
    *,
    tick: int,
    selected_mask: torch.Tensor | None = None,
    valid_kv_len: torch.Tensor | None = None,
    sink_len: int = 0,
    override_sinks: bool = False,
) -> torch.Tensor:
    """Run GlobalAttentionOp attention directly against static `(k_buf, v_buf)` with zero sink `cat`."""
    B = q_raw.shape[0]
    q = gop.q_norm(q_raw.view(B, 1, gop.num_heads, gop.head_dim))
    q = apply_rope(q, cos, sin)
    tick_idx = min(tick, gop.tick_head_scale.shape[0] - 1)
    head_scale = gop.tick_head_scale[tick_idx]

    use_triton_mqa = (
        _HAS_TRITON_MQA
        and q.is_cuda
        and gop.num_kv_heads == 1
        and gop.head_dim in (32, 64, 128)
        and selected_mask is not None
        and valid_kv_len is not None
        and not override_sinks
        and q.dtype in (torch.float16, torch.bfloat16)
        and k_buf.dtype == q.dtype
    )

    if use_triton_mqa:
        assert selected_mask is not None and valid_kv_len is not None
        attn_out = _mqa_predicated_decode_triton(
            q.transpose(1, 2),
            k_buf,
            v_buf,
            selected_mask,
            valid_kv_len,
            head_scale=head_scale,
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, 1, gop.q_dim)
    else:
        q_h = q.transpose(1, 2)
        if override_sinks and gop.num_sink_tokens > 0:
            # Rare multi-core cross-bank fallback when a different core reads a bank with distinct sink params.
            sk = gop.sink_k.to(k_buf.dtype).expand(B, -1, -1, -1)
            sv = gop.sink_v.to(v_buf.dtype).expand(B, -1, -1, -1)
            k_eff = torch.cat((sk, k_buf[:, :, sink_len:]), dim=2)
            v_eff = torch.cat((sv, v_buf[:, :, sink_len:]), dim=2)
        else:
            k_eff, v_eff = k_buf, v_buf

        k_rep, v_rep = _expand_kv_for_sdpa(k_eff, v_eff, gop.num_heads, gop.num_kv_heads)
        attn_out = F.scaled_dot_product_attention(
            q_h, k_rep, v_rep, attn_mask=attn_mask, is_causal=False
        )
        hs = head_scale.to(attn_out.dtype).view(1, gop.num_heads, 1, 1)
        attn_out = (attn_out * hs).transpose(1, 2).reshape(B, 1, gop.q_dim)

    if gate_raw is not None:
        attn_out = attn_out * torch.sigmoid(gate_raw)
    delta = gop.out_proj(attn_out)
    if selected_mask is not None and (not use_triton_mqa or gop.out_proj.bias is not None):
        delta = delta * selected_mask.to(delta.dtype).unsqueeze(-1)
    return delta


def _build_hybrid_config_from_exp(
    cfg: ExperimentConfig,
    *,
    max_seq_len: int,
    ckpt_path: Path | None = None,
) -> StaticHybridConfig:
    """Build a `StaticHybridConfig` matched to the experiment's Control & Counterpoint dimensions.

    If `ckpt_path` is provided and either a sibling `three_way_results.json` (containing
    `static_hybrid_config`) or the checkpoint weights themselves specify `attn_layers` /
    `ffn_hidden_dim`, those exact dimensions are used so parameter-matched checkpoints load cleanly.
    """
    if ckpt_path is not None and ckpt_path.is_file():
        meta_path = ckpt_path.parent / "three_way_results.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text())
                sh_dict = meta.get("static_hybrid_config")
                if isinstance(sh_dict, dict):
                    valid_fields = {f.name for f in dataclasses.fields(StaticHybridConfig)}
                    kwargs = {k: v for k, v in sh_dict.items() if k in valid_fields}
                    if "attn_layers" in kwargs:
                        kwargs["attn_layers"] = tuple(int(x) for x in kwargs["attn_layers"])
                    kwargs["max_seq_len"] = max_seq_len
                    kwargs["dropout"] = 0.0
                    return StaticHybridConfig(**kwargs)
            except Exception:
                pass

    op_cfg = cfg.counterpoint.operators
    attn_layers = tuple(i for i in op_cfg.kv_write_ticks if i < cfg.control.n_layers) or (1, 4)
    ffn_hidden_dim = 704 if (cfg.control.d_model == 384 and cfg.control.n_layers == 6) else cfg.control.ffn_hidden_dim
    if ckpt_path is not None and ckpt_path.is_file():
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        inferred_attn = tuple(
            i for i in range(cfg.control.n_layers) if f"layers.{i}.mixer.qkvg_proj.weight" in state
        )
        if inferred_attn:
            attn_layers = inferred_attn
        if "layers.0.ffn.gate_up.weight" in state:
            ffn_hidden_dim = int(state["layers.0.ffn.gate_up.weight"].shape[0]) // 2

    return StaticHybridConfig(
        vocab_size=cfg.counterpoint.vocab_size,
        d_model=cfg.control.d_model,
        n_layers=cfg.control.n_layers,
        attn_layers=attn_layers,
        max_seq_len=max_seq_len,
        tie_embeddings=cfg.control.tie_embeddings,
        embed_rank=cfg.control.embed_rank,
        local_heads=op_cfg.local_heads,
        local_key_head_dim=op_cfg.local_key_head_dim,
        local_value_head_dim=op_cfg.local_value_head_dim,
        local_conv_kernel=op_cfg.local_conv_kernel,
        local_alpha_bias=op_cfg.local_alpha_bias,
        local_beta_bias=op_cfg.local_beta_bias,
        local_chunk_size=op_cfg.local_chunk_size,
        use_triton_wy=op_cfg.use_triton_wy,
        num_heads=op_cfg.num_heads,
        num_kv_heads=op_cfg.num_kv_heads,
        head_dim=op_cfg.head_dim,
        rope_theta=op_cfg.rope_theta,
        global_output_gate=op_cfg.global_output_gate,
        ffn_hidden_dim=ffn_hidden_dim,
        rms_eps=cfg.control.rms_eps,
        dropout=0.0,
    )


class BatchedGraphDecodeRunner:
    """Zero-sync CUDA-Graph batched decode runner for all three model families.

    Supports:
    - `CounterpointLM` (v3/v4/v5: multi-core, `EnhancedGatedDeltaNetOp`, `TAPSController`,
      `TickProgramModulator`, `h0_recall`, `use_residual_norm`, `price_conditioned`, Hymba sinks,
      per-tick KV or persistent K-bank KV)
    - `ControlTransformerLM`
    - `StaticHybridLM`

    When `model` is on CPU (or `capture_graph=False`), executes the exact same static-buffer
    step function eagerly without CUDA Graph capture for CPU unit testing.
    """

    def __init__(
        self,
        model: ModelType,
        *,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype | None = torch.float16,
        chunk_size: int = 128,
        global_active_ticks: set[int] | None = None,
        local_active_ticks: set[int] | None = None,
        active_max_ticks: int | None = None,
        compute_price: float | torch.Tensor | None = None,
        warmup_steps: int = 3,
        capture_graph: bool = True,
    ) -> None:
        if not isinstance(model, (CounterpointLM, ControlTransformerLM, StaticHybridLM)):
            raise TypeError(
                "BatchedGraphDecodeRunner supports CounterpointLM, ControlTransformerLM, "
                f"and StaticHybridLM, got {type(model).__name__}"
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

        if isinstance(model, CounterpointLM):
            self.model_kind = "counterpoint"
        elif isinstance(model, ControlTransformerLM):
            self.model_kind = "control"
        else:
            self.model_kind = "static_hybrid"
        self.is_counterpoint = self.model_kind == "counterpoint"

        self.autocast_dtype = _resolve_autocast_dtype(param.dtype, self.device, dtype)

        self.compute_price_buf: torch.Tensor | None = None
        if self.is_counterpoint and compute_price is not None:
            if isinstance(compute_price, torch.Tensor):
                self.compute_price_buf = compute_price.to(device=self.device, dtype=torch.float32).clone()
            else:
                self.compute_price_buf = torch.full(
                    (1, 1, 1), float(compute_price), device=self.device, dtype=torch.float32
                )

        self.k_bufs: list[torch.Tensor | None] = []
        self.v_bufs: list[torch.Tensor | None] = []
        self.k_sink_lens: list[int] = []
        self._bank_primary_core: list[int] = []
        self.conv_bufs: list[torch.Tensor | None] = []
        self.local_states: list[torch.Tensor | None] = []
        self.use_kv_banks = False
        self.num_sink_tokens = 0

        self._init_static_caches()

        # Static graph I/O and position/mask state
        self.static_input_ids = torch.zeros((self.batch_size, 1), device=self.device, dtype=torch.long)
        self.static_cur_pos = torch.zeros((1,), device=self.device, dtype=torch.long)
        self.static_kv_pos = (
            torch.full((1,), self.num_sink_tokens, device=self.device, dtype=torch.long)
            if self.num_sink_tokens > 0
            else self.static_cur_pos
        )
        self.static_valid_kv_len = torch.full(
            (1,), self.num_sink_tokens + 1, device=self.device, dtype=torch.long
        )
        self.static_attn_mask = _build_static_attn_mask(
            self.batch_size,
            self.max_seq_len,
            self.num_sink_tokens,
            device=self.device,
        )
        self._pos = 0

        self.use_cuda_graph = bool(self.device.type == "cuda" and capture_graph)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.static_logits: torch.Tensor
        self.static_next_tok: torch.Tensor

        if self.use_cuda_graph:
            self.graph = torch.cuda.CUDAGraph()
            self._capture(warmup_steps=max(warmup_steps, 2))
        else:
            self._warmup_eager()

    @torch.no_grad()
    def _init_static_caches(self) -> None:
        B = self.batch_size
        M = self.max_seq_len
        param_dtype = next(self.model.parameters()).dtype
        kv_dtype = self.autocast_dtype or param_dtype

        if self.model_kind == "counterpoint":
            model = self.model
            assert isinstance(model, CounterpointLM)
            for gop in model.global_ops:
                gop._get_rope(M, self.device)

            # Infer exact dtypes from model ops / dry run on 1 token if needed
            conv_dtype = param_dtype if self.autocast_dtype is None else self.autocast_dtype
            g0 = model.global_op
            l0 = model.local_op
            pad_len = max(l0.conv_kernel - 1, 0)
            num_ticks = self.active_max_ticks if self.active_max_ticks is not None else model.max_ticks
            self.use_kv_banks = len(model.kv_write_ticks) > 0

            sink_lens = [gop.num_sink_tokens for gop in model.global_ops]
            if len(set(sink_lens)) != 1:
                raise ValueError(f"All cores must share num_sink_tokens, got {sink_lens}")
            self.num_sink_tokens = int(sink_lens[0])

            if self.use_kv_banks:
                for bank_idx, wt in enumerate(model.kv_write_ticks):
                    reader_cores = sorted(
                        {model.core_of_tick(t) for t in range(num_ticks) if model.kv_bank_for_tick(t) == bank_idx}
                    )
                    primary_core = reader_cores[0] if reader_cores else model.core_of_tick(wt)
                    self._bank_primary_core.append(primary_core)
                    gop = model.global_ops[primary_core]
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
                for tick in range(num_ticks):
                    allow_g = self.global_active_ticks is None or tick in self.global_active_ticks
                    if allow_g:
                        gop = model.global_ops[model.core_of_tick(tick)]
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

            for tick in range(num_ticks):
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

        elif self.model_kind == "control":
            model = self.model
            assert isinstance(model, ControlTransformerLM)
            model._get_rope(M, self.device)
            cfg = model.cfg
            self.num_sink_tokens = 0
            for _ in range(cfg.n_layers):
                kb, vb, slen = _build_static_kv_with_sinks(
                    B,
                    cfg.num_kv_heads,
                    M,
                    cfg.head_dim,
                    device=self.device,
                    dtype=kv_dtype,
                )
                self.k_bufs.append(kb)
                self.v_bufs.append(vb)
                self.k_sink_lens.append(slen)

        else:
            model = self.model
            assert isinstance(model, StaticHybridLM)
            conv_dtype = param_dtype if self.autocast_dtype is None else self.autocast_dtype
            attn_sink_lens: list[int] = []
            for layer in model.layers:
                if layer.is_attn:
                    gop = layer.mixer
                    assert isinstance(gop, GlobalAttentionOp)
                    gop._get_rope(M, self.device)
                    attn_sink_lens.append(gop.num_sink_tokens)
            if attn_sink_lens and len(set(attn_sink_lens)) != 1:
                raise ValueError(f"All attention layers must share num_sink_tokens, got {attn_sink_lens}")
            self.num_sink_tokens = int(attn_sink_lens[0]) if attn_sink_lens else 0

            for layer in model.layers:
                if layer.is_attn:
                    gop = layer.mixer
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
                    self.conv_bufs.append(None)
                    self.local_states.append(None)
                else:
                    lop = layer.mixer
                    pad_len = max(lop.conv_kernel - 1, 0)
                    self.k_bufs.append(None)
                    self.v_bufs.append(None)
                    self.k_sink_lens.append(0)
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

    def _step_control(self) -> torch.Tensor:
        model = self.model
        assert isinstance(model, ControlTransformerLM)
        B = self.batch_size
        pos = self.static_cur_pos

        cos_all, sin_all = model._get_rope(self.max_seq_len, self.device)
        cos = cos_all.index_select(0, pos)
        sin = sin_all.index_select(0, pos)

        h = model.embed.embed_tokens(self.static_input_ids)
        for i, layer in enumerate(model.layers):
            x = layer.attn_norm(h)
            q_raw, k_raw, v_raw = torch.split(
                layer.qkv_proj(x), [layer.q_dim, layer.kv_dim, layer.kv_dim], dim=-1
            )
            q = apply_rope(
                layer.q_norm(q_raw.view(B, 1, layer.num_heads, layer.head_dim)), cos, sin
            ).transpose(1, 2)
            k_new = apply_rope(
                layer.k_norm(k_raw.view(B, 1, layer.num_kv_heads, layer.head_dim)), cos, sin
            ).transpose(1, 2)
            v_new = v_raw.view(B, 1, layer.num_kv_heads, layer.head_dim).transpose(1, 2)

            k_buf = self.k_bufs[i]
            v_buf = self.v_bufs[i]
            assert k_buf is not None and v_buf is not None
            k_buf.index_copy_(2, pos, k_new)
            v_buf.index_copy_(2, pos, v_new)

            k_rep, v_rep = _expand_kv_for_sdpa(k_buf, v_buf, layer.num_heads, layer.num_kv_heads)
            attn = F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=self.static_attn_mask, is_causal=False
            )
            h = h + layer.out_proj(attn.transpose(1, 2).reshape(B, 1, layer.q_dim))
            u = layer.ffn_norm(h)
            gate, up = layer.gate_up_proj(u).chunk(2, dim=-1)
            h = h + layer.down_proj(F.silu(gate) * up)

        return model.embed.project_logits(model.final_norm(h))

    def _step_hybrid(self) -> torch.Tensor:
        model = self.model
        assert isinstance(model, StaticHybridLM)
        B = self.batch_size
        pos = self.static_cur_pos
        kv_pos = self.static_kv_pos

        h = model.embed.embed_tokens(self.static_input_ids)
        for i, layer in enumerate(model.layers):
            u = layer.mix_norm(h)
            if layer.is_attn:
                gop = layer.mixer
                assert isinstance(gop, GlobalAttentionOp)
                cos_all, sin_all = gop._get_rope(self.max_seq_len, self.device)
                cos = cos_all.index_select(0, pos)
                sin = sin_all.index_select(0, pos)

                proj = gop.qkvg_proj(u)
                if gop.use_output_gate:
                    q_raw, k_raw, v_raw, gate_raw = torch.split(
                        proj, [gop.q_dim, gop.kv_dim, gop.kv_dim, gop.q_dim], dim=-1
                    )
                else:
                    q_raw, k_raw, v_raw = torch.split(proj, [gop.q_dim, gop.kv_dim, gop.kv_dim], dim=-1)
                    gate_raw = None

                k_new = apply_rope(
                    gop.k_norm(k_raw.view(B, 1, gop.num_kv_heads, gop.head_dim)), cos, sin
                ).transpose(1, 2)
                v_new = v_raw.view(B, 1, gop.num_kv_heads, gop.head_dim).transpose(1, 2)

                k_buf = self.k_bufs[i]
                v_buf = self.v_bufs[i]
                assert k_buf is not None and v_buf is not None
                k_buf.index_copy_(2, kv_pos, k_new)
                v_buf.index_copy_(2, kv_pos, v_new)

                d_mix = _global_sdpa_from_static_kv(
                    gop,
                    q_raw,
                    gate_raw,
                    k_buf,
                    v_buf,
                    cos,
                    sin,
                    self.static_attn_mask,
                    tick=0,
                    sink_len=self.k_sink_lens[i],
                )
            else:
                c_buf = self.conv_bufs[i]
                l_state = self.local_states[i]
                assert c_buf is not None and l_state is not None
                l_cache = LocalTickCache(conv_buf=c_buf, state=l_state)
                d_mix, l_out = layer.mixer(u, tick=0, cache=l_cache, use_cache=True)
                if l_out is not None:
                    if l_out.conv_buf.numel() > 0:
                        c_buf.copy_(l_out.conv_buf)
                    l_state.copy_(l_out.state)

            h = h + d_mix
            h = h + layer.ffn(layer.ffn_norm(h))

        return model.embed.project_logits(model.final_norm(h))

    def _global_write_and_attend_static(
        self,
        gop: GlobalAttentionOp,
        x: torch.Tensor,
        tick_idx: int,
        selected_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_pos: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        *,
        sink_len: int,
        override_sinks: bool = False,
    ) -> torch.Tensor:
        B = self.batch_size
        proj = gop.qkvg_proj(x)
        if gop.use_output_gate:
            q_raw, k_raw, v_raw, gate_raw = torch.split(
                proj, [gop.q_dim, gop.kv_dim, gop.kv_dim, gop.q_dim], dim=-1
            )
        else:
            q_raw, k_raw, v_raw = torch.split(proj, [gop.q_dim, gop.kv_dim, gop.kv_dim], dim=-1)
            gate_raw = None

        k_new = apply_rope(
            gop.k_norm(k_raw.view(B, 1, gop.num_kv_heads, gop.head_dim)), cos, sin
        ).transpose(1, 2)
        v_new = v_raw.view(B, 1, gop.num_kv_heads, gop.head_dim).transpose(1, 2)
        k_buf.index_copy_(2, kv_pos, k_new)
        v_buf.index_copy_(2, kv_pos, v_new)

        return _global_sdpa_from_static_kv(
            gop,
            q_raw,
            gate_raw,
            k_buf,
            v_buf,
            cos,
            sin,
            self.static_attn_mask,
            tick=tick_idx,
            selected_mask=selected_mask,
            valid_kv_len=self.static_valid_kv_len,
            sink_len=sink_len,
            override_sinks=override_sinks,
        )

    def _step_counterpoint(self) -> torch.Tensor:
        model = self.model
        assert isinstance(model, CounterpointLM)
        B = self.batch_size
        pos = self.static_cur_pos
        kv_pos = self.static_kv_pos

        h0 = model.embed.embed_tokens(self.static_input_ids)
        h0_anchor = model.h0_norm(h0) if (model.use_h0_recall and model.h0_norm is not None) else None
        h = h0
        alive = torch.ones((B, 1), dtype=torch.bool, device=self.device)
        exec_counts = torch.zeros((B, 1, 3), dtype=torch.float32, device=self.device)
        prev_op = torch.zeros((B, 1, 4), dtype=torch.float32, device=self.device)
        residual_ratio = (
            torch.zeros((B, 1, 1), dtype=torch.float32, device=self.device)
            if model.cfg.scheduler.use_residual_norm
            else None
        )
        taps_state = None

        cos_all, sin_all = model.global_op._get_rope(self.max_seq_len, self.device)
        cos = cos_all.index_select(0, pos)
        sin = sin_all.index_select(0, pos)

        num_ticks = self.active_max_ticks if self.active_max_ticks is not None else model.max_ticks

        for tick in range(num_ticks):
            tick_idx = min(tick, model.max_ticks - 1)
            core = model.core_of_tick(tick)
            local_op = model.local_ops[core]
            global_op = model.global_ops[core]
            refine_op = model.refine_ops[core]

            decision = model.scheduler(
                h,
                h0,
                exec_counts,
                prev_op,
                alive,
                tick,
                noise_scale=0.0,
                use_balance_bias=False,
                compute_entropy=False,
                compute_price=self.compute_price_buf,
                active_max_ticks=self.active_max_ticks,
                residual_ratio=residual_ratio,
            )
            op = decision.op
            commit_now = alive & (op == COMMIT)
            local_mask = alive & (op == LOCAL)
            global_mask = alive & (op == GLOBAL)
            refine_mask = alive & (op == REFINE)

            h_in = (
                model.tick_modulator.apply_in(h, prev_op, tick)
                if model.tick_modulator is not None
                else h
            )
            if h0_anchor is not None and tick > 0 and model.h0_recall is not None:
                h_in = h_in + model.h0_recall[tick_idx].to(h_in.dtype) * h0_anchor

            u_local = model.local_norm(h_in, tick)
            u_refine = model.refine_norm(h_in, tick)

            s_local = model.tick_scale[tick_idx, LOCAL].to(h.dtype)
            s_global = model.tick_scale[tick_idx, GLOBAL].to(h.dtype)
            s_refine = model.tick_scale[tick_idx, REFINE].to(h.dtype)

            allow_local_cache = self.local_active_ticks is None or tick in self.local_active_ticks
            if not allow_local_cache:
                d_local = torch.zeros_like(h)
            else:
                c_buf = self.conv_bufs[tick]
                l_state = self.local_states[tick]
                assert c_buf is not None and l_state is not None
                l_cache = LocalTickCache(conv_buf=c_buf, state=l_state)
                d_local, l_out = local_op(
                    u_local,
                    tick=tick,
                    selected_mask=local_mask,
                    cache=l_cache,
                    use_cache=True,
                    check_empty=False,
                )
                d_local = d_local * s_local
                if l_out is not None:
                    if l_out.conv_buf.numel() > 0:
                        c_buf.copy_(l_out.conv_buf)
                    l_state.copy_(l_out.state)

            min_global_tick = model.cfg.scheduler.min_global_tick
            if self.use_kv_banks:
                write_bank = model._kv_write_map.get(tick)
                read_bank = model.kv_bank_for_tick(tick)
                can_global = tick >= min_global_tick and read_bank is not None

                if write_bank is None and not can_global:
                    d_global = torch.zeros_like(h)
                elif write_bank is not None and read_bank == write_bank and can_global:
                    u_global = model.global_norm(h_in, tick)
                    k_buf = self.k_bufs[write_bank]
                    v_buf = self.v_bufs[write_bank]
                    assert k_buf is not None and v_buf is not None
                    d_global = (
                        self._global_write_and_attend_static(
                            global_op,
                            u_global,
                            tick_idx,
                            global_mask,
                            cos,
                            sin,
                            kv_pos,
                            k_buf,
                            v_buf,
                            sink_len=self.k_sink_lens[write_bank],
                            override_sinks=(core != self._bank_primary_core[write_bank]),
                        )
                        * s_global
                    )
                else:
                    u_global = model.global_norm(h_in, tick)
                    if write_bank is not None:
                        k_wb = self.k_bufs[write_bank]
                        v_wb = self.v_bufs[write_bank]
                        assert k_wb is not None and v_wb is not None
                        kv_weight = global_op.qkvg_proj.weight[
                            global_op.q_dim : global_op.q_dim + 2 * global_op.kv_dim
                        ]
                        k_raw, v_raw = F.linear(u_global, kv_weight).split(global_op.kv_dim, dim=-1)
                        k_new = apply_rope(
                            global_op.k_norm(
                                k_raw.view(B, 1, global_op.num_kv_heads, global_op.head_dim)
                            ),
                            cos,
                            sin,
                        ).transpose(1, 2)
                        v_new = v_raw.view(B, 1, global_op.num_kv_heads, global_op.head_dim).transpose(1, 2)
                        k_wb.index_copy_(2, kv_pos, k_new)
                        v_wb.index_copy_(2, kv_pos, v_new)

                    if not can_global:
                        d_global = torch.zeros_like(h)
                    else:
                        assert read_bank is not None
                        k_rb = self.k_bufs[read_bank]
                        v_rb = self.v_bufs[read_bank]
                        assert k_rb is not None and v_rb is not None
                        q_raw = F.linear(u_global, global_op.qkvg_proj.weight[: global_op.q_dim])
                        gate_raw = (
                            F.linear(u_global, global_op.qkvg_proj.weight[-global_op.q_dim :])
                            if global_op.use_output_gate
                            else None
                        )
                        d_global = (
                            _global_sdpa_from_static_kv(
                                global_op,
                                q_raw,
                                gate_raw,
                                k_rb,
                                v_rb,
                                cos,
                                sin,
                                self.static_attn_mask,
                                tick=tick_idx,
                                selected_mask=global_mask,
                                valid_kv_len=self.static_valid_kv_len,
                                sink_len=self.k_sink_lens[read_bank],
                                override_sinks=(core != self._bank_primary_core[read_bank]),
                            )
                            * s_global
                        )
            else:
                allow_global_cache = (
                    (self.global_active_ticks is None or tick in self.global_active_ticks)
                    and tick >= min_global_tick
                )
                if not allow_global_cache:
                    d_global = torch.zeros_like(h)
                else:
                    u_global = model.global_norm(h_in, tick)
                    k_buf = self.k_bufs[tick]
                    v_buf = self.v_bufs[tick]
                    assert k_buf is not None and v_buf is not None
                    d_global = (
                        self._global_write_and_attend_static(
                            global_op,
                            u_global,
                            tick_idx,
                            global_mask,
                            cos,
                            sin,
                            kv_pos,
                            k_buf,
                            v_buf,
                            sink_len=self.k_sink_lens[tick],
                        )
                        * s_global
                    )

            d_refine = refine_op(
                u_refine,
                selected_mask=refine_mask,
                check_empty=False,
            ) * s_refine

            delta = d_local + d_global + d_refine
            if model.tick_modulator is not None:
                delta = model.tick_modulator.apply_out(delta, prev_op, tick)
                delta = delta * (alive & ~commit_now).to(delta.dtype).unsqueeze(-1)

            if model.taps is not None:
                delta, taps_state = model.taps.apply(
                    delta, taps_state, tick=tick, alive_mask=(alive & ~commit_now)
                )

            h = h + delta

            if residual_ratio is not None:
                d_rms = delta.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
                h_rms = h.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
                residual_ratio = torch.log((d_rms + 1e-4) / (h_rms + 1e-4))

            op_onehot = F.one_hot(op, num_classes=4).float()
            alive_mask_f = alive.float().unsqueeze(-1)
            exec_counts = exec_counts + op_onehot[..., :3] * alive_mask_f
            prev_op = torch.where(alive.unsqueeze(-1), op_onehot, prev_op)
            alive = alive & ~commit_now

        return model.embed.project_logits(model.final_norm(h))

    def _step_fn(self) -> torch.Tensor:
        with _autocast_ctx(self.device, self.autocast_dtype):
            if self.model_kind == "counterpoint":
                return self._step_counterpoint()
            if self.model_kind == "control":
                return self._step_control()
            return self._step_hybrid()

    def _zero_state_buffers(self) -> None:
        for kb, vb, slen in zip(self.k_bufs, self.v_bufs, self.k_sink_lens):
            _zero_kv_slots(kb, vb, slen)
        for cb, ls in zip(self.conv_bufs, self.local_states):
            if cb is not None:
                cb.zero_()
            if ls is not None:
                ls.zero_()

    @torch.no_grad()
    def _warmup_eager(self) -> None:
        self.static_cur_pos.zero_()
        if self.num_sink_tokens > 0:
            self.static_kv_pos.fill_(self.num_sink_tokens)
        self.static_valid_kv_len.fill_(self.num_sink_tokens + 1)
        self.static_attn_mask.zero_()
        self.static_attn_mask[:, :, :, : self.num_sink_tokens + 1].fill_(True)
        self.static_logits = self._step_fn()
        self.static_next_tok = self.static_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        self._zero_state_buffers()

    @torch.no_grad()
    def _capture(self, *, warmup_steps: int) -> None:
        assert self.graph is not None
        self.static_cur_pos.zero_()
        if self.num_sink_tokens > 0:
            self.static_kv_pos.fill_(self.num_sink_tokens)
        self.static_valid_kv_len.fill_(self.num_sink_tokens + 1)
        self.static_attn_mask.zero_()
        self.static_attn_mask[:, :, :, : self.num_sink_tokens + 1].fill_(True)

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(warmup_steps):
                _ = self._step_fn()
        torch.cuda.current_stream(self.device).wait_stream(stream)

        self._zero_state_buffers()

        with torch.cuda.graph(self.graph):
            self.static_logits = self._step_fn()
            self.static_next_tok = self.static_logits[:, -1, :].argmax(dim=-1, keepdim=True)

        self._zero_state_buffers()

    @torch.no_grad()
    def set_compute_price(self, price: float) -> None:
        if self.compute_price_buf is None:
            raise RuntimeError("Runner was initialized with compute_price=None; pass an initial compute_price")
        self.compute_price_buf.fill_(float(price))

    def kv_bytes(self, *, active_only: bool = True) -> int:
        """Return KV cache memory in bytes (active up to `sink + _pos`, or full allocated capacity)."""
        total = 0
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
        """Chunked prefill (`chunk_size=128` default) directly into static decode KV/local buffers."""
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
        self.static_attn_mask.zero_()
        self.static_attn_mask[:, :, :, : self.num_sink_tokens + prompt_len].fill_(True)
        self._pos = prompt_len

        last_logits: torch.Tensor | None = None

        with _autocast_ctx(self.device, self.autocast_dtype):
            if self.model_kind == "counterpoint":
                model = self.model
                assert isinstance(model, CounterpointLM)
                num_ticks = self.active_max_ticks if self.active_max_ticks is not None else model.max_ticks

                local_views: list[LocalTickCache | None] = [
                    LocalTickCache(conv_buf=cb, state=ls) if (cb is not None and ls is not None) else None
                    for cb, ls in zip(self.conv_bufs, self.local_states)
                ]
                if self.use_kv_banks:
                    bank_views: list[GlobalTickCache | None] = [
                        GlobalTickCache(k_buf=kb[:, :, slen:], v_buf=vb[:, :, slen:], length=0)
                        if (kb is not None and vb is not None)
                        else None
                        for kb, vb, slen in zip(self.k_bufs, self.v_bufs, self.k_sink_lens)
                    ]
                    cache: CounterpointCache = CounterpointCache(
                        local_ticks=local_views,
                        global_ticks=[],
                        global_banks=bank_views,
                    )
                else:
                    tick_views: list[GlobalTickCache | None] = [
                        GlobalTickCache(k_buf=kb[:, :, slen:], v_buf=vb[:, :, slen:], length=0)
                        if (kb is not None and vb is not None)
                        else None
                        for kb, vb, slen in zip(self.k_bufs, self.v_bufs, self.k_sink_lens)
                    ]
                    cache = CounterpointCache(
                        local_ticks=local_views,
                        global_ticks=tick_views,
                        global_banks=[],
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

                for tick in range(min(num_ticks, len(cache.local_ticks))):
                    lc = cache.local_ticks[tick]
                    cb = self.conv_bufs[tick]
                    ls = self.local_states[tick]
                    if lc is not None and cb is not None and ls is not None:
                        if lc.conv_buf.numel() > 0:
                            cb.copy_(lc.conv_buf)
                        ls.copy_(lc.state)

            elif self.model_kind == "control":
                model = self.model
                assert isinstance(model, ControlTransformerLM)
                tfm_cache = TransformerKVCache(
                    k_bufs=list(self.k_bufs),
                    v_bufs=list(self.v_bufs),
                    length=0,
                )
                for start in range(0, prompt_len, csize):
                    chunk = prompt_ids[:, start : start + csize]
                    out = model(chunk, cache=tfm_cache, use_cache=True)
                    tfm_cache = out["cache"]
                    last_logits = out["logits"][:, -1, :].clone()
                    del out

            else:
                model = self.model
                assert isinstance(model, StaticHybridLM)
                sh_cache = StaticHybridCache(
                    local_caches=[
                        LocalTickCache(conv_buf=cb, state=ls)
                        if (cb is not None and ls is not None)
                        else None
                        for cb, ls in zip(self.conv_bufs, self.local_states)
                    ],
                    global_caches=[
                        GlobalTickCache(k_buf=kb[:, :, slen:], v_buf=vb[:, :, slen:], length=0)
                        if (kb is not None and vb is not None)
                        else None
                        for kb, vb, slen in zip(self.k_bufs, self.v_bufs, self.k_sink_lens)
                    ],
                )
                for start in range(0, prompt_len, csize):
                    chunk = prompt_ids[:, start : start + csize]
                    out = model(chunk, cache=sh_cache, use_cache=True)
                    sh_cache = out["cache"]
                    last_logits = out["logits"][:, -1, :].clone()
                    del out

                for i, lc in enumerate(sh_cache.local_caches):
                    cb = self.conv_bufs[i]
                    ls = self.local_states[i]
                    if lc is not None and cb is not None and ls is not None:
                        if lc.conv_buf.numel() > 0:
                            cb.copy_(lc.conv_buf)
                        ls.copy_(lc.state)

        assert last_logits is not None
        return last_logits

    @torch.no_grad()
    def step(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Execute one zero-sync decode step for `token_ids` [B, 1], returning logits [B, V]."""
        if self._pos >= self.max_seq_len:
            raise ValueError(f"Decode position {self._pos} reached max_seq_len={self.max_seq_len}")
        kv_pos = self._pos + self.num_sink_tokens
        self.static_input_ids.copy_(token_ids.view(self.batch_size, 1))
        self.static_cur_pos.fill_(self._pos)
        if self.num_sink_tokens > 0:
            self.static_kv_pos.fill_(kv_pos)
        self.static_valid_kv_len.fill_(kv_pos + 1)
        self.static_attn_mask[:, :, :, kv_pos : kv_pos + 1].fill_(True)

        if self.graph is not None:
            self.graph.replay()
        else:
            self.static_logits = self._step_fn()
            self.static_next_tok = self.static_logits[:, -1, :].argmax(dim=-1, keepdim=True)

        self._pos += 1
        return self.static_logits[:, -1, :]

    @torch.no_grad()
    def step_greedy(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Execute one zero-sync decode step and return greedy next_tok `[B, 1]`."""
        self.step(token_ids)
        return self.static_next_tok

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively generate `max_new_tokens` tokens using chunked prefill + CUDA-Graph decode."""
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
        """Release CUDA graph pool and static buffers explicitly."""
        self.graph = None
        self.k_bufs.clear()
        self.v_bufs.clear()
        self.conv_bufs.clear()
        self.local_states.clear()


@torch.no_grad()
def verify_batched_graph_decode(
    model: ModelType,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 8,
    *,
    dtype: torch.dtype | None = torch.float16,
    chunk_size: int = 128,
    compute_price: float | None = None,
    atol: float = 1e-2,
) -> dict[str, Any]:
    """Verify `BatchedGraphDecodeRunner` matches eager cached decode across prefill + multi-step decode."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    B, prompt_len = prompt_ids.shape
    device = prompt_ids.device
    is_cp = isinstance(model, CounterpointLM)
    max_seq = max(model.cfg.max_seq_len, prompt_len + max_new_tokens)

    runner = BatchedGraphDecodeRunner(
        model,
        batch_size=B,
        max_seq_len=max_seq,
        dtype=dtype,
        chunk_size=chunk_size,
        compute_price=compute_price,
    )
    try:
        with _autocast_ctx(device, runner.autocast_dtype):
            if is_cp:
                eager_out = model(
                    prompt_ids,
                    use_cache=True,
                    noise_scale=0.0,
                    use_balance_bias=False,
                    compute_price=compute_price,
                )
            else:
                eager_out = model(prompt_ids, use_cache=True)

            eager_cache = eager_out["cache"]
            eager_logits = eager_out["logits"][:, -1, :]
            eager_step_logits = [eager_logits]
            tok = eager_logits.argmax(dim=-1, keepdim=True)
            eager_tokens = [prompt_ids, tok]
            for _ in range(max_new_tokens - 1):
                if is_cp:
                    step_res = model(
                        tok,
                        cache=eager_cache,
                        use_cache=True,
                        noise_scale=0.0,
                        use_balance_bias=False,
                        compute_price=compute_price,
                    )
                else:
                    step_res = model(tok, cache=eager_cache, use_cache=True)
                eager_cache = step_res["cache"]
                step_l = step_res["logits"][:, -1, :]
                eager_step_logits.append(step_l)
                tok = step_l.argmax(dim=-1, keepdim=True)
                eager_tokens.append(tok)
            eager_seq = torch.cat(eager_tokens, dim=1)

        graph_prefill_logits = runner.prefill(prompt_ids, chunk_size=chunk_size)
        max_prefill_diff = float((graph_prefill_logits - eager_step_logits[0]).abs().max().item())

        max_step_diff = 0.0
        for step_idx in range(max_new_tokens - 1):
            feed_tok = eager_tokens[1 + step_idx]
            step_l = runner.step(feed_tok)
            diff = float((step_l - eager_step_logits[1 + step_idx]).abs().max().item())
            if diff > max_step_diff:
                max_step_diff = diff

        max_diff = max(max_prefill_diff, max_step_diff)
        graph_seq = runner.generate(prompt_ids, max_new_tokens, temperature=0.0, chunk_size=chunk_size)
        tokens_match = bool(torch.equal(graph_seq, eager_seq))
        return {
            "model_type": type(model).__name__,
            "device": str(device),
            "dtype": str(runner.autocast_dtype or next(model.parameters()).dtype),
            "B": B,
            "prompt_len": prompt_len,
            "max_new_tokens": max_new_tokens,
            "num_sink_tokens": runner.num_sink_tokens,
            "max_prefill_diff": max_prefill_diff,
            "max_step_diff": max_step_diff,
            "max_diff": max_diff,
            "tokens_match": tokens_match,
            "passed": (max_diff < atol),
        }
    finally:
        runner.close()
        del runner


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


def _instantiate_model_for_cell(
    kind: str,
    cfg: ExperimentConfig,
    *,
    max_seq: int,
    device: torch.device,
    ckpt_path: Path | None = None,
) -> tuple[ModelType, str, bool]:
    if kind == "counterpoint":
        m_cfg = dataclasses.replace(cfg.counterpoint, max_seq_len=max_seq)
        model: ModelType = CounterpointLM(m_cfg).to(device).eval()
        label = "CounterpointLM"
    elif kind == "control":
        m_cfg = dataclasses.replace(cfg.control, max_seq_len=max_seq)
        model = ControlTransformerLM(m_cfg).to(device).eval()
        label = "ControlTransformerLM"
    elif kind == "static_hybrid":
        m_cfg = _build_hybrid_config_from_exp(cfg, max_seq_len=max_seq, ckpt_path=ckpt_path)
        model = StaticHybridLM(m_cfg).to(device).eval()
        label = "StaticHybridLM"
    else:
        raise ValueError(f"Unknown model kind: {kind}")

    loaded = _load_ckpt_if_present(model, ckpt_path, device)
    return model, label, loaded


@torch.no_grad()
def benchmark_grid_cell(
    kind: str,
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
    """Benchmark one `(model, B, T_ctx)` cell with synchronized CUDA-Graph timing and OOM handling."""
    device = torch.device("cuda")
    n_warm = max(2, warmup_steps)
    max_seq = t_ctx + n_warm + decode_steps + 8
    model: ModelType | None = None
    runner: BatchedGraphDecodeRunner | None = None

    _cleanup_cuda()
    try:
        model, label, loaded = _instantiate_model_for_cell(
            kind, cfg, max_seq=max_seq, device=device, ckpt_path=ckpt_path
        )
        if kind == "counterpoint" and compute_price is not None:
            label = f"{label}(p={compute_price:.2f})"

        runner = BatchedGraphDecodeRunner(
            model,
            batch_size=batch_size,
            max_seq_len=max_seq,
            dtype=dtype,
            chunk_size=chunk_size,
            compute_price=compute_price,
            warmup_steps=n_warm,
        )

        prompt = torch.randint(0, model.cfg.vocab_size, (batch_size, t_ctx), device=device)
        last_logits = runner.prefill(prompt, chunk_size=chunk_size)
        tok = last_logits.argmax(dim=-1, keepdim=True)
        del prompt, last_logits

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        for _ in range(n_warm):
            tok = runner.step_greedy(tok)

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(decode_steps):
            tok = runner.step_greedy(tok)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        kv_mb = runner.kv_bytes(active_only=True) / (1024.0 * 1024.0)
        kv_alloc_mb = runner.allocated_kv_bytes() / (1024.0 * 1024.0)
        local_mb = runner.local_state_bytes() / (1024.0 * 1024.0)
        ms_per_step = (elapsed * 1000.0) / decode_steps
        tok_per_sec = (batch_size * decode_steps) / elapsed

        return {
            "status": "OK",
            "model": label,
            "kind": kind,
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
        }
    except torch.cuda.OutOfMemoryError:
        return {
            "status": "OOM",
            "model": (
                f"CounterpointLM(p={compute_price:.2f})"
                if kind == "counterpoint" and compute_price is not None
                else kind
            ),
            "kind": kind,
            "B": batch_size,
            "T_ctx": t_ctx,
            "compute_price": compute_price,
        }
    finally:
        if runner is not None:
            runner.close()
        del runner, model
        _cleanup_cuda()


def _parse_int_csv(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_float_csv(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_dtype(raw: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = raw.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype {raw!r}; expected one of {sorted(mapping)}")
    return mapping[key]


def _print_benchmark_table(rows: list[dict[str, Any]]) -> None:
    print("\n=== CUDA-Graph Batched Decode Benchmark ===")
    hdr = (
        f"{'T_ctx':>5} {'B':>3}  {'Model':<26} {'Status':<6} "
        f"{'ms/step':>8} {'tok/s':>9} {'PeakVRAM':>10} {'KV (MB)':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if r["status"] != "OK":
            print(
                f"{r['T_ctx']:5d} {r['B']:3d}  {r['model']:<26} {r['status']:<6} "
                f"{'-':>8} {'-':>9} {'-':>10} {'-':>9}"
            )
        else:
            print(
                f"{r['T_ctx']:5d} {r['B']:3d}  {r['model']:<26} {'OK':<6} "
                f"{r['ms_per_step']:8.2f} {r['tok_per_sec']:9.0f} "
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
    tfm_ckpt: Path | None,
    sh_ckpt: Path | None,
    batch_size: int = 4,
    prompt_len: int = 140,
    decode_steps: int = 6,
) -> list[dict[str, Any]]:
    max_seq = max(cfg.counterpoint.max_seq_len, prompt_len + decode_steps + 8)
    torch.manual_seed(42)
    prompt = torch.randint(0, cfg.counterpoint.vocab_size, (batch_size, prompt_len), device=device)
    atol = 2e-2 if dtype in (torch.float16, torch.bfloat16) and device.type == "cuda" else 1e-4
    ver_rows: list[dict[str, Any]] = []

    checks: list[tuple[str, float | None, Path | None]] = [
        ("control", None, tfm_ckpt),
        ("static_hybrid", None, sh_ckpt),
    ]
    for p in prices:
        checks.append(("counterpoint", p, cp_ckpt))

    for kind, price, ckpt in checks:
        model, label, _ = _instantiate_model_for_cell(
            kind, cfg, max_seq=max_seq, device=device, ckpt_path=ckpt
        )
        res = verify_batched_graph_decode(
            model,
            prompt,
            decode_steps,
            dtype=dtype,
            chunk_size=chunk_size,
            compute_price=price,
            atol=atol,
        )
        res["label"] = f"{label}(p={price:.2f})" if price is not None else label
        ver_rows.append(res)
        del model
        if device.type == "cuda":
            _cleanup_cuda()

    return ver_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-sync CUDA-Graph Batched Decode Benchmark")
    parser.add_argument("--config", type=str, default="configs/counterpoint_v5_30m.yaml")
    parser.add_argument("--cp-ckpt", type=str, default=None)
    parser.add_argument("--tfm-ckpt", type=str, default=None)
    parser.add_argument("--sh-ckpt", type=str, default=None)
    parser.add_argument("--T", type=str, default="512,2048,4096", help="Comma-separated context lengths")
    parser.add_argument("--B", type=str, default="1,16,32,64", help="Comma-separated batch sizes")
    parser.add_argument("--prices", type=str, default="0.0", help="Comma-separated compute prices for CounterpointLM")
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
            tfm_ckpt=tfm_ckpt,
            sh_ckpt=sh_ckpt,
        )
        print(f"=== Numerical Equivalence Verification (device={device.type}, dtype={ver_dtype}) ===")
        for vr in ver_rows:
            print(
                f"  {vr['label']:<26}: max_prefill_diff={vr['max_prefill_diff']:.6f}, "
                f"max_step_diff={vr['max_step_diff']:.6f}, max_diff={vr['max_diff']:.6f}, "
                f"tok_match={vr['tokens_match']}, passed={vr['passed']}"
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
                    for price in prices:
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
                                compute_price=price,
                                ckpt_path=cp_ckpt,
                            )
                        )
            _print_benchmark_table(rows)
            summary["grid"] = rows
        else:
            print("CUDA not available; skipping GPU CUDA-Graph sweep.")

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved results to {out_path}")


__all__ = [
    "BatchedGraphDecodeRunner",
    "benchmark_grid_cell",
    "verify_batched_graph_decode",
]


if __name__ == "__main__":
    main()
