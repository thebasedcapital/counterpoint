"""Custom Triton kernels for Gated DeltaNet chunkwise WY training and single-step decode.

Designed for Triton 3.5.1 on NVIDIA Turing (sm_75) and newer GPUs:
- `triton_unit_tril_inv`: custom autograd Function computing `(I + L)^{-1}` in fp32
  SRAM/registers via recursive 16x16 block inversion + merge, with exact analytical
  backward `dL = -(A_inv^T @ dA_inv @ A_inv^T).tril(-1)`.
- `gdn_chunk_wy_triton`: differentiable chunkwise WY Gated DeltaNet fusing chunk prep,
  `triton_unit_tril_inv`, and the inter-chunk state recurrence scan.
- `gdn_decode_step_triton`: single-token (T=1) CUDA decode fusing state decay,
  prediction, error, rank-1 state update, and query read in one Triton kernel.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _inv_16x16(L_block):
        """Invert (I + L_block) where L_block is [16, 16] strictly lower triangular fp32."""
        offs = tl.arange(0, 16)
        eye = tl.where(offs[:, None] == offs[None, :], 1.0, 0.0)
        X = eye - L_block
        for i in range(1, 16):
            mask_row = (offs[:, None] == i) & (offs[None, :] < i)
            a_i = tl.sum(tl.where(mask_row, X, 0.0), axis=0)
            x_i = tl.sum(a_i[:, None] * X, axis=0) + tl.where(offs == i, 1.0, 0.0)
            X = tl.where(offs[:, None] == i, x_i[None, :], X)
        return X

    @triton.jit
    def _unit_tril_inv_64_kernel(
        L_ptr,
        OUT_ptr,
        stride_n,
        stride_r,
        stride_c,
        C: tl.constexpr,
    ):
        """Invert (I + L) for strictly lower-triangular C x C matrices (C <= 64) in fp32."""
        pid = tl.program_id(0)
        l_base = L_ptr + pid * stride_n
        o_base = OUT_ptr + pid * stride_n

        offs16 = tl.arange(0, 16)
        r0 = offs16[:, None]
        c0 = offs16[None, :]
        m00 = (r0 < C) & (c0 < C) & (r0 > c0)
        L00 = tl.load(l_base + r0 * stride_r + c0 * stride_c, mask=m00, other=0.0).to(tl.float32)
        Ai00 = _inv_16x16(L00)

        if C <= 16:
            tl.store(o_base + r0 * stride_r + c0 * stride_c, Ai00, mask=(r0 < C) & (c0 < C))
            return

        r1 = (16 + offs16)[:, None]
        c1 = (16 + offs16)[None, :]
        m11 = (r1 < C) & (c1 < C) & (r1 > c1)
        L11 = tl.load(l_base + r1 * stride_r + c1 * stride_c, mask=m11, other=0.0).to(tl.float32)
        Ai11 = _inv_16x16(L11)

        L10 = tl.load(l_base + r1 * stride_r + c0 * stride_c, mask=(r1 < C) & (c0 < C), other=0.0).to(tl.float32)
        Ai10 = -tl.dot(Ai11, tl.dot(L10, Ai00, input_precision="ieee"), input_precision="ieee")

        tl.store(o_base + r0 * stride_r + c0 * stride_c, Ai00, mask=(r0 < C) & (c0 < C))
        tl.store(o_base + r1 * stride_r + c0 * stride_c, Ai10, mask=(r1 < C) & (c0 < C))
        tl.store(o_base + r1 * stride_r + c1 * stride_c, Ai11, mask=(r1 < C) & (c1 < C))
        tl.store(
            o_base + r0 * stride_r + c1 * stride_c,
            tl.zeros((16, 16), dtype=tl.float32),
            mask=(r0 < C) & (c1 < C),
        )

        if C <= 32:
            return

        r2 = (32 + offs16)[:, None]
        c2 = (32 + offs16)[None, :]
        m22 = (r2 < C) & (c2 < C) & (r2 > c2)
        L22 = tl.load(l_base + r2 * stride_r + c2 * stride_c, mask=m22, other=0.0).to(tl.float32)
        Ai22 = _inv_16x16(L22)

        r3 = (48 + offs16)[:, None]
        c3 = (48 + offs16)[None, :]
        m33 = (r3 < C) & (c3 < C) & (r3 > c3)
        L33 = tl.load(l_base + r3 * stride_r + c3 * stride_c, mask=m33, other=0.0).to(tl.float32)
        Ai33 = _inv_16x16(L33)

        L32 = tl.load(l_base + r3 * stride_r + c2 * stride_c, mask=(r3 < C) & (c2 < C), other=0.0).to(tl.float32)
        Ai32 = -tl.dot(Ai33, tl.dot(L32, Ai22, input_precision="ieee"), input_precision="ieee")

        tl.store(o_base + r2 * stride_r + c2 * stride_c, Ai22, mask=(r2 < C) & (c2 < C))
        tl.store(o_base + r3 * stride_r + c2 * stride_c, Ai32, mask=(r3 < C) & (c2 < C))
        tl.store(o_base + r3 * stride_r + c3 * stride_c, Ai33, mask=(r3 < C) & (c3 < C))
        tl.store(
            o_base + r2 * stride_r + c3 * stride_c,
            tl.zeros((16, 16), dtype=tl.float32),
            mask=(r2 < C) & (c3 < C),
        )

        offs32 = tl.arange(0, 32)
        ru = offs32[:, None]
        cu = (32 + offs32)[None, :]
        tl.store(
            o_base + ru * stride_r + cu * stride_c,
            tl.zeros((32, 32), dtype=tl.float32),
            mask=(ru < C) & (cu < C),
        )

        L20 = tl.load(l_base + r2 * stride_r + c0 * stride_c, mask=(r2 < C) & (c0 < C), other=0.0).to(tl.float32)
        L21 = tl.load(l_base + r2 * stride_r + c1 * stride_c, mask=(r2 < C) & (c1 < C), other=0.0).to(tl.float32)
        L30 = tl.load(l_base + r3 * stride_r + c0 * stride_c, mask=(r3 < C) & (c0 < C), other=0.0).to(tl.float32)
        L31 = tl.load(l_base + r3 * stride_r + c1 * stride_c, mask=(r3 < C) & (c1 < C), other=0.0).to(tl.float32)

        T20 = tl.dot(L20, Ai00, input_precision="ieee") + tl.dot(L21, Ai10, input_precision="ieee")
        T21 = tl.dot(L21, Ai11, input_precision="ieee")
        T30 = tl.dot(L30, Ai00, input_precision="ieee") + tl.dot(L31, Ai10, input_precision="ieee")
        T31 = tl.dot(L31, Ai11, input_precision="ieee")

        Ai20 = -tl.dot(Ai22, T20, input_precision="ieee")
        Ai21 = -tl.dot(Ai22, T21, input_precision="ieee")
        Ai30 = -(tl.dot(Ai32, T20, input_precision="ieee") + tl.dot(Ai33, T30, input_precision="ieee"))
        Ai31 = -(tl.dot(Ai32, T21, input_precision="ieee") + tl.dot(Ai33, T31, input_precision="ieee"))

        tl.store(o_base + r2 * stride_r + c0 * stride_c, Ai20, mask=(r2 < C) & (c0 < C))
        tl.store(o_base + r2 * stride_r + c1 * stride_c, Ai21, mask=(r2 < C) & (c1 < C))
        tl.store(o_base + r3 * stride_r + c0 * stride_c, Ai30, mask=(r3 < C) & (c0 < C))
        tl.store(o_base + r3 * stride_r + c1 * stride_c, Ai31, mask=(r3 < C) & (c1 < C))

    @triton.jit
    def _chunk_prep_fwd_kernel(
        G_ptr, BETA_ptr, KK_ptr, QK_ptr,
        L_ptr, QKA_ptr, KDEC_S_ptr, QDEC_S_ptr, W_S_ptr, SDEC_ptr, GCUM_ptr,
        C: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_C)
        mask_1d = offs < C

        g = tl.load(G_ptr + pid * C + offs, mask=mask_1d, other=0.0).to(tl.float32)
        b = tl.load(BETA_ptr + pid * C + offs, mask=mask_1d, other=0.0).to(tl.float32)

        g_cum = tl.cumsum(g, axis=0)
        g_end = tl.sum(tl.where(offs == (C - 1), g_cum, 0.0), axis=0)

        tl.store(GCUM_ptr + pid * C + offs, g_cum, mask=mask_1d)
        tl.store(W_S_ptr + pid * C + offs, b * tl.exp(g_cum), mask=mask_1d)
        tl.store(KDEC_S_ptr + pid * C + offs, tl.exp(tl.clamp(g_end - g_cum, -30.0, 0.0)), mask=mask_1d)
        tl.store(QDEC_S_ptr + pid * C + offs, tl.exp(tl.clamp(g_cum, -30.0, 0.0)), mask=mask_1d)
        tl.store(SDEC_ptr + pid, tl.exp(tl.clamp(g_end, -30.0, 0.0)))

        r = offs[:, None]
        c = offs[None, :]
        mask_2d = (r < C) & (c < C)

        diff = tl.clamp(g_cum[:, None] - g_cum[None, :], -30.0, 0.0)
        exp_diff = tl.exp(diff)
        decay_strict = tl.where((r > c) & mask_2d, exp_diff, 0.0)
        decay_incl = tl.where((r >= c) & mask_2d, exp_diff, 0.0)

        kk = tl.load(KK_ptr + pid * C * C + r * C + c, mask=mask_2d, other=0.0).to(tl.float32)
        qk = tl.load(QK_ptr + pid * C * C + r * C + c, mask=mask_2d, other=0.0).to(tl.float32)

        L = b[:, None] * decay_strict * kk
        qka = qk * decay_incl

        tl.store(L_ptr + pid * C * C + r * C + c, L, mask=mask_2d)
        tl.store(QKA_ptr + pid * C * C + r * C + c, qka, mask=mask_2d)

    @triton.jit
    def _chunk_prep_bwd_kernel(
        GCUM_ptr, BETA_ptr, KK_ptr, QK_ptr,
        DL_ptr, DQKA_ptr, DKDEC_S_ptr, DQDEC_S_ptr, DW_S_ptr, DSDEC_ptr,
        DG_ptr, DBETA_ptr, DKK_ptr, DQK_ptr,
        C: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_C)
        mask_1d = offs < C

        g_cum = tl.load(GCUM_ptr + pid * C + offs, mask=mask_1d, other=0.0).to(tl.float32)
        b = tl.load(BETA_ptr + pid * C + offs, mask=mask_1d, other=0.0).to(tl.float32)
        g_end = tl.sum(tl.where(offs == (C - 1), g_cum, 0.0), axis=0)

        dw_s = tl.load(DW_S_ptr + pid * C + offs, mask=mask_1d, other=0.0).to(tl.float32)
        dkdec_s = tl.load(DKDEC_S_ptr + pid * C + offs, mask=mask_1d, other=0.0).to(tl.float32)
        dqdec_s = tl.load(DQDEC_S_ptr + pid * C + offs, mask=mask_1d, other=0.0).to(tl.float32)
        dsdec = tl.load(DSDEC_ptr + pid).to(tl.float32)

        r = offs[:, None]
        c = offs[None, :]
        mask_2d = (r < C) & (c < C)

        raw_diff = g_cum[:, None] - g_cum[None, :]
        diff_clamped = tl.clamp(raw_diff, -30.0, 0.0)
        exp_diff = tl.exp(diff_clamped)
        in_clamp_2d = (raw_diff >= -30.0) & (raw_diff <= 0.0)

        decay_strict = tl.where((r > c) & mask_2d, exp_diff, 0.0)
        decay_incl = tl.where((r >= c) & mask_2d, exp_diff, 0.0)

        kk = tl.load(KK_ptr + pid * C * C + r * C + c, mask=mask_2d, other=0.0).to(tl.float32)
        qk = tl.load(QK_ptr + pid * C * C + r * C + c, mask=mask_2d, other=0.0).to(tl.float32)
        dL = tl.load(DL_ptr + pid * C * C + r * C + c, mask=mask_2d, other=0.0).to(tl.float32)
        dqka = tl.load(DQKA_ptr + pid * C * C + r * C + c, mask=mask_2d, other=0.0).to(tl.float32)

        dkk = dL * b[:, None] * decay_strict
        dqk = dqka * decay_incl
        tl.store(DKK_ptr + pid * C * C + r * C + c, dkk, mask=mask_2d)
        tl.store(DQK_ptr + pid * C * C + r * C + c, dqk, mask=mask_2d)

        exp_gc = tl.exp(g_cum)
        db = tl.sum(dL * decay_strict * kk, axis=1) + dw_s * exp_gc
        tl.store(DBETA_ptr + pid * C + offs, db, mask=mask_1d)

        d_diff_strict = tl.where((r > c) & mask_2d & in_clamp_2d, dL * b[:, None] * kk * exp_diff, 0.0)
        d_diff_incl = tl.where((r >= c) & mask_2d & in_clamp_2d, dqka * qk * exp_diff, 0.0)
        d_diff = d_diff_strict + d_diff_incl

        dg_cum = tl.sum(d_diff, axis=1) - tl.sum(d_diff, axis=0)
        dg_cum += dw_s * b * exp_gc

        q_in = (g_cum >= -30.0) & (g_cum <= 0.0) & mask_1d
        dg_cum += tl.where(q_in, dqdec_s * tl.exp(tl.clamp(g_cum, -30.0, 0.0)), 0.0)

        kd_diff = g_end - g_cum
        kd_in = (kd_diff >= -30.0) & (kd_diff <= 0.0) & mask_1d
        dk_term = tl.where(kd_in, dkdec_s * tl.exp(tl.clamp(kd_diff, -30.0, 0.0)), 0.0)
        dg_cum -= dk_term

        end_in = (g_end >= -30.0) & (g_end <= 0.0)
        dg_end = tl.sum(dk_term, axis=0) + tl.where(end_in, dsdec * tl.exp(tl.clamp(g_end, -30.0, 0.0)), 0.0)
        dg_cum += tl.where(offs == (C - 1), dg_end, 0.0)

        dg = tl.sum(tl.where(r <= c, dg_cum[None, :], 0.0), axis=1)
        tl.store(DG_ptr + pid * C + offs, dg, mask=mask_1d)

    @triton.jit
    def _gdn_chunk_rec_fwd_kernel(
        U_ptr, W_ptr, QKA_ptr, QDEC_ptr, KDEC_ptr, SDEC_ptr, S_INIT_ptr,
        OUT_ptr, S_HIST_ptr, UEFF_HIST_ptr, S_FINAL_ptr,
        NC: tl.constexpr, C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
        BC: tl.constexpr, BDK: tl.constexpr, BDV: tl.constexpr,
        HAS_INIT: tl.constexpr,
    ):
        bh = tl.program_id(0)
        v_blk = tl.program_id(1)
        v_start = v_blk * BDV

        offs_c = tl.arange(0, BC)
        offs_c2 = tl.arange(0, BC)
        offs_k = tl.arange(0, BDK)
        offs_v = v_start + tl.arange(0, BDV)

        mask_c = offs_c < C
        mask_k = offs_k < DK
        mask_v = offs_v < DV
        mask_kv = mask_k[:, None] & mask_v[None, :]
        mask_cv = mask_c[:, None] & mask_v[None, :]
        mask_ck = mask_c[:, None] & mask_k[None, :]
        mask_cc = mask_c[:, None] & mask_c[None, :]

        dtype = U_ptr.dtype.element_ty
        if HAS_INIT:
            S = tl.load(
                S_INIT_ptr + bh * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                mask=mask_kv, other=0.0,
            ).to(dtype)
        else:
            S = tl.zeros((BDK, BDV), dtype=dtype)

        for c_idx in range(NC):
            chunk_id = bh * NC + c_idx
            tl.store(
                S_HIST_ptr + chunk_id * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                S, mask=mask_kv,
            )
            U_c = tl.load(U_ptr + chunk_id * C * DV + offs_c[:, None] * DV + offs_v[None, :], mask=mask_cv, other=0.0)
            W_c = tl.load(W_ptr + chunk_id * C * DK + offs_c[:, None] * DK + offs_k[None, :], mask=mask_ck, other=0.0)
            u_eff = (U_c - tl.dot(W_c, S, out_dtype=tl.float32)).to(dtype)
            tl.store(UEFF_HIST_ptr + chunk_id * C * DV + offs_c[:, None] * DV + offs_v[None, :], u_eff, mask=mask_cv)

            qka_c = tl.load(QKA_ptr + chunk_id * C * C + offs_c[:, None] * C + offs_c2[None, :], mask=mask_cc, other=0.0)
            o_c = tl.dot(qka_c, u_eff, out_dtype=tl.float32)

            qdec_c = tl.load(QDEC_ptr + chunk_id * C * DK + offs_c[:, None] * DK + offs_k[None, :], mask=mask_ck, other=0.0)
            o_c = (o_c + tl.dot(qdec_c, S, out_dtype=tl.float32)).to(dtype)
            tl.store(OUT_ptr + chunk_id * C * DV + offs_c[:, None] * DV + offs_v[None, :], o_c, mask=mask_cv)

            kdec_c = tl.load(KDEC_ptr + chunk_id * C * DK + offs_c[:, None] * DK + offs_k[None, :], mask=mask_ck, other=0.0)
            sdec_c = tl.load(SDEC_ptr + chunk_id).to(tl.float32)
            S = (S * sdec_c + tl.dot(tl.trans(kdec_c), u_eff, out_dtype=tl.float32)).to(dtype)

        tl.store(S_FINAL_ptr + bh * DK * DV + offs_k[:, None] * DV + offs_v[None, :], S.to(tl.float32), mask=mask_kv)

    @triton.jit
    def _gdn_chunk_rec_bwd_kernel(
        DO_ptr, DS_FINAL_ptr,
        W_ptr, QKA_ptr, QDEC_ptr, KDEC_ptr, SDEC_ptr, S_HIST_ptr,
        DU_ptr, DS_HIST_ptr, DSDEC_PART_ptr, DS_INIT_ptr,
        BH: tl.constexpr, NC: tl.constexpr, C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
        BC: tl.constexpr, BDK: tl.constexpr, BDV: tl.constexpr,
        HAS_INIT_GRAD: tl.constexpr,
    ):
        bh = tl.program_id(0)
        v_blk = tl.program_id(1)
        v_start = v_blk * BDV

        offs_c = tl.arange(0, BC)
        offs_c2 = tl.arange(0, BC)
        offs_k = tl.arange(0, BDK)
        offs_v = v_start + tl.arange(0, BDV)

        mask_c = offs_c < C
        mask_k = offs_k < DK
        mask_v = offs_v < DV
        mask_kv = mask_k[:, None] & mask_v[None, :]
        mask_cv = mask_c[:, None] & mask_v[None, :]
        mask_ck = mask_c[:, None] & mask_k[None, :]
        mask_cc = mask_c[:, None] & mask_c[None, :]

        dtype = DO_ptr.dtype.element_ty
        dS = tl.load(
            DS_FINAL_ptr + bh * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
            mask=mask_kv, other=0.0,
        ).to(tl.float32)

        for rev_i in range(NC):
            c_idx = NC - 1 - rev_i
            chunk_id = bh * NC + c_idx

            tl.store(
                DS_HIST_ptr + chunk_id * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                dS.to(dtype), mask=mask_kv,
            )

            dO_c = tl.load(DO_ptr + chunk_id * C * DV + offs_c[:, None] * DV + offs_v[None, :], mask=mask_cv, other=0.0)
            S_c = tl.load(S_HIST_ptr + chunk_id * DK * DV + offs_k[:, None] * DV + offs_v[None, :], mask=mask_kv, other=0.0).to(tl.float32)
            dsdec_p = tl.sum(dS * S_c)
            tl.store(DSDEC_PART_ptr + v_blk * BH * NC + chunk_id, dsdec_p)

            dS_mat = dS.to(dtype)
            qka_c = tl.load(QKA_ptr + chunk_id * C * C + offs_c[:, None] * C + offs_c2[None, :], mask=mask_cc, other=0.0)
            du_eff = tl.dot(tl.trans(qka_c), dO_c, out_dtype=tl.float32)
            kdec_c = tl.load(KDEC_ptr + chunk_id * C * DK + offs_c[:, None] * DK + offs_k[None, :], mask=mask_ck, other=0.0)
            du_eff = (du_eff + tl.dot(kdec_c, dS_mat, out_dtype=tl.float32)).to(dtype)
            tl.store(DU_ptr + chunk_id * C * DV + offs_c[:, None] * DV + offs_v[None, :], du_eff, mask=mask_cv)

            sdec_c = tl.load(SDEC_ptr + chunk_id).to(tl.float32)
            qdec_c = tl.load(QDEC_ptr + chunk_id * C * DK + offs_c[:, None] * DK + offs_k[None, :], mask=mask_ck, other=0.0)
            dS = sdec_c * dS + tl.dot(tl.trans(qdec_c), dO_c, out_dtype=tl.float32)
            W_c = tl.load(W_ptr + chunk_id * C * DK + offs_c[:, None] * DK + offs_k[None, :], mask=mask_ck, other=0.0)
            dS = dS - tl.dot(tl.trans(W_c), du_eff, out_dtype=tl.float32)

        if HAS_INIT_GRAD:
            tl.store(DS_INIT_ptr + bh * DK * DV + offs_k[:, None] * DV + offs_v[None, :], dS, mask=mask_kv)

    @triton.jit
    def _gdn_decode_step_kernel(
        Q_ptr, K_ptr, V_ptr, A_ptr, BETA_ptr, S_IN_ptr, S_OUT_ptr, OUT_ptr,
        stride_qb, stride_qh,
        stride_kb, stride_kh,
        stride_vb, stride_vh,
        stride_ab, stride_ah,
        stride_bb, stride_bh,
        stride_sb, stride_sh, stride_sk, stride_sv,
        stride_ob, stride_oh,
        H: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BDK: tl.constexpr,
        BDV: tl.constexpr,
        HAS_INIT: tl.constexpr,
        scale,
    ):
        bh = tl.program_id(0)
        v_blk = tl.program_id(1)
        b = bh // H
        h = bh % H

        offs_k = tl.arange(0, BDK)
        offs_v = v_blk * BDV + tl.arange(0, BDV)
        mask_k = offs_k < DK
        mask_v = offs_v < DV
        mask_kv = mask_k[:, None] & mask_v[None, :]

        qt = tl.load(Q_ptr + b * stride_qb + h * stride_qh + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        kt = tl.load(K_ptr + b * stride_kb + h * stride_kh + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        vt = tl.load(V_ptr + b * stride_vb + h * stride_vh + offs_v, mask=mask_v, other=0.0).to(tl.float32)
        alpha = tl.load(A_ptr + b * stride_ab + h * stride_ah).to(tl.float32)
        beta = tl.load(BETA_ptr + b * stride_bb + h * stride_bh).to(tl.float32)

        if HAS_INIT:
            S = tl.load(
                S_IN_ptr + b * stride_sb + h * stride_sh + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv,
                mask=mask_kv, other=0.0,
            ).to(tl.float32)
        else:
            S = tl.zeros((BDK, BDV), dtype=tl.float32)

        S = S * alpha
        pred = tl.sum(S * kt[:, None], axis=0)
        err = beta * (vt - pred)
        S = S + kt[:, None] * err[None, :]
        ot = scale * tl.sum(S * qt[:, None], axis=0)

        tl.store(OUT_ptr + b * stride_ob + h * stride_oh + offs_v, ot.to(OUT_ptr.dtype.element_ty), mask=mask_v)
        tl.store(S_OUT_ptr + bh * DK * DV + offs_k[:, None] * DV + offs_v[None, :], S, mask=mask_kv)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


class _TritonUnitTrilInv(torch.autograd.Function):
    """Computes `(I + L)^{-1}` for strictly lower-triangular `L` of size `C <= 64`."""

    @staticmethod
    def forward(ctx, L: torch.Tensor) -> torch.Tensor:
        orig_shape = L.shape
        C = orig_shape[-1]
        L_flat = L.contiguous().view(-1, C, C)
        N = L_flat.shape[0]
        A_inv = torch.empty((N, C, C), device=L.device, dtype=torch.float32)
        if N > 0:
            _unit_tril_inv_64_kernel[(N,)](
                L_flat, A_inv, L_flat.stride(0), L_flat.stride(1), L_flat.stride(2), C=C, num_warps=4
            )
        ctx.save_for_backward(A_inv)
        ctx.orig_shape = orig_shape
        ctx.in_dtype = L.dtype
        return A_inv.view(orig_shape)

    @staticmethod
    def backward(ctx, dA_inv: torch.Tensor):
        (A_inv,) = ctx.saved_tensors
        C = ctx.orig_shape[-1]
        dA_flat = dA_inv.float().reshape(-1, C, C)
        A_inv_T = A_inv.transpose(-1, -2)
        dL = -torch.matmul(torch.matmul(A_inv_T, dA_flat), A_inv_T)
        dL = dL.tril(-1)
        return dL.view(ctx.orig_shape).to(ctx.in_dtype)


def triton_unit_tril_inv(L: torch.Tensor) -> torch.Tensor:
    """Differentiable inversion `(I + L)^{-1}` for strictly lower-triangular `L` (C <= 64)."""
    C = L.shape[-1]
    if not _HAS_TRITON or not L.is_cuda or C > 64 or C == 0:
        A = torch.eye(C, device=L.device, dtype=torch.float32) + L.float().tril(-1)
        eye = torch.eye(C, device=L.device, dtype=torch.float32).expand_as(A)
        return torch.linalg.solve_triangular(A, eye, upper=False, unitriangular=True)
    return _TritonUnitTrilInv.apply(L)


class _ChunkPrepFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g_c: torch.Tensor, b_c: torch.Tensor, kk: torch.Tensor, qk: torch.Tensor):
        g_c = g_c.contiguous()
        b_c = b_c.contiguous()
        kk = kk.contiguous()
        qk = qk.contiguous()
        N, C = g_c.shape
        BLOCK_C = max(16, triton.next_power_of_2(C))
        L = torch.empty((N, C, C), device=g_c.device, dtype=torch.float32)
        qk_attn = torch.empty((N, C, C), device=g_c.device, dtype=qk.dtype)
        k_dec_s = torch.empty((N, C), device=g_c.device, dtype=qk.dtype)
        q_dec_s = torch.empty((N, C), device=g_c.device, dtype=qk.dtype)
        w_s = torch.empty((N, C), device=g_c.device, dtype=torch.float32)
        s_dec = torch.empty((N,), device=g_c.device, dtype=qk.dtype)
        g_cum = torch.empty((N, C), device=g_c.device, dtype=torch.float32)
        if N > 0:
            _chunk_prep_fwd_kernel[(N,)](
                g_c, b_c, kk, qk,
                L, qk_attn, k_dec_s, q_dec_s, w_s, s_dec, g_cum,
                C=C, BLOCK_C=BLOCK_C, num_warps=4,
            )
        ctx.save_for_backward(g_cum, b_c, kk, qk)
        ctx.C = C
        ctx.BLOCK_C = BLOCK_C
        return L, qk_attn, k_dec_s, q_dec_s, w_s, s_dec

    @staticmethod
    def backward(ctx, dL, dqk_attn, dk_dec_s, dq_dec_s, dw_s, ds_dec):
        g_cum, b_c, kk, qk = ctx.saved_tensors
        N, C = b_c.shape
        dg = torch.empty((N, C), device=b_c.device, dtype=torch.float32)
        db = torch.empty_like(b_c)
        dkk = torch.empty_like(kk)
        dqk = torch.empty_like(qk)
        if N > 0:
            _chunk_prep_bwd_kernel[(N,)](
                g_cum, b_c, kk, qk,
                dL.contiguous(), dqk_attn.contiguous(),
                dk_dec_s.contiguous(), dq_dec_s.contiguous(),
                dw_s.contiguous(), ds_dec.contiguous(),
                dg, db, dkk, dqk,
                C=ctx.C, BLOCK_C=ctx.BLOCK_C, num_warps=4,
            )
        return dg, db, dkk, dqk


class _ChunkRecFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, U, W, qk_attn, q_dec, k_dec, s_dec, initial_state):
        B, H, NC, C, Dv = U.shape
        Dk = W.shape[-1]
        BH = B * H
        cdtype = U.dtype

        BC = max(16, triton.next_power_of_2(C))
        BDK = max(16, triton.next_power_of_2(Dk))
        BDV = min(16 if BDK > 64 else 32, max(16, triton.next_power_of_2(Dv)))
        n_v = triton.cdiv(Dv, BDV)
        num_stages = 1 if cdtype == torch.float32 else 2

        out = torch.empty((B, H, NC, C, Dv), device=U.device, dtype=cdtype)
        S_hist = torch.empty((B, H, NC, Dk, Dv), device=U.device, dtype=cdtype)
        u_eff_hist = torch.empty((B, H, NC, C, Dv), device=U.device, dtype=cdtype)
        S_final = torch.empty((B, H, Dk, Dv), device=U.device, dtype=torch.float32)

        s_init = initial_state.to(cdtype).contiguous() if initial_state is not None else out
        _gdn_chunk_rec_fwd_kernel[(BH, n_v)](
            U.contiguous(), W.contiguous(), qk_attn.contiguous(),
            q_dec.contiguous(), k_dec.contiguous(), s_dec.contiguous(), s_init,
            out, S_hist, u_eff_hist, S_final,
            NC=NC, C=C, DK=Dk, DV=Dv, BC=BC, BDK=BDK, BDV=BDV,
            HAS_INIT=(initial_state is not None), num_warps=8, num_stages=num_stages,
        )
        ctx.save_for_backward(W, qk_attn, q_dec, k_dec, s_dec, S_hist, u_eff_hist)
        ctx.has_init = initial_state is not None
        ctx.init_dtype = initial_state.dtype if initial_state is not None else cdtype
        ctx.dims = (B, H, NC, C, Dk, Dv, BC, BDK, BDV, n_v, num_stages)
        return out, S_final

    @staticmethod
    def backward(ctx, dO, dS_final):
        W, qk_attn, q_dec, k_dec, s_dec, S_hist, u_eff_hist = ctx.saved_tensors
        B, H, NC, C, Dk, Dv, BC, BDK, BDV, n_v, num_stages = ctx.dims
        BH = B * H
        cdtype = W.dtype

        dO_c = dO.to(cdtype).contiguous()
        dS_f = dS_final.float().contiguous()
        dU = torch.empty((B, H, NC, C, Dv), device=W.device, dtype=cdtype)
        dS_hist = torch.empty((B, H, NC, Dk, Dv), device=W.device, dtype=cdtype)
        dsdec_part = torch.empty((n_v, BH * NC), device=W.device, dtype=torch.float32)
        need_init_grad = ctx.has_init and ctx.needs_input_grad[6]
        d_init = torch.empty((B, H, Dk, Dv), device=W.device, dtype=torch.float32) if need_init_grad else dsdec_part

        _gdn_chunk_rec_bwd_kernel[(BH, n_v)](
            dO_c, dS_f,
            W.contiguous(), qk_attn.contiguous(), q_dec.contiguous(), k_dec.contiguous(), s_dec.contiguous(), S_hist,
            dU, dS_hist, dsdec_part, d_init,
            BH=BH, NC=NC, C=C, DK=Dk, DV=Dv, BC=BC, BDK=BDK, BDV=BDV,
            HAS_INIT_GRAD=need_init_grad, num_warps=8, num_stages=num_stages,
        )

        N = BH * NC
        dO_flat = dO_c.view(N, C, Dv)
        dU_flat = dU.view(N, C, Dv)
        ueff_flat = u_eff_hist.view(N, C, Dv)
        S_T = S_hist.view(N, Dk, Dv).transpose(-1, -2)
        dS_T = dS_hist.view(N, Dk, Dv).transpose(-1, -2)

        dqk_attn = torch.matmul(dO_flat, ueff_flat.transpose(-1, -2)).view(B, H, NC, C, C)
        dq_w = torch.matmul(torch.cat([dO_flat, -dU_flat], dim=-2), S_T)
        dq_dec = dq_w[:, :C].view(B, H, NC, C, Dk)
        dW = dq_w[:, C:].view(B, H, NC, C, Dk)
        dk_dec = torch.matmul(ueff_flat, dS_T).view(B, H, NC, C, Dk)
        ds_dec = dsdec_part.sum(dim=0).view(B, H, NC).to(cdtype)
        d_init_out = d_init.to(ctx.init_dtype) if need_init_grad else None
        return dU, dW, dqk_attn, dq_dec, dk_dec, ds_dec, d_init_out


def gdn_chunk_wy_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Triton-accelerated differentiable chunkwise WY Gated DeltaNet.

    Exact same signature and mathematical semantics as `gdn_chunk_wy`, falling back
    cleanly to `gdn_chunk_wy` if inputs are not CUDA, C > 64, Dk > 128, T == 0, or dtype
    is not float16/bfloat16/float32.
    """
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    C = min(chunk_size, max(T, 1))
    if (
        not _HAS_TRITON
        or not q.is_cuda
        or T == 0
        or C > 64
        or Dk > 128
        or q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        from counterpoint.operators.local import gdn_chunk_wy
        return gdn_chunk_wy(q, k, v, g, beta, chunk_size=chunk_size, initial_state=initial_state)

    scale = Dk ** -0.5
    cdtype = q.dtype
    pad = (C - T % C) % C
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g = F.pad(g, (0, pad))
        beta = F.pad(beta, (0, pad))
    NC = q.shape[2] // C
    N = B * H * NC

    q_c = (q * scale).reshape(N, C, Dk)
    k_c = k.reshape(N, C, Dk)
    v_c = v.reshape(N, C, Dv)
    g_c = g.float().reshape(N, C)
    b_c = beta.float().reshape(N, C)

    kk = torch.matmul(k_c, k_c.transpose(-1, -2))
    qk = torch.matmul(q_c, k_c.transpose(-1, -2))

    L, qk_attn, k_dec_s, q_dec_s, w_s, s_dec = _ChunkPrepFn.apply(g_c, b_c, kk, qk)
    A_inv = triton_unit_tril_inv(L)

    rhs = torch.cat([b_c.unsqueeze(-1) * v_c.float(), w_s.unsqueeze(-1) * k_c.float()], dim=-1)
    sol = torch.matmul(A_inv, rhs).to(cdtype)
    U = sol[..., :Dv].view(B, H, NC, C, Dv)
    W = sol[..., Dv:].view(B, H, NC, C, Dk)

    k_dec = (k_c * k_dec_s.unsqueeze(-1)).view(B, H, NC, C, Dk)
    q_dec = (q_c * q_dec_s.unsqueeze(-1)).view(B, H, NC, C, Dk)

    out, S_final = _ChunkRecFn.apply(
        U, W, qk_attn.view(B, H, NC, C, C), q_dec, k_dec, s_dec.view(B, H, NC), initial_state
    )
    return out.reshape(B, H, NC * C, Dv)[:, :, :T], S_final


def gdn_decode_step_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused single-step (T=1) CUDA decode kernel for Gated DeltaNet.

    Fuses state decay (`S *= alpha`), prediction (`k @ S`), error (`beta * (v - pred)`),
    rank-1 state update (`S += k^T @ err`), and query read (`scale * q @ S`) in a single
    Triton kernel launch. Supports both `[B, H, 1, D]` and `[B, H, D]` layouts.
    """
    is_4d = q.ndim == 4
    if is_4d:
        if q.shape[2] != 1:
            raise ValueError(f"Expected T=1 for 4D decode inputs, got shape {tuple(q.shape)}")
        q3 = q.squeeze(2)
        k3 = k.squeeze(2)
        v3 = v.squeeze(2)
        a2 = alpha.squeeze(2)
        b2 = beta.squeeze(2)
    else:
        q3, k3, v3, a2, b2 = q, k, v, alpha, beta

    B, H, Dk = q3.shape
    Dv = v3.shape[-1]
    scale = float(Dk ** -0.5)

    if not _HAS_TRITON or not q.is_cuda or q3.stride(-1) != 1 or k3.stride(-1) != 1 or v3.stride(-1) != 1:
        S = (
            torch.zeros(B, H, Dk, Dv, device=q.device, dtype=torch.float32)
            if state is None
            else state.float()
        )
        S = S * a2.float().unsqueeze(-1).unsqueeze(-1)
        pred = torch.matmul(k3.float().unsqueeze(-2), S).squeeze(-2)
        err = b2.float().unsqueeze(-1) * (v3.float() - pred)
        S = S + k3.float().unsqueeze(-1) * err.unsqueeze(-2)
        out = (scale * torch.matmul(q3.float().unsqueeze(-2), S).squeeze(-2)).to(v.dtype)
        return (out.unsqueeze(2) if is_4d else out), S

    out = torch.empty((B, H, Dv), device=q.device, dtype=v.dtype)
    s_out = torch.empty((B, H, Dk, Dv), device=q.device, dtype=torch.float32)
    has_init = state is not None
    s_in = state if has_init else s_out
    sb = s_in.stride(0) if has_init else 0
    sh = s_in.stride(1) if has_init else 0
    sk = s_in.stride(2) if has_init else 0
    sv = s_in.stride(3) if has_init else 0

    BDK = max(16, triton.next_power_of_2(Dk))
    BDV = min(32, max(16, triton.next_power_of_2(Dv)))
    n_v = triton.cdiv(Dv, BDV)

    _gdn_decode_step_kernel[(B * H, n_v)](
        q3, k3, v3, a2, b2, s_in, s_out, out,
        q3.stride(0), q3.stride(1),
        k3.stride(0), k3.stride(1),
        v3.stride(0), v3.stride(1),
        a2.stride(0), a2.stride(1),
        b2.stride(0), b2.stride(1),
        sb, sh, sk, sv,
        out.stride(0), out.stride(1),
        H=H, DK=Dk, DV=Dv, BDK=BDK, BDV=BDV,
        HAS_INIT=has_init, scale=scale, num_warps=4,
    )
    return (out.unsqueeze(2) if is_4d else out), s_out
