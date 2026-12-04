"""LOCAL operator: Gated DeltaNet with unbroken causal context, fused projections, and native backends.

Backends (chosen from head-to-head benchmarks on this machine):
- CUDA inference/eval/decode: custom Triton fused recurrent kernel (0.79 ms prefill, 0.029 ms decode)
- CPU inference/eval/decode: native C++20 AVX-512 + OpenMP kernel (5.49 ms prefill, 0.063 ms decode)
- Training (autograd): exact TensorCore chunkwise WY representation (max diff < 1e-7 vs recurrence)
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from counterpoint.config import OperatorConfig
from counterpoint.nn import RMSNorm
from counterpoint.operators.gdn_triton import gdn_chunk_wy_triton, gdn_decode_step_triton

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _gdn_fused_recurrent_fwd_kernel(
        Q, K, V, A, BETA, S_IN, S_OUT, OUT,
        T: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
        HAS_INIT: tl.constexpr, scale,
    ):
        pid = tl.program_id(0)
        offs_k = tl.arange(0, DK)
        offs_v = tl.arange(0, DV)
        if HAS_INIT:
            S = tl.load(S_IN + pid * DK * DV + offs_k[:, None] * DV + offs_v[None, :]).to(tl.float32)
        else:
            S = tl.zeros((DK, DV), dtype=tl.float32)
        base_qk = pid * T * DK
        base_vo = pid * T * DV
        base_ab = pid * T
        for t in range(T):
            qt = tl.load(Q + base_qk + t * DK + offs_k).to(tl.float32)
            kt = tl.load(K + base_qk + t * DK + offs_k).to(tl.float32)
            vt = tl.load(V + base_vo + t * DV + offs_v).to(tl.float32)
            alpha = tl.load(A + base_ab + t).to(tl.float32)
            beta = tl.load(BETA + base_ab + t).to(tl.float32)
            S = S * alpha
            pred = tl.sum(S * kt[:, None], axis=0)
            err = beta * (vt - pred)
            S = S + kt[:, None] * err[None, :]
            ot = scale * tl.sum(S * qt[:, None], axis=0)
            tl.store(OUT + base_vo + t * DV + offs_v, ot)
        tl.store(S_OUT + pid * DK * DV + offs_k[:, None] * DV + offs_v[None, :], S)

    @triton.jit
    def _gdn_fused_recurrent_traj_fwd_kernel(
        Q, K, V, A, BETA, S_IN, S_TRAJ, OUT,
        T: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
        HAS_INIT: tl.constexpr, scale,
    ):
        pid = tl.program_id(0)
        offs_k = tl.arange(0, DK)
        offs_v = tl.arange(0, DV)
        if HAS_INIT:
            S = tl.load(S_IN + pid * DK * DV + offs_k[:, None] * DV + offs_v[None, :]).to(tl.float32)
        else:
            S = tl.zeros((DK, DV), dtype=tl.float32)
        base_qk = pid * T * DK
        base_vo = pid * T * DV
        base_ab = pid * T
        base_st = pid * T * DK * DV
        for t in range(T):
            qt = tl.load(Q + base_qk + t * DK + offs_k).to(tl.float32)
            kt = tl.load(K + base_qk + t * DK + offs_k).to(tl.float32)
            vt = tl.load(V + base_vo + t * DV + offs_v).to(tl.float32)
            alpha = tl.load(A + base_ab + t).to(tl.float32)
            beta = tl.load(BETA + base_ab + t).to(tl.float32)
            S = S * alpha
            pred = tl.sum(S * kt[:, None], axis=0)
            err = beta * (vt - pred)
            S = S + kt[:, None] * err[None, :]
            ot = scale * tl.sum(S * qt[:, None], axis=0)
            tl.store(OUT + base_vo + t * DV + offs_v, ot)
            tl.store(S_TRAJ + base_st + t * DK * DV + offs_k[:, None] * DV + offs_v[None, :], S)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

_CPP_LIB_PATH = Path(__file__).resolve().parents[2] / "native" / "libgdn_cpu.so"
_CPP_GDN_FN = None


def _get_cpp_gdn_fn():
    global _CPP_GDN_FN
    if _CPP_GDN_FN is None and _CPP_LIB_PATH.is_file():
        lib = ctypes.CDLL(str(_CPP_LIB_PATH))
        fn = lib.gdn_forward_f32
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_float,
        ]
        fn.restype = None
        _CPP_GDN_FN = fn
    return _CPP_GDN_FN


@dataclass
class LocalTickCache:
    """Constant-size O(1) incremental decode cache for one tick of LOCAL."""
    conv_buf: torch.Tensor  # [B, d_model, kernel_size - 1]
    state: torch.Tensor     # [B, H, Dk, Dv] float32
    state_traj: torch.Tensor | None = None  # [B, H, T, Dk, Dv] float32 (optional verify trajectory)
    conv_hist: torch.Tensor | None = None   # [B, d_model, K-1+T] (optional verify conv history)

    def rollback_to(self, step_idx: int, conv_kernel: int) -> "LocalTickCache":
        """O(1) zero-recompute rollback to the exact state after processing token `step_idx` (0-indexed)."""
        if self.state_traj is None:
            return LocalTickCache(conv_buf=self.conv_buf, state=self.state)
        pad_len = conv_kernel - 1
        new_state = self.state_traj[:, :, step_idx].contiguous()
        if pad_len > 0 and self.conv_hist is not None:
            new_conv = self.conv_hist[:, :, step_idx + 1 : step_idx + 1 + pad_len].contiguous()
        else:
            new_conv = self.conv_buf
        return LocalTickCache(conv_buf=new_conv, state=new_state)


def _gdn_infer_traj_fast(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run GDN recurrence emitting full per-step state trajectory [B, H, T, Dk, Dv] for zero-rollback verify."""
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    scale = Dk ** -0.5
    alpha = torch.exp(g.float()).contiguous()

    if q.is_cuda and _HAS_TRITON and (Dk & (Dk - 1) == 0) and (Dv & (Dv - 1) == 0):
        qc = q.contiguous()
        kc = k.contiguous()
        vc = v.contiguous()
        bc = beta.contiguous()
        out = torch.empty_like(vc)
        s_traj = torch.empty(B, H, T, Dk, Dv, device=q.device, dtype=torch.float32)
        s_in = initial_state.float().contiguous() if initial_state is not None else s_traj
        _gdn_fused_recurrent_traj_fwd_kernel[(B * H,)](
            qc, kc, vc, alpha, bc, s_in, s_traj, out,
            T=T, DK=Dk, DV=Dv, HAS_INIT=(initial_state is not None), scale=scale,
        )
        return out, s_traj

    S = (
        torch.zeros(B, H, Dk, Dv, device=q.device, dtype=torch.float32)
        if initial_state is None
        else initial_state.float().clone()
    )
    outs = []
    states = []
    for t in range(T):
        qt = q[:, :, t].float()
        kt = k[:, :, t].float()
        vt = v[:, :, t].float()
        at = alpha[:, :, t].unsqueeze(-1).unsqueeze(-1)
        bt = beta[:, :, t].float().unsqueeze(-1)
        S = S * at
        pred = torch.matmul(kt.unsqueeze(-2), S).squeeze(-2)
        err = bt * (vt - pred)
        S = S + kt.unsqueeze(-1) * err.unsqueeze(-2)
        outs.append((scale * torch.matmul(qt.unsqueeze(-2), S)).to(v.dtype))
        states.append(S.clone())
    return torch.cat(outs, dim=2), torch.stack(states, dim=2)


def gdn_chunk_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable chunkwise WY Gated DeltaNet.

    q, k: [B, H, T, Dk]; v: [B, H, T, Dv]; g: [B, H, T] (log decay <= 0); beta: [B, H, T].
    """
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    scale = Dk ** -0.5
    cdtype = q.dtype
    C = min(chunk_size, max(T, 1))
    pad = (C - T % C) % C
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g = F.pad(g, (0, pad))
        beta = F.pad(beta, (0, pad))
    NC = q.shape[2] // C
    q_c = (q * scale).reshape(B, H, NC, C, Dk)
    k_c = k.reshape(B, H, NC, C, Dk)
    v_c = v.reshape(B, H, NC, C, Dv)
    g_c = g.float().reshape(B, H, NC, C)
    b_c = beta.float().reshape(B, H, NC, C)

    g_cum = g_c.cumsum(dim=-1)
    diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
    idx = torch.arange(C, device=q.device)
    decay_strict = torch.where(idx.unsqueeze(1) > idx.unsqueeze(0), diff.clamp(-30.0, 0.0).exp(), torch.zeros_like(diff))
    decay_incl = torch.where(idx.unsqueeze(1) >= idx.unsqueeze(0), diff.clamp(-30.0, 0.0).exp(), torch.zeros_like(diff))

    kk = torch.matmul(k_c, k_c.transpose(-1, -2)).float()
    A = torch.eye(C, device=q.device, dtype=torch.float32) + b_c.unsqueeze(-1) * decay_strict * kk
    rhs = torch.cat(
        [b_c.unsqueeze(-1) * v_c.float(), (b_c * g_cum.exp()).unsqueeze(-1) * k_c.float()],
        dim=-1,
    )
    sol = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True).to(cdtype)
    U, W = sol[..., :Dv], sol[..., Dv:]

    qk_attn = (torch.matmul(q_c, k_c.transpose(-1, -2)).float() * decay_incl).to(cdtype)
    S = (
        torch.zeros(B, H, Dk, Dv, device=q.device, dtype=cdtype)
        if initial_state is None
        else initial_state.to(cdtype)
    )
    g_end = g_cum[..., -1:]
    k_dec = k_c * (g_end - g_cum).clamp(-30.0, 0.0).exp().to(cdtype).unsqueeze(-1)
    q_dec = q_c * g_cum.clamp(-30.0, 0.0).exp().to(cdtype).unsqueeze(-1)
    s_dec = g_end.squeeze(-1).clamp(-30.0, 0.0).exp().to(cdtype)

    outs = []
    for c in range(NC):
        u_eff = U[:, :, c] - torch.matmul(W[:, :, c], S)
        outs.append(torch.matmul(qk_attn[:, :, c], u_eff) + torch.matmul(q_dec[:, :, c], S))
        S = S * s_dec[:, :, c].unsqueeze(-1).unsqueeze(-1) + torch.matmul(
            k_dec[:, :, c].transpose(-1, -2), u_eff
        )
    return torch.cat(outs, dim=2)[:, :, :T], S.float()


def _gdn_infer_fast(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast no-grad inference path: Triton on CUDA, native C++ AVX-512 on CPU."""
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    scale = float(Dk ** -0.5)
    alpha = g.float().exp().contiguous()

    # For single-token decode (T=1) on CUDA, use fused Triton decode kernel (2.7x faster, CUDA-Graph safe)
    if T == 1 and q.is_cuda:
        if _HAS_TRITON and (Dk & (Dk - 1) == 0) and (Dv & (Dv - 1) == 0):
            return gdn_decode_step_triton(q, k, v, alpha, beta, initial_state)
        S = (
            torch.zeros(B, H, Dk, Dv, device=q.device, dtype=torch.float32)
            if initial_state is None
            else initial_state.float()
        )
        qt = q[:, :, 0].float()
        kt = k[:, :, 0].float()
        vt = v[:, :, 0].float()
        at = alpha[:, :, 0].unsqueeze(-1).unsqueeze(-1)
        bt = beta[:, :, 0].float().unsqueeze(-1)
        S = S * at
        pred = torch.matmul(kt.unsqueeze(-2), S).squeeze(-2)
        err = bt * (vt - pred)
        S = S + kt.unsqueeze(-1) * err.unsqueeze(-2)
        out = (scale * torch.matmul(qt.unsqueeze(-2), S)).to(v.dtype)  # [B, H, 1, Dv]
        return out, S

    # For longer prefill sequences (T >= 128) on CUDA, chunkwise Triton WY uses parallel TensorCores
    if T >= 128 and q.is_cuda and _HAS_TRITON and Dk <= 64 and q.dtype in (torch.float16, torch.float32):
        return gdn_chunk_wy_triton(q, k, v, g, beta, chunk_size=64, initial_state=initial_state)

    if q.is_cuda and _HAS_TRITON and (Dk & (Dk - 1) == 0) and (Dv & (Dv - 1) == 0):
        qc = q.contiguous()
        kc = k.contiguous()
        vc = v.contiguous()
        bc = beta.contiguous()
        out = torch.empty_like(vc)
        s_out = torch.empty(B, H, Dk, Dv, device=q.device, dtype=torch.float32)
        s_in = initial_state.float().contiguous() if initial_state is not None else s_out
        _gdn_fused_recurrent_fwd_kernel[(B * H,)](
            qc, kc, vc, alpha, bc, s_in, s_out, out,
            T=T, DK=Dk, DV=Dv, HAS_INIT=(initial_state is not None), scale=scale,
        )
        return out, s_out

    if not q.is_cuda and Dv <= 256:
        cpp_fn = _get_cpp_gdn_fn()
        if cpp_fn is not None:
            qf = q.float().contiguous()
            kf = k.float().contiguous()
            vf = v.float().contiguous()
            bf = beta.float().contiguous()
            state = (
                torch.zeros(B, H, Dk, Dv, dtype=torch.float32)
                if initial_state is None
                else initial_state.float().contiguous().clone()
            )
            out = torch.empty(B, H, T, Dv, dtype=torch.float32)
            cpp_fn(
                qf.data_ptr(), kf.data_ptr(), vf.data_ptr(),
                alpha.data_ptr(), bf.data_ptr(), state.data_ptr(), out.data_ptr(),
                B, H, T, Dk, Dv, scale,
            )
            return out.to(v.dtype), state

    return gdn_chunk_wy(q, k, v, g, beta, initial_state=initial_state)


class GatedDeltaNetOp(nn.Module):
    """Shared LOCAL recurrent hardware operator with fused projections and per-tick head gates."""

    def __init__(self, d_model: int, cfg: OperatorConfig, max_ticks: int):
        super().__init__()
        self.d_model = d_model
        self.num_heads = cfg.local_heads
        self.key_head_dim = cfg.local_key_head_dim
        self.value_head_dim = cfg.local_value_head_dim
        self.key_dim = self.num_heads * self.key_head_dim
        self.value_dim = self.num_heads * self.value_head_dim
        self.conv_kernel = cfg.local_conv_kernel
        self.chunk_size = cfg.local_chunk_size
        self.use_triton_wy = cfg.use_triton_wy
        self.signed_beta = cfg.signed_beta

        self.conv = nn.Conv1d(
            d_model, d_model, kernel_size=self.conv_kernel, groups=d_model, bias=True
        )
        # Fused Q/K/V/alpha/beta projection (1 GEMM instead of 5!)
        self.qkvab_proj = nn.Linear(
            d_model, 2 * self.key_dim + self.value_dim + 2 * self.num_heads, bias=True
        )
        self.output_gate = nn.Linear(d_model, self.value_dim, bias=False)
        self.out_proj = nn.Linear(self.value_dim, d_model, bias=False)
        self.q_norm = RMSNorm(self.key_head_dim, cfg.rms_eps)
        self.k_norm = RMSNorm(self.key_head_dim, cfg.rms_eps)
        self.out_norm = RMSNorm(self.value_head_dim, cfg.rms_eps)
        self.dropout = nn.Dropout(cfg.dropout)
        self.tick_head_scale = nn.Parameter(torch.ones(max_ticks, self.num_heads))
        self._alpha_bias = cfg.local_alpha_bias
        self._beta_bias = cfg.local_beta_bias
        self.reset_gate_biases()

    def reset_gate_biases(self) -> None:
        with torch.no_grad():
            self.qkvab_proj.bias.zero_()
            a_start = 2 * self.key_dim + self.value_dim
            self.qkvab_proj.bias[a_start : a_start + self.num_heads].fill_(self._alpha_bias)
            self.qkvab_proj.bias[a_start + self.num_heads :].fill_(self._beta_bias)

    def _causal_conv(
        self, x: torch.Tensor, conv_buf: torch.Tensor | None, *, return_padded: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xt = x.transpose(1, 2)  # [B, D, T]
        pad_len = self.conv_kernel - 1
        if pad_len == 0:
            out = self.conv(xt).transpose(1, 2)
            empty = xt[:, :, :0]
            return (out, empty, xt.detach()) if return_padded else (out, empty)
        if conv_buf is None:
            padded = F.pad(xt, (pad_len, 0))
        else:
            padded = torch.cat([conv_buf.to(xt.dtype), xt], dim=-1)
        new_buf = padded[:, :, -pad_len:].detach()
        out = self.conv(padded).transpose(1, 2)
        if return_padded:
            return out, new_buf, padded.detach()
        return out, new_buf

    def forward(
        self,
        x: torch.Tensor,
        *,
        tick: int,
        selected_mask: torch.Tensor | None = None,
        cache: LocalTickCache | None = None,
        use_cache: bool = False,
        check_empty: bool = False,
        record_traj: bool = False,
    ) -> tuple[torch.Tensor, LocalTickCache | None]:
        B, T, D = x.shape
        if check_empty and selected_mask is not None and not use_cache and not torch.is_grad_enabled():
            if not bool(selected_mask.any()):
                return torch.zeros_like(x), None

        conv_hist: torch.Tensor | None = None
        if record_traj and use_cache and not torch.is_grad_enabled():
            conv_out, new_conv_buf, conv_hist = self._causal_conv(
                x, cache.conv_buf if cache is not None else None, return_padded=True
            )
        else:
            conv_out, new_conv_buf = self._causal_conv(x, cache.conv_buf if cache is not None else None)
        u = F.silu(conv_out)

        proj = self.qkvab_proj(u)
        q_raw, k_raw, v_raw, a_raw, b_raw = torch.split(
            proj,
            [self.key_dim, self.key_dim, self.value_dim, self.num_heads, self.num_heads],
            dim=-1,
        )
        q = self.q_norm(q_raw.view(B, T, self.num_heads, self.key_head_dim))
        k = self.k_norm(k_raw.view(B, T, self.num_heads, self.key_head_dim))
        v = v_raw.view(B, T, self.num_heads, self.value_head_dim)
        q = q * torch.rsqrt(q.float().square().sum(dim=-1, keepdim=True) + 1e-6).to(q.dtype)
        k = k * torch.rsqrt(k.float().square().sum(dim=-1, keepdim=True) + 1e-6).to(k.dtype)

        g = -F.softplus(-a_raw.float())  # [B, T, H]
        beta = (1.85 * torch.sigmoid(b_raw)) if self.signed_beta else torch.sigmoid(b_raw)  # [B, T, H]

        q_h = q.transpose(1, 2)
        k_h = k.transpose(1, 2)
        v_h = v.transpose(1, 2)
        g_h = g.transpose(1, 2)
        b_h = beta.transpose(1, 2)

        init_state = cache.state if cache is not None else None
        state_traj: torch.Tensor | None = None
        if not torch.is_grad_enabled():
            if record_traj and use_cache:
                raw, state_traj = _gdn_infer_traj_fast(q_h, k_h, v_h, g_h, b_h, initial_state=init_state)
                new_state = state_traj[:, :, -1]
            else:
                raw, new_state = _gdn_infer_fast(q_h, k_h, v_h, g_h, b_h, initial_state=init_state)
        elif self.use_triton_wy and q_h.is_cuda:
            raw, new_state = gdn_chunk_wy_triton(
                q_h, k_h, v_h, g_h, b_h, chunk_size=self.chunk_size, initial_state=init_state
            )
        else:
            raw, new_state = gdn_chunk_wy(
                q_h, k_h, v_h, g_h, b_h, chunk_size=self.chunk_size, initial_state=init_state
            )

        new_cache = (
            LocalTickCache(conv_buf=new_conv_buf, state=new_state, state_traj=state_traj, conv_hist=conv_hist)
            if use_cache
            else None
        )

        raw = self.out_norm(raw.transpose(1, 2))
        tick_idx = min(tick, self.tick_head_scale.shape[0] - 1)
        head_scale = self.tick_head_scale[tick_idx].to(raw.dtype).view(1, 1, self.num_heads, 1)
        raw = (raw * head_scale).reshape(B, T, self.value_dim)

        if selected_mask is not None and not torch.is_grad_enabled():
            if T == 1:
                gate = F.silu(self.output_gate(x))
                delta = self.out_proj(raw * gate) * selected_mask.to(raw.dtype).unsqueeze(-1)
                return delta, new_cache
            sel_raw = raw[selected_mask]
            sel_gate = F.silu(self.output_gate(x[selected_mask]))
            sel_out = self.out_proj(sel_raw * sel_gate)
            delta = torch.zeros_like(x, dtype=sel_out.dtype)
            delta[selected_mask] = sel_out
            return delta, new_cache

        gate = F.silu(self.output_gate(x))
        delta = self.dropout(self.out_proj(raw * gate))
        return delta, new_cache
