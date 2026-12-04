"""Fused Triton W4A16 (4-bit symmetric groupwise weight x FP16/BF16 activation) GEMV + PackedInt4Linear.

Inspired by llm.asm's zero-waste quantized dot-product philosophy:
  - Uses **Vertical N-Packing** (`[N // 8, K]` int32, 8 output rows per 32-bit word along contiguous K!)
    so activation `x[k]` is loaded ONCE in a single contiguous vector load per tile (zero strided loads!)
    and weights stream 100% coalesced along K (~4.25 bits/weight = 3.76x smaller than BF16!).
  - Uses Split-K parallelism for wide-K projections (like `refine.down_proj: 10240 -> 768`) so all GPU
    SMs stay saturated!
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _w4a16_gemv_vpack_kernel(
        X_PTR,        # [K] fp16/bf16 activation vector
        QW_PTR,       # [N // 8, K] int32 (8 output rows packed per word, contiguous along K!)
        SC_PTR,       # [N, K // G] fp16 group scales
        BIAS_PTR,     # [N] optional bias
        Y_PTR,        # [N] output (float32 if SPLIT_K > 1 else output dtype)
        N,
        K: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        # Each program handles 1 packed group of 8 output rows (n_base .. n_base + 7) and 1 K-split!
        pid_nb = tl.program_id(0)
        pid_sk = tl.program_id(1)
        n_base = pid_nb * 8

        k_per_split: tl.constexpr = K // SPLIT_K
        k_begin = pid_sk * k_per_split
        k_end = k_begin + k_per_split
        n_groups: tl.constexpr = K // GROUP_SIZE

        offs_k = tl.arange(0, BLOCK_K)

        # Accumulate 8 rows in 8 scalar fp32 registers!
        acc0 = tl.zeros((), dtype=tl.float32)
        acc1 = tl.zeros((), dtype=tl.float32)
        acc2 = tl.zeros((), dtype=tl.float32)
        acc3 = tl.zeros((), dtype=tl.float32)
        acc4 = tl.zeros((), dtype=tl.float32)
        acc5 = tl.zeros((), dtype=tl.float32)
        acc6 = tl.zeros((), dtype=tl.float32)
        acc7 = tl.zeros((), dtype=tl.float32)

        for k_start in range(k_begin, k_end, BLOCK_K):
            k_idx = k_start + offs_k
            mask_k = k_idx < k_end
            # ONE single contiguous vector load of X and ONE contiguous load of packed weights!
            x = tl.load(X_PTR + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            packed = tl.load(QW_PTR + pid_nb * K + k_idx, mask=mask_k, other=0x77777777)
            g_idx = k_idx // GROUP_SIZE

            s0 = tl.load(SC_PTR + (n_base + 0) * n_groups + g_idx, mask=mask_k, other=0.0).to(tl.float32)
            s1 = tl.load(SC_PTR + (n_base + 1) * n_groups + g_idx, mask=mask_k, other=0.0).to(tl.float32)
            s2 = tl.load(SC_PTR + (n_base + 2) * n_groups + g_idx, mask=mask_k, other=0.0).to(tl.float32)
            s3 = tl.load(SC_PTR + (n_base + 3) * n_groups + g_idx, mask=mask_k, other=0.0).to(tl.float32)
            s4 = tl.load(SC_PTR + (n_base + 4) * n_groups + g_idx, mask=mask_k, other=0.0).to(tl.float32)
            s5 = tl.load(SC_PTR + (n_base + 5) * n_groups + g_idx, mask=mask_k, other=0.0).to(tl.float32)
            s6 = tl.load(SC_PTR + (n_base + 6) * n_groups + g_idx, mask=mask_k, other=0.0).to(tl.float32)
            s7 = tl.load(SC_PTR + (n_base + 7) * n_groups + g_idx, mask=mask_k, other=0.0).to(tl.float32)

            acc0 += tl.sum((((packed >> 0) & 0x0F) - 7).to(tl.float32) * s0 * x, axis=0)
            acc1 += tl.sum((((packed >> 4) & 0x0F) - 7).to(tl.float32) * s1 * x, axis=0)
            acc2 += tl.sum((((packed >> 8) & 0x0F) - 7).to(tl.float32) * s2 * x, axis=0)
            acc3 += tl.sum((((packed >> 12) & 0x0F) - 7).to(tl.float32) * s3 * x, axis=0)
            acc4 += tl.sum((((packed >> 16) & 0x0F) - 7).to(tl.float32) * s4 * x, axis=0)
            acc5 += tl.sum((((packed >> 20) & 0x0F) - 7).to(tl.float32) * s5 * x, axis=0)
            acc6 += tl.sum((((packed >> 24) & 0x0F) - 7).to(tl.float32) * s6 * x, axis=0)
            acc7 += tl.sum((((packed >> 28) & 0x0F) - 7).to(tl.float32) * s7 * x, axis=0)

        if SPLIT_K == 1:
            if HAS_BIAS:
                acc0 += tl.load(BIAS_PTR + n_base + 0).to(tl.float32)
                acc1 += tl.load(BIAS_PTR + n_base + 1).to(tl.float32)
                acc2 += tl.load(BIAS_PTR + n_base + 2).to(tl.float32)
                acc3 += tl.load(BIAS_PTR + n_base + 3).to(tl.float32)
                acc4 += tl.load(BIAS_PTR + n_base + 4).to(tl.float32)
                acc5 += tl.load(BIAS_PTR + n_base + 5).to(tl.float32)
                acc6 += tl.load(BIAS_PTR + n_base + 6).to(tl.float32)
                acc7 += tl.load(BIAS_PTR + n_base + 7).to(tl.float32)
            tl.store(Y_PTR + n_base + 0, acc0)
            tl.store(Y_PTR + n_base + 1, acc1)
            tl.store(Y_PTR + n_base + 2, acc2)
            tl.store(Y_PTR + n_base + 3, acc3)
            tl.store(Y_PTR + n_base + 4, acc4)
            tl.store(Y_PTR + n_base + 5, acc5)
            tl.store(Y_PTR + n_base + 6, acc6)
            tl.store(Y_PTR + n_base + 7, acc7)
        else:
            # Write partial split into [SPLIT_K, N] workspace (zero atomics!)
            base_out = pid_sk * N + n_base
            tl.store(Y_PTR + base_out + 0, acc0)
            tl.store(Y_PTR + base_out + 1, acc1)
            tl.store(Y_PTR + base_out + 2, acc2)
            tl.store(Y_PTR + base_out + 3, acc3)
            tl.store(Y_PTR + base_out + 4, acc4)
            tl.store(Y_PTR + base_out + 5, acc5)
            tl.store(Y_PTR + base_out + 6, acc6)
            tl.store(Y_PTR + base_out + 7, acc7)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def pack_int4_symmetric(weight: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Vertically pack `[N, K]` weight into `[N // 8, K]` int32 (8 rows/word) + `[N, K // G]` fp16 scales."""
    N, K = weight.shape
    if N % 8 != 0 or K % group_size != 0:
        raise ValueError(f"Expected N={N} % 8 == 0 and K={K} % group_size={group_size} == 0")
    n_groups = K // group_size
    wf = weight.detach().float().view(N, n_groups, group_size)
    max_abs = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scales = (max_abs / 7.0).squeeze(-1)  # [N, n_groups]
    q = torch.round(wf / scales.unsqueeze(-1)).clamp(-7.0, 7.0).to(torch.int32) + 7  # [0..14]
    q = q.view(N // 8, 8, K)
    packed = torch.zeros((N // 8, K), device=weight.device, dtype=torch.int32)
    for nib in range(8):
        packed |= (q[:, nib, :] & 0x0F) << (nib * 4)
    return packed.contiguous(), scales.to(torch.float16).contiguous()


def unpack_int4_symmetric(qweight: torch.Tensor, scales: torch.Tensor, group_size: int, dtype: torch.dtype) -> torch.Tensor:
    """Dequantize vertically packed `[N // 8, K]` int32 weights + `[N, K // G]` scales back to `[N, K]`."""
    n_blk, K = qweight.shape
    N = n_blk * 8
    rows = [(((qweight >> (nib * 4)) & 0x0F) - 7) for nib in range(8)]
    w = torch.stack(rows, dim=1).view(N, K // group_size, group_size).float()
    return (w * scales.float().unsqueeze(-1)).view(N, K).to(dtype)


class PackedInt4Linear(nn.Module):
    """Drop-in nn.Linear replacement with vertically packed Triton W4A16 + Split-K GEMV for T=1 CUDA-Graph decode."""

    def __init__(
        self,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        in_features: int,
        out_features: int,
        group_size: int = 64,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None
        # Choose Split-K for wide-K matrices so all SMs stay saturated!
        if self.in_features >= 4096 and (self.in_features % 4 == 0) and ((self.in_features // 4) % 256 == 0):
            self.split_k = 4
            self.block_k = 256
        elif self.in_features >= 512 and (self.in_features % 256 == 0):
            self.split_k = 1
            self.block_k = 256
        else:
            self.split_k = 1
            self.block_k = 64

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 64) -> "PackedInt4Linear":
        qw, sc = pack_int4_symmetric(linear.weight, group_size=group_size)
        return cls(
            qw,
            sc,
            linear.bias,
            in_features=linear.in_features,
            out_features=linear.out_features,
            group_size=group_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        M = x2d.shape[0]
        if M == 1 and x.is_cuda and _HAS_TRITON:
            xc = x2d.contiguous()
            grid = (self.out_features // 8, self.split_k)
            if self.split_k == 1:
                y = torch.empty((1, self.out_features), device=x.device, dtype=x.dtype)
                _w4a16_gemv_vpack_kernel[grid](
                    xc,
                    self.qweight,
                    self.scales,
                    self.bias if self.bias is not None else xc,
                    y,
                    N=self.out_features,
                    K=self.in_features,
                    GROUP_SIZE=self.group_size,
                    BLOCK_K=self.block_k,
                    SPLIT_K=1,
                    HAS_BIAS=(self.bias is not None),
                    num_warps=4,
                )
                return y.view(*orig_shape, self.out_features)
            else:
                partials = torch.empty((self.split_k, self.out_features), device=x.device, dtype=torch.float32)
                _w4a16_gemv_vpack_kernel[grid](
                    xc,
                    self.qweight,
                    self.scales,
                    xc,
                    partials,
                    N=self.out_features,
                    K=self.in_features,
                    GROUP_SIZE=self.group_size,
                    BLOCK_K=self.block_k,
                    SPLIT_K=self.split_k,
                    HAS_BIAS=False,
                    num_warps=4,
                )
                y = partials.sum(dim=0, keepdim=True)
                if self.bias is not None:
                    y = y + self.bias.float()
                return y.to(x.dtype).view(*orig_shape, self.out_features)

        w = unpack_int4_symmetric(self.qweight, self.scales, self.group_size, x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def quantize_counterpoint_int4(
    model: nn.Module,
    *,
    group_size: int = 64,
    skip_substrings: tuple[str, ...] = ("embed", "lm_head", "factor", "qkvg_proj"),
) -> dict[str, int]:
    """Replace eligible VM nn.Linear layers in-place with PackedInt4Linear."""
    replaced = 0
    bytes_before = 0
    bytes_after = 0

    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if any(s in name for s in skip_substrings):
            continue
        if mod.out_features % 8 != 0 or mod.in_features % group_size != 0 or mod.in_features < group_size:
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        b_old = mod.weight.numel() * mod.weight.element_size()
        q_mod = PackedInt4Linear.from_linear(mod, group_size=group_size)
        b_new = q_mod.qweight.numel() * q_mod.qweight.element_size() + q_mod.scales.numel() * q_mod.scales.element_size()
        setattr(parent, attr, q_mod)
        replaced += 1
        bytes_before += b_old
        bytes_after += b_new

    return {
        "layers_quantized": replaced,
        "mb_before": round(bytes_before / (1024 ** 2), 2),
        "mb_after": round(bytes_after / (1024 ** 2), 2),
        "compression_ratio": round(bytes_before / max(bytes_after, 1), 2),
    }
