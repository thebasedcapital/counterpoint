"""Unit tests for PackedInt4Linear (Vertical N-Packed Triton W4A16 GEMV) and quantize_counterpoint_int4."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from counterpoint.config import CounterpointConfig, OperatorConfig, SchedulerConfig
from counterpoint.model import CounterpointLM
from counterpoint.quant_int4 import PackedInt4Linear, quantize_counterpoint_int4, unpack_int4_symmetric


def test_packed_int4_linear_exact_dequant_and_forward() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    for K, N in [(128, 64), (256, 128)]:
        lin = nn.Linear(K, N, bias=True, device=device, dtype=dtype)
        qlin = PackedInt4Linear.from_linear(lin, group_size=64).to(device)
        x1 = torch.randn(1, K, device=device, dtype=dtype)
        x4 = torch.randn(2, 4, K, device=device, dtype=dtype)

        w_dq = unpack_int4_symmetric(qlin.qweight, qlin.scales, 64, dtype)
        ref1 = F.linear(x1, w_dq, qlin.bias.to(dtype))
        ref4 = F.linear(x4, w_dq, qlin.bias.to(dtype))

        out1 = qlin(x1)
        out4 = qlin(x4)
        assert out1.shape == ref1.shape
        assert out4.shape == ref4.shape
        assert torch.allclose(out1.float(), ref1.float(), atol=5e-2, rtol=2e-2)
        assert torch.allclose(out4.float(), ref4.float(), atol=1e-4, rtol=1e-4)


def test_quantize_counterpoint_int4_reduces_bytes_and_runs_cleanly() -> None:
    cfg = CounterpointConfig(
        vocab_size=128,
        d_model=128,
        max_seq_len=32,
        max_ticks=6,
        num_cores=2,
        continuous_depth=True,
        ode_step_scaling=True,
        operators=OperatorConfig(
            num_heads=4, num_kv_heads=1, head_dim=32, local_heads=4,
            local_key_head_dim=32, local_value_head_dim=32, refine_hidden_dim=256,
            kv_write_ticks=(1, 4),
        ),
        scheduler=SchedulerConfig(hidden_dim=64, min_ticks=2, min_global_tick=1),
    )
    model = CounterpointLM(cfg).eval()
    stats = quantize_counterpoint_int4(model, group_size=64)
    assert stats["layers_quantized"] > 0
    assert stats["compression_ratio"] > 3.0
    ids = torch.randint(0, 128, (1, 8))
    with torch.no_grad():
        out = model(ids, noise_scale=0.0, use_balance_bias=False, loopcd_omega=0.3)
    assert torch.isfinite(out["logits"]).all()
