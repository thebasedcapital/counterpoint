"""Unit tests for Counterpoint-135M-Max config, Muon+WSD optimizer, and HF PreTrainedModel wrapper."""
from __future__ import annotations

import math
from pathlib import Path

import torch
import yaml

from counterpoint.config import CounterpointConfig, OperatorConfig, SchedulerConfig
from counterpoint.hf_export import CounterpointHFConfig, CounterpointHFForCausalLM, export_counterpoint_hf
from counterpoint.model import CounterpointLM
from train.muon_pretrain import MuonAdamW, wsd_lr_scale, zeropower_via_newtonschulz5


def test_counterpoint_135m_max_config_params_and_kv() -> None:
    raw = yaml.safe_load(Path("configs/counterpoint_135m_max.yaml").read_text(encoding="utf-8"))
    cfg = CounterpointConfig.from_dict(raw["counterpoint"])
    assert cfg.continuous_depth is True
    assert cfg.ode_step_scaling is True
    assert cfg.decoupled_op_clocks is True
    assert cfg.random_depth_grid is True
    assert cfg.num_cores == 4 and cfg.max_ticks == 16

    with torch.device("meta"):
        m = CounterpointLM(cfg)
    n_params = sum(p.numel() for p in m.parameters())
    assert 130_000_000 <= n_params <= 140_000_000, f"Unexpected 135M param count: {n_params}"
    kv_bytes = len(cfg.operators.kv_write_ticks) * 2 * cfg.operators.num_kv_heads * cfg.operators.head_dim * 2
    assert kv_bytes == 1024


def test_newton_schulz_muon_and_wsd_schedule() -> None:
    torch.manual_seed(0)
    G = torch.randn(32, 64)
    Q = zeropower_via_newtonschulz5(G, steps=5)
    assert Q.shape == G.shape
    svals = torch.linalg.svdvals(Q.float())
    # Quintic 5-step Muon maps singular values cleanly into ~[0.5, 1.3] with low off-diagonal correlation
    assert float(svals.min().item()) > 0.45 and float(svals.max().item()) < 1.35
    gram = Q @ Q.T
    off_diag = (gram - torch.diag(gram.diag())).abs().mean().item()
    assert off_diag < 0.15

    # Verify WSD schedule endpoints
    assert math.isclose(wsd_lr_scale(1, 100, warmup_frac=0.05, decay_frac=0.20), 0.2, rel_tol=1e-5)
    assert math.isclose(wsd_lr_scale(50, 100, warmup_frac=0.05, decay_frac=0.20), 1.0, rel_tol=1e-5)
    assert math.isclose(wsd_lr_scale(100, 100, warmup_frac=0.05, decay_frac=0.20, min_ratio=0.02), 0.02, rel_tol=1e-5)

    # Verify MuonAdamW partitions operator 2D matrices cleanly & steps without NaN
    cfg = CounterpointConfig(
        vocab_size=128, d_model=64, max_seq_len=32, max_ticks=6, num_cores=2,
        continuous_depth=True, ode_step_scaling=True, decoupled_op_clocks=True,
        operators=OperatorConfig(
            local_heads=2, local_key_head_dim=32, local_value_head_dim=32,
            num_heads=2, num_kv_heads=1, head_dim=32, refine_hidden_dim=128,
            kv_write_ticks=(1, 4), use_triton_wy=False, signed_beta=True,
        ),
        scheduler=SchedulerConfig(hidden_dim=64, tick_embed_dim=16, min_ticks=1, min_global_tick=1, state_only_halt=True),
    )
    m = CounterpointLM(cfg).train()
    opt = MuonAdamW(m, muon_lr=0.02, adamw_lr=1e-3)
    assert opt.n_muon_params > 0 and opt.n_adam_params > 0
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    opt.zero_grad()
    loss = m(x, targets=y)["loss"]
    loss.backward()
    opt.step()
    assert all(torch.isfinite(p).all() for p in m.parameters())


def test_counterpoint_hf_export_roundtrip_and_cache_equiv(tmp_path: Path) -> None:
    torch.manual_seed(11)
    cfg = CounterpointConfig(
        vocab_size=128, d_model=64, max_seq_len=32, max_ticks=6, num_cores=2,
        continuous_depth=True, ode_step_scaling=True, decoupled_op_clocks=True,
        operators=OperatorConfig(
            local_heads=2, local_key_head_dim=32, local_value_head_dim=32,
            num_heads=2, num_kv_heads=1, head_dim=32, refine_hidden_dim=128,
            kv_write_ticks=(1, 4), use_triton_wy=False, signed_beta=True,
        ),
        scheduler=SchedulerConfig(hidden_dim=64, tick_embed_dim=16, min_ticks=1, min_global_tick=1, state_only_halt=True),
    )
    vm = CounterpointLM(cfg).eval()
    hf_dir = export_counterpoint_hf(vm, tmp_path / "cp_hf", save_dtype=torch.float32)
    loaded = CounterpointHFForCausalLM.from_pretrained(str(hf_dir)).eval()

    x = torch.randint(0, 128, (1, 12))
    with torch.no_grad():
        full_l = loaded(x, use_cache=False, compute_price=0.0).logits
        pre = loaded(x[:, :8], use_cache=True, compute_price=0.0)
        c = pre.past_key_values
        outs = [pre.logits]
        for pos in range(8, 12):
            st = loaded(x[:, pos : pos + 1], past_key_values=c, use_cache=True, compute_price=0.0)
            c = st.past_key_values
            outs.append(st.logits)
        assert torch.allclose(full_l, torch.cat(outs, dim=1), atol=1e-4, rtol=1e-4)

        # Also verify pure-bfloat16 weights inference + generate()
        loaded_bf16 = loaded.to(dtype=torch.bfloat16)
        seqs, stats = loaded_bf16.generate(
            x[:, :6], max_new_tokens=4, compute_price=0.0, repetition_penalty=1.15, return_routing_stats=True
        )
        assert seqs.shape == (1, 10)
        assert stats["kv_bytes_per_tok"] == 256.0
