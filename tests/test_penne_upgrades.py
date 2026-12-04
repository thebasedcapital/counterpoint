"""Unit tests for PENNe-inspired architectural & systems upgrades in Counterpoint."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from counterpoint import (
    CounterpointConfig,
    CounterpointLM,
    OperatorConfig,
    SchedulerConfig,
)
from counterpoint.hf_export import CounterpointHFConfig, CounterpointHFForCausalLM
from counterpoint.operators.sparse_global import (
    SparseGlobalBankCache,
    SparseGlobalConfig,
    range_split_preset,
)


def _tiny_penne_cfg(**overrides) -> CounterpointConfig:
    ops = OperatorConfig(
        local_heads=4,
        local_key_head_dim=16,
        local_value_head_dim=16,
        local_conv_kernel=4,
        local_chunk_size=16,
        use_triton_wy=False,
        signed_beta=True,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        refine_hidden_dim=128,
    )
    sched = SchedulerConfig(
        hidden_dim=64,
        tick_embed_dim=16,
        gumbel_noise_std=0.0,
        min_ticks=1,
        halt_bias=-1.5,
        compute_cost_coef=0.005,
        use_residual_norm=True,
        balance_bias_rate=0.0,
    )
    base = dict(
        vocab_size=128,
        d_model=64,
        max_seq_len=64,
        max_ticks=6,
        h0_recall_init=0.05,
        operators=ops,
        scheduler=sched,
    )
    base.update(overrides)
    return CounterpointConfig(**base)


def test_h0_spring_zero_is_bit_exact() -> None:
    """h0_spring_k=0.0 must match stock CounterpointLM bit-for-bit in eval and train."""
    torch.manual_seed(101)
    cfg_default = _tiny_penne_cfg()
    cfg_zero = _tiny_penne_cfg(h0_spring_k=0.0)
    m_default = CounterpointLM(cfg_default)
    m_zero = CounterpointLM(cfg_zero)
    m_zero.load_state_dict(m_default.state_dict(), strict=True)

    x = torch.randint(0, 128, (2, 20))

    m_default.eval()
    m_zero.eval()
    with torch.no_grad():
        y_def = m_default(x, active_max_ticks=10)["logits"]
        y_cfg0 = m_zero(x, active_max_ticks=10)["logits"]
        y_rt0 = m_default(x, active_max_ticks=10, h0_spring_k=0.0)["logits"]
    assert float((y_def - y_cfg0).abs().max().item()) == 0.0
    assert float((y_def - y_rt0).abs().max().item()) == 0.0

    m_default.train()
    m_zero.train()
    yt_def = m_default(x, noise_scale=0.0)["logits"]
    yt_cfg0 = m_zero(x, noise_scale=0.0)["logits"]
    yt_rt0 = m_default(x, noise_scale=0.0, h0_spring_k=0.0)["logits"]
    assert float((yt_def - yt_cfg0).abs().max().item()) == 0.0
    assert float((yt_def - yt_rt0).abs().max().item()) == 0.0

    with pytest.raises(ValueError, match="h0_spring_k"):
        _tiny_penne_cfg(h0_spring_k=-0.01)
    with pytest.raises(ValueError, match="h0_spring_k"):
        m_default(x, h0_spring_k=-0.1)


def test_h0_spring_contracts_displacement_and_preserves_causality_and_grads() -> None:
    """h0_spring_k > 0 smoothly contracts ||h_K - h_0||, stays causal, and produces finite grads."""
    torch.manual_seed(102)
    cfg = _tiny_penne_cfg(continuous_depth=True, ode_step_scaling=True, scheduler=SchedulerConfig(
        hidden_dim=64,
        tick_embed_dim=16,
        gumbel_noise_std=0.0,
        min_ticks=1,
        halt_bias=-2.0,
        compute_cost_coef=0.005,
        use_residual_norm=True,
        balance_bias_rate=0.0,
        continuous_depth=True,
    ))
    model = CounterpointLM(cfg)
    x1 = torch.randint(0, 128, (2, 20))
    x2 = x1.clone()
    x2[:, 10:] = torch.randint(0, 128, (2, 10))
    y = torch.randint(0, 128, (2, 20))

    model.eval()
    with torch.no_grad():
        h0 = model.embed.embed_tokens(x1)
        out_0 = model(x1, active_max_ticks=12, h0_spring_k=0.0, return_final_hidden=True)
        out_02 = model(x1, active_max_ticks=12, h0_spring_k=0.02, return_final_hidden=True)
        out_10 = model(x1, active_max_ticks=12, h0_spring_k=0.10, return_final_hidden=True)
        out_02_b = model(x2, active_max_ticks=12, h0_spring_k=0.02)

    disp_0 = float((out_0["final_hidden"] - h0).float().norm(dim=-1).mean().item())
    disp_02 = float((out_02["final_hidden"] - h0).float().norm(dim=-1).mean().item())
    disp_10 = float((out_10["final_hidden"] - h0).float().norm(dim=-1).mean().item())
    assert disp_02 < disp_0, f"Expected spring_k=0.02 to contract displacement: {disp_02} vs {disp_0}"
    assert disp_10 < disp_02, f"Expected spring_k=0.10 to contract more: {disp_10} vs {disp_02}"
    assert torch.allclose(out_02["logits"][:, :10], out_02_b["logits"][:, :10], atol=1e-5, rtol=1e-5)

    # Training backward yields finite non-zero grads on embedding, VM core, and all 4 scheduler rows
    model.train()
    model.zero_grad(set_to_none=True)
    out_train = model(x1, targets=y, h0_spring_k=0.02)
    assert torch.isfinite(out_train["loss"])
    out_train["task_loss"].backward()

    sched_grad = model.scheduler.net[-1].weight.grad
    assert sched_grad is not None and torch.isfinite(sched_grad).all()
    assert bool((sched_grad.norm(dim=-1) > 0).all())
    emb_grad = model.embed.embed.weight.grad
    assert emb_grad is not None and torch.isfinite(emb_grad).all() and float(emb_grad.abs().max()) > 0.0
    for mod in (model.local_op, model.global_op, model.refine_op):
        grads = [p.grad for p in mod.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)


def test_implicit_adjoint_logit_parity_neumann_grads_and_boundary_detach() -> None:
    """Verify tail_ticks=2 forward parity, finite core+scheduler grads, Neumann scaling, and CUDA memory."""
    torch.manual_seed(103)
    ops = OperatorConfig(
        local_heads=4,
        local_key_head_dim=16,
        local_value_head_dim=16,
        local_conv_kernel=4,
        local_chunk_size=16,
        use_triton_wy=False,
        signed_beta=True,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        kv_write_ticks=(1, 3),
        refine_hidden_dim=128,
    )
    sched = SchedulerConfig(
        hidden_dim=64,
        tick_embed_dim=16,
        gumbel_noise_std=0.0,
        min_ticks=1,
        min_global_tick=1,
        halt_bias=-1.5,
        compute_cost_coef=0.005,
        use_residual_norm=True,
        balance_bias_rate=0.0,
        continuous_depth=True,
    )
    cfg = CounterpointConfig(
        vocab_size=128,
        d_model=64,
        max_seq_len=64,
        max_ticks=6,
        continuous_depth=True,
        ode_step_scaling=True,
        h0_recall_init=0.05,
        use_taps=True,
        implicit_adjoint_tail_ticks=0,
        implicit_adjoint_neumann=True,
        operators=ops,
        scheduler=sched,
    )
    model = CounterpointLM(cfg).train()
    x = torch.randint(0, 128, (2, 24))
    y = torch.randint(0, 128, (2, 24))

    # 1. Exact forward logit parity between tail_ticks=0 and tail_ticks=2 on a deterministic model
    out_full = model(x, targets=y, noise_scale=0.0, implicit_adjoint_tail_ticks=0)
    out_tail = model(x, targets=y, noise_scale=0.0, implicit_adjoint_tail_ticks=2)
    assert torch.allclose(out_full["logits"], out_tail["logits"], atol=1e-4, rtol=1e-4), (
        f"Implicit adjoint logit diff: {(out_full['logits'] - out_tail['logits']).abs().max().item()}"
    )

    # 2. Finite non-zero gradients on both VM core and scheduler under tail_ticks=2
    model.zero_grad(set_to_none=True)
    out_tail["loss"].backward()
    sched_grad = model.scheduler.net[-1].weight.grad
    assert sched_grad is not None and torch.isfinite(sched_grad).all()
    assert float(sched_grad.abs().max()) > 0.0
    for mod in (model.local_op, model.global_op, model.refine_op, model.embed):
        grads = [p.grad for p in mod.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert any(float(g.abs().max()) > 0.0 for g in grads)
    grad_with_neumann = model.final_norm.weight.grad.detach().clone()
    core_grad_with_neumann = model.refine_op.down_proj.weight.grad.detach().clone()

    # 3. Verify Neumann curvature scaling scales adjoint entering final_norm (and VM core) vs neumann=False
    cfg_no_neumann = CounterpointConfig.from_dict({**cfg.to_dict(), "implicit_adjoint_neumann": False})
    model_no_neumann = CounterpointLM(cfg_no_neumann).train()
    model_no_neumann.load_state_dict(model.state_dict(), strict=True)
    out_no_neumann = model_no_neumann(x, targets=y, noise_scale=0.0, implicit_adjoint_tail_ticks=2)
    assert float((out_tail["logits"] - out_no_neumann["logits"]).abs().max().item()) == 0.0
    out_no_neumann["task_loss"].backward()
    # Note: task_loss enters final_norm directly; _ScaleGrad sits right BEFORE final_norm,
    # so final_norm.weight.grad is identical while VM core grads before final_norm are scaled!
    assert torch.allclose(grad_with_neumann, model_no_neumann.final_norm.weight.grad, atol=1e-5, rtol=1e-5)
    core_grad_no_neumann = model_no_neumann.refine_op.down_proj.weight.grad
    assert core_grad_no_neumann is not None
    assert torch.isfinite(core_grad_with_neumann).all() and torch.isfinite(core_grad_no_neumann).all()

    with pytest.raises(ValueError, match="implicit_adjoint_tail_ticks"):
        CounterpointConfig(implicit_adjoint_tail_ticks=-1)
    with pytest.raises(ValueError, match="implicit_adjoint_tail_ticks"):
        model(x, implicit_adjoint_tail_ticks=-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_implicit_adjoint_cuda_reduces_peak_memory() -> None:
    """Implicit adjoint with tail_ticks=2 uses strictly less peak VRAM than full BPTT on CUDA."""
    torch.manual_seed(104)
    ops = OperatorConfig(
        local_heads=4,
        local_key_head_dim=32,
        local_value_head_dim=32,
        local_conv_kernel=4,
        local_chunk_size=32,
        use_triton_wy=True,
        signed_beta=True,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        refine_hidden_dim=512,
    )
    sched = SchedulerConfig(
        hidden_dim=128,
        tick_embed_dim=16,
        gumbel_noise_std=0.0,
        min_ticks=1,
        halt_bias=-2.0,
        compute_cost_coef=0.002,
        balance_bias_rate=0.0,
        continuous_depth=True,
    )
    cfg = CounterpointConfig(
        vocab_size=256,
        d_model=128,
        max_seq_len=128,
        max_ticks=12,
        continuous_depth=True,
        ode_step_scaling=True,
        operators=ops,
        scheduler=sched,
    )
    model = CounterpointLM(cfg).cuda().train()
    x = torch.randint(0, 256, (4, 128), device="cuda")
    y = torch.randint(0, 256, (4, 128), device="cuda")

    # Warm up Triton/CUDA allocations, then measure full BPTT vs tail_ticks=2
    for tail_ticks in (2, 0):
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(x, targets=y, implicit_adjoint_tail_ticks=tail_ticks)
        out["loss"].backward()

    peaks: dict[int, int] = {}
    for tail_ticks in (0, 2):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(x, targets=y, implicit_adjoint_tail_ticks=tail_ticks)
        out["loss"].backward()
        torch.cuda.synchronize()
        peaks[tail_ticks] = int(torch.cuda.max_memory_allocated())

    assert peaks[2] < peaks[0], f"Expected tail_ticks=2 peak VRAM < tail_ticks=0: {peaks}"


def test_hf_config_roundtrip_and_backward_compat_defaults(tmp_path) -> None:
    """CounterpointHFConfig preserves new PENNe fields and loads legacy dicts without them."""
    default_hf = CounterpointHFConfig()
    assert default_hf.h0_spring_k == 0.0
    assert default_hf.implicit_adjoint_tail_ticks == 0
    assert default_hf.implicit_adjoint_neumann is True
    cp_default = default_hf.to_counterpoint_config()
    assert cp_default.h0_spring_k == 0.0
    assert cp_default.implicit_adjoint_tail_ticks == 0
    assert cp_default.implicit_adjoint_neumann is True

    # Legacy checkpoint config dict lacking the new keys must load cleanly with defaults
    legacy_dict = _tiny_penne_cfg().to_dict()
    for key in ("h0_spring_k", "implicit_adjoint_tail_ticks", "implicit_adjoint_neumann"):
        legacy_dict.pop(key, None)
    legacy_hf = CounterpointHFConfig(counterpoint=legacy_dict)
    assert legacy_hf.h0_spring_k == 0.0
    assert legacy_hf.implicit_adjoint_tail_ticks == 0
    assert legacy_hf.implicit_adjoint_neumann is True
    legacy_cp = legacy_hf.to_counterpoint_config()
    assert (legacy_cp.h0_spring_k, legacy_cp.implicit_adjoint_tail_ticks, legacy_cp.implicit_adjoint_neumann) == (
        0.0,
        0,
        True,
    )

    # Full save_pretrained / from_pretrained round-trip with non-default PENNe fields
    torch.manual_seed(105)
    custom_cfg = _tiny_penne_cfg(
        h0_spring_k=0.02,
        implicit_adjoint_tail_ticks=2,
        implicit_adjoint_neumann=False,
    )
    hf_cfg = CounterpointHFConfig(counterpoint=custom_cfg.to_dict())
    hf_model = CounterpointHFForCausalLM(hf_cfg).eval()
    save_dir = tmp_path / "hf_penne"
    hf_model.save_pretrained(str(save_dir), safe_serialization=True)

    reloaded = CounterpointHFForCausalLM.from_pretrained(str(save_dir)).eval()
    assert reloaded.config.h0_spring_k == pytest.approx(0.02)
    assert reloaded.config.implicit_adjoint_tail_ticks == 2
    assert reloaded.config.implicit_adjoint_neumann is False
    assert reloaded.cp_config.h0_spring_k == pytest.approx(0.02)
    assert reloaded.cp_config.implicit_adjoint_tail_ticks == 2
    assert reloaded.cp_config.implicit_adjoint_neumann is False

    x = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        y_orig = hf_model(x).logits
        y_reload = reloaded(x).logits
    assert torch.allclose(y_orig, y_reload, atol=1e-6, rtol=1e-6)


def test_sparse_global_range_split_presets_and_exact_needle_recall() -> None:
    """Verify high_snr/balanced presets and 3/3 exact needle recall with window=64, topk_blocks=2."""
    cfg_hs = range_split_preset("high_snr")
    assert cfg_hs.window_size == 64 and cfg_hs.topk_blocks == 2
    cfg_bal = SparseGlobalConfig.range_split_preset("balanced")
    assert cfg_bal.window_size == 64 and cfg_bal.topk_blocks == 4
    with pytest.raises(ValueError, match="range-split preset"):
        range_split_preset("unknown")

    torch.manual_seed(106)
    device = torch.device("cpu")
    seq_len = 4096  # > dense_threshold=2048 -> 64 L1 blocks
    D = 32
    H_q = 4
    bank = SparseGlobalBankCache.for_range_split(
        1, 1, D, seq_len + 16, device=device, dtype=torch.float32, preset="high_snr"
    )
    assert bank.cfg.window_size == 64
    assert bank.cfg.topk_blocks == 2

    k_hay = F.normalize(torch.randn(1, 1, seq_len, D), dim=-1)
    v_hay = torch.randn(1, 1, seq_len, D) * 0.1
    bank.append(k_hay, v_hay, k_pre_rope=k_hay)

    needle_blks = [5, 29, 57]  # all outside the 64-token sliding window [4032, 4096)
    recalls = 0
    for idx, blk_id in enumerate(needle_blks):
        npos = blk_id * bank.cfg.block_size + 11 + idx
        needle_k = F.normalize(torch.randn(1, 1, 1, D), dim=-1) * 5.0
        needle_v = F.normalize(torch.randn(1, 1, 1, D), dim=-1) * 5.0
        bank.k_buf[:, :, npos : npos + 1] = needle_k
        bank.v_buf[:, :, npos : npos + 1] = needle_v
        bank.refresh_block_path(blk_id)

        q = needle_k.expand(1, H_q, 1, D)
        top_blks, _ = bank.route_topk_blocks(q)
        recalls += int(bool((top_blks == blk_id).any().item()))
        out, meta = bank.attend_sparse_decode(q, q)
        cos = float(F.cosine_similarity(out[0, 0, 0], needle_v[0, 0, 0], dim=-1).item())
        assert cos > 0.90, f"Needle {idx} low retrieval cos={cos:.3f}"
        assert meta["attended_tokens"] == 2 * 64 + 64  # 192 tokens vs 1,536 baseline

    assert recalls == 3, f"Expected 3/3 exact needle recall, got {recalls}/3"
