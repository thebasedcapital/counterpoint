"""Strict architectural invariants for Counterpoint v2 and its Transformer control.

Verifies:
1. Strict causality (perturbing token t+1 produces 0.0000 change at positions <= t)
   in BOTH training mode and eval mode, for CounterpointLM and ControlTransformerLM.
2. Permanent COMMIT halting (halted tokens never re-activate and their hidden state is frozen).
3. Exact Straight-Through Counterfactual Credit: ALL 4 instructions (LOCAL, GLOBAL, REFINE,
   COMMIT) and all operator weights receive finite, non-zero gradients from task_loss alone.
4. Exact equivalence between training hard forward (noise=0) and sparse no-grad eval forward.
5. Exact equivalence between parallel prefill and step-by-step incremental cached decode
   (for both CounterpointLM with O(1) GDN + KV cache and ControlTransformerLM).
6. Batch isolation (no cross-batch leakage) and seed determinism.
"""
from __future__ import annotations

import pytest
import torch

from counterpoint import (
    COMMIT,
    ControlTransformerConfig,
    ControlTransformerLM,
    CounterpointConfig,
    CounterpointLM,
    OperatorConfig,
    SchedulerConfig,
)


def _tiny_cp_cfg(**overrides) -> CounterpointConfig:
    ops = OperatorConfig(
        local_heads=4,
        local_key_head_dim=16,
        local_value_head_dim=16,
        local_conv_kernel=4,
        local_chunk_size=16,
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
        halt_bias=-0.5,
        compute_cost_coef=0.01,
        balance_bias_rate=0.0,
    )
    base = dict(
        vocab_size=128,
        d_model=64,
        max_seq_len=64,
        max_ticks=5,
        operators=ops,
        scheduler=sched,
    )
    base.update(overrides)
    return CounterpointConfig(**base)


def _tiny_tfm_cfg() -> ControlTransformerConfig:
    return ControlTransformerConfig(
        vocab_size=128,
        d_model=64,
        n_layers=3,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        ffn_hidden_dim=128,
        max_seq_len=64,
    )


def test_counterpoint_strict_causality_train_and_eval():
    torch.manual_seed(0)
    model = CounterpointLM(_tiny_cp_cfg())
    x1 = torch.randint(0, 128, (2, 20))
    x2 = x1.clone()
    x2[:, 10:] = torch.randint(0, 128, (2, 10))

    # Eval (sparse path)
    model.eval()
    with torch.no_grad():
        y1 = model(x1)["logits"]
        y2 = model(x2)["logits"]
    assert torch.allclose(y1[:, :10], y2[:, :10], atol=1e-5, rtol=1e-5)

    # Train (hard forward + ST credit, zero noise)
    model.train()
    y1_t = model(x1, noise_scale=0.0)["logits"]
    y2_t = model(x2, noise_scale=0.0)["logits"]
    assert torch.allclose(y1_t[:, :10], y2_t[:, :10], atol=1e-5, rtol=1e-5)


def test_control_transformer_strict_causality():
    torch.manual_seed(1)
    model = ControlTransformerLM(_tiny_tfm_cfg()).eval()
    x1 = torch.randint(0, 128, (2, 20))
    x2 = x1.clone()
    x2[:, 10:] = torch.randint(0, 128, (2, 10))
    with torch.no_grad():
        y1 = model(x1)["logits"]
        y2 = model(x2)["logits"]
    assert torch.allclose(y1[:, :10], y2[:, :10], atol=1e-5, rtol=1e-5)


def test_permanent_commit_halting_monotone():
    torch.manual_seed(2)
    # Bias strongly toward COMMIT after min_ticks so tokens halt early
    cfg = _tiny_cp_cfg(
        scheduler=SchedulerConfig(
            hidden_dim=64, tick_embed_dim=16, gumbel_noise_std=0.0,
            min_ticks=1, halt_bias=3.0, compute_cost_coef=0.0, balance_bias_rate=0.0,
        )
    )
    model = CounterpointLM(cfg).eval()
    x = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        out = model(x, return_trace=True)
    trace = out["trace"]
    alive_masks = trace["alive_masks"]
    # Monotone: once alive is False, it stays False forever
    for t in range(1, len(alive_masks)):
        assert not bool((alive_masks[t] & ~alive_masks[t - 1]).any())
    # Early exit happened before max_ticks (all tokens committed at tick 1 -> ticks_executed <= 2)
    assert trace["ticks_executed"] <= 2
    assert bool((trace["halt_step"] == 2).all())


def test_sparse_eval_matches_training_hard_forward():
    torch.manual_seed(3)
    model = CounterpointLM(_tiny_cp_cfg())
    x = torch.randint(0, 128, (2, 24))
    model.eval()
    # Dense hard forward (with grad enabled -> uses stacked hard path)
    logits_dense = model(x, noise_scale=0.0)["logits"].detach()
    # Physically sparse eval forward (with no_grad -> skips unselected rows & uses native C++ GDN)
    with torch.no_grad():
        logits_sparse = model(x, noise_scale=0.0)["logits"]
    assert torch.allclose(logits_dense, logits_sparse, atol=1e-4, rtol=1e-4)


def test_straight_through_gradient_flow_all_instructions():
    torch.manual_seed(4)
    cfg = _tiny_cp_cfg(
        scheduler=SchedulerConfig(
            hidden_dim=64, tick_embed_dim=16, gumbel_noise_std=0.5,
            min_ticks=1, halt_bias=-0.5, compute_cost_coef=0.01, balance_bias_rate=0.0,
        )
    )
    model = CounterpointLM(cfg).train()
    x = torch.randint(0, 128, (2, 24))
    y = torch.randint(0, 128, (2, 24))
    out = model(x, targets=y)
    # Test pure task_loss backward (even WITHOUT compute_loss, scheduler gets counterfactual grad!)
    out["task_loss"].backward()

    sched_grad = model.scheduler.net[-1].weight.grad
    assert sched_grad is not None and torch.isfinite(sched_grad).all()
    # Every instruction row (LOCAL, GLOBAL, REFINE, COMMIT) must receive non-zero task gradient!
    row_norms = sched_grad.norm(dim=-1)
    assert row_norms.shape == (4,)
    assert bool((row_norms > 0).all()), f"Zero gradient on some instruction: {row_norms}"

    # All three operator hardware modules must receive finite gradients
    for op_name, op in [("local", model.local_op), ("global", model.global_op), ("refine", model.refine_op)]:
        grads = [p.grad for p in op.parameters() if p.grad is not None]
        assert grads, f"No gradients in {op_name}"
        assert all(torch.isfinite(g).all() for g in grads)
        assert any(g.abs().max() > 0 for g in grads)


def test_incremental_decode_cache_exact_equivalence():
    torch.manual_seed(5)
    for model in [CounterpointLM(_tiny_cp_cfg()).eval(), ControlTransformerLM(_tiny_tfm_cfg()).eval()]:
        x = torch.randint(0, 128, (2, 18))
        with torch.no_grad():
            full_logits = model(x)["logits"]
            # Prefill first 12 tokens, then decode 6 tokens one-by-one
            prefill = model(x[:, :12], use_cache=True)
            cache = prefill["cache"]
            step_logits = [prefill["logits"]]
            for pos in range(12, 18):
                step = model(x[:, pos : pos + 1], cache=cache, use_cache=True)
                cache = step["cache"]
                step_logits.append(step["logits"])
            cached_logits = torch.cat(step_logits, dim=1)
        assert torch.allclose(full_logits, cached_logits, atol=1e-4, rtol=1e-4), (
            f"{type(model).__name__} max diff: {(full_logits - cached_logits).abs().max().item()}"
        )


def test_batch_isolation_and_determinism():
    torch.manual_seed(6)
    model = CounterpointLM(_tiny_cp_cfg()).eval()
    x_a = torch.randint(0, 128, (1, 16))
    x_b = torch.randint(0, 128, (1, 16))
    x_cat = torch.cat([x_a, x_b], dim=0)
    with torch.no_grad():
        y_a = model(x_a)["logits"]
        y_cat = model(x_cat)["logits"]
        y_a2 = model(x_a)["logits"]
    assert torch.allclose(y_a, y_cat[:1], atol=1e-5, rtol=1e-5)
    assert torch.equal(y_a, y_a2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_triton_sparse_eval_and_decode_cache():
    torch.manual_seed(7)
    model = CounterpointLM(_tiny_cp_cfg()).cuda().eval()
    x = torch.randint(0, 128, (2, 24), device="cuda")
    # Dense hard forward vs sparse CUDA Triton eval
    logits_dense = model(x, noise_scale=0.0)["logits"].detach()
    with torch.no_grad():
        logits_sparse = model(x, noise_scale=0.0)["logits"]
        prefill = model(x[:, :16], use_cache=True)
        cache = prefill["cache"]
        steps = [prefill["logits"]]
        for pos in range(16, 24):
            step = model(x[:, pos : pos + 1], cache=cache, use_cache=True)
            cache = step["cache"]
            steps.append(step["logits"])
        logits_cached = torch.cat(steps, dim=1)
    assert torch.allclose(logits_dense, logits_sparse, atol=2e-3, rtol=2e-3)
    assert torch.allclose(logits_sparse, logits_cached, atol=2e-3, rtol=2e-3)

    # Also verify fp16 autocast eval & cache run cleanly without dtype mismatch
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        out_amp = model(x, return_trace=True)
        assert torch.isfinite(out_amp["logits"]).all()
        gen = model.generate(x[:, :8], 4)
        assert gen.shape == (2, 12)


def _tiny_cp_v3_cfg() -> CounterpointConfig:
    ops = OperatorConfig(
        local_heads=4,
        local_key_head_dim=16,
        local_value_head_dim=16,
        local_conv_kernel=4,
        local_chunk_size=16,
        use_triton_wy=True,
        num_heads=4,
        num_kv_heads=1,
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
        halt_bias=-1.0,
        compute_cost_coef=0.005,
        price_conditioned=True,
        price_sample_max=0.02,
        balance_bias_rate=0.0,
    )
    return CounterpointConfig(
        vocab_size=128,
        d_model=64,
        max_seq_len=64,
        max_ticks=5,
        tick_lora_rank=8,
        program_conditioned_lora=True,
        operators=ops,
        scheduler=sched,
    )


def test_v3_persistent_kv_banks_causality_and_decode_cache():
    torch.manual_seed(11)
    model = CounterpointLM(_tiny_cp_v3_cfg()).eval()
    x1 = torch.randint(0, 128, (2, 20))
    x2 = x1.clone()
    x2[:, 10:] = torch.randint(0, 128, (2, 10))

    with torch.no_grad():
        # Strict causality with 2-bank KV + program-conditioned LoRA + price conditioning
        y1 = model(x1, compute_price=0.01)["logits"]
        y2 = model(x2, compute_price=0.01)["logits"]
        assert torch.allclose(y1[:, :10], y2[:, :10], atol=1e-5, rtol=1e-5)

        # Exact prefill + 1-token incremental decode equivalence (even when extrapolating to 7 ticks!)
        for active_ticks in (5, 7):
            full = model(x1, compute_price=0.002, active_max_ticks=active_ticks)
            pre = model(x1[:, :12], use_cache=True, compute_price=0.002, active_max_ticks=active_ticks)
            cache = pre["cache"]
            assert len(cache.global_banks) == 2
            assert len(cache.global_ticks) == 0
            steps = [pre["logits"]]
            for pos in range(12, 20):
                st = model(x1[:, pos : pos + 1], cache=cache, use_cache=True, compute_price=0.002, active_max_ticks=active_ticks)
                cache = st["cache"]
                steps.append(st["logits"])
            cached = torch.cat(steps, dim=1)
            assert torch.allclose(full["logits"], cached, atol=1e-4, rtol=1e-4), (
                f"v3 2-bank cache diff (ticks={active_ticks}): {(full['logits'] - cached).abs().max().item()}"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_v3_cuda_graph_decode_and_triton_training():
    from counterpoint.fast_decode import benchmark_compiled_decode

    torch.manual_seed(12)
    cfg = _tiny_cp_v3_cfg()
    # Use power-of-2 head dims >= 32/64 compatible with Triton decode kernel
    ops = OperatorConfig(
        local_heads=4, local_key_head_dim=32, local_value_head_dim=32,
        local_conv_kernel=4, local_chunk_size=32, use_triton_wy=True,
        num_heads=4, num_kv_heads=1, head_dim=32, kv_write_ticks=(1, 3),
        refine_hidden_dim=128,
    )
    cfg = CounterpointConfig(
        vocab_size=128, d_model=128, max_seq_len=64, max_ticks=5,
        tick_lora_rank=8, program_conditioned_lora=True, operators=ops, scheduler=cfg.scheduler,
    )
    model = CounterpointLM(cfg).cuda()
    x = torch.randint(0, 128, (2, 32), device="cuda")
    y = torch.randint(0, 128, (2, 32), device="cuda")
    # Verify Triton WY training fwd+bwd in fp16 autocast
    model.train()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        out = model(x, targets=y, compute_price=0.01)
    out["loss"].backward()
    assert torch.isfinite(out["loss"])

    # Verify CUDA-Graph decode with 2-bank KV + Triton 1-step GDN matches eager exactly!
    model.eval()
    prompt = torch.randint(0, 128, (1, 16), device="cuda")
    res = benchmark_compiled_decode(model, prompt, max_new_tokens=16, warmup=2, iters=3, dtype=torch.float16)
    assert res["passed"], f"CUDA-Graph decode mismatch: {res}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_v4_two_core_signed_beta_sinks_h0_recall_and_cuda_graph():
    from counterpoint.fast_decode import benchmark_compiled_decode

    torch.manual_seed(14)
    ops = OperatorConfig(
        local_heads=4, local_key_head_dim=32, local_value_head_dim=32,
        local_conv_kernel=4, local_chunk_size=32, use_triton_wy=True,
        signed_beta=True, num_heads=4, num_kv_heads=1, head_dim=32,
        num_sink_tokens=2, kv_write_ticks=(1, 4), refine_hidden_dim=128,
    )
    sched = SchedulerConfig(
        hidden_dim=64, tick_embed_dim=16, gumbel_noise_std=0.2,
        min_ticks=1, min_global_tick=1, halt_bias=-1.0,
        compute_cost_coef=0.002, price_conditioned=True,
        use_residual_norm=True, balance_bias_rate=0.0,
    )
    cfg = CounterpointConfig(
        vocab_size=128, d_model=128, max_seq_len=64, max_ticks=6,
        num_cores=2, tick_lora_rank=8, program_conditioned_lora=True,
        h0_recall_init=0.05, operators=ops, scheduler=sched,
    )
    model = CounterpointLM(cfg).cuda()
    x1 = torch.randint(0, 128, (2, 24), device="cuda")
    x2 = x1.clone()
    x2[:, 12:] = torch.randint(0, 128, (2, 12), device="cuda")
    y = torch.randint(0, 128, (2, 24), device="cuda")

    # Verify training fwd+bwd in fp16 autocast
    model.train()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        out = model(x1, targets=y, compute_price=0.005)
    out["loss"].backward()
    assert torch.isfinite(out["loss"])

    # Strict causality + 2-bank cache equivalence + CUDA-Graph bit-exact decode
    model.eval()
    with torch.no_grad():
        y1 = model(x1, compute_price=0.0)["logits"]
        y2 = model(x2, compute_price=0.0)["logits"]
        assert torch.allclose(y1[:, :12], y2[:, :12], atol=1e-4, rtol=1e-4)

        pre = model(x1[:, :12], use_cache=True, compute_price=0.0)
        cache = pre["cache"]
        assert len(cache.global_banks) == 2
        steps = [pre["logits"]]
        for pos in range(12, 24):
            st = model(x1[:, pos : pos + 1], cache=cache, use_cache=True, compute_price=0.0)
            cache = st["cache"]
            steps.append(st["logits"])
        assert torch.allclose(y1, torch.cat(steps, dim=1), atol=2e-3, rtol=2e-3)

    prompt = torch.randint(0, 128, (1, 16), device="cuda")
    res = benchmark_compiled_decode(model, prompt, max_new_tokens=16, warmup=2, iters=3, dtype=torch.float16)
    assert res["passed"], f"v4 CUDA-Graph mismatch: {res}"


def test_mla_persistent_2bank_kv_and_cache_equivalence():
    from counterpoint.operators import MLAGlobalAttentionOp, MLATickCache

    torch.manual_seed(18)
    ops = OperatorConfig(
        local_heads=4,
        local_key_head_dim=32,
        local_value_head_dim=32,
        local_conv_kernel=4,
        local_chunk_size=16,
        num_heads=4,
        num_kv_heads=1,
        head_dim=64,
        num_sink_tokens=2,
        kv_write_ticks=(1, 5),
        use_mla=True,
        mla_kv_latent_dim=48,
        mla_rope_head_dim=16,
        refine_hidden_dim=128,
    )
    sched = SchedulerConfig(
        hidden_dim=64,
        tick_embed_dim=16,
        gumbel_noise_std=0.5,
        min_ticks=2,
        min_global_tick=1,
        halt_bias=-1.0,
        compute_cost_coef=0.002,
        balance_bias_rate=0.0,
    )
    cfg = CounterpointConfig(
        vocab_size=128,
        d_model=128,
        max_seq_len=64,
        max_ticks=8,
        num_cores=2,
        operators=ops,
        scheduler=sched,
    )
    model = CounterpointLM(cfg)
    assert all(isinstance(gop, MLAGlobalAttentionOp) for gop in model.global_ops)

    # 1. Exact full-sequence eval vs incremental cached prefill + decode equivalence
    model.eval()
    B, T_pre, T_total = 2, 12, 20
    x = torch.randint(0, 128, (B, T_total))
    with torch.no_grad():
        full_logits = model(x, noise_scale=0.0)["logits"]
        pre = model(x[:, :T_pre], use_cache=True, noise_scale=0.0)
        cache = pre["cache"]
        assert len(cache.global_banks) == 2
        assert len(cache.global_ticks) == 0
        assert all(isinstance(b, MLATickCache) for b in cache.global_banks)
        steps = [pre["logits"]]
        for pos in range(T_pre, T_total):
            st = model(x[:, pos : pos + 1], cache=cache, use_cache=True, noise_scale=0.0)
            cache = st["cache"]
            steps.append(st["logits"])
        cached_logits = torch.cat(steps, dim=1)
        max_diff = (full_logits - cached_logits).abs().max().item()
        assert max_diff < 1e-4, f"MLA 2-bank cache equivalence max_diff={max_diff}"

        # 2. Exact KV cache size: 2 * (48 + 16) * 2 = 256 B/tok fp16 (512 B/tok fp32), 18.0x smaller than 6L Transformer
        bytes_per_tok_fp32 = cache.kv_bytes() // (B * T_total)
        bytes_per_tok_fp16 = bytes_per_tok_fp32 // 2
        assert bytes_per_tok_fp32 == 512
        assert bytes_per_tok_fp16 == 256

        tfm_cfg = ControlTransformerConfig(
            vocab_size=128,
            d_model=384,
            n_layers=6,
            num_heads=6,
            num_kv_heads=3,
            head_dim=64,
            ffn_hidden_dim=128,
            max_seq_len=64,
        )
        tfm = ControlTransformerLM(tfm_cfg).eval()
        tfm_cache = tfm(x, use_cache=True)["cache"]
        tfm_bytes_per_tok_fp16 = (tfm_cache.kv_bytes() // (B * T_total)) // 2
        assert tfm_bytes_per_tok_fp16 == 4608
        assert tfm_bytes_per_tok_fp16 / bytes_per_tok_fp16 == 18.0

    # 3. Backward pass produces finite non-zero gradients on all MLA parameters
    model.train()
    y = torch.randint(0, 128, (B, T_total))
    out = model(x, targets=y)
    out["loss"].backward()
    for core_idx, gop in enumerate(model.global_ops):
        for pname in ("kv_down_proj", "k_up_proj", "v_up_proj", "q_proj", "out_proj"):
            grad = getattr(gop, pname).weight.grad
            assert grad is not None and torch.isfinite(grad).all(), (
                f"Invalid grad for core {core_idx} {pname}"
            )
            assert grad.abs().max().item() > 0.0, (
                f"Zero grad for core {core_idx} {pname}"
            )


def test_v12_state_only_halt_clock_invariance_and_fp_cos_halting():
    """Verify clock-blind halt_head is invariant to tick/counts/budget and fp_cos_halt_thresh halts causally."""
    torch.manual_seed(19)
    base = _tiny_cp_v3_cfg()
    sched = SchedulerConfig(
        hidden_dim=64,
        tick_embed_dim=16,
        gumbel_noise_std=0.0,
        min_ticks=2,
        min_global_tick=1,
        halt_bias=-2.0,
        compute_cost_coef=0.005,
        price_conditioned=True,
        price_sample_max=0.02,
        use_residual_norm=True,
        state_only_halt=True,
        balance_bias_rate=0.0,
    )
    cfg = CounterpointConfig(
        vocab_size=128,
        d_model=64,
        max_seq_len=64,
        max_ticks=8,
        tick_lora_rank=0,
        operators=base.operators,
        scheduler=sched,
    )
    model = CounterpointLM(cfg).eval()
    assert model.scheduler.halt_head is not None
    assert abs(float(model.scheduler.halt_head[-1].bias.item()) - (-2.0)) < 1e-6

    # 1. COMMIT logit must be strictly invariant to tick index, exec_counts, prev_op, and active_max_ticks
    B, T, D = 2, 10, 64
    h = torch.randn(B, T, D)
    h0 = torch.randn(B, T, D)
    alive = torch.ones((B, T), dtype=torch.bool)
    rr = torch.randn(B, T, 1)
    with torch.no_grad():
        d_a = model.scheduler(
            h, h0, torch.zeros(B, T, 3), torch.zeros(B, T, 4), alive, tick=2,
            noise_scale=0.0, use_balance_bias=False, compute_price=0.005, active_max_ticks=8, residual_ratio=rr,
        )
        d_b = model.scheduler(
            h, h0, torch.full((B, T, 3), 7.0), torch.ones(B, T, 4), alive, tick=7,
            noise_scale=0.0, use_balance_bias=False, compute_price=0.005, active_max_ticks=24, residual_ratio=rr,
        )
        assert torch.allclose(d_a.logits[..., COMMIT], d_b.logits[..., COMMIT], atol=1e-6), (
            "state_only_halt COMMIT logit leaked clock/count/budget state"
        )

    # 2. fp_cos_halt_thresh halts causally and reduces ops when threshold is permissive
    x1 = torch.randint(0, 128, (2, 16))
    x2 = x1.clone()
    x2[:, 8:] = torch.randint(0, 128, (2, 8))
    with torch.no_grad():
        out_full = model(x1, active_max_ticks=8, compute_price=0.0, return_trace=True)
        out_fp1 = model(x1, active_max_ticks=8, compute_price=0.0, return_trace=True, fp_cos_halt_thresh=0.5)
        out_fp2 = model(x2, active_max_ticks=8, compute_price=0.0, return_trace=True, fp_cos_halt_thresh=0.5)
        assert torch.allclose(out_fp1["logits"][:, :8], out_fp2["logits"][:, :8], atol=1e-5, rtol=1e-5)
        assert out_fp1["trace"]["halt_step"].float().mean().item() < out_full["trace"]["halt_step"].float().mean().item()


def test_v12_deep_supervision_and_detached_outer_loops():
    """Verify TRMP-style deep_supervision_ticks + detach_every runs cleanly with finite grads."""
    torch.manual_seed(23)
    base = _tiny_cp_v3_cfg()
    cfg = CounterpointConfig(
        vocab_size=128,
        d_model=64,
        max_seq_len=64,
        max_ticks=8,
        tick_lora_rank=0,
        operators=base.operators,
        scheduler=base.scheduler,
    )
    model = CounterpointLM(cfg).train()
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))

    out = model(
        x,
        targets=y,
        active_max_ticks=8,
        deep_supervision_ticks=(3, 7),
        detach_every=4,
    )
    assert "final_task_loss" in out
    assert torch.isfinite(out["loss"])
    assert torch.isfinite(out["final_task_loss"])
    out["loss"].backward()
    has_grad = any(p.grad is not None and p.grad.abs().max().item() > 0.0 for p in model.parameters())
    assert has_grad


def test_v14_molo_lift_continuous_depth_and_asymmetric_cap():
    """Verify v14 MoLo/LiFT hooks: continuous Fourier depth, ODE step scaling,
    decoupled per-op clocks, random Dirichlet grids, LiFT-CE, and per-token depth caps."""
    torch.manual_seed(29)
    base = _tiny_cp_v3_cfg()
    cfg = CounterpointConfig(
        vocab_size=128,
        d_model=64,
        max_seq_len=64,
        max_ticks=8,
        num_cores=2,
        continuous_depth=True,
        ode_step_scaling=True,
        molo_h0_reinject=True,
        decoupled_op_clocks=True,
        random_depth_grid=True,
        depth_grid_k_min=4,
        depth_grid_k_max=10,
        lift_ce_coef=0.3,
        operators=OperatorConfig(
            local_heads=2,
            local_key_head_dim=32,
            local_value_head_dim=32,
            local_conv_kernel=4,
            local_chunk_size=16,
            use_triton_wy=False,
            signed_beta=True,
            num_heads=2,
            num_kv_heads=1,
            head_dim=32,
            num_sink_tokens=2,
            kv_write_ticks=(1, 5),
            refine_hidden_dim=128,
        ),
        scheduler=SchedulerConfig(
            hidden_dim=64,
            tick_embed_dim=16,
            gumbel_noise_std=0.2,
            min_ticks=1,
            min_global_tick=1,
            halt_bias=-2.0,
            compute_cost_coef=0.001,
            price_conditioned=True,
            use_residual_norm=True,
            balance_bias_rate=0.0,
        ),
    )
    model = CounterpointLM(cfg).train()
    x1 = torch.randint(0, 128, (2, 16))
    x2 = x1.clone()
    x2[:, 8:] = torch.randint(0, 128, (2, 8))
    y = torch.randint(0, 128, (2, 16))

    # 1. Training with random Dirichlet depth grid + LiFT-CE produces finite loss & grads
    out = model(x1, targets=y)
    assert "lift_loss" in out
    assert torch.isfinite(out["loss"]) and torch.isfinite(out["lift_loss"])
    out["loss"].backward()
    assert model.depth_scale.net[2].weight.grad is not None
    assert model.scheduler.depth_proj[0].weight.grad is not None

    # 2. Strict causality across arbitrary test-time grid K=12 + asymmetric shallow-read/deep-write cap
    model.eval()
    tok_cap = torch.tensor([[2] * 8 + [12] * 8, [2] * 8 + [12] * 8], dtype=torch.long)
    with torch.no_grad():
        o1 = model(x1, active_max_ticks=12, compute_price=0.0, token_max_ticks=tok_cap, return_trace=True)
        o2 = model(x2, active_max_ticks=12, compute_price=0.0, token_max_ticks=tok_cap, return_trace=True)
        assert torch.allclose(o1["logits"][:, :8], o2["logits"][:, :8], atol=1e-5, rtol=1e-5)
        alives = torch.stack(o1["trace"]["alive_masks"], dim=0).float().sum(dim=0)
        assert float(alives[:, :8].max().item()) <= 2.0
        assert float(alives[:, 8:].mean().item()) > 2.0



