"""Unit tests for Floodgates (arXiv:2611.33896) lossless parallel self-speculative decoding."""
from __future__ import annotations

import torch

from counterpoint.config import CounterpointConfig, OperatorConfig, SchedulerConfig
from counterpoint.floodgates import (
    FloodgatesConfig,
    FloodgatesDrafter,
    floodgates_train_loss,
    generate_floodgates,
)
from counterpoint.model import CounterpointLM


def _tiny_cp_model() -> CounterpointLM:
    cfg = CounterpointConfig(
        vocab_size=128,
        d_model=64,
        max_seq_len=64,
        max_ticks=8,
        num_cores=2,
        tie_embeddings=True,
        embed_rank=32,
        continuous_depth=True,
        ode_step_scaling=True,
        decoupled_op_clocks=True,
        random_depth_grid=False,
        operators=OperatorConfig(
            local_heads=2,
            local_key_head_dim=32,
            local_value_head_dim=32,
            local_conv_kernel=4,
            local_chunk_size=16,
            use_triton_wy=False,
            signed_beta=False,
            num_heads=2,
            num_kv_heads=1,
            head_dim=32,
            kv_write_ticks=(1, 5),
            refine_hidden_dim=128,
        ),
        scheduler=SchedulerConfig(
            hidden_dim=32,
            tick_embed_dim=16,
            min_ticks=2,
            min_global_tick=1,
            price_conditioned=True,
            continuous_depth=True,
            decoupled_op_clocks=True,
        ),
    )
    torch.manual_seed(11)
    return CounterpointLM(cfg)


def test_floodgates_greedy_is_bit_for_bit_lossless() -> None:
    model = _tiny_cp_model().eval()
    drafter = FloodgatesDrafter(model, FloodgatesConfig(draft_k=4, lora_rank=8, elastic_passes=0, window_size=4)).eval()

    prompt = torch.randint(1, 120, (1, 10))
    plain = model.generate(prompt, max_new_tokens=14, temperature=0.0, compute_price=0.0)
    fg_ids, fg_stats = generate_floodgates(
        model, drafter, prompt, max_new_tokens=14, temperature=0.0, compute_price=0.0
    )
    assert torch.equal(plain, fg_ids), f"Lossless greedy mismatch!\nplain={plain}\nfg={fg_ids}"
    assert fg_stats["tokens_generated"] == 14

    # Also verify with elastic passes E=2 and extended window W=6
    fg_e, fg_e_stats = generate_floodgates(
        model, drafter, prompt, max_new_tokens=14, temperature=0.0, compute_price=0.0, elastic_passes=2, window_size=6
    )
    assert torch.equal(plain, fg_e), "Elastic Floodgates greedy must remain 100% lossless!"
    assert fg_e_stats["tokens_generated"] == 14


def test_floodgates_training_freezes_base_and_improves_acceptance() -> None:
    model = _tiny_cp_model().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base_before = {k: v.clone() for k, v in model.state_dict().items()}

    drafter = FloodgatesDrafter(model, FloodgatesConfig(draft_k=4, lora_rank=16))
    opt = torch.optim.AdamW(drafter.parameters(), lr=3e-3)

    # Synthetic self-generated rollout from the frozen model
    prompt = torch.randint(1, 120, (1, 6))
    seq = model.generate(prompt, max_new_tokens=20, temperature=0.0, compute_price=0.0)

    losses = []
    for _ in range(25):
        opt.zero_grad()
        loss, _ = floodgates_train_loss(model, drafter, seq, prefix_len=10)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0], f"Floodgates loss should decrease: {losses[0]:.3f} -> {losses[-1]:.3f}"
    # Verify base model weights are 100% untouched
    for k, v in model.state_dict().items():
        assert torch.equal(base_before[k], v), f"Base parameter {k} mutated!"

    # Verify trained drafter achieves high acceptance rate on that prefix while remaining 100% lossless
    out_ids, stats = generate_floodgates(model, drafter, seq[:, :10], max_new_tokens=12, temperature=0.0)
    assert torch.equal(out_ids, seq[:, :22])
    assert stats["tokens_per_step"] > 2.0, f"Expected multi-token acceptance > 2.0 tok/step, got {stats}"


def test_loopcd_all_modes_finite_and_cache_invariant() -> None:
    model = _tiny_cp_model().eval()
    x = torch.randint(1, 120, (1, 10))
    with torch.no_grad():
        base = model(x, use_cache=True, noise_scale=0.0, use_balance_bias=False)
        for mode in ("hidden_postnorm", "hidden_prenorm", "hidden_rms", "logits_adaptive"):
            out = model(
                x, use_cache=True, noise_scale=0.0, use_balance_bias=False,
                loopcd_omega=0.35, loopcd_mode=mode,
            )
            assert torch.isfinite(out["logits"]).all(), f"Non-finite logits for {mode}"
            assert not torch.allclose(out["logits"], base["logits"]), f"{mode} had no effect"
            # Persistent KV banks and GDN states must stay 100% untouched by LoopCD readout!
            for b0, b1 in zip(base["cache"].global_banks, out["cache"].global_banks):
                if b0 is not None and b1 is not None:
                    assert torch.equal(b0.k_buf[:, :, : b0.length], b1.k_buf[:, :, : b1.length])
            for l0, l1 in zip(base["cache"].local_ticks, out["cache"].local_ticks):
                if l0 is not None and l1 is not None:
                    assert torch.equal(l0.state, l1.state)


def test_floodgates_v2_lossless_with_loopcd() -> None:
    model = _tiny_cp_model().eval()
    drafter = FloodgatesDrafter(model, FloodgatesConfig(draft_k=4, lora_rank=8)).eval()
    prompt = torch.randint(1, 120, (1, 7))
    # Reference step-by-step greedy with LoopCD-Hidden
    with torch.no_grad():
        out = model(prompt, use_cache=True, compute_price=0.0, noise_scale=0.0, use_balance_bias=False, loopcd_omega=0.35)
        cache = out["cache"]
        logits = out["logits"][:, -1, :]
        ref = [prompt]
        for _ in range(12):
            nxt = logits.argmax(dim=-1, keepdim=True)
            ref.append(nxt)
            if len(ref) - 1 >= 12:
                break
            st = model(nxt, cache=cache, use_cache=True, compute_price=0.0, noise_scale=0.0, use_balance_bias=False, loopcd_omega=0.35)
            cache = st["cache"]
            logits = st["logits"][:, -1, :]
        ref_ids = torch.cat(ref, dim=1)

    fg_ids, stats = generate_floodgates(
        model, drafter, prompt, max_new_tokens=12, temperature=0.0, loopcd_omega=0.35
    )
    assert torch.equal(fg_ids, ref_ids), f"LoopCD Floodgates v2 mismatch! {stats}"


def test_gdn_trajectory_rollback_exact() -> None:
    model = _tiny_cp_model().eval()
    x = torch.randint(1, 120, (1, 9))
    with torch.no_grad():
        pref = model(x[:, :4], use_cache=True, noise_scale=0.0, use_balance_bias=False)
        # Run 5 tokens with trajectory capture, then rollback to step_idx=2 (i.e. 3 tokens = x[:, :7])
        traj_out = model(
            x[:, 4:9], cache=pref["cache"], use_cache=True, noise_scale=0.0,
            use_balance_bias=False, record_local_traj=True,
        )
        # Ground-truth fresh run over x[:, :7]
        ref_out = model(x[:, :7], use_cache=True, noise_scale=0.0, use_balance_bias=False)
        conv_k = model.cfg.operators.local_conv_kernel
        for ti, (lt_traj, lt_ref) in enumerate(zip(traj_out["cache"].local_ticks, ref_out["cache"].local_ticks)):
            if lt_traj is None or lt_ref is None:
                continue
            rb = lt_traj.rollback_to(2, conv_k)
            assert torch.allclose(rb.state, lt_ref.state, atol=1e-5), f"GDN state mismatch at tick {ti}"
            assert torch.allclose(rb.conv_buf, lt_ref.conv_buf, atol=1e-5), f"Conv buf mismatch at tick {ti}"
