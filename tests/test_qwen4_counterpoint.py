"""Verification test suite for Counterpoint-Qwen4 config, modeling, and folding."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hf_upcycle.configuration_counterpoint_qwen4 import CounterpointQwen4Config
from hf_upcycle.modeling_counterpoint_qwen4 import (
    COMMIT,
    GLOBAL,
    LOCAL,
    REFINE,
    CounterpointQwen4ForCausalLM,
    GlobalCache,
    LocalCache,
    PerTickLoRA,
    seed_rhythm_schedule,
)

REAL_QWEN4_DIR = Path("/home/dell/scratch/qwen4_35b")
REAL_QWEN4_CONFIG = REAL_QWEN4_DIR / "config.json"
REAL_QWEN4_INDEX = REAL_QWEN4_DIR / "index.json"


def _mini_qwen4_config(**overrides: Any) -> CounterpointQwen4Config:
    params: dict[str, Any] = dict(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=8,
        hc_count=4,
        hc_lowrank=16,
        head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        partial_rotary_factor=0.25,
        rope_theta=10000.0,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=6,
        indexer_compress_ratio=2,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        full_attention_interval=4,
        num_cores=2,
        max_ticks=8,
        lora_rank=4,
        lora_alpha=8.0,
        use_per_tick_lora=True,
        local_chunk_size=4,
        min_ticks=2,
        halt_bias=-2.0,
        gumbel_noise_std=0.25,
        balance_bias_rate=0.03,
        use_cache=False,
        bos_token_id=1,
        eos_token_id=2,
    )
    params.update(overrides)
    return CounterpointQwen4Config(**params)


def _assert_finite_nonzero_grad(param: torch.Tensor, name: str) -> None:
    assert param.grad is not None, f"Missing gradient for {name}"
    assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
    assert float(param.grad.abs().max().item()) > 0.0, f"Zero gradient for {name}"


def test_config_from_real_qwen4_json(tmp_path: Path) -> None:
    if not REAL_QWEN4_CONFIG.is_file():
        pytest.skip(f"Missing real Qwen4 config at {REAL_QWEN4_CONFIG}")

    cfg = CounterpointQwen4Config.from_qwen4_config(REAL_QWEN4_CONFIG)

    assert cfg.model_type == "counterpoint_qwen4"
    assert cfg.vocab_size == 248320
    assert cfg.hidden_size == 2048
    assert cfg.num_hidden_layers == 40
    assert cfg.hc_count == 4
    assert cfg.hc_lowrank == 256
    assert cfg.head_dim == 256
    assert cfg.num_attention_heads == 16
    assert cfg.num_key_value_heads == 2
    assert cfg.partial_rotary_factor == 0.25
    assert cfg.indexer_n_heads == 4
    assert cfg.indexer_kv_heads == 1
    assert cfg.indexer_head_dim == 128
    assert cfg.indexer_budget == 2048
    assert cfg.indexer_compress_ratio == 4
    assert cfg.linear_num_key_heads == 16
    assert cfg.linear_num_value_heads == 32
    assert cfg.linear_key_head_dim == 128
    assert cfg.linear_value_head_dim == 128
    assert cfg.linear_conv_kernel_dim == 4
    assert cfg.num_experts == 256
    assert cfg.num_experts_per_tok == 8
    assert cfg.moe_intermediate_size == 512
    assert cfg.shared_expert_intermediate_size == 512
    assert cfg.num_cores == 4

    out_dir = tmp_path / "cfg_roundtrip"
    cfg.save_pretrained(out_dir)
    reloaded = CounterpointQwen4Config.from_pretrained(out_dir)

    assert reloaded.to_dict()["model_type"] == "counterpoint_qwen4"
    for field in (
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "hc_count",
        "hc_lowrank",
        "head_dim",
        "num_attention_heads",
        "num_key_value_heads",
        "partial_rotary_factor",
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
        "num_experts",
        "num_experts_per_tok",
        "num_cores",
        "max_ticks",
        "kv_write_ticks",
    ):
        assert getattr(reloaded, field) == getattr(cfg, field), f"Mismatch on {field}"


def test_strict_causality() -> None:
    torch.manual_seed(11)
    cfg = _mini_qwen4_config()
    model = CounterpointQwen4ForCausalLM(cfg)
    # Seed native 3x(L,R)+1x(G,R) schedule so eval exercises GatedDeltaNet, QSAIndexer (T > budget), and MoE
    seed_rhythm_schedule(model.scheduler, strength=8.0, halt_bias=-4.0)

    T = 10  # > indexer_budget=6
    x = torch.randint(0, cfg.vocab_size, (2, T))
    x_pert = x.clone()
    x_pert[:, 6] = (x[:, 6] + 17) % cfg.vocab_size

    # 1) Eval mode (sparse dispatch)
    model.eval()
    with torch.no_grad():
        out1 = model(x, use_cache=False, return_trace=True)
        out2 = model(x_pert, use_cache=False, return_trace=True)

    # Confirm all 3 ops actually ran (including QSAIndexer inside GLOBAL)
    exec_sum = out1.trace["exec_counts"].sum(dim=(0, 1))
    assert float(exec_sum[LOCAL].item()) > 0
    assert float(exec_sum[GLOBAL].item()) > 0
    assert float(exec_sum[REFINE].item()) > 0

    eval_prefix_diff = float((out1.logits[:, :6, :] - out2.logits[:, :6, :]).abs().max().item())
    eval_suffix_diff = float((out1.logits[:, 6:, :] - out2.logits[:, 6:, :]).abs().max().item())
    assert eval_prefix_diff < 1e-5, f"Eval causality leaked to prefix: {eval_prefix_diff}"
    assert eval_suffix_diff > 1e-4, f"Perturbation at t=6 had no effect in eval: {eval_suffix_diff}"

    # 2) Train mode (straight-through dispatch)
    model.train()
    out1_tr = model(x, use_cache=False, noise_scale=0.0, use_balance_bias=False, return_trace=True)
    out2_tr = model(x_pert, use_cache=False, noise_scale=0.0, use_balance_bias=False, return_trace=True)

    train_prefix_diff = float((out1_tr.logits[:, :6, :] - out2_tr.logits[:, :6, :]).abs().max().item())
    train_suffix_diff = float((out1_tr.logits[:, 6:, :] - out2_tr.logits[:, 6:, :]).abs().max().item())
    assert train_prefix_diff < 1e-5, f"Train causality leaked to prefix: {train_prefix_diff}"
    assert train_suffix_diff > 1e-4, f"Perturbation at t=6 had no effect in train: {train_suffix_diff}"


def test_commit_halting_and_price_dial() -> None:
    torch.manual_seed(22)
    cfg = _mini_qwen4_config(min_ticks=2, halt_bias=-2.0)
    model = CounterpointQwen4ForCausalLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 10))

    with torch.no_grad():
        out_low = model(x, compute_price=0.0, use_cache=False, return_trace=True)
        out_high = model(x, compute_price=10.0, use_cache=False, return_trace=True)

    ops_low = float(out_low.trace["exec_counts"].sum(dim=-1).mean().item())
    ops_high = float(out_high.trace["exec_counts"].sum(dim=-1).mean().item())
    commits_low = sum(int((p == COMMIT).sum().item()) for p in out_low.trace["programs"])
    commits_high = sum(int((p == COMMIT).sum().item()) for p in out_high.trace["programs"])

    assert ops_high < ops_low, f"Expected higher compute_price to lower active ops: {ops_high} vs {ops_low}"
    assert commits_high > commits_low, f"Expected more COMMIT ops at high price: {commits_high} vs {commits_low}"

    # Verify 4-register state H freezes identically across remaining ticks once a token emits COMMIT.
    # Give half the tokens a high price so they commit at min_ticks=2 while the other half keep running.
    seed_rhythm_schedule(model.scheduler, strength=1.0, halt_bias=-2.0)
    T = 8
    x_mixed = torch.randint(0, cfg.vocab_size, (1, T))
    mixed_price = torch.tensor([[20.0, 20.0, 20.0, 20.0, 0.0, 0.0, 0.0, 0.0]])

    captured_H: list[torch.Tensor] = []

    def _capture_h_hook(_mod: torch.nn.Module, args: tuple[Any, ...]) -> None:
        captured_H.append(args[0].detach().clone())

    handles = [core.attn_hc.register_forward_pre_hook(_capture_h_hook) for core in model.cores]
    try:
        with torch.no_grad():
            # use_cache=True ensures attn_hc(H) is invoked on every executed tick
            out_mixed = model(x_mixed, compute_price=mixed_price, use_cache=True, return_trace=True)
    finally:
        for h in handles:
            h.remove()

    assert len(captured_H) == cfg.max_ticks
    halt_step = out_mixed.trace["halt_step"][0]  # [T]
    assert bool((halt_step[:4] < cfg.max_ticks).all()), f"Expected early halts on high-price tokens: {halt_step}"
    assert bool((halt_step[4:] == cfg.max_ticks).all()), f"Expected late tokens to stay alive: {halt_step}"

    for tok in range(4):
        commit_tick = int(halt_step[tok].item()) - 1
        ref_h = captured_H[commit_tick][0, tok]
        assert ref_h.shape == (cfg.hc_count, cfg.hidden_size)
        for t_idx in range(commit_tick + 1, cfg.max_ticks):
            assert torch.equal(captured_H[t_idx][0, tok], ref_h), (
                f"Token {tok} state H changed after COMMIT at tick {commit_tick} -> {t_idx}"
            )

    # Sanity check: non-halting tokens continue updating H through the end
    for tok in range(4, T):
        assert not torch.equal(captured_H[-1][0, tok], captured_H[2][0, tok])


def test_prefill_vs_cached_decode_parity() -> None:
    torch.manual_seed(33)
    cfg = _mini_qwen4_config(
        min_ticks=2,
        halt_bias=-2.0,
        indexer_n_heads=4,
        indexer_budget=6,
        indexer_compress_ratio=2,
    )
    model = CounterpointQwen4ForCausalLM(cfg).eval()
    seed_rhythm_schedule(model.scheduler, strength=1.5, halt_bias=-2.0)

    T = 10  # > indexer_budget=6 so QSAIndexer runs in both prefill and cached decode
    x = torch.randint(0, cfg.vocab_size, (1, T))
    # Force tokens 0..2 to emit COMMIT early while tokens 3..9 run all ticks
    price = torch.tensor([[20.0, 20.0, 20.0] + [0.0] * (T - 3)])

    with torch.no_grad():
        full_out = model(x, use_cache=True, compute_price=price, return_trace=True)
        pre_out = model(x[:, :-1], use_cache=True, compute_price=price[:, :-1], return_trace=True)
        dec_out = model(
            x[:, -1:],
            past_key_values=pre_out.past_key_values,
            use_cache=True,
            compute_price=price[:, -1:],
            return_trace=True,
        )

    assert full_out.trace["exec_counts"][0, :3].sum() < full_out.trace["exec_counts"][0, 3:].sum()
    assert dec_out.past_key_values is not None
    assert dec_out.past_key_values.seq_len() == T
    assert any(isinstance(c, LocalCache) for c in dec_out.past_key_values.local_ticks)
    assert any(isinstance(c, GlobalCache) and c.length == T for c in dec_out.past_key_values.global_banks)

    pre_diff = float((full_out.logits[:, :-1, :] - pre_out.logits).abs().max().item())
    dec_diff = float((full_out.logits[:, -1:, :] - dec_out.logits).abs().max().item())
    assert pre_diff < 1e-4, f"Prefix prefill mismatch: {pre_diff}"
    assert dec_diff < 1e-4, f"Cached single-token decode mismatch: {dec_diff}"


def test_loopcd_and_penne_h0_spring() -> None:
    torch.manual_seed(44)
    cfg_def = _mini_qwen4_config()
    cfg_zero = _mini_qwen4_config(h0_spring_k=0.0, loopcd_omega=0.0)
    m_def = CounterpointQwen4ForCausalLM(cfg_def)
    m_zero = CounterpointQwen4ForCausalLM(cfg_zero)
    m_zero.load_state_dict(m_def.state_dict(), strict=True)

    x = torch.randint(0, cfg_def.vocab_size, (2, 10))

    # Bit-identical in eval
    m_def.eval()
    m_zero.eval()
    with torch.no_grad():
        y_def = m_def(x).logits
        y_cfg0 = m_zero(x).logits
        y_kw0 = m_def(x, h0_spring_k=0.0, loopcd_omega=0.0).logits
    assert float((y_def - y_cfg0).abs().max().item()) == 0.0
    assert float((y_def - y_kw0).abs().max().item()) == 0.0

    # Bit-identical in train
    m_def.train()
    m_zero.train()
    yt_def = m_def(x, noise_scale=0.0, use_balance_bias=False).logits
    yt_cfg0 = m_zero(x, noise_scale=0.0, use_balance_bias=False).logits
    yt_kw0 = m_def(x, h0_spring_k=0.0, loopcd_omega=0.0, noise_scale=0.0, use_balance_bias=False).logits
    assert float((yt_def - yt_cfg0).abs().max().item()) == 0.0
    assert float((yt_def - yt_kw0).abs().max().item()) == 0.0

    # Positive loopcd_omega and h0_spring_k produce finite, valid, distinct logits + grads
    m_def.eval()
    with torch.no_grad():
        y_lcd = m_def(x, loopcd_omega=0.25).logits
        y_spr = m_def(x, h0_spring_k=0.1).logits
        y_both = m_def(x, loopcd_omega=0.25, h0_spring_k=0.1).logits

    for name, logits in (("loopcd", y_lcd), ("h0_spring", y_spr), ("both", y_both)):
        assert logits.shape == (2, 10, cfg_def.vocab_size), f"Bad shape for {name}"
        assert torch.isfinite(logits).all(), f"Non-finite logits for {name}"
        assert float((logits - y_def).abs().max().item()) > 1e-4, f"{name} had no effect"

    m_def.train()
    m_def.zero_grad(set_to_none=True)
    out_tr = m_def(x, labels=x, loopcd_omega=0.25, h0_spring_k=0.1, noise_scale=0.0, use_balance_bias=False)
    assert out_tr.loss is not None and torch.isfinite(out_tr.loss)
    out_tr.loss.backward()
    _assert_finite_nonzero_grad(m_def.embed_tokens.weight, "embed_tokens.weight")

    with pytest.raises(ValueError, match="h0_spring_k"):
        _mini_qwen4_config(h0_spring_k=-0.01)
    with pytest.raises(ValueError, match="h0_spring_k"):
        m_def(x, h0_spring_k=-0.1)


def test_gradient_flow_all_components() -> None:
    torch.manual_seed(55)
    cfg = _mini_qwen4_config(use_per_tick_lora=True, lora_rank=4, balance_bias_rate=0.0)
    model = CounterpointQwen4ForCausalLM(cfg).train()
    # Ensure core 0 (ticks 0..3) and core 1 (ticks 4..7) both exercise LOCAL, GLOBAL, REFINE
    seed_rhythm_schedule(
        model.scheduler,
        strength=3.0,
        halt_bias=-3.0,
        pattern=(LOCAL, GLOBAL, REFINE, LOCAL, LOCAL, GLOBAL, REFINE, REFINE),
    )

    x = torch.randint(0, cfg.vocab_size, (2, 10))
    model.zero_grad(set_to_none=True)
    out = model(x, labels=x, compute_price=0.01, use_cache=False, return_trace=True)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()

    _assert_finite_nonzero_grad(model.embed_tokens.weight, "embed_tokens.weight")
    _assert_finite_nonzero_grad(model.lm_head.weight, "lm_head.weight")

    for name, p in model.hyper_connection_mixer.named_parameters():
        _assert_finite_nonzero_grad(p, f"hyper_connection_mixer.{name}")

    for name, p in model.scheduler.named_parameters():
        _assert_finite_nonzero_grad(p, f"scheduler.{name}")

    core0 = model.cores[0]
    for name, p in core0.attn_hc.named_parameters():
        _assert_finite_nonzero_grad(p, f"cores.0.attn_hc.{name}")

    for name in (
        "in_proj_qkv.weight",
        "in_proj_z.weight",
        "in_proj_a.weight",
        "in_proj_b.weight",
        "conv1d.weight",
        "A_log",
        "dt_bias",
        "norm.weight",
        "out_proj.weight",
    ):
        _assert_finite_nonzero_grad(dict(core0.local_op.named_parameters())[name], f"cores.0.local_op.{name}")

    for name in (
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "o_proj.weight",
        "q_norm.weight",
        "k_norm.weight",
    ):
        _assert_finite_nonzero_grad(dict(core0.global_op.named_parameters())[name], f"cores.0.global_op.{name}")

    _assert_finite_nonzero_grad(core0.refine_op.experts.gate_up_proj, "cores.0.refine_op.experts.gate_up_proj")
    _assert_finite_nonzero_grad(core0.refine_op.experts.down_proj, "cores.0.refine_op.experts.down_proj")
    _assert_finite_nonzero_grad(core0.refine_op.shared_expert.gate_proj.weight, "cores.0.refine_op.shared_expert.gate_proj")
    _assert_finite_nonzero_grad(core0.refine_op.shared_expert.up_proj.weight, "cores.0.refine_op.shared_expert.up_proj")
    _assert_finite_nonzero_grad(core0.refine_op.shared_expert.down_proj.weight, "cores.0.refine_op.shared_expert.down_proj")

    # PerTickLoRA initializes lora_b to zeros, so on step 1 lora_b receives non-zero grad
    lora_modules = [
        ("cores.0.local_op.out_lora", core0.local_op.out_lora),
        ("cores.0.global_op.o_lora", core0.global_op.o_lora),
        ("cores.0.refine_op.shared_expert.gate_lora", core0.refine_op.shared_expert.gate_lora),
        ("cores.0.refine_op.shared_expert.up_lora", core0.refine_op.shared_expert.up_lora),
        ("cores.0.refine_op.shared_expert.down_lora", core0.refine_op.shared_expert.down_lora),
    ]
    for mod_name, mod in lora_modules:
        assert isinstance(mod, PerTickLoRA)
        _assert_finite_nonzero_grad(mod.lora_b, f"{mod_name}.lora_b")


def _build_synthetic_qwen4_donor(donor_dir: Path) -> Path:
    """Build a schema-accurate multi-shard mini Qwen4-35B-A3B checkpoint on disk."""
    torch.manual_seed(77)
    donor_dir.mkdir(parents=True, exist_ok=True)

    V = 128
    D = 64
    L = 8
    hc_count = 4
    hc_lowrank = 16
    head_dim = 16
    n_heads = 4
    n_kv = 2
    idx_n_heads = 2
    idx_kv_heads = 1
    idx_head_dim = 16
    lin_k_heads = 2
    lin_v_heads = 4
    lin_k_dim = 16
    lin_v_dim = 16
    conv_k = 4
    n_experts = 8
    moe_inter = 32
    shared_inter = 32

    key_dim = lin_k_heads * lin_k_dim
    val_dim = lin_v_heads * lin_v_dim
    conv_dim = 2 * key_dim + val_dim
    hc_dim = hc_count * D

    layer_types = ["linear_attention" if (i + 1) % 4 != 0 else "full_attention" for i in range(L)]

    raw_cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": V,
            "hidden_size": D,
            "num_hidden_layers": L,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "head_dim": head_dim,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000.0,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [1, 1, 0],
            },
            "attention_bias": False,
            "attention_dropout": 0.0,
            "output_gate_type": "sigmoid",
            "hidden_act": "silu",
            "indexer_n_heads": idx_n_heads,
            "indexer_kv_heads": idx_kv_heads,
            "indexer_head_dim": idx_head_dim,
            "indexer_budget": 6,
            "indexer_compress_ratio": 2,
            "linear_num_key_heads": lin_k_heads,
            "linear_num_value_heads": lin_v_heads,
            "linear_key_head_dim": lin_k_dim,
            "linear_value_head_dim": lin_v_dim,
            "linear_conv_kernel_dim": conv_k,
            "num_experts": n_experts,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": shared_inter,
            "norm_topk_prob": True,
            "router_aux_loss_coef": 0.001,
            "output_router_logits": False,
            "full_attention_interval": 4,
            "layer_types": layer_types,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 1024,
            "initializer_range": 0.02,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": None,
            "use_cache": True,
            "tie_word_embeddings": False,
            "ple_layer_ids": [2],
        },
        "vision_config": {
            "model_type": "qwen4_moe_vision",
            "hidden_size": 32,
            "out_hidden_size": D,
            "depth": 1,
            "num_heads": 2,
            "intermediate_size": 64,
        },
    }
    (donor_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

    tensors: dict[str, torch.Tensor] = {
        "lm_head.weight": torch.randn(V, D) * 0.02,
        "model.language_model.embed_tokens.weight": torch.randn(V, D) * 0.02,
        "model.language_model.hyper_connection_mixer.hc_norm.weight": torch.zeros(hc_dim),
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": torch.randn(hc_lowrank, hc_dim) * 0.02,
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": torch.randn(hc_dim, hc_lowrank) * 0.02,
    }

    for i in range(L):
        lp = f"model.language_model.layers.{i}"
        tensors[f"{lp}.attn_hyper_connection.hc_norm.weight"] = torch.zeros(hc_dim)
        tensors[f"{lp}.attn_hyper_connection.input_mix_weight_down.weight"] = torch.randn(hc_lowrank, hc_dim) * 0.02
        tensors[f"{lp}.attn_hyper_connection.input_mix_weight_up.weight"] = torch.randn(hc_dim, hc_lowrank) * 0.02
        tensors[f"{lp}.attn_hyper_connection.block_inject_weight.weight"] = torch.randn(hc_count, hc_dim) * 0.02

        tensors[f"{lp}.mlp_hyper_connection.hc_norm.weight"] = torch.zeros(hc_dim)
        tensors[f"{lp}.mlp_hyper_connection.input_mix_weight_down.weight"] = torch.randn(hc_lowrank, hc_dim) * 0.02
        tensors[f"{lp}.mlp_hyper_connection.input_mix_weight_up.weight"] = torch.randn(hc_dim, hc_lowrank) * 0.02
        tensors[f"{lp}.mlp_hyper_connection.block_inject_weight.weight"] = torch.randn(hc_count, hc_dim) * 0.02

        if layer_types[i] == "linear_attention":
            tensors[f"{lp}.linear_attn.in_proj_qkv.weight"] = torch.randn(conv_dim, D) * 0.02
            tensors[f"{lp}.linear_attn.in_proj_z.weight"] = torch.randn(val_dim, D) * 0.02
            tensors[f"{lp}.linear_attn.in_proj_a.weight"] = torch.randn(lin_v_heads, D) * 0.02
            tensors[f"{lp}.linear_attn.in_proj_b.weight"] = torch.randn(lin_v_heads, D) * 0.02
            tensors[f"{lp}.linear_attn.conv1d.weight"] = torch.randn(conv_dim, 1, conv_k) * 0.02
            tensors[f"{lp}.linear_attn.A_log"] = torch.zeros(lin_v_heads)
            tensors[f"{lp}.linear_attn.dt_bias"] = torch.ones(lin_v_heads)
            tensors[f"{lp}.linear_attn.norm.weight"] = torch.ones(lin_v_dim)
            tensors[f"{lp}.linear_attn.out_proj.weight"] = torch.randn(D, val_dim) * 0.02
        else:
            q_dim = n_heads * head_dim
            kv_dim = n_kv * head_dim
            tensors[f"{lp}.self_attn.q_proj.weight"] = torch.randn(q_dim * 2, D) * 0.02
            tensors[f"{lp}.self_attn.k_proj.weight"] = torch.randn(kv_dim, D) * 0.02
            tensors[f"{lp}.self_attn.v_proj.weight"] = torch.randn(kv_dim, D) * 0.02
            tensors[f"{lp}.self_attn.o_proj.weight"] = torch.randn(D, q_dim) * 0.02
            tensors[f"{lp}.self_attn.q_norm.weight"] = torch.zeros(head_dim)
            tensors[f"{lp}.self_attn.k_norm.weight"] = torch.zeros(head_dim)
            tensors[f"{lp}.self_attn.indexer.index_qk_proj.weight"] = torch.randn(
                (idx_n_heads + idx_kv_heads) * idx_head_dim, D
            ) * 0.02
            tensors[f"{lp}.self_attn.indexer.q_layernorm.weight"] = torch.zeros(idx_head_dim)
            tensors[f"{lp}.self_attn.indexer.k_layernorm.weight"] = torch.zeros(idx_head_dim)

        tensors[f"{lp}.mlp.gate.weight"] = torch.randn(n_experts, D) * 0.02
        tensors[f"{lp}.mlp.experts.gate_up_proj"] = torch.randn(n_experts, 2 * moe_inter, D) * 0.02
        tensors[f"{lp}.mlp.experts.down_proj"] = torch.randn(n_experts, D, moe_inter) * 0.02
        tensors[f"{lp}.mlp.shared_expert.gate_proj.weight"] = torch.randn(shared_inter, D) * 0.02
        tensors[f"{lp}.mlp.shared_expert.up_proj.weight"] = torch.randn(shared_inter, D) * 0.02
        tensors[f"{lp}.mlp.shared_expert.down_proj.weight"] = torch.randn(D, shared_inter) * 0.02
        tensors[f"{lp}.mlp.shared_expert_gate.weight"] = torch.randn(1, D) * 0.02

    # PLE auxiliary tensors on layer 2
    ple_p = "model.language_model.layers.2.ple"
    tensors[f"{ple_p}.conv1d.weight"] = torch.randn(D, 1, 4) * 0.02
    tensors[f"{ple_p}.key_proj.weight"] = torch.randn(D, D) * 0.02
    tensors[f"{ple_p}.value_proj.weight"] = torch.randn(D, D) * 0.02
    tensors[f"{ple_p}.norm_conv.weight"] = torch.zeros(D)
    tensors[f"{ple_p}.norm_key.weight"] = torch.zeros(D)
    tensors[f"{ple_p}.norm_query.weight"] = torch.zeros(D)
    tensors[f"{ple_p}.ple_embedding.layer_multipliers"] = torch.ones(1)
    tensors[f"{ple_p}.ple_embedding.ngram_embedding.shard_0.weight"] = torch.randn(16, D) * 0.02
    tensors[f"{ple_p}.ple_embedding.ngram_heads_offsets"] = torch.zeros(1, dtype=torch.long)
    tensors[f"{ple_p}.ple_embedding.ngram_heads_vocab_sizes"] = torch.tensor([16], dtype=torch.long)

    # Vision + MTP non-text donor weights (must be cleanly skipped/ignored by folding)
    tensors["model.visual.patch_embed.proj.weight"] = torch.randn(32, 3, 2, 16, 16) * 0.02
    tensors["model.visual.blocks.0.norm1.weight"] = torch.ones(32)
    tensors["model.visual.merger.norm.weight"] = torch.ones(32)
    tensors["mtp.fc_embedding.weight"] = torch.randn(D, D) * 0.02
    tensors["mtp.layers.0.mlp.gate.weight"] = torch.randn(n_experts, D) * 0.02

    # Save across 3 safetensors shards + model.safetensors.index.json
    num_shards = 3
    shards: list[dict[str, torch.Tensor]] = [{} for _ in range(num_shards)]
    weight_map: dict[str, str] = {}
    for idx, (k, v) in enumerate(sorted(tensors.items())):
        s_idx = idx % num_shards
        fname = f"model-{s_idx + 1:05d}-of-{num_shards:05d}.safetensors"
        shards[s_idx][k] = v
        weight_map[k] = fname

    for s_idx, shard_dict in enumerate(shards):
        fname = f"model-{s_idx + 1:05d}-of-{num_shards:05d}.safetensors"
        save_file(shard_dict, str(donor_dir / fname))
    (donor_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return donor_dir


def test_end_to_end_synthetic_qwen4_folding(tmp_path: Path) -> None:
    from hf_upcycle.fold_qwen4 import fold_qwen4_to_counterpoint, plan_qwen4_conversion

    donor_dir = _build_synthetic_qwen4_donor(tmp_path / "synthetic_qwen4_donor")
    out_dir = tmp_path / "counterpoint_qwen4_out"

    fold_qwen4_to_counterpoint(
        str(donor_dir),
        str(out_dir),
        num_cores=2,
        max_ticks=8,
        dtype="float32",
    )

    reloaded_cfg = CounterpointQwen4Config.from_pretrained(out_dir)
    assert reloaded_cfg.num_cores == 2
    assert reloaded_cfg.max_ticks == 8

    model = CounterpointQwen4ForCausalLM.from_pretrained(out_dir, config=reloaded_cfg).eval()
    x = torch.randint(0, reloaded_cfg.vocab_size, (1, 10))
    with torch.no_grad():
        fwd_out = model(x, use_cache=False)
        assert fwd_out.logits.shape == (1, 10, reloaded_cfg.vocab_size)
        assert torch.isfinite(fwd_out.logits).all()

        gen_ids = model.generate(x[:, :4], max_new_tokens=4)
        assert gen_ids.shape == (1, 8)

    if REAL_QWEN4_CONFIG.is_file() and REAL_QWEN4_INDEX.is_file():
        raw_cfg = json.loads(REAL_QWEN4_CONFIG.read_text(encoding="utf-8"))
        weight_map = json.loads(REAL_QWEN4_INDEX.read_text(encoding="utf-8"))["weight_map"]
        plan = plan_qwen4_conversion(raw_cfg, weight_map)
        assert len(plan["unmapped_keys"]) == 0, f"Unexpected unmapped text_core keys: {plan['unmapped_keys']}"
        assert len(plan["missing_target_keys"]) == 0, f"Missing target keys: {plan['missing_target_keys']}"
