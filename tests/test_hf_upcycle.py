"""End-to-end tests for Counterpoint-Qwen3.8-VM streaming SVD-folding, modeling, KV compression, and upcycle training."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_file
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _build_tiny_qwen3_5_donor(donor_dir: Path) -> tuple[Qwen3_5TextConfig, Path]:
    torch.manual_seed(42)
    cfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        partial_rotary_factor=0.25,
        intermediate_size=256,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = Qwen3_5ForCausalLM(cfg)
    donor_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(donor_dir), safe_serialization=True)
    return cfg, donor_dir


def _build_tiny_bin_dataset(bin_path: Path, vocab_size: int = 256, n_tokens: int = 8192) -> Path:
    rng = np.random.default_rng(7)
    tokens = rng.integers(0, vocab_size, size=n_tokens, dtype=np.uint16)
    tokens.tofile(bin_path)
    return bin_path


def _import_counterpoint_qwen3_8():
    from hf_upcycle.configuration_counterpoint_qwen3_8 import CounterpointQwen3_8Config
    from hf_upcycle.modeling_counterpoint_qwen3_8 import CounterpointQwen3_8ForCausalLM

    return CounterpointQwen3_8Config, CounterpointQwen3_8ForCausalLM


def test_fold_qwen3_8_streaming(tmp_path: Path) -> None:
    from hf_upcycle.fold_qwen3_8 import fold_checkpoint

    _, donor_dir = _build_tiny_qwen3_5_donor(tmp_path / "donor")
    folded_dir = tmp_path / "folded"

    fold_checkpoint(
        source=str(donor_dir),
        out_dir=str(folded_dir),
        num_cores=2,
        max_ticks=8,
        tick_lora_rank=16,
        dtype_str="float32",
        device_str="cpu",
    )

    assert (folded_dir / "config.json").is_file()
    assert (folded_dir / "model.safetensors").is_file()
    cfg = json.loads((folded_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["num_cores"] == 2
    assert cfg["max_ticks"] == 8
    assert cfg["hidden_size"] == 128

    sd = load_file(str(folded_dir / "model.safetensors"))
    assert "embed_tokens.weight" in sd
    assert "local_ops.0.in_proj_qkv.weight" in sd
    assert "local_ops.1.in_proj_qkv.weight" in sd
    assert "global_ops.0.q_proj.weight" in sd
    assert "global_ops.1.q_proj.weight" in sd
    assert "refine_ops.0.down_proj.weight" in sd
    assert "tick_modulator.in_a" in sd
    assert "scheduler.net.4.weight" in sd
    assert "scheduler.tick_op_bias" in sd
    assert "scheduler.price_head.weight" in sd
    assert float(sd["scheduler.tick_op_bias"].max().item()) == 1.0
    assert float(sd["scheduler.price_head.weight"][3, 0].item()) == 0.5
    assert float(sd["local_ops.0.beta_ext"].mean().item()) == -4.0
    assert float(sd["global_ops.0.sink_v"].abs().max().item()) == 0.0

    # Also verify sharded index + multimodal `model.language_model.` prefix + `text_config` wrapper
    from safetensors.torch import save_file

    mm_dir = tmp_path / "mm_donor"
    mm_dir.mkdir(parents=True, exist_ok=True)
    donor_cfg = json.loads((donor_dir / "config.json").read_text(encoding="utf-8"))
    (mm_dir / "config.json").write_text(
        json.dumps({"architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": donor_cfg}),
        encoding="utf-8",
    )
    donor_sd = load_file(str(donor_dir / "model.safetensors"))
    shard0, shard1, wmap = {}, {}, {}
    for idx, (k, v) in enumerate(donor_sd.items()):
        new_k = k.replace("model.", "model.language_model.", 1) if k.startswith("model.") else k
        if idx % 2 == 0:
            shard0[new_k] = v
            wmap[new_k] = "model-00001-of-00002.safetensors"
        else:
            shard1[new_k] = v
            wmap[new_k] = "model-00002-of-00002.safetensors"
    save_file(shard0, str(mm_dir / "model-00001-of-00002.safetensors"))
    save_file(shard1, str(mm_dir / "model-00002-of-00002.safetensors"))
    (mm_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": wmap}), encoding="utf-8"
    )
    mm_folded = tmp_path / "mm_folded"
    fold_checkpoint(
        source=str(mm_dir),
        out_dir=str(mm_folded),
        num_cores=2,
        max_ticks=8,
        tick_lora_rank=16,
        dtype_str="float32",
        device_str="cpu",
    )
    mm_sd = load_file(str(mm_folded / "model.safetensors"))
    assert torch.allclose(mm_sd["local_ops.0.in_proj_qkv.weight"], sd["local_ops.0.in_proj_qkv.weight"])


def test_counterpoint_qwen3_8_forward_backward_gradcheck(tmp_path: Path) -> None:
    from hf_upcycle.fold_qwen3_8 import fold_checkpoint

    CounterpointQwen3_8Config, CounterpointQwen3_8ForCausalLM = _import_counterpoint_qwen3_8()
    _, donor_dir = _build_tiny_qwen3_5_donor(tmp_path / "donor")
    folded_dir = tmp_path / "folded"
    fold_checkpoint(
        source=str(donor_dir),
        out_dir=str(folded_dir),
        num_cores=2,
        max_ticks=8,
        tick_lora_rank=16,
        dtype_str="float32",
        device_str="cpu",
    )

    cfg = CounterpointQwen3_8Config.from_pretrained(str(folded_dir))
    model = CounterpointQwen3_8ForCausalLM.from_pretrained(str(folded_dir), config=cfg)
    model.train()

    x = torch.randint(0, 256, (2, 16))
    out = model(input_ids=x, labels=x, use_cache=False)
    loss = out.loss
    assert loss is not None and torch.isfinite(loss)

    loss.backward()
    has_grad = False
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            has_grad = True
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"
    assert has_grad
    assert model.scheduler.net[4].weight.grad is not None
    assert model.tick_modulator.in_b.grad is not None


def test_kv_cache_equivalence_and_2x_compression(tmp_path: Path) -> None:
    from hf_upcycle.fold_qwen3_8 import fold_checkpoint

    CounterpointQwen3_8Config, CounterpointQwen3_8ForCausalLM = _import_counterpoint_qwen3_8()
    donor_cfg, donor_dir = _build_tiny_qwen3_5_donor(tmp_path / "donor")

    # 1. Exact KV cache equivalence on 2-core folded model
    folded_2c = tmp_path / "folded_2c"
    fold_checkpoint(
        source=str(donor_dir),
        out_dir=str(folded_2c),
        num_cores=2,
        max_ticks=8,
        tick_lora_rank=16,
        dtype_str="float32",
        device_str="cpu",
    )
    cfg2 = CounterpointQwen3_8Config.from_pretrained(str(folded_2c))
    model2 = CounterpointQwen3_8ForCausalLM.from_pretrained(str(folded_2c), config=cfg2).eval()

    x = torch.randint(0, 256, (1, 12))
    with torch.no_grad():
        full_logits = model2(input_ids=x, use_cache=False, noise_scale=0.0).logits
        prefill_out = model2(input_ids=x[:, :8], use_cache=True, noise_scale=0.0)
        cache = prefill_out.past_key_values
        step_logits = [prefill_out.logits]
        for pos in range(8, 12):
            dec_out = model2(input_ids=x[:, pos : pos + 1], past_key_values=cache, use_cache=True, noise_scale=0.0)
            cache = dec_out.past_key_values
            step_logits.append(dec_out.logits)
        cat_logits = torch.cat(step_logits, dim=1)
        assert torch.allclose(full_logits, cat_logits, atol=1e-4, rtol=1e-4)

    # 2. Exact 2x KV compression when folding 2 GQA donor layers -> 1 core bank (num_cores=1)
    folded_1c = tmp_path / "folded_1c"
    fold_checkpoint(
        source=str(donor_dir),
        out_dir=str(folded_1c),
        num_cores=1,
        max_ticks=8,
        tick_lora_rank=16,
        dtype_str="float32",
        device_str="cpu",
    )
    cfg1 = CounterpointQwen3_8Config.from_pretrained(str(folded_1c))
    model1 = CounterpointQwen3_8ForCausalLM.from_pretrained(str(folded_1c), config=cfg1).eval()

    with torch.no_grad():
        full_logits1 = model1(input_ids=x, use_cache=False, noise_scale=0.0).logits
        prefill1 = model1(input_ids=x[:, :8], use_cache=True, noise_scale=0.0)
        cache1 = prefill1.past_key_values
        step_logits1 = [prefill1.logits]
        for pos in range(8, 12):
            dec1 = model1(input_ids=x[:, pos : pos + 1], past_key_values=cache1, use_cache=True, noise_scale=0.0)
            cache1 = dec1.past_key_values
            step_logits1.append(dec1.logits)
        assert torch.allclose(full_logits1, torch.cat(step_logits1, dim=1), atol=1e-4, rtol=1e-4)

        cp_kv_bytes_per_tok = cache1.kv_bytes() / x.shape[1]
        donor_gqa_layers = sum(1 for t in donor_cfg.layer_types if t == "full_attention")
        assert donor_gqa_layers == 2
        donor_kv_bytes_per_tok = (
            donor_gqa_layers * 2 * donor_cfg.num_key_value_heads * donor_cfg.head_dim * 4
        )
        assert math.isclose(cp_kv_bytes_per_tok, donor_kv_bytes_per_tok / 2.0, rel_tol=1e-6)


def test_upcycle_train_end_to_end(tmp_path: Path) -> None:
    from hf_upcycle.fold_qwen3_8 import fold_checkpoint
    from hf_upcycle.upcycle_train import build_arg_parser, run_upcycle_training

    _, donor_dir = _build_tiny_qwen3_5_donor(tmp_path / "donor")
    folded_dir = tmp_path / "folded"
    fold_checkpoint(
        source=str(donor_dir),
        out_dir=str(folded_dir),
        num_cores=2,
        max_ticks=8,
        tick_lora_rank=16,
        dtype_str="float32",
        device_str="cpu",
    )

    bin_path = _build_tiny_bin_dataset(tmp_path / "tiny.bin", vocab_size=256, n_tokens=8192)
    out_dir = tmp_path / "upcycle_out"

    parser = build_arg_parser()
    args = parser.parse_args([
        "--model-dir", str(folded_dir),
        "--out-dir", str(out_dir),
        "--dataset", str(bin_path),
        "--stage1-steps", "3",
        "--stage2-steps", "3",
        "--seq-len", "32",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--eval-batches", "2",
        "--lora-rank", "4",
        "--dtype", "float32",
        "--save-merged",
    ])
    results = run_upcycle_training(args)

    results_path = out_dir / "upcycle_results.json"
    delta_path = out_dir / "counterpoint_vm_delta.safetensors"
    assert results_path.is_file()
    assert delta_path.is_file()
    assert (out_dir / "merged_hf" / "config.json").is_file()

    saved_res = json.loads(results_path.read_text(encoding="utf-8"))
    assert "step0_eval" in saved_res
    assert "stage1_eval" in saved_res
    assert "stage2_eval" in saved_res
    assert "elastic_dial" in saved_res["stage2_eval"]
    assert "kv_bytes_per_tok" in saved_res["stage2_eval"]
    assert len(saved_res["stage1_logs"]) >= 1
    assert len(saved_res["stage2_logs"]) >= 1

    delta_sd = load_file(str(delta_path))
    assert len(delta_sd) > 0
    assert any("lora_" in k for k in delta_sd)
    assert math.isfinite(results["stage2_eval"]["nll"])
    assert results["rms_calibration"] is not None
    from hf_upcycle.upcycle_train import ELASTIC_PRICES

    dial_prices = [d["compute_price"] for d in saved_res["stage2_eval"]["elastic_dial"]]
    assert dial_prices == list(ELASTIC_PRICES)


def test_step0_rhythm_routing_and_rms_calibration(tmp_path: Path) -> None:
    from hf_upcycle.fold_qwen3_8 import fold_checkpoint
    from hf_upcycle.upcycle_train import _Uint16DataSource, calibrate_operator_rms

    CounterpointQwen3_8Config, CounterpointQwen3_8ForCausalLM = _import_counterpoint_qwen3_8()
    _, donor_dir = _build_tiny_qwen3_5_donor(tmp_path / "donor")
    folded_dir = tmp_path / "folded"
    fold_checkpoint(
        source=str(donor_dir),
        out_dir=str(folded_dir),
        num_cores=2,
        max_ticks=8,
        tick_lora_rank=16,
        dtype_str="float32",
        device_str="cpu",
    )

    cfg = CounterpointQwen3_8Config.from_pretrained(str(folded_dir))
    assert cfg.balance_bias_rate == 0.03
    assert cfg.min_op_share == 0.15
    assert cfg.halt_bias == -2.0
    assert cfg.price_sample_max == 0.05

    model = CounterpointQwen3_8ForCausalLM.from_pretrained(str(folded_dir), config=cfg).eval()
    assert model.scheduler.tick_op_bias.abs().sum().item() > 0.0

    # Verify balanced Step-0 routing: L > 0, G > 0, R > 0 (no LOCAL collapse)
    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        out = model(input_ids=x, use_cache=False, compute_price=0.0, noise_scale=0.0, return_trace=True)
    progs = torch.stack(out.trace["programs"], dim=0)
    alives = torch.stack(out.trace["alive_masks"], dim=0)
    active_ops = progs[alives]
    counts = torch.bincount(active_ops, minlength=4)
    assert int(counts[0].item()) > 0, f"LOCAL collapsed at Step 0: {counts.tolist()}"
    assert int(counts[1].item()) > 0, f"GLOBAL collapsed at Step 0: {counts.tolist()}"
    assert int(counts[2].item()) > 0, f"REFINE collapsed at Step 0: {counts.tolist()}"

    # Verify calibrate_operator_rms balances tick_scale cleanly
    bin_path = _build_tiny_bin_dataset(tmp_path / "cal.bin", vocab_size=256, n_tokens=4096)
    data = _Uint16DataSource(bin_path, batch_size=2, seq_len=32, eval_batches=2, seed=7)
    try:
        cal = calibrate_operator_rms(model, data, torch.device("cpu"), None, n_batches=2)
    finally:
        data.close()
    assert torch.isfinite(model.tick_scale).all()
    assert cal["mean_rms_local_after"] > 0.0
    assert cal["mean_rms_global_after"] > 0.0
    assert cal["mean_rms_refine_after"] > 0.0
    spread_after = max(cal["mean_rms_local_after"], cal["mean_rms_global_after"], cal["mean_rms_refine_after"]) / max(
        min(cal["mean_rms_local_after"], cal["mean_rms_global_after"], cal["mean_rms_refine_after"]), 1e-6
    )
    assert spread_after < 2.5


def test_price_head_monotonic_commit_and_grad_ckpt_flag() -> None:
    from hf_upcycle.modeling_counterpoint_qwen3_8 import COMMIT, CausalInstructionScheduler

    CounterpointQwen3_8Config, CounterpointQwen3_8ForCausalLM = _import_counterpoint_qwen3_8()
    # Large d_model=5120 test proving dimension-invariant direct price_head residual
    cfg = CounterpointQwen3_8Config(
        vocab_size=256,
        hidden_size=5120,
        intermediate_size=512,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        scheduler_hidden_dim=128,
        scheduler_tick_embed_dim=32,
        num_cores=2,
        max_ticks=4,
        min_ticks=0,
    )
    sched = CausalInstructionScheduler(cfg).eval()
    torch.manual_seed(0)
    B, T = 2, 8
    h = torch.randn(B, T, 5120)
    h0 = torch.randn(B, T, 5120)
    exec_counts = torch.zeros(B, T, 3)
    prev_op = torch.zeros(B, T, 4)
    alive = torch.ones(B, T, dtype=torch.bool)

    with torch.no_grad():
        p0 = sched(h, h0, exec_counts, prev_op, alive, tick=0, noise_scale=0.0, compute_price=0.0).probs[..., COMMIT].mean().item()
        p1 = sched(h, h0, exec_counts, prev_op, alive, tick=0, noise_scale=0.0, compute_price=0.015).probs[..., COMMIT].mean().item()
        p2 = sched(h, h0, exec_counts, prev_op, alive, tick=0, noise_scale=0.0, compute_price=0.05).probs[..., COMMIT].mean().item()
    assert p2 > p1 > p0, f"Expected monotonic COMMIT prob increase with compute_price, got {p0}, {p1}, {p2}"

    # Verify gradient_checkpointing_enable sets _use_grad_checkpointing cleanly
    tiny_cfg = CounterpointQwen3_8Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        scheduler_hidden_dim=32,
        num_cores=1,
        max_ticks=4,
    )
    m = CounterpointQwen3_8ForCausalLM(tiny_cfg)
    m.gradient_checkpointing_enable()
    assert m._use_grad_checkpointing is True
    m.gradient_checkpointing_disable()
    assert m._use_grad_checkpointing is False


def test_upcycle_train_with_teacher_kl(tmp_path: Path) -> None:
    from hf_upcycle.fold_qwen3_8 import fold_checkpoint
    from hf_upcycle.upcycle_train import build_arg_parser, run_upcycle_training

    _, donor_dir = _build_tiny_qwen3_5_donor(tmp_path / "donor")
    folded_dir = tmp_path / "folded"
    fold_checkpoint(
        source=str(donor_dir),
        out_dir=str(folded_dir),
        num_cores=2,
        max_ticks=8,
        tick_lora_rank=16,
        dtype_str="float32",
        device_str="cpu",
    )

    bin_path = _build_tiny_bin_dataset(tmp_path / "tiny_kl.bin", vocab_size=256, n_tokens=8192)
    out_dir = tmp_path / "upcycle_kl_out"

    parser = build_arg_parser()
    args = parser.parse_args([
        "--model-dir", str(folded_dir),
        "--out-dir", str(out_dir),
        "--dataset", str(bin_path),
        "--teacher-model", str(donor_dir),
        "--kl-coef", "0.5",
        "--kl-temp", "1.5",
        "--kl-chunk-tokens", "16",
        "--stage1-steps", "2",
        "--stage2-steps", "2",
        "--seq-len", "32",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--eval-batches", "2",
        "--lora-rank", "4",
        "--dtype", "float32",
    ])
    results = run_upcycle_training(args)

    results_path = out_dir / "upcycle_results.json"
    delta_path = out_dir / "counterpoint_vm_delta.safetensors"
    assert results_path.is_file()
    assert delta_path.is_file()

    saved_res = json.loads(results_path.read_text(encoding="utf-8"))
    assert saved_res["teacher_model"] == str(donor_dir)
    assert "kl_loss" in saved_res["stage1_logs"][0]
    assert "kl_loss" in saved_res["stage2_logs"][0]
    assert math.isfinite(saved_res["stage1_logs"][0]["kl_loss"])
    assert math.isfinite(saved_res["stage2_logs"][0]["kl_loss"])
    assert math.isfinite(results["stage2_eval"]["nll"])


def test_global_floor_loss_and_repetition_penalty() -> None:
    from hf_upcycle.modeling_counterpoint_qwen3_8 import GLOBAL

    CounterpointQwen3_8Config, CounterpointQwen3_8ForCausalLM = _import_counterpoint_qwen3_8()
    cfg = CounterpointQwen3_8Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        scheduler_hidden_dim=32,
        num_cores=2,
        max_ticks=6,
        kv_write_ticks=(2, 4),
    )
    torch.manual_seed(5)
    m = CounterpointQwen3_8ForCausalLM(cfg).train()
    # Suppress GLOBAL artificially so global_floor_loss triggers cleanly
    with torch.no_grad():
        m.scheduler.tick_op_bias[:, GLOBAL] = -5.0
    x = torch.randint(0, 256, (2, 12))
    out = m(x, labels=x, min_global_share=0.20, global_floor_coef=2.0)
    assert out.global_floor_loss is not None
    assert float(out.global_floor_loss.item()) > 0.1
    out.global_floor_loss.backward()
    assert m.scheduler.tick_op_bias.grad is not None
    # Negative gradient on GLOBAL logit => optimizer step increases GLOBAL probability
    assert float(m.scheduler.tick_op_bias.grad[2:, GLOBAL].mean().item()) < 0.0

    # Verify repetition_penalty runs cleanly in generate()
    m.eval()
    gen = m.generate(x[:, :4], max_new_tokens=6, temperature=0.0, repetition_penalty=1.2)
    assert gen.shape == (2, 10)


def test_three_way_tick_prior_and_fp32_control_promotion() -> None:
    from hf_upcycle.modeling_counterpoint_qwen3_8 import COMMIT
    from hf_upcycle.upcycle_train import configure_stage1_trainable, configure_stage2_trainable

    CounterpointQwen3_8Config, CounterpointQwen3_8ForCausalLM = _import_counterpoint_qwen3_8()
    cfg = CounterpointQwen3_8Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        scheduler_hidden_dim=32,
        num_cores=2,
        max_ticks=6,
        kv_write_ticks=(2, 4),
    )

    # 1. 3-way _tick_prior_loss must leave COMMIT logit gradient identically 0.0
    m = CounterpointQwen3_8ForCausalLM(cfg)
    sched_logits = torch.randn(2, 8, 4, requires_grad=True)
    alive = torch.ones(2, 8, dtype=torch.bool)
    prior = torch.tensor([0, 2, 1, 2, 0, 2], dtype=torch.long)
    loss = m._tick_prior_loss(sched_logits, prior, 0, alive)
    loss.backward()
    assert sched_logits.grad is not None
    assert float(sched_logits.grad[..., COMMIT].abs().max().item()) == 0.0
    assert float(sched_logits.grad[..., :3].abs().sum().item()) > 0.0

    # 2. BF16 model control-plane & LoRA params promote to fp32 so small AdamW steps never underflow
    m_bf16 = CounterpointQwen3_8ForCausalLM(cfg).to(torch.bfloat16)
    configure_stage1_trainable(m_bf16)
    assert m_bf16.scheduler.net[-1].bias.dtype == torch.float32
    assert m_bf16.scheduler.price_head.weight.dtype == torch.float32
    assert m_bf16.embed_tokens.weight.dtype == torch.bfloat16

    configure_stage2_trainable(m_bf16, lora_rank=4, full_unfreeze=False)
    lora_params = [p for n, p in m_bf16.named_parameters() if ("lora_a" in n or "lora_b" in n)]
    assert len(lora_params) > 0
    assert all(p.dtype == torch.float32 for p in lora_params)


