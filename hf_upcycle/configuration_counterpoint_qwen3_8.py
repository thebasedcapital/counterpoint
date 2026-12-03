"""HuggingFace configuration for the Counterpoint Qwen3.8 Neural Virtual Machine."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    from transformers import PretrainedConfig as _BasePretrainedConfig
    _HAS_TRANSFORMERS = True
except ImportError:
    _HAS_TRANSFORMERS = False

    class _BasePretrainedConfig:  # type: ignore[no-redef]
        model_type: str = ""
        keys_to_ignore_at_inference: list[str] = []

        def __init__(self, **kwargs: Any) -> None:
            for key, value in kwargs.items():
                setattr(self, key, value)

        def to_dict(self) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for key, value in self.__dict__.items():
                if not key.startswith("_"):
                    out[key] = value
            out["model_type"] = self.model_type
            return out

        def to_json_string(self) -> str:
            return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

        def save_pretrained(self, save_directory: str | Path, **kwargs: Any) -> None:
            out_dir = Path(save_directory)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "config.json").write_text(self.to_json_string(), encoding="utf-8")

        @classmethod
        def from_pretrained(cls, pretrained_model_name_or_path: str | Path, **kwargs: Any):
            path = Path(pretrained_model_name_or_path)
            if path.is_dir():
                path = path / "config.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            data.pop("model_type", None)
            data.update(kwargs)
            return cls(**data)


class CounterpointQwen3_8Config(_BasePretrainedConfig):
    """Configuration class for Counterpoint Neural VM upcycled from Qwen3.8-27B (qwen3_5_text)."""

    model_type = "counterpoint_qwen3_8"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        # Qwen3.8-27B (qwen3_5_text) backbone defaults
        vocab_size: int = 248320,
        hidden_size: int = 5120,
        intermediate_size: int = 17408,
        num_attention_heads: int = 24,
        num_key_value_heads: int = 4,
        head_dim: int = 256,
        partial_rotary_factor: float = 0.25,
        rope_theta: float = 10000000.0,
        attn_output_gate: bool = True,
        output_gate_type: str = "swish",
        linear_num_key_heads: int = 16,
        linear_num_value_heads: int = 48,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int = 128,
        linear_conv_kernel_dim: int = 4,
        rms_norm_eps: float = 1e-6,
        tie_word_embeddings: bool = False,
        max_position_embeddings: int = 262144,
        bos_token_id: int = 248044,
        eos_token_id: int = 248044,
        pad_token_id: int | None = None,
        initializer_range: float = 0.02,
        attention_dropout: float = 0.0,
        use_cache: bool = True,
        # Counterpoint Neural VM fields
        num_cores: int = 8,
        max_ticks: int = 32,
        kv_write_ticks: list[int] | None = None,
        tick_lora_rank: int = 64,
        program_conditioned_lora: bool = False,
        h0_recall_init: float = 0.02,
        num_sink_tokens: int = 2,
        signed_beta: bool = True,
        scheduler_hidden_dim: int = 512,
        scheduler_tick_embed_dim: int = 64,
        min_ticks: int = 4,
        min_global_tick: int = 0,
        halt_bias: float = -2.0,
        compute_cost_coef: float = 0.001,
        local_cost: float = 0.5,
        global_cost: float = 0.8,
        refine_cost: float = 0.5,
        price_conditioned: bool = True,
        price_sample_max: float = 0.05,
        use_residual_norm: bool = True,
        balance_bias_rate: float = 0.03,
        balance_bias_decay: float = 0.999,
        min_op_share: float = 0.15,
        default_compute_price: float = 0.0,
        scheduler_temperature: float = 1.0,
        gumbel_noise_std: float = 0.25,
        entropy_floor: float = 0.0,
        entropy_coef: float = 0.0,
        local_chunk_size: int = 64,
        **kwargs: Any,
    ) -> None:
        if output_gate_type not in ("swish", "sigmoid"):
            raise ValueError(f"output_gate_type must be 'swish' or 'sigmoid', got {output_gate_type!r}")
        if num_attention_heads < 1 or num_key_value_heads < 1:
            raise ValueError("num_attention_heads and num_key_value_heads must be positive")
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if linear_num_value_heads % linear_num_key_heads != 0:
            raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")
        if head_dim < 2 or head_dim % 2 != 0:
            raise ValueError("head_dim must be positive and even")
        rotary_dim = int(head_dim * partial_rotary_factor)
        if rotary_dim < 2 or rotary_dim % 2 != 0:
            raise ValueError(
                f"int(head_dim * partial_rotary_factor) must be >= 2 and even, got {rotary_dim}"
            )
        if num_cores < 1 or max_ticks < 1:
            raise ValueError("num_cores and max_ticks must be positive")
        if min_ticks < 0 or min_global_tick < 0:
            raise ValueError("min_ticks and min_global_tick must be non-negative")
        if scheduler_temperature <= 0.0:
            raise ValueError("scheduler_temperature must be positive")

        if kv_write_ticks is None:
            ticks_per_core = max_ticks // num_cores
            if ticks_per_core >= 2:
                resolved_kv_write_ticks = [c * ticks_per_core + 1 for c in range(num_cores)]
            else:
                stride = max(ticks_per_core, 1)
                resolved_kv_write_ticks = [
                    c * stride for c in range(min(num_cores, max_ticks))
                ]
        else:
            resolved_kv_write_ticks = [int(t) for t in kv_write_ticks]
            if resolved_kv_write_ticks and resolved_kv_write_ticks != sorted(set(resolved_kv_write_ticks)):
                raise ValueError("kv_write_ticks must be strictly increasing unique tick indices")
            if any(t < 0 for t in resolved_kv_write_ticks):
                raise ValueError("kv_write_ticks entries must be non-negative")

        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.partial_rotary_factor = float(partial_rotary_factor)
        self.rope_theta = float(rope_theta)
        self.attn_output_gate = bool(attn_output_gate)
        self.output_gate_type = output_gate_type
        self.linear_num_key_heads = int(linear_num_key_heads)
        self.linear_num_value_heads = int(linear_num_value_heads)
        self.linear_key_head_dim = int(linear_key_head_dim)
        self.linear_value_head_dim = int(linear_value_head_dim)
        self.linear_conv_kernel_dim = int(linear_conv_kernel_dim)
        self.rms_norm_eps = float(rms_norm_eps)
        self.max_position_embeddings = int(max_position_embeddings)
        self.initializer_range = float(initializer_range)
        self.attention_dropout = float(attention_dropout)
        self.use_cache = bool(use_cache)

        self.num_cores = int(num_cores)
        self.max_ticks = int(max_ticks)
        self.kv_write_ticks = resolved_kv_write_ticks
        self.tick_lora_rank = int(tick_lora_rank)
        self.program_conditioned_lora = bool(program_conditioned_lora)
        self.h0_recall_init = float(h0_recall_init)
        self.num_sink_tokens = int(num_sink_tokens)
        self.signed_beta = bool(signed_beta)
        self.scheduler_hidden_dim = int(scheduler_hidden_dim)
        self.scheduler_tick_embed_dim = int(scheduler_tick_embed_dim)
        self.min_ticks = int(min_ticks)
        self.min_global_tick = int(min_global_tick)
        self.halt_bias = float(halt_bias)
        self.compute_cost_coef = float(compute_cost_coef)
        self.local_cost = float(local_cost)
        self.global_cost = float(global_cost)
        self.refine_cost = float(refine_cost)
        self.price_conditioned = bool(price_conditioned)
        self.price_sample_max = float(price_sample_max)
        self.use_residual_norm = bool(use_residual_norm)
        self.balance_bias_rate = float(balance_bias_rate)
        self.balance_bias_decay = float(balance_bias_decay)
        self.min_op_share = float(min_op_share)
        self.default_compute_price = float(default_compute_price)
        self.scheduler_temperature = float(scheduler_temperature)
        self.gumbel_noise_std = float(gumbel_noise_std)
        self.entropy_floor = float(entropy_floor)
        self.entropy_coef = float(entropy_coef)
        self.local_chunk_size = int(local_chunk_size)

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        # Ensure tie_word_embeddings is always set even on minimal fallback
        self.tie_word_embeddings = bool(tie_word_embeddings)
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id


__all__ = ["CounterpointQwen3_8Config"]
