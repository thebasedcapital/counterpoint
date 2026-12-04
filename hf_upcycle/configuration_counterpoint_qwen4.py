"""HuggingFace configuration for the Counterpoint-Qwen4 Neural Virtual Machine."""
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


class CounterpointQwen4Config(_BasePretrainedConfig):
    """Configuration class for Counterpoint continuous-ODE Neural VM upcycled from Qwen4-35B-A3B."""

    model_type = "counterpoint_qwen4"
    keys_to_ignore_at_inference = ["past_key_values"]
    ignore_keys_at_rope_validation = {"mrope_section", "mrope_interleaved"}

    def __init__(
        self,
        # Qwen4-35B-A3B text backbone defaults
        vocab_size: int = 248320,
        hidden_size: int = 2048,
        num_hidden_layers: int = 40,
        hc_count: int = 4,
        hc_lowrank: int = 256,
        head_dim: int = 256,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 2,
        partial_rotary_factor: float = 0.25,
        rope_theta: float = 10000000.0,
        rope_parameters: dict[str, Any] | None = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        output_gate_type: str = "sigmoid",
        hidden_act: str = "silu",
        indexer_n_heads: int = 4,
        indexer_kv_heads: int = 1,
        indexer_head_dim: int = 128,
        indexer_budget: int = 2048,
        indexer_compress_ratio: int = 4,
        linear_num_key_heads: int = 16,
        linear_num_value_heads: int = 32,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int = 128,
        linear_conv_kernel_dim: int = 4,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        moe_intermediate_size: int = 512,
        shared_expert_intermediate_size: int = 512,
        norm_topk_prob: bool = True,
        router_aux_loss_coef: float = 0.001,
        output_router_logits: bool = False,
        full_attention_interval: int = 4,
        layer_types: list[str] | None = None,
        rms_norm_eps: float = 1e-6,
        max_position_embeddings: int = 1048576,
        initializer_range: float = 0.02,
        bos_token_id: int = 248044,
        eos_token_id: int = 248044,
        pad_token_id: int | None = None,
        use_cache: bool = True,
        tie_word_embeddings: bool = False,
        # Counterpoint continuous-ODE VM fields
        num_cores: int = 4,
        max_ticks: int = 16,
        core_schedule: list[int] | None = None,
        lora_rank: int = 16,
        lora_alpha: float = 16.0,
        use_per_tick_lora: bool = True,
        kv_write_ticks: list[int] | None = None,
        continuous_depth: bool = True,
        ode_step_scaling: bool = True,
        h0_spring_k: float = 0.0,
        loopcd_omega: float = 0.0,
        price_conditioned: bool = True,
        scheduler_hidden_dim: int = 256,
        scheduler_tick_embed_dim: int = 64,
        num_fourier_freqs: int = 12,
        decoupled_op_clocks: bool = True,
        min_ticks: int = 2,
        min_global_tick: int = 0,
        halt_bias: float = -2.0,
        compute_cost_coef: float = 0.001,
        local_cost: float = 0.5,
        global_cost: float = 0.8,
        refine_cost: float = 0.5,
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
        if output_gate_type not in ("sigmoid", "silu"):
            raise ValueError(f"output_gate_type must be 'sigmoid' or 'silu', got {output_gate_type!r}")
        if hc_count <= 1:
            raise ValueError(f"hc_count must be > 1, got {hc_count}")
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
        if rotary_dim > indexer_head_dim:
            raise ValueError(
                f"rotary_dim ({rotary_dim}) must fit inside indexer_head_dim ({indexer_head_dim})"
            )
        if indexer_kv_heads != 1:
            raise ValueError(f"Qwen4 QSA requires indexer_kv_heads == 1, got {indexer_kv_heads}")
        if indexer_budget <= 0 or indexer_compress_ratio <= 0 or indexer_budget % indexer_compress_ratio != 0:
            raise ValueError(
                f"indexer_budget ({indexer_budget}) must be positive and divisible by "
                f"indexer_compress_ratio ({indexer_compress_ratio})"
            )
        if num_experts < 1 or not (1 <= num_experts_per_tok <= num_experts):
            raise ValueError(
                f"num_experts_per_tok ({num_experts_per_tok}) must be in [1, num_experts ({num_experts})]"
            )
        if num_cores < 1 or max_ticks < 1:
            raise ValueError("num_cores and max_ticks must be positive")
        if min_ticks < 0 or min_global_tick < 0:
            raise ValueError("min_ticks and min_global_tick must be non-negative")
        if h0_spring_k < 0.0:
            raise ValueError("h0_spring_k must be non-negative")
        if scheduler_temperature <= 0.0:
            raise ValueError("scheduler_temperature must be positive")
        if lora_rank < 0:
            raise ValueError("lora_rank must be non-negative")

        if core_schedule is not None:
            resolved_core_schedule = [int(c) for c in core_schedule]
            if not resolved_core_schedule:
                raise ValueError("core_schedule must be non-empty when provided")
            if any(c < 0 or c >= num_cores for c in resolved_core_schedule):
                raise ValueError(f"core_schedule entries must be in [0, {num_cores - 1}]")
        else:
            resolved_core_schedule = None

        if kv_write_ticks is None:
            ticks_per_core = max_ticks // num_cores
            stride = max(ticks_per_core, 1)
            resolved_kv_write_ticks = [c * stride for c in range(min(num_cores, max_ticks))]
        else:
            resolved_kv_write_ticks = [int(t) for t in kv_write_ticks]
            if resolved_kv_write_ticks and resolved_kv_write_ticks != sorted(set(resolved_kv_write_ticks)):
                raise ValueError("kv_write_ticks must be strictly increasing unique tick indices")
            if any(t < 0 for t in resolved_kv_write_ticks):
                raise ValueError("kv_write_ticks entries must be non-negative")

        if rope_parameters is None:
            resolved_rope_params: dict[str, Any] = {
                "rope_type": "default",
                "rope_theta": float(rope_theta),
                "partial_rotary_factor": float(partial_rotary_factor),
            }
        else:
            resolved_rope_params = dict(rope_parameters)

        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.hc_count = int(hc_count)
        self.hc_lowrank = int(hc_lowrank)
        self.head_dim = int(head_dim)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.partial_rotary_factor = float(partial_rotary_factor)
        self.rope_theta = float(rope_theta)
        self.rope_parameters = resolved_rope_params
        self.attention_bias = bool(attention_bias)
        self.attention_dropout = float(attention_dropout)
        self.output_gate_type = output_gate_type
        self.hidden_act = hidden_act
        self.indexer_n_heads = int(indexer_n_heads)
        self.indexer_kv_heads = int(indexer_kv_heads)
        self.indexer_head_dim = int(indexer_head_dim)
        self.indexer_budget = int(indexer_budget)
        self.indexer_compress_ratio = int(indexer_compress_ratio)
        self.linear_num_key_heads = int(linear_num_key_heads)
        self.linear_num_value_heads = int(linear_num_value_heads)
        self.linear_key_head_dim = int(linear_key_head_dim)
        self.linear_value_head_dim = int(linear_value_head_dim)
        self.linear_conv_kernel_dim = int(linear_conv_kernel_dim)
        self.num_experts = int(num_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.shared_expert_intermediate_size = int(shared_expert_intermediate_size)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.router_aux_loss_coef = float(router_aux_loss_coef)
        self.output_router_logits = bool(output_router_logits)
        self.full_attention_interval = int(full_attention_interval)
        self.layer_types = list(layer_types) if layer_types is not None else None
        self.rms_norm_eps = float(rms_norm_eps)
        self.max_position_embeddings = int(max_position_embeddings)
        self.initializer_range = float(initializer_range)
        self.use_cache = bool(use_cache)

        self.num_cores = int(num_cores)
        self.max_ticks = int(max_ticks)
        self.core_schedule = resolved_core_schedule
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.use_per_tick_lora = bool(use_per_tick_lora)
        self.kv_write_ticks = resolved_kv_write_ticks
        self.continuous_depth = bool(continuous_depth)
        self.ode_step_scaling = bool(ode_step_scaling)
        self.h0_spring_k = float(h0_spring_k)
        self.loopcd_omega = float(loopcd_omega)
        self.price_conditioned = bool(price_conditioned)
        self.scheduler_hidden_dim = int(scheduler_hidden_dim)
        self.scheduler_tick_embed_dim = int(scheduler_tick_embed_dim)
        self.num_fourier_freqs = int(num_fourier_freqs)
        self.decoupled_op_clocks = bool(decoupled_op_clocks)
        self.min_ticks = int(min_ticks)
        self.min_global_tick = int(min_global_tick)
        self.halt_bias = float(halt_bias)
        self.compute_cost_coef = float(compute_cost_coef)
        self.local_cost = float(local_cost)
        self.global_cost = float(global_cost)
        self.refine_cost = float(refine_cost)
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
        self.tie_word_embeddings = bool(tie_word_embeddings)
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id

    @classmethod
    def from_qwen4_config(
        cls,
        raw_cfg: dict[str, Any] | str | Path,
        *,
        num_cores: int = 4,
        max_ticks: int = 16,
        lora_rank: int = 16,
        **kwargs: Any,
    ) -> "CounterpointQwen4Config":
        """Build a `CounterpointQwen4Config` from a raw Qwen4 HuggingFace config dict (or path)."""
        if isinstance(raw_cfg, (str, Path)):
            raw_dict = json.loads(Path(raw_cfg).read_text(encoding="utf-8"))
        else:
            raw_dict = dict(raw_cfg)

        text_cfg = dict(raw_dict.get("text_config", raw_dict))
        rope_params = dict(text_cfg.get("rope_parameters") or {})
        rope_theta = float(text_cfg.get("rope_theta", rope_params.get("rope_theta", 10000000.0)))
        partial_rotary_factor = float(
            text_cfg.get("partial_rotary_factor", rope_params.get("partial_rotary_factor", 0.25))
        )
        tie_word_embeddings = bool(
            text_cfg.get("tie_word_embeddings", raw_dict.get("tie_word_embeddings", False))
        )

        init_kwargs: dict[str, Any] = {
            "vocab_size": text_cfg.get("vocab_size", 248320),
            "hidden_size": text_cfg.get("hidden_size", 2048),
            "num_hidden_layers": text_cfg.get("num_hidden_layers", 40),
            "hc_count": text_cfg.get("hc_count", 4),
            "hc_lowrank": text_cfg.get("hc_lowrank", 256),
            "head_dim": text_cfg.get("head_dim", 256),
            "num_attention_heads": text_cfg.get("num_attention_heads", 16),
            "num_key_value_heads": text_cfg.get("num_key_value_heads", 2),
            "partial_rotary_factor": partial_rotary_factor,
            "rope_theta": rope_theta,
            "rope_parameters": rope_params or None,
            "attention_bias": text_cfg.get("attention_bias", False),
            "attention_dropout": text_cfg.get("attention_dropout", 0.0),
            "output_gate_type": text_cfg.get("output_gate_type", "sigmoid"),
            "hidden_act": text_cfg.get("hidden_act", "silu"),
            "indexer_n_heads": text_cfg.get("indexer_n_heads", 4),
            "indexer_kv_heads": text_cfg.get("indexer_kv_heads", 1),
            "indexer_head_dim": text_cfg.get("indexer_head_dim", 128),
            "indexer_budget": text_cfg.get("indexer_budget", 2048),
            "indexer_compress_ratio": text_cfg.get("indexer_compress_ratio", 4),
            "linear_num_key_heads": text_cfg.get("linear_num_key_heads", 16),
            "linear_num_value_heads": text_cfg.get("linear_num_value_heads", 32),
            "linear_key_head_dim": text_cfg.get("linear_key_head_dim", 128),
            "linear_value_head_dim": text_cfg.get("linear_value_head_dim", 128),
            "linear_conv_kernel_dim": text_cfg.get("linear_conv_kernel_dim", 4),
            "num_experts": text_cfg.get("num_experts", 256),
            "num_experts_per_tok": text_cfg.get("num_experts_per_tok", 8),
            "moe_intermediate_size": text_cfg.get("moe_intermediate_size", 512),
            "shared_expert_intermediate_size": text_cfg.get("shared_expert_intermediate_size", 512),
            "norm_topk_prob": text_cfg.get("norm_topk_prob", True),
            "router_aux_loss_coef": text_cfg.get("router_aux_loss_coef", 0.001),
            "output_router_logits": text_cfg.get("output_router_logits", False),
            "full_attention_interval": text_cfg.get("full_attention_interval", 4),
            "layer_types": text_cfg.get("layer_types", None),
            "rms_norm_eps": text_cfg.get("rms_norm_eps", 1e-6),
            "max_position_embeddings": text_cfg.get("max_position_embeddings", 1048576),
            "initializer_range": text_cfg.get("initializer_range", 0.02),
            "bos_token_id": text_cfg.get("bos_token_id", 248044),
            "eos_token_id": text_cfg.get("eos_token_id", 248044),
            "pad_token_id": text_cfg.get("pad_token_id", None),
            "use_cache": text_cfg.get("use_cache", True),
            "tie_word_embeddings": tie_word_embeddings,
            "num_cores": num_cores,
            "max_ticks": max_ticks,
            "lora_rank": lora_rank,
        }
        init_kwargs.update(kwargs)
        return cls(**init_kwargs)


__all__ = ["CounterpointQwen4Config"]
