"""HuggingFace-compatible Counterpoint Neural VM package for Qwen3.8-27B and siblings."""
from __future__ import annotations

from .configuration_counterpoint_qwen3_8 import CounterpointQwen3_8Config
from .modeling_counterpoint_qwen3_8 import (
    CausalInstructionScheduler,
    CounterpointQwen3_8ForCausalLM,
    CounterpointQwenCache,
    CounterpointQwenCausalLMOutput,
    GlobalCache,
    LocalCache,
    Qwen3_8GlobalAttnOp,
    Qwen3_8LocalGDNOp,
    Qwen3_8RefineOp,
    QwenRMSNormGated,
    QwenZeroCenteredRMSNorm,
    TickProgramModulator,
)

try:
    from transformers import AutoConfig, AutoModelForCausalLM

    AutoConfig.register(CounterpointQwen3_8Config.model_type, CounterpointQwen3_8Config, exist_ok=True)
    AutoModelForCausalLM.register(
        CounterpointQwen3_8Config, CounterpointQwen3_8ForCausalLM, exist_ok=True
    )
except Exception:
    pass

__all__ = [
    "CausalInstructionScheduler",
    "CounterpointQwen3_8Config",
    "CounterpointQwen3_8ForCausalLM",
    "CounterpointQwenCache",
    "CounterpointQwenCausalLMOutput",
    "GlobalCache",
    "LocalCache",
    "Qwen3_8GlobalAttnOp",
    "Qwen3_8LocalGDNOp",
    "Qwen3_8RefineOp",
    "QwenRMSNormGated",
    "QwenZeroCenteredRMSNorm",
    "TickProgramModulator",
]
