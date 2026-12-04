"""HuggingFace-compatible Counterpoint Neural VM package for Qwen3.8-27B and Qwen4-35B-A3B."""
from __future__ import annotations

from .configuration_counterpoint_qwen3_8 import CounterpointQwen3_8Config
from .configuration_counterpoint_qwen4 import CounterpointQwen4Config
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
from .modeling_counterpoint_qwen4 import (
    QWEN4_NATIVE_RHYTHM,
    ContinuousDepthScale,
    CounterpointQwen4Cache,
    CounterpointQwen4CausalLMOutput,
    CounterpointQwen4ForCausalLM,
    FourierDepthFeatures,
    HyperConnection,
    PerTickLoRA,
    Qwen4CausalScheduler,
    Qwen4Experts,
    Qwen4GlobalAttnOp,
    Qwen4LocalGDNOp,
    Qwen4MLP,
    Qwen4QSAIndexer,
    Qwen4RefineMoEOp,
    Qwen4RMSNorm,
    Qwen4RMSNormGated,
    Qwen4TopKRouter,
    Qwen4VMCore,
    SchedulerDecision,
    qwen4_rhythm_schedule,
    seed_rhythm_schedule,
)
from .fold_qwen4 import (
    fold_qwen4_to_counterpoint,
    pack_int4_g64,
    plan_qwen4_conversion,
    unpack_int4_g64,
)

try:
    from transformers import AutoConfig, AutoModelForCausalLM

    AutoConfig.register(CounterpointQwen3_8Config.model_type, CounterpointQwen3_8Config, exist_ok=True)
    AutoModelForCausalLM.register(
        CounterpointQwen3_8Config, CounterpointQwen3_8ForCausalLM, exist_ok=True
    )
    AutoConfig.register(CounterpointQwen4Config.model_type, CounterpointQwen4Config, exist_ok=True)
    AutoModelForCausalLM.register(
        CounterpointQwen4Config, CounterpointQwen4ForCausalLM, exist_ok=True
    )
except Exception:
    pass

__all__ = [
    # Qwen3.8 exports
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
    # Qwen4 exports
    "ContinuousDepthScale",
    "CounterpointQwen4Cache",
    "CounterpointQwen4CausalLMOutput",
    "CounterpointQwen4Config",
    "CounterpointQwen4ForCausalLM",
    "FourierDepthFeatures",
    "HyperConnection",
    "PerTickLoRA",
    "QWEN4_NATIVE_RHYTHM",
    "Qwen4CausalScheduler",
    "Qwen4Experts",
    "Qwen4GlobalAttnOp",
    "Qwen4LocalGDNOp",
    "Qwen4MLP",
    "Qwen4QSAIndexer",
    "Qwen4RMSNorm",
    "Qwen4RMSNormGated",
    "Qwen4RefineMoEOp",
    "Qwen4TopKRouter",
    "Qwen4VMCore",
    "SchedulerDecision",
    "fold_qwen4_to_counterpoint",
    "pack_int4_g64",
    "plan_qwen4_conversion",
    "qwen4_rhythm_schedule",
    "seed_rhythm_schedule",
    "unpack_int4_g64",
]
