"""Validated configuration dataclasses for Counterpoint v3 and its Transformer control."""
from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class OperatorConfig:
    # LOCAL (Gated DeltaNet)
    local_heads: int = 6
    local_key_head_dim: int = 64
    local_value_head_dim: int = 64
    local_conv_kernel: int = 4
    local_alpha_bias: float = 3.0
    local_beta_bias: float = -1.5
    local_chunk_size: int = 64
    use_triton_wy: bool = True
    signed_beta: bool = False  # True => beta = 2 * sigmoid(b) in (0, 2) for negative Householder eigenvalues
    enhanced_local: bool = False  # True => EnhancedGatedDeltaNetOp (OSDN key scaling + GDN-2 write gate + conv skip)
    delta_steps: int = 1  # 1 = standard GDN; 2 = DeltaProduct rank-2 Householder update per token
    conv_skip: bool = True  # short-conv residual bypass when enhanced_local=True
    # GLOBAL (GQA/MQA + RoPE + QK-Norm + Output Gate + optional Persistent K-Bank KV + Hymba sinks)
    num_heads: int = 6
    num_kv_heads: int = 2
    head_dim: int = 64
    rope_theta: float = 10000.0
    global_output_gate: bool = True
    num_sink_tokens: int = 0  # Hymba-style learnable sink KV tokens (0 disables)
    # Empty tuple => per-tick KV; e.g. (1, 4) => persistent 2-bank KV written only at ticks 1 & 4
    kv_write_ticks: tuple[int, ...] = ()
    # MLA (DeepSeek-style Multi-Head Latent Attention with decoupled RoPE)
    use_mla: bool = False
    mla_kv_latent_dim: int = 48
    mla_rope_head_dim: int = 16
    # REFINE (SwiGLU)
    refine_hidden_dim: int = 1536
    # Shared
    rms_eps: float = 1e-6
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.kv_write_ticks, list):
            object.__setattr__(self, "kv_write_ticks", tuple(int(t) for t in self.kv_write_ticks))
        if self.local_heads < 1 or self.local_key_head_dim < 1 or self.local_value_head_dim < 1:
            raise ValueError("local operator head dimensions must be positive")
        if self.local_conv_kernel < 1 or self.local_chunk_size < 1:
            raise ValueError("local conv kernel and chunk size must be positive")
        if self.num_heads < 1 or self.num_kv_heads < 1 or self.head_dim < 2 or self.head_dim % 2 != 0:
            raise ValueError("global head_dim must be even and head counts positive")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.kv_write_ticks and list(self.kv_write_ticks) != sorted(set(self.kv_write_ticks)):
            raise ValueError("kv_write_ticks must be strictly increasing unique tick indices")
        if any(t < 0 for t in self.kv_write_ticks):
            raise ValueError("kv_write_ticks entries must be non-negative")
        if self.use_mla:
            if self.mla_kv_latent_dim < 1:
                raise ValueError("mla_kv_latent_dim must be positive when use_mla is True")
            if not (2 <= self.mla_rope_head_dim < self.head_dim) or self.mla_rope_head_dim % 2 != 0:
                raise ValueError("mla_rope_head_dim must be even and satisfy 2 <= mla_rope_head_dim < head_dim")
        if self.refine_hidden_dim < 1:
            raise ValueError("refine_hidden_dim must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True)
class SchedulerConfig:
    hidden_dim: int = 192
    tick_embed_dim: int = 32
    temperature: float = 1.0
    gumbel_noise_std: float = 0.25
    min_ticks: int = 1
    min_global_tick: int = 0
    halt_bias: float = -2.0
    # Differentiable expected compute cost weights (COMMIT cost is 0.0)
    compute_cost_coef: float = 0.005
    local_cost: float = 0.7
    global_cost: float = 1.0
    refine_cost: float = 0.5
    # Price-conditioned elastic test-time compute dial
    price_conditioned: bool = False
    price_sample_max: float = 0.0
    # Fixed-point residual convergence feature log(||delta_{t-1}|| / ||h_t||)
    use_residual_norm: bool = False
    # Decoupled clock-blind halting head: COMMIT reads ONLY (h, h-h0, price, residual_ratio)
    # with zero access to tick_embed, exec_counts, or remaining budget so halting generalizes OOD.
    state_only_halt: bool = False
    # Auxiliary-loss-free DeepSeek-V3-style selection balance bias (0 disables)
    balance_bias_rate: float = 0.002
    balance_bias_decay: float = 0.999
    min_op_share: float = 0.08
    # Small entropy floor safeguard (0 disables)
    entropy_floor: float = 0.0
    entropy_coef: float = 0.0
    # MoLo/LiFT continuous depth coordinate s in (0, 1] + optional decoupled per-op clocks
    continuous_depth: bool = False
    decoupled_op_clocks: bool = False

    def __post_init__(self) -> None:
        if self.hidden_dim < 1 or self.tick_embed_dim < 1:
            raise ValueError("scheduler hidden_dim and tick_embed_dim must be positive")
        if self.temperature <= 0:
            raise ValueError("scheduler temperature must be positive")
        if self.gumbel_noise_std < 0:
            raise ValueError("gumbel_noise_std must be non-negative")
        if self.min_ticks < 0 or self.min_global_tick < 0:
            raise ValueError("min_ticks and min_global_tick must be non-negative")
        if min(self.compute_cost_coef, self.local_cost, self.global_cost, self.refine_cost,
               self.price_sample_max, self.balance_bias_rate, self.entropy_floor, self.entropy_coef) < 0:
            raise ValueError("scheduler coefficients and costs must be non-negative")


@dataclass(frozen=True)
class CounterpointConfig:
    vocab_size: int = 50304
    d_model: int = 384
    max_seq_len: int = 512
    max_ticks: int = 8
    num_cores: int = 1  # >1 => multi-core VM (e.g. 2 cores sharing hardware across ticks within each core)
    max_train_ticks_min: int = 0  # 0 = fixed max_ticks; >0 = sample ticks in [min, max_ticks]
    tie_embeddings: bool = True
    embed_rank: int = 0
    tick_lora_rank: int = 0
    program_conditioned_lora: bool = False
    h0_recall_init: float = 0.0  # >0 => learnable per-tick h0 input recall anchoring multi-tick trajectories
    use_taps: bool = False  # True => TAPS progress-vs-fluctuation online step scaling (arXiv:2609.36653)
    safebridge_kl_coef: float = 0.0  # >0 => SafeBridge cross-budget KL consistency (arXiv:2610.10625)
    # MoLo / LiFT continuous-depth & flow-trajectory options (all opt-in, default off)
    continuous_depth: bool = False  # Fourier depth s in (0, 1] replacing discrete clamped tick lookup
    ode_step_scaling: bool = False  # Scale residual delta by (ds * max_ticks) for grid-invariant ODE integration
    molo_h0_reinject: bool = False  # MoLo Eq. 6 style Norm(h) + h0_anchor reinjection on every tick > 0
    decoupled_op_clocks: bool = False  # Track continuous per-operator clocks (s_L, s_G, s_R)
    random_depth_grid: bool = False  # Sample Dirichlet-warped sorted depth grids during training
    depth_grid_alpha: float = 4.0  # Dirichlet concentration for random depth step spacings
    depth_grid_k_min: int = 0  # Min random grid steps (0 => use max_train_ticks_min or max_ticks)
    depth_grid_k_max: int = 0  # Max random grid steps (0 => use max_ticks)
    lift_ce_coef: float = 0.0  # >0 => Discrete LiFT-CE probability-geodesic path supervision along s in (0,1)
    lift_ce_anchor_coef: float = 0.1  # Anchor CE weight on tick-0 readout (MoLo Eq. 7 lambda)
    # PENNe-inspired architectural & systems upgrades (all opt-in, default off)
    h0_spring_k: float = 0.0  # >0 => linear restoring spring toward h0: h_{k+1} = h_k + eta_ode * (delta - k*(h_k - h0))
    implicit_adjoint_tail_ticks: int = 0  # >0 => no-grad prefix ticks + backprop through last m ticks during training
    implicit_adjoint_neumann: bool = True  # Diagonal Neumann curvature scaling 1/(1-alpha) in [0.5, 4.0] when tail_ticks > 0
    init_std: float = 0.02
    operators: OperatorConfig = field(default_factory=OperatorConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)

    def __post_init__(self) -> None:
        if self.vocab_size < 1 or self.d_model < 2 or self.max_seq_len < 1 or self.max_ticks < 1:
            raise ValueError("vocab_size, d_model, max_seq_len, and max_ticks must be positive")
        if self.scheduler.min_ticks >= self.max_ticks:
            raise ValueError("scheduler.min_ticks must be smaller than max_ticks")
        if self.embed_rank < 0 or self.tick_lora_rank < 0 or self.max_train_ticks_min < 0:
            raise ValueError("embed_rank, tick_lora_rank, and max_train_ticks_min must be non-negative")
        if self.max_train_ticks_min > self.max_ticks:
            raise ValueError("max_train_ticks_min cannot exceed max_ticks")
        if self.h0_spring_k < 0.0:
            raise ValueError("h0_spring_k must be non-negative")
        if self.implicit_adjoint_tail_ticks < 0:
            raise ValueError("implicit_adjoint_tail_ticks must be non-negative")
        if self.operators.kv_write_ticks and self.operators.kv_write_ticks[0] > self.scheduler.min_global_tick:
            raise ValueError("scheduler.min_global_tick must be >= operators.kv_write_ticks[0]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CounterpointConfig":
        data = dict(raw or {})
        ops = _build(OperatorConfig, data.pop("operators", None))
        sched = _build(SchedulerConfig, data.pop("scheduler", None))
        return _build(cls, {**data, "operators": ops, "scheduler": sched})


@dataclass(frozen=True)
class ControlTransformerConfig:
    vocab_size: int = 50304
    d_model: int = 384
    n_layers: int = 6
    num_heads: int = 6
    num_kv_heads: int = 3
    head_dim: int = 64
    ffn_hidden_dim: int = 1024
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    rms_eps: float = 1e-6
    dropout: float = 0.0
    tie_embeddings: bool = True
    embed_rank: int = 0
    qk_norm: bool = True
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.n_layers < 1 or self.d_model < 2 or self.vocab_size < 1:
            raise ValueError("n_layers, d_model, vocab_size must be positive")
        if self.num_heads * self.head_dim != self.d_model:
            raise ValueError("num_heads * head_dim must equal d_model for ControlTransformer")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ControlTransformerConfig":
        return _build(cls, raw)


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 7
    batch_size: int = 8
    grad_accum: int = 1
    seq_len: int = 512
    steps: int = 2000
    eval_batches: int = 64
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_steps: int = 100
    log_every: int = 100
    dtype: str = "float16"
    data_path: str = "/home/dell/data/counterpoint/dclm_part0_12m.bin"
    out_dir: str = "runs/default"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "counterpoint_vs_transformer"
    counterpoint: CounterpointConfig = field(default_factory=CounterpointConfig)
    control: ControlTransformerConfig = field(default_factory=ControlTransformerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(
            name=raw.get("name", "counterpoint_vs_transformer"),
            counterpoint=CounterpointConfig.from_dict(raw.get("counterpoint", {})),
            control=ControlTransformerConfig.from_dict(raw.get("control", {})),
            train=_build(TrainConfig, raw.get("train", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build(cls: type, raw: dict[str, Any] | None):
    if raw is None:
        return cls()
    if isinstance(raw, cls):
        return raw
    valid = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - valid
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**raw)
