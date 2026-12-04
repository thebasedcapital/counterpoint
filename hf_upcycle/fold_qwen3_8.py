"""Memory-efficient streaming SVD-folding converter: Qwen3.8-27B (qwen3_5_text) -> Counterpoint-Qwen3.8-VM.

Streams donor weights shard-by-shard from either a local HuggingFace directory or a Hub repo ID,
loading ONLY one core's donor layers at a time via `safetensors.safe_open(..., framework="pt", device="cpu")`
so folding a 55.6 GB Qwen3.8-27B checkpoint peaks at < 12 GB host RAM with zero GPU VRAM required.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Iterable

import torch
from safetensors import safe_open
from safetensors.torch import save_file

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hf_upcycle.configuration_counterpoint_qwen3_8 import CounterpointQwen3_8Config  # noqa: E402
from hf_upcycle.modeling_counterpoint_qwen3_8 import (  # noqa: E402
    CausalInstructionScheduler,
    default_rhythm_schedule,
)


DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
)

LOCAL_TENSOR_NAMES = (
    "linear_attn.in_proj_qkv.weight",
    "linear_attn.in_proj_z.weight",
    "linear_attn.in_proj_a.weight",
    "linear_attn.in_proj_b.weight",
    "linear_attn.conv1d.weight",
    "linear_attn.A_log",
    "linear_attn.dt_bias",
    "linear_attn.norm.weight",
    "linear_attn.out_proj.weight",
)

GLOBAL_TENSOR_NAMES = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
)

REFINE_TENSOR_NAMES = (
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)


class _DonorSourceReader:
    """Streams individual tensor keys from a local or HF Hub safetensors checkpoint."""

    def __init__(self, source: str):
        self.source = source
        local_dir = Path(source)
        self.is_local = local_dir.is_dir()
        self.local_dir = local_dir if self.is_local else None
        self._hub_download = None
        if not self.is_local:
            from huggingface_hub import hf_hub_download

            self._hub_download = hf_hub_download

        config_path = self.get_file("config.json", required=True)
        assert config_path is not None
        self.raw_config: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
        self.text_config: dict[str, Any] = self.raw_config.get("text_config", self.raw_config)

        index_path = self.get_file("model.safetensors.index.json", required=False)
        if index_path is not None:
            index_obj = json.loads(index_path.read_text(encoding="utf-8"))
            self.weight_map: dict[str, str] = dict(index_obj["weight_map"])
        else:
            single_path = self.get_file("model.safetensors", required=True)
            assert single_path is not None
            with safe_open(str(single_path), framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}

        self.prefix = self._detect_prefix(self.weight_map.keys())
        self.lm_head_key = self._detect_lm_head_key(self.weight_map.keys())

    def get_file(self, filename: str, *, required: bool = False) -> Path | None:
        if self.is_local:
            assert self.local_dir is not None
            p = self.local_dir / filename
            if p.is_file():
                return p
            if required:
                raise FileNotFoundError(f"Required file {filename!r} not found in {self.local_dir}")
            return None
        assert self._hub_download is not None
        try:
            resolved = self._hub_download(repo_id=self.source, filename=filename)
            return Path(resolved)
        except Exception as exc:
            if required:
                raise FileNotFoundError(f"Required file {filename!r} not found in HF repo {self.source!r}") from exc
            return None

    @staticmethod
    def _detect_prefix(keys: Iterable[str]) -> str:
        for candidate in ("model.language_model.", "model.", "language_model.model.", ""):
            needle = f"{candidate}layers.0."
            if any(k.startswith(needle) for k in keys):
                return candidate
        raise KeyError("Could not detect Qwen3.5 layer prefix in checkpoint weight_map")

    @staticmethod
    def _detect_lm_head_key(keys: Iterable[str]) -> str | None:
        key_set = set(keys)
        for candidate in (
            "lm_head.weight",
            "model.lm_head.weight",
            "language_model.lm_head.weight",
            "model.language_model.lm_head.weight",
        ):
            if candidate in key_set:
                return candidate
        return None

    def load_keys(self, keys: Iterable[str]) -> dict[str, torch.Tensor]:
        by_shard: dict[str, list[str]] = defaultdict(list)
        for k in keys:
            shard = self.weight_map.get(k)
            if shard is not None:
                by_shard[shard].append(k)

        loaded: dict[str, torch.Tensor] = {}
        for shard_name, shard_keys in by_shard.items():
            shard_path = self.get_file(shard_name, required=True)
            assert shard_path is not None
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for k in shard_keys:
                    loaded[k] = f.get_tensor(k)
        return loaded


def _core_of_tick(tick: int, num_cores: int, max_ticks: int) -> int:
    if num_cores == 1:
        return 0
    ticks_per_core = max(max_ticks // num_cores, 1)
    return min(tick // ticks_per_core, num_cores - 1)


def _donor_layer_for_tick(
    tick: int,
    core_ticks: list[int],
    donor_layers: list[int],
) -> int:
    pos = core_ticks.index(tick)
    idx = min(int(pos * len(donor_layers) / max(len(core_ticks), 1)), len(donor_layers) - 1)
    return donor_layers[idx]


def _average_tensors(tensors: list[torch.Tensor], target_dtype: torch.dtype) -> torch.Tensor:
    acc = torch.zeros_like(tensors[0], dtype=torch.float32, device="cpu")
    for t in tensors:
        acc.add_(t.float())
    acc.div_(float(len(tensors)))
    return acc.to(dtype=target_dtype)


def _compute_svd_modulator_factors(
    residual: torch.Tensor,
    rank: int,
    *,
    svd_device: torch.device,
    svd_scale: float,
    target_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute low-rank residual factors (in_a: [d_model, r], in_b: [r, d_model]) via fp32 randomized SVD."""
    d_model = residual.shape[0]
    r_eff = min(rank, residual.shape[0], residual.shape[1])
    if r_eff <= 0 or float(residual.abs().max().item()) == 0.0:
        return (
            torch.zeros((d_model, rank), dtype=target_dtype),
            torch.zeros((rank, d_model), dtype=target_dtype),
        )

    q = min(r_eff + 8, residual.shape[0], residual.shape[1])
    mat = residual.to(device=svd_device, dtype=torch.float32)
    u, s, _ = torch.svd_lowrank(mat, q=q, niter=2)
    u = u[:, :r_eff]
    s = s[:r_eff]
    s_norm = s / s[0].clamp_min(1e-8)
    scale_vec = torch.sqrt(s_norm) * svd_scale

    a_eff = u * scale_vec.unsqueeze(0)
    b_eff = a_eff.transpose(0, 1)

    in_a = torch.zeros((d_model, rank), dtype=target_dtype)
    in_b = torch.zeros((rank, d_model), dtype=target_dtype)
    in_a[:, :r_eff] = a_eff.to(device="cpu", dtype=target_dtype)
    in_b[:r_eff, :] = b_eff.to(device="cpu", dtype=target_dtype)
    return in_a, in_b


def _build_counterpoint_config(
    raw_cfg: dict[str, Any],
    text_cfg: dict[str, Any],
    *,
    num_cores: int,
    max_ticks: int,
    tick_lora_rank: int,
    dtype_str: str,
    kv_write_ticks: list[int] | None = None,
) -> CounterpointQwen3_8Config:
    vocab_size = int(text_cfg["vocab_size"])
    rope_params = text_cfg.get("rope_parameters") or {}
    partial_rotary_factor = float(
        rope_params.get("partial_rotary_factor", text_cfg.get("partial_rotary_factor", 0.25))
    )
    rope_theta = float(rope_params.get("rope_theta", text_cfg.get("rope_theta", 10000000.0)))
    head_dim = int(text_cfg.get("head_dim", text_cfg["hidden_size"] // text_cfg["num_attention_heads"]))

    bos_id = text_cfg.get("bos_token_id", raw_cfg.get("bos_token_id"))
    eos_id = text_cfg.get("eos_token_id", raw_cfg.get("eos_token_id"))
    pad_id = text_cfg.get("pad_token_id", raw_cfg.get("pad_token_id"))
    if bos_id is None or int(bos_id) >= vocab_size:
        bos_id = min(1, vocab_size - 1)
    if eos_id is None or int(eos_id) >= vocab_size:
        eos_id = min(2, vocab_size - 1)
    if pad_id is not None and int(pad_id) >= vocab_size:
        pad_id = None

    return CounterpointQwen3_8Config(
        vocab_size=vocab_size,
        hidden_size=int(text_cfg["hidden_size"]),
        intermediate_size=int(text_cfg["intermediate_size"]),
        num_attention_heads=int(text_cfg["num_attention_heads"]),
        num_key_value_heads=int(text_cfg["num_key_value_heads"]),
        head_dim=head_dim,
        partial_rotary_factor=partial_rotary_factor,
        rope_theta=rope_theta,
        attn_output_gate=bool(text_cfg.get("attn_output_gate", True)),
        output_gate_type=str(text_cfg.get("output_gate_type", "sigmoid")),
        linear_num_key_heads=int(text_cfg["linear_num_key_heads"]),
        linear_num_value_heads=int(text_cfg["linear_num_value_heads"]),
        linear_key_head_dim=int(text_cfg["linear_key_head_dim"]),
        linear_value_head_dim=int(text_cfg["linear_value_head_dim"]),
        linear_conv_kernel_dim=int(text_cfg.get("linear_conv_kernel_dim", 4)),
        rms_norm_eps=float(text_cfg.get("rms_norm_eps", 1e-6)),
        max_position_embeddings=int(text_cfg.get("max_position_embeddings", 32768)),
        tie_word_embeddings=bool(text_cfg.get("tie_word_embeddings", raw_cfg.get("tie_word_embeddings", False))),
        bos_token_id=int(bos_id),
        eos_token_id=int(eos_id),
        pad_token_id=pad_id,
        num_cores=num_cores,
        max_ticks=max_ticks,
        kv_write_ticks=(
            [int(t) for t in kv_write_ticks]
            if kv_write_ticks is not None
            else [c * max(max_ticks // num_cores, 1) for c in range(num_cores)]
        ),
        min_global_tick=min(int(t) for t in kv_write_ticks) if kv_write_ticks else 0,
        tick_lora_rank=tick_lora_rank,
        dtype=dtype_str,
    )


def _save_safetensors_sharded(
    state_dict: dict[str, torch.Tensor],
    out_dir: Path,
    *,
    max_shard_bytes: int,
) -> None:
    total_bytes = sum(t.numel() * t.element_size() for t in state_dict.values())
    if total_bytes <= max_shard_bytes:
        save_file(state_dict, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
        return

    shards: list[dict[str, torch.Tensor]] = []
    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    for k, v in state_dict.items():
        v_bytes = v.numel() * v.element_size()
        if cur_shard and cur_bytes + v_bytes > max_shard_bytes:
            shards.append(cur_shard)
            cur_shard = {}
            cur_bytes = 0
        cur_shard[k] = v
        cur_bytes += v_bytes
    if cur_shard:
        shards.append(cur_shard)

    n_shards = len(shards)
    weight_map: dict[str, str] = {}
    for idx, shard in enumerate(shards, start=1):
        fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
        save_file(shard, str(out_dir / fname), metadata={"format": "pt"})
        for k in shard:
            weight_map[k] = fname

    index_obj = {
        "metadata": {"total_size": int(total_bytes)},
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
    )


def fold_checkpoint(
    *,
    source: str,
    out_dir: str | Path,
    num_cores: int = 8,
    max_ticks: int = 32,
    tick_lora_rank: int = 64,
    dtype_str: str = "bfloat16",
    device_str: str = "cpu",
    svd_scale: float = 0.05,
    max_shard_size_gb: float = 4.0,
    fold_mode: str = "select",
    kv_write_ticks: list[int] | None = None,
) -> Path:
    target_dtype = DTYPE_MAP[dtype_str]
    svd_device = torch.device(device_str)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    reader = _DonorSourceReader(source)
    text_cfg = reader.text_config
    num_layers = int(text_cfg["num_hidden_layers"])
    d_model = int(text_cfg["hidden_size"])
    prefix = reader.prefix
    layer_types = text_cfg.get("layer_types")

    vm_cfg = _build_counterpoint_config(
        reader.raw_config,
        text_cfg,
        num_cores=num_cores,
        max_ticks=max_ticks,
        tick_lora_rank=tick_lora_rank,
        dtype_str=dtype_str,
        kv_write_ticks=kv_write_ticks,
    )

    out_state: dict[str, torch.Tensor] = {}

    # 1. Embeddings, final norm, and LM head
    base_keys = [f"{prefix}embed_tokens.weight", f"{prefix}norm.weight"]
    if reader.lm_head_key is not None:
        base_keys.append(reader.lm_head_key)
    base_tensors = reader.load_keys(base_keys)

    embed_w = base_tensors[f"{prefix}embed_tokens.weight"].to(dtype=target_dtype)
    out_state["embed_tokens.weight"] = embed_w
    out_state["final_norm.weight"] = base_tensors[f"{prefix}norm.weight"].to(dtype=target_dtype)
    if reader.lm_head_key is not None:
        out_state["lm_head.weight"] = base_tensors[reader.lm_head_key].to(dtype=target_dtype)
    elif not vm_cfg.tie_word_embeddings:
        out_state["lm_head.weight"] = embed_w.clone()
    else:
        out_state["lm_head.weight"] = embed_w.clone()
    del base_tensors
    gc.collect()

    # Preallocate TickProgramModulator tensors if rank > 0
    if tick_lora_rank > 0:
        mod_in_a = torch.zeros((max_ticks, d_model, tick_lora_rank), dtype=target_dtype)
        mod_in_b = torch.zeros((max_ticks, tick_lora_rank, d_model), dtype=target_dtype)
        mod_out_a = torch.zeros((max_ticks, d_model, tick_lora_rank), dtype=target_dtype)
        mod_out_b = torch.zeros((max_ticks, tick_lora_rank, d_model), dtype=target_dtype)
    else:
        mod_in_a = mod_in_b = mod_out_a = mod_out_b = None

    # 2. Core-by-core streaming fold
    tick_to_core = [_core_of_tick(t, num_cores, max_ticks) for t in range(max_ticks)]
    core_to_ticks: list[list[int]] = [
        [t for t in range(max_ticks) if tick_to_core[t] == c] for c in range(num_cores)
    ]

    all_attn_layers: list[int] = []
    all_gdn_layers: list[int] = []
    for l_idx in range(num_layers):
        lp = f"{prefix}layers.{l_idx}."
        is_a = (
            (layer_types[l_idx] == "full_attention")
            if (layer_types is not None and l_idx < len(layer_types))
            else f"{lp}self_attn.q_proj.weight" in reader.weight_map
        )
        (all_attn_layers if is_a else all_gdn_layers).append(l_idx)

    for c in range(num_cores):
        donor_layers = list(range(c * num_layers // num_cores, (c + 1) * num_layers // num_cores))
        if not donor_layers:
            raise ValueError(f"Core {c} received 0 donor layers (num_layers={num_layers}, num_cores={num_cores})")

        needed_keys: list[str] = []
        gdn_layers: list[int] = []
        attn_layers: list[int] = []
        for l_idx in donor_layers:
            lp = f"{prefix}layers.{l_idx}."
            is_attn = l_idx in all_attn_layers
            if is_attn:
                attn_layers.append(l_idx)
                for rel in GLOBAL_TENSOR_NAMES:
                    needed_keys.append(lp + rel)
            else:
                gdn_layers.append(l_idx)
                for rel in LOCAL_TENSOR_NAMES:
                    needed_keys.append(lp + rel)
            for rel in REFINE_TENSOR_NAMES:
                needed_keys.append(lp + rel)
            needed_keys.append(f"{lp}input_layernorm.weight")
            needed_keys.append(f"{lp}post_attention_layernorm.weight")

        # Borrow nearest GQA / GDN donor layer if this core's slice lacks one (e.g. num_cores=12 on 24L 3:1 hybrid)
        mid_layer = donor_layers[len(donor_layers) // 2]
        if not attn_layers and all_attn_layers:
            nearest_a = min(all_attn_layers, key=lambda idx: abs(idx - mid_layer))
            attn_layers.append(nearest_a)
            for rel in GLOBAL_TENSOR_NAMES:
                needed_keys.append(f"{prefix}layers.{nearest_a}.{rel}")
            needed_keys.append(f"{prefix}layers.{nearest_a}.input_layernorm.weight")
        if not gdn_layers and all_gdn_layers:
            nearest_g = min(all_gdn_layers, key=lambda idx: abs(idx - mid_layer))
            gdn_layers.append(nearest_g)
            for rel in LOCAL_TENSOR_NAMES:
                needed_keys.append(f"{prefix}layers.{nearest_g}.{rel}")
            needed_keys.append(f"{prefix}layers.{nearest_g}.input_layernorm.weight")

        core_tensors = reader.load_keys(needed_keys)

        # Pick representative intact donor layers for `select` mode (boundary-preserving Minitron init:
        # core 0 always anchors at layer 0, final core always anchors at layer L-1 so input/output
        # residual manifolds stay aligned with embed_tokens and final_norm/lm_head!)
        if c == 0:
            gdn_rep = gdn_layers[0] if gdn_layers else None
            attn_rep = attn_layers[0] if attn_layers else None
            mlp_rep = donor_layers[0]
        elif c == num_cores - 1:
            gdn_rep = gdn_layers[-1] if gdn_layers else None
            attn_rep = attn_layers[-1] if attn_layers else None
            mlp_rep = donor_layers[-1]
        else:
            gdn_rep = gdn_layers[len(gdn_layers) // 2] if gdn_layers else None
            attn_rep = attn_layers[-1] if attn_layers else None
            mlp_rep = (
                attn_rep
                if (attn_rep is not None and attn_rep in donor_layers)
                else donor_layers[len(donor_layers) // 2]
            )

        # LOCAL op (Gated DeltaNet) + beta_ext=-4.0
        if gdn_layers:
            for rel in LOCAL_TENSOR_NAMES:
                sub = rel.removeprefix("linear_attn.")
                if fold_mode == "select" and gdn_rep is not None:
                    out_state[f"local_ops.{c}.{sub}"] = core_tensors[
                        f"{prefix}layers.{gdn_rep}.{rel}"
                    ].to(dtype=target_dtype).clone()
                else:
                    ts = [core_tensors[f"{prefix}layers.{l_idx}.{rel}"] for l_idx in gdn_layers]
                    out_state[f"local_ops.{c}.{sub}"] = _average_tensors(ts, target_dtype)
        if vm_cfg.signed_beta:
            out_state[f"local_ops.{c}.beta_ext"] = torch.full(
                (vm_cfg.linear_num_value_heads,), -4.0, dtype=target_dtype
            )

        # GLOBAL op (Full Attention) + Hymba sinks (sink_v=0.0 exact identity)
        if attn_layers:
            for rel in GLOBAL_TENSOR_NAMES:
                sub = rel.removeprefix("self_attn.")
                if fold_mode == "select" and attn_rep is not None:
                    out_state[f"global_ops.{c}.{sub}"] = core_tensors[
                        f"{prefix}layers.{attn_rep}.{rel}"
                    ].to(dtype=target_dtype).clone()
                else:
                    ts = [core_tensors[f"{prefix}layers.{l_idx}.{rel}"] for l_idx in attn_layers]
                    out_state[f"global_ops.{c}.{sub}"] = _average_tensors(ts, target_dtype)
        if vm_cfg.num_sink_tokens > 0:
            out_state[f"global_ops.{c}.sink_k"] = (
                torch.randn((1, vm_cfg.num_key_value_heads, vm_cfg.num_sink_tokens, vm_cfg.head_dim)) * 0.02
            ).to(dtype=target_dtype)
            out_state[f"global_ops.{c}.sink_v"] = torch.zeros(
                (1, vm_cfg.num_key_value_heads, vm_cfg.num_sink_tokens, vm_cfg.head_dim), dtype=target_dtype
            )

        # REFINE op (MLP)
        for rel in REFINE_TENSOR_NAMES:
            sub = rel.removeprefix("mlp.")
            if fold_mode == "select":
                out_state[f"refine_ops.{c}.{sub}"] = core_tensors[
                    f"{prefix}layers.{mlp_rep}.{rel}"
                ].to(dtype=target_dtype).clone()
            else:
                ts = [core_tensors[f"{prefix}layers.{l_idx}.{rel}"] for l_idx in donor_layers]
                out_state[f"refine_ops.{c}.{sub}"] = _average_tensors(ts, target_dtype)

        # Reference mlp.down_proj in fp32 for SVD residual subspace init
        ref_down_fp32 = (
            core_tensors[f"{prefix}layers.{mlp_rep}.mlp.down_proj.weight"].float()
            if fold_mode == "select"
            else _average_tensors(
                [core_tensors[f"{prefix}layers.{l_idx}.mlp.down_proj.weight"] for l_idx in donor_layers],
                torch.float32,
            )
        )

        # Per-tick norms (aligned to the exact representative donor layers in `select` mode)
        # and TickProgramModulator SVD subspace init (B=0 => exact identity at Step 0!)
        c_ticks = core_to_ticks[c]
        for t in c_ticks:
            l_match = _donor_layer_for_tick(t, c_ticks, donor_layers)
            if fold_mode == "select":
                l_loc = gdn_rep if gdn_rep is not None else l_match
                l_glb = attn_rep if attn_rep is not None else l_match
                out_state[f"local_norms.{t}.weight"] = core_tensors[
                    f"{prefix}layers.{l_loc}.input_layernorm.weight"
                ].to(dtype=target_dtype).clone()
                out_state[f"global_norms.{t}.weight"] = core_tensors[
                    f"{prefix}layers.{l_glb}.input_layernorm.weight"
                ].to(dtype=target_dtype).clone()
                out_state[f"refine_norms.{t}.weight"] = core_tensors[
                    f"{prefix}layers.{mlp_rep}.post_attention_layernorm.weight"
                ].to(dtype=target_dtype).clone()
            else:
                lp = f"{prefix}layers.{l_match}."
                in_ln = core_tensors[f"{lp}input_layernorm.weight"].to(dtype=target_dtype)
                post_ln = core_tensors[f"{lp}post_attention_layernorm.weight"].to(dtype=target_dtype)
                out_state[f"local_norms.{t}.weight"] = in_ln.clone()
                out_state[f"global_norms.{t}.weight"] = in_ln.clone()
                out_state[f"refine_norms.{t}.weight"] = post_ln.clone()

            if tick_lora_rank > 0 and mod_in_a is not None and mod_in_b is not None:
                down_t = core_tensors[f"{prefix}layers.{l_match}.mlp.down_proj.weight"].float()
                residual = down_t - ref_down_fp32
                a_f, _ = _compute_svd_modulator_factors(
                    residual,
                    tick_lora_rank,
                    svd_device=svd_device,
                    svd_scale=svd_scale,
                    target_dtype=target_dtype,
                )
                mod_in_a[t] = a_f
                mod_in_b[t].zero_()
                mod_out_a[t] = a_f.clone()
                mod_out_b[t].zero_()

        del core_tensors, ref_down_fp32
        gc.collect()

    if tick_lora_rank > 0 and mod_in_a is not None:
        out_state["tick_modulator.in_a"] = mod_in_a
        out_state["tick_modulator.in_b"] = mod_in_b
        out_state["tick_modulator.out_a"] = mod_out_a
        out_state["tick_modulator.out_b"] = mod_out_b

    # 3. Initialize Counterpoint VM control plane (tick_scale, h0_recall, scheduler)
    out_state["tick_scale"] = torch.ones((max_ticks, 3, d_model), dtype=target_dtype)
    if vm_cfg.h0_recall_init > 0.0:
        out_state["h0_recall"] = torch.full((max_ticks,), vm_cfg.h0_recall_init, dtype=target_dtype)
        out_state["h0_norm.weight"] = torch.zeros((d_model,), dtype=target_dtype)

    scheduler = CausalInstructionScheduler(vm_cfg)
    rhythm_ops = default_rhythm_schedule(max_ticks, num_cores, vm_cfg.kv_write_ticks)
    with torch.no_grad():
        scheduler.tick_op_bias.zero_()
        for t, target_op in enumerate(rhythm_ops):
            scheduler.tick_op_bias[t, target_op] = 1.0
    for k, v in scheduler.state_dict().items():
        out_state[f"scheduler.{k}"] = v.to(dtype=target_dtype)
    del scheduler

    # 4. Save config.json, weights, modeling files, and tokenizer files
    cfg_dict = vm_cfg.to_dict()
    cfg_dict["architectures"] = ["CounterpointQwen3_8ForCausalLM"]
    cfg_dict["auto_map"] = {
        "AutoConfig": "configuration_counterpoint_qwen3_8.CounterpointQwen3_8Config",
        "AutoModelForCausalLM": "modeling_counterpoint_qwen3_8.CounterpointQwen3_8ForCausalLM",
    }
    (out_path / "config.json").write_text(json.dumps(cfg_dict, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    max_shard_bytes = int(max_shard_size_gb * (1024 ** 3))
    _save_safetensors_sharded(out_state, out_path, max_shard_bytes=max_shard_bytes)

    for py_name in ("__init__.py", "configuration_counterpoint_qwen3_8.py", "modeling_counterpoint_qwen3_8.py"):
        src_py = _THIS_DIR / py_name
        if src_py.is_file():
            shutil.copy2(src_py, out_path / py_name)

    for tok_name in TOKENIZER_FILES:
        tok_src = reader.get_file(tok_name, required=False)
        if tok_src is not None and tok_src.is_file():
            shutil.copy2(tok_src, out_path / tok_name)

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Streaming SVD-folding converter from Qwen3.8-27B (qwen3_5_text) to Counterpoint-Qwen3.8-VM"
    )
    parser.add_argument("--source", type=str, required=True, help="HF repo ID or local directory")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for folded HF checkpoint")
    parser.add_argument("--num-cores", type=int, default=8)
    parser.add_argument("--max-ticks", type=int, default=32)
    parser.add_argument("--tick-lora-rank", type=int, default=64)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=sorted(DTYPE_MAP))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--svd-scale", type=float, default=0.05)
    parser.add_argument("--max-shard-size-gb", type=float, default=4.0)
    parser.add_argument("--fold-mode", type=str, default="select", choices=["select", "mean"])
    parser.add_argument("--kv-write-ticks", type=str, default=None, help="Optional comma-separated KV bank write ticks")
    args = parser.parse_args()

    kwt = [int(x.strip()) for x in args.kv_write_ticks.split(",") if x.strip()] if args.kv_write_ticks else None
    out_path = fold_checkpoint(
        source=args.source,
        out_dir=args.out_dir,
        num_cores=args.num_cores,
        max_ticks=args.max_ticks,
        tick_lora_rank=args.tick_lora_rank,
        dtype_str=args.dtype,
        device_str=args.device,
        svd_scale=args.svd_scale,
        max_shard_size_gb=args.max_shard_size_gb,
        fold_mode=args.fold_mode,
        kv_write_ticks=kwt,
    )
    print(f"[fold_qwen3_8] Saved folded Counterpoint-Qwen3.8-VM checkpoint to {out_path}")


if __name__ == "__main__":
    main()
