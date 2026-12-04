"""Disk-safe, RAM-bounded streaming converter: Qwen4-35B-A3B -> CounterpointQwen4ForCausalLM.

Streams donor weights ONE shard (~3.8 GB) at a time from either a local directory or
Hugging Face Hub (`Qwen/Qwen4-35B-A3B`), skipping `model.visual.*`, `mtp.*`, and `*.ple.*`
shards by default (10 PLE-only shards skipped -> ~34-40 GB saved) and immediately deleting
temporary Hub shards after extracting their tensors.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Iterable

import torch
from safetensors import safe_open
from safetensors.torch import save_file

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hf_upcycle.configuration_counterpoint_qwen4 import CounterpointQwen4Config  # noqa: E402
from hf_upcycle.modeling_counterpoint_qwen4 import (  # noqa: E402
    ContinuousDepthScale,
    CounterpointQwen4ForCausalLM,
    Qwen4CausalScheduler,
    seed_rhythm_schedule,
)


DTYPE_MAP: dict[str, torch.dtype] = {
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
    "tokenizer.model",
)

QUANT_FORMAT_INT4_G64 = "counterpoint_int4_g64"
INT4_GROUP_SIZE = 64

SKIP_PREFIXES = ("model.visual.", "mtp.")

HYPER_MIXER_SUFFIXES = (
    "hyper_connection_mixer.hc_norm.weight",
    "hyper_connection_mixer.input_mix_weight_down.weight",
    "hyper_connection_mixer.input_mix_weight_up.weight",
)

ATTN_HC_MAP: dict[str, str] = {
    "attn_hyper_connection.hc_norm.weight": "attn_hc.hc_norm.weight",
    "attn_hyper_connection.input_mix_weight_down.weight": "attn_hc.input_mix_weight_down.weight",
    "attn_hyper_connection.input_mix_weight_up.weight": "attn_hc.input_mix_weight_up.weight",
    "attn_hyper_connection.block_inject_weight.weight": "attn_hc.block_inject_weight.weight",
}

MLP_HC_MAP: dict[str, str] = {
    "mlp_hyper_connection.hc_norm.weight": "mlp_hc.hc_norm.weight",
    "mlp_hyper_connection.input_mix_weight_down.weight": "mlp_hc.input_mix_weight_down.weight",
    "mlp_hyper_connection.input_mix_weight_up.weight": "mlp_hc.input_mix_weight_up.weight",
    "mlp_hyper_connection.block_inject_weight.weight": "mlp_hc.block_inject_weight.weight",
}

LOCAL_SUFFIX_MAP: dict[str, str] = {
    "linear_attn.A_log": "local_op.A_log",
    "linear_attn.dt_bias": "local_op.dt_bias",
    "linear_attn.in_proj_qkv.weight": "local_op.in_proj_qkv.weight",
    "linear_attn.in_proj_z.weight": "local_op.in_proj_z.weight",
    "linear_attn.in_proj_a.weight": "local_op.in_proj_a.weight",
    "linear_attn.in_proj_b.weight": "local_op.in_proj_b.weight",
    "linear_attn.conv1d.weight": "local_op.conv1d.weight",
    "linear_attn.norm.weight": "local_op.norm.weight",
    "linear_attn.out_proj.weight": "local_op.out_proj.weight",
}

GLOBAL_SUFFIX_MAP: dict[str, str] = {
    "self_attn.q_proj.weight": "global_op.q_proj.weight",
    "self_attn.k_proj.weight": "global_op.k_proj.weight",
    "self_attn.v_proj.weight": "global_op.v_proj.weight",
    "self_attn.o_proj.weight": "global_op.o_proj.weight",
    "self_attn.q_norm.weight": "global_op.q_norm.weight",
    "self_attn.k_norm.weight": "global_op.k_norm.weight",
    "self_attn.indexer.index_qk_proj.weight": "global_op.indexer.index_qk_proj.weight",
    "self_attn.indexer.q_layernorm.weight": "global_op.indexer.q_layernorm.weight",
    "self_attn.indexer.k_layernorm.weight": "global_op.indexer.k_layernorm.weight",
}

REFINE_SUFFIX_MAP: dict[str, str] = {
    "mlp.gate.weight": "refine_op.gate.weight",
    "mlp.experts.gate_up_proj": "refine_op.experts.gate_up_proj",
    "mlp.experts.down_proj": "refine_op.experts.down_proj",
    "mlp.shared_expert.gate_proj.weight": "refine_op.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight": "refine_op.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight": "refine_op.shared_expert.down_proj.weight",
    "mlp.shared_expert_gate.weight": "refine_op.shared_expert_gate.weight",
}

# Projections eligible for PerTickLoRA SVD residual subspace seeding
SVD_LORA_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("linear_attn.out_proj.weight", "local_op.out_proj.weight", "local_op.out_lora", "gdn"),
    ("self_attn.o_proj.weight", "global_op.o_proj.weight", "global_op.o_lora", "attn"),
    (
        "mlp.shared_expert.gate_proj.weight",
        "refine_op.shared_expert.gate_proj.weight",
        "refine_op.shared_expert.gate_lora",
        "mlp",
    ),
    (
        "mlp.shared_expert.up_proj.weight",
        "refine_op.shared_expert.up_proj.weight",
        "refine_op.shared_expert.up_lora",
        "mlp",
    ),
    (
        "mlp.shared_expert.down_proj.weight",
        "refine_op.shared_expert.down_proj.weight",
        "refine_op.shared_expert.down_lora",
        "mlp",
    ),
)


def _detect_prefix(keys: Iterable[str]) -> str:
    key_list = list(keys)
    for candidate in ("model.language_model.", "model.", "language_model.model.", ""):
        needle = f"{candidate}layers.0."
        if any(k.startswith(needle) for k in key_list):
            return candidate
    raise KeyError("Could not detect Qwen4 language_model layer prefix in checkpoint weight_map")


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


def _is_skipped_donor_key(key: str, *, include_ple: bool = False) -> tuple[bool, str | None]:
    if key.startswith("model.visual."):
        return True, "visual"
    if key.startswith("mtp."):
        return True, "mtp"
    if not include_ple and ".ple." in key:
        return True, "ple"
    return False, None


def _shape_numel_map(text_cfg: dict[str, Any]) -> dict[str, int]:
    """Return exact element count for every Qwen4 text-core relative tensor key."""
    vocab_size = int(text_cfg["vocab_size"])
    d = int(text_cfg["hidden_size"])
    hc = int(text_cfg.get("hc_count", 4))
    hc_lr = int(text_cfg.get("hc_lowrank", 256))
    n_q_h = int(text_cfg["num_attention_heads"])
    n_kv_h = int(text_cfg["num_key_value_heads"])
    hd = int(text_cfg.get("head_dim", d // n_q_h))
    idx_qh = int(text_cfg.get("indexer_n_heads", 4))
    idx_kh = int(text_cfg.get("indexer_kv_heads", 1))
    idx_hd = int(text_cfg.get("indexer_head_dim", 128))
    lk_h = int(text_cfg["linear_num_key_heads"])
    lv_h = int(text_cfg["linear_num_value_heads"])
    lk_d = int(text_cfg["linear_key_head_dim"])
    lv_d = int(text_cfg["linear_value_head_dim"])
    conv_k = int(text_cfg.get("linear_conv_kernel_dim", 4))
    n_exp = int(text_cfg.get("num_experts", 256))
    moe_i = int(text_cfg.get("moe_intermediate_size", 512))
    sh_i = int(text_cfg.get("shared_expert_intermediate_size", 512))

    conv_dim = 2 * lk_h * lk_d + lv_h * lv_d
    v_dim = lv_h * lv_d
    q_dim = n_q_h * hd
    kv_dim = n_kv_h * hd
    hc_dim = hc * d

    return {
        "lm_head.weight": vocab_size * d,
        "embed_tokens.weight": vocab_size * d,
        "hyper_connection_mixer.hc_norm.weight": hc_dim,
        "hyper_connection_mixer.input_mix_weight_down.weight": hc_lr * hc_dim,
        "hyper_connection_mixer.input_mix_weight_up.weight": hc_dim * hc_lr,
        "attn_hyper_connection.hc_norm.weight": hc_dim,
        "attn_hyper_connection.input_mix_weight_down.weight": hc_lr * hc_dim,
        "attn_hyper_connection.input_mix_weight_up.weight": hc_dim * hc_lr,
        "attn_hyper_connection.block_inject_weight.weight": hc * hc_dim,
        "mlp_hyper_connection.hc_norm.weight": hc_dim,
        "mlp_hyper_connection.input_mix_weight_down.weight": hc_lr * hc_dim,
        "mlp_hyper_connection.input_mix_weight_up.weight": hc_dim * hc_lr,
        "mlp_hyper_connection.block_inject_weight.weight": hc * hc_dim,
        "linear_attn.A_log": lv_h,
        "linear_attn.dt_bias": lv_h,
        "linear_attn.in_proj_qkv.weight": conv_dim * d,
        "linear_attn.in_proj_z.weight": v_dim * d,
        "linear_attn.in_proj_a.weight": lv_h * d,
        "linear_attn.in_proj_b.weight": lv_h * d,
        "linear_attn.conv1d.weight": conv_dim * conv_k,
        "linear_attn.norm.weight": lv_d,
        "linear_attn.out_proj.weight": d * v_dim,
        "self_attn.q_proj.weight": (2 * q_dim) * d,
        "self_attn.k_proj.weight": kv_dim * d,
        "self_attn.v_proj.weight": kv_dim * d,
        "self_attn.o_proj.weight": d * q_dim,
        "self_attn.q_norm.weight": hd,
        "self_attn.k_norm.weight": hd,
        "self_attn.indexer.index_qk_proj.weight": (idx_qh + idx_kh) * idx_hd * d,
        "self_attn.indexer.q_layernorm.weight": idx_hd,
        "self_attn.indexer.k_layernorm.weight": idx_hd,
        "mlp.gate.weight": n_exp * d,
        "mlp.experts.gate_up_proj": n_exp * (2 * moe_i) * d,
        "mlp.experts.down_proj": n_exp * d * moe_i,
        "mlp.shared_expert.gate_proj.weight": sh_i * d,
        "mlp.shared_expert.up_proj.weight": sh_i * d,
        "mlp.shared_expert.down_proj.weight": d * sh_i,
        "mlp.shared_expert_gate.weight": d,
    }


def _is_int4_eligible_shape(key: str, shape: tuple[int, ...], group_size: int = INT4_GROUP_SIZE) -> bool:
    """Return True if a folded parameter should be packed to INT4 group-64."""
    if not key.startswith("cores."):
        return False
    if ".lora_" in key or "conv1d" in key:
        return False
    if len(shape) not in (2, 3):
        return False
    rows, cols = shape[-2], shape[-1]
    return rows >= 64 and cols >= group_size and (cols % group_size == 0)


def pack_int4_g64(
    weight: torch.Tensor,
    group_size: int = INT4_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a 2D `[N, K]` or 3D `[E, N, K]` tensor into unsigned-offset uint8 INT4 + BF16 scales.

    Pairs of consecutive values along the last dimension `K` are packed into one `uint8`
    (low nibble = even index, high nibble = odd index, offset +7 for signed `[-7, 7]`).
    """
    if weight.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D weight tensor, got shape {tuple(weight.shape)}")
    *prefix, k = weight.shape
    if k < group_size or k % group_size != 0:
        raise ValueError(f"Last dim K={k} must be a positive multiple of group_size={group_size}")

    n_groups = k // group_size
    wf = weight.detach().float().reshape(*prefix, n_groups, group_size)
    max_abs = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scales_f = max_abs / 7.0
    scales_bf16 = scales_f.squeeze(-1).to(torch.bfloat16).contiguous()
    # Quantize using the BF16-rounded scales so dequantization error is minimized
    q = torch.round(wf / scales_bf16.float().unsqueeze(-1)).clamp(-7.0, 7.0).to(torch.int32) + 7
    q_flat = q.reshape(*prefix, k).to(torch.uint8)
    even = q_flat[..., 0::2] & 0x0F
    odd = (q_flat[..., 1::2] & 0x0F) << 4
    packed = (even | odd).contiguous()
    return packed, scales_bf16


def unpack_int4_g64(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = INT4_GROUP_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack `uint8` group-64 INT4 weights + BF16 scales back to `[..., K]`."""
    *prefix, half_k = qweight.shape
    k = half_k * 2
    even = (qweight & 0x0F).to(torch.int32) - 7
    odd = ((qweight >> 4) & 0x0F).to(torch.int32) - 7
    q_full = torch.stack((even, odd), dim=-1).reshape(*prefix, k)
    n_groups = k // group_size
    w = q_full.view(*prefix, n_groups, group_size).float() * scales.float().unsqueeze(-1)
    return w.reshape(*prefix, k).to(dtype)


class _Qwen4DonorSourceReader:
    """Streams metadata and individual shards from a local Qwen4 directory or HF Hub repo."""

    def __init__(self, source: str | Path, *, delete_temp_shards: bool = True) -> None:
        self.source = str(source)
        local_dir = Path(self.source)
        self.is_local = local_dir.is_dir()
        self.local_dir = local_dir if self.is_local else None
        self.delete_temp_shards = bool(delete_temp_shards)
        self._temp_ctx: tempfile.TemporaryDirectory[str] | None = None
        self._temp_dir: Path | None = None
        self._hub_download = None

        if not self.is_local:
            from huggingface_hub import hf_hub_download

            self._hub_download = hf_hub_download
            if self.delete_temp_shards:
                self._temp_ctx = tempfile.TemporaryDirectory(prefix="qwen4_stream_")
                self._temp_dir = Path(self._temp_ctx.name)

        config_path = self.get_file("config.json", required=True, is_shard=False)
        assert config_path is not None
        self.raw_config: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
        self.text_config: dict[str, Any] = dict(self.raw_config.get("text_config", self.raw_config))

        index_path = self.get_file("model.safetensors.index.json", required=False, is_shard=False)
        if index_path is None:
            index_path = self.get_file("index.json", required=False, is_shard=False)

        self.total_size_bytes: int | float | None = None
        if index_path is not None:
            index_obj = json.loads(index_path.read_text(encoding="utf-8"))
            self.weight_map: dict[str, str] = dict(index_obj["weight_map"])
            self.total_size_bytes = index_obj.get("metadata", {}).get("total_size")
        else:
            single_path = self.get_file("model.safetensors", required=True, is_shard=False)
            assert single_path is not None
            with safe_open(str(single_path), framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
            self.total_size_bytes = single_path.stat().st_size

        self.prefix = _detect_prefix(self.weight_map.keys())
        self.lm_head_key = _detect_lm_head_key(self.weight_map.keys())

    def close(self) -> None:
        if self._temp_ctx is not None:
            self._temp_ctx.cleanup()
            self._temp_ctx = None
            self._temp_dir = None

    def __enter__(self) -> "_Qwen4DonorSourceReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def get_file(self, filename: str, *, required: bool = False, is_shard: bool = False) -> Path | None:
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
            kwargs: dict[str, Any] = {"repo_id": self.source, "filename": filename}
            if is_shard and self.delete_temp_shards and self._temp_dir is not None:
                kwargs["local_dir"] = str(self._temp_dir)
            resolved = self._hub_download(**kwargs)
            return Path(resolved)
        except Exception as exc:
            if required:
                raise FileNotFoundError(
                    f"Required file {filename!r} not found in HF repo {self.source!r}"
                ) from exc
            return None

    def release_temp_shard(self, shard_path: Path) -> None:
        """Immediately remove a streamed Hub shard file (and download temp metadata) to bound disk."""
        if self.is_local or not self.delete_temp_shards:
            return
        try:
            resolved = shard_path.resolve()
            if shard_path.exists() or shard_path.is_symlink():
                shard_path.unlink(missing_ok=True)
            if resolved != shard_path and resolved.exists():
                resolved.unlink(missing_ok=True)
            if self._temp_dir is not None:
                dl_cache = self._temp_dir / ".cache"
                if dl_cache.exists():
                    shutil.rmtree(dl_cache, ignore_errors=True)
        except OSError:
            pass


def _core_of_tick(tick: int, num_cores: int, max_ticks: int) -> int:
    if num_cores == 1:
        return 0
    s_mid = (float(tick) + 0.5) / float(max(max_ticks, 1))
    return min(max(int(s_mid * num_cores), 0), num_cores - 1)


def _donor_layer_for_tick(
    tick: int,
    core_ticks: list[int],
    donor_layers: list[int],
) -> int:
    pos = core_ticks.index(tick)
    idx = min(int(pos * len(donor_layers) / max(len(core_ticks), 1)), len(donor_layers) - 1)
    return donor_layers[idx]


def _build_mapping(
    raw_config: dict[str, Any],
    weight_map: dict[str, str],
    *,
    num_cores: int,
    include_ple: bool = False,
    fold_mode: str = "mean",
) -> dict[str, Any]:
    text_cfg = dict(raw_config.get("text_config", raw_config))
    num_layers = int(text_cfg["num_hidden_layers"])
    if num_cores < 1 or num_cores > num_layers:
        raise ValueError(f"num_cores ({num_cores}) must be in [1, num_hidden_layers ({num_layers})]")
    if fold_mode not in ("mean", "select"):
        raise ValueError(f"fold_mode must be 'mean' or 'select', got {fold_mode!r}")

    prefix = _detect_prefix(weight_map.keys())
    lm_head_key = _detect_lm_head_key(weight_map.keys())
    layer_types = text_cfg.get("layer_types")

    all_gdn_layers: list[int] = []
    all_attn_layers: list[int] = []
    for l_idx in range(num_layers):
        lp = f"{prefix}layers.{l_idx}."
        if layer_types is not None and l_idx < len(layer_types):
            is_attn = layer_types[l_idx] == "full_attention"
        else:
            is_attn = f"{lp}self_attn.q_proj.weight" in weight_map
        (all_attn_layers if is_attn else all_gdn_layers).append(l_idx)

    core_partitions: list[dict[str, Any]] = []
    core_layers: list[list[int]] = []
    core_gdn_layers: list[list[int]] = []
    core_attn_layers: list[list[int]] = []
    core_mlp_layers: list[list[int]] = []

    for c in range(num_cores):
        part = list(range(c * num_layers // num_cores, (c + 1) * num_layers // num_cores))
        g_part = [l for l in part if l in all_gdn_layers]
        a_part = [l for l in part if l in all_attn_layers]
        mid_layer = part[len(part) // 2]
        borrowed_gdn = False
        borrowed_attn = False
        if not g_part and all_gdn_layers:
            g_part = [min(all_gdn_layers, key=lambda idx: abs(idx - mid_layer))]
            borrowed_gdn = True
        if not a_part and all_attn_layers:
            a_part = [min(all_attn_layers, key=lambda idx: abs(idx - mid_layer))]
            borrowed_attn = True

        if fold_mode == "select":
            if c == 0:
                g_use = [g_part[0]] if g_part else []
                a_use = [a_part[0]] if a_part else []
                m_use = [part[0]]
            elif c == num_cores - 1:
                g_use = [g_part[-1]] if g_part else []
                a_use = [a_part[-1]] if a_part else []
                m_use = [part[-1]]
            else:
                g_use = [g_part[len(g_part) // 2]] if g_part else []
                a_use = [a_part[-1]] if a_part else []
                m_rep = a_use[0] if (a_use and a_use[0] in part) else part[len(part) // 2]
                m_use = [m_rep]
        else:
            g_use, a_use, m_use = g_part, a_part, part

        core_layers.append(part)
        core_gdn_layers.append(g_use)
        core_attn_layers.append(a_use)
        core_mlp_layers.append(m_use)
        core_partitions.append(
            {
                "core": c,
                "layers": part,
                "gdn_layers": g_use,
                "attn_layers": a_use,
                "mlp_layers": m_use,
                "borrowed_gdn": borrowed_gdn,
                "borrowed_attn": borrowed_attn,
            }
        )

    layer_to_core: dict[int, int] = {}
    for c, part in enumerate(core_layers):
        for l_idx in part:
            layer_to_core[l_idx] = c

    # Build full coverage mapping (independent of select vs mean) AND active extraction mapping
    donor_to_targets_full: dict[str, list[str]] = {}
    donor_to_targets_active: dict[str, list[str]] = {}
    skipped_counts = {"visual": 0, "mtp": 0, "ple": 0}
    ple_kept_keys: list[str] = []
    unmapped_keys: list[str] = []
    mapped_text_keys: list[str] = []

    embed_donor_key = f"{prefix}embed_tokens.weight"
    hc_mixer_donor_map = {f"{prefix}{suf}": suf for suf in HYPER_MIXER_SUFFIXES}
    layer_prefix = f"{prefix}layers."

    for donor_key in sorted(weight_map):
        is_skip, skip_cat = _is_skipped_donor_key(donor_key, include_ple=include_ple)
        if is_skip and skip_cat is not None:
            skipped_counts[skip_cat] += 1
            continue
        if include_ple and ".ple." in donor_key:
            ple_kept_keys.append(donor_key)
            continue

        if lm_head_key is not None and donor_key == lm_head_key:
            mapped_text_keys.append(donor_key)
            donor_to_targets_full[donor_key] = ["lm_head.weight"]
            donor_to_targets_active[donor_key] = ["lm_head.weight"]
            continue

        if donor_key == embed_donor_key:
            mapped_text_keys.append(donor_key)
            donor_to_targets_full[donor_key] = ["embed_tokens.weight"]
            donor_to_targets_active[donor_key] = ["embed_tokens.weight"]
            continue

        if donor_key in hc_mixer_donor_map:
            mapped_text_keys.append(donor_key)
            tgt = hc_mixer_donor_map[donor_key]
            donor_to_targets_full[donor_key] = [tgt]
            donor_to_targets_active[donor_key] = [tgt]
            continue

        if donor_key.startswith(layer_prefix):
            rest = donor_key[len(layer_prefix) :]
            idx_str, sep, suffix = rest.partition(".")
            if not sep or not idx_str.isdigit():
                unmapped_keys.append(donor_key)
                continue
            l_idx = int(idx_str)
            if l_idx < 0 or l_idx >= num_layers:
                unmapped_keys.append(donor_key)
                continue
            c_owner = layer_to_core[l_idx]

            if suffix in ATTN_HC_MAP:
                mapped_text_keys.append(donor_key)
                donor_to_targets_full[donor_key] = [f"cores.{c_owner}.{ATTN_HC_MAP[suffix]}"]
                if l_idx in core_mlp_layers[c_owner] or l_idx in core_attn_layers[c_owner] or l_idx in core_gdn_layers[c_owner]:
                    if fold_mode == "mean" or l_idx in core_mlp_layers[c_owner]:
                        donor_to_targets_active[donor_key] = [f"cores.{c_owner}.{ATTN_HC_MAP[suffix]}"]
                continue

            if suffix in MLP_HC_MAP:
                mapped_text_keys.append(donor_key)
                donor_to_targets_full[donor_key] = [f"cores.{c_owner}.{MLP_HC_MAP[suffix]}"]
                if fold_mode == "mean" or l_idx in core_mlp_layers[c_owner]:
                    donor_to_targets_active[donor_key] = [f"cores.{c_owner}.{MLP_HC_MAP[suffix]}"]
                continue

            if suffix in LOCAL_SUFFIX_MAP:
                mapped_text_keys.append(donor_key)
                targets = [
                    f"cores.{c}.{LOCAL_SUFFIX_MAP[suffix]}"
                    for c in range(num_cores)
                    if (l_idx in core_layers[c] or l_idx in core_gdn_layers[c])
                ]
                donor_to_targets_full[donor_key] = targets
                active_targets = [
                    f"cores.{c}.{LOCAL_SUFFIX_MAP[suffix]}"
                    for c in range(num_cores)
                    if l_idx in core_gdn_layers[c]
                ]
                if active_targets:
                    donor_to_targets_active[donor_key] = active_targets
                continue

            if suffix in GLOBAL_SUFFIX_MAP:
                mapped_text_keys.append(donor_key)
                targets = [
                    f"cores.{c}.{GLOBAL_SUFFIX_MAP[suffix]}"
                    for c in range(num_cores)
                    if (l_idx in core_layers[c] or l_idx in core_attn_layers[c])
                ]
                donor_to_targets_full[donor_key] = targets
                active_targets = [
                    f"cores.{c}.{GLOBAL_SUFFIX_MAP[suffix]}"
                    for c in range(num_cores)
                    if l_idx in core_attn_layers[c]
                ]
                if active_targets:
                    donor_to_targets_active[donor_key] = active_targets
                continue

            if suffix in REFINE_SUFFIX_MAP:
                mapped_text_keys.append(donor_key)
                donor_to_targets_full[donor_key] = [f"cores.{c_owner}.{REFINE_SUFFIX_MAP[suffix]}"]
                if l_idx in core_mlp_layers[c_owner]:
                    donor_to_targets_active[donor_key] = [f"cores.{c_owner}.{REFINE_SUFFIX_MAP[suffix]}"]
                continue

        unmapped_keys.append(donor_key)

    return {
        "prefix": prefix,
        "lm_head_key": lm_head_key,
        "num_layers": num_layers,
        "core_partitions": core_partitions,
        "core_layers": core_layers,
        "core_gdn_layers": core_gdn_layers,
        "core_attn_layers": core_attn_layers,
        "core_mlp_layers": core_mlp_layers,
        "donor_to_targets_full": donor_to_targets_full,
        "donor_to_targets_active": donor_to_targets_active,
        "mapped_text_keys": mapped_text_keys,
        "skipped_counts": skipped_counts,
        "ple_kept_keys": ple_kept_keys,
        "unmapped_keys": unmapped_keys,
    }


def plan_qwen4_conversion(
    raw_config: dict[str, Any],
    weight_map: dict[str, str],
    *,
    num_cores: int = 4,
    max_ticks: int = 16,
    lora_rank: int = 16,
    include_ple: bool = False,
    total_size_bytes: int | float | None = None,
) -> dict[str, Any]:
    """Compute conversion plan, shard counts, param/KV/disk estimates, and verify 100% key coverage."""
    text_cfg = dict(raw_config.get("text_config", raw_config))
    mapping = _build_mapping(
        raw_config,
        weight_map,
        num_cores=num_cores,
        include_ple=include_ple,
        fold_mode="mean",
    )
    prefix = mapping["prefix"]
    lm_head_key = mapping["lm_head_key"]
    donor_to_targets = mapping["donor_to_targets_active"]
    unmapped_keys: list[str] = list(mapping["unmapped_keys"])

    vm_cfg = CounterpointQwen4Config.from_qwen4_config(
        raw_config,
        num_cores=num_cores,
        max_ticks=max_ticks,
        lora_rank=lora_rank,
    )

    # Compute exact folded param counts & verify zero missing state_dict keys using meta tensors
    with torch.device("meta"):
        meta_model = CounterpointQwen4ForCausalLM(vm_cfg)
        meta_sd = meta_model.state_dict()

    produced_by_donor = {tgt for tgts in donor_to_targets.values() for tgt in tgts}
    if lm_head_key is None:
        produced_by_donor.add("lm_head.weight")

    missing_target_keys: list[str] = []
    folded_params = 0
    folded_int4_bytes = 0
    folded_int4_cores_bytes = 0

    for tgt_key, tensor in meta_sd.items():
        numel = int(tensor.numel())
        folded_params += numel
        is_vm_ctrl = (
            tgt_key.startswith("depth_scale.")
            or tgt_key.startswith("scheduler.")
            or ".lora_" in tgt_key
        )
        if not is_vm_ctrl and tgt_key not in produced_by_donor:
            missing_target_keys.append(tgt_key)

        if _is_int4_eligible_shape(tgt_key, tuple(tensor.shape), INT4_GROUP_SIZE):
            k_dim = tensor.shape[-1]
            n_groups = k_dim // INT4_GROUP_SIZE
            prefix_numel = numel // k_dim
            q_bytes = prefix_numel * (k_dim // 2)  # uint8 packed
            s_bytes = prefix_numel * n_groups * 2  # bf16 scales
            t_int4_bytes = q_bytes + s_bytes
        else:
            t_int4_bytes = numel * 2  # bf16

        folded_int4_bytes += t_int4_bytes
        if tgt_key.startswith("cores."):
            folded_int4_cores_bytes += t_int4_bytes

    folded_bf16_bytes = folded_params * 2

    # Compute donor text-core parameter count analytically from config + mapped keys
    numel_lookup = _shape_numel_map(text_cfg)
    donor_text_params = 0
    for dk in mapping["mapped_text_keys"]:
        if lm_head_key is not None and dk == lm_head_key:
            donor_text_params += numel_lookup["lm_head.weight"]
        elif dk == f"{prefix}embed_tokens.weight":
            donor_text_params += numel_lookup["embed_tokens.weight"]
        elif dk.startswith(f"{prefix}layers."):
            suf = ".".join(dk[len(f"{prefix}layers.") :].split(".")[1:])
            donor_text_params += numel_lookup[suf]
        else:
            suf = dk[len(prefix) :]
            donor_text_params += numel_lookup[suf]

    # Shard analysis
    all_shards = set(weight_map.values())
    touched_shards = {
        weight_map[dk]
        for dk in mapping["mapped_text_keys"]
        if dk in weight_map
    }
    if include_ple:
        touched_shards.update(weight_map[dk] for dk in mapping["ple_kept_keys"] if dk in weight_map)
    skipped_shards = all_shards - touched_shards

    # Exact KV cache bytes per token (BF16)
    num_attn_layers = sum(len(p["attn_layers"]) for p in mapping["core_partitions"]) if False else sum(
        1
        for l_idx in range(mapping["num_layers"])
        if (
            (vm_cfg.layer_types[l_idx] == "full_attention")
            if (vm_cfg.layer_types is not None and l_idx < len(vm_cfg.layer_types))
            else f"{prefix}layers.{l_idx}.self_attn.q_proj.weight" in weight_map
        )
    )
    kv_elems_per_bank = (
        2 * vm_cfg.num_key_value_heads * vm_cfg.head_dim
        + vm_cfg.indexer_kv_heads * vm_cfg.indexer_head_dim
    )
    bytes_per_bank_per_tok = kv_elems_per_bank * 2  # BF16
    donor_kv_bytes_per_tok = num_attn_layers * bytes_per_bank_per_tok
    folded_kv_bytes_per_tok = num_cores * bytes_per_bank_per_tok

    # Peak temp disk estimate (1 shard)
    if total_size_bytes and len(all_shards) > 0:
        est_max_shard_bytes = int(float(total_size_bytes) / len(all_shards) * 1.12)
    else:
        est_max_shard_bytes = 0

    return {
        "num_cores": int(num_cores),
        "max_ticks": int(max_ticks),
        "lora_rank": int(lora_rank),
        "num_hidden_layers": mapping["num_layers"],
        "core_partitions": mapping["core_partitions"],
        "total_donor_keys": len(weight_map),
        "mapped_text_keys_count": len(mapping["mapped_text_keys"]),
        "skipped_visual_keys": mapping["skipped_counts"]["visual"],
        "skipped_mtp_keys": mapping["skipped_counts"]["mtp"],
        "skipped_ple_keys": mapping["skipped_counts"]["ple"],
        "unmapped_keys": unmapped_keys,
        "missing_target_keys": missing_target_keys,
        "shards_total": len(all_shards),
        "shards_touched": len(touched_shards),
        "shards_skipped": len(skipped_shards),
        "touched_shard_names": sorted(touched_shards),
        "skipped_shard_names": sorted(skipped_shards),
        "donor_text_params": donor_text_params,
        "donor_total_bytes": int(total_size_bytes) if total_size_bytes is not None else None,
        "folded_params": folded_params,
        "param_compression_ratio": round(donor_text_params / max(folded_params, 1), 2),
        "donor_bf16_bytes": donor_text_params * 2,
        "folded_bf16_bytes": folded_bf16_bytes,
        "folded_int4_bytes": folded_int4_bytes,
        "folded_int4_cores_bytes": folded_int4_cores_bytes,
        "donor_attn_layers": num_attn_layers,
        "donor_kv_bytes_per_tok": donor_kv_bytes_per_tok,
        "folded_kv_bytes_per_tok": folded_kv_bytes_per_tok,
        "kv_reduction_factor": round(donor_kv_bytes_per_tok / max(folded_kv_bytes_per_tok, 1), 2),
        "estimated_max_shard_bytes": est_max_shard_bytes,
        "estimated_peak_temp_disk_bytes": est_max_shard_bytes,
        "kv_write_ticks": list(vm_cfg.kv_write_ticks),
    }


def format_conversion_plan(plan: dict[str, Any], *, source: str = "") -> str:
    """Format a human-readable conversion plan summary."""
    gb = 1e9
    lines = [
        "=== Counterpoint-Qwen4 Conversion Plan (Dry Run) ===",
    ]
    if source:
        lines.append(f"Source:              {source}")
    lines.extend(
        [
            f"Config:              num_cores={plan['num_cores']}, max_ticks={plan['max_ticks']}, "
            f"lora_rank={plan['lora_rank']}, kv_write_ticks={plan['kv_write_ticks']}",
            f"Coverage check:      mapped_text={plan['mapped_text_keys_count']}, "
            f"skipped(visual={plan['skipped_visual_keys']}, mtp={plan['skipped_mtp_keys']}, "
            f"ple={plan['skipped_ple_keys']}), unmapped={len(plan['unmapped_keys'])}, "
            f"missing_targets={len(plan['missing_target_keys'])}",
            f"Shards:              touched={plan['shards_touched']} / {plan['shards_total']} "
            f"(skipped={plan['shards_skipped']} PLE-only/non-text)",
            f"Donor text params:   {plan['donor_text_params']:,} ({plan['donor_bf16_bytes'] / gb:.2f} GB BF16)",
            f"Folded params:       {plan['folded_params']:,} ({plan['param_compression_ratio']}x param reduction)",
            f"Output disk size:    {plan['folded_bf16_bytes'] / gb:.2f} GB (BF16) | "
            f"{plan['folded_int4_bytes'] / gb:.2f} GB (INT4 g64 total, "
            f"cores={plan['folded_int4_cores_bytes'] / gb:.2f} GB)",
            f"KV cache / token:    {plan['donor_kv_bytes_per_tok']:,} B/tok (donor {plan['donor_attn_layers']}L) -> "
            f"{plan['folded_kv_bytes_per_tok']:,} B/tok ({plan['num_cores']}-bank) "
            f"[{plan['kv_reduction_factor']}x reduction]",
        ]
    )
    if plan["estimated_peak_temp_disk_bytes"]:
        lines.append(
            f"Peak temp disk:      ~{plan['estimated_peak_temp_disk_bytes'] / gb:.2f} GB "
            f"(1 streaming shard at a time; + output size)"
        )
    lines.append("Core partitions:")
    for part in plan["core_partitions"]:
        lines.append(
            f"  core {part['core']}: layers {part['layers'][0]}..{part['layers'][-1]} "
            f"({len(part['gdn_layers'])} GDN, {len(part['attn_layers'])} SparseAttn, "
            f"{len(part['mlp_layers'])} MoE)"
        )
    return "\n".join(lines)


def _save_safetensors_sharded(
    state_dict: dict[str, torch.Tensor],
    out_dir: Path,
    *,
    max_shard_bytes: int,
    metadata: dict[str, str] | None = None,
) -> int:
    meta = dict(metadata or {"format": "pt"})
    total_bytes = sum(t.numel() * t.element_size() for t in state_dict.values())
    if total_bytes <= max_shard_bytes:
        save_file(state_dict, str(out_dir / "model.safetensors"), metadata=meta)
        return total_bytes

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
        save_file(shard, str(out_dir / fname), metadata=meta)
        for k in shard:
            weight_map[k] = fname

    index_obj = {
        "metadata": {"total_size": int(total_bytes), **{k: v for k, v in meta.items() if k != "format"}},
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
    )
    return total_bytes


def _store_tensor(
    out_state: dict[str, torch.Tensor],
    key: str,
    tensor: torch.Tensor,
    *,
    quantize_int4: bool,
    quantized_keys: list[str],
) -> None:
    if quantize_int4 and _is_int4_eligible_shape(key, tuple(tensor.shape), INT4_GROUP_SIZE):
        qweight, scales = pack_int4_g64(tensor, group_size=INT4_GROUP_SIZE)
        out_state[f"{key}.qweight"] = qweight
        out_state[f"{key}.scales"] = scales
        quantized_keys.append(key)
    else:
        out_state[key] = tensor


def _compute_svd_lora_a(
    residual: torch.Tensor,
    rank: int,
    *,
    svd_device: torch.device,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute top-`rank` right singular subspace `lora_a[t]` of shape `[rank, in_features]`."""
    in_features = residual.shape[1]
    r_eff = min(rank, residual.shape[0], residual.shape[1])
    if r_eff <= 0 or float(residual.abs().max().item()) == 0.0:
        return torch.randn((rank, in_features), dtype=target_dtype) * (in_features ** -0.5)

    q = min(r_eff + 8, residual.shape[0], residual.shape[1])
    mat = residual.to(device=svd_device, dtype=torch.float32)
    _, s, v = torch.svd_lowrank(mat, q=q, niter=2)
    s_norm = s[:r_eff] / s[0].clamp_min(1e-8)
    a_eff = (v[:, :r_eff] * torch.sqrt(s_norm).unsqueeze(0)).transpose(0, 1)  # [r_eff, in_features]

    lora_a = torch.zeros((rank, in_features), dtype=target_dtype)
    lora_a[:r_eff, :] = a_eff.to(device="cpu", dtype=target_dtype)
    return lora_a


def fold_qwen4_to_counterpoint(
    source: str | Path,
    output_dir: str | Path | None = None,
    *,
    num_cores: int = 4,
    max_ticks: int = 16,
    lora_rank: int = 16,
    dtype: str = "bfloat16",
    delete_temp_shards: bool = True,
    quantize_int4: bool = False,
    dry_run_plan: bool = False,
    svd_lora: bool = False,
    svd_device: str = "cpu",
    fold_mode: str = "mean",
    include_ple: bool = False,
    max_shard_size_gb: float = 4.0,
) -> dict[str, Any]:
    """Convert a Qwen4-35B-A3B checkpoint (local dir or HF Hub) into CounterpointQwen4ForCausalLM."""
    if dtype not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(DTYPE_MAP)}")
    target_dtype = DTYPE_MAP[dtype]
    svd_dev = torch.device(svd_device)

    with _Qwen4DonorSourceReader(source, delete_temp_shards=delete_temp_shards) as reader:
        plan = plan_qwen4_conversion(
            reader.raw_config,
            reader.weight_map,
            num_cores=num_cores,
            max_ticks=max_ticks,
            lora_rank=lora_rank,
            include_ple=include_ple,
            total_size_bytes=reader.total_size_bytes,
        )
        assert len(plan["unmapped_keys"]) == 0, f"Unmapped donor keys found: {plan['unmapped_keys']}"
        assert len(plan["missing_target_keys"]) == 0, (
            f"Missing target CounterpointQwen4 keys: {plan['missing_target_keys']}"
        )

        if dry_run_plan:
            return plan

        if output_dir is None:
            raise ValueError("output_dir must be provided when dry_run_plan=False")
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        mapping = _build_mapping(
            reader.raw_config,
            reader.weight_map,
            num_cores=num_cores,
            include_ple=include_ple,
            fold_mode=fold_mode,
        )
        donor_to_targets: dict[str, list[str]] = mapping["donor_to_targets_active"]
        prefix: str = mapping["prefix"]
        lm_head_key: str | None = mapping["lm_head_key"]

        vm_cfg = CounterpointQwen4Config.from_qwen4_config(
            reader.raw_config,
            num_cores=num_cores,
            max_ticks=max_ticks,
            lora_rank=lora_rank,
        )

        # Group active donor keys by shard so each ~3.8 GB shard is downloaded & opened ONCE
        shard_to_keys: dict[str, list[str]] = defaultdict(list)
        for dk in donor_to_targets:
            shard_name = reader.weight_map[dk]
            shard_to_keys[shard_name].append(dk)

        expected_counts: dict[str, int] = defaultdict(int)
        for tgts in donor_to_targets.values():
            for tgt in tgts:
                expected_counts[tgt] += 1

        # Optional per-layer cache of the 5 small 2D projections for SVD LoRA residual seeding
        svd_donor_keys: set[str] = set()
        svd_cache: dict[str, torch.Tensor] = {}
        svd_full_refs: dict[str, torch.Tensor] = {}
        if svd_lora and lora_rank > 0:
            for dk in mapping["mapped_text_keys"]:
                if any(dk.endswith(spec[0]) for spec in SVD_LORA_SPECS):
                    svd_donor_keys.add(dk)
                    if dk not in donor_to_targets:
                        shard_to_keys[reader.weight_map[dk]].append(dk)

        fp32_accum: dict[str, torch.Tensor] = {}
        seen_counts: dict[str, int] = defaultdict(int)
        out_state: dict[str, torch.Tensor] = {}
        quantized_keys: list[str] = []

        direct_keys = {"embed_tokens.weight", "lm_head.weight", *HYPER_MIXER_SUFFIXES}

        for shard_name in sorted(shard_to_keys):
            shard_path = reader.get_file(shard_name, required=True, is_shard=True)
            assert shard_path is not None
            try:
                with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                    for dk in shard_to_keys[shard_name]:
                        tensor = f.get_tensor(dk)
                        if dk in svd_donor_keys:
                            svd_cache[dk] = tensor.to(dtype=target_dtype).clone()

                        for tgt in donor_to_targets.get(dk, ()):
                            if tgt in direct_keys or expected_counts[tgt] == 1:
                                finalized = tensor.to(dtype=target_dtype).clone()
                                if svd_lora and lora_rank > 0 and any(
                                    tgt.endswith(spec[1]) for spec in SVD_LORA_SPECS
                                ):
                                    svd_full_refs[tgt] = finalized.clone()
                                _store_tensor(
                                    out_state,
                                    tgt,
                                    finalized,
                                    quantize_int4=quantize_int4,
                                    quantized_keys=quantized_keys,
                                )
                                seen_counts[tgt] += 1
                            else:
                                if tgt not in fp32_accum:
                                    fp32_accum[tgt] = tensor.float()
                                else:
                                    fp32_accum[tgt].add_(tensor.float())
                                seen_counts[tgt] += 1

                                if seen_counts[tgt] == expected_counts[tgt]:
                                    acc = fp32_accum.pop(tgt)
                                    acc.div_(float(expected_counts[tgt]))
                                    finalized = acc.to(dtype=target_dtype)
                                    del acc
                                    if svd_lora and lora_rank > 0 and any(
                                        tgt.endswith(spec[1]) for spec in SVD_LORA_SPECS
                                    ):
                                        svd_full_refs[tgt] = finalized.clone()
                                    _store_tensor(
                                        out_state,
                                        tgt,
                                        finalized,
                                        quantize_int4=quantize_int4,
                                        quantized_keys=quantized_keys,
                                    )
                        del tensor
            finally:
                reader.release_temp_shard(shard_path)
            gc.collect()

        assert not fp32_accum, f"Unfinalized accumulators remaining: {list(fp32_accum.keys())}"

        if lm_head_key is None and "lm_head.weight" not in out_state:
            out_state["lm_head.weight"] = out_state["embed_tokens.weight"].clone()

        # Initialize PerTickLoRA adapters (zero-init lora_b for clean step-0; optional SVD lora_a)
        if lora_rank > 0:
            tick_to_core = [_core_of_tick(t, num_cores, max_ticks) for t in range(max_ticks)]
            core_to_ticks = [
                [t for t in range(max_ticks) if tick_to_core[t] == c] for c in range(num_cores)
            ]
            d_model = vm_cfg.hidden_size
            value_dim = vm_cfg.linear_num_value_heads * vm_cfg.linear_value_head_dim
            q_dim = vm_cfg.num_attention_heads * vm_cfg.head_dim
            sh_i = vm_cfg.shared_expert_intermediate_size

            proj_shapes: dict[str, tuple[int, int]] = {
                "local_op.out_proj.weight": (d_model, value_dim),
                "global_op.o_proj.weight": (d_model, q_dim),
                "refine_op.shared_expert.gate_proj.weight": (sh_i, d_model),
                "refine_op.shared_expert.up_proj.weight": (sh_i, d_model),
                "refine_op.shared_expert.down_proj.weight": (d_model, sh_i),
            }

            for c in range(num_cores):
                c_ticks = core_to_ticks[c]
                part_by_kind = {
                    "gdn": mapping["core_gdn_layers"][c],
                    "attn": mapping["core_attn_layers"][c],
                    "mlp": mapping["core_mlp_layers"][c],
                }
                for donor_suf, tgt_suf, lora_sub, kind in SVD_LORA_SPECS:
                    out_f, in_f = proj_shapes[tgt_suf]
                    lora_a = torch.randn((max_ticks, lora_rank, in_f), dtype=target_dtype) * (
                        in_f ** -0.5
                    )
                    lora_b = torch.zeros((max_ticks, out_f, lora_rank), dtype=target_dtype)

                    if svd_lora:
                        ref_key = f"cores.{c}.{tgt_suf}"
                        ref_w = svd_full_refs.get(ref_key)
                        d_layers = part_by_kind[kind]
                        if ref_w is not None and d_layers and c_ticks:
                            ref_f32 = ref_w.float()
                            for t in c_ticks:
                                l_match = _donor_layer_for_tick(t, c_ticks, d_layers)
                                dk = f"{prefix}layers.{l_match}.{donor_suf}"
                                if dk in svd_cache:
                                    res = svd_cache[dk].float() - ref_f32
                                    lora_a[t] = _compute_svd_lora_a(
                                        res,
                                        lora_rank,
                                        svd_device=svd_dev,
                                        target_dtype=target_dtype,
                                    )
                    out_state[f"cores.{c}.{lora_sub}.lora_a"] = lora_a
                    out_state[f"cores.{c}.{lora_sub}.lora_b"] = lora_b

            svd_cache.clear()
            svd_full_refs.clear()
            gc.collect()

        # Initialize ContinuousDepthScale & Qwen4CausalScheduler with native 3x(L,R)+1x(G,R) rhythm
        depth_scale = ContinuousDepthScale(
            3, vm_cfg.hidden_size, init_scale=1.0, num_freqs=vm_cfg.num_fourier_freqs
        )
        for k, v in depth_scale.state_dict().items():
            out_state[f"depth_scale.{k}"] = v.to(dtype=target_dtype).clone()
        del depth_scale

        scheduler = Qwen4CausalScheduler(vm_cfg)
        seed_rhythm_schedule(scheduler, strength=4.0, halt_bias=vm_cfg.halt_bias)
        for k, v in scheduler.state_dict().items():
            # Keep balance_bias buffer in float32; cast parameters to target_dtype
            t_dtype = torch.float32 if k == "balance_bias" else target_dtype
            out_state[f"scheduler.{k}"] = v.to(dtype=t_dtype).clone()
        del scheduler

        # Save config.json, safetensors, modeling/config python files, and tokenizer files
        cfg_dict = vm_cfg.to_dict()
        cfg_dict["architectures"] = ["CounterpointQwen4ForCausalLM"]
        cfg_dict["torch_dtype"] = str(target_dtype).removeprefix("torch.")
        cfg_dict["auto_map"] = {
            "AutoConfig": "configuration_counterpoint_qwen4.CounterpointQwen4Config",
            "AutoModelForCausalLM": "modeling_counterpoint_qwen4.CounterpointQwen4ForCausalLM",
        }
        if quantize_int4:
            cfg_dict["quant_format"] = QUANT_FORMAT_INT4_G64
            cfg_dict["quantization_config"] = {
                "quant_format": QUANT_FORMAT_INT4_G64,
                "bits": 4,
                "group_size": INT4_GROUP_SIZE,
                "quantized_keys": sorted(quantized_keys),
            }

        (out_path / "config.json").write_text(
            json.dumps(cfg_dict, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        st_meta = {"format": "pt"}
        if quantize_int4:
            st_meta["quant_format"] = QUANT_FORMAT_INT4_G64
            st_meta["quant_group_size"] = str(INT4_GROUP_SIZE)

        max_shard_bytes = int(max_shard_size_gb * (1024 ** 3))
        saved_bytes = _save_safetensors_sharded(
            out_state, out_path, max_shard_bytes=max_shard_bytes, metadata=st_meta
        )

        for py_name in ("configuration_counterpoint_qwen4.py", "modeling_counterpoint_qwen4.py"):
            src_py = _THIS_DIR / py_name
            if src_py.is_file():
                shutil.copy2(src_py, out_path / py_name)

        copied_tok_files: list[str] = []
        for tok_name in TOKENIZER_FILES:
            tok_src = reader.get_file(tok_name, required=False, is_shard=False)
            if tok_src is not None and tok_src.is_file():
                shutil.copy2(tok_src, out_path / tok_name)
                copied_tok_files.append(tok_name)

        return {
            "plan": plan,
            "output_dir": str(out_path),
            "dtype": str(target_dtype).removeprefix("torch."),
            "fold_mode": fold_mode,
            "svd_lora": bool(svd_lora),
            "quantize_int4": bool(quantize_int4),
            "quant_format": QUANT_FORMAT_INT4_G64 if quantize_int4 else None,
            "quantized_tensors": len(quantized_keys),
            "num_tensors_saved": len(out_state),
            "saved_bytes": saved_bytes,
            "copied_tokenizer_files": copied_tok_files,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Disk-safe streaming shard-by-shard converter from Qwen4-35B-A3B to CounterpointQwen4ForCausalLM"
    )
    parser.add_argument("--source", type=str, required=True, help="HF repo ID or local directory")
    parser.add_argument(
        "--output-dir",
        "--out-dir",
        dest="output_dir",
        type=str,
        default=None,
        help="Output directory for folded HF checkpoint (required unless --dry-run-plan)",
    )
    parser.add_argument("--num-cores", type=int, default=4)
    parser.add_argument("--max-ticks", type=int, default=16)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=sorted(DTYPE_MAP))
    parser.add_argument(
        "--delete-temp-shards",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Delete each streamed Hub shard immediately after accumulation (default: True)",
    )
    parser.add_argument(
        "--quantize-int4",
        action="store_true",
        default=False,
        help="Pack large 2D/3D experts & operator linears into group-64 INT4 (uint8 + BF16 scales)",
    )
    parser.add_argument(
        "--dry-run-plan",
        action="store_true",
        default=False,
        help="Read config & index only (zero shard downloads), verify 100%% coverage, and print plan",
    )
    parser.add_argument(
        "--svd-lora",
        action="store_true",
        default=False,
        help="Seed PerTickLoRA lora_a from per-tick SVD residuals against core mean",
    )
    parser.add_argument("--svd-device", type=str, default="cpu")
    parser.add_argument("--fold-mode", type=str, default="mean", choices=["mean", "select"])
    parser.add_argument("--include-ple", action="store_true", default=False)
    parser.add_argument("--max-shard-size-gb", type=float, default=4.0)
    args = parser.parse_args()

    result = fold_qwen4_to_counterpoint(
        args.source,
        args.output_dir,
        num_cores=args.num_cores,
        max_ticks=args.max_ticks,
        lora_rank=args.lora_rank,
        dtype=args.dtype,
        delete_temp_shards=args.delete_temp_shards,
        quantize_int4=args.quantize_int4,
        dry_run_plan=args.dry_run_plan,
        svd_lora=args.svd_lora,
        svd_device=args.svd_device,
        fold_mode=args.fold_mode,
        include_ple=args.include_ple,
        max_shard_size_gb=args.max_shard_size_gb,
    )

    if args.dry_run_plan:
        print(format_conversion_plan(result, source=args.source))
    else:
        print(format_conversion_plan(result["plan"], source=args.source))
        print(
            f"\n[fold_qwen4] Saved {result['num_tensors_saved']} tensors "
            f"({result['saved_bytes'] / 1e9:.2f} GB, quantize_int4={result['quantize_int4']}) "
            f"to {result['output_dir']}"
        )


if __name__ == "__main__":
    main()


__all__ = [
    "INT4_GROUP_SIZE",
    "QUANT_FORMAT_INT4_G64",
    "fold_qwen4_to_counterpoint",
    "format_conversion_plan",
    "pack_int4_g64",
    "plan_qwen4_conversion",
    "unpack_int4_g64",
]
