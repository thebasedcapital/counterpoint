"""Exact architectural scaling profiler: Counterpoint (2-core / 4-core, MQA & MLA)
vs parameter-matched Modern Transformers (GQA + SwiGLU + RoPE + QK-Norm) across
30M, 125M, 320M, and 1.3B scales.

Instantiates every model on PyTorch's `meta` device (zero RAM/VRAM footprint) using the
real `CounterpointLM` and `ControlTransformerLM` constructors to verify exact parameter
parity (within ±0.5%), then computes exact analytical fp16 KV-cache bytes/token, KV
compression ratio, total KV GiB across T_ctx in {4096, 32768, 131072} for B in {1, 16},
and max batch size before hitting 8 GiB / 24 GiB / 80 GiB VRAM walls.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from counterpoint import (  # noqa: E402
    ControlTransformerConfig,
    ControlTransformerLM,
    CounterpointConfig,
    CounterpointLM,
    OperatorConfig,
    SchedulerConfig,
)
from counterpoint.nn import count_parameters  # noqa: E402

GIB = 1024 ** 3
CONTEXT_LENGTHS = (4096, 32768, 131072)
BATCH_SIZES = (1, 16)
VRAM_WALLS_GIB = (8, 24, 80)
VOCAB_SIZE = 50304


@dataclass(frozen=True)
class ScaleSpec:
    scale: str
    transformer: ControlTransformerConfig
    variants: tuple[tuple[str, CounterpointConfig], ...]


def _cp_cfg(
    *,
    d_model: int,
    max_ticks: int,
    num_cores: int,
    local_heads: int,
    num_heads: int,
    head_dim: int,
    kv_write_ticks: tuple[int, ...],
    refine_hidden_dim: int,
    sched_hidden_dim: int,
    use_mla: bool,
    num_kv_heads: int = 1,
    mla_kv_latent_dim: int | None = None,
    mla_rope_head_dim: int | None = None,
) -> CounterpointConfig:
    return CounterpointConfig(
        vocab_size=VOCAB_SIZE,
        d_model=d_model,
        max_seq_len=512,
        max_ticks=max_ticks,
        num_cores=num_cores,
        tie_embeddings=True,
        tick_lora_rank=24,
        program_conditioned_lora=True,
        h0_recall_init=0.05,
        operators=OperatorConfig(
            local_heads=local_heads,
            local_key_head_dim=head_dim,
            local_value_head_dim=head_dim,
            signed_beta=True,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            num_sink_tokens=2,
            kv_write_ticks=kv_write_ticks,
            use_mla=use_mla,
            mla_kv_latent_dim=(mla_kv_latent_dim if mla_kv_latent_dim is not None else (head_dim * 3) // 4),
            mla_rope_head_dim=(mla_rope_head_dim if mla_rope_head_dim is not None else head_dim // 4),
            refine_hidden_dim=refine_hidden_dim,
        ),
        scheduler=SchedulerConfig(
            hidden_dim=sched_hidden_dim,
            min_ticks=2,
            min_global_tick=1,
            price_conditioned=True,
            use_residual_norm=True,
        ),
    )


def build_scale_specs() -> list[ScaleSpec]:
    """Parameter-matched Transformer and Counterpoint (2-core/4-core, MQA/MLA) specs."""
    return [
        ScaleSpec(
            scale="30M",
            transformer=ControlTransformerConfig(
                vocab_size=VOCAB_SIZE,
                d_model=384,
                n_layers=6,
                num_heads=6,
                num_kv_heads=3,
                head_dim=64,
                ffn_hidden_dim=1024,
                tie_embeddings=True,
                qk_norm=True,
            ),
            variants=(
                (
                    "CP 2-core MQA",
                    _cp_cfg(
                        d_model=384, max_ticks=10, num_cores=2,
                        local_heads=6, num_heads=12, head_dim=64,
                        kv_write_ticks=(1, 5), refine_hidden_dim=2464, sched_hidden_dim=256,
                        use_mla=False,
                    ),
                ),
                (
                    "CP 2-core MLA",
                    _cp_cfg(
                        d_model=384, max_ticks=10, num_cores=2,
                        local_heads=6, num_heads=12, head_dim=64,
                        kv_write_ticks=(1, 5), refine_hidden_dim=2432, sched_hidden_dim=256,
                        use_mla=True, mla_kv_latent_dim=48, mla_rope_head_dim=16,
                    ),
                ),
                (
                    "CP 4-core MQA",
                    _cp_cfg(
                        d_model=384, max_ticks=10, num_cores=4,
                        local_heads=6, num_heads=12, head_dim=64,
                        kv_write_ticks=(1, 3, 5, 7), refine_hidden_dim=512, sched_hidden_dim=256,
                        use_mla=False,
                    ),
                ),
                (
                    "CP 4-core MLA",
                    _cp_cfg(
                        d_model=384, max_ticks=10, num_cores=4,
                        local_heads=6, num_heads=12, head_dim=64,
                        kv_write_ticks=(1, 3, 5, 7), refine_hidden_dim=448, sched_hidden_dim=256,
                        use_mla=True, mla_kv_latent_dim=48, mla_rope_head_dim=16,
                    ),
                ),
            ),
        ),
        ScaleSpec(
            scale="125M",
            transformer=ControlTransformerConfig(
                vocab_size=VOCAB_SIZE,
                d_model=768,
                n_layers=12,
                num_heads=12,
                num_kv_heads=4,
                head_dim=64,
                ffn_hidden_dim=2432,
                tie_embeddings=True,
                qk_norm=True,
            ),
            variants=(
                (
                    "CP 2-core MQA",
                    _cp_cfg(
                        d_model=768, max_ticks=12, num_cores=2,
                        local_heads=12, num_heads=12, head_dim=64,
                        kv_write_ticks=(1, 7), refine_hidden_dim=16192, sched_hidden_dim=384,
                        use_mla=False,
                    ),
                ),
                (
                    "CP 2-core MLA",
                    _cp_cfg(
                        d_model=768, max_ticks=12, num_cores=2,
                        local_heads=12, num_heads=12, head_dim=64,
                        kv_write_ticks=(1, 7), refine_hidden_dim=16192, sched_hidden_dim=384,
                        use_mla=True, mla_kv_latent_dim=48, mla_rope_head_dim=16,
                    ),
                ),
                (
                    "CP 4-core MQA",
                    _cp_cfg(
                        d_model=768, max_ticks=12, num_cores=4,
                        local_heads=12, num_heads=12, head_dim=64,
                        kv_write_ticks=(1, 4, 7, 10), refine_hidden_dim=7040, sched_hidden_dim=384,
                        use_mla=False,
                    ),
                ),
                (
                    "CP 4-core MLA",
                    _cp_cfg(
                        d_model=768, max_ticks=12, num_cores=4,
                        local_heads=12, num_heads=12, head_dim=64,
                        kv_write_ticks=(1, 4, 7, 10), refine_hidden_dim=7040, sched_hidden_dim=384,
                        use_mla=True, mla_kv_latent_dim=48, mla_rope_head_dim=16,
                    ),
                ),
            ),
        ),
        ScaleSpec(
            scale="320M",
            transformer=ControlTransformerConfig(
                vocab_size=VOCAB_SIZE,
                d_model=1024,
                n_layers=24,
                num_heads=16,
                num_kv_heads=4,
                head_dim=64,
                ffn_hidden_dim=2816,
                tie_embeddings=True,
                qk_norm=True,
            ),
            variants=(
                (
                    "CP 2-core MQA",
                    _cp_cfg(
                        d_model=1024, max_ticks=16, num_cores=2,
                        local_heads=16, num_heads=16, head_dim=64,
                        kv_write_ticks=(1, 9), refine_hidden_dim=40768, sched_hidden_dim=512,
                        use_mla=False,
                    ),
                ),
                (
                    "CP 2-core MLA",
                    _cp_cfg(
                        d_model=1024, max_ticks=16, num_cores=2,
                        local_heads=16, num_heads=16, head_dim=64,
                        kv_write_ticks=(1, 9), refine_hidden_dim=40768, sched_hidden_dim=512,
                        use_mla=True, mla_kv_latent_dim=48, mla_rope_head_dim=16,
                    ),
                ),
                (
                    "CP 4-core MQA",
                    _cp_cfg(
                        d_model=1024, max_ticks=16, num_cores=4,
                        local_heads=16, num_heads=16, head_dim=64,
                        kv_write_ticks=(1, 5, 9, 13), refine_hidden_dim=19008, sched_hidden_dim=512,
                        use_mla=False,
                    ),
                ),
                (
                    "CP 4-core MLA",
                    _cp_cfg(
                        d_model=1024, max_ticks=16, num_cores=4,
                        local_heads=16, num_heads=16, head_dim=64,
                        kv_write_ticks=(1, 5, 9, 13), refine_hidden_dim=19008, sched_hidden_dim=512,
                        use_mla=True, mla_kv_latent_dim=48, mla_rope_head_dim=16,
                    ),
                ),
            ),
        ),
        ScaleSpec(
            scale="1.3B",
            transformer=ControlTransformerConfig(
                vocab_size=VOCAB_SIZE,
                d_model=2048,
                n_layers=24,
                num_heads=16,
                num_kv_heads=4,
                head_dim=128,
                ffn_hidden_dim=6400,
                tie_embeddings=True,
                qk_norm=True,
            ),
            variants=(
                (
                    "CP 2-core MQA",
                    _cp_cfg(
                        d_model=2048, max_ticks=16, num_cores=2,
                        local_heads=16, num_heads=16, head_dim=128,
                        kv_write_ticks=(1, 9), refine_hidden_dim=91264, sched_hidden_dim=512,
                        use_mla=False,
                    ),
                ),
                (
                    "CP 2-core MLA",
                    _cp_cfg(
                        d_model=2048, max_ticks=16, num_cores=2,
                        local_heads=16, num_heads=16, head_dim=128,
                        kv_write_ticks=(1, 9), refine_hidden_dim=91264, sched_hidden_dim=512,
                        use_mla=True, mla_kv_latent_dim=96, mla_rope_head_dim=32,
                    ),
                ),
                (
                    "CP 4-core MQA",
                    _cp_cfg(
                        d_model=2048, max_ticks=16, num_cores=4,
                        local_heads=16, num_heads=16, head_dim=128,
                        kv_write_ticks=(1, 5, 9, 13), refine_hidden_dim=42880, sched_hidden_dim=512,
                        use_mla=False,
                    ),
                ),
                (
                    "CP 4-core MLA",
                    _cp_cfg(
                        d_model=2048, max_ticks=16, num_cores=4,
                        local_heads=16, num_heads=16, head_dim=128,
                        kv_write_ticks=(1, 5, 9, 13), refine_hidden_dim=42816, sched_hidden_dim=512,
                        use_mla=True, mla_kv_latent_dim=96, mla_rope_head_dim=32,
                    ),
                ),
            ),
        ),
    ]


def transformer_kv_bytes_per_token_fp16(cfg: ControlTransformerConfig) -> int:
    """Exact fp16 KV cache bytes per token across all Transformer layers."""
    return cfg.n_layers * 2 * cfg.num_kv_heads * cfg.head_dim * 2


def counterpoint_kv_bytes_per_token_fp16(cfg: CounterpointConfig) -> int:
    """Exact fp16 KV cache bytes per token across Counterpoint's persistent KV banks."""
    ops = cfg.operators
    n_banks = len(ops.kv_write_ticks) if ops.kv_write_ticks else cfg.max_ticks
    if ops.use_mla:
        return n_banks * (ops.mla_kv_latent_dim + ops.mla_rope_head_dim) * 2
    return n_banks * 2 * ops.num_kv_heads * ops.head_dim * 2


def compute_memory_profile(params: int, kv_bytes_per_tok: int, baseline_kv_bytes_per_tok: int) -> dict[str, Any]:
    """Compute exact KV footprint across contexts/batches and max batch before VRAM walls."""
    weights_bytes_fp16 = params * 2
    kv_gib: dict[str, dict[str, float]] = {}
    max_batch: dict[str, dict[str, dict[str, int]]] = {}

    for t_ctx in CONTEXT_LENGTHS:
        t_key = str(t_ctx)
        kv_gib[t_key] = {
            f"B{b}": float((b * t_ctx * kv_bytes_per_tok) / GIB)
            for b in BATCH_SIZES
        }
        per_seq_bytes = t_ctx * kv_bytes_per_tok
        walls_after_weights: dict[str, int] = {}
        walls_kv_only: dict[str, int] = {}
        for w_gib in VRAM_WALLS_GIB:
            w_bytes = w_gib * GIB
            avail = max(w_bytes - weights_bytes_fp16, 0)
            walls_after_weights[f"{w_gib}G"] = int(avail // per_seq_bytes)
            walls_kv_only[f"{w_gib}G"] = int(w_bytes // per_seq_bytes)
        max_batch[t_key] = {
            "after_fp16_weights": walls_after_weights,
            "kv_only": walls_kv_only,
        }

    return {
        "fp16_weights_gib": float(weights_bytes_fp16 / GIB),
        "kv_bytes_per_token_fp16": kv_bytes_per_tok,
        "kv_compression_ratio": float(baseline_kv_bytes_per_tok / kv_bytes_per_tok),
        "kv_gib": kv_gib,
        "max_batch": max_batch,
    }


def profile_all_scales() -> dict[str, Any]:
    specs = build_scale_specs()
    results: list[dict[str, Any]] = []

    for spec in specs:
        with torch.device("meta"):
            tfm_model = ControlTransformerLM(spec.transformer)
        tfm_params = count_parameters(tfm_model)
        del tfm_model
        tfm_kv = transformer_kv_bytes_per_token_fp16(spec.transformer)

        rows: list[dict[str, Any]] = [
            {
                "arch": "Modern Transformer",
                "params": tfm_params,
                "parity_pct": 0.0,
                **compute_memory_profile(tfm_params, tfm_kv, tfm_kv),
            }
        ]

        for vname, cp_cfg in spec.variants:
            with torch.device("meta"):
                cp_model = CounterpointLM(cp_cfg)
            cp_params = count_parameters(cp_model)
            del cp_model
            parity_pct = (cp_params - tfm_params) / tfm_params * 100.0
            if abs(parity_pct) > 0.5:
                raise AssertionError(
                    f"{spec.scale} {vname} failed ±0.5% parity: {cp_params:,} vs {tfm_params:,} ({parity_pct:+.3f}%)"
                )
            cp_kv = counterpoint_kv_bytes_per_token_fp16(cp_cfg)
            rows.append(
                {
                    "arch": vname,
                    "params": cp_params,
                    "parity_pct": float(parity_pct),
                    "num_cores": cp_cfg.num_cores,
                    "kv_banks": len(cp_cfg.operators.kv_write_ticks) if cp_cfg.operators.kv_write_ticks else cp_cfg.max_ticks,
                    "use_mla": cp_cfg.operators.use_mla,
                    "refine_hidden_dim": cp_cfg.operators.refine_hidden_dim,
                    **compute_memory_profile(cp_params, cp_kv, tfm_kv),
                }
            )

        results.append(
            {
                "scale": spec.scale,
                "transformer_params": tfm_params,
                "transformer_kv_bytes_per_tok": tfm_kv,
                "rows": rows,
            }
        )

    return {
        "context_lengths": list(CONTEXT_LENGTHS),
        "batch_sizes": list(BATCH_SIZES),
        "vram_walls_gib": list(VRAM_WALLS_GIB),
        "scales": results,
    }


def format_markdown_table(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("### Counterpoint vs Modern Transformer — Architectural Scaling & KV-Cache Profile (fp16)")
    lines.append("")
    lines.append(
        "| Scale | Architecture | Params (M) | Parity | KV B/tok | KV Ratio | "
        "4K B=1 / B=16 (GiB) | 32K B=1 / B=16 (GiB) | 128K B=1 / B=16 (GiB) | "
        "Max B @ 128K (8G / 24G / 80G)* |"
    )
    lines.append(
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for sc in report["scales"]:
        for r in sc["rows"]:
            kg = r["kv_gib"]
            mb = r["max_batch"]["131072"]["after_fp16_weights"]
            parity_str = "ref" if r["arch"] == "Modern Transformer" else f"{r['parity_pct']:+.2f}%"
            ratio_str = "1.0x" if r["arch"] == "Modern Transformer" else f"{r['kv_compression_ratio']:.1f}x"
            lines.append(
                f"| {sc['scale']} | {r['arch']} | {r['params']/1e6:.2f} | {parity_str} | "
                f"{r['kv_bytes_per_token_fp16']:,} | {ratio_str} | "
                f"{kg['4096']['B1']:.3f} / {kg['4096']['B16']:.2f} | "
                f"{kg['32768']['B1']:.3f} / {kg['32768']['B16']:.2f} | "
                f"{kg['131072']['B1']:.3f} / {kg['131072']['B16']:.2f} | "
                f"{mb['8G']} / {mb['24G']} / {mb['80G']} |"
            )
    lines.append("")
    lines.append(
        "*Max batch size at `T_ctx = 131,072` after subtracting fp16 model weights (`2 * params` bytes) "
        "from 8 GiB / 24 GiB / 80 GiB VRAM walls."
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Counterpoint vs Transformer architectural scaling profiler")
    parser.add_argument("--out-json", type=str, default=None, help="Optional path to save JSON report")
    args = parser.parse_args()

    report = profile_all_scales()
    print(format_markdown_table(report))

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved scaling profile JSON -> {out_path}")


if __name__ == "__main__":
    main()
