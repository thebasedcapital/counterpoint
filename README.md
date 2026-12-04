<div align="center">

# Counterpoint

**A continuous-ODE neural virtual machine that replaces fixed Transformer layer stacks with per-token dynamic operator routing.**

*134M params · 4 shared cores · `1,024 B/tok` KV (`36×` smaller than GPT-2) · `97.3 MB` INT4 on Apple M4 (`100–187 tok/s`) · 2M-token context in `2.08 GiB` VRAM · Trained from scratch for `~$60`.*

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests: 91 passing](https://img.shields.io/badge/pytest-91%20passing-brightgreen.svg)](tests/)

**Paper (26 pp.):** [Thinking in Time, Not Layers](paper/counterpoint_paper.pdf) · [PAPER.md](paper/PAPER.md)

</div>

---

<p align="center">
  <img src="assets/counterpoint_m4_hero_mobile.png" alt="Counterpoint-135M-Max v7 — 0 Fixed Layers, 1 Shared Continuous-ODE Neural VM on Apple M4" width="580" />
</p>

## What Counterpoint Does Differently

Standard Transformers march every token through the exact same fixed stack of $L$ layers (`12`, `30`, `80`…), storing a separate KV cache at every layer and spending identical compute on `"\n"` and `"TypeError"`.

**Counterpoint** replaces the layer stack with a **weight-tied continuous-ODE virtual machine** (`4` shared cores, arbitrary test-time ticks $K \in [6, 32]$). At every tick $t$, a learned causal scheduler routes **each individual token** to one of four native hardware primitives:

| Op | Primitive | Role | Memory |
|---|---|---|---|
| **`L`** | **Gated DeltaNet** (contractive recurrent linear memory + Triton WY/fused kernels) | Fast local syntax & sequential state tracking | $O(1)$ per tick |
| **`G`** | **4-Bank Persistent MQA + Hymba Sinks** (+ optional 3-level AABB Sparse router) | Exact long-range retrieval across arbitrary depth | **`1,024 B/tok` total** (independent of $K$!) |
| **`R`** | **SwiGLU Refine** (`10,240`-wide FFN) | Deep semantic & algorithmic computation | $0$ cache |
| **`C`** | **Clock-Blind `COMMIT` Halt** (elastic `compute_price` dial) | Hardware early exit on easy tokens (`):`, `:`, `\n` halt in `5–6` ticks!) | Skips remaining ticks |

---

## Verified Benchmarks (`Counterpoint-135M-Max v7`)

<p align="center">
  <img src="assets/counterpoint_v7_benchmarks.png" alt="Counterpoint-135M-Max v7 4-Panel Benchmarks" width="100%" />
</p>

### 1. Scratch Scaling (`v6 105M` → `v7 ~500M` Base + `50.5M` SmolTalk SFT, `~$60` total cloud compute)

| Checkpoint | Tokens | Cloud Val PPL (`K=12 / 16 / 20`) | 5-Domain Mean PPL (`K=16`) | Python `merge_sort` PPL | Math Proof PPL | Passkey `73914` PPL | Routing (`L / G / R / C`) |
|---|---:|---|---:|---:|---:|---:|---|
| `base_v6` | `104.6M` | `32.39 / 31.73 / 31.71` | `30.78` | `4.42` | `6.48` | `50.98` | `45.7 / 28.2 / 25.1 / 0.9%` |
| **`base_v7`** | **`~498.8M`** | **`13.84 / 14.76 / 15.70`** | **`16.03`** (`14.06` @ `K=12+LCD`) | **`2.77`** | **`4.64`** | **`9.64`** (`7.75` w/ LCD) | **`39.1 / 20.0 / 38.6 / 2.4%`** |
| `instruct_v6` | `+28.0M` SFT | `9.84 / 9.61 / 9.58` | `26.13` | `3.31` | `5.73` | `~35.0` | `48.4 / 21.1 / 29.1 / 1.4%` |
| **`instruct_v7`** | **`+50.5M` SFT** | **`6.34 / 6.26 / 6.25`** | **`14.22`** (`55.3%` Acc @ `K=20`) | **`2.17`** | **`3.95`** (`3.89` @ `K=32`) | **`5.95`** (**`5.52`** w/ LCD) | **`35.1 / 25.5 / 38.2 / 1.2%`** |

### 2. Apple M4 Mac mini (`97.3 MB` Native Metal INT4, `0.06s` Load) vs NVIDIA RTX 4000

True single-op dispatch in [counterpoint/mlx_runtime.py](counterpoint/mlx_runtime.py) skips the `20,480`-wide `REFINE` FFN on ~70% of ticks and halts immediately on `COMMIT`, turning `compute_price` into a **real `+53.5%` wall-clock speedup**:

| Hardware & Mode | Weight Footprint | `K=16` (`p=0.0`) | `K=16` (`p=0.05` Dial) | `K=12 + LoopCD` | `K=8 + LoopCD` |
|---|---:|---:|---:|---:|---:|
| **Apple M4 Mac mini (MLX INT4, Single-Op)** | **`97.3 MB`** | **`104.3 tok/s`** (`9.6 ms`) | **`160.1 tok/s`** (`+53.5%`!) | **`133.9 tok/s`** | **`187.2 tok/s`** (`5.3 ms`) |
| *Apple M4 Mac mini (MLX INT4, Zero-Sync Masked)* | `97.3 MB` | `99.1 tok/s` | `99.4 tok/s` *(0% dial gain)* | `128.7 tok/s` | `179.7 tok/s` |
| **NVIDIA RTX 4000 (CUDA-Graph BF16)** | `271.2 MiB` | `68.2 tok/s` | `68.2 tok/s` | `90.0 tok/s` | `130.4 tok/s` |
| **NVIDIA RTX 4000 (CUDA-Graph Triton INT4)** | `158.4 MiB` (`55.3 MB` VM) | `59.8 tok/s` | `59.8 tok/s` | `77.8 tok/s` | `113.5 tok/s` |

- **Training-Free `LoopCD` (`arXiv:2610.02185`):** Contrasting ODE midpoint `b = K/2` (`s = 0.5`) against `s = 1.0` makes **55 MB packed INT4 weights beat stock BF16** (`PPL 25.24 / Acc 50.38%` vs BF16 `26.13 / 48.62%`), and lets `K=12 + LoopCD` beat stock `K=16` at 25% fewer FLOPs.
- **Zero-Shot ODE Self-Speculation ([eval/exp_self_spec_zero_rollback.py](eval/exp_self_spec_zero_rollback.py)):** Using Counterpoint's own shallow ticks (`K_draft=4..8 → K_target=16`) with our Triton trajectory-emitting GDN rollback kernel hits **`3.99 tok/step`** (`K8→K16`) and **`1.28×` real lossless speedup** (`K4→K16`) with zero training and zero extra parameters.

### 3. KV Cache & 2,097,152-Token Context vs Standard Transformers

With our 3-level pre-RoPE **Axis-Aligned Bounding-Box `(k_min, k_max)` Sparse `GLOBAL` router** ([counterpoint/operators/sparse_global.py](counterpoint/operators/sparse_global.py)), `Counterpoint-135M-Max` achieves **`100%` (3/3) needle recall at 2,097,152 tokens in `0.864 ms/tick` flat on a single 8 GB RTX 4000**:

| Model | KV Bytes / tok | vs Counterpoint | 32K KV | 256K KV | **2M-Token KV** | Fits 8 GB GPU @ 2M? |
|---|---:|---:|---:|---:|---:|---|
| **Counterpoint-135M-Max (4-Bank + AABB)** | **`1,024 B`** (`1,040 B` w/ tree) | **`1.0×`** | **`32.0 MiB`** | **`256.0 MiB`** | **`2.03 GiB`** | **YES (`0.86 ms/tick`!)** |
| Qwen2.5-0.5B (`24L`, `2` KV heads) | `12,288 B` | `12.0×` | `384 MiB` | `3.0 GiB` | `24.0 GiB` | No (OOM) |
| SmolLM2-135M (`30L`, `3` KV heads) | `23,040 B` | `22.5×` | `720 MiB` | `5.6 GiB` | `45.0 GiB` | No (OOM) |
| Llama-3.2-1B (`16L`, `8` KV heads) | `32,768 B` | `32.0×` | `1.0 GiB` | `8.0 GiB` | `64.0 GiB` | No (OOM) |
| GPT-2 Small 124M (`12L`, `12` MHA) | `36,864 B` | `36.0×` | `1.1 GiB` | `9.0 GiB` | `72.0 GiB` | No (OOM) |

### 4. Physics-Inspired Extensions (PENNe Transfer Study)

Controlled transfer experiments from Physics-Enhanced Neural Networks (PENNe) on `Counterpoint-135M-Max v7` (`runs/exp_penne_*.json`):

| Extension | Mechanism | Verified Result | Script |
|---|---|---|---|
| **MBE Residual Supervision** | Shallow-to-deep residual weights + S1.7 $C^1$ outlier soft-clamp + top-30% entropy hinge (opt-in `--mbe-residual` in [`train/muon_pretrain.py`](train/muon_pretrain.py)) | 5-domain PPL **`16.03 → 11.00`** (`K=16`, beating baseline CE `11.21`); Passkey PPL **`14.42 → 4.43`** | [exp_penne_mbe_residual.py](eval/exp_penne_mbe_residual.py) |
| **Range-Split $K_{\text{hard}}/K_{\text{soft}}$ + Sparse AABB** | Freeze low-rank/slow $K_{\text{hard}}$ per bank (`σ=64`) and tighten sparse AABB blocks (`B=2`) | **`40.4%`** $K_{\text{hard}}$ recomputes skipped + zero-shot PPL **`14.221 → 14.164`**; at **2M tokens**, **`7.9×` fewer** attended tokens (`1,538 → 194`) & needle cosine **`0.432 → 0.806`** (`3/3` recall) | [exp_penne_rangesplit_global.py](eval/exp_penne_rangesplit_global.py) |
| **$h_0$ Restoring Spring Tether** | Training-free Hookean restoring force toward initial embedding $h_0$ along the ODE trajectory | Zero-shot `K=16` PPL **`14.22 → 13.99`** (`instruct_v7`, `spring=0.03`) while holding coherence out to **`K=64`** (`4×` OOD depth; `base_v7` `K=64` PPL `22.13 → 21.92`) | [exp_penne_qmpff_tether.py](eval/exp_penne_qmpff_tether.py) |
| **Implicit Adjoint / Phantom Gradient** | Truncated Neumann / phantom adjoint (`m=2`) replacing full-depth activation retention | Flat **`1,138 MiB`** peak VRAM from `K=16` to **`K=64`** (where full BPTT OOMs on 8 GB RTX 4000; `5,258 MiB` at `K=32`) | [exp_penne_implicit_adjoint.py](eval/exp_penne_implicit_adjoint.py) |
| **Anderson Acceleration *(Negative Result)*** | Extrapolating tick iterates as a fixed-point map (`m=2, β=0.5`) | Degrades PPL (e.g. `16.23 → 57.33` at `K=8`), proving Counterpoint executes a **heterogeneous non-autonomous operator program** rather than an autonomous fixed-point map | [exp_penne_anderson_ode.py](eval/exp_penne_anderson_ode.py) |

---

## Quickstart

### 0. Download Pretrained Weights (`v0.7.0` — Standalone HF Format)
```bash
# Counterpoint-135M-Max v7 Instruct (~500M base + 50.5M SmolTalk SFT, ~245 MB):
curl -fL https://github.com/thebasedcapital/counterpoint/releases/download/v0.7.0/counterpoint-135m-max-v7-instruct.tar.gz | tar -xz

# (Optional) Counterpoint-135M-Max v7 Base (~500M tokens):
curl -fL https://github.com/thebasedcapital/counterpoint/releases/download/v0.7.0/counterpoint-135m-max-v7-base.tar.gz | tar -xz
```

### 1. Apple Silicon (MLX — Zero PyTorch, `97.3 MB` INT4, Live Routing HUD & OpenAI API)
```bash
# Live per-token L/G/R/C routing HUD:
bash scripts/run_mlx.sh ./hf_instruct_v7 --bits 4 --ticks 16 --loopcd 0.35

# OpenAI-compatible HTTP/1.1 SSE server on http://127.0.0.1:8080:
python3 counterpoint/hud_mlx.py --model-dir ./hf_instruct_v7 --bits 4 --serve --port 8080
```

### 2. NVIDIA CUDA (CUDA-Graph `StaticDecodeRunner` + Native `LoopCD` + Optional Triton INT4)
```bash
# BF16 CUDA-Graph (68–130 tok/s on RTX 4000):
bash scripts/run_cuda.sh ./hf_instruct_v7

# Packed INT4 CUDA-Graph (55 MB VM weights, beats stock BF16 with LoopCD=0.35):
INT4=1 LOOPCD=0.35 bash scripts/run_cuda.sh ./hf_instruct_v7
```

### 3. Run Full Test Suite (`91` Unit Tests)
```bash
PYTHONPATH=. pytest -q
```

---

## Honest Limitations (Read Before Judging!)
- **Token budget (`~500M` pretraining tokens = `0.18×` Chinchilla):** `Counterpoint-135M-Max v7` is an **open architecture & runtime proof**, not a frontier chatbot. It already writes clean Python (`is_prime`, `merge_sort` PPL `2.17`), retrieves passkeys (`PPL 5.52`), extrapolates to `2×` OOD depth (`K=32`), and proves causal per-token routing & elastic hardware speedups — but open-ended world-knowledge trivia and long multi-turn chat still reflect a `0.5B`-token budget.
- **Next up:** Scaling pretraining further (`3B–10B+` tokens) **and** applying our non-destructive [Counterpoint Dynamic Loop Adapter](counterpoint/dynamic_loop_adapter.py) (zero-init loop scaffold + per-token `COMMIT` gate, proven `EASY=1.00 / HARD=2.00` passes with `0.00` bit-exact `T=1` identity) onto frozen `4B–8B` open reasoning models.

## Repository Map
- [`counterpoint/model.py`](counterpoint/model.py) — Continuous-ODE `CounterpointLM`, 4-bank persistent MQA, `LoopCD` (`hidden_postnorm`, `hidden_rms`, `logits_adaptive`), `record_local_traj`
- [`counterpoint/operators/`](counterpoint/operators/) — Triton GatedDeltaNet (`local.py`, `gdn_triton.py`), 4-bank MQA (`global_attn.py`), 3-level AABB 2M-context router (`sparse_global.py`), SwiGLU (`refine.py`)
- [`counterpoint/mlx_runtime.py`](counterpoint/mlx_runtime.py) & [`counterpoint/hud_mlx.py`](counterpoint/hud_mlx.py) — Zero-PyTorch Apple Silicon MLX INT4 runtime, true single-op dispatch, live Routing HUD & OpenAI SSE server
- [`counterpoint/fast_decode.py`](counterpoint/fast_decode.py) & [`counterpoint/quant_int4.py`](counterpoint/quant_int4.py) — CUDA-Graph `StaticDecodeRunner` & Vertical-Packed Triton `W4A16` INT4 GEMV
- [`counterpoint/floodgates.py`](counterpoint/floodgates.py) — Zero-Rollback Floodgates v2 speculative decoder
- [`counterpoint/dynamic_loop_adapter.py`](counterpoint/dynamic_loop_adapter.py) — Non-destructive zero-init Dynamic Loop Adapter for frozen Transformers
- [`train/muon_pretrain.py`](train/muon_pretrain.py) — Streaming Parquet Muon+AdamW pretrainer & SmolTalk SFT pipeline
