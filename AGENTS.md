# Counterpoint — Agent Notes (v10)

## Non-Negotiable Architecture Thesis
Counterpoint is a neural virtual machine over token states:
- **Shared operator hardware** per VM core (`num_cores=2` in v10 champion): `LOCAL` (Signed-Householder Gated DeltaNet), `GLOBAL` (MQA/GQA or MLA + RoPE + QK-Norm + output gate + Hymba sinks + Persistent 2-Bank KV), `REFINE` (SwiGLU).
- **Token hidden state `h`** is machine state; **internal ticks** (`max_ticks=10`) are the clock.
- **One causal learned scheduler** chooses exactly one instruction per active token per tick: `LOCAL`, `GLOBAL`, `REFINE`, or `COMMIT`.
- **`COMMIT`** permanently halts that token, freezing its hidden state for all remaining ticks.
- **Do not** replace this with a fixed stacked hybrid, generic looped block, separate early-exit head, or MoE and call it Counterpoint.

## Code Layout
- `counterpoint/config.py` — validated dataclasses (`OperatorConfig`, `SchedulerConfig`, `CounterpointConfig`, `ControlTransformerConfig`, `ExperimentConfig`).
- `counterpoint/nn.py` — `RMSNorm`, `TickRMSNorm`, `TickProgramModulator`, `TokenEmbeddingHead`, fp32 RoPE.
- `counterpoint/operators/local.py`, `gdn_triton.py` — `GatedDeltaNetOp` (unbroken causal context, `signed_beta`, custom Triton 3.5.1 WY & 1-step decode + C++20 AVX-512 CPU). Opt-in ablation `local_v5.py` (`EnhancedGatedDeltaNetOp`).
- `counterpoint/operators/global_attn.py`, `mla_global.py` — `GlobalAttentionOp` (Flash SDPA + Hymba sinks + Persistent $K$-Bank KV) and `MLAGlobalAttentionOp` (`18×–96×` compressed latent KV).
- `counterpoint/operators/refine.py` — `RefineOp` (SwiGLU with sparse eval dispatch).
- `counterpoint/scheduler.py` — `CausalInstructionScheduler` (stateful $O(1)$, `use_residual_norm`, `price_conditioned` elastic dial, `active_max_ticks` extrapolation).
- `counterpoint/model.py` — `CounterpointLM` (2-core neural VM, `h0` input recall, hard 1-of-4 forward + ST counterfactual credit, persistent 2-bank KV cache).
- `counterpoint/fast_decode.py`, `counterpoint/fast_batched_decode.py` — zero-sync CUDA-Graph decode runners with zero-copy pre-baked Hymba sinks for Counterpoint, StaticHybrid, and Transformer.
- `counterpoint/control.py`, `counterpoint/static_hybrid.py` — matched 6L Modern Transformer and 6L Static GDN-Hybrid controls.
- `native/gdn_cpu.cpp`, `native/build.sh` — native C++20 AVX-512 + OpenMP CPU GDN kernel.
- `train/data.py`, `train/benchmark.py`, `train/eval_static_hybrid.py`, `train/run_v9_endurance.py` — deterministic mmap uint16 DataDecide loader & paired 2-way / 3-way benchmark harnesses.
- `eval/demo_generate.py`, `eval/statebench_extrap.py`, `eval/serving_bench.py`, `eval/scale_profile.py` — live VM trace demo, StateBench $S_3$ / MultiHopRecall, serving benchmarks, and 30M–1.3B scaling profile.
- `configs/counterpoint_v10_30m.yaml` — canonical v10 champion config (`512 B/tok`, beats both Transformer & StaticHybrid across 8M–25M tokens); `configs/counterpoint_v8_30m.yaml` — `18×` MLA extreme-KV variant (`256 B/tok`).
- `tests/test_invariants.py`, `tests/test_gdn_triton.py` — 63 tests covering causality, halting, ST gradient flow, 2-bank MQA & MLA KV caches, Triton WY gradchecks, and CUDA-Graph decode equivalence.
- `EXPERIMENTS.md` — full v2 → v10 honest experimental ledger (including rejected v5 ablation).

## Verification Rules
- Always run `PYTHONPATH=. .venv-cuda/bin/pytest -v` before claiming a change works.
- Never claim quality or speed wins from dummy data or training loss alone. Always report disjoint held-out NLL with paired bootstrap 95% CIs, shuffled-program ablation, elastic compute sweep, and measured synchronized latency + KV bytes.
- Keep large datasets in `/home/dell/data/counterpoint/` (never commit data or checkpoints).
