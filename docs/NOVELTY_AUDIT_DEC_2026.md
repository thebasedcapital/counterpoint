# Counterpoint Novelty Audit, Prior Art & Vanilla Comparison (Dec 2026)

*Date:* 2026-12-01  
*Baseline commit:* `0b617a82` (Counterpoint v13)

---

## 1. Executive Verdict: Has Anyone Published This Exact Idea?

**No exact match was found on arXiv or GitHub through December 2026.**

While **looped / recursive depth**, **linear-attention hybrids**, and **looped-LLM upcycling** became very active in 2025–2026, **no published paper or open-source repository combines Counterpoint's core triad**:

1. **Per-token heterogeneous instruction scheduling ("Neural VM"):** A causal $O(1)$ control unit that chooses **1 of 4 heterogeneous shared operators** — `LOCAL` (unbroken signed-$\beta$ Gated DeltaNet), `GLOBAL` (persistent multi-bank MQA/MLA + Hymba sinks), `REFINE` (SwiGLU), or `COMMIT` (halt) — on **every internal clock tick**, so different tokens dynamically synthesize completely different operator *programs* on the same shared hardware (e.g., autonomously choosing **97% `LOCAL`** on non-Abelian $S_3$ state tracking vs. mixed `L/G/R/C` on language modeling, with `+0.1742` nats shuffled-program degradation at 25M tokens).
2. **Zero-sync GPU-predicated CUDA-Graph serving with real elastic wall-clock speedup:** Custom predicated Split-K Triton MQA + pre-baked Hymba sinks inside static CUDA Graphs, turning a runtime continuous `compute_price` ($\lambda$) dial into real batched speedup (`−14.5%` wall-clock at `T=8192, B=64`, **`4.08×` faster** and **`3.80×` less VRAM** than a parameter-matched 6L Modern Transformer).
3. **Compressive VM-folding of pretrained hybrid LLMs (`Qwen3.5` / `Qwen3.8`):** Folding a pretrained GDN+GQA hybrid *down* into fewer shared VM cores (`2×` smaller KV cache, `20–75%` fewer weights) with a live per-token operator scheduler, differentiable `global_floor_loss`, 3-way `{L,G,R}` rhythm prior, `fp32` control/LoRA master weights, and elastic `compute_price` dial.

---

## 2. Adjacent 2025–2026 Prior Art (arXiv & GitHub)

Know these exact boundaries to avoid overclaiming novelty and to position future publications cleanly:

### A. Adaptive Per-Token Recursive Depth
| Work | Venue / Repo | Core Idea | Key Difference vs. Counterpoint |
|---|---|---|---|
| **Mixture-of-Recursions (MoR)** | NeurIPS 2025 · `github.com/raymin0223/mixture_of_recursions` | Per-token lightweight router assigns variable recursion depth over a shared Transformer block, resolving missing KV-cache and batched inference efficiency. | Loops a **homogeneous** `Attn + FFN` block (only picks *how many* loops). Counterpoint picks **which heterogeneous operator** (`LOCAL` vs `GLOBAL` vs `REFINE` vs `COMMIT`) on every tick. |
| **CHASE** (*Cache-Hole-Adapted Skip Exit for Looped SSMs*) | arXiv 2026 | Exit gates and cache-hole handling for early-exit in looped state-space / hybrid Mamba-Transformer LMs. | Fixed per-loop operator structure; no per-token heterogeneous instruction scheduler. |
| **MixerLoop** | arXiv 2026 | Loops Gated DeltaNet sequence mixers more often than dense FFNs inside looped LMs to cut projection FLOPs. | Static loop ratio (fixed schedule), not learned per-token operator routing. |
| **Tiny Recursive Reasoning w/ Mamba-2 Hybrid** | arXiv Mar 2026 | Replaces Transformer blocks in recursive reasoning scaffolds with Mamba-2 attention hybrids (e.g., ARC-AGI). | Static hybrid block looped uniformly, not a learned instruction-set VM. |

### B. Upcycling / Converting Pretrained LLMs into Looped Models
| Work | Venue / ID | Core Idea | Key Difference vs. Counterpoint |
|---|---|---|---|
| **LoopUS** | arXiv May 2026 (`2605.11011`) | Recasts pretrained non-looped LLMs into encoder + looped reasoning block + decoder with selective gating, random deep supervision, and confidence early-exit head. | Loops Transformer layers to **add** test-time depth (no KV or weight compression, no GDN/Attn/FFN operator routing). Counterpoint **folds** hybrid LLMs *down* to `2×` smaller KV and `20–75%` fewer weights with a per-token heterogeneous scheduler. |
| **UpLoop** | arXiv Oct 2026 (`2610.25004`) | Layer-wise recurrence with hidden-wise residual gates on attention & MLP branches, breaking $R=2$ saturation on Qwen baselines. | Expands depth in place; no compressive folding or heterogeneous operator selection. *(Note: hidden-wise residual gates are a clean potential upgrade for multi-tick Counterpoint stability.)* |
| **CAB** (*Attention Bridge*) | arXiv Sep 2026 | Cross-architecture distillation from Transformer teacher into Mamba student via an Attention Bridge. | Distills into a static Mamba student rather than a routed hybrid neural VM. |

### C. Fixed-Point Halting, OOD Depth Extrapolation & Deep Supervision
| Work | Venue / ID | Core Idea | Overlap & Relationship to Counterpoint |
|---|---|---|---|
| **Fixed-Point Reasoners** | arXiv Jun 2026 | Signal-propagation control and fixed-point convergence for deep looped Transformers. | Closest conceptual overlap with Counterpoint's `FP-Cos` Banach cosine contraction halting (`cos(h_t, h_{t-1}) >= 0.995`). |
| **Learned Stochastic Stopping** | arXiv Jun/Oct 2026 | Stochastic loop counts / learned stopping to reduce OOD extrapolation variance in looped Transformers. | Directly aligns with our observation on `PointerToSink` (`d=1..8`) that deterministic ID-only halting overfits clock depth. |
| **WISE** (*Attention Routing Stabilizes Early*) | arXiv 2026 | Shows attention support stabilizes faster than hidden states in recurrent-depth models, enabling sparse working-set reuse in later ticks. | Complementary to Counterpoint's persistent 2-bank shared KV (`kv_write_ticks`), which avoids rewriting KV on every tick. |
| **InfiLoop** & **Rectified Looped Transformers (RLT)** | arXiv 2026 | Loop-native decayed residuals / update clipping to prevent state blow-up across many test-time ticks. | Complementary to Counterpoint's `h0` input recall + `FP-Cos` halting (which eliminated `T=24..32` drift on 6×6 Sudoku). |
| **TRMP** (*Tiny Recursive Message Passing*, Salvatori et al.) | arXiv Oct 2026 (`2610.18649`) | Detached outer-loop deep supervision for recursive message-passing CSP solvers. | Directly inspired Counterpoint's `deep_supervision_ticks` + `detach_every` and raw-sequence 6×6 Sudoku CSP benchmark (`eval/sudoku_vm_bench.py`). |
| **Lexotomy** (Elder Plinius / Lysios Research) | 2026 | Token/logit steering & Sign-Preservation Law (multiplicative scaling vs. additive logit bias). | Relevant future upgrade for Counterpoint's `price_head`: multiplicative sign-preserving `COMMIT` scaling instead of pure additive bias. |

### D. Linear Attention / GDN & Heterogeneous Routing Building Blocks
| Work | Venue / Repo | Core Idea | Relationship to Counterpoint |
|---|---|---|---|
| **Gated DeltaNet** & **Gated DeltaNet-2** | ICLR 2025 / Late 2026 · `NVlabs/GatedDeltaNet`, `NVlabs/GatedDeltaNet-2` | Delta-rule linear attention; v2 decouples channel-wise erase ($b_t$) and write ($w_t$) gates with channel-wise decay. | Counterpoint uses signed-$\beta$ GDN as its `LOCAL` op; **GDN-2 is a high-value future drop-in upgrade for `LOCAL`.** |
| **DeltaProduct** | arXiv / GitHub 2025–2026 | Products of generalized Householder transitions for negative eigenvalues & non-Abelian group tracking. | Same theoretical motivation as Counterpoint's signed $\beta \in (0, 2)$ Householder reflection (`+7.0%` total / `+14.9%` final-pos on 2× OOD $S_3$). |
| **Routing Mamba (RoM)** | NeurIPS 2025 | MoE sparse routing across projection layers inside Mamba blocks. | Routes *within* Mamba projections (MoE style), not *across* heterogeneous GDN / Attention / FFN / Halt instructions. |
| **MoH / NAMOH / A-MoD / MERLIN / CLVR** | arXiv 2024–2026 | Attention-head routing (`MoH`), attention-based layer skipping (`A-MoD`), multi-state moment routing (`MERLIN`), cross-layer value routing (`CLVR`). | Single-family routing or layer skipping rather than a multi-operator tick-level neural VM. |

---

## 3. Counterpoint vs. Vanilla Model Benchmarks (Verified Snapshot, v13 `0b617a82`)

### A. Trained From Scratch (Exact Parameter, Data, Optimizer & Seed Parity)
| Benchmark | Vanilla `6L Modern Transformer` | `StaticHybrid-6L` | **Counterpoint (Ours)** | Delta vs. Vanilla |
|---|---:|---:|---:|---|
| **25M-Token DCLM LM** (`29M` params) | `5.3330` (`PPL 207.1`) | `5.2608` (`PPL 192.6`) | **`5.2342` (`PPL 187.6`)** | **`−19.5` PPL**, `18%` fewer ops (`9.86` vs `12.0`), **`9×` smaller KV** (`512` vs `4,608 B/tok`) |
| **Batched CUDA-Graph Decode** (`T=8192, B=64`, RTX 4000) | `57.30 ms/step` (`2,688 MB`) | `9.65 ms` (`788 MB`) | **`14.03 ms` (`708 MB`, `4,560 tok/s`)** | **`4.08×` faster**, **`3.80×` less VRAM**, `−14.5%` elastic wall-clock speedup |
| **OOD Compositional Reasoning** (`PointerToSink` `d=1..6`, trained `d≤3`) | `68.0%` ID / `50.8%` OOD | `72.1%` ID / `49.9%` OOD | **`100.0%` ID / `99.6%` OOD** (`256 B` KV) | **`+48.8%` OOD**, **`12×` smaller KV** (`92.6%` OOD out to `d=8` w/ `FP-Cos 0.995`) |
| **Raw-Sequence 6×6 Sudoku CSP** (`40K` puzzles, zero CoT) | `ood_18: 49.6%` / `ood_22: 9.0%` | `52.3%` / `10.5%` | **`53.1%` / `12.1%`** | **`1.34×` hard OOD** (`3.58×` on 8K data) |
| **$S_3$ Non-Abelian State Tracking** (`2×` OOD `T=96`) | `19.7%` (`12.5%` final) | `28.8%` (`19.5%`) | **`40.1%` (`34.4%` final)** | **`2.0×` acc / `2.75×` final-pos** (`97% LOCAL` learned autonomously) |
| **Latent `MultiHopRecall`** (zero CoT) | `14.8%` (`3,072 B` KV) | `12.4%` (`512 B`) | **`65.5%` (`512 B` KV)** | **`4.4×` accuracy**, `6×` smaller KV |
| **1.3B Scaling (`128K` ctx, `B=16`)** | `96.0 GiB` KV | — | **`2.0 GiB` (MQA) / `1.0 GiB` (MLA)** | **`48×–96×` smaller KV** |

### B. Upcycled HF Model: `Counterpoint-Qwen3.5-0.8B` (v13) vs. Vanilla `Qwen/Qwen3.5-0.8B`
Measured head-to-head on identical `8 × 512` FineWeb-Edu sequences (`bf16`, RTX 4000):

| Metric | Vanilla `Qwen/Qwen3.5-0.8B` | **Counterpoint-Qwen3.5-0.8B (v13)** | Delta |
|---|---:|---:|---|
| **Parameters** | `752.4M` (`24` layers) | **`604.1M` (`12` cores, `24` ticks)** | **`−19.7%` weights** (`148M` fewer params) |
| **KV Cache / Token** | `12,288 B/tok` (`6` attn layers) | **`6,144 B/tok` (`3` shared banks)** | **`2.0×` smaller KV** |
| **Prefill Throughput** (eager `bf16`) | `1,148 tok/s` | **`1,099 tok/s`** | Within `4.3%` |
| **Elastic Compute Dial** | Fixed (`24L`) | **`24.0 → 22.6 → 18.7` ops/tok** | Runtime speed/quality knob |
| **FineWeb-Edu Holdout NLL / PPL** | **`3.0042` (`PPL 20.17`)** | `3.7706` (`PPL 43.41`) | `+0.766` nats after `$1.05` / ~10M healing tokens (`85%` of fold gap closed) |

---

## 4. High-Value Future Upgrades Mined from 2026 Literature
1. **Upgrade `LOCAL` to Gated DeltaNet-2** (decoupled channel-wise erase/write gates + channel-wise decay) for stronger long-context recall without hurting state tracking.
2. **Sign-preserving multiplicative `price_head` scaling** (inspired by Lexotomy) to widen the fluent Pareto curve on the elastic `compute_price` dial without needing extreme additive biases.
3. **Hidden-wise residual gating per tick** (inspired by UpLoop) to prevent hidden-state saturation when scaling folded HF VMs beyond 24 ticks.
4. **Scaled Teacher KL distillation (`100M–500M` tokens)** on `Counterpoint-Qwen3.5-0.8B` (or `Qwen3.8`) to close the remaining `+0.77` nat gap to vanilla perplexity at `2×` smaller KV.
