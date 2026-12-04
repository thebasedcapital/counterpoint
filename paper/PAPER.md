# Thinking in Time, Not Layers

### Per-Token Neural Virtual Machines for Language Modeling

**Bhavesh B** · TBCResearch

> **Full Paper PDF:** [`counterpoint_paper.pdf`](counterpoint_paper.pdf)  
> **LaTeX Source:** [`main.tex`](main.tex) | [`Makefile`](Makefile) | [`references.bib`](references.bib)

***

## Abstract

Standard Transformers execute every token through the same fixed stack of $L$ layers, spending identical compute and per-layer key-value (KV) memory on a closing parenthesis `):` and a semantic bottleneck such as `TypeError`. **Counterpoint** replaces fixed layer stacks altogether with a **weight-tied continuous-ODE neural virtual machine** ($0$ fixed layers; $4$ shared cores in `Counterpoint-135M`) in which every token executes its own learned operator program on hardware:

- **`L` (Local: Signed-Householder Gated DeltaNet):** $O(1)$ contractive recurrent linear memory with depthwise short convolution, $\ell_2$-normalized keys, and optional signed-Householder eigenvalues $\beta \in (0, 1.85)$ for non-Abelian state tracking.
- **`G` (Global: 4-Bank Persistent MQA + Hymba Sinks):** Single-KV-head multi-query attention ($H_{\text{kv}}=1, D=64$) writing strictly to $4$ persistent depth banks ($1{,}024\,\text{B/tok}$ total, independent of $K$), optionally indexed by a 3-level pre-RoPE Axis-Aligned Bounding-Box (AABB) sparse router ($+16.25\,\text{B/tok}$, $+1.59\%$).
- **`R` (Refine: SwiGLU FFN):** $10{,}240$-wide SwiGLU channel-mixing core ($0$ cache, physically packed and skipped when unselected).
- **`C` (Commit: Clock-Blind Halt):** State-only early-exit instruction that permanently freezes $h_t$ for remaining ticks.

***

## Figures

### 1. Continuous-ODE Neural VM vs. Fixed-$L$ Transformer (`fig:arch`)
- **PDF Figure:** [`figures/fig1_architecture.pdf`](figures/fig1_architecture.pdf)

![Counterpoint Continuous-ODE Neural VM Architecture](figures/preview_fig1_architecture.png)

### 2. Live Apple M4 MLX INT4 Execution & Compute Price (`fig:m4`)
- **PDF Figure:** [`figures/fig2_m4_trace_and_dial.pdf`](figures/fig2_m4_trace_and_dial.pdf)

![Apple M4 MLX INT4 Trace and Throughput](figures/preview_fig2_m4_trace_and_dial.png)

### 3. Scratch Scaling (Base-105M to SFT-500M), 2× OOD Depth, and Training-Free LoopCD (`fig:scaling`)
- **PDF Figure:** [`figures/fig3_scaling_and_loopcd.pdf`](figures/fig3_scaling_and_loopcd.pdf)

![Scratch Scaling and LoopCD Recovery](figures/preview_fig3_scaling_and_loopcd.png)

### 4. Two-Million-Token Context in `2.03 GiB` KV on an 8 GB GPU (`fig:kv2m`)
- **PDF Figure:** [`figures/fig4_kv_and_2m_sparse.pdf`](figures/fig4_kv_and_2m_sparse.pdf)

![KV Footprint and 2M Sparse Global Latency and Recall](figures/preview_fig4_kv_and_2m_sparse.png)

***

## Empirical Summary

### Controlled 29M Architecture Validation (DataDecide DCLM)
- **24.58M-Token Endurance (6,000 steps, disjoint 64-batch holdout):** `Counterpoint-29M` achieves **187.59 PPL** (`5.2342` NLL) with `9.86` ops/token and `512 B/tok` KV, beating both a parameter-matched **6L Static GDN-Hybrid** (`192.63` PPL, `12.0` ops/token) and a **6L Modern Transformer** (`207.05` PPL, `4,608 B/tok` KV, `9.0×` larger) with non-overlapping 95% confidence intervals.
- **Algorithmic State Tracking:** On StateBench $S_3$ (trained $T=48$, evaluated $T=96$), `Counterpoint-29M` allocates `96.8%` of ticks to $\mathsf{L}$ autonomously, and signed-Householder eigenvalues $\beta \in (0, 2)$ raise $T=96$ final-position accuracy from `19.5%` to `34.4%` (`+14.9` points). On latent 8-node multi-hop recall without chain-of-thought, it reaches `65.5%` in-distribution accuracy (`100.0%` 1-hop, `79.3%` 2-hop) versus `12.4%–14.8%` near-chance controls.

### Counterpoint-135M Scratch Scaling (~$60 Total Cloud Compute)
| Checkpoint | Tokens | Cloud Val PPL ($K=12/16/20$) | 5-Dom. Mean PPL ($K=16$) | Merge-Sort | Math Proof | Passkey | Routing ($\mathsf{L}/\mathsf{G}/\mathsf{R}/\mathsf{C}$ %) |
|---|---:|---|---:|---:|---:|---:|---|
| Base-105M | `104.6M` | `32.39 / 31.73 / 31.71` | `30.78` | `4.42` | `6.48` | `50.98` | `45.7 / 28.2 / 25.1 / 0.9` |
| **Base-500M** | **`498.8M`** | **`13.84 / 14.76 / 15.70`** | **`16.03`** (`14.06` at $K=12$ + LoopCD) | **`2.77`** | `4.99` (`4.64` at $K=12$) | `14.42` (`7.75` at $K=12$ + LoopCD) | `39.1 / 20.0 / 38.6 / 2.4` |
| SFT-105M | `+28.0M SFT` | `9.84 / 9.61 / 9.58` | `26.13` | `3.73` | `6.02` | `10.77` | `48.4 / 21.1 / 29.1 / 1.4` |
| **SFT-500M** | **`+50.5M SFT`** | **`6.34 / 6.26 / 6.25`** | **`14.22`** (`54.60%` Acc; `55.26%` at $K=20$) | **`2.17`** | **`3.95`** (`3.89` at $K=32$) | **`5.95`** (`5.52` w/ LoopCD) | `35.1 / 25.5 / 38.2 / 1.2` |

- **OOD Depth Extrapolation:** SFT-500M holds `14.22` ($K=16$), `14.27` ($K=20$), and `14.41` PPL ($K=32$, $2\times$ training depth, `55.20%` top-1 accuracy).
- **Causal Per-Token Schedules:** Permuting learned schedules across tokens degrades NLL by `+0.3693` to `+0.6342` nats.

### Native Hardware Serving, LoopCD, Self-Speculation, and 2M-Token Context
- **Apple M4 MLX INT4 (`97.29 MB` total, `61.05 MB` VM, `0.06 s` warm load):** True single-operator dispatch delivers `104.3 tok/s` ($K=16, p=0.0$), **`160.1 tok/s`** at $p=0.05$ (`+53.5%` wall-clock gain vs. flat `99.1` to `99.4 tok/s` under zero-sync masking), and `187.2 tok/s` at $K=8$ with LoopCD. Syntax delimiters (`):`, `\n`, `")`, `:`) halt in `5–6` ticks (`4.43–5.23 ms`), `2.15×` faster than full 16-tick semantic tokens (`9.80–12.59 ms`).
- **NVIDIA RTX 4000 CUDA-Graph & Triton W4A16:** Static CUDA-Graph execution achieves `68.3`, `90.0`, and `130.4 tok/s` in BF16 (`271.2 MiB` VRAM) and `59.8`, `77.8`, and `113.5 tok/s` in vertical-packed Triton INT4 (`55.25 MB` VM weights, `3.76×` compression, `158.4 MiB` total VRAM).
- **Training-Free LoopCD:** Contrasting midpoint $s=0.5$ against $s=1.0$ lifts `55.25 MB` packed Triton INT4 (`25.24` PPL, `49.62%` acc) and groupwise INT4 (`25.11` PPL, `50.44%` acc) past unquantized BF16 (`26.13` PPL, `48.62%` acc) on SFT-105M.
- **Zero-Shot ODE Self-Speculation:** Drafting at shallow depth $K_{\text{draft}} \in \{4,6,8\}$ with a trajectory-emitting Triton GDN rollback kernel reaches `3.99 tok/step` ($K=8$ to $K=16$) and `1.28×` lossless wall-clock speedup (`11.94 tok/s` eager, $K=4$ to $K=16$).
- **Two-Million-Token Sparse Global Retrieval:** 3-level pre-RoPE AABB routing (`1,040.25 B/tok` total, `+1.59%` overhead) fits `2,097,152` tokens in **`2,080.51 MiB` (`2.03 GiB`)** on an `8 GB` RTX 4000 with **100% (`3/3`) needle recall** at `0.864 ms/tick` flat (`22.4×` faster than dense MQA at `256K`; dense MQA hits OOM at `1M` and `2M`).
- **Non-Destructive Dynamic Loop Grafting:** Zero-init workspace entry preserves $T=1$ bit-exact identity (`0.00` discrepancy) while lifting accuracy on a frozen 6-layer stem from `49.29%` to `100.0%` (`1.00` pass on easy tokens, `2.00` passes on hard tokens).

### Cross-Domain Physics Transfer (PENNe Mechanisms)
- **Many-Body Residual Supervision:** The top `20%` of tokens account for `80.04%` of positive deep-tick gain (`1.53×` passkey enrichment; `41.44%` of Python tokens solved by $K=4$). A 120-step low-rank plus scheduler fine-tune on `Base-500M` (`1.42 GiB` VRAM) beats matched standard cross-entropy across $K=12/16/20$ (`11.00` vs. `11.21` mean PPL at $K=16$; passkey `4.43` vs. `4.84`; Python `1.97` vs. `2.01`), with the expected broad-web validation trade-off (`61.28` vs. `60.13` PPL).
- **Range-Split Global Attention:** Per-bank local-window key freezing ($d \le 64$) skips `40.38%` of short-range recomputation while improving zero-shot `SFT-500M` perplexity (`14.221` to `14.164`, retrieval `5.948` to `5.850`). At `2,097,152` tokens, tightening the local window from `512` to `64` with `B=2` far-field blocks reduces attended tokens `7.9×` (`1,538` to `194`), preserves `3/3` recall, and raises needle value cosine from `0.432` to `0.806`.
- **Origin Restoring Spring and Extreme Depth ($K=64$):** Stock `SFT-500M` stays coherent at `4×` training depth (`K=64`, `16.12` PPL, `52.3%` accuracy) with contracting state norms. Adding a restoring spring toward $h_0$ lifts `SFT-500M` at $K=16$ to `13.99` PPL (`55.3%` accuracy), beats baseline at every depth $K=16\dots 64$ ($k_s=0.01$), and trims `Base-500M` drift at $K=48$ from `20.87` to `19.81` ($k_s=0.05$).
- **Diagonal-Curvature Implicit Adjoint:** Keeps 29M training memory flat at `1,138 MiB` from $K=8$ to $K=64$ (`4.62×` below BPTT at $K=32$; BPTT hits OOM at $K=64$) and beats 2-step and 4-step Jacobian-free phantom baselines at $K=24$ (`3,922` vs. `4,777` and `4,040` PPL), while full BPTT retains higher per-step sample efficiency (`2,704` PPL).
- **Negative Result on Anderson Acceleration:** Global mixing degrades `SFT-500M` (`14.22` to `41.15` PPL at $K=16$) and intra-core resets halve the loss (`22.08` at $K=12$) yet still trail Euler stepping, confirming Counterpoint executes heterogeneous operator programs rather than an autonomous fixed-point map; residual-norm halting ($\epsilon=0.05$) trims `1.94%` of ticks at `14.20` PPL.

***

## Limitations

- **`~0.18×` Chinchilla Token Budget:** `Counterpoint-135M` (`498.8M` base + `50.5M` SFT tokens, `~$60` compute) is an architecture and runtime proof rather than a frontier general-knowledge model.
- **High-Batch Routing Divergence:** Per-token $\mathsf{C}$ gating yields full wall-clock speedups at batch size $B=1$ on unified memory; large-batch GPU serving still incurs predication overhead when unhalted tokens keep a tick active.
- **Synthetic 2M Haystack Scope:** The `2,097,152`-token benchmark validates exact KV memory accounting and `3/3` needle recall on cluster-structured haystacks rather than end-to-end perplexity of a model pretrained at 2M sequence length.

***

## Building the Paper Locally

```bash
cd paper
make all        # Compiles counterpoint_paper.pdf (via tectonic) + page_previews/*.png
make clean      # Removes build intermediates, PDF, and previews
```

## Paper Structure
- [`sections/01_intro.tex`](sections/01_intro.tex): Introduction and Motivation
- [`sections/02_architecture.tex`](sections/02_architecture.tex): Continuous-ODE Virtual Machine, Causal Scheduler, Four Operators, AABB Router, and Dynamic Loop Adapter
- [`sections/03_training_inference.tex`](sections/03_training_inference.tex): Pretraining Recipe, LoopCD, Zero-Rollback Speculation, CUDA-Graph W4A16, and Apple Silicon Runtime
- [`sections/04_experiments.tex`](sections/04_experiments.tex): Experimental Evaluation
- [`sections/05_discussion.tex`](sections/05_discussion.tex): Limitations, Broader Impact, and Future Directions
- [`sections/06_related_work.tex`](sections/06_related_work.tex): Related Work
