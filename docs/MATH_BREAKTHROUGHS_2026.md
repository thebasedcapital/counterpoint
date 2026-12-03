# 2026 Mathematical & Theoretical CS Scout Report for Counterpoint (v4)

**Prepared:** November 30, 2026  
**Target Codebase:** `/home/dell/Projects/counterpoint` (Counterpoint v3 Neural VM LM)  
**Scope:** Real, search-verified 2026 breakthroughs (especially Aug–Nov 2026 plus top 2026 STOC/FOCS/ICML/NeurIPS/CDC results) audited for honest mathematical transferability to Counterpoint's `LOCAL` (Gated DeltaNet), `GLOBAL` (Persistent 2-Bank MQA), `REFINE` (SwiGLU), `COMMIT` (causal scheduler), and `8 -> 32` tick test-time extrapolation.

---

## Executive Summary: Top 5 Actionable Ideas for Counterpoint v4

| Priority | Idea | 2026 Source | Counterpoint Target | Cost / Risk |
|---|---|---|---|---|
| **1** | **Unlock Negative Eigenvalues in `LOCAL` ($\beta_t \in (0, 2)$)** | *StateBench* (`arXiv:2611.03094`, Nov 2026) + Householder / DeltaProduct theory | [`counterpoint/operators/local.py`](file:///home/dell/Projects/counterpoint/counterpoint/operators/local.py#L314-L315) | **Zero extra params**, zero kernel signature change; directly exits the aperiodic Krohn–Rhodes wall |
| **2** | **Input Recall ($h_0$ Anchor) + Outer Norm / Contractive Damping** | *Stability & Generalization in Looped Transformers* (`arXiv:2604.15259`, Nov 2026 rev.) + *Cost of Long Memory* (`arXiv:2610.08816`, Nov 2026 rev.) + *OperLoop* (`arXiv:2609.37379`, Sep 2026) | [`counterpoint/model.py`](file:///home/dell/Projects/counterpoint/counterpoint/model.py#L267-L383), [`counterpoint/nn.py`](file:///home/dell/Projects/counterpoint/counterpoint/nn.py#L37-L97) | Tiny param delta ($<0.2\%$); directly targets `8 -> 32` tick stability & extrapolation |
| **3** | **TAPS Progress-vs-Fluctuation Online Step Scaling** | *Scheduling Recursive Reasoning in Looped Transformers* (`arXiv:2609.36653`, Sep 2026) | [`counterpoint/model.py`](file:///home/dell/Projects/counterpoint/counterpoint/model.py#L236-L383) | Replaces clamped `tick_scale[min(tick, 7)]` with trajectory-adaptive $\eta_t$; zero extra KV bytes |
| **4** | **Optimal-Stopping Threshold + Fixed-Point Residual for `COMMIT`** | *Optimal Stopping of Self-Refining Foundation Models* (`arXiv:2608.10729`, Aug 2026) + *FPRM* (`arXiv:2606.18206`, Nov 2026 rev.) | [`counterpoint/scheduler.py`](file:///home/dell/Projects/counterpoint/counterpoint/scheduler.py#L109-L176) | Gives `COMMIT` a monotone threshold structure conditioned on $\|\Delta h_t\|$ and `compute_price` |
| **5** | **Decoupled Erase/Write & Right-Preconditioned Write Keys (`GDN-2` + `OSDN`)** | *Gated DeltaNet-2* (`arXiv:2605.22791`, May 2026) + *OSDN* (`arXiv:2605.13473`, May 2026) + *KLA* (`arXiv:2605.08587`, May 2026) | [`counterpoint/operators/local.py`](file:///home/dell/Projects/counterpoint/counterpoint/operators/local.py#L248-L335), Triton WY kernel | Keeps $S_t \in \mathbb{R}^{D_k \times D_v}$ and chunkwise WY intact; requires small Triton/C++ kernel update |

---

## 0. Mathematical Audit of Counterpoint v3 (Baseline Facts)

Inspecting the actual v3 implementation reveals four exact mathematical constraints that explain both v3's strengths and its structural ceilings:

1. **`LOCAL` is restricted to positive transition eigenvalues (aperiodic monoids only):**
   In [`counterpoint/operators/local.py`](file:///home/dell/Projects/counterpoint/counterpoint/operators/local.py#L311-L315) and [`_gdn_fused_recurrent_fwd_kernel`](file:///home/dell/Projects/counterpoint/counterpoint/operators/local.py#L48-L51), keys are L2-normalized ($\|k_t\|_2 \approx 1$), decay is $\alpha_t = \exp(-F.\text{softplus}(-a_{\text{raw}})) \in (0, 1]$, and $\beta_t = \sigma(b_{\text{raw}}) \in (0, 1)$. The homogeneous transition operator on state $S_{t-1}$ is:
   $$A_t = \alpha_t \left(I - \beta_t k_t k_t^\top\right)$$
   Because $\|k_t\|_2 = 1$ and $\beta_t \in (0, 1)$, the eigenvalues of $A_t$ are $\alpha_t$ (multiplicity $D_k - 1$) and $\alpha_t (1 - \beta_t) \in (0, 1)$ — **strictly positive**. There are zero negative eigenvalues (no Householder reflections, no rotations, no parity flips).
2. **`h` evolution has no input recall ($h_0$) in the operators and no contractive damping:**
   In [`counterpoint/model.py`](file:///home/dell/Projects/counterpoint/counterpoint/model.py#L382), states evolve by pure additive Euler steps $h_{t+1} = h_t + \Delta_t$. Only `CausalInstructionScheduler` sees `h0` (via `delta_norm(h - h0)` in [`counterpoint/scheduler.py`](file:///home/dell/Projects/counterpoint/counterpoint/scheduler.py#L129)); `LOCAL`, `GLOBAL`, and `REFINE` never receive `h0` after tick 0, and for `tick >= max_ticks`, `TickRMSNorm`, `TickProgramModulator`, `tick_head_scale`, `tick_scale`, and `tick_embed` all **clamp** to index `max_ticks - 1`.
3. **`COMMIT` has no monotone stopping parameterization and weak ST credit:**
   In [`counterpoint/model.py`](file:///home/dell/Projects/counterpoint/counterpoint/model.py#L371-L375), `st_credit` computes `((p_ops - p_ops.detach()).unsqueeze(-1) * stacked.detach()).sum(dim=-2)` over the 3 active ops (`LOCAL`, `GLOBAL`, `REFINE`). `COMMIT` receives no direct `stacked` counterfactual term — it only learns via `expected_compute * price_coef` and downstream `survival` weighting, while [`CausalInstructionScheduler`](file:///home/dell/Projects/counterpoint/counterpoint/scheduler.py#L51-L57) predicts all 4 logits from a generic 3-layer MLP with no residual-convergence signal $\|\Delta h_t\|$.
4. **Persistent 2-Bank KV is already structurally sound:**
   `kv_write_ticks: [1, 4]` in [`configs/counterpoint_v3_30m.yaml`](file:///home/dell/Projects/counterpoint/configs/counterpoint_v3_30m.yaml#L28) keeps KV cache at $512\text{ B/tok}$ ($9.0\times$ smaller than the 6L Transformer control), constant even when extrapolating `8 -> 32` ticks.

---

## Tier 1: Directly Actionable Mathematical Transfers (Counterpoint v4)

### T1.1 Breaking the Aperiodic Wall in `LOCAL` via Signed Eigenvalues ($\beta_t \in (0, 2)$)

- **2026 Source:** Jackson Petty, William Merrill, and Ashish Sabharwal, *"A Fine-Grained Hierarchy and Benchmark for State Tracking in Language Models"* (Nov 2026, [arXiv:2611.03094](https://arxiv.org/abs/2611.03094)). Builds on Householder linear-RNN expressivity theory (*DeltaProduct*, Siems et al.).
- **The Math / Theorem:** Using the **Krohn–Rhodes decomposition** of finite monoids, Petty, Merrill & Sabharwal prove a 4-tier hierarchy of state tracking:
  1. **$r$-trivial** (immutable assignments),
  2. **Aperiodic** (mutable overwrite assignments; group-free monoids),
  3. **Soluble** (self-referential updates / solvable groups),
  4. **General finite** (swaps, permutations like $S_5$, $NC^1$-complete).
  Crucially, they prove that **Gated DeltaNet restricted to positive eigenvalues can express all *aperiodic* problems, but fails length-generalization on *soluble* and *general finite* state tracking**, whereas generalized Householder reflections require negative eigenvalues ($1 - \beta_t < 0$). Even frontier pretrained hybrids failed soluble state tracking in **StateBench** (up to 64K state changes).
- **Transfer to Counterpoint v4:**
  In [`counterpoint/operators/local.py`](file:///home/dell/Projects/counterpoint/counterpoint/operators/local.py#L315), replace:
  $$\beta_t = \sigma(b_{\text{raw}}) \in (0, 1) \quad \Longrightarrow \quad \beta_t = 2\,\sigma(b_{\text{raw}}) \in (0, 2)$$
  (or keep the conservative bias initialization `local_beta_bias = -1.5` so at init $\beta_t \approx 0.36$, safely positive, while allowing the network to push $\beta_t > 1$ up to $2$ on heads/tokens that need sign flips, parity, or $Z_n$/dihedral rotations!).
  - **Check Triton/C++ kernels:** In `_gdn_fused_recurrent_fwd_kernel`, `gdn_chunk_wy`, and `gdn_chunk_wy_triton`, `A = I + beta * decay_strict * (K K^T)` remains **strictly unit lower-triangular** regardless of whether $\beta_t \in (0, 1)$ or $\beta_t \in (0, 2)$! So `solve_triangular` remains exact and the kernel API does not even change (verify fp16 numeric range of `A^{-1}` when $\beta_t \to 2$ over chunk size $C=64$; doing the triangular solve in `float32`, which `gdn_chunk_wy` already does on line 127–132, preserves stability!).
- **Falsification Test:**
  1. Run existing [`tests/test_gdn_triton.py`](file:///home/dell/Projects/counterpoint/tests/test_gdn_triton.py) gradcheck with $\beta_t \in (0, 2)$ in fp16/fp32 to verify numerical stability of WY chunking.
  2. Evaluate a trained v4 (`2*sigmoid`) vs v3 (`sigmoid`) checkpoint on synthetic Krohn–Rhodes probes (aperiodic vs. cyclic/parity $Z_2, Z_4$ and $S_3$ soluble/non-solvable tracking at $T=512 \to 2048$) plus paired DataDecide 262k held-out NLL. **Falsified if:** WY chunking exhibits gradient spikes at $\beta > 1$ or NLL / soluble-tier accuracy shows zero improvement over v3.

---

### T1.2 Decoupled Erase/Write & Right-Preconditioned Keys in `LOCAL` (`GDN-2` + `OSDN` + `KLA`)

- **2026 Sources:**
  - Ali Hatamizadeh, Yejin Choi, Jan Kautz, *"Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention"* (May 2026, [arXiv:2605.22791](https://arxiv.org/abs/2605.22791)).
  - Chenyu Zhou, Hongpei Li et al., *"OSDN: Improving Delta Rule with Provable Online Preconditioning in Linear Attention"* (May 2026, [arXiv:2605.13473](https://arxiv.org/abs/2605.13473)).
  - Neehal Tumma, Noel Loo, Daniela Rus, *"Preconditioned DeltaNet: Curvature-aware Sequence Modeling for Linear Recurrences"* (Apr 2026, [arXiv:2604.21100](https://arxiv.org/abs/2604.21100)).
  - Jiaxuan Zou, Ruifeng Ren, Yong Liu, *"Kaczmarz Linear Attention"* (May 2026, [arXiv:2605.08587](https://arxiv.org/abs/2605.08587)).
- **The Math:**
  1. **KLA (`2605.08587`)** derives $\beta_t = \frac{\eta_t}{\|k_t\|_2^2 + \varepsilon}$ from the Kaczmarz projection onto $S^T k_t = v_t$. Because Counterpoint already L2-normalizes $k_t$ (`local.py:312`), Counterpoint is already running unit-key Kaczmarz — *unless* keys are preconditioned!
  2. **OSDN (`2605.13473`)** proves that **right-preconditioning** the online least-squares problem $\frac{1}{2}\|S_t k_t - v_t\|^2$ with diagonal preconditioner $D_t = \mathrm{Diag}(d_t)$ is **algebraically equivalent to scaling only the write-side key** $\tilde{k}_t = d_t \odot k_t$, keeping the read key $k_t$ unchanged and preserving state shape $S_t \in \mathbb{R}^{D_k \times D_v}$ and chunkwise WY!
  3. **Gated DeltaNet-2 (`2605.22791`)** decouples scalar $\beta_t$ into a channel-wise key-side erase gate $\mathbf{b}_t \in [0, 1]^{D_k}$ and a channel-wise value-side write gate $\mathbf{w}_t \in [0, 1]^{D_v}$ with diagonal decay $\mathbf{D}_t = \mathrm{Diag}(\boldsymbol{\alpha}_t)$:
     $$\mathbf{S}_t = \left(\mathbf{I} - \mathbf{k}_t (\mathbf{b}_t \odot \mathbf{k}_t)^\top\right) \mathbf{D}_t \mathbf{S}_{t-1} + \mathbf{k}_t (\mathbf{w}_t \odot \mathbf{v}_t)^\top$$
     Notice that **OSDN's $\tilde{k}_t = d_t \odot k_t$ and GDN-2's $(\mathbf{b}_t \odot \mathbf{k}_t)$ share the exact same algebraic form**: asymmetric read vs. write keys!
- **Transfer to Counterpoint v4:**
  - **Low-friction variant (OSDN-style preconditioned write key):** Keep `qkvab_proj` scalar $\alpha_t, \beta_t$ for minimal kernel churn, and add a lightweight per-head diagonal preconditioner $d_t \in \mathbb{R}^{D_k}_{>0}$ (either learned per-tick/input-conditioned via $\mathrm{softplus}$ or online hypergradient) forming $\tilde{k}_t = d_t \odot k_t$ on the write side, with KLA normalization $\beta_t = \frac{\eta_t}{\langle k_t, \tilde{k}_t \rangle + \varepsilon}$ so the rank-1 update remains contractive/stable when $d_t \neq \mathbf{1}$.
  - **Full GDN-2 variant:** Decouple `b_t` (key-side erase) and `w_t` (value-side write) so tokens that only want to *inject* a new fact without erasing an active key slot (or *clear* a stale slot without writing noise) don't interfere across ticks.
- **Falsification Test:** Compare v3 `LOCAL` vs. asymmetric write-key `LOCAL` on associative recall / multi-query NIAH and DataDecide held-out NLL at matched parameter count and measured Triton fwd+bwd ms. **Falsified if:** Triton chunkwise WY latency increases $>15\%$ without improving associative recall or held-out NLL by $>0.01$ nats.

---

### T1.3 Input Recall ($h_0$ Anchor) + Contractive Damping for `8 -> 32` Tick Extrapolation

- **2026 Sources:**
  - Asher Labovich, *"Stability and Generalization in Looped Transformers"* (Apr 2026, updated Nov 2026, NeurIPS 2026, [arXiv:2604.15259](https://arxiv.org/abs/2604.15259)).
  - Yuheng Song, *"The Cost of Long Memory: State, Context, and Stability Complexity in Sequence Models"* (Sep 2026, revised Nov 25, 2026, [arXiv:2610.08816](https://arxiv.org/abs/2610.08816)).
  - Yulong Huang et al., *"Looped Transformers as Optimizers"* (`OperLoop`, Sep 2026, [arXiv:2609.37379](https://arxiv.org/abs/2609.37379)).
- **The Math / Theorems:**
  - **Labovich (`2604.15259`)** analyzes looped architectures along three axes — **local attractivity**, **input-dependence**, and **geometry** — and proves that combining **input recall** (re-injecting initial input $h_0$ into the recurrent state) with **outer normalization** guarantees stable backward gradients and test-time extrapolation to more iterations/harder inputs.
  - **OperLoop (`2609.37379`)** models looped state updates as fast-weight optimization steps and proves that **explicit state decay** (fixing input-map mismatch) outperforms pure additive residuals $h_{t+1} = h_t + \Delta_t$.
  - **Song (`2610.08816`)** proves that uniformly contractive dynamics trade off memory horizon against **contraction margin** — driving dynamics toward **criticality** (contraction factor near $1$) is required for long-range algebraic memory, while uncontrolled expansion breaks stability.
- **Transfer to Counterpoint v4:**
  Right now [`counterpoint/model.py`](file:///home/dell/Projects/counterpoint/counterpoint/model.py#L382) runs $h_{t+1} = h_t + \Delta_t$ with **zero $h_0$ recall in the operators** and **zero outer damping/normalization**. Replace the bare residual update with an edge-of-criticality anchored update:
  $$h_{t+1} = (1 - \lambda_t) h_t + \lambda_t h_0 + \eta_t \Delta_t \quad \text{(optionally followed by RMSNorm or bounded by } \lambda_t \in [0, \lambda_{\max}]\text{)}$$
  Alternatively (preserving clean residual gradient flow at tick 0), inject a learned low-rank recall projection $W_{\text{recall}} h_0$ into `h_in` inside [`TickProgramModulator.apply_in`](file:///home/dell/Projects/counterpoint/counterpoint/nn.py#L88-L91) and add explicit small decay $\lambda_t = \sigma(c_t) \cdot \lambda_{\max}$ (e.g., $\lambda_{\max} \approx 0.05\text{–}0.1$) pulling $h$ back toward $h_0$ (or $0$) so 32-tick trajectories remain locally attractive instead of drifting out-of-distribution when `TickRMSNorm` clamps at tick 7!
- **Falsification Test:** Train with `max_ticks = 8` and evaluate at `active_max_ticks in {8, 16, 24, 32}` (with `compute_price = 0.0` or low price so tokens actually run deeper). Measure NLL stability curve across ticks $8 \to 32$ and $\|h_t\|_2$ norm growth. **Falsified if:** 32-tick NLL degrades relative to 8-tick NLL at the same rate as v3, or 8-tick NLL worsens by $>0.005$ nats.

---

### T1.4 TAPS Progress-vs-Fluctuation Dynamic Step Scaling (Zero-Clamp Tick Extrapolation)

- **2026 Source:** Boyuan Wang et al., *"Scheduling Recursive Reasoning in Looped Transformers"* (`TAPS`, Sep 2026, [arXiv:2609.36653](https://arxiv.org/abs/2609.36653)).
- **The Math:** Looped updates $\mathbf{X}_{k+1} = \mathbf{X}_k + \eta_k \mathbf{\Delta}_k$ normally use fixed step size $\eta_k = 1$ (or in Counterpoint, a static `tick_scale[min(tick, 7)]`). TAPS analyzes terminal loss sensitivity wrt $\eta_k$ and decomposes it into two online-measurable components:
  1. **Persistent-progress:** directional alignment across consecutive steps ($\langle \Delta_t, \Delta_{t-1} \rangle$ or running EMA $\bar{\Delta}_t$),
  2. **Centered-fluctuation:** variance / oscillation around the trajectory ($\|\Delta_t - \bar{\Delta}_t\|^2$).
  When persistent progress dominates, $\eta_t$ scales up; when centered fluctuation spikes (oscillating around a fixed point), $\eta_t$ dampens smoothly — working **both** at inference without retraining and during training (up to $1.56\times$ wall-clock speedup at matched accuracy in Wang et al.).
- **Transfer to Counterpoint v4:**
  Maintain an $O(1)$-per-token running state vector $\bar{\Delta}_t$ (or simply $\Delta_{t-1}$ alongside existing `prev_op` in [`counterpoint/model.py`](file:///home/dell/Projects/counterpoint/counterpoint/model.py#L202)) and compute a causal scalar step-size multiplier $\eta_t$ from:
  $$p_t = \frac{\langle \Delta_t, \bar{\Delta}_{t-1} \rangle}{\|\Delta_t\|\,\|\bar{\Delta}_{t-1}\| + \varepsilon}, \qquad f_t = \frac{\|\Delta_t - \bar{\Delta}_{t-1}\|^2}{\|\Delta_t\|^2 + \|\bar{\Delta}_{t-1}\|^2 + \varepsilon}$$
  modulating `delta = eta_t(p_t, f_t) * delta` (bounded in e.g. $[0.25, 1.5]$). Unlike `tick_scale[min(tick, 7)]`, $(p_t, f_t)$ is **completely time-translation invariant** — it works natively at tick 9, 16, or 32 without clamping!
- **Falsification Test:** First test TAPS-style dampening **purely at inference** on an existing v3 checkpoint when extrapolating `active_max_ticks: 8 -> 32` (sweep dampening sensitivity on $f_t$). Then test end-to-end training. **Falsified if:** dampening oscillatory tokens at ticks $8\text{–}32$ fails to beat clamped `tick_scale` on NLL or convergence speed.

---

### T1.5 Optimal-Stopping Threshold + Fixed-Point Residual Signal for `COMMIT`

- **2026 Sources:**
  - Kim Hammar, Tansu Alpcan, and Emil C. Lupu, *"Optimal Stopping of Self-Refining Foundation Models"* (Aug 2026, [arXiv:2608.10729](https://arxiv.org/abs/2608.10729), CDC).
  - Sajad Movahedi, Antonio Orvieto et al., *"Fixed-Point Reasoners: Stable and Adaptive Deep Looped Transformers"* (`FPRM`, Jun 2026, revised Nov 2026, NeurIPS 2026, [arXiv:2606.18206](https://arxiv.org/abs/2606.18206)).
- **The Math:**
  - **Hammar, Alpcan & Lupu (`2608.10729`)** prove that under Markovian monotone quality transitions with diminishing returns $x_{k+1} = \min(1, \max(x_k, f(x_k, w_k)))$, the optimal stopping policy $\mu^\star$ against cumulative compute cost is **not** an arbitrary state-dependent classifier: it reduces to a **tick-dependent scalar threshold rule**: stop iff quality/progress statistic $x_k \ge \alpha_k(\lambda)$, where threshold $\alpha_k$ is monotone in payoff/price!
  - **FPRM (`2606.18206`)** proves that with pre-norm + residual scaling, latent trajectories converge toward a fixed point $\mathbf{z}_\infty$, and the **step-residual magnitude** $\|\mathbf{z}^i - \mathbf{z}^{i-1}\| < \epsilon$ acts as a zero-overhead adaptive halting signal.
- **Transfer to Counterpoint v4:**
  1. Feed the **causal step-residual ratio** $r_t = \log\left(\frac{\|\Delta_{t-1}\|_2}{\|h_t\|_2 + \varepsilon} + \varepsilon\right)$ and relative change $\frac{\|h_t - h_0\|_2}{\|h_t\|_2 + \varepsilon}$ explicitly as scalar features into [`CausalInstructionScheduler`](file:///home/dell/Projects/counterpoint/counterpoint/scheduler.py#L128-L147) (currently `delta_norm(h - h0)` RMS-normalizes away the *magnitude* of convergence!).
  2. Parameterize the `COMMIT` logit as a **thresholded stopping margin**:
     $$\ell_{\text{COMMIT}}(t) = s_{\text{stop}} \cdot \Big( q_\theta(h_t, r_t) - \alpha_t(\lambda) \Big)$$
     where $\alpha_t(\lambda) = a_t - b \cdot \log(1 + 100\lambda)$ is monotonically decreasing in `compute_price` $\lambda$ (higher price $\implies$ lower quality threshold $\implies$ earlier halting by construction, guaranteeing monotone Pareto curves!).
- **Falsification Test:** Compare v3's unconstrained `COMMIT` logit vs. magnitude-aware thresholded `COMMIT` across the full `compute_price` sweep $\lambda \in [0, 0.03]$ (like the table in [`README.md`](file:///home/dell/Projects/counterpoint/README.md#L41-L46)). **Falsified if:** Pareto frontier (NLL vs. Mean Ops/token) does not strictly dominate or tie v3 with cleaner monotonicity across unseen prices $\lambda$.

---

## Tier 2: Structural / Proof-Technique Inspirations (Needs Prototyping)

### T2.1 Multi-Tick Counterfactual Credit & Decoupled STE Temperatures
- **2026 Sources:**
  - Ruochen Jiao, Besnik Fetahu, Zhenyu Shi, Priyanka Nigam, *"CounterRoute: Self-Routed Reasoning via Hierarchical Counterfactual Credit Assignment"* (Sep 2026, [arXiv:2609.29109](https://arxiv.org/abs/2609.29109)).
  - Rushi Shah et al., *"Improving Discrete Optimisation Via Decoupled Straight-Through Estimator"* (Feb 2026 rev., [arXiv:2410.13331](https://arxiv.org/abs/2410.13331)).
- **Why it matters:** In [`counterpoint/model.py`](file:///home/dell/Projects/counterpoint/counterpoint/model.py#L371-L375), `st_credit` uses the **same** softmax temperature $\tau = 1.0$ (`scheduler.py:153`) for forward Gumbel exploration and backward counterfactual gradients, and `COMMIT` gets no counterfactual state-value term (only `hard_delta = 0` when committed).
- **Prototype Hypothesis:**
  1. Decouple forward exploration ($\tau_f$) vs. backward gradient dispersion ($\tau_b$) in `probs` vs `sel` (Shah et al.).
  2. Give `COMMIT` an explicit **continuation-value counterfactual baseline** (stop now with $h_t$ vs. take expected step $\sum_{a<3} \tilde{p}_a \Delta_a$), inspired by CounterRoute's separation of routing credit from execution tokens.
- **Falsification Test:** Shuffled-program ablation penalty (`v3` has `+0.1945 nats` penalty in `README.md:35`) + held-out NLL. **Falsified if:** shuffled-program gap narrows or `COMMIT` collapses to `min_ticks`.

### T2.2 `StateBench` 4-Tier Diagnostic & `DeltaStack` for Nested Recursion
- **2026 Sources:** *StateBench* ([arXiv:2611.03094](https://arxiv.org/abs/2611.03094), Nov 2026); Anh T. Nguyen et al., *"Push, Pop, Parallelize: Stack-Augmented Linear Attention via the Delta Rule"* (`DeltaStack`, ICML 2026).
- **Hypothesis:** Counterpoint already pairs `LOCAL` (GDN) with `GLOBAL` (attention) under a learned program! Can Counterpoint's `LOCAL` + `GLOBAL` routing solve **soluble** and **general finite** StateBench tiers *without* adding a dedicated stack, or does `LOCAL` need a differentiable stack mode (DeltaStack) for nested context-free structures?
- **Falsification Test:** Evaluate Counterpoint v3 (and v4 with $\beta \in (0, 2)$) on a 4-tier Krohn–Rhodes probe suite ($r$-trivial, aperiodic, soluble, $S_5$ swaps) with `force_program` ablations (LOCAL-only vs. learned Counterpoint schedule).

### T2.3 Position-Agnostic Compressed KV Bank Reuse (`C2KV`)
- **2026 Source:** Singh, *"The KV Cache Is the New Memory Wall"* (Sep 2026); Liu et al., *"Compressed and Composable KV Cache Reuse for Efficient LLM Inference (C2KV)"* (KDD 2026).
- **Hypothesis:** Currently [`counterpoint/model.py`](file:///home/dell/Projects/counterpoint/counterpoint/model.py#L165-L171) hardcodes bank write ticks `kv_write_ticks = [1, 4]`. If Counterpoint extrapolates to 16–32 ticks, only 2 banks written at ticks 1 and 4 become stale after tick 8. A C2KV-style compressed residual bank update (or learned convex refresh of bank 1 after tick $k$) keeps KV size fixed at $512\text{ B/tok}$ while refreshing global memory at higher ticks.
- **Falsification Test:** Extrapolated `active_max_ticks = 16, 32` NLL with fixed `[1, 4]` banks vs. periodic bank refresh.

---

## Tier 3: Headline 2026 Math & TCS Breakthroughs Inspected and Rejected

To stay strictly disciplined, we audited the highest-profile 2026 mathematical and TCS breakthroughs and explicitly **rejected** them where proof techniques do not transfer to Counterpoint:

1. **Matrix Multiplication Exponent Claims ($\omega = 9/4$ & AlphaEvolve Laser Bounds):**
   - Rafael Pass, *"Matrix Multiplication from Polynomial Packings: A Constructive Proof of $\omega \le 9/4$"* (Oct 2026, [arXiv:2610.28627](https://arxiv.org/abs/2610.28627)); OpenAI's Nov 24, 2026 preprint *"The matrix multiplication exponent is nine fourths"* (currently undergoing community scrutiny, with Lean formalizations covering narrower scopes like division-free circuits); Dupont, Alman & Vassilevska Williams AlphaEvolve refinement ($\omega < 2.371177$, Aug 2026, [arXiv:2608.16884](https://arxiv.org/abs/2608.16884)); Barna Saha & Christopher Ye deterministic $\tilde{O}(N^{2.9964})$ $(\min,+)$ matrix multiplication / APSP (Oct 2026, [arXiv:2610.20297](https://arxiv.org/abs/2610.20297)).
   - **Why rejected:** Even setting aside ongoing verification of the $\omega = 9/4$ lower bound, Pass's polynomial-packing construction is "galactic" (astronomical hidden constants and recursion depths). At Counterpoint's TensorCore dimensions ($d=384, D_k=64, D_v=128$, $C=64$), asymptotic $\omega$ improvements yield zero wall-clock speedups.
2. **Aaronson–Ambainis Conjecture (Nov 2026):**
   - David Turturean, *"A proof of the Aaronson-Ambainis conjecture"* ([arXiv:2611.09773](https://arxiv.org/abs/2611.09773), Nov 6, 2026, with Lean 4 formalization) and human exposition by Guy Blanc, Jordan Docter, Carmen Strassle, and Li-Yang Tan ([arXiv:2611.11626](https://arxiv.org/abs/2611.11626), Nov 2026).
   - **Why rejected:** Establishes that bounded low-degree polynomials $p: [0,1]^d \to [0,1]$ have a variable of non-negligible influence under uniform inputs (ruling out exponential quantum query speedups on unstructured inputs). Neural VM routing operates on heavily correlated, structured embeddings — variable-influence bounds on uniform hypercubes do not yield tighter discrete routing estimators.
3. **Four Color Theorem in Near-Linear / Linear Time (FOCS 2026 Best Paper & Oct 2026 Follow-Up):**
   - Yuta Inoue, Ken-ichi Kawarabayashi, Atsuyuki Miyashita, Bojan Mohar, Carsten Thomassen, Mikkel Thorup, *"The Four Color Theorem with Linearly Many Reducible Configurations and Near-Linear Time Coloring"* (FOCS 2026 Best Paper, [arXiv:2603.24880](https://arxiv.org/abs/2603.24880); strict $O(n)$ follow-up [arXiv:2610.39753](https://arxiv.org/abs/2610.39753), Oct 2026).
   - **Why rejected:** Relies on planar graph topology (Euler bounds, linearly many reducible configurations / Kempe-chain obstructions). Dense causal attention and linear recurrences have no planar topological structure.
4. **Kim–Vu Graph Sandwich Conjecture (Quanta Magazine Sep 2026):**
   - Natalie Behague, Daniel Iľkovič, and Richard Montgomery ([arXiv:2510.20765](https://arxiv.org/abs/2510.20765); sparse regime follow-up by Julien Portier, Oct 2026, [arXiv:2610.28395](https://arxiv.org/abs/2610.28395)).
   - **Why rejected:** Couples random regular graphs $G(n,d)$ between $G(n, p_-)$ and $G(n, p_+)$; does not inform deterministic/learned token-level operator routing or dense KV kernels.
5. **STOC 2026 Best Papers:**
   - Bostanci, Haferkamp, Nirkhe & Zhandry (*"Separating QMA from QCMA with a Classical Oracle"*) and Chen, Chen, Cui, Pires & Stockwell (*"Boolean function monotonicity testing requires (almost) $n^{1/2}$ queries"*).
   - **Why rejected:** Relative quantum-classical proof separations and property-testing query lower bounds have no mechanism transfer to Counterpoint.
6. **Late-2026 Mega-Claims Under Active Scrutiny / Machine-Dump Verification:**
   - Levent Alpöge's Lean 4 Riemann Hypothesis announcement (Nov 20, 2026), Navier-Stokes blow-up preprints (OpenAI Sep 2026; Alpöge & Buckmaster Nov 2026), OpenAI's Oct 6 repository dump (372 problem claims), Unique Games rumors (Sep 2026 *Quanta Magazine*), and Google Research's *Cogentic* multi-agent release (Nov 25, 2026).
   - **Why rejected:** Number theory, PDE blow-up constructions, and un-refereed automated proof dumps provide no clean mathematical primitives applicable to Counterpoint's neural VM operators or scheduler.

---

## Recommended Counterpoint v4 Experiment Sequence

1. **Zero-cost smoke test (1 line in `local.py`):** Test $\beta_t = 2\,\sigma(b_{\text{raw}}) \in (0, 2)$ (`T1.1`) on `counterpoint_v3_30m.yaml` + a 4-tier Krohn–Rhodes state-tracking probe (`T2.2`).
2. **Inference-only then trained `8 -> 32` tick test:** Prototype TAPS progress-vs-fluctuation damping (`T1.4`) on an existing checkpoint at `active_max_ticks=32`, then train with `h0` recall + small contractive damping (`T1.3`).
3. **Optimal-stopping `COMMIT` parameterization (`T1.5`):** Add log residual-norm ratio feature + price-monotone stopping threshold to `CausalInstructionScheduler` and benchmark the full `compute_price` Pareto frontier.
4. **Kernel-level `LOCAL` upgrade (`T1.2`):** Add OSDN right-preconditioned write key $\tilde{k}_t = d_t \odot k_t$ (with KLA denominator normalization) or GDN-2 decoupled erase/write gates to `gdn_triton.py` and `native/gdn_cpu.cpp`, only landing if it beats v3 on paired 262k held-out NLL and wall-clock ms.
