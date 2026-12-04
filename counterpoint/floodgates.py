"""Floodgates (arXiv:2611.33896) lossless parallel self-speculative decoding for Counterpoint Neural VM.

Adapts a single shallow VM loop with draft-only low-rank adapters (phi) and a learnable mask vector (m)
to draft `k` future tokens in parallel while attending read-only to Counterpoint's deepest verified
persistent KV bank (c_R^{<t}, only 256 B/tok!) and rolling a non-mutating copy of the verified
GatedDeltaNet LOCAL state across the draft slots.

Base model parameters theta and output head g stay 100% frozen, guaranteeing exact lossless decoding
under both greedy and stochastic speculative verification.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from counterpoint.model import CounterpointCache, CounterpointLM
from counterpoint.operators.global_attn import GlobalTickCache
from counterpoint.operators.local import LocalTickCache


@dataclass
class FloodgatesConfig:
    draft_k: int = 6
    lora_rank: int = 32
    lora_alpha: float = 32.0
    draft_ticks: int = 3
    draft_core_idx: int = -1
    elastic_passes: int = 0
    window_size: int = 6
    loss_decay_tau: float = 4.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "draft_k": self.draft_k,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "draft_ticks": self.draft_ticks,
            "draft_core_idx": self.draft_core_idx,
            "elastic_passes": self.elastic_passes,
            "window_size": self.window_size,
            "loss_decay_tau": self.loss_decay_tau,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FloodgatesConfig":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class _DraftLoRA(nn.Module):
    """Low-rank additive delta active ONLY during Floodgates drafting (never mutates base weights)."""

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float) -> None:
        super().__init__()
        self.rank = int(rank)
        self.scale = float(alpha) / float(max(rank, 1))
        self.a = nn.Parameter(torch.randn(in_features, rank) * (in_features ** -0.5))
        self.b = nn.Parameter(torch.zeros(rank, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x @ self.a.to(x.dtype)) @ self.b.to(x.dtype)) * self.scale


class FloodgatesDrafter(nn.Module):
    """Single-loop parallel multi-token drafter for a frozen CounterpointLM verifier."""

    def __init__(self, model: CounterpointLM, cfg: FloodgatesConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or FloodgatesConfig()
        d = model.cfg.d_model
        k = self.cfg.draft_k
        r = self.cfg.lora_rank
        a = self.cfg.lora_alpha

        self.core_idx = self.cfg.draft_core_idx % model.num_cores
        self.mask_embed = nn.Parameter(torch.randn(d) * 0.02)
        self.slot_pos_embed = nn.Parameter(torch.zeros(k + 1, d))

        # Draft-only adapters on the shallow drafting pass (zero-initialized -> exact pretrained manifold at step 0!)
        self.local_in_lora = _DraftLoRA(d, d, r, a)
        self.local_out_lora = _DraftLoRA(d, d, r, a)
        self.global_in_lora = _DraftLoRA(d, d, r, a)
        self.global_out_lora = _DraftLoRA(d, d, r, a)
        self.refine_in_lora = _DraftLoRA(d, d, r, a)
        self.refine_out_lora = _DraftLoRA(d, d, r, a)
        # Lightweight mask-slot mixer (predicts multi-token lookahead states from z_t^0 + deep prefix)
        self.slot_proj = _DraftLoRA(d, d, r, a)
        # Learned per-op residual multiplier initialized to 1.0 (matches pretrained depth_scale!)
        self.op_gates = nn.Parameter(torch.ones(3))
        self.draft_norm = nn.RMSNorm(d, eps=model.cfg.operators.rms_eps)

        # Precompute normalized exponential weights w_j \propto exp(-(j-1)/tau)
        js = torch.arange(k, dtype=torch.float32)
        w = torch.exp(-js / float(max(self.cfg.loss_decay_tau, 1e-3)))
        w = w / w.sum()
        self.register_buffer("slot_weights", w, persistent=False)

    @staticmethod
    def _deepest_global_bank(cache: CounterpointCache) -> GlobalTickCache | None:
        """Zero-copy read-only lookup of the deepest populated persistent KV bank."""
        if cache.global_banks:
            for bank in reversed(cache.global_banks):
                if bank is not None:
                    return bank
        for tick_kv in reversed(cache.global_ticks):
            if tick_kv is not None:
                return tick_kv
        return None

    @staticmethod
    def _deepest_local_state(cache: CounterpointCache) -> LocalTickCache | None:
        """Zero-copy read-only lookup of the deepest populated GDN recurrent state."""
        for lt in reversed(cache.local_ticks):
            if lt is not None:
                return lt
        return None

    def _single_core_step(
        self,
        model: CounterpointLM,
        h: torch.Tensor,
        prefix_cache: CounterpointCache,
        *,
        use_adapters: bool = True,
        step_idx: int = 0,
        n_steps: int = 1,
    ) -> torch.Tensor:
        """Run one shallow ODE step using Counterpoint's exact pretrained norms/scales + deep prefix cache."""
        s_val = float(step_idx + 1) / float(max(n_steps, 1))
        s_mid = (float(step_idx) + 0.5) / float(max(n_steps, 1))
        core = model.core_of_depth(s_mid) if model.continuous_depth else self.core_idx
        local_op = model.local_ops[core]
        global_op = model.global_ops[core]
        refine_op = model.refine_ops[core]
        tick_idx = min(int(round(s_mid * (model.max_ticks - 1))), model.max_ticks - 1)
        step_ratio = (float(model.max_ticks) / float(max(n_steps, 1))) if model.ode_step_scaling else 1.0

        # Use Counterpoint's exact pretrained norms & continuous depth scales!
        if model.continuous_depth:
            s_tensor = h.new_tensor(s_val, dtype=torch.float32)
            if model.decoupled_op_clocks:
                d_zero = h.new_full(h.shape[:2], s_mid, dtype=torch.float32)
                u_local = model.local_norm(h, s_tensor, d_zero)  # type: ignore[call-arg]
                u_global = model.global_norm(h, s_tensor, d_zero)  # type: ignore[call-arg]
                u_refine = model.refine_norm(h, s_tensor, d_zero)  # type: ignore[call-arg]
            else:
                u_local = model.local_norm(h, s_tensor)  # type: ignore[call-arg]
                u_global = model.global_norm(h, s_tensor)  # type: ignore[call-arg]
                u_refine = model.refine_norm(h, s_tensor)  # type: ignore[call-arg]
            scales = model.depth_scale(s_tensor).to(h.dtype)  # type: ignore[misc]
            s_l, s_g, s_r = scales[0], scales[1], scales[2]
        else:
            u_local = model.local_norm(h, tick_idx)
            u_global = model.global_norm(h, tick_idx)
            u_refine = model.refine_norm(h, tick_idx)
            s_l = model.tick_scale[tick_idx, 0].to(h.dtype)  # type: ignore[index]
            s_g = model.tick_scale[tick_idx, 1].to(h.dtype)  # type: ignore[index]
            s_r = model.tick_scale[tick_idx, 2].to(h.dtype)  # type: ignore[index]

        # 1. LOCAL (GatedDeltaNet) rolling a non-mutating copy of the deepest verified recurrent state
        l_in = u_local + self.local_in_lora(u_local) if use_adapters else u_local
        l_state = self._deepest_local_state(prefix_cache)
        d_local, _ = local_op(l_in, tick=tick_idx, cache=l_state, use_cache=False, check_empty=False)
        d_local = d_local * s_l
        if use_adapters:
            d_local = d_local + self.local_out_lora(d_local)

        # 2. GLOBAL (Persistent MQA) attending read-only to the deepest verified KV bank c_R^{<t}
        g_in = u_global + self.global_in_lora(u_global) if use_adapters else u_global
        deep_bank = self._deepest_global_bank(prefix_cache)
        if deep_bank is not None and hasattr(global_op, "write_kv") and hasattr(global_op, "attend_with_kv"):
            past_len = int(deep_bank.length)
            k_new, v_new, _ = global_op.write_kv(g_in, pos_offset=past_len, use_cache=False)
            if past_len > 0:
                k_full = torch.cat([deep_bank.k_buf[:, :, :past_len].to(k_new.dtype), k_new], dim=2)
                v_full = torch.cat([deep_bank.v_buf[:, :, :past_len].to(v_new.dtype), v_new], dim=2)
            else:
                k_full, v_full = k_new, v_new
            d_global = global_op.attend_with_kv(
                g_in, k_full, v_full, tick=tick_idx, past_len=past_len, check_empty=False
            ) * s_g
        else:
            d_global, _ = global_op(g_in, tick=tick_idx, cache=deep_bank, use_cache=False, check_empty=False)
            d_global = d_global * s_g
        if use_adapters:
            d_global = d_global + self.global_out_lora(d_global)

        # 3. REFINE (SwiGLU)
        r_in = u_refine + self.refine_in_lora(u_refine) if use_adapters else u_refine
        d_refine = refine_op(r_in, check_empty=False) * s_r
        if use_adapters:
            d_refine = d_refine + self.refine_out_lora(d_refine)

        g = self.op_gates.to(h.dtype) * (step_ratio / 3.0)
        h_next = h + g[0] * d_local + g[1] * d_global + g[2] * d_refine
        if use_adapters:
            h_next = h_next + self.slot_proj(self.draft_norm(h_next))
        return h_next

    def draft_logits(
        self,
        model: CounterpointLM,
        last_token_ids: torch.Tensor,
        prefix_cache: CounterpointCache,
        *,
        k: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Shallow continuous-ODE Floodgates parallel draft of `k` future tokens reading deep prefix cache."""
        k_use = int(k if k is not None else self.cfg.draft_k)
        B = last_token_ids.shape[0]
        z0 = model.embed.embed_tokens(last_token_ids)  # [B, 1, D]
        masks = self.mask_embed.to(z0.dtype).view(1, 1, -1).expand(B, k_use, -1)
        h = torch.cat([z0, masks], dim=1) + self.slot_pos_embed[: k_use + 1].to(z0.dtype).unsqueeze(0)

        n_dt = max(1, int(self.cfg.draft_ticks))
        for si in range(n_dt):
            h = self._single_core_step(
                model, h, prefix_cache, use_adapters=True, step_idx=si, n_steps=n_dt
            )
        logits_all = model.embed.project_logits(model.final_norm(h))  # [B, k+1, V]
        # Position 0 predicts x_{t+1} (anchored directly on z_t^0!), positions 1..k-1 predict x_{t+2}..x_{t+k}
        return logits_all[:, :k_use, :], h

    @torch.no_grad()
    def propose(
        self,
        model: CounterpointLM,
        last_token_ids: torch.Tensor,
        prefix_cache: CounterpointCache,
        *,
        temperature: float = 0.0,
        elastic_passes: int | None = None,
        window_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draft `W` tokens with optional `E` training-free elastic refinement passes (Algorithm 2)."""
        k = self.cfg.draft_k
        E = int(self.cfg.elastic_passes if elastic_passes is None else elastic_passes)
        W = max(k, int(self.cfg.window_size if window_size is None else window_size))

        logits_k, h_k = self.draft_logits(model, last_token_ids, prefix_cache, k=k)
        if temperature <= 0.0:
            draft_ids = logits_k.argmax(dim=-1)  # [B, k]
            draft_probs = F.softmax(logits_k.float(), dim=-1)
        else:
            draft_probs = F.softmax(logits_k.float() / float(temperature), dim=-1)
            draft_ids = torch.multinomial(draft_probs.reshape(-1, draft_probs.shape[-1]), 1).view(last_token_ids.shape[0], k)

        if E <= 0:
            return draft_ids, draft_probs

        # Extend to window W >= k and run E training-free elastic passes of the pretrained core
        if W > k:
            extra_ids = draft_ids[:, -1:].expand(-1, W - k)
            draft_ids = torch.cat([draft_ids, extra_ids], dim=1)
            extra_h = model.embed.embed_tokens(extra_ids)
            h_win = torch.cat([h_k, extra_h], dim=1)
        else:
            h_win = h_k

        for _ in range(E):
            tok_seq = torch.cat([last_token_ids, draft_ids], dim=1)  # [B, W+1]
            tok_emb = model.embed.embed_tokens(tok_seq)
            h_in = 0.5 * (h_win + tok_emb)
            h_win = self._single_core_step(model, h_in, prefix_cache, use_adapters=False, step_idx=0, n_steps=1)
            logits_w = model.embed.project_logits(model.final_norm(h_win))[:, :W, :]
            if temperature <= 0.0:
                draft_ids = logits_w.argmax(dim=-1)
                draft_probs = F.softmax(logits_w.float(), dim=-1)
            else:
                draft_probs = F.softmax(logits_w.float() / float(temperature), dim=-1)
                draft_ids = torch.multinomial(draft_probs.reshape(-1, draft_probs.shape[-1]), 1).view(last_token_ids.shape[0], W)

        return draft_ids, draft_probs


def floodgates_train_loss(
    model: CounterpointLM,
    drafter: FloodgatesDrafter,
    input_ids: torch.Tensor,
    *,
    prefix_len: int | None = None,
    compute_price: float = 0.0,
    kl_weight: float = 0.0,
    kl_temp: float = 1.0,
    loopcd_omega: float = 0.0,
    loopcd_early_tick: int | None = None,
    loopcd_mode: str = "hidden_postnorm",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact Floodgates Algorithm 1 loss on frozen CounterpointLM (+ optional KL soft distillation)."""
    B, T = input_ids.shape
    k = drafter.cfg.draft_k
    if T < k + 3:
        raise ValueError(f"Sequence length {T} too short for draft_k={k}")

    if prefix_len is None:
        t = int(torch.randint(2, T - k, (1,)).item())
    else:
        t = max(2, min(int(prefix_len), T - k - 1))

    # Build verified deep prefix cache c_R^{<t} with frozen verifier
    teacher_logits: torch.Tensor | None = None
    with torch.no_grad():
        was_training = model.training
        model.eval()
        pref = model(
            input_ids[:, : t - 1],
            use_cache=True,
            compute_price=compute_price,
            noise_scale=0.0,
            use_balance_bias=False,
        )
        prefix_cache: CounterpointCache = pref["cache"]
        if kl_weight > 0.0:
            t_out = model(
                input_ids[:, t - 1 : t + k - 1],
                cache=_clone_cache(prefix_cache),
                use_cache=True,
                compute_price=compute_price,
                noise_scale=0.0,
                use_balance_bias=False,
                loopcd_omega=loopcd_omega,
                loopcd_early_tick=loopcd_early_tick,
                loopcd_mode=loopcd_mode,
            )
            teacher_logits = t_out["logits"].float()  # [B, k, V]
        if was_training:
            model.train()

    last_tok = input_ids[:, t - 1 : t]  # x_{t-1}; slots 1..k predict x_t .. x_{t+k-1}
    targets = input_ids[:, t : t + k]   # [B, k]
    slot_logits, _ = drafter.draft_logits(model, last_tok, prefix_cache, k=k)  # [B, k, V]

    w = drafter.slot_weights.to(slot_logits.device)
    per_slot_ce: list[torch.Tensor] = []
    per_slot_kl: list[torch.Tensor] = []
    per_slot_acc: list[float] = []
    inv_t = 1.0 / float(max(kl_temp, 1e-3))
    for j in range(k):
        lj = slot_logits[:, j, :].float()
        tj = targets[:, j]
        per_slot_ce.append(F.cross_entropy(lj, tj))
        if teacher_logits is not None:
            p_t = F.softmax(teacher_logits[:, j, :] * inv_t, dim=-1)
            log_q = F.log_softmax(lj * inv_t, dim=-1)
            kl_j = F.kl_div(log_q, p_t, reduction="batchmean") * (kl_temp ** 2)
            per_slot_kl.append(kl_j)
        per_slot_acc.append(float((lj.argmax(dim=-1) == tj).float().mean().item()))

    ce_loss = sum(w[j] * per_slot_ce[j] for j in range(k))
    if per_slot_kl and kl_weight > 0.0:
        kl_loss = sum(w[j] * per_slot_kl[j] for j in range(k))
        loss = (1.0 - float(kl_weight)) * ce_loss + float(kl_weight) * kl_loss
    else:
        loss = ce_loss
    metrics = {
        "loss": float(loss.item()),
        "slot1_acc": per_slot_acc[0],
        "mean_acc": float(sum(per_slot_acc) / len(per_slot_acc)),
        "slot_ce_1": float(per_slot_ce[0].item()),
        "slot_ce_k": float(per_slot_ce[-1].item()),
    }
    return loss, metrics


def _clone_global_cache(g: GlobalTickCache | None) -> GlobalTickCache | None:
    if g is None:
        return None
    return GlobalTickCache(k_buf=g.k_buf.clone(), v_buf=g.v_buf.clone(), length=int(g.length))


def _clone_cache(cache: CounterpointCache) -> CounterpointCache:
    return CounterpointCache(
        local_ticks=[
            LocalTickCache(conv_buf=lt.conv_buf.clone(), state=lt.state.clone()) if lt is not None else None
            for lt in cache.local_ticks
        ],
        global_ticks=[_clone_global_cache(kv) for kv in cache.global_ticks],
        global_banks=[_clone_global_cache(kv) for kv in cache.global_banks],
    )


@torch.no_grad()
def generate_floodgates(
    model: CounterpointLM,
    drafter: FloodgatesDrafter,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 64,
    *,
    compute_price: float = 0.0,
    active_max_ticks: int | None = None,
    temperature: float = 0.0,
    elastic_passes: int | None = None,
    window_size: int | None = None,
    eos_token_id: int | None = None,
    loopcd_omega: float = 0.0,
    loopcd_early_tick: int | None = None,
    loopcd_mode: str = "hidden_postnorm",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """100% lossless Zero-Rollback Floodgates v2 parallel self-speculative decoding (B=1).

    Uses single-pass parallel verification with O(1) KV pointer commit and O(1) GDN
    trajectory state rollback (zero cache cloning, zero redundant re-verify pass!).
    Under greedy decoding (`temperature <= 0`), outputs are token-for-token identical
    to plain `CounterpointLM.generate(..., temperature=0.0, loopcd_omega=...)`.
    """
    if prompt_ids.shape[0] != 1:
        raise ValueError("generate_floodgates currently supports batch size 1")
    model.eval()
    drafter.eval()
    conv_k = model.cfg.operators.local_conv_kernel

    t0 = time.perf_counter()
    # 1. Prefill prompt[:-1] so we hold exact prefix cache c_R^{<t} before last prompt token
    if prompt_ids.shape[1] > 1:
        pref = model(
            prompt_ids[:, :-1],
            use_cache=True,
            compute_price=compute_price,
            noise_scale=0.0,
            use_balance_bias=False,
            active_max_ticks=active_max_ticks,
            loopcd_omega=loopcd_omega,
            loopcd_early_tick=loopcd_early_tick,
            loopcd_mode=loopcd_mode,
        )
        prefix_cache: CounterpointCache = pref["cache"]
        last_tok = prompt_ids[:, -1:]
    else:
        pref = model(
            prompt_ids,
            use_cache=True,
            compute_price=compute_price,
            noise_scale=0.0,
            use_balance_bias=False,
            active_max_ticks=active_max_ticks,
            loopcd_omega=loopcd_omega,
            loopcd_early_tick=loopcd_early_tick,
            loopcd_mode=loopcd_mode,
        )
        prefix_cache = pref["cache"]
        first_logits = pref["logits"][:, -1, :].float()
        first_tok = (
            first_logits.argmax(dim=-1, keepdim=True)
            if temperature <= 0.0
            else torch.multinomial(F.softmax(first_logits / float(temperature), dim=-1), 1)
        )
        prompt_ids = torch.cat([prompt_ids, first_tok], dim=1)
        last_tok = first_tok
        max_new_tokens = max(0, max_new_tokens - 1)

    generated: list[torch.Tensor] = [prompt_ids]
    n_generated = 0
    n_steps = 0
    total_accepted_drafts = 0
    total_proposed_drafts = 0

    while n_generated < max_new_tokens:
        remaining = max_new_tokens - n_generated
        # 2. Draft W tokens in parallel from shallow loop + deep prefix cache (zero-copy read-only!)
        draft_ids, draft_probs = drafter.propose(
            model,
            last_tok,
            prefix_cache,
            temperature=temperature,
            elastic_passes=elastic_passes,
            window_size=window_size,
        )
        W = min(int(draft_ids.shape[1]), remaining - 1)
        if W <= 0:
            v_out = model(
                last_tok,
                cache=prefix_cache,
                use_cache=True,
                compute_price=compute_price,
                noise_scale=0.0,
                use_balance_bias=False,
                active_max_ticks=active_max_ticks,
                loopcd_omega=loopcd_omega,
                loopcd_early_tick=loopcd_early_tick,
                loopcd_mode=loopcd_mode,
            )
            prefix_cache = v_out["cache"]
            p_last = v_out["logits"][:, -1, :].float()
            nxt = (
                p_last.argmax(dim=-1, keepdim=True)
                if temperature <= 0.0
                else torch.multinomial(F.softmax(p_last / float(temperature), dim=-1), 1)
            )
            generated.append(nxt)
            n_generated += 1
            n_steps += 1
            break

        cand_drafts = draft_ids[:, :W]
        cand_probs = draft_probs[:, :W, :]
        verify_in = torch.cat([last_tok, cand_drafts], dim=1)  # [1, W+1]

        # 3. Single parallel full-depth verify pass DIRECTLY on prefix_cache with trajectory capture!
        #    (Zero cache cloning, zero second commit pass!)
        past_len = prefix_cache.seq_len()
        v_out = model(
            verify_in,
            cache=prefix_cache,
            use_cache=True,
            compute_price=compute_price,
            noise_scale=0.0,
            use_balance_bias=False,
            active_max_ticks=active_max_ticks,
            record_local_traj=True,
            loopcd_omega=loopcd_omega,
            loopcd_early_tick=loopcd_early_tick,
            loopcd_mode=loopcd_mode,
        )
        prefix_cache = v_out["cache"]
        v_logits = v_out["logits"].float()  # [1, W+1, V]: pos j predicts token after verify_in[j]

        # 4. Exact lossless acceptance (vectorized greedy or Leviathan et al. rejection sampling)
        accepted = 0
        bonus_tok: torch.Tensor | None = None
        if temperature <= 0.0:
            v_preds = v_logits.argmax(dim=-1)  # [1, W+1]
            matches = (v_preds[:, :W] == cand_drafts)
            accepted = int(torch.cumprod(matches.int(), dim=-1).sum().item())
            bonus_tok = v_preds[:, accepted : accepted + 1]
        else:
            p_all = F.softmax(v_logits / float(temperature), dim=-1)
            for j in range(W):
                d_tok = int(cand_drafts[0, j].item())
                p_val = float(p_all[0, j, d_tok].item())
                q_val = max(float(cand_probs[0, j, d_tok].item()), 1e-12)
                if float(torch.rand(()).item()) <= min(1.0, p_val / q_val):
                    accepted += 1
                else:
                    diff = (p_all[0, j] - cand_probs[0, j]).clamp_min(0.0)
                    denom = diff.sum()
                    if float(denom.item()) > 1e-9:
                        bonus_tok = torch.multinomial(diff / denom, 1).view(1, 1)
                    else:
                        bonus_tok = torch.multinomial(p_all[0, j], 1).view(1, 1)
                    break
            if bonus_tok is None:
                bonus_tok = torch.multinomial(p_all[0, W], 1).view(1, 1)

        emitted = torch.cat([cand_drafts[:, :accepted], bonus_tok], dim=1)  # [1, accepted + 1]
        if emitted.shape[1] > remaining:
            emitted = emitted[:, :remaining]

        hit_eos = False
        if eos_token_id is not None:
            eos_pos = (emitted[0] == eos_token_id).nonzero(as_tuple=False)
            if eos_pos.numel() > 0:
                emitted = emitted[:, : int(eos_pos[0].item()) + 1]
                hit_eos = True

        generated.append(emitted)
        n_emitted = int(emitted.shape[1])
        n_generated += n_emitted
        n_steps += 1
        total_accepted_drafts += accepted
        total_proposed_drafts += W

        if hit_eos or n_generated >= max_new_tokens:
            break

        # 5. O(1) Zero-Recompute Commit & Rollback to exact position `past_len + accepted + 1`!
        new_len = past_len + accepted + 1
        for gb in prefix_cache.global_banks:
            if gb is not None:
                gb.length = new_len
        for gt in prefix_cache.global_ticks:
            if gt is not None:
                gt.length = new_len
        for ti, lt in enumerate(prefix_cache.local_ticks):
            if lt is not None:
                prefix_cache.local_ticks[ti] = lt.rollback_to(accepted, conv_k)
        last_tok = bonus_tok

    elapsed = max(time.perf_counter() - t0, 1e-6)
    out_ids = torch.cat(generated, dim=1)
    stats = {
        "tokens_generated": n_generated,
        "verify_steps": n_steps,
        "tokens_per_step": round(n_generated / max(n_steps, 1), 3),
        "draft_accept_rate": round(total_accepted_drafts / max(total_proposed_drafts, 1), 4),
        "elapsed_sec": round(elapsed, 4),
        "tok_per_s": round(n_generated / elapsed, 2),
    }
    return out_ids, stats
