"""Experiment: PENNe Range-Split Kernel (K = K_hard + K_soft, Fig. 2 & Eq. S13-S14) on Counterpoint GLOBAL.

Evaluates three complementary parts on local 8 GB RTX 4000:
  1. Part 1 — Attention Mass & Range-Split Diagnostic on `hf_instruct_v7`:
     Measures exact attention weight mass inside `GLOBAL` across ticks `0..15` on the 5-domain
     audit prompts (`DOMAIN_TEXTS`) plus `PASSKEY_LONG`, broken down into sink tokens, short-range
     `K_hard` (`dist <= sigma` for `sigma in [16, 32, 64]`), and far-field `K_soft` (`dist > sigma`).
  2. Part 2 — Zero-Shot Range-Split Freeze (`K_hard` Computed Once vs. Full Recompute) on `hf_instruct_v7`:
     Computes local-window `K_hard` (`0 <= dist <= sigma`) once on each token's first `GLOBAL` tick
     (caching `(O_hard, LSE_hard)` across cores/ticks) while dynamically updating far-field `K_soft`
     (`dist > sigma` + sinks) on subsequent `GLOBAL` ticks via exact online-softmax LSE merging.
     Also compares `per_bank` refresh (recomputing `K_hard` only when the KV bank updates) and
     verifies an unfrozen LSE split matches stock `hf_instruct_v7` to machine precision.
  3. Part 3 — Range-Split 3-Level AABB Sparse `GLOBAL` Benchmark (`32K, 256K, 1M, 2M` tokens):
     Compares the existing `SparseGlobalBankCache` baseline (`window=512, topk=16`) against
     range-split configs (`sigma in [64, 128, 256]`, far-field `B in [2, 4, 8, 16]` blocks) on
     exact `3/3` needle recall, decode tick latency (`ms/tick`), frozen-`K_hard` subsequent-tick
     latency, and 4-bank VRAM (`MiB`) at `32K, 256K, 1M, 2M` tokens.
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from counterpoint.hf_export import CounterpointHFForCausalLM
from counterpoint.nn import apply_rope
from counterpoint.operators.global_attn import GlobalAttentionOp
from counterpoint.operators.sparse_global import SparseGlobalBankCache, SparseGlobalConfig
from eval.exp_loopcd_quant import DOMAIN_TEXTS, metrics_from_logits

MODEL_PATH = "/home/dell/data/counterpoint/hf_models/hf_instruct_v7"
OUT_JSON = REPO_ROOT / "runs" / "exp_penne_rangesplit_global.json"

SIGMAS_DIAG = (16, 32, 64)
SIGMAS_PART3 = (64, 128, 256)
BUDGETS_PART3 = (2, 4, 8, 16)
SCALES_PART3 = (32_768, 262_144, 1_048_576, 2_097_152)

PASSKEY_CODE = "73914"
PASSKEY_LONG = (
    "Record A-101: The secret vault code for Sector North is 73914.\n"
    + ("The weather report for the central valley predicts mild winds and clear skies overnight. " * 40)
    + "\nQuestion: What is the secret vault code for Sector North?\n"
    "Answer: The secret vault code for Sector North is 73914."
)

PROMPTS_EVAL: dict[str, str] = {**DOMAIN_TEXTS, "passkey_long": PASSKEY_LONG}


# ---------------------------------------------------------------------------
# Helpers for Part 1 & Part 2: GlobalAttentionOp instrumentation / patching
# ---------------------------------------------------------------------------


@contextmanager
def patch_global_finish(cp_model, fn_factory) -> Iterator[None]:
    """Temporarily replace `_finish_attention` across all `cp_model.global_ops`."""
    ops: list[GlobalAttentionOp] = list(cp_model.global_ops)
    originals = [op._finish_attention for op in ops]
    try:
        for op, orig in zip(ops, originals):
            op._finish_attention = fn_factory(op, orig)  # type: ignore[method-assign]
        yield
    finally:
        for op, orig in zip(ops, originals):
            op._finish_attention = orig  # type: ignore[method-assign]


def _prepare_q_kv(
    op: GlobalAttentionOp,
    x: torch.Tensor,
    q_raw: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Replicate `GlobalAttentionOp._finish_attention` Q/KV prep (RoPE, QK-norm, sinks, GQA repeat)."""
    B, T, _ = x.shape
    S = op.num_sink_tokens
    if S > 0:
        sk = op.sink_k.to(k_full.dtype).expand(B, -1, -1, -1)
        sv = op.sink_v.to(v_full.dtype).expand(B, -1, -1, -1)
        k_eff = torch.cat((sk, k_full), dim=2)
        v_eff = torch.cat((sv, v_full), dim=2)
    else:
        k_eff, v_eff = k_full, v_full

    k_rep = op._repeat_kv(k_eff)
    v_rep = op._repeat_kv(v_eff)
    q = op.q_norm(q_raw.view(B, T, op.num_heads, op.head_dim))
    q = apply_rope(q, cos, sin).transpose(1, 2)  # [B, H, T, D]
    return q, k_rep, v_rep, S


def _project_delta(
    op: GlobalAttentionOp,
    x: torch.Tensor,
    attn_out: torch.Tensor,
    gate_raw: torch.Tensor | None,
    tick: int,
    selected_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Replicate `GlobalAttentionOp._finish_attention` tick head-scale, gate, and out_proj."""
    B, T, _ = x.shape
    tick_idx = min(tick, op.tick_head_scale.shape[0] - 1)
    head_scale = op.tick_head_scale[tick_idx].to(attn_out.dtype).view(1, op.num_heads, 1, 1)
    flat = (attn_out * head_scale).transpose(1, 2).reshape(B, T, op.q_dim)
    if gate_raw is not None:
        flat = flat * torch.sigmoid(gate_raw)

    if selected_mask is not None and not torch.is_grad_enabled() and T > 1:
        sel_out = op.out_proj(flat[selected_mask])
        delta = torch.zeros_like(x, dtype=sel_out.dtype)
        delta[selected_mask] = sel_out
        return delta

    delta = op.out_proj(flat)
    if selected_mask is not None and not torch.is_grad_enabled():
        delta = delta * selected_mask.to(delta.dtype).unsqueeze(-1)
    return delta


@dataclass
class TickMassAccumulator:
    sigmas: tuple[int, ...] = SIGMAS_DIAG
    num_ticks: int = 16
    per_tick: dict[int, dict[str, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for t in range(self.num_ticks):
            rec: dict[str, float] = {"n_tokens": 0.0, "sink_sum": 0.0}
            for s in self.sigmas:
                rec[f"hard_{s}_sum"] = 0.0
                rec[f"soft_{s}_sum"] = 0.0
            self.per_tick[t] = rec

    def record(
        self,
        tick: int,
        probs: torch.Tensor,
        sel_mask: torch.Tensor,
        S: int,
    ) -> None:
        """Accumulate per-token attention mass split across sinks, K_hard (<=sigma), and K_soft (>sigma)."""
        # probs: [1, H, T, S + T], sel_mask: [1, T]
        T = probs.shape[2]
        sel_1d = sel_mask[0]
        n_sel = int(sel_1d.sum().item())
        if n_sel == 0:
            return
        p_sel = probs[0, :, sel_1d, :]  # [H, n_sel, S + T]
        sink_mass = float(p_sel[:, :, :S].sum(dim=-1).mean(dim=0).sum().item()) if S > 0 else 0.0

        p_ctx = p_sel[:, :, S:]  # [H, n_sel, T]
        q_pos = torch.arange(T, device=probs.device)[sel_1d].unsqueeze(1)
        k_pos = torch.arange(T, device=probs.device).unsqueeze(0)
        dist = q_pos - k_pos  # [n_sel, T]

        rec = self.per_tick[tick]
        rec["n_tokens"] += float(n_sel)
        rec["sink_sum"] += sink_mass
        for s in self.sigmas:
            hard_m = ((dist >= 0) & (dist <= s)).unsqueeze(0)
            soft_m = (dist > s).unsqueeze(0)
            m_hard = float((p_ctx * hard_m).sum(dim=-1).mean(dim=0).sum().item())
            m_soft = float((p_ctx * soft_m).sum(dim=-1).mean(dim=0).sum().item())
            rec[f"hard_{s}_sum"] += m_hard
            rec[f"soft_{s}_sum"] += m_soft

    def summarize(self) -> dict:
        ticks_out = {}
        total_tok = 0.0
        total_sink = 0.0
        total_hard = {s: 0.0 for s in self.sigmas}
        total_soft = {s: 0.0 for s in self.sigmas}

        for t in range(self.num_ticks):
            r = self.per_tick[t]
            n = r["n_tokens"]
            total_tok += n
            total_sink += r["sink_sum"]
            if n <= 0:
                entry = {"active_tokens": 0, "sink": 0.0}
                for s in self.sigmas:
                    entry[f"sigma_{s}"] = {"hard": 0.0, "soft": 0.0, "hard_frac_nonsink": 0.0}
            else:
                entry = {"active_tokens": int(n), "sink": round(r["sink_sum"] / n, 4)}
                for s in self.sigmas:
                    mh = r[f"hard_{s}_sum"] / n
                    ms = r[f"soft_{s}_sum"] / n
                    total_hard[s] += r[f"hard_{s}_sum"]
                    total_soft[s] += r[f"soft_{s}_sum"]
                    entry[f"sigma_{s}"] = {
                        "hard": round(mh, 4),
                        "soft": round(ms, 4),
                        "hard_frac_nonsink": round(mh / max(mh + ms, 1e-12), 4),
                    }
            ticks_out[str(t)] = entry

        overall = {
            "total_active_global_token_ticks": int(total_tok),
            "sink": round(total_sink / max(total_tok, 1.0), 4),
        }
        for s in self.sigmas:
            mh = total_hard[s] / max(total_tok, 1.0)
            ms = total_soft[s] / max(total_tok, 1.0)
            overall[f"sigma_{s}"] = {
                "hard": round(mh, 4),
                "soft": round(ms, 4),
                "hard_frac_nonsink": round(mh / max(mh + ms, 1e-12), 4),
            }
        return {"overall": overall, "by_tick": ticks_out}


@torch.no_grad()
def run_part1_diagnostic(cp, encoded: dict[str, torch.Tensor]) -> dict:
    """Part 1: Inspect GLOBAL attention mass split (sink / K_hard / K_soft) across ticks 0..15."""
    print("\n" + "=" * 88, flush=True)
    print("PART 1 — Attention Mass & Range-Split Diagnostic on hf_instruct_v7 (ticks 0..15)", flush=True)
    print("=" * 88, flush=True)

    agg_all = TickMassAccumulator()
    agg_passkey = TickMassAccumulator()
    per_domain: dict[str, dict] = {}

    for dname, ids in encoded.items():
        x = ids[:, :-1]
        dom_acc = TickMassAccumulator()

        def make_diag_fn(op: GlobalAttentionOp, orig_fn):
            def wrapped_finish(
                x_in: torch.Tensor,
                q_raw: torch.Tensor,
                gate_raw: torch.Tensor | None,
                k_full: torch.Tensor,
                v_full: torch.Tensor,
                cos: torch.Tensor,
                sin: torch.Tensor,
                *,
                tick: int,
                past_len: int = 0,
                selected_mask: torch.Tensor | None = None,
                attn_mask: torch.Tensor | None = None,
            ) -> torch.Tensor:
                B, T, _ = x_in.shape
                if past_len == 0 and k_full.shape[2] == T and attn_mask is None:
                    q, k_rep, _, S = _prepare_q_kv(op, x_in, q_raw, k_full, v_full, cos, sin)
                    scale = 1.0 / math.sqrt(op.head_dim)
                    scores = torch.matmul(q.float(), k_rep.float().transpose(-1, -2)) * scale
                    causal = torch.arange(T, device=x_in.device).unsqueeze(0) <= torch.arange(
                        T, device=x_in.device
                    ).unsqueeze(1)
                    if S > 0:
                        allowed = torch.cat(
                            (torch.ones((T, S), device=x_in.device, dtype=torch.bool), causal), dim=-1
                        )
                    else:
                        allowed = causal
                    scores = scores.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), -float("inf"))
                    probs = F.softmax(scores, dim=-1)
                    mask = selected_mask if selected_mask is not None else torch.ones((B, T), dtype=torch.bool, device=x_in.device)
                    dom_acc.record(tick, probs, mask, S)
                    agg_all.record(tick, probs, mask, S)
                    if dname == "passkey_long":
                        agg_passkey.record(tick, probs, mask, S)
                return orig_fn(
                    x_in, q_raw, gate_raw, k_full, v_full, cos, sin,
                    tick=tick, past_len=past_len, selected_mask=selected_mask, attn_mask=attn_mask,
                )

            return wrapped_finish

        with patch_global_finish(cp, make_diag_fn):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = cp(x, compute_price=0.0, noise_scale=0.0, use_balance_bias=False, active_max_ticks=16)

        per_domain[dname] = dom_acc.summarize()
        ov = per_domain[dname]["overall"]
        print(
            f"  [{dname:12s} | T={x.shape[1]:4d}] tok*ticks={ov['total_active_global_token_ticks']:5d} "
            f"| sink={ov['sink']:.3f} "
            f"| s=16: hard={ov['sigma_16']['hard']:.3f} soft={ov['sigma_16']['soft']:.3f} "
            f"| s=32: hard={ov['sigma_32']['hard']:.3f} soft={ov['sigma_32']['soft']:.3f} "
            f"| s=64: hard={ov['sigma_64']['hard']:.3f} soft={ov['sigma_64']['soft']:.3f}",
            flush=True,
        )

    all_sum = agg_all.summarize()
    pk_sum = agg_passkey.summarize()

    print("\n  --- Tick-by-Tick GLOBAL Mass Breakdown (All 6 Prompts Aggregated) ---", flush=True)
    print(
        f"  {'Tick':>4s} | {'Toks':>5s} | {'Sink':>6s} | "
        f"{'s16 Hard':>8s} {'s16 Soft':>8s} | {'s32 Hard':>8s} {'s32 Soft':>8s} | {'s64 Hard':>8s} {'s64 Soft':>8s}",
        flush=True,
    )
    for t in range(16):
        r = all_sum["by_tick"][str(t)]
        print(
            f"  {t:4d} | {r['active_tokens']:5d} | {r['sink']:6.3f} | "
            f"{r['sigma_16']['hard']:8.3f} {r['sigma_16']['soft']:8.3f} | "
            f"{r['sigma_32']['hard']:8.3f} {r['sigma_32']['soft']:8.3f} | "
            f"{r['sigma_64']['hard']:8.3f} {r['sigma_64']['soft']:8.3f}",
            flush=True,
        )

    return {"all_prompts": all_sum, "passkey_long": pk_sum, "per_domain": per_domain}


# ---------------------------------------------------------------------------
# Part 2: Zero-Shot Range-Split Freeze (K_hard Computed Once vs Full Recompute)
# ---------------------------------------------------------------------------


@dataclass
class RangeSplitFreezeState:
    """Shared across all 4 Counterpoint cores for one forward pass."""
    sigma: int
    mode: str  # "none" (unfrozen LSE sanity), "once_per_token", "per_bank"
    o_hard: torch.Tensor | None = None
    l_hard: torch.Tensor | None = None
    has_hard: torch.Tensor | None = None
    last_bank_ptr: int = -1
    hard_computed_toks: int = 0
    hard_reused_toks: int = 0

    def ensure_buffers(self, B: int, H: int, T: int, D: int, device: torch.device) -> None:
        if self.o_hard is None:
            self.o_hard = torch.zeros((B, H, T, D), device=device, dtype=torch.float32)
            self.l_hard = torch.full((B, H, T, 1), -float("inf"), device=device, dtype=torch.float32)
            self.has_hard = torch.zeros((B, T), device=device, dtype=torch.bool)


def _rangesplit_lse_attention(
    op: GlobalAttentionOp,
    x_in: torch.Tensor,
    q_raw: torch.Tensor,
    gate_raw: torch.Tensor | None,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    tick: int,
    past_len: int,
    selected_mask: torch.Tensor | None,
    state: RangeSplitFreezeState,
) -> torch.Tensor:
    """Exact LSE-merged Range-Split Attention supporting unfrozen sanity, once_per_token, and per_bank freeze."""
    B, T, _ = x_in.shape
    if B != 1:
        raise ValueError("RangeSplitFreeze evaluator expects B == 1")
    q, k_rep, v_rep, S = _prepare_q_kv(op, x_in, q_raw, k_full, v_full, cos, sin)
    H, D = op.num_heads, op.head_dim
    state.ensure_buffers(B, H, T, D, x_in.device)

    bank_ptr = int(k_full.data_ptr())
    if state.mode == "per_bank" and bank_ptr != state.last_bank_ptr:
        state.has_hard.zero_()  # type: ignore[union-attr]
        state.last_bank_ptr = bank_ptr

    sel_1d = selected_mask[0] if selected_mask is not None else torch.ones(T, device=x_in.device, dtype=torch.bool)
    sel_pos = torch.nonzero(sel_1d, as_tuple=False).squeeze(-1)
    n_sel = int(sel_pos.numel())
    if n_sel == 0:
        return torch.zeros_like(x_in)

    scale = 1.0 / math.sqrt(D)
    k_ctx = k_rep[:, :, S:, :].float()  # [1, H, T, D]
    v_ctx = v_rep[:, :, S:, :].float()  # [1, H, T, D]
    k_pos = torch.arange(T, device=x_in.device).unsqueeze(0)  # [1, T]

    if state.mode == "none":
        compute_mask_1d = sel_1d
    else:
        compute_mask_1d = sel_1d & (~state.has_hard[0])  # type: ignore[index]

    compute_pos = torch.nonzero(compute_mask_1d, as_tuple=False).squeeze(-1)
    n_comp = int(compute_pos.numel())
    n_reuse = n_sel - n_comp
    state.hard_computed_toks += n_comp
    state.hard_reused_toks += n_reuse

    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        # 1. Compute K_hard (0 <= dist <= sigma) only for tokens that need it
        if n_comp > 0:
            q_comp = q[:, :, compute_pos, :].float()  # [1, H, n_comp, D]
            dist_comp = compute_pos.unsqueeze(1) - k_pos  # [n_comp, T]
            hard_mask = (dist_comp >= 0) & (dist_comp <= state.sigma)
            sc_hard = torch.matmul(q_comp, k_ctx.float().transpose(-1, -2)) * scale
            sc_hard = sc_hard.masked_fill(~hard_mask.unsqueeze(0).unsqueeze(0), -float("inf"))
            l_hard_comp = torch.logsumexp(sc_hard, dim=-1, keepdim=True)  # [1, H, n_comp, 1]
            p_hard_comp = torch.softmax(sc_hard, dim=-1)
            o_hard_comp = torch.matmul(p_hard_comp, v_ctx.float())  # [1, H, n_comp, D]
            state.o_hard[:, :, compute_pos, :] = o_hard_comp  # type: ignore[index]
            state.l_hard[:, :, compute_pos, :] = l_hard_comp  # type: ignore[index]
            state.has_hard[0, compute_pos] = True  # type: ignore[index]

        # Read cached (O_hard, L_hard) for all active GLOBAL tokens
        o_hard_sel = state.o_hard[:, :, sel_pos, :]  # type: ignore[index]
        l_hard_sel = state.l_hard[:, :, sel_pos, :]  # type: ignore[index]

        # 2. Compute dynamic K_soft (dist > sigma, plus global sinks) with current tick's q_t & active bank
        q_sel = q[:, :, sel_pos, :].float()  # [1, H, n_sel, D]
        dist_sel = sel_pos.unsqueeze(1) - k_pos  # [n_sel, T]
        soft_ctx_mask = dist_sel > state.sigma
        sc_soft_ctx = torch.matmul(q_sel, k_ctx.float().transpose(-1, -2)) * scale
        sc_soft_ctx = sc_soft_ctx.masked_fill(~soft_ctx_mask.unsqueeze(0).unsqueeze(0), -float("inf"))

        if S > 0:
            k_sink = k_rep[:, :, :S, :].float()
            sc_sink = torch.matmul(q_sel, k_sink.transpose(-1, -2)) * scale
            sc_soft = torch.cat((sc_sink, sc_soft_ctx), dim=-1)
            v_soft = v_rep.float()
        else:
            sc_soft = sc_soft_ctx
            v_soft = v_ctx.float()

        has_soft = torch.isfinite(sc_soft).any(dim=-1, keepdim=True)
        safe_sc_soft = sc_soft.masked_fill(~has_soft, 0.0)
        l_soft_raw = torch.logsumexp(safe_sc_soft, dim=-1, keepdim=True)
        l_soft = torch.where(has_soft, l_soft_raw, torch.full_like(l_soft_raw, -float("inf")))
        p_soft = torch.where(has_soft, torch.softmax(safe_sc_soft, dim=-1), 0.0)
        o_soft = torch.matmul(p_soft, v_soft)  # [1, H, n_sel, D]

        # 3. Exact online-softmax LSE merge of cached K_hard and dynamic K_soft
        m = torch.maximum(l_hard_sel, l_soft)
        w_hard = torch.exp(l_hard_sel - m)
        w_soft = torch.exp(l_soft - m)
        o_merged = (w_hard * o_hard_sel + w_soft * o_soft) / (w_hard + w_soft).clamp_min(1e-12)

    attn_out = torch.zeros((B, H, T, D), device=x_in.device, dtype=x_in.dtype)
    attn_out[:, :, sel_pos, :] = o_merged.to(x_in.dtype)
    return _project_delta(op, x_in, attn_out, gate_raw, tick, selected_mask)


@torch.no_grad()
def eval_freeze_config(
    cp,
    encoded: dict[str, torch.Tensor],
    passkey_tail_len: int,
    *,
    sigma: int,
    mode: str,
) -> dict:
    """Evaluate 5-domain PPL and PASSKEY_LONG PPL under a given Range-Split freeze mode."""
    domain_ppls: dict[str, float] = {}
    five_nlls: list[float] = []
    tot_comp = 0
    tot_reused = 0

    for name, ids in encoded.items():
        x, y = ids[:, :-1], ids[:, 1:]
        if mode == "stock":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = cp(x, compute_price=0.0, noise_scale=0.0, use_balance_bias=False, active_max_ticks=16)
        else:
            state = RangeSplitFreezeState(sigma=sigma, mode=mode)

            def make_freeze_fn(op: GlobalAttentionOp, orig_fn, _st=state):
                def wrapped_finish(
                    x_in: torch.Tensor,
                    q_raw: torch.Tensor,
                    gate_raw: torch.Tensor | None,
                    k_full: torch.Tensor,
                    v_full: torch.Tensor,
                    cos: torch.Tensor,
                    sin: torch.Tensor,
                    *,
                    tick: int,
                    past_len: int = 0,
                    selected_mask: torch.Tensor | None = None,
                    attn_mask: torch.Tensor | None = None,
                ) -> torch.Tensor:
                    if past_len == 0 and k_full.shape[2] == x_in.shape[1] and attn_mask is None:
                        return _rangesplit_lse_attention(
                            op, x_in, q_raw, gate_raw, k_full, v_full, cos, sin,
                            tick=tick, past_len=past_len, selected_mask=selected_mask, state=_st,
                        )
                    return orig_fn(
                        x_in, q_raw, gate_raw, k_full, v_full, cos, sin,
                        tick=tick, past_len=past_len, selected_mask=selected_mask, attn_mask=attn_mask,
                    )

                return wrapped_finish

            with patch_global_finish(cp, make_freeze_fn):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = cp(x, compute_price=0.0, noise_scale=0.0, use_balance_bias=False, active_max_ticks=16)
            tot_comp += state.hard_computed_toks
            tot_reused += state.hard_reused_toks

        nll, ppl, _ = metrics_from_logits(out["logits"], y)
        domain_ppls[name] = round(ppl, 3)
        if name != "passkey_long":
            five_nlls.append(nll)
        else:
            # Target-code NLL/PPL on the final answer code tokens ("73914.")
            lf = out["logits"][:, -passkey_tail_len:, :].float()
            yt = y[:, -passkey_tail_len:]
            ans_nll = float(F.cross_entropy(lf.reshape(-1, lf.shape[-1]), yt.reshape(-1)).item())
            ans_ppl = math.exp(min(ans_nll, 20.0))

    five_mean_ppl = math.exp(sum(five_nlls) / len(five_nlls))
    tot_calls = tot_comp + tot_reused
    savings_pct = (100.0 * tot_reused / tot_calls) if tot_calls > 0 else 0.0
    return {
        "mode": mode,
        "sigma": sigma,
        "five_domain_ppl": round(five_mean_ppl, 3),
        "passkey_long_seq_ppl": domain_ppls["passkey_long"],
        "passkey_long_ans_ppl": round(ans_ppl, 3),
        "k_hard_savings_pct": round(savings_pct, 2),
        "k_hard_computed": tot_comp,
        "k_hard_reused": tot_reused,
        "domains": domain_ppls,
    }


@torch.no_grad()
def run_part2_freeze(cp, tok, encoded: dict[str, torch.Tensor]) -> list[dict]:
    """Part 2: Zero-Shot Range-Split Freeze on hf_instruct_v7."""
    print("\n" + "=" * 88, flush=True)
    print("PART 2 — Zero-Shot Range-Split Freeze (K_hard Once vs Full Recompute) on hf_instruct_v7", flush=True)
    print("=" * 88, flush=True)

    tail_len = len(tok(PASSKEY_CODE, add_special_tokens=False)["input_ids"]) + 1
    results: list[dict] = []

    configs: list[tuple[str, int]] = [("stock", 0), ("none", 32)]
    for sigma in SIGMAS_DIAG:
        configs.append(("once_per_token", sigma))
        configs.append(("per_bank", sigma))

    print(
        f"  {'Mode':>15s} | {'Sigma':>5s} | {'5-Dom PPL':>9s} | {'PK Seq PPL':>10s} | {'PK Ans PPL':>10s} | "
        f"{'K_hard Skip%':>12s} | {'Prose':>6s} {'Code':>6s} {'Math':>6s} {'Retr':>6s} {'Chat':>6s}",
        flush=True,
    )
    for mode, sigma in configs:
        rec = eval_freeze_config(cp, encoded, tail_len, sigma=sigma, mode=mode)
        results.append(rec)
        d = rec["domains"]
        print(
            f"  {rec['mode']:>15s} | {rec['sigma']:5d} | {rec['five_domain_ppl']:9.3f} | "
            f"{rec['passkey_long_seq_ppl']:10.3f} | {rec['passkey_long_ans_ppl']:10.3f} | "
            f"{rec['k_hard_savings_pct']:11.2f}% | "
            f"{d['prose']:6.2f} {d['code']:6.2f} {d['math']:6.2f} {d['retrieval']:6.2f} {d['chat']:6.2f}",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Part 3: Range-Split 3-Level AABB Sparse GLOBAL Benchmark (32K .. 2M)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _attend_frozen_khard_decode(
    bank: SparseGlobalBankCache,
    q_post_rope: torch.Tensor,
    q_pre_rope: torch.Tensor,
    o_hard_cached: torch.Tensor,
    l_hard_cached: torch.Tensor,
    *,
    sink_k: torch.Tensor,
    sink_v: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Subsequent-tick decode when K_hard (o_hard_cached, l_hard_cached) is frozen: route+attend K_soft+sinks & LSE-merge."""
    B, H_q, _, D = q_post_rope.shape
    top_blks, nodes_eval = bank.route_topk_blocks(q_pre_rope)
    Bblk = bank.cfg.block_size

    parts_k = [sink_k.to(q_post_rope.dtype).expand(B, -1, -1, -1)]
    parts_v = [sink_v.to(q_post_rope.dtype).expand(B, -1, -1, -1)]
    if top_blks.shape[1] > 0:
        tok_offs = torch.arange(Bblk, device=bank.device)
        tok_idx = (top_blks.unsqueeze(-1) * Bblk + tok_offs).reshape(B, -1)
        gather_idx = tok_idx.view(B, 1, -1, 1).expand(B, bank.num_kv_heads, -1, D)
        parts_k.append(bank.k_buf.gather(2, gather_idx))
        parts_v.append(bank.v_buf.gather(2, gather_idx))

    k_soft = torch.cat(parts_k, dim=2)
    v_soft = torch.cat(parts_v, dim=2)
    if bank.num_kv_heads != H_q:
        rep = H_q // bank.num_kv_heads
        k_soft = k_soft.repeat_interleave(rep, dim=1)
        v_soft = v_soft.repeat_interleave(rep, dim=1)

    sc_soft = torch.matmul(q_post_rope.float(), k_soft.float().transpose(-1, -2)) * (D ** -0.5)
    l_soft = torch.logsumexp(sc_soft, dim=-1, keepdim=True)
    o_soft = torch.matmul(torch.softmax(sc_soft, dim=-1), v_soft.float())

    m = torch.maximum(l_hard_cached, l_soft)
    wh = torch.exp(l_hard_cached - m)
    ws = torch.exp(l_soft - m)
    out = ((wh * o_hard_cached + ws * o_soft) / (wh + ws).clamp_min(1e-12)).to(q_post_rope.dtype)
    return out, {"soft_attended_tokens": int(k_soft.shape[2]), "routing_nodes": int(nodes_eval)}


@torch.no_grad()
def _compute_khard_once(
    bank: SparseGlobalBankCache,
    q_post_rope: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (O_hard, LSE_hard) once for the local window of size `bank.cfg.window_size`."""
    B, H_q, _, D = q_post_rope.shape
    win_start = max(0, bank.length - bank.cfg.window_size)
    k_h = bank.k_buf[:, :, win_start : bank.length]
    v_h = bank.v_buf[:, :, win_start : bank.length]
    if bank.num_kv_heads != H_q:
        rep = H_q // bank.num_kv_heads
        k_h = k_h.repeat_interleave(rep, dim=1)
        v_h = v_h.repeat_interleave(rep, dim=1)
    sc_h = torch.matmul(q_post_rope.float(), k_h.float().transpose(-1, -2)) * (D ** -0.5)
    l_h = torch.logsumexp(sc_h, dim=-1, keepdim=True)
    o_h = torch.matmul(torch.softmax(sc_h, dim=-1), v_h.float())
    return o_h, l_h


@torch.no_grad()
def run_part3_sparse_benchmark(num_heads: int = 12, head_dim: int = 64) -> list[dict]:
    """Part 3: Range-Split 3-Level AABB Sparse GLOBAL Benchmark across 32K, 256K, 1M, 2M tokens."""
    print("\n" + "=" * 88, flush=True)
    print("PART 3 — Range-Split 3-Level AABB Sparse GLOBAL Benchmark (32K, 256K, 1M, 2M on RTX 4000)", flush=True)
    print("=" * 88, flush=True)

    device = torch.device("cuda")
    dtype = torch.bfloat16
    results: list[dict] = []

    # Baseline matching exp_sparse_global_4m.py + Range-Split grid (sigma x B)
    configs: list[tuple[str, int, int]] = [("baseline_512_B16", 512, 16)]
    for sigma in SIGMAS_PART3:
        for budget in BUDGETS_PART3:
            configs.append((f"rs_s{sigma}_B{budget}", sigma, budget))

    for seq_len in SCALES_PART3:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        init_cfg = SparseGlobalConfig(
            block_size=64, fanout=64, beam_size=16, topk_blocks=16, window_size=512, dense_threshold=2048
        )
        bank = SparseGlobalBankCache(1, 1, head_dim, seq_len + 16, device=device, dtype=dtype, cfg=init_cfg)
        sink_k = torch.randn(1, 1, 2, head_dim, device=device, dtype=dtype) * 0.1
        sink_v = torch.randn(1, 1, 2, head_dim, device=device, dtype=dtype) * 0.1

        # Populate structured topic-cluster haystack identically to exp_sparse_global_4m.py
        chunk = min(65536, seq_len)
        n_written = 0
        while n_written < seq_len:
            cur = min(chunk, seq_len - n_written)
            n_blks = max(1, cur // 64)
            rem = cur - n_blks * 64
            topic = F.normalize(torch.randn(1, 1, n_blks, 1, head_dim, device=device, dtype=torch.float32), dim=-1)
            tok_noise = F.normalize(torch.randn(1, 1, n_blks, 64, head_dim, device=device, dtype=torch.float32), dim=-1)
            k_blk = F.normalize(0.75 * topic + 0.66 * tok_noise, dim=-1).view(1, 1, n_blks * 64, head_dim).to(dtype)
            if rem > 0:
                k_tail = F.normalize(torch.randn(1, 1, rem, head_dim, device=device, dtype=torch.float32), dim=-1).to(dtype)
                k_pre = torch.cat([k_blk, k_tail], dim=2)
            else:
                k_pre = k_blk
            v_new = torch.randn(1, 1, cur, head_dim, device=device, dtype=dtype) * 0.2
            bank.append(k_pre, v_new, k_pre_rope=k_pre)
            n_written += cur

        # Plant 3 needles at 10%, 50%, 85% depth (all outside window_size <= 512)
        needle_positions = [
            int(seq_len * 0.10) // 64 * 64 + 7,
            int(seq_len * 0.50) // 64 * 64 + 19,
            int(seq_len * 0.85) // 64 * 64 + 31,
        ]
        needles: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        for npos in needle_positions:
            if npos >= seq_len - 512:
                continue
            blk_id = npos // 64
            needle_dir = F.normalize(torch.randn(1, 1, 1, head_dim, device=device, dtype=torch.float32), dim=-1)
            needle_val = F.normalize(torch.randn(1, 1, 1, head_dim, device=device, dtype=torch.float32), dim=-1).to(dtype) * 5.0
            b_start, b_end = blk_id * 64, (blk_id + 1) * 64
            bank.k_buf[:, :, b_start:b_end] = F.normalize(
                0.55 * bank.k_buf[:, :, b_start:b_end].float() + 0.85 * needle_dir, dim=-1
            ).to(dtype)
            bank.k_buf[:, :, npos : npos + 1] = (needle_dir * 4.0).to(dtype)
            bank.v_buf[:, :, npos : npos + 1] = needle_val
            bank.refresh_block_path(blk_id)
            q_needle = (needle_dir * 4.0).expand(1, num_heads, 1, head_dim).to(dtype)
            needles.append((blk_id, q_needle, needle_val))

        four_bank_kv_mb = 4 * bank.kv_bytes() / (1024 ** 2)
        four_bank_idx_mb = 4 * bank.index_bytes() / (1024 ** 2)
        four_bank_total_mb = four_bank_kv_mb + four_bank_idx_mb
        b_per_tok = 4 * (bank.kv_bytes() + bank.index_bytes()) / seq_len
        peak_cuda_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        q_test = F.normalize(torch.randn(1, num_heads, 1, head_dim, device=device, dtype=torch.float32), dim=-1).to(dtype)

        print(
            f"\n  --- Scale N = {seq_len:,d} | 4-bank VRAM = {four_bank_total_mb:.1f} MiB ({b_per_tok:.1f} B/tok) "
            f"| 1-bank Peak CUDA = {peak_cuda_mb:.1f} MiB ---",
            flush=True,
        )
        print(
            f"  {'Config':>18s} | {'sigma':>5s} | {'B':>2s} | {'AttTok':>6s} | {'Nodes':>5s} | "
            f"{'Recall':>6s} | {'ValCos':>6s} | {'Sparse ms':>9s} | {'FrozenKh ms':>11s}",
            flush=True,
        )

        for label, sigma, budget in configs:
            bank.cfg = SparseGlobalConfig(
                block_size=64,
                fanout=64,
                beam_size=16,
                topk_blocks=budget,
                window_size=sigma,
                dense_threshold=2048,
            )

            recalls = 0
            cos_sims = []
            for blk_id, q_needle, needle_val in needles:
                top_blks, _ = bank.route_topk_blocks(q_needle)
                recalls += int(bool((top_blks == blk_id).any().item()))
                out_sp, _ = bank.attend_sparse_decode(q_needle, q_needle, sink_k=sink_k, sink_v=sink_v)
                cos_sims.append(float(F.cosine_similarity(out_sp[0, 0, 0].float(), needle_val[0, 0, 0].float(), dim=-1).item()))

            # Time standard SparseGlobalBankCache.attend_sparse_decode
            for _ in range(10):
                _, meta = bank.attend_sparse_decode(q_test, q_test, sink_k=sink_k, sink_v=sink_v)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 50
            for _ in range(iters):
                _, meta = bank.attend_sparse_decode(q_test, q_test, sink_k=sink_k, sink_v=sink_v)
            torch.cuda.synchronize()
            sparse_ms = (time.perf_counter() - t0) * 1000.0 / iters

            # Time frozen-K_hard subsequent-tick decode (reusing cached O_hard, LSE_hard)
            o_hard_c, l_hard_c = _compute_khard_once(bank, q_test)
            for _ in range(10):
                _ = _attend_frozen_khard_decode(
                    bank, q_test, q_test, o_hard_c, l_hard_c, sink_k=sink_k, sink_v=sink_v
                )
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(iters):
                _ = _attend_frozen_khard_decode(
                    bank, q_test, q_test, o_hard_c, l_hard_c, sink_k=sink_k, sink_v=sink_v
                )
            torch.cuda.synchronize()
            frozen_ms = (time.perf_counter() - t1) * 1000.0 / iters

            peak_cfg_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            rec = {
                "seq_len": seq_len,
                "config": label,
                "sigma": sigma,
                "topk_blocks": budget,
                "attended_tokens": meta["attended_tokens"],
                "routing_nodes": meta["routing_nodes"],
                "needle_recall": f"{recalls}/{len(needles)}",
                "needle_recall_exact": recalls == len(needles),
                "needle_value_cos": round(sum(cos_sims) / max(len(cos_sims), 1), 4),
                "sparse_ms_per_tick": round(sparse_ms, 3),
                "frozen_khard_ms_per_tick": round(frozen_ms, 3),
                "total_4bank_mb": round(four_bank_total_mb, 2),
                "bytes_per_tok_4bank": round(b_per_tok, 2),
                "peak_1bank_cuda_mb": round(peak_cfg_mb, 2),
            }
            results.append(rec)
            print(
                f"  {label:>18s} | {sigma:5d} | {budget:2d} | {rec['attended_tokens']:6d} | {rec['routing_nodes']:5d} | "
                f"{rec['needle_recall']:>6s} | {rec['needle_value_cos']:6.3f} | "
                f"{rec['sparse_ms_per_tick']:9.3f} | {rec['frozen_khard_ms_per_tick']:11.3f}",
                flush=True,
            )

        del bank, sink_k, sink_v, needles, q_test
        gc.collect()
        torch.cuda.empty_cache()

    return results


def main() -> None:
    t_start = time.time()
    print("=== PENNe RANGE-SPLIT KERNEL ON COUNTERPOINT GLOBAL ===", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    hf = CounterpointHFForCausalLM.from_pretrained(MODEL_PATH).to(device="cuda", dtype=torch.bfloat16).eval()
    cp = hf.vm
    encoded = {k: tok(v, return_tensors="pt")["input_ids"].cuda() for k, v in PROMPTS_EVAL.items()}

    part1 = run_part1_diagnostic(cp, encoded)
    part2 = run_part2_freeze(cp, tok, encoded)

    # Free hf_instruct_v7 completely before Part 3 so RTX 4000 8 GB VRAM is clean up to 2M tokens
    del hf, cp, tok, encoded
    gc.collect()
    torch.cuda.empty_cache()

    part3 = run_part3_sparse_benchmark(num_heads=12, head_dim=64)

    payload = {
        "model_path": MODEL_PATH,
        "part1_attention_mass": part1,
        "part2_rangesplit_freeze": part2,
        "part3_sparse_aabb_benchmark": part3,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved results to {OUT_JSON} in {payload['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
