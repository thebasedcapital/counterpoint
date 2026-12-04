"""PENNe Many-Body Expansion (MBE) Residual Decomposition & Multi-Scale Difference Supervision.

Tests Section 1.3 & S1.7 of PENNe on Counterpoint-135M (hf_base_v7 & hf_instruct_v7):
  Part 1 — Zero-Shot Many-Body Depth Decomposition Diagnostic across 5 audit domains:
    Decomposes per-token NLL across K=4, K=8, K=16 into:
      * 1-Body (Shallow Local Syntax): NLL(K=4)
      * 2-Body (Mid-Depth Residual Gain): Delta_mid = NLL(K=4) - NLL(K=8)
      * Many-Body (Deep Reasoning/Retrieval Gain): Delta_deep = NLL(K=8) - NLL(K=16)
    Quantifies solved-at-K=4 token share and concentration of deep gain in top-10%/20% tokens.

  Part 2 — Controlled MBE-Residual Fine-Tuning Experiment (~120 steps on hf_base_v7):
    Updates ONLY scheduler + depth modulators + final_norm/head_factor + rank-16 LoRA on R/G
    with gradient checkpointing (<3 GB VRAM on RTX 4000). Compares on identical data & seed:
      * (A) Baseline Standard NTP CE (K=16)
      * (B) PENNe-MBE Residual-Weighted CE + Outlier Soft-Clamp (S1.7) + Depth-Improvement Hinge
    Evaluates both on held-out DCLM val and the exact 5-domain audit at K=12 / K=16 / K=20.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from counterpoint.hf_export import CounterpointHFForCausalLM
from eval.exp_loopcd_quant import DOMAIN_TEXTS, metrics_from_logits

BASE_V7_PATH = "/home/dell/data/counterpoint/hf_models/hf_base_v7"
INSTRUCT_V7_PATH = "/home/dell/data/counterpoint/hf_models/hf_instruct_v7"
DCLM_BIN_PATH = "/home/dell/data/counterpoint/dclm_part0_33m.bin"
DCLM_OLD_TOK_PATH = "/home/dell/data/counterpoint/tokenizer.json"
OUT_JSON_PATH = ROOT / "runs" / "exp_penne_mbe_residual.json"

AUDIT_DOMAINS: dict[str, str] = {
    "CODE_PYTHON": DOMAIN_TEXTS["code"],
    "MATH_PROOF": DOMAIN_TEXTS["math"],
    "SCIENCE_PROSE": DOMAIN_TEXTS["prose"],
    "PASSKEY_LONG": DOMAIN_TEXTS["retrieval"],
    "DIALOG_CHAT": DOMAIN_TEXTS["chat"],
}


def uniform_depth_grid(k: int) -> list[float]:
    return [(t + 1) / float(k) for t in range(k)]


# ---------------------------------------------------------------------------
# Part 1: Many-Body Depth Decomposition Diagnostic
# ---------------------------------------------------------------------------
@torch.no_grad()
def analyze_mbe_decomposition(
    cp_model: nn.Module,
    tok: Any,
    encoded_domains: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Run K=4, K=8, K=16 passes and decompose per-token NLL into 1-body, 2-body, and many-body."""
    cp_model.eval()
    domain_summaries: dict[str, dict[str, Any]] = {}

    all_nll4: list[torch.Tensor] = []
    all_nll8: list[torch.Tensor] = []
    all_nll16: list[torch.Tensor] = []
    all_dom_idx: list[torch.Tensor] = []
    all_tok_ids: list[torch.Tensor] = []
    dom_names = list(encoded_domains.keys())

    for d_idx, dom in enumerate(dom_names):
        ids = encoded_domains[dom]
        x, y = ids[:, :-1], ids[:, 1:]
        nll_by_k: dict[int, torch.Tensor] = {}
        for k in (4, 8, 16):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = cp_model(
                    x,
                    compute_price=0.0,
                    noise_scale=0.0,
                    use_balance_bias=False,
                    active_max_ticks=k,
                    depth_grid=uniform_depth_grid(k),
                )
            logits = out["logits"].float()
            nll_tok = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                reduction="none",
            )
            nll_by_k[k] = nll_tok.cpu()

        n4, n8, n16 = nll_by_k[4], nll_by_k[8], nll_by_k[16]
        d_mid = n4 - n8
        d_deep = n8 - n16
        d_tot = n4 - n16

        solved_nll = n4 < 0.5
        solved_delta = d_tot.abs() < 0.05
        solved_either = solved_nll | solved_delta

        m4 = float(n4.mean().item())
        m8 = float(n8.mean().item())
        m16 = float(n16.mean().item())
        domain_summaries[dom] = {
            "num_tokens": int(n4.numel()),
            "nll_k4": round(m4, 4),
            "nll_k8": round(m8, 4),
            "nll_k16": round(m16, 4),
            "ppl_k4": round(math.exp(min(m4, 20.0)), 2),
            "ppl_k8": round(math.exp(min(m8, 20.0)), 2),
            "ppl_k16": round(math.exp(min(m16, 20.0)), 2),
            "delta_mid": round(float(d_mid.mean().item()), 4),
            "delta_deep": round(float(d_deep.mean().item()), 4),
            "delta_total": round(float(d_tot.mean().item()), 4),
            "pct_solved_nll_lt_05": round(float(solved_nll.float().mean().item()) * 100.0, 2),
            "pct_solved_abs_delta_lt_005": round(float(solved_delta.float().mean().item()) * 100.0, 2),
            "pct_solved_either": round(float(solved_either.float().mean().item()) * 100.0, 2),
        }

        all_nll4.append(n4)
        all_nll8.append(n8)
        all_nll16.append(n16)
        all_dom_idx.append(torch.full_like(n4, d_idx, dtype=torch.long))
        all_tok_ids.append(y.reshape(-1).cpu())

    n4_all = torch.cat(all_nll4)
    n8_all = torch.cat(all_nll8)
    n16_all = torch.cat(all_nll16)
    dom_all = torch.cat(all_dom_idx)
    tok_all = torch.cat(all_tok_ids)

    d_mid_all = n4_all - n8_all
    d_deep_all = n8_all - n16_all
    d_tot_all = n4_all - n16_all
    n_tok = int(n4_all.numel())

    solved_nll_all = n4_all < 0.5
    solved_delta_all = d_tot_all.abs() < 0.05
    solved_either_all = solved_nll_all | solved_delta_all

    # Rank tokens by many-body deep gain (Delta_deep) and by total gain (Delta_total)
    k10 = max(1, int(round(0.10 * n_tok)))
    k20 = max(1, int(round(0.20 * n_tok)))

    deep_sorted_idx = torch.argsort(d_deep_all, descending=True)
    tot_sorted_idx = torch.argsort(d_tot_all, descending=True)

    pos_deep_sum = float(d_deep_all.clamp_min(0.0).sum().item())
    net_deep_sum = float(d_deep_all.sum().item())
    pos_tot_sum = float(d_tot_all.clamp_min(0.0).sum().item())
    net_tot_sum = float(d_tot_all.sum().item())

    top10_deep_idx = deep_sorted_idx[:k10]
    top20_deep_idx = deep_sorted_idx[:k20]
    top10_tot_idx = tot_sorted_idx[:k10]
    top20_tot_idx = tot_sorted_idx[:k20]

    def _safe_pct(num: float, den: float) -> float | None:
        if abs(den) < 1e-8:
            return None
        return round((num / den) * 100.0, 2)

    top20_dom_counts = torch.bincount(dom_all[top20_deep_idx], minlength=len(dom_names))
    all_dom_counts = torch.bincount(dom_all, minlength=len(dom_names))
    top20_dom_pct = {
        dom_names[i]: round(float(top20_dom_counts[i].item()) / float(k20) * 100.0, 2)
        for i in range(len(dom_names))
    }
    top20_dom_enrichment = {
        dom_names[i]: round(
            (float(top20_dom_counts[i].item()) / float(k20))
            / max(float(all_dom_counts[i].item()) / float(n_tok), 1e-8),
            2,
        )
        for i in range(len(dom_names))
    }

    top_tokens_sample: list[dict[str, Any]] = []
    for idx_t in deep_sorted_idx[:15].tolist():
        tok_str = tok.decode([int(tok_all[idx_t].item())])
        top_tokens_sample.append(
            {
                "domain": dom_names[int(dom_all[idx_t].item())],
                "token": tok_str,
                "nll_k4": round(float(n4_all[idx_t].item()), 3),
                "nll_k8": round(float(n8_all[idx_t].item()), 3),
                "nll_k16": round(float(n16_all[idx_t].item()), 3),
                "delta_mid": round(float(d_mid_all[idx_t].item()), 3),
                "delta_deep": round(float(d_deep_all[idx_t].item()), 3),
                "delta_total": round(float(d_tot_all[idx_t].item()), 3),
            }
        )

    pooled = {
        "total_tokens": n_tok,
        "mean_nll_k4": round(float(n4_all.mean().item()), 4),
        "mean_nll_k8": round(float(n8_all.mean().item()), 4),
        "mean_nll_k16": round(float(n16_all.mean().item()), 4),
        "mean_delta_mid": round(float(d_mid_all.mean().item()), 4),
        "mean_delta_deep": round(float(d_deep_all.mean().item()), 4),
        "mean_delta_total": round(float(d_tot_all.mean().item()), 4),
        "pct_solved_nll_lt_05": round(float(solved_nll_all.float().mean().item()) * 100.0, 2),
        "pct_solved_abs_delta_lt_005": round(float(solved_delta_all.float().mean().item()) * 100.0, 2),
        "pct_solved_either": round(float(solved_either_all.float().mean().item()) * 100.0, 2),
        "concentration": {
            "top10_count": k10,
            "top20_count": k20,
            "top10_pos_deep_gain_pct": _safe_pct(
                float(d_deep_all[top10_deep_idx].clamp_min(0.0).sum().item()), pos_deep_sum
            ),
            "top20_pos_deep_gain_pct": _safe_pct(
                float(d_deep_all[top20_deep_idx].clamp_min(0.0).sum().item()), pos_deep_sum
            ),
            "top10_net_deep_gain_pct": _safe_pct(float(d_deep_all[top10_deep_idx].sum().item()), net_deep_sum),
            "top20_net_deep_gain_pct": _safe_pct(float(d_deep_all[top20_deep_idx].sum().item()), net_deep_sum),
            "top10_pos_total_gain_pct": _safe_pct(
                float(d_tot_all[top10_tot_idx].clamp_min(0.0).sum().item()), pos_tot_sum
            ),
            "top20_pos_total_gain_pct": _safe_pct(
                float(d_tot_all[top20_tot_idx].clamp_min(0.0).sum().item()), pos_tot_sum
            ),
            "top10_net_total_gain_pct": _safe_pct(float(d_tot_all[top10_tot_idx].sum().item()), net_tot_sum),
            "top20_net_total_gain_pct": _safe_pct(float(d_tot_all[top20_tot_idx].sum().item()), net_tot_sum),
            "top20_deep_domain_breakdown_pct": top20_dom_pct,
            "top20_deep_domain_enrichment": top20_dom_enrichment,
        },
        "top_manybody_tokens": top_tokens_sample,
    }
    return {"domains": domain_summaries, "pooled": pooled}


def run_part1(tok: Any, encoded_domains: dict[str, torch.Tensor]) -> dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("PART 1: Many-Body Depth Decomposition Diagnostic (Zero-Shot K=4, 8, 16)", flush=True)
    print("=" * 80, flush=True)

    results: dict[str, Any] = {}
    for label, path in [("hf_base_v7", BASE_V7_PATH), ("hf_instruct_v7", INSTRUCT_V7_PATH)]:
        hf = CounterpointHFForCausalLM.from_pretrained(path).to(device="cuda", dtype=torch.bfloat16).eval()
        res = analyze_mbe_decomposition(hf.vm, tok, encoded_domains)
        results[label] = res

        p = res["pooled"]
        c = p["concentration"]
        print(f"\n--- {label} (N={p['total_tokens']} tokens across 5 domains) ---", flush=True)
        print(
            f"  {'Domain':<15s} | {'NLL@4':>6s} {'NLL@8':>6s} {'NLL@16':>6s} | "
            f"{'d_mid':>7s} {'d_deep':>7s} | {'NLL4<0.5':>8s} {'|dTot|<0.05':>11s} {'Solved%':>7s}",
            flush=True,
        )
        print("  " + "-" * 86, flush=True)
        for dom, d in res["domains"].items():
            print(
                f"  {dom:<15s} | {d['nll_k4']:6.3f} {d['nll_k8']:6.3f} {d['nll_k16']:6.3f} | "
                f"{d['delta_mid']:+7.4f} {d['delta_deep']:+7.4f} | "
                f"{d['pct_solved_nll_lt_05']:7.2f}% {d['pct_solved_abs_delta_lt_005']:10.2f}% {d['pct_solved_either']:6.2f}%",
                flush=True,
            )
        print("  " + "-" * 86, flush=True)
        print(
            f"  {'POOLED':<15s} | {p['mean_nll_k4']:6.3f} {p['mean_nll_k8']:6.3f} {p['mean_nll_k16']:6.3f} | "
            f"{p['mean_delta_mid']:+7.4f} {p['mean_delta_deep']:+7.4f} | "
            f"{p['pct_solved_nll_lt_05']:7.2f}% {p['pct_solved_abs_delta_lt_005']:10.2f}% {p['pct_solved_either']:6.2f}%",
            flush=True,
        )
        print(
            f"  Deep-Gain Concentration (ranked by Delta_deep): "
            f"Top 10% captures {c['top10_pos_deep_gain_pct']}% pos deep gain ({c['top10_net_deep_gain_pct']}% net) | "
            f"Top 20% captures {c['top20_pos_deep_gain_pct']}% pos deep gain ({c['top20_net_deep_gain_pct']}% net)",
            flush=True,
        )
        print(f"  Top-20% Many-Body Token Domain Mix (%): {c['top20_deep_domain_breakdown_pct']}", flush=True)
        print(f"  Top-20% Domain Enrichment (vs base rate): {c['top20_deep_domain_enrichment']}", flush=True)

        del hf
        gc.collect()
        torch.cuda.empty_cache()

    return results


# ---------------------------------------------------------------------------
# Part 2: LoRA, Re-tokenized DCLM Dataset, Evaluation & MBE Fine-Tuning
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """Lightweight rank-r LoRA wrapper keeping the base Linear weight frozen in bf16."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = int(r)
        self.scale = float(alpha) / float(r)
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.empty((self.r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, self.r), device=dev, dtype=torch.float32))
        nn.init.normal_(self.lora_a, mean=0.0, std=1.0 / math.sqrt(float(base.in_features)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        lora = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
        return out + lora.to(out.dtype)


def configure_trainable_adapter(cp_model: nn.Module, lora_rank: int = 16, lora_alpha: float = 32.0) -> tuple[int, int]:
    """Freeze heavy operator trunks and enable scheduler + depth modulators + norm/head + LoRA on R/G."""
    for p in cp_model.parameters():
        p.requires_grad_(False)

    # Inject rank-16 LoRA on REFINE (gate_up_proj, down_proj) and GLOBAL (out_proj)
    # Note: GlobalAttentionOp slices qkvg_proj.weight directly in write_kv/attend_with_kv,
    # so wrapping out_proj + RefineOp projections avoids materializing dense weight deltas.
    if lora_rank > 0:
        for op in cp_model.refine_ops:
            op.gate_up_proj = LoRALinear(op.gate_up_proj, r=lora_rank, alpha=lora_alpha)
            op.down_proj = LoRALinear(op.down_proj, r=lora_rank, alpha=lora_alpha)
        for op in cp_model.global_ops:
            op.out_proj = LoRALinear(op.out_proj, r=lora_rank, alpha=lora_alpha)

    trainable_modules: list[nn.Module] = [
        cp_model.scheduler,
        cp_model.local_norm,
        cp_model.global_norm,
        cp_model.refine_norm,
        cp_model.final_norm,
    ]
    for opt_mod in (cp_model.depth_scale, cp_model.h0_norm, cp_model.molo_in_norm, cp_model.tick_modulator):
        if opt_mod is not None:
            trainable_modules.append(opt_mod)
    for mod in trainable_modules:
        for p in mod.parameters():
            p.requires_grad_(True)

    for opt_param in (cp_model.h0_recall, cp_model.tick_scale, cp_model.molo_reinject_gate):
        if opt_param is not None:
            opt_param.requires_grad_(True)

    # Unfreeze low-rank channel_factor (256x768) of tied TokenEmbeddingHead, keeping large token_factor frozen
    if getattr(cp_model.embed, "channel_factor", None) is not None:
        cp_model.embed.channel_factor.requires_grad_(True)
    if getattr(cp_model.embed, "out_channel_factor", None) is not None:
        cp_model.embed.out_channel_factor.requires_grad_(True)

    # Keep small trainable parameters in fp32 for optimizer stability while frozen trunks stay bf16
    for p in cp_model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()

    trainable = sum(p.numel() for p in cp_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in cp_model.parameters())
    return trainable, total


def build_reencoded_dclm_chunks(
    tok_v7: Any,
    seq_len: int,
    *,
    train_raw_tokens: int = 240_000,
    val_raw_start: int = 27_000_000,
    val_raw_tokens: int = 64_000,
    bin_path: str = DCLM_BIN_PATH,
    old_tok_path: str = DCLM_OLD_TOK_PATH,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode disjoint DCLM uint16 .bin slices with the 50k tokenizer and re-encode with v7's 73k tokenizer."""
    raw = np.memmap(bin_path, dtype="<u2", mode="r")
    old_tok = Tokenizer.from_file(old_tok_path)

    def _reencode_slice(start: int, length: int) -> torch.Tensor:
        end = min(len(raw), start + length)
        arr = np.array(raw[start:end], dtype=np.int64)
        ids_out: list[int] = []
        chunk_sz = 4096
        for i in range(0, len(arr), chunk_sz):
            txt = old_tok.decode(arr[i : i + chunk_sz].tolist())
            if txt:
                ids_out.extend(tok_v7.encode(txt, add_special_tokens=False))
        step = seq_len + 1
        usable = (len(ids_out) // step) * step
        if usable < step:
            raise RuntimeError(f"Insufficient re-encoded tokens ({len(ids_out)}) for seq_len={seq_len}")
        return torch.tensor(ids_out[:usable], dtype=torch.long).view(-1, step)

    train_seqs = _reencode_slice(0, train_raw_tokens)
    val_seqs = _reencode_slice(val_raw_start, val_raw_tokens)
    return train_seqs, val_seqs


@torch.no_grad()
def evaluate_model_audit(
    cp_model: nn.Module,
    encoded_domains: dict[str, torch.Tensor],
    val_seqs: torch.Tensor,
    *,
    val_batches: int = 16,
    batch_size: int = 2,
) -> dict[str, Any]:
    """Evaluate 5-domain audit at K=12, 16, 20 and held-out DCLM val at K=4 and K=16."""
    cp_model.eval()
    audit: dict[str, Any] = {}
    for k in (12, 16, 20):
        nlls, accs, dom_ppls = [], [], {}
        for dom, ids in encoded_domains.items():
            x, y = ids[:, :-1], ids[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = cp_model(
                    x,
                    compute_price=0.0,
                    noise_scale=0.0,
                    use_balance_bias=False,
                    active_max_ticks=k,
                    depth_grid=uniform_depth_grid(k),
                )
            nll, ppl, acc = metrics_from_logits(out["logits"], y)
            nlls.append(nll)
            accs.append(acc)
            dom_ppls[dom] = round(ppl, 2)
        mean_nll = sum(nlls) / len(nlls)
        mean_acc = sum(accs) / len(accs)
        audit[f"K={k}"] = {
            "mean_nll": round(mean_nll, 4),
            "mean_ppl": round(math.exp(min(mean_nll, 20.0)), 2),
            "top1_acc_pct": round(mean_acc * 100.0, 2),
            "passkey_ppl": dom_ppls["PASSKEY_LONG"],
            "python_ppl": dom_ppls["CODE_PYTHON"],
            "math_ppl": dom_ppls["MATH_PROOF"],
            "science_ppl": dom_ppls["SCIENCE_PROSE"],
            "chat_ppl": dom_ppls["DIALOG_CHAT"],
            "domains": dom_ppls,
        }

    # Disjoint held-out DCLM validation NLL/PPL at K=4 and K=16
    n_use = min(val_batches * batch_size, val_seqs.shape[0])
    val_nll_4, val_nll_16 = [], []
    for i in range(0, n_use, batch_size):
        chunk = val_seqs[i : i + batch_size].cuda()
        vx, vy = chunk[:, :-1], chunk[:, 1:]
        for k, acc_list in ((4, val_nll_4), (16, val_nll_16)):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = cp_model(
                    vx,
                    compute_price=0.0,
                    noise_scale=0.0,
                    use_balance_bias=False,
                    active_max_ticks=k,
                    depth_grid=uniform_depth_grid(k),
                )
            nll, _, _ = metrics_from_logits(out["logits"], vy)
            acc_list.append(nll)

    m4 = sum(val_nll_4) / max(len(val_nll_4), 1)
    m16 = sum(val_nll_16) / max(len(val_nll_16), 1)
    heldout = {
        "nll_k4": round(m4, 4),
        "ppl_k4": round(math.exp(min(m4, 20.0)), 2),
        "nll_k16": round(m16, 4),
        "ppl_k16": round(math.exp(min(m16, 20.0)), 2),
        "delta_4_to_16": round(m4 - m16, 4),
    }
    return {"audit_5domain": audit, "heldout_val": heldout}


def soft_clamp_loss(loss_tok: torch.Tensor, tau: float = 10.0) -> torch.Tensor:
    """Smooth C^1 outlier soft-clamp (PENNe S1.7): identity below tau, tau + log1p(L - tau) above."""
    return torch.where(loss_tok > tau, tau + torch.log1p((loss_tok - tau).clamp_min(0.0)), loss_tok)


def train_arm(
    arm_name: str,
    mode: str,
    train_seqs: torch.Tensor,
    val_seqs: torch.Tensor,
    tok: Any,
    encoded_domains: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Fine-tune hf_base_v7 under arm (A) baseline CE or arm (B) PENNe-MBE residual supervision."""
    assert mode in ("baseline_ce", "penne_mbe")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()

    hf = CounterpointHFForCausalLM.from_pretrained(BASE_V7_PATH).to(device="cuda", dtype=torch.bfloat16)
    cp = hf.vm
    cp.gradient_checkpointing = True
    n_train_p, n_tot_p = configure_trainable_adapter(cp, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha)

    opt = torch.optim.AdamW(
        [p for p in cp.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)

    # Identical deterministic batch order for both arms
    gen = torch.Generator(device="cpu").manual_seed(args.seed + 101)
    n_seq = train_seqs.shape[0]
    order = torch.randperm(n_seq, generator=gen)
    cursor = 0

    def _next_batch() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal order, cursor
        if cursor + args.micro_batch_size > n_seq:
            order = torch.randperm(n_seq, generator=gen)
            cursor = 0
        idx = order[cursor : cursor + args.micro_batch_size]
        cursor += args.micro_batch_size
        chunk = train_seqs[idx].cuda(non_blocking=True)
        return chunk[:, :-1], chunk[:, 1:]

    grid_4 = uniform_depth_grid(4)
    grid_16 = uniform_depth_grid(16)
    t0 = time.perf_counter()
    train_log: list[dict[str, Any]] = []

    print(
        f"\n--- Training Arm [{arm_name}] ({mode}) | trainable={n_train_p:,}/{n_tot_p:,} "
        f"| steps={args.steps} bs={args.micro_batch_size}x{args.grad_accum} ---",
        flush=True,
    )

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        log_ce16 = 0.0
        log_hinge = 0.0
        log_w_mean = 0.0
        log_w_max = 1.0
        log_out_frac = 0.0

        for _ in range(args.grad_accum):
            bx, by = _next_batch()
            valid = (by.reshape(-1) != -100)
            valid_f = valid.float()
            n_valid = valid_f.sum().clamp_min(1.0)

            if mode == "penne_mbe":
                # 1) Shallow z_4 pass (no_grad, eval mode -> zero Gumbel noise / balance mutation)
                cp.eval()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_4 = cp(
                        bx,
                        compute_price=0.0,
                        noise_scale=0.0,
                        use_balance_bias=False,
                        active_max_ticks=4,
                        depth_grid=grid_4,
                    )
                    logits_4 = out_4["logits"].float().reshape(-1, out_4["logits"].shape[-1])
                    ce_4 = F.cross_entropy(logits_4, by.reshape(-1), reduction="none", ignore_index=-100)
                    p_4 = F.softmax(logits_4, dim=-1)
                    h_4 = -(p_4 * p_4.clamp_min(1e-12).log()).sum(dim=-1)
                    del out_4, logits_4, p_4

                # 2) Deep z_16 pass (with grad)
                cp.train()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_16 = cp(
                        bx,
                        compute_price=0.0,
                        noise_scale=0.3,
                        use_balance_bias=True,
                        active_max_ticks=16,
                        depth_grid=grid_16,
                    )
                logits_16 = out_16["logits"].float().reshape(-1, out_16["logits"].shape[-1])
                ce_16_tok = F.cross_entropy(logits_16, by.reshape(-1), reduction="none", ignore_index=-100)
                del logits_16

                # 3) MBE residual difficulty weights: w_i = 1 + alpha * clip(CE(z_4) - CE(z_16).detach(), 0, 5)
                delta_res = (ce_4 - ce_16_tok.detach()).clamp(0.0, 5.0)
                w_raw = 1.0 + args.alpha * delta_res
                w_norm = w_raw / (w_raw * valid_f).sum().div(n_valid).detach().clamp_min(1e-6)

                # 4) PENNe S1.7 outlier soft-clamp on token losses > tau (10.0)
                ce_clamped = soft_clamp_loss(ce_16_tok, tau=args.tau_softclamp)
                weighted_ce = (w_norm * ce_clamped * valid_f).sum() / n_valid

                # 5) Explicit depth-improvement hinge pushing CE(z_16) < CE(z_4) on high-entropy shallow tokens
                h_thresh = torch.quantile(h_4[valid], 1.0 - args.hinge_top_frac) if bool(valid.any()) else 0.0
                high_ent = valid & (h_4 >= h_thresh)
                hinge_tok = F.relu(ce_16_tok - ce_4 + args.hinge_margin)
                loss_hinge = (hinge_tok * high_ent.float()).sum() / high_ent.float().sum().clamp_min(1.0)

                loss = (weighted_ce + args.hinge_coef * loss_hinge + out_16["entropy_loss"]) / float(args.grad_accum)
                loss.backward()

                log_ce16 += float((ce_16_tok.detach() * valid_f).sum().div(n_valid).item()) / args.grad_accum
                log_hinge += float(loss_hinge.detach().item()) / args.grad_accum
                log_w_mean += float((w_raw * valid_f).sum().div(n_valid).item()) / args.grad_accum
                log_w_max = max(log_w_max, float(w_raw[valid].max().item()))
                log_out_frac += float(((ce_16_tok.detach() > args.tau_softclamp) & valid).float().mean().item()) / args.grad_accum
            else:
                cp.train()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_16 = cp(
                        bx,
                        compute_price=0.0,
                        noise_scale=0.3,
                        use_balance_bias=True,
                        active_max_ticks=16,
                        depth_grid=grid_16,
                    )
                logits_16 = out_16["logits"].float().reshape(-1, out_16["logits"].shape[-1])
                ce_16 = F.cross_entropy(logits_16, by.reshape(-1), ignore_index=-100)
                del logits_16

                loss = (ce_16 + out_16["entropy_loss"]) / float(args.grad_accum)
                loss.backward()
                log_ce16 += float(ce_16.detach().item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_([p for p in cp.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()

        if step in (1, 30, 60, 90, args.steps) or step % 40 == 0:
            vram_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
            rec = {
                "step": step,
                "ce16": round(log_ce16, 4),
                "hinge": round(log_hinge, 4),
                "w_mean": round(log_w_mean if mode == "penne_mbe" else 1.0, 3),
                "w_max": round(log_w_max, 3),
                "outlier_pct": round(log_out_frac * 100.0, 2),
                "peak_vram_mib": round(vram_mib, 1),
            }
            train_log.append(rec)
            print(
                f"  [{arm_name}] step={step:3d}/{args.steps} | ce16={rec['ce16']:.4f} "
                f"| hinge={rec['hinge']:.4f} | w_mean={rec['w_mean']:.2f} w_max={rec['w_max']:.2f} "
                f"| vram={rec['peak_vram_mib']:.0f} MiB",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    eval_res = evaluate_model_audit(cp, encoded_domains, val_seqs, val_batches=args.val_batches, batch_size=args.micro_batch_size)
    mbe_diag = analyze_mbe_decomposition(cp, tok, encoded_domains)

    del hf, cp, opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "mode": mode,
        "trainable_params": n_train_p,
        "total_params": n_tot_p,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_mib": round(peak_mib, 1),
        "peak_vram_gib": round(peak_mib / 1024.0, 3),
        "train_log": train_log,
        "heldout_val": eval_res["heldout_val"],
        "audit_5domain": eval_res["audit_5domain"],
        "mbe_pooled_summary": {
            k: mbe_diag["pooled"][k]
            for k in (
                "mean_nll_k4",
                "mean_nll_k8",
                "mean_nll_k16",
                "mean_delta_mid",
                "mean_delta_deep",
                "mean_delta_total",
                "pct_solved_nll_lt_05",
                "pct_solved_abs_delta_lt_005",
                "pct_solved_either",
            )
        },
        "mbe_concentration": mbe_diag["pooled"]["concentration"],
    }


def run_part2(
    tok: Any,
    encoded_domains: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("PART 2: Controlled MBE-Residual Fine-Tuning on hf_base_v7", flush=True)
    print("=" * 80, flush=True)

    train_seqs, val_seqs = build_reencoded_dclm_chunks(tok, seq_len=args.seq_len)
    print(
        f"  Re-encoded DCLM splits: train_seqs={tuple(train_seqs.shape)}, val_seqs={tuple(val_seqs.shape)}",
        flush=True,
    )

    # Stock hf_base_v7 reference
    hf_stock = CounterpointHFForCausalLM.from_pretrained(BASE_V7_PATH).to(device="cuda", dtype=torch.bfloat16).eval()
    stock_eval = evaluate_model_audit(
        hf_stock.vm, encoded_domains, val_seqs, val_batches=args.val_batches, batch_size=args.micro_batch_size
    )
    del hf_stock
    gc.collect()
    torch.cuda.empty_cache()

    arm_a = train_arm("A_Baseline_CE", "baseline_ce", train_seqs, val_seqs, tok, encoded_domains, args)
    arm_b = train_arm("B_PENNe_MBE", "penne_mbe", train_seqs, val_seqs, tok, encoded_domains, args)

    comparison: dict[str, Any] = {
        "heldout_val_ppl_k16_delta_B_minus_A": round(arm_b["heldout_val"]["ppl_k16"] - arm_a["heldout_val"]["ppl_k16"], 3),
        "heldout_val_delta_4_to_16_B_minus_A": round(
            arm_b["heldout_val"]["delta_4_to_16"] - arm_a["heldout_val"]["delta_4_to_16"], 4
        ),
    }
    print("\n=== PART 2 SUMMARY TABLE (5-Domain Audit @ K=12 / K=16 / K=20 + Held-Out DCLM Val) ===", flush=True)
    print(
        f"  {'Model':<16s} {'K':>3s} | {'MeanPPL':>8s} {'Top1Acc':>8s} | "
        f"{'Passkey':>8s} {'Python':>8s} {'Math':>8s} | {'ValPPL16':>8s} {'VRAM(GiB)':>9s}",
        flush=True,
    )
    print("  " + "-" * 92, flush=True)
    for label, res in [("Stock_base_v7", stock_eval), ("A_Baseline_CE", arm_a), ("B_PENNe_MBE", arm_b)]:
        vppl = res["heldout_val"]["ppl_k16"]
        vram = res.get("peak_vram_gib", 0.0)
        for k_key in ("K=12", "K=16", "K=20"):
            a = res["audit_5domain"][k_key]
            print(
                f"  {label:<16s} {k_key:>3s} | {a['mean_ppl']:8.2f} {a['top1_acc_pct']:7.2f}% | "
                f"{a['passkey_ppl']:8.2f} {a['python_ppl']:8.2f} {a['math_ppl']:8.2f} | "
                f"{vppl:8.2f} {vram:9.2f}",
                flush=True,
            )
        if label in ("A_Baseline_CE", "B_PENNe_MBE"):
            print("  " + "-" * 92, flush=True)

    for k_key in ("K=12", "K=16", "K=20"):
        aa = arm_a["audit_5domain"][k_key]
        bb = arm_b["audit_5domain"][k_key]
        comparison[k_key] = {
            "mean_ppl_delta": round(bb["mean_ppl"] - aa["mean_ppl"], 3),
            "top1_acc_delta_pp": round(bb["top1_acc_pct"] - aa["top1_acc_pct"], 2),
            "passkey_ppl_delta": round(bb["passkey_ppl"] - aa["passkey_ppl"], 3),
            "python_ppl_delta": round(bb["python_ppl"] - aa["python_ppl"], 3),
            "math_ppl_delta": round(bb["math_ppl"] - aa["math_ppl"], 3),
        }

    return {
        "config": {
            "steps": args.steps,
            "micro_batch_size": args.micro_batch_size,
            "grad_accum": args.grad_accum,
            "seq_len": args.seq_len,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "alpha": args.alpha,
            "tau_softclamp": args.tau_softclamp,
            "hinge_coef": args.hinge_coef,
            "hinge_margin": args.hinge_margin,
            "hinge_top_frac": args.hinge_top_frac,
            "seed": args.seed,
        },
        "stock_base_v7": stock_eval,
        "arm_A_baseline_ce": arm_a,
        "arm_B_penne_mbe": arm_b,
        "comparison_B_vs_A": comparison,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="PENNe MBE Residual Decomposition & Supervision on Counterpoint-135M")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--micro-batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--val-batches", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--alpha", type=float, default=0.5, help="MBE residual weight coefficient")
    ap.add_argument("--tau-softclamp", type=float, default=10.0, help="PENNe S1.7 outlier soft-clamp threshold")
    ap.add_argument("--hinge-coef", type=float, default=0.25, help="Depth-improvement hinge weight")
    ap.add_argument("--hinge-margin", type=float, default=0.05, help="Depth-improvement hinge margin")
    ap.add_argument("--hinge-top-frac", type=float, default=0.30, help="Top shallow-entropy fraction for hinge")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-part1", action="store_true")
    ap.add_argument("--skip-part2", action="store_true")
    ap.add_argument("--out", type=str, default=str(OUT_JSON_PATH))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()

    tok = AutoTokenizer.from_pretrained(BASE_V7_PATH, trust_remote_code=True)
    encoded_domains = {
        dom: tok(txt, return_tensors="pt")["input_ids"].cuda()
        for dom, txt in AUDIT_DOMAINS.items()
    }

    report: dict[str, Any] = {}
    if not args.skip_part1:
        report["part1_mbe_diagnostic"] = run_part1(tok, encoded_domains)
    if not args.skip_part2:
        report["part2_mbe_finetune"] = run_part2(tok, encoded_domains, args)
    report["total_elapsed_sec"] = round(time.perf_counter() - t_start, 2)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved PENNe MBE experiment results to {out_path} in {report['total_elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
