"""Experiment 1.5: Exact Apple LoopCD (arXiv:2610.02185) on Counterpoint-135M-Max.

Tests:
1. Exact b=1,2,4,8 (early tick sweep) + Eq. 4 Top-2 Margin Adaptive omega gating:
   omega = omega_max * (1 - (p_(1) - p_(2)))
2. Jason Titus RMS-matched LoopCD-Hidden vs raw Pre-Norm LoopCD-Hidden vs Post-Norm
3. Half-depth (K=6, 8, 10, 12) + LoopCD vs Full-depth (K=16) stock baseline!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from counterpoint.hf_export import CounterpointHFForCausalLM
from eval.exp_loopcd_quant import DOMAIN_TEXTS, metrics_from_logits


def apply_loopcd_logits_adaptive(zf: torch.Tensor, ze: torch.Tensor, omega_max: float) -> torch.Tensor:
    """Apple arXiv:2610.02185 Eq. 4: omega = omega_max * (1 - (p_(1) - p_(2)))."""
    pf = F.softmax(zf.float(), dim=-1)
    top2 = torch.topk(pf, k=2, dim=-1).values
    margin = (top2[..., 0] - top2[..., 1]).unsqueeze(-1)  # [B, T, 1]
    omega = omega_max * (1.0 - margin)
    return zf.float() + omega * (zf.float() - ze.float())


def apply_loopcd_hidden_rms(hf: torch.Tensor, he: torch.Tensor, omega: float) -> torch.Tensor:
    """Jason Titus RMS-matched LoopCD-Hidden."""
    hf_f, he_f = hf.float(), he.float()
    push = hf_f + omega * (hf_f - he_f)
    rms_f = hf_f.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    rms_p = push.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    return (push * (rms_f / rms_p)).to(hf.dtype)


@torch.no_grad()
def eval_model(label: str, path: str) -> dict:
    print(f"\n==================== {label} ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    hf = CounterpointHFForCausalLM.from_pretrained(path).to(device="cuda", dtype=torch.bfloat16).eval()
    cp = hf.vm
    encoded = {k: tok(v, return_tensors="pt")["input_ids"].cuda() for k, v in DOMAIN_TEXTS.items()}

    res = {}
    for K in (6, 8, 10, 12, 16):
        early_ticks = sorted(set([0, 1, 2, 3, max(0, K // 2 - 1), max(0, K - 3)]))
        early_ticks = [t for t in early_ticks if t < K - 1]
        capture = tuple(sorted(set(early_ticks + [K - 1])))

        # Capture once
        dom_states = {}
        for name, ids in encoded.items():
            x, y = ids[:, :-1], ids[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = cp(
                    x,
                    compute_price=0.0,
                    noise_scale=0.0,
                    use_balance_bias=False,
                    active_max_ticks=K,
                    return_tick_states=capture,
                )
            dom_states[name] = (out["tick_states"], y)

        # Stock baseline
        bn, ba = [], []
        for name, (st, y) in dom_states.items():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = cp.embed.project_logits(cp.final_norm(st[K - 1]))
            n, _, a = metrics_from_logits(z, y)
            bn.append(n); ba.append(a)
        base_nll = sum(bn) / len(bn)
        base_ppl = math.exp(base_nll)
        base_acc = sum(ba) / len(ba)

        best = {
            "hidden_prenorm": (999.0, 0.0, ""),
            "hidden_rms": (999.0, 0.0, ""),
            "hidden_postnorm": (999.0, 0.0, ""),
            "logits_fixed": (999.0, 0.0, ""),
            "logits_adaptive": (999.0, 0.0, ""),
            "best_acc_adaptive": (0.0, 999.0, ""),
            "best_acc_hidden": (0.0, 999.0, ""),
        }

        for et in early_ticks:
            for om in (0.15, 0.25, 0.35, 0.5, 0.75, 1.0):
                tag = f"b={et+1},w={om}"
                ns_pre, as_pre = [], []
                ns_rms, as_rms = [], []
                ns_post, as_post = [], []
                ns_lf, as_lf = [], []
                ns_la, as_la = [], []
                for name, (st, y) in dom_states.items():
                    hf_t, he_t = st[K - 1], st[et]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        z_pre = cp.embed.project_logits(cp.final_norm(hf_t + om * (hf_t - he_t)))
                        z_rms = cp.embed.project_logits(cp.final_norm(apply_loopcd_hidden_rms(hf_t, he_t, om)))
                        uf, ue = cp.final_norm(hf_t), cp.final_norm(he_t)
                        z_post = cp.embed.project_logits(uf + om * (uf - ue))
                        zf = cp.embed.project_logits(uf).float()
                        ze = cp.embed.project_logits(ue).float()
                        z_lf = zf + om * (zf - ze)
                        z_la = apply_loopcd_logits_adaptive(zf, ze, om)
                    for z_, nl, al in (
                        (z_pre, ns_pre, as_pre),
                        (z_rms, ns_rms, as_rms),
                        (z_post, ns_post, as_post),
                        (z_lf, ns_lf, as_lf),
                        (z_la, ns_la, as_la),
                    ):
                        n_, _, a_ = metrics_from_logits(z_, y)
                        nl.append(n_); al.append(a_)

                for k_name, nl, al in (
                    ("hidden_prenorm", ns_pre, as_pre),
                    ("hidden_rms", ns_rms, as_rms),
                    ("hidden_postnorm", ns_post, as_post),
                    ("logits_fixed", ns_lf, as_lf),
                    ("logits_adaptive", ns_la, as_la),
                ):
                    mn = sum(nl) / len(nl)
                    ma = sum(al) / len(al)
                    if mn < best[k_name][0]:
                        best[k_name] = (mn, ma, tag)
                ma_la, mn_la = sum(as_la) / len(as_la), sum(ns_la) / len(ns_la)
                if ma_la > best["best_acc_adaptive"][0]:
                    best["best_acc_adaptive"] = (ma_la, mn_la, tag)
                ma_hp, mn_hp = sum(as_post) / len(as_post), sum(ns_post) / len(ns_post)
                if ma_hp > best["best_acc_hidden"][0]:
                    best["best_acc_hidden"] = (ma_hp, mn_hp, tag)

        print(
            f"[K={K:2d}] Stock: NLL={base_nll:.4f} (PPL={base_ppl:.2f}, Acc={base_acc:.4f})\n"
            f"       Hidden-PostNorm: {best['hidden_postnorm'][2]:12s} -> NLL={best['hidden_postnorm'][0]:.4f} (PPL={math.exp(best['hidden_postnorm'][0]):.2f}, Acc={best['hidden_postnorm'][1]:.4f})\n"
            f"       Logits-Adaptive: {best['logits_adaptive'][2]:12s} -> NLL={best['logits_adaptive'][0]:.4f} (PPL={math.exp(best['logits_adaptive'][0]):.2f}, Acc={best['logits_adaptive'][1]:.4f})\n"
            f"       Best Acc (Adap): {best['best_acc_adaptive'][2]:12s} -> Acc={best['best_acc_adaptive'][0]:.4f} (d={best['best_acc_adaptive'][0]-base_acc:+.4f}, PPL={math.exp(best['best_acc_adaptive'][1]):.2f})\n"
            f"       Best Acc (Hid) : {best['best_acc_hidden'][2]:12s} -> Acc={best['best_acc_hidden'][0]:.4f} (d={best['best_acc_hidden'][0]-base_acc:+.4f}, PPL={math.exp(best['best_acc_hidden'][1]):.2f})",
            flush=True,
        )
        res[f"K={K}"] = {
            "stock": {"nll": round(base_nll, 4), "ppl": round(base_ppl, 2), "acc": round(base_acc, 4)},
            **{
                k: {
                    "cfg": v[2],
                    "nll": round(v[0] if "acc" not in k else v[1], 4),
                    "ppl": round(math.exp(v[0] if "acc" not in k else v[1]), 2),
                    "acc": round(v[1] if "acc" not in k else v[0], 4),
                }
                for k, v in best.items()
            },
        }
    return res


def main():
    t0 = time.time()
    out = {
        "hf_base_v6": eval_model("hf_base_v6", "/home/dell/data/counterpoint/hf_models/hf_base_v6"),
        "hf_instruct_v6": eval_model("hf_instruct_v6", "/home/dell/data/counterpoint/hf_models/hf_instruct_v6"),
    }
    Path("/home/dell/Projects/counterpoint/runs/exp_loopcd_exact.json").write_text(json.dumps(out, indent=2))
    print(f"\nDone in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
