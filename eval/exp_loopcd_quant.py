"""Experiment 1: Training-Free LoopCD-Hidden / LoopCD-Logits, Cross-Grid Richardson ODE
Extrapolation, and Extreme Weight Quantization (INT4 / INT3 / INT2) Rescue on Counterpoint-135M-Max.

Runs on local RTX 4000 using hf_base_v6 and hf_instruct_v6.
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from counterpoint.hf_export import CounterpointHFForCausalLM

DOMAIN_TEXTS = {
    "prose": (
        "Throughout the nineteenth century, astronomers gradually mapped the outer solar system by measuring "
        "tiny gravitational perturbations in the orbits of known planets. When Uranus failed to follow the exact "
        "ellipse predicted by Newtonian mechanics, Urbain Le Verrier and John Couch Adams independently computed "
        "the position of an unseen eighth planet. Within days of receiving Le Verrier's coordinates in September "
        "1846, Johann Galle pointed the Berlin Observatory refractor toward Aquarius and discovered Neptune "
        "less than one degree from the predicted location."
    ),
    "code": (
        "def merge_sort(arr: list[int]) -> list[int]:\n"
        "    if len(arr) <= 1:\n"
        "        return arr\n"
        "    mid = len(arr) // 2\n"
        "    left = merge_sort(arr[:mid])\n"
        "    right = merge_sort(arr[mid:])\n"
        "    out = []\n"
        "    i = j = 0\n"
        "    while i < len(left) and j < len(right):\n"
        "        if left[i] <= right[j]:\n"
        "            out.append(left[i]); i += 1\n"
        "        else:\n"
        "            out.append(right[j]); j += 1\n"
        "    out.extend(left[i:])\n"
        "    out.extend(right[j:])\n"
        "    return out\n"
    ),
    "math": (
        "Problem: Find all positive integers n such that n^2 + 3n + 2 is divisible by 6.\n"
        "Solution: Factor the quadratic expression as n^2 + 3n + 2 = (n + 1)(n + 2). "
        "Since n + 1 and n + 2 are two consecutive integers, one of them is always even, so their product is "
        "always divisible by 2. For the product to be divisible by 6, it must also be divisible by 3. "
        "Checking residues modulo 3: if n == 0 (mod 3), (n+1)(n+2) == 1*2 == 2 (mod 3), not divisible. "
        "If n == 1 (mod 3), n+2 == 0 (mod 3). If n == 2 (mod 3), n+1 == 0 (mod 3). "
        "Therefore, every positive integer n not divisible by 3 satisfies the condition."
    ),
    "retrieval": (
        "Record A-101: The secret vault code for Sector North is 73914.\n"
        + ("The weather report for the central valley predicts mild winds and clear skies overnight. " * 10)
        + "\nQuestion: What is the secret vault code for Sector North?\n"
        "Answer: The secret vault code for Sector North is 73914."
    ),
    "chat": (
        "User: Explain in three clear sentences why oceans have tides.\n"
        "Assistant: Ocean tides are caused primarily by the gravitational pull of the Moon and, to a lesser extent, "
        "the Sun on Earth's water. Because gravity weakens with distance, water on the side facing the Moon is pulled "
        "more strongly, creating a high-tide bulge, while inertia creates a second bulge on the opposite side. "
        "As Earth rotates once every 24 hours, coastal regions pass through these bulges and experience two high tides "
        "and two low tides each day."
    ),
}


def fake_quantize_groupwise_symmetric(w: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
    """Groupwise symmetric fake quantization (matches GGUF/EXL/STQ-style low-bit weight quant)."""
    orig_shape = w.shape
    dtype = w.dtype
    wf = w.float().reshape(-1)
    pad = (-wf.numel()) % group_size
    if pad:
        wf = F.pad(wf, (0, pad))
    g = wf.view(-1, group_size)
    qmax = (1 << (bits - 1)) - 1  # 4-bit -> 7, 3-bit -> 3, 2-bit -> 1 (ternary/2-bit!)
    if bits == 2:
        # 2-bit asymmetric/uniform 4 levels {-1.5, -0.5, +0.5, +1.5} * scale (true 2.0 bpw)
        max_abs = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = max_abs / 1.5
        q = torch.round(g / scale - 0.5).clamp(-2.0, 1.0) + 0.5
        dq = q * scale
    else:
        max_abs = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = max_abs / float(qmax)
        q = torch.round(g / scale).clamp(-float(qmax), float(qmax))
        dq = q * scale
    dq = dq.reshape(-1)
    if pad:
        dq = dq[:-pad]
    return dq.view(orig_shape).to(dtype)


def quantize_vm_weights(model: nn.Module, bits: int, group_size: int = 64) -> dict[str, torch.Tensor]:
    """Quantize all VM Linear layers in-place (keeping embeddings & lm_head in BF16/FP16), returning backups."""
    backups: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            if "embed" in name or "lm_head" in name or "factor" in name:
                continue
            backups[name] = mod.weight.data.clone()
            mod.weight.data.copy_(fake_quantize_groupwise_symmetric(mod.weight.data, bits, group_size))
    return backups


def restore_weights(model: nn.Module, backups: dict[str, torch.Tensor]) -> None:
    modules = dict(model.named_modules())
    for name, orig in backups.items():
        modules[name].weight.data.copy_(orig)


def metrics_from_logits(logits: torch.Tensor, y: torch.Tensor) -> tuple[float, float, float]:
    """Return (nll, ppl, top1_acc)."""
    lf = logits.float()
    nll = float(F.cross_entropy(lf.reshape(-1, lf.shape[-1]), y.reshape(-1)).item())
    acc = float((lf.argmax(dim=-1) == y).float().mean().item())
    return nll, math.exp(min(nll, 20.0)), acc


@torch.no_grad()
def run_loopcd_sweep(cp_model, encoded_domains: dict[str, torch.Tensor], K: int = 16) -> dict:
    early_ticks = sorted(set([max(0, K // 4 - 1), max(0, K // 2 - 1), max(0, (3 * K) // 4 - 1), max(0, K - 3)]))
    all_ticks = tuple(sorted(set(early_ticks + [K - 1])))
    omegas = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]

    # Collect tick states once per domain
    domain_states: dict[str, tuple[dict[int, torch.Tensor], torch.Tensor]] = {}
    for name, ids in encoded_domains.items():
        x, y = ids[:, :-1], ids[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = cp_model(
                x,
                compute_price=0.0,
                noise_scale=0.0,
                use_balance_bias=False,
                active_max_ticks=K,
                return_tick_states=all_ticks,
            )
        domain_states[name] = (out["tick_states"], y)

    results = {"K": K, "baseline": {}, "hidden_prenorm": {}, "hidden_postnorm": {}, "logits": {}, "logits_apc": {}}

    # Baseline (omega=0.0)
    base_nlls, base_accs = [], []
    for name, (states, y) in domain_states.items():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = cp_model.embed.project_logits(cp_model.final_norm(states[K - 1]))
        nll, ppl, acc = metrics_from_logits(z, y)
        results["baseline"][name] = {"nll": round(nll, 4), "ppl": round(ppl, 2), "acc": round(acc, 4)}
        base_nlls.append(nll); base_accs.append(acc)
    results["baseline"]["_mean"] = {
        "nll": round(sum(base_nlls) / len(base_nlls), 4),
        "ppl": round(math.exp(sum(base_nlls) / len(base_nlls)), 2),
        "acc": round(sum(base_accs) / len(base_accs), 4),
    }

    for et in early_ticks:
        for om in omegas[1:]:
            key = f"t{et+1}_w{om}"
            # 1. Hidden pre-norm
            nlls_pre, accs_pre = [], []
            # 2. Hidden post-norm
            nlls_post, accs_post = [], []
            # 3. Logits (raw & APC alpha=0.1)
            nlls_log, accs_log, accs_apc = [], [], []
            for name, (states, y) in domain_states.items():
                hf = states[K - 1]
                he = states[et]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    # Pre-norm hidden extrapolation
                    h_pre = hf + om * (hf - he)
                    z_pre = cp_model.embed.project_logits(cp_model.final_norm(h_pre))
                    # Post-norm hidden extrapolation
                    uf = cp_model.final_norm(hf)
                    ue = cp_model.final_norm(he)
                    u_post = uf + om * (uf - ue)
                    z_post = cp_model.embed.project_logits(u_post)
                    # Logits extrapolation
                    zf = cp_model.embed.project_logits(uf).float()
                    ze = cp_model.embed.project_logits(ue).float()
                    z_log = zf + om * (zf - ze)
                    # APC (alpha=0.1) masked logits for argmax/sampling
                    pf = F.softmax(zf, dim=-1)
                    mask = pf >= (0.1 * pf.amax(dim=-1, keepdim=True))
                    z_apc = z_log.masked_fill(~mask, -1e9)

                n1, _, a1 = metrics_from_logits(z_pre, y)
                n2, _, a2 = metrics_from_logits(z_post, y)
                n3, _, a3 = metrics_from_logits(z_log, y)
                _, _, a4 = metrics_from_logits(z_apc, y)
                nlls_pre.append(n1); accs_pre.append(a1)
                nlls_post.append(n2); accs_post.append(a2)
                nlls_log.append(n3); accs_log.append(a3); accs_apc.append(a4)

            def pack(ns, acs):
                mn = sum(ns) / len(ns)
                return {"nll": round(mn, 4), "ppl": round(math.exp(min(mn, 20.0)), 2), "acc": round(sum(acs) / len(acs), 4)}

            results["hidden_prenorm"][key] = pack(nlls_pre, accs_pre)
            results["hidden_postnorm"][key] = pack(nlls_post, accs_post)
            results["logits"][key] = pack(nlls_log, accs_log)
            results["logits_apc"][key] = {"acc": round(sum(accs_apc) / len(accs_apc), 4)}

    return results


@torch.no_grad()
def run_richardson_ode(cp_model, encoded_domains: dict[str, torch.Tensor], k_coarse: int = 8, k_fine: int = 16) -> dict:
    """Cross-grid Richardson extrapolation: h_rich = h(k_fine) + w * (h(k_fine) - h(k_coarse))."""
    pairs = {}
    for name, ids in encoded_domains.items():
        x, y = ids[:, :-1], ids[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            oc = cp_model(x, compute_price=0.0, noise_scale=0.0, use_balance_bias=False, active_max_ticks=k_coarse, return_tick_states=(k_coarse - 1,))
            of = cp_model(x, compute_price=0.0, noise_scale=0.0, use_balance_bias=False, active_max_ticks=k_fine, return_tick_states=(k_fine - 1,))
        pairs[name] = (oc["tick_states"][k_coarse - 1], of["tick_states"][k_fine - 1], y)

    out = {}
    for om in [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]:
        nlls, accs = [], []
        for name, (hc, hf, y) in pairs.items():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_r = hf + om * (hf - hc)
                z = cp_model.embed.project_logits(cp_model.final_norm(h_r))
            n, _, a = metrics_from_logits(z, y)
            nlls.append(n); accs.append(a)
        mn = sum(nlls) / len(nlls)
        out[f"w{om}"] = {"nll": round(mn, 4), "ppl": round(math.exp(min(mn, 20.0)), 2), "acc": round(sum(accs) / len(accs), 4)}
    return out


@torch.no_grad()
def greedy_generate_loopcd(
    cp_model,
    tok,
    prompt: str,
    *,
    K: int = 16,
    max_new: int = 48,
    omega: float = 0.0,
    early_tick: int | None = None,
    mode: str = "hidden_prenorm",
) -> str:
    ids = tok(prompt, return_tensors="pt")["input_ids"].cuda()
    et = (K // 2 - 1) if early_tick is None else early_tick
    generated = ids.clone()
    for _ in range(max_new):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = cp_model(
                generated,
                compute_price=0.0,
                noise_scale=0.0,
                use_balance_bias=False,
                active_max_ticks=K,
                return_tick_states=(et, K - 1) if omega != 0.0 else None,
            )
            if omega == 0.0:
                z = out["logits"][:, -1, :].float()
            else:
                hf = out["tick_states"][K - 1][:, -1:, :]
                he = out["tick_states"][et][:, -1:, :]
                if mode == "hidden_prenorm":
                    z = cp_model.embed.project_logits(cp_model.final_norm(hf + omega * (hf - he)))[:, 0, :].float()
                elif mode == "hidden_postnorm":
                    uf = cp_model.final_norm(hf)
                    ue = cp_model.final_norm(he)
                    z = cp_model.embed.project_logits(uf + omega * (uf - ue))[:, 0, :].float()
                else:
                    zf = cp_model.embed.project_logits(cp_model.final_norm(hf))[:, 0, :].float()
                    ze = cp_model.embed.project_logits(cp_model.final_norm(he))[:, 0, :].float()
                    pf = F.softmax(zf, dim=-1)
                    mask = pf >= (0.1 * pf.amax(dim=-1, keepdim=True))
                    z = (zf + omega * (zf - ze)).masked_fill(~mask, -1e9)
        nxt = z.argmax(dim=-1, keepdim=True)
        generated = torch.cat([generated, nxt], dim=1)
        if tok.eos_token_id is not None and int(nxt.item()) == tok.eos_token_id:
            break
    return tok.decode(generated[0, ids.shape[1]:], skip_special_tokens=True)


def main():
    t0 = time.time()
    all_results = {}
    for label, path in [
        ("hf_base_v6", "/home/dell/data/counterpoint/hf_models/hf_base_v6"),
        ("hf_instruct_v6", "/home/dell/data/counterpoint/hf_models/hf_instruct_v6"),
    ]:
        print(f"\n==================== {label} ====================", flush=True)
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        hf_model = CounterpointHFForCausalLM.from_pretrained(path).to(device="cuda", dtype=torch.bfloat16).eval()
        cp = hf_model.vm

        encoded = {k: tok(v, return_tensors="pt")["input_ids"].cuda() for k, v in DOMAIN_TEXTS.items()}

        # 1A. BF16 LoopCD sweep at K=16
        sw16 = run_loopcd_sweep(cp, encoded, K=16)
        base_m = sw16["baseline"]["_mean"]
        print(f"[BF16 K=16] Baseline mean NLL={base_m['nll']} PPL={base_m['ppl']} Acc={base_m['acc']}", flush=True)
        for mode_name in ("hidden_prenorm", "hidden_postnorm", "logits"):
            best_k, best_v = min(sw16[mode_name].items(), key=lambda kv: kv[1]["nll"])
            best_acc_k, best_acc_v = max(sw16[mode_name].items(), key=lambda kv: kv[1]["acc"])
            print(f"  {mode_name:16s} | best NLL: {best_k} -> NLL={best_v['nll']} (d={best_v['nll']-base_m['nll']:+.4f}) PPL={best_v['ppl']} | best Acc: {best_acc_k} -> {best_acc_v['acc']} (d={best_acc_v['acc']-base_m['acc']:+.4f})", flush=True)
        best_apc_k, best_apc_v = max(sw16["logits_apc"].items(), key=lambda kv: kv[1]["acc"])
        print(f"  {'logits_apc':16s} | best Acc: {best_apc_k} -> {best_apc_v['acc']} (d={best_apc_v['acc']-base_m['acc']:+.4f})", flush=True)

        # 1C. Cross-grid Richardson ODE extrapolation (K=8 -> K=16)
        rich = run_richardson_ode(cp, encoded, k_coarse=8, k_fine=16)
        print(f"[Richardson ODE K=8->16] {rich}", flush=True)

        # 1B. Extreme Weight Quantization Rescue (INT4, INT3, INT2)
        quant_res = {}
        for bits in (4, 3, 2):
            backups = quantize_vm_weights(cp, bits=bits, group_size=64)
            q_entry = {}
            for K_q in (16, 20, 24, 32):
                sw = run_loopcd_sweep(cp, encoded, K=K_q)
                bm = sw["baseline"]["_mean"]
                best_pre_k, best_pre_v = min(sw["hidden_prenorm"].items(), key=lambda kv: kv[1]["nll"])
                best_post_k, best_post_v = min(sw["hidden_postnorm"].items(), key=lambda kv: kv[1]["nll"])
                best_log_k, best_log_v = min(sw["logits"].items(), key=lambda kv: kv[1]["nll"])
                best_apc_k, best_apc_v = max(sw["logits_apc"].items(), key=lambda kv: kv[1]["acc"])
                q_entry[f"K={K_q}"] = {
                    "base": bm,
                    "best_prenorm": {"cfg": best_pre_k, **best_pre_v},
                    "best_postnorm": {"cfg": best_post_k, **best_post_v},
                    "best_logits": {"cfg": best_log_k, **best_log_v},
                    "best_apc_acc": {"cfg": best_apc_k, **best_apc_v},
                }
                print(
                    f"  [INT{bits} K={K_q:2d}] stock NLL={bm['nll']:.4f} (PPL={bm['ppl']:.2f}, acc={bm['acc']:.4f}) | "
                    f"pre={best_pre_k}->{best_pre_v['nll']:.4f} ({best_pre_v['ppl']:.2f}) | "
                    f"post={best_post_k}->{best_post_v['nll']:.4f} ({best_post_v['ppl']:.2f}) | "
                    f"apc_acc={best_apc_k}->{best_apc_v['acc']:.4f}",
                    flush=True,
                )

            # Live sample generations for INT3 and INT2 on hf_instruct_v6
            if label == "hf_instruct_v6" and bits in (3, 2):
                prompt = "def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is prime.\"\"\"\n"
                g_stock = greedy_generate_loopcd(cp, tok, prompt, K=16, omega=0.0)
                g_cd = greedy_generate_loopcd(cp, tok, prompt, K=24, omega=0.3, early_tick=11, mode="hidden_prenorm")
                g_apc = greedy_generate_loopcd(cp, tok, prompt, K=24, omega=0.3, early_tick=11, mode="logits")
                q_entry["gen_stock_k16"] = g_stock
                q_entry["gen_loopcd_k24_w03"] = g_cd
                q_entry["gen_logits_apc_k24_w03"] = g_apc
                print(f"    INT{bits} GEN stock(K=16): {g_stock!r}", flush=True)
                print(f"    INT{bits} GEN LoopCD-Hidden(K=24,w=0.3): {g_cd!r}", flush=True)
                print(f"    INT{bits} GEN LoopCD-Logits-APC(K=24,w=0.3): {g_apc!r}", flush=True)

            restore_weights(cp, backups)
            quant_res[f"int{bits}"] = q_entry

        all_results[label] = {
            "bf16_k16": sw16,
            "richardson_8_16": rich,
            "quant_rescue": quant_res,
        }

    out_path = Path("/home/dell/Projects/counterpoint/runs/exp_loopcd_quant.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved results to {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
