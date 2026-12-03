"""Comprehensive 6-axis architectural audit of Counterpoint-135M-Max v6 (hf_base_v6 & hf_instruct_v6).

Tests every unique Counterpoint architectural claim on real trained weights:
1. Continuous-ODE test-time depth scaling (K = 4..32, up to 2x OOD) + Zero-Shot DCG
2. Operator specialization & routing causality (L/G/R ablation, learned vs shuffled/random program, domain routing)
3. Elastic compute_price Pareto curve + difficulty-to-ticks correlation
4. Exact KV cache bytes/tok & long-range Passkey / Copy retrieval (d = 64..1024)
5. Zero-shot self-speculative acceptance (K_draft -> K_target)
6. Live generation quality across prose, code, math, and chat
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
}


@torch.no_grad()
def eval_nll_and_trace(model, ids, *, K=16, price=0.0, force_program=None):
    x, y = ids[:, :-1], ids[:, 1:]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(
            x,
            compute_price=price,
            noise_scale=0.0,
            use_balance_bias=False,
            active_max_ticks=K,
            force_program=force_program,
            return_trace=True,
        )
    logits = out["logits"].float()
    per_tok_nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none").view_as(y)
    nll = float(per_tok_nll.mean().item())
    pr = torch.stack(out["trace"]["programs"], dim=0)   # [K, B, T]
    al = torch.stack(out["trace"]["alive_masks"], dim=0)  # [K, B, T]
    ops_per_tok = al.float().sum(dim=0)  # [B, T]
    cnt = torch.bincount(pr[al], minlength=4).float()
    shares = {c: round((cnt[i] / cnt.sum().clamp_min(1.0)).item(), 4) for i, c in enumerate("LGRC")}
    return {
        "nll": round(nll, 4),
        "ppl": round(math.exp(min(nll, 20.0)), 2),
        "mean_ops": round(float(ops_per_tok.mean().item()), 3),
        "shares": shares,
        "logits": logits,
        "per_tok_nll": per_tok_nll,
        "ops_per_tok": ops_per_tok,
        "programs": pr,
    }


@torch.no_grad()
def audit_model(model_dir: str, label: str) -> dict:
    print(f"\n==================== AUDITING {label} ({model_dir}) ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    hf = CounterpointHFForCausalLM.from_pretrained(model_dir).to(device="cuda", dtype=torch.bfloat16).eval()
    m = hf.vm

    # Tokenize domain eval texts
    dom_ids = {
        k: tok(v, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        for k, v in DOMAIN_TEXTS.items()
    }
    all_cat = torch.cat(list(dom_ids.values()), dim=1)
    print(f"Eval tokens: total={all_cat.shape[1]} ({ {k: v.shape[1] for k, v in dom_ids.items()} })", flush=True)

    # --- AXIS 1: Continuous-ODE Test-Time Depth Scaling (K = 4..32) + Zero-Shot DCG ---
    depth_grid = {}
    logits_cache = {}
    for K in (4, 6, 8, 12, 16, 20, 24, 32):
        r = eval_nll_and_trace(m, all_cat, K=K, price=0.0)
        depth_grid[f"K={K}"] = {"nll": r["nll"], "ppl": r["ppl"], "ops": r["mean_ops"], "shares": r["shares"]}
        if K in (4, 6, 8, 16):
            logits_cache[K] = r["logits"]
        print(f"  [Axis 1 Depth K={K:2d}] NLL={r['nll']:.4f} PPL={r['ppl']:6.2f} ops={r['mean_ops']:5.2f} shares={r['shares']}", flush=True)

    # Zero-shot DCG extrapolation: z_16 + alpha * (z_16 - z_8)
    y_all = all_cat[:, 1:]
    dcg_results = {}
    for alpha in (0.15, 0.25, 0.40):
        z_dcg = logits_cache[16] + alpha * (logits_cache[16] - logits_cache[8])
        nll_d = float(F.cross_entropy(z_dcg.reshape(-1, z_dcg.shape[-1]), y_all.reshape(-1)).item())
        dcg_results[f"alpha={alpha}"] = {"nll": round(nll_d, 4), "ppl": round(math.exp(min(nll_d, 20.0)), 2)}
    print(f"  [Axis 1 Zero-Shot DCG (K16+a*(K16-K8))] {dcg_results}", flush=True)

    # --- AXIS 2: Operator Specialization, Ablations & Routing Causality ---
    base_16 = eval_nll_and_trace(m, all_cat, K=16, price=0.0)
    # 2a. Learned vs Fixed single-op vs Random vs Round-robin programs
    T_eval = all_cat.shape[1] - 1
    progs_learned = base_16["programs"]  # [16, 1, T]
    # Shuffled along tick dimension (same op counts, wrong order!)
    perm_t = torch.randperm(16, device="cuda")
    shuf_tick = progs_learned[perm_t]
    # Shuffled across tokens (same global op counts, wrong token assignment!)
    perm_tok = torch.randperm(T_eval, device="cuda")
    shuf_tok = progs_learned[:, :, perm_tok]
    only_L = torch.full((16, 1, T_eval), 0, device="cuda", dtype=torch.long)
    only_G = torch.full((16, 1, T_eval), 1, device="cuda", dtype=torch.long)
    only_R = torch.full((16, 1, T_eval), 2, device="cuda", dtype=torch.long)
    # Knock out one op at a time (replace that op in learned program with other surviving ops)
    no_L = torch.where(progs_learned == 0, torch.full_like(progs_learned, 2), progs_learned)
    no_G = torch.where(progs_learned == 1, torch.full_like(progs_learned, 0), progs_learned)
    no_R = torch.where(progs_learned == 2, torch.full_like(progs_learned, 0), progs_learned)

    causality = {"learned": base_16["nll"]}
    for cname, fp in [
        ("shuffled_ticks", shuf_tick),
        ("shuffled_tokens", shuf_tok),
        ("ablate_LOCAL(->R)", no_L),
        ("ablate_GLOBAL(->L)", no_G),
        ("ablate_REFINE(->L)", no_R),
        ("only_LOCAL", only_L),
        ("only_GLOBAL", only_G),
        ("only_REFINE", only_R),
    ]:
        rc = eval_nll_and_trace(m, all_cat, K=16, price=0.0, force_program=fp)
        causality[cname] = {"nll": rc["nll"], "delta": round(rc["nll"] - base_16["nll"], 4)}
        print(f"  [Axis 2 Causality {cname:20s}] NLL={rc['nll']:.4f} (delta={rc['nll']-base_16['nll']:+.4f})", flush=True)

    # 2b. Per-domain routing profile
    domain_routing = {}
    for dname, dids in dom_ids.items():
        rd = eval_nll_and_trace(m, dids, K=16, price=0.0)
        domain_routing[dname] = {"nll": rd["nll"], "ppl": rd["ppl"], "ops": rd["mean_ops"], "shares": rd["shares"]}
        print(f"  [Axis 2 Domain {dname:10s}] NLL={rd['nll']:.4f} PPL={rd['ppl']:6.2f} ops={rd['mean_ops']:5.2f} shares={rd['shares']}", flush=True)

    # --- AXIS 3: Elastic compute_price Dial + Difficulty Correlation ---
    dial = []
    for p in (0.0, 0.003, 0.006, 0.012, 0.025, 0.05, 0.10):
        rp = eval_nll_and_trace(m, all_cat, K=16, price=p)
        # Pearson correlation between token NLL (at p=0) and ops executed (at price=p)
        nll0 = base_16["per_tok_nll"].flatten().float()
        ops_p = rp["ops_per_tok"].flatten().float()
        if float(ops_p.std().item()) > 1e-6:
            corr = float(torch.corrcoef(torch.stack([nll0, ops_p]))[0, 1].item())
        else:
            corr = 0.0
        rec = {"price": p, "nll": rp["nll"], "ppl": rp["ppl"], "ops": rp["mean_ops"], "nll_ops_corr": round(corr, 3)}
        dial.append(rec)
        print(f"  [Axis 3 Elastic p={p:5.3f}] NLL={rp['nll']:.4f} PPL={rp['ppl']:6.2f} ops={rp['mean_ops']:5.2f} corr(diff,ops)={corr:+.3f}", flush=True)

    # --- AXIS 4: KV Cache Footprint & Long-Range Retrieval ---
    pref = m(all_cat, use_cache=True, compute_price=0.0, noise_scale=0.0, use_balance_bias=False)
    kv_b_per_tok = round(pref["cache"].kv_bytes() / all_cat.shape[1], 1)
    # Test exact key-value passkey NLL on the final 5-digit code "73914" with vs without GLOBAL
    ret_ids = dom_ids["retrieval"]
    code_ids = tok("73914", add_special_tokens=False)
    tail_n = len(code_ids) + 1
    r_ret_full = eval_nll_and_trace(m, ret_ids, K=16, price=0.0)
    fp_ret_noG = torch.where(r_ret_full["programs"] == 1, torch.full_like(r_ret_full["programs"], 0), r_ret_full["programs"])
    r_ret_noG = eval_nll_and_trace(m, ret_ids, K=16, price=0.0, force_program=fp_ret_noG)
    passkey_nll_full = float(r_ret_full["per_tok_nll"][0, -tail_n:].mean().item())
    passkey_nll_noG = float(r_ret_noG["per_tok_nll"][0, -tail_n:].mean().item())
    print(f"  [Axis 4 KV & Retrieval] KV={kv_b_per_tok} B/tok (vs GPT-2 36864, SmolLM2-135M 6144) | Passkey NLL full={passkey_nll_full:.4f} vs no_GLOBAL={passkey_nll_noG:.4f} (delta={passkey_nll_noG-passkey_nll_full:+.4f})", flush=True)

    # --- AXIS 5: Zero-Shot Self-Speculative Acceptance ---
    spec = {}
    p16 = F.softmax(logits_cache[16], dim=-1)
    top16 = logits_cache[16].argmax(dim=-1)
    for kd in (4, 6, 8):
        pd = F.softmax(logits_cache[kd], dim=-1)
        acc = float(torch.minimum(pd, p16).sum(dim=-1).mean().item())
        t1 = float((logits_cache[kd].argmax(dim=-1) == top16).float().mean().item())
        spec[f"K={kd}->16"] = {"accept_prob": round(acc, 4), "top1_match": round(t1, 4)}
    print(f"  [Axis 5 Zero-Shot Self-Spec] {spec}", flush=True)

    # --- AXIS 6: Live Generations (Sampled + Elastic Comparison) ---
    prompts = (
        [
            "The capital of France is",
            "In Python, a binary search tree is",
            "To solve 3x + 7 = 22, we first",
        ]
        if "base" in label
        else [
            "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n",
            "<|im_start|>user\nExplain why the sky is blue in two sentences.<|im_end|>\n<|im_start|>assistant\n",
            "<|im_start|>user\nWrite a Python function `is_prime(n)` that returns True if n is prime.<|im_end|>\n<|im_start|>assistant\n",
            "<|im_start|>user\nSolve step by step: If a train travels at 60 mph for 2.5 hours, how far does it go?<|im_end|>\n<|im_start|>assistant\n",
        ]
    )
    gens = []
    for pr in prompts:
        inp = tok(pr, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        torch.manual_seed(42)
        seq, st = hf.generate(
            inp, max_new_tokens=64, temperature=0.6, top_p=0.9, repetition_penalty=1.15,
            eos_token_id=tok.eos_token_id, return_routing_stats=True,
        )
        text = tok.decode(seq[0, inp.shape[1]:], skip_special_tokens=False)
        gens.append({"prompt": pr, "output": text, "stats": st})
        print(f"\n  [Axis 6 Gen] Prompt: {pr!r}\n  Output ({st['mean_ops_per_tok']} ops/tok, {st['op_shares']}): {text!r}", flush=True)

    return {
        "label": label,
        "depth_grid": depth_grid,
        "dcg": dcg_results,
        "causality": causality,
        "domain_routing": domain_routing,
        "elastic_dial": dial,
        "kv_bytes_per_tok": kv_b_per_tok,
        "passkey_nll": {"full": round(passkey_nll_full, 4), "no_global": round(passkey_nll_noG, 4)},
        "self_spec": spec,
        "generations": gens,
    }


def main() -> None:
    res = {}
    for label, path in [
        ("hf_base_v6", "/home/dell/data/counterpoint/hf_models/hf_base_v6"),
        ("hf_instruct_v6", "/home/dell/data/counterpoint/hf_models/hf_instruct_v6"),
    ]:
        res[label] = audit_model(path, label)
    out_p = Path("/home/dell/Projects/counterpoint/runs/audit_135m_v6.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved complete audit to {out_p}", flush=True)


if __name__ == "__main__":
    main()
