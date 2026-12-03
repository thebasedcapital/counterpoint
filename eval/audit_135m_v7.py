"""Comprehensive Head-to-Head Audit: Counterpoint-135M-Max v6 (105M) vs v7 (~500M + 50.5M SFT).

Evaluates on local RTX 4000:
  1. Depth scaling K=6..32 (up to 2x OOD) + Training-Free LoopCD-Hidden & LoopCD-Logits-Adaptive
  2. 5-domain breakdown (prose, Python code, math proof, passkey retrieval, chat)
  3. Routing causality & operator ablations (shuffled_tokens, ablate L/G/R)
  4. Elastic compute_price Pareto curve & difficulty-to-ops correlation
  5. Live generations side-by-side (v6 vs v7 vs v7+LoopCD)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from counterpoint.fast_decode import StaticDecodeRunner
from counterpoint.hf_export import CounterpointHFForCausalLM
from eval.exp_loopcd_quant import DOMAIN_TEXTS, metrics_from_logits

PROMPTS = [
    ("code_prime", 'Write a Python function to check if an integer n is prime:\n```python\ndef is_prime(n: int) -> bool:\n'),
    ("science_tides", "User: Explain clearly in 3 sentences why Earth's oceans have tides.\nAssistant:"),
    ("math_quad", "User: Solve 3x + 7 = 22 step by step.\nAssistant:"),
    ("history_neptune", "User: Who discovered the planet Neptune and how?\nAssistant:"),
]


@torch.no_grad()
def eval_model_full(label: str, path: str) -> dict:
    print(f"\n==================== {label} ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    hf = CounterpointHFForCausalLM.from_pretrained(path).to(device="cuda", dtype=torch.bfloat16).eval()
    cp = hf.vm
    encoded = {k: tok(v, return_tensors="pt")["input_ids"].cuda() for k, v in DOMAIN_TEXTS.items()}

    # 1. Depth scaling K = 6, 8, 12, 16, 20, 32 + LoopCD (hidden_postnorm w=0.35 & logits_adaptive w=0.5)
    depth_res = {}
    for K in (6, 8, 12, 16, 20, 32):
        for tag, mode, om in [
            ("stock", "hidden_postnorm", 0.0),
            ("lcd_hid35", "hidden_postnorm", 0.35),
            ("lcd_adap50", "logits_adaptive", 0.50),
        ]:
            if K in (6, 20, 32) and om != 0.0:
                continue
            nlls, accs, dom_ppls = [], [], {}
            for name, ids in encoded.items():
                x, y = ids[:, :-1], ids[:, 1:]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = cp(
                        x, compute_price=0.0, noise_scale=0.0, use_balance_bias=False,
                        active_max_ticks=K, loopcd_omega=om, loopcd_mode=mode,
                    )
                n, ppl, a = metrics_from_logits(out["logits"], y)
                nlls.append(n); accs.append(a); dom_ppls[name] = round(ppl, 2)
            mn = sum(nlls) / len(nlls)
            ma = sum(accs) / len(accs)
            rec = {"nll": round(mn, 4), "ppl": round(math.exp(mn), 2), "acc_pct": round(ma * 100, 2), "domains": dom_ppls}
            depth_res[f"K={K}_{tag}"] = rec
            print(
                f"  [K={K:2d} {tag:10s}] mean NLL={rec['nll']:.4f} PPL={rec['ppl']:5.2f} Acc={rec['acc_pct']:5.2f}% | {dom_ppls}",
                flush=True,
            )

    # 2. Routing Causality & Operator Ablations at K=16
    causality = {}
    all_nll_base, all_ops = [], []
    per_op_deltas = {"shuffled_tokens": [], "ablate_L": [], "ablate_G": [], "ablate_R": []}
    for name, ids in encoded.items():
        x, y = ids[:, :-1], ids[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            base_out = cp(x, compute_price=0.0, noise_scale=0.0, use_balance_bias=False, active_max_ticks=16, return_trace=True)
        b_nll, _, _ = metrics_from_logits(base_out["logits"], y)
        pr = torch.stack(base_out["trace"]["programs"], dim=0)  # [16, 1, T]
        al = torch.stack(base_out["trace"]["alive_masks"], dim=0)
        ops = al.float().sum(dim=0)
        per_tok_nll = F.cross_entropy(base_out["logits"].float().reshape(-1, base_out["logits"].shape[-1]), y.reshape(-1), reduction="none").view_as(y)
        all_nll_base.append(per_tok_nll.reshape(-1))
        all_ops.append(ops.reshape(-1))

        # Shuffled tokens (same program counts, wrong tokens!)
        perm = torch.randperm(pr.shape[2], device=pr.device)
        pr_shuf = pr[:, :, perm]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_shuf = cp(x, compute_price=0.0, noise_scale=0.0, use_balance_bias=False, active_max_ticks=16, force_program=pr_shuf)
        s_nll, _, _ = metrics_from_logits(o_shuf["logits"], y)
        per_op_deltas["shuffled_tokens"].append(s_nll - b_nll)

        # Operator ablations (replace op X with COMMIT/no-op in forced program)
        for op_i, op_name in [(0, "ablate_L"), (1, "ablate_G"), (2, "ablate_R")]:
            pr_ab = pr.clone()
            pr_ab[pr_ab == op_i] = 3  # turn selected op into no-op/commit? Wait: use non-halting check or replace with other?
            # Use local_active_ticks=set() for L, global_active_ticks=set() for G, or mask!
            if op_i == 0:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o_ab = cp(x, compute_price=0.0, noise_scale=0.0, use_balance_bias=False, active_max_ticks=16, force_program=pr, local_active_ticks=set())
            elif op_i == 1:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o_ab = cp(x, compute_price=0.0, noise_scale=0.0, use_balance_bias=False, active_max_ticks=16, force_program=pr, global_active_ticks=set())
            else:
                # Replace REFINE with LOCAL/GLOBAL? Better: keep pr_ab where REFINE -> COMMIT on last ticks? No, check passkey/code with force_program replacing R -> 3
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o_ab = cp(x, compute_price=0.0, noise_scale=0.0, use_balance_bias=False, active_max_ticks=16, force_program=pr_ab)
            a_nll, _, _ = metrics_from_logits(o_ab["logits"], y)
            per_op_deltas[op_name].append(a_nll - b_nll)

    for k, vs in per_op_deltas.items():
        causality[k] = round(sum(vs) / len(vs), 4)
    print(f"  [Causality +nats vs learned] {causality}", flush=True)

    # 3. Elastic compute_price Pareto curve
    pareto = {}
    for price in (0.0, 0.006, 0.025, 0.06, 0.10):
        nlls, ops_l = [], []
        for name, ids in encoded.items():
            x, y = ids[:, :-1], ids[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = cp(x, compute_price=price, noise_scale=0.0, use_balance_bias=False, active_max_ticks=16, return_trace=True)
            n, _, _ = metrics_from_logits(out["logits"], y)
            al = torch.stack(out["trace"]["alive_masks"], dim=0)
            nlls.append(n); ops_l.append(float(al.float().sum(dim=0).mean().item()))
        mn = sum(nlls) / len(nlls)
        mo = sum(ops_l) / len(ops_l)
        pareto[str(price)] = {"mean_ops": round(mo, 2), "ppl": round(math.exp(mn), 2)}
    print(f"  [Elastic Dial K=16] {pareto}", flush=True)

    # 4. Live Generations (CUDA-Graph K=16 stock & K=16 + LoopCD=0.35!)
    gens = {}
    if "instruct" in label:
        runner_stock = StaticDecodeRunner(cp, batch_size=1, max_seq_len=512, dtype=torch.bfloat16, active_max_ticks=16, compute_price=0.0, loopcd_omega=0.0)
        runner_lcd = StaticDecodeRunner(cp, batch_size=1, max_seq_len=512, dtype=torch.bfloat16, active_max_ticks=16, compute_price=0.0, loopcd_omega=0.35)
        print(f"\n  --- Live Generations ({label}) ---", flush=True)
        for pname, prompt in PROMPTS:
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            out_s = runner_stock.generate(ids, max_new_tokens=96, temperature=0.0)
            out_l = runner_lcd.generate(ids, max_new_tokens=96, temperature=0.0)
            txt_s = tok.decode(out_s[0, ids.shape[1]:], skip_special_tokens=True)
            txt_l = tok.decode(out_l[0, ids.shape[1]:], skip_special_tokens=True)
            gens[pname] = {"stock": txt_s, "loopcd_035": txt_l}
            print(f"  [{pname} | stock]: {txt_s[:220]!r}", flush=True)
            print(f"  [{pname} | LoopCD]: {txt_l[:220]!r}", flush=True)
        del runner_stock, runner_lcd

    del hf, cp
    torch.cuda.empty_cache()
    return {"depth_and_loopcd": depth_res, "causality": causality, "elastic_dial": pareto, "generations": gens}


def main():
    t0 = time.time()
    out = {}
    for label, path in [
        ("hf_base_v6", "/home/dell/data/counterpoint/hf_models/hf_base_v6"),
        ("hf_base_v7", "/home/dell/data/counterpoint/hf_models/hf_base_v7"),
        ("hf_instruct_v6", "/home/dell/data/counterpoint/hf_models/hf_instruct_v6"),
        ("hf_instruct_v7", "/home/dell/data/counterpoint/hf_models/hf_instruct_v7"),
    ]:
        out[label] = eval_model_full(label, path)
    Path("/home/dell/Projects/counterpoint/runs/audit_v6_vs_v7.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved full v6 vs v7 audit to runs/audit_v6_vs_v7.json in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
