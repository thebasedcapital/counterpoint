"""Experiment 3: Zero-Shot, Zero-Rollback ODE Self-Speculative Decoding (with LoopCD-Boosted Drafting!).

Zero training, zero extra parameters, zero cache cloning, zero redundant verify recompute:
- Drafter: Counterpoint itself at shallow ODE depth `K_draft in {4, 6, 8}` (optionally boosted
  by training-free LoopCD-Hidden so shallow drafts match K=16 even more closely!).
  Draft cache rollback is O(1) pointer swap using zero-copy step snapshots!
- Verifier: Counterpoint at `K_target in {16, 12}` (with optional LoopCD-Hidden) verifying all
  `W+1` tokens in ONE parallel pass with Triton GDN trajectory rollback (`record_local_traj=True`)
  and O(1) persistent KV bank length commit!
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from counterpoint.hf_export import CounterpointHFForCausalLM
from counterpoint.model import CounterpointCache, CounterpointLM
from eval.exp_floodgates_v2 import EVAL_PROMPTS, bench_plain


@torch.no_grad()
def generate_zero_shot_ode_spec(
    model: CounterpointLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 64,
    *,
    k_draft: int = 6,
    k_target: int = 16,
    window: int = 4,
    draft_loopcd_omega: float = 0.35,
    target_loopcd_omega: float = 0.0,
    compute_price: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """Zero-shot, zero-rollback ODE self-speculative greedy decoding (100% lossless vs target)."""
    model.eval()
    conv_k = model.cfg.operators.local_conv_kernel
    t0 = time.perf_counter()

    # 1. Prefill both target cache (K_target) and lightweight draft cache (K_draft) on prompt[:-1]
    t_pref = model(
        prompt_ids[:, :-1],
        use_cache=True,
        compute_price=compute_price,
        noise_scale=0.0,
        use_balance_bias=False,
        active_max_ticks=k_target,
        loopcd_omega=target_loopcd_omega,
    )
    target_cache: CounterpointCache = t_pref["cache"]

    d_pref = model(
        prompt_ids[:, :-1],
        use_cache=True,
        compute_price=compute_price,
        noise_scale=0.0,
        use_balance_bias=False,
        active_max_ticks=k_draft,
        loopcd_omega=draft_loopcd_omega,
    )
    draft_cache: CounterpointCache = d_pref["cache"]

    last_tok = prompt_ids[:, -1:]
    generated = [prompt_ids]
    n_gen = 0
    n_steps = 0
    tot_acc = 0
    tot_prop = 0

    while n_gen < max_new_tokens:
        rem = max_new_tokens - n_gen
        W = min(window, rem - 1)
        if W <= 0:
            v_out = model(
                last_tok,
                cache=target_cache,
                use_cache=True,
                compute_price=compute_price,
                noise_scale=0.0,
                use_balance_bias=False,
                active_max_ticks=k_target,
                loopcd_omega=target_loopcd_omega,
            )
            target_cache = v_out["cache"]
            nxt = v_out["logits"][:, -1, :].float().argmax(dim=-1, keepdim=True)
            generated.append(nxt)
            n_gen += 1
            n_steps += 1
            break

        # 2. Draft W tokens autoregressively at shallow depth K_draft (+ optional LoopCD boost!)
        #    Record zero-copy references to draft local_ticks after each step for O(1) rollback!
        draft_past_len = draft_cache.seq_len()
        draft_toks = []
        draft_local_snaps: list[list] = []  # snap[j] = local_ticks AFTER processing verify_in[j]
        cur_tok = last_tok
        for j in range(W):
            d_out = model(
                cur_tok,
                cache=draft_cache,
                use_cache=True,
                compute_price=compute_price,
                noise_scale=0.0,
                use_balance_bias=False,
                active_max_ticks=k_draft,
                loopcd_omega=draft_loopcd_omega,
            )
            draft_cache = d_out["cache"]
            # Shallow list copy of tensor refs (LocalTickCache allocates fresh tensors each step -> zero copy!)
            draft_local_snaps.append(list(draft_cache.local_ticks))
            nxt_d = d_out["logits"][:, -1, :].float().argmax(dim=-1, keepdim=True)
            draft_toks.append(nxt_d)
            cur_tok = nxt_d

        cand_drafts = torch.cat(draft_toks, dim=1)  # [1, W]
        verify_in = torch.cat([last_tok, cand_drafts], dim=1)  # [1, W+1]

        # 3. Single parallel Zero-Rollback verify pass at K_target!
        target_past_len = target_cache.seq_len()
        v_out = model(
            verify_in,
            cache=target_cache,
            use_cache=True,
            compute_price=compute_price,
            noise_scale=0.0,
            use_balance_bias=False,
            active_max_ticks=k_target,
            record_local_traj=True,
            loopcd_omega=target_loopcd_omega,
        )
        target_cache = v_out["cache"]
        v_preds = v_out["logits"].float().argmax(dim=-1)  # [1, W+1]

        matches = (v_preds[:, :W] == cand_drafts)
        accepted = int(torch.cumprod(matches.int(), dim=-1).sum().item())
        bonus_tok = v_preds[:, accepted : accepted + 1]

        emitted = torch.cat([cand_drafts[:, :accepted], bonus_tok], dim=1)
        if emitted.shape[1] > rem:
            emitted = emitted[:, :rem]
        generated.append(emitted)
        n_gen += int(emitted.shape[1])
        n_steps += 1
        tot_acc += accepted
        tot_prop += W
        if n_gen >= max_new_tokens:
            break

        # 4. O(1) Zero-Recompute Commit & Rollback for BOTH target_cache AND draft_cache!
        new_t_len = target_past_len + accepted + 1
        for gb in target_cache.global_banks:
            if gb is not None:
                gb.length = new_t_len
        for gt in target_cache.global_ticks:
            if gt is not None:
                gt.length = new_t_len
        for ti, lt in enumerate(target_cache.local_ticks):
            if lt is not None:
                target_cache.local_ticks[ti] = lt.rollback_to(accepted, conv_k)

        if accepted < W:
            # draft_local_snaps[accepted] already holds the exact draft state after [last_tok, d_1..d_accepted]!
            new_d_len = draft_past_len + accepted + 1
            for gb in draft_cache.global_banks:
                if gb is not None:
                    gb.length = new_d_len
            for gt in draft_cache.global_ticks:
                if gt is not None:
                    gt.length = new_d_len
            draft_cache.local_ticks = draft_local_snaps[accepted]
        else:
            # All W drafts were accepted! draft_cache currently ends at d_{W-1}; advance it by d_W (1 cheap K_draft step)
            d_sync = model(
                cand_drafts[:, W - 1 : W],
                cache=draft_cache,
                use_cache=True,
                compute_price=compute_price,
                noise_scale=0.0,
                use_balance_bias=False,
                active_max_ticks=k_draft,
                loopcd_omega=draft_loopcd_omega,
            )
            draft_cache = d_sync["cache"]

        last_tok = bonus_tok

    torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)
    return torch.cat(generated, dim=1), {
        "tokens_generated": n_gen,
        "verify_steps": n_steps,
        "tokens_per_step": round(n_gen / max(n_steps, 1), 3),
        "draft_accept_rate": round(tot_acc / max(tot_prop, 1), 4),
        "tok_per_s": round(n_gen / elapsed, 2),
    }


def main():
    model_dir = "/home/dell/data/counterpoint/hf_models/hf_instruct_v6"
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    hf = CounterpointHFForCausalLM.from_pretrained(model_dir).to(device="cuda", dtype=torch.bfloat16).eval()
    model = hf.vm
    eval_ids = [tok(pr, return_tensors="pt", add_special_tokens=False).input_ids.cuda() for pr in EVAL_PROMPTS]

    # Warmup
    _ = bench_plain(model, eval_ids[0], max_new=8, K=16)
    _ = generate_zero_shot_ode_spec(model, eval_ids[0], max_new_tokens=8, k_draft=6, k_target=16, window=4)

    max_new = 64
    configs = [
        ("K4->K16_W3_noLCD",   4, 16, 3, 0.0,  0.0),
        ("K4->K16_W3_dLCD35",  4, 16, 3, 0.35, 0.0),
        ("K6->K16_W4_noLCD",   6, 16, 4, 0.0,  0.0),
        ("K6->K16_W4_dLCD35",  6, 16, 4, 0.35, 0.0),
        ("K6->K16_W6_dLCD35",  6, 16, 6, 0.35, 0.0),
        ("K8->K16_W6_dLCD35",  8, 16, 6, 0.35, 0.0),
        ("K6->K12_W5_bothLCD", 6, 12, 5, 0.35, 0.35),
        ("K4->K12_W4_bothLCD", 4, 12, 4, 0.35, 0.35),
    ]

    plain_refs = {}
    for idx, p_ids in enumerate(eval_ids):
        p16, t16 = bench_plain(model, p_ids, max_new=max_new, K=16, loopcd_omega=0.0)
        p12, t12 = bench_plain(model, p_ids, max_new=max_new, K=12, loopcd_omega=0.35)
        plain_refs[idx] = {16: (p16, t16), 12: (p12, t12)}

    mean_k16_tps = sum(plain_refs[i][16][1] for i in range(len(eval_ids))) / len(eval_ids)
    mean_k12_tps = sum(plain_refs[i][12][1] for i in range(len(eval_ids))) / len(eval_ids)
    print(f"Plain AR K=16 baseline: {mean_k16_tps:.2f} tok/s | Plain AR K=12+LoopCD: {mean_k12_tps:.2f} tok/s\n", flush=True)

    summary = {}
    for name, kd, kt, W, dlcd, tlcd in configs:
        tps_l, step_l, acc_l, match_l, ov_l = [], [], [], [], []
        for idx, p_ids in enumerate(eval_ids):
            out_ids, st = generate_zero_shot_ode_spec(
                model, p_ids, max_new_tokens=max_new, k_draft=kd, k_target=kt, window=W,
                draft_loopcd_omega=dlcd, target_loopcd_omega=tlcd,
            )
            ref_ids, _ = plain_refs[idx][kt]
            tps_l.append(st["tok_per_s"])
            step_l.append(st["tokens_per_step"])
            acc_l.append(st["draft_accept_rate"])
            match_l.append(bool(torch.equal(out_ids, ref_ids)))
            ov_l.append(float((out_ids == ref_ids).float().mean().item()))
        avg_tps = sum(tps_l) / len(tps_l)
        avg_step = sum(step_l) / len(step_l)
        avg_acc = sum(acc_l) / len(acc_l)
        avg_ov = sum(ov_l) / len(ov_l)
        same_ref = mean_k16_tps if kt == 16 else mean_k12_tps
        sp_same = avg_tps / same_ref
        sp_k16 = avg_tps / mean_k16_tps
        summary[name] = {
            "tok_s": round(avg_tps, 2),
            "tok_per_step": round(avg_step, 2),
            "accept_pct": round(avg_acc * 100, 1),
            "exact_cnt": f"{sum(match_l)}/{len(match_l)}",
            "tok_overlap": round(avg_ov, 4),
            "speedup_same_K": round(sp_same, 2),
            "speedup_vs_K16": round(sp_k16, 2),
        }
        print(
            f"  {name:20s} | tok/step={avg_step:4.2f} | accept={avg_acc*100:5.1f}% | overlap={avg_ov*100:5.1f}% "
            f"| {avg_tps:5.1f} tok/s | vs_sameK={sp_same:.2f}x | vs_K16={sp_k16:.2f}x",
            flush=True,
        )

    Path("/home/dell/Projects/counterpoint/runs/exp_self_spec_zero_rollback.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
