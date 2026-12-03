"""Train and benchmark a post-hoc lossless Floodgates (arXiv:2611.33896) drafter on any CounterpointHFForCausalLM.

Base weights stay 100% frozen. Generates on-policy rollouts (or loads a prompt set), trains lightweight
draft-only LoRA adapters + learnable mask embedding `m` using Algorithm 1's exponentially decaying CE loss,
and benchmarks wall-clock lossless speedup vs plain autoregressive decoding across `E=0, 1, 2` elastic passes.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from counterpoint.floodgates import (
    FloodgatesConfig,
    FloodgatesDrafter,
    floodgates_train_loss,
    generate_floodgates,
)
from counterpoint.hf_export import CounterpointHFForCausalLM


DEFAULT_PROMPTS = [
    "The capital of France is",
    "In Python, a binary search tree is a data structure that",
    "Explain why the sky appears blue during the day:",
    "To solve a quadratic equation ax^2 + bx + c = 0, we use",
    "Machine learning models learn patterns from data by",
    "The water cycle describes how water moves through Earth's",
    "Write a short Python function to compute the factorial of a number:\n```python\ndef factorial(n):",
    "Once upon a time in a small coastal town, there lived",
    "The primary difference between RAM and long-term storage is that",
    "Photosynthesis is the biological process by which plants convert",
    "In mathematics, a prime number is a natural number greater than 1 that",
    "When designing a distributed system, engineers must balance consistency and",
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & benchmark post-hoc Floodgates drafter on Counterpoint-135M-Max")
    ap.add_argument("--model-dir", type=str, required=True, help="Path to standalone HF Counterpoint directory")
    ap.add_argument("--out-dir", type=str, default="runs/floodgates_135m")
    ap.add_argument("--draft-k", type=int, default=5)
    ap.add_argument("--draft-ticks", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--rollout-len", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--bench-tokens", type=int, default=64)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else (
        torch.float16 if device.type == "cuda" else torch.float32
    )

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    hf = CounterpointHFForCausalLM.from_pretrained(args.model_dir).to(device=device, dtype=dtype).eval()
    model = hf.vm
    for p in model.parameters():
        p.requires_grad_(False)

    fg_cfg = FloodgatesConfig(
        draft_k=args.draft_k,
        draft_ticks=args.draft_ticks,
        lora_rank=args.lora_rank,
        window_size=args.draft_k,
    )
    drafter = FloodgatesDrafter(model, fg_cfg).to(device=device, dtype=torch.float32)
    n_fg_params = sum(p.numel() for p in drafter.parameters())
    print(f"Floodgates drafter params: {n_fg_params:,} ({100.0 * n_fg_params / sum(p.numel() for p in model.parameters()):.2f}% of base)", flush=True)

    # 1. Collect on-policy self-generated rollouts from frozen verifier (Algorithm 1 line 2)
    print(f"Generating {len(DEFAULT_PROMPTS)} on-policy rollouts (len={args.rollout_len})...", flush=True)
    rollouts: list[torch.Tensor] = []
    with torch.no_grad():
        for pr in DEFAULT_PROMPTS:
            inp = tok(pr, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            seq = model.generate(inp, max_new_tokens=args.rollout_len, temperature=0.0, compute_price=0.0)
            rollouts.append(seq)

    train_seqs = rollouts[:-2]
    eval_prompts = [tok(pr, return_tensors="pt", add_special_tokens=False).input_ids.to(device) for pr in DEFAULT_PROMPTS[-2:]]

    # 2. Train draft-only adapters + mask vector (theta frozen)
    opt = torch.optim.AdamW(drafter.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1), eta_min=args.lr * 0.05)
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        seq = train_seqs[(step - 1) % len(train_seqs)]
        opt.zero_grad()
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
            loss, m = floodgates_train_loss(model, drafter, seq)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % 25 == 0 or step == args.steps:
            print(
                f"fg step {step:4d}/{args.steps} | loss={m['loss']:.4f} | slot1_acc={m['slot1_acc']:.3f} "
                f"| mean_acc={m['mean_acc']:.3f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    # 3. Benchmark exact lossless greedy decoding vs plain AR on held-out prompts
    drafter.to(dtype=dtype).eval()
    bench: list[dict] = []
    for idx, p_ids in enumerate(eval_prompts):
        if device.type == "cuda":
            torch.cuda.synchronize()
        ta = time.perf_counter()
        plain = model.generate(p_ids, max_new_tokens=args.bench_tokens, temperature=0.0, compute_price=0.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_plain = max(time.perf_counter() - ta, 1e-6)
        plain_tps = args.bench_tokens / t_plain

        for E in (0, 1, 2):
            if device.type == "cuda":
                torch.cuda.synchronize()
            fg_ids, st = generate_floodgates(
                model, drafter, p_ids, max_new_tokens=args.bench_tokens, temperature=0.0, elastic_passes=E, window_size=args.draft_k
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            exact_match = bool(torch.equal(plain, fg_ids))
            tok_overlap = float((plain == fg_ids).float().mean().item())
            rec = {
                "prompt_idx": idx,
                "elastic_passes": E,
                "exact_match": exact_match,
                "tok_overlap": round(tok_overlap, 4),
                "plain_tok_s": round(plain_tps, 2),
                "fg_tok_s": st["tok_per_s"],
                "speedup": round(st["tok_per_s"] / max(plain_tps, 1e-6), 2),
                "tokens_per_step": st["tokens_per_step"],
                "draft_accept_rate": st["draft_accept_rate"],
            }
            bench.append(rec)
            print(f"[BENCH prompt={idx} E={E}] {rec}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"drafter": drafter.state_dict(), "config": fg_cfg.to_dict()}, out_dir / "floodgates_drafter.pt")
    (out_dir / "bench.json").write_text(json.dumps({"params": n_fg_params, "bench": bench}, indent=2), encoding="utf-8")
    print(f"Saved Floodgates drafter + benchmark to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
