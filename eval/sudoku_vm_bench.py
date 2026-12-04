"""Raw-Sequence 6x6 Sudoku Constraint Satisfaction Benchmark (Zero Handcrafted Graph, Zero CoT).

Inspired by Tiny Recursive Message Passing (Salvatori et al., arXiv:2610.18649),
tests whether a 1-core weight-shared Counterpoint Neural VM equipped with
TRMP-style Deep Supervision + Detached Outer-Loop Truncation can solve 6x6 Sudoku
puzzles from a *flat causal token sequence* with ZERO handcrafted constraint graph
and ZERO Chain-of-Thought tokens — and whether frozen test-time clock scaling
(`active_max_ticks: 4 -> 8 -> 12 -> 16 -> 24 -> 32`) boosts accuracy on strictly
unseen OOD harder puzzles (more masked blanks) compared to parameter-matched
StaticHybrid-6L and 6L Modern Transformer baselines.

Sequence format (100% strictly causal, length 73):
    [BOS, c_0, ..., c_35, SEP, c_0, ..., c_35]
where c_i in {BLANK, 1..6}. Cross-entropy is computed ONLY on masked blank cells
in the second copy (positions 37..72), so every query cell causally observes all
36 clues of the puzzle while all three architectures run unmodified.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from counterpoint import (  # noqa: E402
    ControlTransformerConfig,
    ControlTransformerLM,
    CounterpointConfig,
    CounterpointLM,
    OperatorConfig,
    SchedulerConfig,
    StaticHybridConfig,
    StaticHybridLM,
)
from counterpoint.nn import count_parameters  # noqa: E402

# Vocabulary: PAD=0, BOS=1, SEP=2, BLANK=3, DIGITS 1..6 -> 4..9
SDK_PAD = 0
SDK_BOS = 1
SDK_SEP = 2
SDK_BLANK = 3
SDK_DIGIT_OFFSET = 4  # digit d in 1..6 -> token 3 + d (4..9)

# Canonical valid 6x6 Sudoku (2x3 boxes: 3 bands of 2 rows, 2 stacks of 3 cols)
_BASE_6X6 = np.array(
    [
        [1, 2, 3, 4, 5, 6],
        [4, 5, 6, 1, 2, 3],
        [2, 3, 1, 5, 6, 4],
        [5, 6, 4, 2, 3, 1],
        [3, 1, 2, 6, 4, 5],
        [6, 4, 5, 3, 1, 2],
    ],
    dtype=np.int64,
)

# Precompute peer masks for fast 6x6 uniqueness checking (2x3 boxes)
_ROW_OF = [i // 6 for i in range(36)]
_COL_OF = [i % 6 for i in range(36)]
_BOX_OF = [(_ROW_OF[i] // 2) * 2 + (_COL_OF[i] // 3) for i in range(36)]
_PEERS: list[tuple[int, ...]] = []
for _i in range(36):
    _p = tuple(
        j
        for j in range(36)
        if j != _i and (_ROW_OF[j] == _ROW_OF[_i] or _COL_OF[j] == _COL_OF[_i] or _BOX_OF[j] == _BOX_OF[_i])
    )
    _PEERS.append(_p)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _round_mult(val: float, mult: int = 16) -> int:
    return max(mult, int(round(val / mult)) * mult)


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def _sample_solved_6x6(rng: np.random.Generator) -> np.ndarray:
    """Sample a random valid 6x6 Sudoku grid via symmetry-preserving permutations (>2.4M grids)."""
    g = _BASE_6X6.copy()
    # Permute digits 1..6
    d_perm = rng.permutation(6) + 1
    g = d_perm[g - 1]
    # Permute 3 row bands and rows within each band
    bands = rng.permutation(3)
    row_order: list[int] = []
    for b in bands:
        r0, r1 = int(b) * 2, int(b) * 2 + 1
        if rng.random() < 0.5:
            row_order.extend((r0, r1))
        else:
            row_order.extend((r1, r0))
    g = g[row_order, :]
    # Permute 2 col stacks and cols within each stack
    stacks = rng.permutation(2)
    col_order: list[int] = []
    for s in stacks:
        cols = [int(s) * 3 + k for k in rng.permutation(3)]
        col_order.extend(cols)
    g = g[:, col_order]
    return g.reshape(36)


def _count_solutions_6x6(puzzle: list[int], limit: int = 2) -> int:
    """Fast MRV bitmask solver counting solutions up to `limit` (takes <0.1ms per 6x6 board)."""
    row_m = [0] * 6
    col_m = [0] * 6
    box_m = [0] * 6
    empties: list[int] = []
    for idx, val in enumerate(puzzle):
        if val == 0:
            empties.append(idx)
        else:
            bit = 1 << (val - 1)
            r, c, b = _ROW_OF[idx], _COL_OF[idx], _BOX_OF[idx]
            if (row_m[r] | col_m[c] | box_m[b]) & bit:
                return 0
            row_m[r] |= bit
            col_m[c] |= bit
            box_m[b] |= bit

    full = 0x3F
    sols = 0

    def dfs(rem: list[int]) -> None:
        nonlocal sols
        if sols >= limit:
            return
        if not rem:
            sols += 1
            return
        # MRV: pick empty cell with fewest valid candidates
        best_pos = 0
        best_cands = 0
        best_cnt = 10
        for pos, idx in enumerate(rem):
            used = row_m[_ROW_OF[idx]] | col_m[_COL_OF[idx]] | box_m[_BOX_OF[idx]]
            cands = full ^ used
            cnt = cands.bit_count()
            if cnt == 0:
                return
            if cnt < best_cnt:
                best_cnt = cnt
                best_pos = pos
                best_cands = cands
                if cnt == 1:
                    break
        idx = rem[best_pos]
        next_rem = rem[:best_pos] + rem[best_pos + 1 :]
        r, c, b = _ROW_OF[idx], _COL_OF[idx], _BOX_OF[idx]
        cands = best_cands
        while cands:
            bit = cands & -cands
            cands ^= bit
            row_m[r] |= bit
            col_m[c] |= bit
            box_m[b] |= bit
            dfs(next_rem)
            row_m[r] ^= bit
            col_m[c] ^= bit
            box_m[b] ^= bit
            if sols >= limit:
                return

    dfs(empties)
    return sols


def sample_unique_sudoku_puzzle(num_blanks: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Generate a unique-solution 6x6 Sudoku `(puzzle_36, solved_36)` with exactly `num_blanks` blanks."""
    for _ in range(32):
        solved = _sample_solved_6x6(rng)
        puzzle = solved.tolist()
        order = rng.permutation(36).tolist()
        removed = 0
        for idx in order:
            if removed >= num_blanks:
                break
            saved = puzzle[idx]
            puzzle[idx] = 0
            if _count_solutions_6x6(puzzle, limit=2) == 1:
                removed += 1
            else:
                puzzle[idx] = saved
        if removed == num_blanks:
            return np.asarray(puzzle, dtype=np.int64), solved
    # Fallback: return best-effort unique puzzle
    return np.asarray(puzzle, dtype=np.int64), solved


def make_sudoku_tensors(
    puzzles: np.ndarray,
    solved: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode `(B, 36)` puzzles into causal `[BOS, puzzle(36), SEP, puzzle(36)]` length 74.

    Targets are aligned directly at positions `38..73` (predicting cell `i` at token `38 + i`
    for masked blank cells, `-100` everywhere else). Note: `CounterpointLM` / `StaticHybridLM`
    / `ControlTransformerLM` compute cross-entropy directly between `logits[:, pos]` and `targets[:, pos]`!
    """
    B = puzzles.shape[0]
    p_toks = np.where(puzzles == 0, SDK_BLANK, SDK_DIGIT_OFFSET + puzzles - 1)
    s_toks = SDK_DIGIT_OFFSET + solved - 1

    x = np.empty((B, 74), dtype=np.int64)
    x[:, 0] = SDK_BOS
    x[:, 1:37] = p_toks
    x[:, 37] = SDK_SEP
    x[:, 38:74] = p_toks

    y = np.full((B, 74), -100, dtype=np.int64)
    blank_mask = puzzles == 0
    y[:, 38:74] = np.where(blank_mask, s_toks, -100)

    return (
        torch.from_numpy(x).to(device),
        torch.from_numpy(y).to(device),
        torch.from_numpy(blank_mask).to(device),
    )


def build_puzzle_pool(
    n_puzzles: int,
    blanks_list: list[int],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    puzzles = np.empty((n_puzzles, 36), dtype=np.int64)
    solved = np.empty((n_puzzles, 36), dtype=np.int64)
    blanks = np.empty((n_puzzles,), dtype=np.int64)
    for i in range(n_puzzles):
        k = int(blanks_list[i % len(blanks_list)])
        p, s = sample_unique_sudoku_puzzle(k, rng)
        puzzles[i] = p
        solved[i] = s
        blanks[i] = int((p == 0).sum())
    return puzzles, solved, blanks


def _head_layout(d_model: int) -> tuple[int, int]:
    num_heads = max(d_model // 32, 2)
    while d_model % num_heads != 0 and num_heads > 2:
        num_heads -= 1
    return num_heads, d_model // num_heads


def build_counterpoint_cfg(*, d_model: int, use_cuda: bool) -> CounterpointConfig:
    num_heads, head_dim = _head_layout(d_model)
    refine_dim = _round_mult(15.0 * d_model, 16)
    return CounterpointConfig(
        vocab_size=16,
        d_model=d_model,
        max_seq_len=96,
        max_ticks=16,
        num_cores=1,
        max_train_ticks_min=0,
        tie_embeddings=True,
        tick_lora_rank=0,
        h0_recall_init=0.10,
        operators=OperatorConfig(
            local_heads=num_heads,
            local_key_head_dim=head_dim,
            local_value_head_dim=head_dim,
            local_conv_kernel=4,
            local_chunk_size=64,
            use_triton_wy=use_cuda,
            signed_beta=True,
            num_heads=num_heads,
            num_kv_heads=1,
            head_dim=head_dim,
            num_sink_tokens=2,
            # Dynamic message passing: every GLOBAL tick reads updated cell states!
            kv_write_ticks=(),
            refine_hidden_dim=refine_dim,
        ),
        scheduler=SchedulerConfig(
            hidden_dim=max(d_model, 64),
            tick_embed_dim=16,
            gumbel_noise_std=0.25,
            min_ticks=15,
            min_global_tick=0,
            halt_bias=-6.0,
            compute_cost_coef=0.0,
            price_conditioned=True,
            price_sample_max=0.0,
            use_residual_norm=True,
            state_only_halt=True,
            balance_bias_rate=0.0,
        ),
    )


def build_static_hybrid_cfg(*, d_model: int, use_cuda: bool) -> StaticHybridConfig:
    num_heads, head_dim = _head_layout(d_model)
    return StaticHybridConfig(
        vocab_size=16,
        d_model=d_model,
        n_layers=6,
        attn_layers=(1, 4),
        max_seq_len=96,
        tie_embeddings=True,
        local_heads=num_heads,
        local_key_head_dim=head_dim,
        local_value_head_dim=head_dim,
        local_conv_kernel=4,
        local_chunk_size=64,
        use_triton_wy=use_cuda,
        num_heads=num_heads,
        num_kv_heads=1,
        head_dim=head_dim,
        global_output_gate=True,
        ffn_hidden_dim=_round_mult(1.75 * d_model, 16),
    )


def build_control_cfg(*, d_model: int) -> ControlTransformerConfig:
    num_heads, head_dim = _head_layout(d_model)
    num_kv_heads = max(num_heads // 2, 1)
    while num_heads % num_kv_heads != 0 and num_kv_heads > 1:
        num_kv_heads -= 1
    return ControlTransformerConfig(
        vocab_size=16,
        d_model=d_model,
        n_layers=6,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        ffn_hidden_dim=_round_mult(2.0 * d_model, 16),
        max_seq_len=96,
        tie_embeddings=True,
        qk_norm=True,
    )


@torch.no_grad()
def eval_sudoku(
    model: nn.Module,
    puzzles: np.ndarray,
    solved: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
    active_max_ticks: int | None = None,
    fp_cos_halt_thresh: float | None = None,
) -> dict[str, float]:
    model.eval()
    is_cp = isinstance(model, CounterpointLM)
    cell_correct = 0
    cell_total = 0
    board_solved = 0
    board_total = puzzles.shape[0]
    ops_sum = 0.0

    for start in range(0, board_total, batch_size):
        end = min(start + batch_size, board_total)
        x, y, bmask = make_sudoku_tensors(puzzles[start:end], solved[start:end], device)
        if is_cp:
            out = model(
                x,
                compute_price=0.0,
                active_max_ticks=active_max_ticks,
                return_trace=True,
                fp_cos_halt_thresh=fp_cos_halt_thresh,
            )
            ops_sum += float(out["trace"]["exec_counts"][:, 38:74].sum(dim=-1)[bmask].sum().item())
        else:
            out = model(x)
        preds = out["logits"][:, 38:74].argmax(dim=-1)
        targs = y[:, 38:74]
        correct_cells = (preds == targs) & bmask
        cell_correct += int(correct_cells.sum().item())
        cell_total += int(bmask.sum().item())
        # Board is solved iff ALL blank cells are predicted accurately
        board_ok = ((preds == targs) | (~bmask)).all(dim=-1)
        board_solved += int(board_ok.sum().item())

    return {
        "cell_acc": cell_correct / max(cell_total, 1),
        "board_acc": board_solved / max(board_total, 1),
        "mean_ops": (ops_sum / max(cell_total, 1)) if is_cp else float(2 * model.cfg.n_layers),  # type: ignore[attr-defined]
    }


def train_model(
    name: str,
    model: nn.Module,
    train_puzzles: np.ndarray,
    train_solved: np.ndarray,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int,
    use_trmp_deep_sup: bool = True,
    log_every: int = 500,
) -> dict[str, Any]:
    model.to(device).train()
    is_cp = isinstance(model, CounterpointLM)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed + 77)
    n_train = train_puzzles.shape[0]
    t0 = time.perf_counter()
    last_loss = float("nan")

    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, warmup_steps=50, base_lr=lr, min_ratio=0.1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        idx = rng.integers(0, n_train, size=batch_size)
        x, y, _ = make_sudoku_tensors(train_puzzles[idx], train_solved[idx], device)
        opt.zero_grad(set_to_none=True)

        if is_cp:
            prog = step / max(steps - 1, 1)
            noise = max(0.05, 1.0 - 0.95 * prog)
            if use_trmp_deep_sup:
                # 4 detached outer loops x 4 ticks = 16 training ticks in 4-tick memory!
                out = model(
                    x,
                    targets=y,
                    noise_scale=noise,
                    use_balance_bias=False,
                    compute_price=0.0,
                    active_max_ticks=16,
                    deep_supervision_ticks=(3, 7, 11, 15),
                    detach_every=4,
                )
            else:
                out = model(
                    x,
                    targets=y,
                    noise_scale=noise,
                    use_balance_bias=False,
                    compute_price=0.0,
                    active_max_ticks=12,
                )
        else:
            out = model(x, targets=y)

        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(out.get("final_task_loss", out["task_loss"]).detach().item())
        if step == 0 or (step + 1) % log_every == 0 or step == steps - 1:
            print(f"  [{name}] step {step+1:4d}/{steps} | ce={last_loss:.4f} | lr={cur_lr:.2e}", flush=True)

    return {"params": count_parameters(model), "final_ce": last_loss, "train_time_s": time.perf_counter() - t0}


def main() -> None:
    parser = argparse.ArgumentParser(description="Raw-Sequence 6x6 Sudoku CSP Test-Time Scaling Benchmark")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--train-puzzles", type=int, default=8192)
    parser.add_argument("--eval-puzzles", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out-json", type=str, default="runs/v12_sudoku_csp/results.json")
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_cuda = device.type == "cuda"
    set_seed(args.seed)

    print("=== Generating Unique-Solution 6x6 Sudoku Pools (ID: 8-14 blanks | OOD Hard: 18, 20, 22 blanks) ===", flush=True)
    t_gen = time.perf_counter()
    tr_p, tr_s, _ = build_puzzle_pool(args.train_puzzles, [8, 10, 12, 14], seed=args.seed)
    eval_sets = {
        "id_10": build_puzzle_pool(args.eval_puzzles, [10], seed=args.seed + 1001)[:2],
        "id_14": build_puzzle_pool(args.eval_puzzles, [14], seed=args.seed + 1002)[:2],
        "ood_18": build_puzzle_pool(args.eval_puzzles, [18], seed=args.seed + 1003)[:2],
        "ood_20": build_puzzle_pool(args.eval_puzzles, [20], seed=args.seed + 1004)[:2],
        "ood_22": build_puzzle_pool(args.eval_puzzles, [22], seed=args.seed + 1005)[:2],
    }
    print(f"Generated {args.train_puzzles} train + {5 * args.eval_puzzles} eval unique 6x6 puzzles in {time.perf_counter()-t_gen:.1f}s", flush=True)

    models: dict[str, nn.Module] = {
        "counterpoint_trmp": CounterpointLM(build_counterpoint_cfg(d_model=args.d_model, use_cuda=use_cuda)),
        "static_hybrid": StaticHybridLM(build_static_hybrid_cfg(d_model=args.d_model, use_cuda=use_cuda)),
        "control_tfm": ControlTransformerLM(build_control_cfg(d_model=args.d_model)),
    }

    report: dict[str, Any] = {"config": vars(args), "models": {}}
    tick_sweep = [4, 8, 12, 16, 24, 32]

    for idx, (m_name, model) in enumerate(models.items()):
        set_seed(args.seed + 100 + idx * 17)
        print(f"\n-- Training {m_name} (params={count_parameters(model):,}) --", flush=True)
        # Use tuned 8e-4 for 6L Transformer, args.lr for Counterpoint/StaticHybrid
        m_lr = min(args.lr, 8e-4) if m_name == "control_tfm" else args.lr
        tstats = train_model(
            m_name,
            model,
            tr_p,
            tr_s,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=m_lr,
            device=device,
            seed=args.seed + 100 + idx * 17,
            use_trmp_deep_sup=(m_name == "counterpoint_trmp"),
        )
        if isinstance(model, CounterpointLM):
            sweep_out: dict[str, Any] = {}
            for t in tick_sweep:
                row = {}
                for k, (ep, es) in eval_sets.items():
                    row[k] = eval_sudoku(model, ep, es, batch_size=args.batch_size, device=device, active_max_ticks=t)
                sweep_out[f"T={t}"] = row
                s = " | ".join(f"{k}: cell={v['cell_acc']:.3f} board={v['board_acc']:.3f}" for k, v in row.items())
                print(f"  [CP T={t:2d}] {s}", flush=True)
            # Also evaluate FP-Cos 0.995 at T=32
            fp_row = {}
            for k, (ep, es) in eval_sets.items():
                fp_row[k] = eval_sudoku(
                    model, ep, es, batch_size=args.batch_size, device=device, active_max_ticks=32, fp_cos_halt_thresh=0.995
                )
            sweep_out["FP_Cos_0.995"] = fp_row
            s = " | ".join(f"{k}: cell={v['cell_acc']:.3f} board={v['board_acc']:.3f} ({v['mean_ops']:.1f}op)" for k, v in fp_row.items())
            print(f"  [CP FP-Cos 0.995] {s}", flush=True)
            report["models"][m_name] = {**tstats, "sweep": sweep_out}
        else:
            row = {}
            for k, (ep, es) in eval_sets.items():
                row[k] = eval_sudoku(model, ep, es, batch_size=args.batch_size, device=device)
            s = " | ".join(f"{k}: cell={v['cell_acc']:.3f} board={v['board_acc']:.3f}" for k, v in row.items())
            print(f"  [{m_name}] {s}", flush=True)
            report["models"][m_name] = {**tstats, "eval": row}

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
