"""Unit tests for Sparse Top-k GLOBAL AABB 4M-context index & Counterpoint Dynamic Loop Adapter."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from counterpoint.dynamic_loop_adapter import DynamicLoopAdapter, DynamicLoopAdapterConfig
from counterpoint.operators.sparse_global import SparseGlobalBankCache, SparseGlobalConfig


def test_sparse_global_aabb_100pct_needle_recall_multilevel() -> None:
    """Verify 2-level AABB tree finds exact planted needle blocks outside the sliding window."""
    torch.manual_seed(0)
    device = torch.device("cpu")
    cfg = SparseGlobalConfig(block_size=16, fanout=8, beam_size=4, topk_blocks=4, window_size=64, dense_threshold=128)
    seq_len = 2048  # 128 L1 blocks -> 16 L2 blocks (forces L2 -> L1 hierarchical beam search!)
    D = 32
    H_q = 4
    bank = SparseGlobalBankCache(1, 1, D, seq_len + 16, device=device, dtype=torch.float32, cfg=cfg)

    k_hay = F.normalize(torch.randn(1, 1, seq_len, D), dim=-1)
    v_hay = torch.randn(1, 1, seq_len, D) * 0.1
    bank.append(k_hay, v_hay, k_pre_rope=k_hay)

    # Plant a sharp needle at block 17 (far outside sliding window)
    blk_id = 17
    npos = blk_id * cfg.block_size + 5
    needle_k = F.normalize(torch.randn(1, 1, 1, D), dim=-1) * 5.0
    needle_v = F.normalize(torch.randn(1, 1, 1, D), dim=-1) * 5.0
    bank.k_buf[:, :, npos : npos + 1] = needle_k
    bank.v_buf[:, :, npos : npos + 1] = needle_v
    bank.refresh_block_path(blk_id)

    q = needle_k.expand(1, H_q, 1, D)
    top_blks, nodes_eval = bank.route_topk_blocks(q)
    assert bool((top_blks == blk_id).any().item()), f"AABB router missed needle block {blk_id}: got {top_blks}"
    assert nodes_eval < bank.n_l1, f"Expected sublinear routing nodes, got {nodes_eval} vs {bank.n_l1}"

    out, meta = bank.attend_sparse_decode(q, q)
    cos = float(F.cosine_similarity(out[0, 0, 0], needle_v[0, 0, 0], dim=-1).item())
    assert cos > 0.90, f"Expected accurate needle value retrieval, got cos={cos:.3f}"
    assert meta["attended_tokens"] == cfg.topk_blocks * cfg.block_size + cfg.window_size


def test_dynamic_loop_adapter_t1_bit_exact_and_finite_backward() -> None:
    """Verify Gate 0 (T=1 bit-exact identity), zero-init step-0 identity, and NaN-free Stage 2 backward."""
    torch.manual_seed(1)
    D = 64
    cfg = DynamicLoopAdapterConfig(d_model=D, max_passes=3, entry_rank=16, scheduler_hidden=32)
    adapter = DynamicLoopAdapter(cfg)
    core_fn = torch.nn.Sequential(torch.nn.Linear(D, D), torch.nn.SiLU(), torch.nn.Linear(D, D))
    for p in core_fn.parameters():
        p.requires_grad_(False)

    anchor = torch.randn(2, 12, D)
    s0 = core_fn(anchor)

    # Gate 0: max_passes=1 returns s0 bit-for-bit identically
    out1 = adapter.forward_from_stem(anchor, s0, core_fn, max_passes=1)
    assert torch.equal(out1["state"], s0), "T=1 must be bit-exact stock!"

    # Zero-init WorkspaceEntry returns anchor bit-for-bit identically at step 0
    x_in = adapter.workspace(anchor, s0, extra_pass_idx=0)
    assert torch.equal(x_in, anchor), "Zero-init WorkspaceEntry must return exact anchor at step 0!"

    # Stage 2 dynamic routing backward must remain 100% finite even when tokens commit on pass 1 (sf == pf)
    adapter.train()
    out_dyn = adapter.forward_from_stem(anchor, s0, core_fn, max_passes=3, compute_price=0.5, noise_scale=0.2)
    loss = out_dyn["state"].square().mean() + 0.5 * out_dyn["expected_extra_passes"]
    loss.backward()
    for name, p in adapter.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}!"

    # LoopCD-Hidden RMS-matched readout shifts looped tokens once gates are non-zero
    adapter.eval()
    with torch.no_grad():
        adapter.workspace.g_state_base.fill_(0.25)
        o_no_cd = adapter.forward_from_stem(anchor, s0, core_fn, max_passes=3, force_passes=3, loopcd_omega=0.0)
        o_cd = adapter.forward_from_stem(anchor, s0, core_fn, max_passes=3, force_passes=3, loopcd_omega=0.3)
        assert torch.isfinite(o_cd["state"]).all()
        assert not torch.allclose(o_cd["state"], o_no_cd["state"])
