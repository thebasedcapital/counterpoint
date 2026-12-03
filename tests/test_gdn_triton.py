"""Tests for custom Triton Gated DeltaNet kernels in `counterpoint.operators.gdn_triton`."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from counterpoint.operators.gdn_triton import (
    gdn_chunk_wy_triton,
    gdn_decode_step_triton,
    triton_unit_tril_inv,
)
from counterpoint.operators.local import gdn_chunk_wy

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _make_gdn_inputs(
    B: int,
    H: int,
    T: int,
    Dk: int,
    Dv: int,
    dtype: torch.dtype,
    *,
    with_init: bool = True,
    seed: int = 0,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = F.normalize(torch.randn(B, H, T, Dk, device="cuda", dtype=dtype, generator=gen), dim=-1)
    k = F.normalize(torch.randn(B, H, T, Dk, device="cuda", dtype=dtype, generator=gen), dim=-1)
    v = torch.randn(B, H, T, Dv, device="cuda", dtype=dtype, generator=gen)
    g = -torch.rand(B, H, T, device="cuda", dtype=torch.float32, generator=gen) * 0.1
    beta = torch.rand(B, H, T, device="cuda", dtype=torch.float32, generator=gen)
    s0 = torch.randn(B, H, Dk, Dv, device="cuda", dtype=torch.float32, generator=gen) if with_init else None
    return q, k, v, g, beta, s0


def _decode_step_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    is_4d = q.ndim == 4
    q3 = q[:, :, 0] if is_4d else q
    k3 = k[:, :, 0] if is_4d else k
    v3 = v[:, :, 0] if is_4d else v
    a2 = alpha[:, :, 0] if is_4d else alpha
    b2 = beta[:, :, 0] if is_4d else beta
    B, H, Dk = q3.shape
    Dv = v3.shape[-1]
    scale = float(Dk ** -0.5)
    S = torch.zeros(B, H, Dk, Dv, device=q.device, dtype=torch.float32) if state is None else state.float()
    S = S * a2.float().unsqueeze(-1).unsqueeze(-1)
    pred = torch.matmul(k3.float().unsqueeze(-2), S).squeeze(-2)
    err = b2.float().unsqueeze(-1) * (v3.float() - pred)
    S = S + k3.float().unsqueeze(-1) * err.unsqueeze(-2)
    out = (scale * torch.matmul(q3.float().unsqueeze(-2), S).squeeze(-2)).to(v.dtype)
    return (out.unsqueeze(2) if is_4d else out), S


@pytest.mark.parametrize("C", [11, 16, 25, 32, 49, 64])
def test_triton_unit_tril_inv_fwd_bwd(C: int):
    torch.manual_seed(10 + C)
    L_base = (torch.randn(24, C, C, device="cuda", dtype=torch.float32) * 0.15).tril(-1)
    L_ref = L_base.clone().requires_grad_(True)
    L_tri = L_base.clone().requires_grad_(True)

    A_ref = torch.eye(C, device="cuda", dtype=torch.float32) + L_ref.tril(-1)
    eye = torch.eye(C, device="cuda", dtype=torch.float32).expand_as(A_ref)
    inv_ref = torch.linalg.solve_triangular(A_ref, eye, upper=False, unitriangular=True)
    inv_tri = triton_unit_tril_inv(L_tri)

    assert (inv_ref - inv_tri).abs().max().item() < 1e-5

    grad_out = torch.randn_like(inv_ref)
    (g_ref,) = torch.autograd.grad(inv_ref, L_ref, grad_out)
    (g_tri,) = torch.autograd.grad(inv_tri, L_tri, grad_out)
    assert (g_ref - g_tri).abs().max().item() < 1e-4
    # Strictly lower triangular gradient
    assert torch.allclose(g_tri, g_tri.tril(-1))


@pytest.mark.parametrize(
    "dtype,fwd_tol,bwd_tol",
    [
        (torch.float32, 1e-4, 1e-3),
        (torch.float16, 2e-3, 5e-3),
    ],
)
@pytest.mark.parametrize(
    "B,H,T,Dk,Dv,chunk_size,with_init",
    [
        (4, 6, 512, 64, 128, 64, False),
        (4, 6, 512, 64, 128, 64, True),
        (2, 4, 128, 64, 64, 64, True),
        (2, 4, 100, 64, 64, 64, True),
        (2, 4, 20, 64, 64, 64, False),
        (2, 4, 64, 32, 64, 32, True),
    ],
)
def test_gdn_chunk_wy_triton_fwd_bwd(
    B: int,
    H: int,
    T: int,
    Dk: int,
    Dv: int,
    chunk_size: int,
    with_init: bool,
    dtype: torch.dtype,
    fwd_tol: float,
    bwd_tol: float,
):
    q0, k0, v0, g0, b0, s0 = _make_gdn_inputs(B, H, T, Dk, Dv, dtype, with_init=with_init, seed=7)

    def clone_req(t):
        return None if t is None else t.detach().clone().requires_grad_(True)

    q_r, k_r, v_r, g_r, b_r, s_r = map(clone_req, (q0, k0, v0, g0, b0, s0))
    q_t, k_t, v_t, g_t, b_t, s_t = map(clone_req, (q0, k0, v0, g0, b0, s0))

    out_ref, state_ref = gdn_chunk_wy(q_r, k_r, v_r, g_r, b_r, chunk_size=chunk_size, initial_state=s_r)
    out_tri, state_tri = gdn_chunk_wy_triton(q_t, k_t, v_t, g_t, b_t, chunk_size=chunk_size, initial_state=s_t)

    assert out_tri.dtype == out_ref.dtype
    assert state_tri.dtype == state_ref.dtype == torch.float32
    assert (out_ref - out_tri).abs().max().item() < fwd_tol
    assert (state_ref - state_tri).abs().max().item() < fwd_tol

    w_out = torch.randn_like(out_ref, dtype=torch.float32) * 0.1
    w_state = torch.randn_like(state_ref) * 0.1

    loss_ref = (out_ref.float() * w_out).sum() + (state_ref * w_state).sum()
    loss_tri = (out_tri.float() * w_out).sum() + (state_tri * w_state).sum()

    inputs_r = [q_r, k_r, v_r, g_r, b_r] + ([s_r] if with_init else [])
    inputs_t = [q_t, k_t, v_t, g_t, b_t] + ([s_t] if with_init else [])

    grads_ref = torch.autograd.grad(loss_ref, inputs_r)
    grads_tri = torch.autograd.grad(loss_tri, inputs_t)

    for name, gr, gt in zip(["dq", "dk", "dv", "dg", "dbeta", "ds0"], grads_ref, grads_tri):
        diff = (gr - gt).abs().max().item()
        assert diff < bwd_tol, f"{name} max diff {diff:.3e} >= {bwd_tol}"


@pytest.mark.parametrize(
    "dtype,fwd_tol,bwd_tol",
    [
        (torch.float32, 1e-4, 1e-3),
        (torch.bfloat16, 5e-3, 5e-2),
    ],
)
@pytest.mark.parametrize("with_init", [False, True])
def test_gdn_chunk_wy_triton_dk128_dv128_fwd_bwd(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    fwd_tol: float,
    bwd_tol: float,
    with_init: bool,
):
    import counterpoint.operators.gdn_triton as gdn_triton_mod
    import counterpoint.operators.local as local_mod

    B, H, T, Dk, Dv, C = 2, 4, 128, 128, 128, 64
    gen = torch.Generator(device="cuda").manual_seed(42)
    q0 = F.normalize(torch.randn(B, H, T, Dk, device="cuda", dtype=dtype, generator=gen), dim=-1)
    k0 = F.normalize(torch.randn(B, H, T, Dk, device="cuda", dtype=dtype, generator=gen), dim=-1)
    v0 = torch.randn(B, H, T, Dv, device="cuda", dtype=dtype, generator=gen)
    g0 = -torch.rand(B, H, T, device="cuda", dtype=torch.float32, generator=gen) * 0.5
    b0 = 0.05 + 1.9 * torch.rand(B, H, T, device="cuda", dtype=torch.float32, generator=gen)
    s0 = torch.randn(B, H, Dk, Dv, device="cuda", dtype=torch.float32, generator=gen) if with_init else None

    def clone_req(t):
        return None if t is None else t.detach().clone().requires_grad_(True)

    q_r, k_r, v_r, g_r, b_r, s_r = map(clone_req, (q0, k0, v0, g0, b0, s0))
    q_t, k_t, v_t, g_t, b_t, s_t = map(clone_req, (q0, k0, v0, g0, b0, s0))

    out_ref, state_ref = gdn_chunk_wy(q_r, k_r, v_r, g_r, b_r, chunk_size=C, initial_state=s_r)

    # Ensure Triton path is actually executed (no fallback to pure-PyTorch gdn_chunk_wy).
    triton_inv_calls = 0
    orig_inv = gdn_triton_mod.triton_unit_tril_inv

    def _spy_inv(L):
        nonlocal triton_inv_calls
        triton_inv_calls += 1
        return orig_inv(L)

    def _forbid_fallback(*args, **kwargs):
        raise AssertionError("gdn_chunk_wy_triton fell back to pure-PyTorch gdn_chunk_wy")

    monkeypatch.setattr(gdn_triton_mod, "triton_unit_tril_inv", _spy_inv)
    monkeypatch.setattr(local_mod, "gdn_chunk_wy", _forbid_fallback)

    out_tri, state_tri = gdn_chunk_wy_triton(q_t, k_t, v_t, g_t, b_t, chunk_size=C, initial_state=s_t)
    assert triton_inv_calls == 1

    assert out_tri.dtype == out_ref.dtype == dtype
    assert state_tri.dtype == state_ref.dtype == torch.float32
    assert (out_ref - out_tri).abs().max().item() < fwd_tol
    assert (state_ref - state_tri).abs().max().item() < fwd_tol

    w_out = torch.randn(out_ref.shape, device="cuda", dtype=torch.float32, generator=gen) * 0.1
    w_state = torch.randn(state_ref.shape, device="cuda", dtype=torch.float32, generator=gen) * 0.1
    loss_ref = (out_ref.float() * w_out).sum() + (state_ref * w_state).sum()
    loss_tri = (out_tri.float() * w_out).sum() + (state_tri * w_state).sum()

    inputs_r = [q_r, k_r, v_r, g_r, b_r] + ([s_r] if with_init else [])
    inputs_t = [q_t, k_t, v_t, g_t, b_t] + ([s_t] if with_init else [])
    grads_ref = torch.autograd.grad(loss_ref, inputs_r)
    grads_tri = torch.autograd.grad(loss_tri, inputs_t)

    for name, gr, gt in zip(["dq", "dk", "dv", "dg", "dbeta", "ds0"], grads_ref, grads_tri):
        diff = (gr - gt).abs().max().item()
        assert diff < bwd_tol, f"{name} max diff {diff:.3e} >= {bwd_tol}"


def test_gdn_chunk_wy_triton_noncontiguous_and_fallbacks():
    # Non-contiguous [B, T, H, D].transpose(1, 2) inputs as produced by GatedDeltaNetOp
    B, H, T, Dk, Dv = 2, 6, 96, 64, 128
    q = F.normalize(torch.randn(B, T, H, Dk, device="cuda", dtype=torch.float16), dim=-1).transpose(1, 2)
    k = F.normalize(torch.randn(B, T, H, Dk, device="cuda", dtype=torch.float16), dim=-1).transpose(1, 2)
    v = torch.randn(B, T, H, Dv, device="cuda", dtype=torch.float16).transpose(1, 2)
    g = (-torch.rand(B, T, H, device="cuda", dtype=torch.float32) * 0.1).transpose(1, 2)
    beta = torch.rand(B, T, H, device="cuda", dtype=torch.float32).transpose(1, 2)

    o_ref, s_ref = gdn_chunk_wy(q, k, v, g, beta, chunk_size=64)
    o_tri, s_tri = gdn_chunk_wy_triton(q, k, v, g, beta, chunk_size=64)
    assert (o_ref - o_tri).abs().max().item() < 2e-3
    assert (s_ref - s_tri).abs().max().item() < 2e-3

    # C > 64 fallback
    o_fb_ref, s_fb_ref = gdn_chunk_wy(q, k, v, g, beta, chunk_size=128)
    o_fb_tri, s_fb_tri = gdn_chunk_wy_triton(q, k, v, g, beta, chunk_size=128)
    assert torch.equal(o_fb_ref, o_fb_tri)
    assert torch.equal(s_fb_ref, s_fb_tri)

    # CPU fallback
    o_cpu_ref, s_cpu_ref = gdn_chunk_wy(q.cpu().float(), k.cpu().float(), v.cpu().float(), g.cpu(), beta.cpu())
    o_cpu_tri, s_cpu_tri = gdn_chunk_wy_triton(q.cpu().float(), k.cpu().float(), v.cpu().float(), g.cpu(), beta.cpu())
    assert torch.equal(o_cpu_ref, o_cpu_tri)
    assert torch.equal(s_cpu_ref, s_cpu_tri)


@pytest.mark.parametrize("B", [1, 4])
@pytest.mark.parametrize("Dv", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("with_init", [False, True])
@pytest.mark.parametrize("is_4d", [True, False])
def test_gdn_decode_step_triton(B: int, Dv: int, dtype: torch.dtype, with_init: bool, is_4d: bool):
    torch.manual_seed(123)
    H, Dk = 6, 64
    q = F.normalize(torch.randn(B, H, 1, Dk, device="cuda", dtype=dtype), dim=-1)
    k = F.normalize(torch.randn(B, H, 1, Dk, device="cuda", dtype=dtype), dim=-1)
    v = torch.randn(B, H, 1, Dv, device="cuda", dtype=dtype)
    alpha = torch.rand(B, H, 1, device="cuda", dtype=torch.float32)
    beta = torch.rand(B, H, 1, device="cuda", dtype=torch.float32)
    state = torch.randn(B, H, Dk, Dv, device="cuda", dtype=torch.float32) if with_init else None

    if not is_4d:
        q, k, v = q.squeeze(2), k.squeeze(2), v.squeeze(2)
        alpha, beta = alpha.squeeze(2), beta.squeeze(2)

    o_ref, s_ref = _decode_step_ref(q, k, v, alpha, beta, state)
    o_tri, s_tri = gdn_decode_step_triton(q, k, v, alpha, beta, state)

    assert o_tri.shape == o_ref.shape
    assert o_tri.dtype == v.dtype
    assert s_tri.shape == (B, H, Dk, Dv)
    assert s_tri.dtype == torch.float32

    tol = 1e-4 if dtype == torch.float32 else 1e-3
    assert (o_ref - o_tri).abs().max().item() < tol
    assert (s_ref - s_tri).abs().max().item() < 1e-5
