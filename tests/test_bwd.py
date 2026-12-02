"""Backward-pass correctness, determinism, and training tests for ``fa4_amd`` on gfx1201.

Verifies ``dQ``, ``dK``, ``dV`` (and ``dsink``) against FP32 PyTorch SDPA ``MATH``
autograd and FP32 eager autograd using FlashAttention's dual-reference error criterion
(``max_err <= mult * lp_ref_err + atol``).
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")


def _require_gfx1201() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("ROCm/CUDA GPU required")
    arch = torch.cuda.get_device_properties(0).gcnArchName.lower().split(":")[0]
    if not arch.startswith("gfx1201"):
        pytest.skip(f"gfx1201 GPU required, got {arch!r}")
    return torch.device("cuda", 0)


def _sdpa_math_fwd_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
    compute_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference fwd+bwd using PyTorch SDPA MATH backend (BSHD)."""
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    qr = q.detach().to(compute_dtype).requires_grad_(True)
    kr = k.detach().to(compute_dtype).requires_grad_(True)
    vr = v.detach().to(compute_dtype).requires_grad_(True)
    enable_gqa = qr.shape[2] != kr.shape[2]

    with sdpa_kernel([SDPBackend.MATH]):
        out = F.scaled_dot_product_attention(
            qr.transpose(1, 2),
            kr.transpose(1, 2),
            vr.transpose(1, 2),
            is_causal=causal,
            scale=softmax_scale,
            enable_gqa=enable_gqa,
        ).transpose(1, 2)
    out.backward(dout.detach().to(compute_dtype))
    return out.detach(), qr.grad.detach(), kr.grad.detach(), vr.grad.detach()


def _eager_fwd_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
    window_size: tuple[int | None, int | None] = (None, None),
    softcap: float = 0.0,
    learnable_sink: torch.Tensor | None = None,
    dlse: torch.Tensor | None = None,
    score_mod_torch=None,
    mask_mod_torch=None,
    compute_dtype: torch.dtype = torch.float32,
):
    """Exact eager fwd+bwd reference supporting all Phase 1–3 features."""
    b, sq, hq, d_qk = q.shape
    _, sk, hkv, d_v = v.shape[0], k.shape[1], k.shape[2], v.shape[3]
    group = hq // hkv
    scale = (1.0 / math.sqrt(d_qk)) if softmax_scale is None else float(softmax_scale)

    qr = q.detach().to(compute_dtype).requires_grad_(True)
    kr = k.detach().to(compute_dtype).requires_grad_(True)
    vr = v.detach().to(compute_dtype).requires_grad_(True)
    sink_r = (
        learnable_sink.detach().to(torch.float32).requires_grad_(True)
        if learnable_sink is not None
        else None
    )

    qf = qr.transpose(1, 2)  # [B, Hq, Sq, D_qk]
    kf = kr.transpose(1, 2)
    vf = vr.transpose(1, 2)
    if group > 1:
        kf = kf.repeat_interleave(group, dim=1)
        vf = vf.repeat_interleave(group, dim=1)

    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    if score_mod_torch is not None:
        scores = score_mod_torch(scores)
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)

    w_left, w_right = window_size
    if w_left is not None and w_left < 0:
        w_left = None
    if w_right is not None and w_right < 0:
        w_right = None
    if causal:
        w_right = 0 if w_right is None else min(w_right, 0)

    mask = torch.zeros((b, hq, sq, sk), dtype=torch.bool, device=q.device)
    if w_left is not None or w_right is not None:
        q_idx = torch.arange(sq, device=q.device)[:, None]
        k_idx = torch.arange(sk, device=q.device)[None, :]
        diag = q_idx + (sk - sq)
        win_mask = torch.zeros((sq, sk), dtype=torch.bool, device=q.device)
        if w_right is not None:
            win_mask |= k_idx > (diag + w_right)
        if w_left is not None:
            win_mask |= k_idx < (diag - w_left)
        mask |= win_mask[None, None, :, :]
    if mask_mod_torch is not None:
        mask |= ~mask_mod_torch(b, hq, sq, sk)

    if mask.any():
        scores = scores.masked_fill(mask, float("-inf"))

    scores_f = scores.float()
    if sink_r is not None:
        s_exp = sink_r.view(1, hq, 1, 1).expand(b, hq, sq, 1)
        scores_aug = torch.cat([scores_f, s_exp], dim=-1)
        lse = torch.logsumexp(scores_aug, dim=-1)
        # Safe softmax that avoids 0*inf NaN gradients on all-masked rows
        all_masked = torch.isinf(lse) & (lse < 0)
        safe_scores = torch.where(all_masked.unsqueeze(-1), torch.zeros_like(scores_aug), scores_aug)
        probs_aug = torch.softmax(safe_scores, dim=-1)
        probs = torch.where(all_masked.unsqueeze(-1), torch.zeros_like(probs_aug[..., :-1]), probs_aug[..., :-1])
    else:
        lse = torch.logsumexp(scores_f, dim=-1)
        all_masked = torch.isinf(lse) & (lse < 0)
        safe_scores = torch.where(all_masked.unsqueeze(-1), torch.zeros_like(scores_f), scores_f)
        probs = torch.softmax(safe_scores, dim=-1)
        probs = torch.where(all_masked.unsqueeze(-1), torch.zeros_like(probs), probs)

    out = torch.matmul(probs.to(compute_dtype), vf).transpose(1, 2)
    loss = (out.float() * dout.detach().float()).sum()
    if dlse is not None:
        loss = loss + (torch.where(all_masked, torch.zeros_like(lse), lse) * dlse.detach().float()).sum()
    loss.backward()

    return (
        out.detach(),
        qr.grad.detach(),
        kr.grad.detach(),
        vr.grad.detach(),
        sink_r.grad.detach() if sink_r is not None else None,
    )


def assert_grad_close_fa4(
    grad: torch.Tensor,
    ref_fp32: torch.Tensor,
    ref_lp: torch.Tensor,
    *,
    dtype: torch.dtype,
    name: str = "grad",
    atol_scale: float = 1.0,
) -> None:
    """Verify backward gradient against FP32 reference using FlashAttention's criterion."""
    assert grad.shape == ref_fp32.shape, f"{name} shape mismatch: {grad.shape} vs {ref_fp32.shape}"
    assert grad.dtype == dtype, f"{name} dtype mismatch: {grad.dtype} vs {dtype}"
    assert torch.isfinite(grad).all(), f"{name} contains NaN or Inf"

    g_f = grad.float()
    r_f = ref_fp32.float()
    lp_f = ref_lp.float()

    max_err = (g_f - r_f).abs().max().item()
    lp_err = (lp_f - r_f).abs().max().item()
    # FA4 backward dual-reference tolerance: 3x low-precision ref error + dtype-scaled floor.
    base_atol = (2.5e-2 if dtype == torch.bfloat16 else 4e-3) * atol_scale
    bound = max(3.0 * lp_err + base_atol, base_atol)
    assert max_err <= bound, (
        f"{name} max_err={max_err:.5e} > bound={bound:.5e} "
        f"(lp_ref_err={lp_err:.5e}, base_atol={base_atol:.5e}, "
        f"ref_max={r_f.abs().max().item():.4e})"
    )


# ------------------------------------------------------------------------------
# 1. Core Backward Verification vs PyTorch SDPA MATH Autograd
# ------------------------------------------------------------------------------


@pytest.mark.fa4
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [64, 80, 96, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("deterministic", [True, False])
def test_bwd_core_mha_vs_sdpa_math(
    dtype: torch.dtype,
    head_dim: int,
    causal: bool,
    deterministic: bool,
) -> None:
    """Verify autograd dQ/dK/dV vs FP32 SDPA MATH across dtypes, head dims, causal, det/fused."""
    device = _require_gfx1201()
    from fa4_amd import flash_attn_func

    torch.manual_seed(100 + head_dim + int(causal) * 7 + int(deterministic) * 3)
    b, sq, h = 2, 137, 4
    q = torch.randn(b, sq, h, head_dim, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(b, sq, h, head_dim, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(b, sq, h, head_dim, device=device, dtype=dtype, requires_grad=True)
    dout = torch.randn(b, sq, h, head_dim, device=device, dtype=dtype)

    out, lse = flash_attn_func(q, k, v, causal=causal, deterministic=deterministic)
    assert lse is None
    out.backward(dout)

    _, dq_fp32, dk_fp32, dv_fp32 = _sdpa_math_fwd_bwd(q, k, v, dout, causal=causal, compute_dtype=torch.float32)
    _, dq_lp, dk_lp, dv_lp = _sdpa_math_fwd_bwd(q, k, v, dout, causal=causal, compute_dtype=dtype)

    assert_grad_close_fa4(q.grad, dq_fp32, dq_lp, dtype=dtype, name="dQ")
    assert_grad_close_fa4(k.grad, dk_fp32, dk_lp, dtype=dtype, name="dK")
    assert_grad_close_fa4(v.grad, dv_fp32, dv_lp, dtype=dtype, name="dV")


@pytest.mark.fa4
@pytest.mark.parametrize("hq,hkv", [(8, 2), (16, 4), (8, 1)])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("deterministic", [True, False])
def test_bwd_gqa_mqa_vs_sdpa_math(
    hq: int,
    hkv: int,
    causal: bool,
    deterministic: bool,
) -> None:
    """Verify GQA and MQA backward gradients (dK/dV summed across Q-head groups)."""
    device = _require_gfx1201()
    from fa4_amd import flash_attn_func

    torch.manual_seed(200 + hq * 10 + hkv + int(causal))
    dtype = torch.bfloat16
    b, sq, d = 2, 193, 128
    q = torch.randn(b, sq, hq, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(b, sq, hkv, d, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(b, sq, hkv, d, device=device, dtype=dtype, requires_grad=True)
    dout = torch.randn(b, sq, hq, d, device=device, dtype=dtype)

    out, _ = flash_attn_func(q, k, v, causal=causal, deterministic=deterministic)
    out.backward(dout)

    _, dq_fp32, dk_fp32, dv_fp32 = _sdpa_math_fwd_bwd(q, k, v, dout, causal=causal, compute_dtype=torch.float32)
    _, dq_lp, dk_lp, dv_lp = _sdpa_math_fwd_bwd(q, k, v, dout, causal=causal, compute_dtype=dtype)

    assert_grad_close_fa4(q.grad, dq_fp32, dq_lp, dtype=dtype, name="dQ")
    assert_grad_close_fa4(k.grad, dk_fp32, dk_lp, dtype=dtype, name="dK")
    assert_grad_close_fa4(v.grad, dv_fp32, dv_lp, dtype=dtype, name="dV")


@pytest.mark.fa4
@pytest.mark.parametrize("sq,sk", [(1, 1), (7, 13), (37, 113), (151, 97), (257, 509)])
@pytest.mark.parametrize("causal", [False, True])
def test_bwd_unaligned_and_cross_attention(sq: int, sk: int, causal: bool) -> None:
    """Verify short, unaligned, and cross-attention (Sq != Sk, bottom-right causal) backward."""
    device = _require_gfx1201()
    from fa4_amd import flash_attn_func

    torch.manual_seed(300 + sq + sk)
    dtype = torch.bfloat16
    b, hq, hkv, d = 2, 4, 2, 128

    for det in (True, False):
        q = torch.randn(b, sq, hq, d, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(b, sk, hkv, d, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn(b, sk, hkv, d, device=device, dtype=dtype, requires_grad=True)
        dout = torch.randn(b, sq, hq, d, device=device, dtype=dtype)

        out, _ = flash_attn_func(q, k, v, causal=causal, deterministic=det)
        out.backward(dout)

        _, dq_fp32, dk_fp32, dv_fp32, _ = _eager_fwd_bwd(
            q, k, v, dout, causal=causal, compute_dtype=torch.float32
        )
        _, dq_lp, dk_lp, dv_lp, _ = _eager_fwd_bwd(
            q, k, v, dout, causal=causal, compute_dtype=dtype
        )

        assert_grad_close_fa4(q.grad, dq_fp32, dq_lp, dtype=dtype, name=f"dQ(det={det})")
        assert_grad_close_fa4(k.grad, dk_fp32, dk_lp, dtype=dtype, name=f"dK(det={det})")
        assert_grad_close_fa4(v.grad, dv_fp32, dv_lp, dtype=dtype, name=f"dV(det={det})")


@pytest.mark.fa4
@pytest.mark.parametrize("d_qk,d_v", [(128, 64), (192, 128), (256, 256)])
@pytest.mark.parametrize("causal", [False, True])
def test_bwd_large_and_asymmetric_head_dims(d_qk: int, d_v: int, causal: bool) -> None:
    """Verify asymmetric D_qk != D_v (including MLA 192/128) and D=256 backward."""
    device = _require_gfx1201()
    from fa4_amd import flash_attn_func

    torch.manual_seed(400 + d_qk + d_v)
    dtype = torch.bfloat16
    b, sq, sk, hq, hkv = 2, 113, 129, 4, 2
    q = torch.randn(b, sq, hq, d_qk, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(b, sk, hkv, d_qk, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(b, sk, hkv, d_v, device=device, dtype=dtype, requires_grad=True)
    dout = torch.randn(b, sq, hq, d_v, device=device, dtype=dtype)

    out, _ = flash_attn_func(q, k, v, causal=causal, deterministic=False)
    out.backward(dout)

    _, dq_fp32, dk_fp32, dv_fp32, _ = _eager_fwd_bwd(
        q, k, v, dout, causal=causal, compute_dtype=torch.float32
    )
    _, dq_lp, dk_lp, dv_lp, _ = _eager_fwd_bwd(
        q, k, v, dout, causal=causal, compute_dtype=dtype
    )

    assert_grad_close_fa4(q.grad, dq_fp32, dq_lp, dtype=dtype, name="dQ")
    assert_grad_close_fa4(k.grad, dk_fp32, dk_lp, dtype=dtype, name="dK")
    assert_grad_close_fa4(v.grad, dv_fp32, dv_lp, dtype=dtype, name="dV")


# ------------------------------------------------------------------------------
# 2. Extended Features: Window, Softcap, Learnable Sink, Score/Mask Mod, dLSE
# ------------------------------------------------------------------------------


@pytest.mark.fa4
@pytest.mark.parametrize(
    "window_size,causal",
    [
        ((32, 0), True),
        ((47, 19), False),
        ((0, 0), False),
        ((None, 24), False),
        ((16, -1), False),
    ],
)
@pytest.mark.parametrize("deterministic", [True, False])
def test_bwd_sliding_window(
    window_size: tuple[int | None, int | None],
    causal: bool,
    deterministic: bool,
) -> None:
    """Verify sliding-window backward including tight local windows."""
    device = _require_gfx1201()
    from fa4_amd import flash_attn_func

    torch.manual_seed(500 + int(causal))
    dtype = torch.bfloat16
    b, sq, sk, hq, hkv, d = 2, 137, 137, 4, 2, 128
    q = torch.randn(b, sq, hq, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(b, sk, hkv, d, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(b, sk, hkv, d, device=device, dtype=dtype, requires_grad=True)
    dout = torch.randn(b, sq, hq, d, device=device, dtype=dtype)

    out, _ = flash_attn_func(
        q, k, v, causal=causal, window_size=window_size, deterministic=deterministic
    )
    out.backward(dout)

    _, dq_fp32, dk_fp32, dv_fp32, _ = _eager_fwd_bwd(
        q, k, v, dout, causal=causal, window_size=window_size, compute_dtype=torch.float32
    )
    _, dq_lp, dk_lp, dv_lp, _ = _eager_fwd_bwd(
        q, k, v, dout, causal=causal, window_size=window_size, compute_dtype=dtype
    )

    assert_grad_close_fa4(q.grad, dq_fp32, dq_lp, dtype=dtype, name="dQ")
    assert_grad_close_fa4(k.grad, dk_fp32, dk_lp, dtype=dtype, name="dK")
    assert_grad_close_fa4(v.grad, dv_fp32, dv_lp, dtype=dtype, name="dV")


@pytest.mark.fa4
@pytest.mark.parametrize("softcap", [30.0, 50.0])
@pytest.mark.parametrize("deterministic", [True, False])
def test_bwd_softcap(softcap: float, deterministic: bool) -> None:
    """Verify softcap backward (1 - tanh^2 chain rule) on causal GQA."""
    device = _require_gfx1201()
    from fa4_amd import flash_attn_func

    torch.manual_seed(600 + int(softcap))
    dtype = torch.bfloat16
    b, sq, hq, hkv, d = 2, 137, 8, 2, 128
    q = torch.randn(b, sq, hq, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(b, sq, hkv, d, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(b, sq, hkv, d, device=device, dtype=dtype, requires_grad=True)
    dout = torch.randn(b, sq, hq, d, device=device, dtype=dtype)

    out, _ = flash_attn_func(
        q, k, v, causal=True, softcap=softcap, deterministic=deterministic
    )
    out.backward(dout)

    _, dq_fp32, dk_fp32, dv_fp32, _ = _eager_fwd_bwd(
        q, k, v, dout, causal=True, softcap=softcap, compute_dtype=torch.float32
    )
    _, dq_lp, dk_lp, dv_lp, _ = _eager_fwd_bwd(
        q, k, v, dout, causal=True, softcap=softcap, compute_dtype=dtype
    )

    assert_grad_close_fa4(q.grad, dq_fp32, dq_lp, dtype=dtype, name="dQ")
    assert_grad_close_fa4(k.grad, dk_fp32, dk_lp, dtype=dtype, name="dK")
    assert_grad_close_fa4(v.grad, dv_fp32, dv_lp, dtype=dtype, name="dV")


@pytest.mark.fa4
@pytest.mark.parametrize("sink_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("deterministic", [True, False])
def test_bwd_learnable_sink_and_dlse(
    sink_dtype: torch.dtype, deterministic: bool
) -> None:
    """Verify dQ, dK, dV, and dsink gradients (including return_lse + dLSE path)."""
    device = _require_gfx1201()
    from fa4_amd import flash_attn_func

    torch.manual_seed(700 + int(deterministic))
    dtype = torch.bfloat16
    b, sq, hq, hkv, d = 2, 137, 8, 2, 128
    q = torch.randn(b, sq, hq, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(b, sq, hkv, d, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(b, sq, hkv, d, device=device, dtype=dtype, requires_grad=True)
    sink = torch.randn(hq, device=device, dtype=sink_dtype, requires_grad=True)
    dout = torch.randn(b, sq, hq, d, device=device, dtype=dtype)
    dlse = torch.randn(b, hq, sq, device=device, dtype=torch.float32) * 0.1

    out, lse = flash_attn_func(
        q,
        k,
        v,
        causal=True,
        learnable_sink=sink,
        return_lse=True,
        deterministic=deterministic,
    )
    loss = (out.float() * dout.float()).sum() + (lse * dlse).sum()
    loss.backward()

    _, dq_fp32, dk_fp32, dv_fp32, dsink_fp32 = _eager_fwd_bwd(
        q,
        k,
        v,
        dout,
        causal=True,
        learnable_sink=sink,
        dlse=dlse,
        compute_dtype=torch.float32,
    )
    _, dq_lp, dk_lp, dv_lp, dsink_lp = _eager_fwd_bwd(
        q,
        k,
        v,
        dout,
        causal=True,
        learnable_sink=sink,
        dlse=dlse,
        compute_dtype=dtype,
    )

    assert_grad_close_fa4(q.grad, dq_fp32, dq_lp, dtype=dtype, name="dQ")
    assert_grad_close_fa4(k.grad, dk_fp32, dk_lp, dtype=dtype, name="dK")
    assert_grad_close_fa4(v.grad, dv_fp32, dv_lp, dtype=dtype, name="dV")
    assert sink.grad is not None and sink.grad.dtype == sink_dtype
    dsink_err = (sink.grad.float() - dsink_fp32.float()).abs().max().item()
    dsink_lp_err = (dsink_lp.float() - dsink_fp32.float()).abs().max().item()
    dsink_atol = 5e-2 if sink_dtype == torch.bfloat16 else 1e-2
    assert dsink_err <= max(3.0 * dsink_lp_err + dsink_atol, dsink_atol), (
        f"dsink err {dsink_err:.4e} vs lp_err {dsink_lp_err:.4e}"
    )


@pytest.mark.fa4
@pytest.mark.parametrize("deterministic", [True, False])
def test_bwd_score_mod_and_mask_mod(deterministic: bool) -> None:
    """Verify FlexAttention score_mod + score_mod_bwd + mask_mod with aux_tensors/aux_scalars."""
    device = _require_gfx1201()
    import flydsl.expr as fx
    from fa4_amd import flash_attn_func

    torch.manual_seed(800 + int(deterministic))
    dtype = torch.bfloat16
    b, sq, sk, h, d = 2, 97, 113, 4, 64
    q = torch.randn(b, sq, h, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(b, sk, h, d, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(b, sk, h, d, device=device, dtype=dtype, requires_grad=True)
    dout = torch.randn(b, sq, h, d, device=device, dtype=dtype)
    head_slopes = torch.tensor([0.5, 0.75, 1.25, 1.5], device=device, dtype=torch.float32)

    # Nonlinear score_mod: s_out = slope[h] * s + alpha * s^2
    # Derivative w.r.t. s: slope[h] + 2 * alpha * s
    alpha = 0.05

    def score_mod(score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
        slope = aux_tensors[0][h_idx]
        a = aux_scalars[0]
        return slope * score + a * score * score

    def score_mod_bwd(grad, score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
        slope = aux_tensors[0][h_idx]
        a = aux_scalars[0]
        return grad * (slope + fx.Float32(2.0) * a * score)

    def mask_mod(b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
        # Attend only when kv_idx <= q_idx + 20 and (kv_idx % 2 == 0 or q_idx >= 10)
        return (kv_idx <= q_idx + fx.Int32(20)) & (
            ((kv_idx & fx.Int32(1)) == fx.Int32(0)) | (q_idx >= fx.Int32(10))
        )

    out, _ = flash_attn_func(
        q,
        k,
        v,
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        aux_tensors=[head_slopes],
        aux_scalars=(alpha,),
        deterministic=deterministic,
    )
    out.backward(dout)

    def score_mod_torch(s):
        sl = head_slopes.view(1, h, 1, 1)
        return sl * s + alpha * s * s

    def mask_mod_torch(bb, hh, ssq, ssk):
        qi = torch.arange(ssq, device=device)[:, None]
        ki = torch.arange(ssk, device=device)[None, :]
        m = (ki <= qi + 20) & (((ki & 1) == 0) | (qi >= 10))
        return m[None, None, :, :].expand(bb, hh, ssq, ssk)

    _, dq_fp32, dk_fp32, dv_fp32, _ = _eager_fwd_bwd(
        q,
        k,
        v,
        dout,
        score_mod_torch=score_mod_torch,
        mask_mod_torch=mask_mod_torch,
        compute_dtype=torch.float32,
    )
    _, dq_lp, dk_lp, dv_lp, _ = _eager_fwd_bwd(
        q,
        k,
        v,
        dout,
        score_mod_torch=score_mod_torch,
        mask_mod_torch=mask_mod_torch,
        compute_dtype=dtype,
    )

    assert_grad_close_fa4(q.grad, dq_fp32, dq_lp, dtype=dtype, name="dQ")
    assert_grad_close_fa4(k.grad, dk_fp32, dk_lp, dtype=dtype, name="dK")
    assert_grad_close_fa4(v.grad, dv_fp32, dv_lp, dtype=dtype, name="dV")


@pytest.mark.fa4
@pytest.mark.parametrize("deterministic", [True, False])
def test_bwd_all_masked_rows_no_nan(deterministic: bool) -> None:
    """Rows where every key is masked (LSE == -inf) must produce exact 0.0 grads, never NaN."""
    device = _require_gfx1201()
    from fa4_amd import flash_attn_func

    torch.manual_seed(900)
    dtype = torch.bfloat16
    # Cross-attention Sq=64, Sk=32 with bottom-right causal -> q in [0..31] have all keys masked!
    q = torch.randn(1, 64, 4, 64, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(1, 32, 2, 64, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(1, 32, 2, 64, device=device, dtype=dtype, requires_grad=True)
    dout = torch.randn(1, 64, 4, 64, device=device, dtype=dtype)

    out, _ = flash_attn_func(q, k, v, causal=True, deterministic=deterministic)
    out.backward(dout)

    assert torch.isfinite(q.grad).all()
    assert torch.isfinite(k.grad).all()
    assert torch.isfinite(v.grad).all()
    assert (q.grad[:, :32] == 0.0).all(), "All-masked query rows must have exact zero dQ"

    _, dq_fp32, dk_fp32, dv_fp32, _ = _eager_fwd_bwd(
        q, k, v, dout, causal=True, compute_dtype=torch.float32
    )
    _, dq_lp, dk_lp, dv_lp, _ = _eager_fwd_bwd(
        q, k, v, dout, causal=True, compute_dtype=dtype
    )
    assert_grad_close_fa4(q.grad, dq_fp32, dq_lp, dtype=dtype, name="dQ")
    assert_grad_close_fa4(k.grad, dk_fp32, dk_lp, dtype=dtype, name="dK")
    assert_grad_close_fa4(v.grad, dv_fp32, dv_lp, dtype=dtype, name="dV")


# ------------------------------------------------------------------------------
# 3. Varlen (Packed THD + seqused + zero-length sequences) Backward
# ------------------------------------------------------------------------------


@pytest.mark.fa4
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("deterministic", [True, False])
def test_bwd_varlen_packed_with_zero_len_and_sink(
    causal: bool, deterministic: bool
) -> None:
    """Verify packed THD flash_attn_varlen_func autograd with zero-length seqs & learnable_sink."""
    device = _require_gfx1201()
    from fa4_amd import flash_attn_varlen_func

    torch.manual_seed(1000 + int(causal))
    dtype = torch.bfloat16
    seq_lens_q = [73, 0, 141, 19]
    seq_lens_k = [85, 0, 141, 31]
    hq, hkv, d = 8, 2, 128

    cu_q = torch.tensor([0, 73, 73, 214, 233], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, 85, 85, 226, 257], dtype=torch.int32, device=device)

    q_pack = torch.randn(sum(seq_lens_q), hq, d, device=device, dtype=dtype, requires_grad=True)
    k_pack = torch.randn(sum(seq_lens_k), hkv, d, device=device, dtype=dtype, requires_grad=True)
    v_pack = torch.randn(sum(seq_lens_k), hkv, d, device=device, dtype=dtype, requires_grad=True)
    sink = torch.randn(hq, device=device, dtype=torch.float32, requires_grad=True)
    do_pack = torch.randn(sum(seq_lens_q), hq, d, device=device, dtype=dtype)

    out, _ = flash_attn_varlen_func(
        q_pack,
        k_pack,
        v_pack,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max(seq_lens_q),
        max_seqlen_k=max(seq_lens_k),
        causal=causal,
        learnable_sink=sink,
        deterministic=deterministic,
    )
    out.backward(do_pack)

    # Compare each non-empty sequence independently against FP32 eager autograd.
    dsink_fp32_sum = torch.zeros_like(sink)
    dsink_lp_sum = torch.zeros_like(sink)
    for bi, (sq, sk) in enumerate(zip(seq_lens_q, seq_lens_k)):
        if sq == 0 or sk == 0:
            continue
        qs, qe = cu_q[bi].item(), cu_q[bi + 1].item()
        ks, ke = cu_k[bi].item(), cu_k[bi + 1].item()
        _, dq_f, dk_f, dv_f, ds_f = _eager_fwd_bwd(
            q_pack[qs:qe].unsqueeze(0),
            k_pack[ks:ke].unsqueeze(0),
            v_pack[ks:ke].unsqueeze(0),
            do_pack[qs:qe].unsqueeze(0),
            causal=causal,
            learnable_sink=sink,
            compute_dtype=torch.float32,
        )
        _, dq_l, dk_l, dv_l, ds_l = _eager_fwd_bwd(
            q_pack[qs:qe].unsqueeze(0),
            k_pack[ks:ke].unsqueeze(0),
            v_pack[ks:ke].unsqueeze(0),
            do_pack[qs:qe].unsqueeze(0),
            causal=causal,
            learnable_sink=sink,
            compute_dtype=dtype,
        )
        assert_grad_close_fa4(q_pack.grad[qs:qe], dq_f[0], dq_l[0], dtype=dtype, name=f"dQ[{bi}]")
        assert_grad_close_fa4(k_pack.grad[ks:ke], dk_f[0], dk_l[0], dtype=dtype, name=f"dK[{bi}]")
        assert_grad_close_fa4(v_pack.grad[ks:ke], dv_f[0], dv_l[0], dtype=dtype, name=f"dV[{bi}]")
        dsink_fp32_sum += ds_f
        dsink_lp_sum += ds_l

    dsink_err = (sink.grad - dsink_fp32_sum).abs().max().item()
    dsink_lp_err = (dsink_lp_sum - dsink_fp32_sum).abs().max().item()
    assert dsink_err <= max(3.0 * dsink_lp_err + 1e-2, 1e-2)


@pytest.mark.fa4
@pytest.mark.parametrize("deterministic", [True, False])
def test_bwd_varlen_seqused_tail_zeroing(deterministic: bool) -> None:
    """Inactive tail tokens beyond seqused_q / seqused_k must get exact zero gradients."""
    device = _require_gfx1201()
    from fa4_amd import flash_attn_varlen_func

    torch.manual_seed(1100)
    dtype = torch.bfloat16
    b, sq, sk, hq, hkv, d = 2, 96, 96, 4, 2, 64
    su_q = torch.tensor([53, 0], dtype=torch.int32, device=device)
    su_k = torch.tensor([61, 40], dtype=torch.int32, device=device)

    q = torch.randn(b, sq, hq, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(b, sk, hkv, d, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(b, sk, hkv, d, device=device, dtype=dtype, requires_grad=True)
    dout = torch.randn(b, sq, hq, d, device=device, dtype=dtype)

    out, _ = flash_attn_varlen_func(
        q,
        k,
        v,
        seqused_q=su_q,
        seqused_k=su_k,
        causal=True,
        deterministic=deterministic,
    )
    out.backward(dout)

    # Batch 0 active slice [0:53] / [0:61] must match exact ref; tail must be exact 0.0.
    assert (q.grad[0, 53:] == 0.0).all()
    assert (k.grad[0, 61:] == 0.0).all()
    assert (v.grad[0, 61:] == 0.0).all()
    # Batch 1 has seqused_q=0 -> entire batch 1 grads must be exact 0.0.
    assert (q.grad[1] == 0.0).all()
    assert (k.grad[1] == 0.0).all()
    assert (v.grad[1] == 0.0).all()

    _, dq_f, dk_f, dv_f, _ = _eager_fwd_bwd(
        q[0:1, :53], k[0:1, :61], v[0:1, :61], dout[0:1, :53], causal=True, compute_dtype=torch.float32
    )
    _, dq_l, dk_l, dv_l, _ = _eager_fwd_bwd(
        q[0:1, :53], k[0:1, :61], v[0:1, :61], dout[0:1, :53], causal=True, compute_dtype=dtype
    )
    assert_grad_close_fa4(q.grad[0:1, :53], dq_f, dq_l, dtype=dtype, name="dQ[0]")
    assert_grad_close_fa4(k.grad[0:1, :61], dk_f, dk_l, dtype=dtype, name="dK[0]")
    assert_grad_close_fa4(v.grad[0:1, :61], dv_f, dv_l, dtype=dtype, name="dV[0]")


# ------------------------------------------------------------------------------
# 4. Bitwise Determinism (10 Consecutive Runs)
# ------------------------------------------------------------------------------


@pytest.mark.fa4
@pytest.mark.parametrize("head_dim", [64, 128])
def test_bwd_bitwise_determinism_10_runs(head_dim: int) -> None:
    """``deterministic=True`` must produce bitwise-identical dQ, dK, dV, dsink over 10 runs."""
    device = _require_gfx1201()
    from fa4_amd import flash_attn_func

    torch.manual_seed(1234 + head_dim)
    dtype = torch.bfloat16
    b, sq, hq, hkv = 2, 512, 8, 2
    q0 = torch.randn(b, sq, hq, head_dim, device=device, dtype=dtype)
    k0 = torch.randn(b, sq, hkv, head_dim, device=device, dtype=dtype)
    v0 = torch.randn(b, sq, hkv, head_dim, device=device, dtype=dtype)
    s0 = torch.randn(hq, device=device, dtype=torch.float32)
    dout = torch.randn(b, sq, hq, head_dim, device=device, dtype=dtype)

    ref_grads = None
    for run in range(10):
        q = q0.clone().requires_grad_(True)
        k = k0.clone().requires_grad_(True)
        v = v0.clone().requires_grad_(True)
        s = s0.clone().requires_grad_(True)
        out, _ = flash_attn_func(q, k, v, causal=True, learnable_sink=s, deterministic=True)
        out.backward(dout)
        cur = (q.grad.detach(), k.grad.detach(), v.grad.detach(), s.grad.detach())
        if ref_grads is None:
            ref_grads = cur
        else:
            for name, g_cur, g_ref in zip(("dQ", "dK", "dV", "dsink"), cur, ref_grads):
                assert torch.equal(g_cur, g_ref), f"{name} differed on run {run}"


# ------------------------------------------------------------------------------
# 5. End-to-End Mini-Transformer Training Step Stability
# ------------------------------------------------------------------------------


@pytest.mark.fa4
@pytest.mark.parametrize("deterministic", [True, False])
def test_bwd_mini_transformer_training_loop(deterministic: bool) -> None:
    """Run a 2-layer causal GQA mini-transformer training loop and verify loss drops cleanly."""
    device = _require_gfx1201()
    import torch.nn as nn
    import torch.nn.functional as F
    from fa4_amd import flash_attn_func

    torch.manual_seed(2026)

    class MiniGQABlock(nn.Module):
        def __init__(self, dim: int, hq: int, hkv: int, head_dim: int):
            super().__init__()
            self.hq = hq
            self.hkv = hkv
            self.head_dim = head_dim
            self.norm1 = nn.LayerNorm(dim)
            self.wq = nn.Linear(dim, hq * head_dim, bias=False)
            self.wk = nn.Linear(dim, hkv * head_dim, bias=False)
            self.wv = nn.Linear(dim, hkv * head_dim, bias=False)
            self.wo = nn.Linear(hq * head_dim, dim, bias=False)
            self.norm2 = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Linear(dim * 2, dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, _ = x.shape
            h = self.norm1(x)
            q = self.wq(h).view(b, s, self.hq, self.head_dim)
            k = self.wk(h).view(b, s, self.hkv, self.head_dim)
            v = self.wv(h).view(b, s, self.hkv, self.head_dim)
            attn_out, _ = flash_attn_func(q, k, v, causal=True, deterministic=deterministic)
            x = x + self.wo(attn_out.reshape(b, s, self.hq * self.head_dim))
            x = x + self.mlp(self.norm2(x))
            return x

    vocab_size, dim, hq, hkv, head_dim = 128, 256, 4, 2, 64
    model = nn.Sequential(
        nn.Embedding(vocab_size, dim),
        MiniGQABlock(dim, hq, hkv, head_dim),
        MiniGQABlock(dim, hq, hkv, head_dim),
        nn.LayerNorm(dim),
        nn.Linear(dim, vocab_size, bias=False),
    ).to(device=device, dtype=torch.bfloat16)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    # Fixed synthetic next-token batch so memorizing it reliably decreases loss.
    tokens = torch.randint(0, vocab_size, (2, 129), device=device)
    inp, tgt = tokens[:, :-1], tokens[:, 1:]

    losses: list[float] = []
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        logits = model(inp)
        loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), tgt.reshape(-1))
        assert torch.isfinite(loss), f"Non-finite loss: {loss.item()}"
        loss.backward()
        for p in model.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), "Non-finite parameter grad"
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.7, f"Loss did not decrease enough: {losses[0]:.3f} -> {losses[-1]:.3f}"


# ------------------------------------------------------------------------------
# 6. Validation & Error Guards
# ------------------------------------------------------------------------------


@pytest.mark.fa4
def test_bwd_validation_guards() -> None:
    """Verify FP8 backward rejection, invalid BwdConfig mode, and empty tensor handling."""
    device = _require_gfx1201()
    from fa4_amd import BwdConfig, flash_attn_bwd, flash_attn_func

    q_fp8 = torch.randn(1, 32, 4, 64, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    k_fp8 = q_fp8.clone()
    v_fp8 = q_fp8.clone()
    sink = torch.zeros(4, device=device, dtype=torch.float32, requires_grad=True)
    with pytest.raises(NotImplementedError, match="FP8"):
        flash_attn_func(q_fp8, k_fp8, v_fp8, learnable_sink=sink)

    q = torch.randn(1, 32, 4, 64, device=device, dtype=torch.bfloat16)
    out, lse = flash_attn_func(q, q, q, return_lse=True)
    with pytest.raises(ValueError, match="deterministic"):
        flash_attn_bwd(
            q, q, q, out, out, lse, deterministic=True, bwd_config=BwdConfig(mode="fused")
        )

    # Empty varlen sequence fast-exit
    from fa4_amd import flash_attn_varlen_func

    cu_empty = torch.tensor([0, 0], dtype=torch.int32, device=device)
    q_empty = torch.empty(0, 4, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    k_empty = torch.empty(0, 2, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    v_empty = torch.empty(0, 2, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    out_e, _ = flash_attn_varlen_func(
        q_empty, k_empty, v_empty, cu_seqlens_q=cu_empty, cu_seqlens_k=cu_empty,
        max_seqlen_q=0, max_seqlen_k=0,
    )
    out_e.backward(torch.empty_like(out_e))
    assert q_empty.grad.shape == q_empty.shape
    assert k_empty.grad.shape == k_empty.shape
    assert v_empty.grad.shape == v_empty.shape
