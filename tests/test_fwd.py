"""Forward-pass correctness tests for ``fa4_amd`` kernels on RDNA 4 (gfx1201).

Compares kernel outputs against PyTorch's SDPA ``MATH`` backend in float32 (and
an exact FP32 eager reference for extended FA4 features like sliding window,
softcap, learnable_sink, bottom-right causal cross-attention, and LSE), using
FlashAttention's dual-reference tolerance rule (``diff_max <= 2 * lp_err + atol``).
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


def sdpa_math_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reference attention using PyTorch SDPA MATH backend (BSHD in/out)."""
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q_bhsd = q.transpose(1, 2).to(compute_dtype)
    k_bhsd = k.transpose(1, 2).to(compute_dtype)
    v_bhsd = v.transpose(1, 2).to(compute_dtype)
    enable_gqa = q_bhsd.shape[1] != k_bhsd.shape[1]

    with sdpa_kernel([SDPBackend.MATH]):
        out_bhsd = F.scaled_dot_product_attention(
            q_bhsd,
            k_bhsd,
            v_bhsd,
            is_causal=causal,
            scale=softmax_scale,
            enable_gqa=enable_gqa,
        )
    return out_bhsd.transpose(1, 2).contiguous()


def eager_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
    window_size: tuple[int | None, int | None] = (None, None),
    softcap: float = 0.0,
    learnable_sink: torch.Tensor | None = None,
    compute_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FA4 reference (BSHD -> (out, lse)) supporting all Phase 1 features."""
    b, sq, hq, d = q.shape
    _, sk, hkv, _ = k.shape
    group = hq // hkv
    scale = (1.0 / math.sqrt(d)) if softmax_scale is None else float(softmax_scale)

    qf = q.to(compute_dtype).transpose(1, 2)  # [B, Hq, Sq, D]
    kf = k.to(compute_dtype).transpose(1, 2)  # [B, Hkv, Sk, D]
    vf = v.to(compute_dtype).transpose(1, 2)  # [B, Hkv, Sk, D]
    if group > 1:
        kf = kf.repeat_interleave(group, dim=1)
        vf = vf.repeat_interleave(group, dim=1)

    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale  # [B, Hq, Sq, Sk]
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)

    w_left, w_right = window_size
    if w_left is not None and w_left < 0:
        w_left = None
    if w_right is not None and w_right < 0:
        w_right = None
    if causal:
        w_right = 0 if w_right is None else min(w_right, 0)

    if w_left is not None or w_right is not None:
        q_idx = torch.arange(sq, device=q.device)[:, None]
        k_idx = torch.arange(sk, device=q.device)[None, :]
        diag = q_idx + (sk - sq)
        mask = torch.zeros((sq, sk), dtype=torch.bool, device=q.device)
        if w_right is not None:
            mask |= k_idx > (diag + w_right)
        if w_left is not None:
            mask |= k_idx < (diag - w_left)
        scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))

    scores_f32 = scores.float()
    if learnable_sink is not None:
        sink = learnable_sink.float().view(1, hq, 1, 1).expand(b, hq, sq, 1)
        scores_aug = torch.cat([scores_f32, sink], dim=-1)
        lse = torch.logsumexp(scores_aug, dim=-1)  # [B, Hq, Sq]
        probs_aug = torch.softmax(scores_aug, dim=-1)
        probs = probs_aug[..., :-1]
        # Rows where every score & sink were -inf become NaN in softmax -> 0.
        probs = torch.nan_to_num(probs, nan=0.0)
    else:
        lse = torch.logsumexp(scores_f32, dim=-1)  # [B, Hq, Sq]
        probs = torch.softmax(scores_f32, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)

    out_bhsd = torch.matmul(probs.to(compute_dtype), vf)
    return out_bhsd.transpose(1, 2).contiguous(), lse


def assert_close_fa4(
    out: torch.Tensor,
    ref_fp32: torch.Tensor,
    ref_lp: torch.Tensor,
    *,
    dtype: torch.dtype,
    min_atol: float | None = None,
    min_cosine: float = 0.999,
) -> None:
    """Verify kernel output against FP32 reference using FlashAttention's error rule."""
    import torch.nn.functional as F

    assert out.shape == ref_fp32.shape, f"shape mismatch: {out.shape} vs {ref_fp32.shape}"
    assert out.dtype == dtype, f"dtype mismatch: {out.dtype} vs {dtype}"
    assert torch.isfinite(out).all(), "output contains NaN or Inf"

    out_f = out.float()
    ref_f = ref_fp32.float()
    lp_f = ref_lp.float()

    out_max_err = (out_f - ref_f).abs().max().item()
    lp_max_err = (lp_f - ref_f).abs().max().item()
    # Mirrors ref/flash-attention/flash_attn/cute/testing.py::check_tensor_vs_ref:
    # atol scales with 2 ULPs of the output dtype at ref's magnitude.
    ulp_atol = 2.0 * (ref_lp + 0.3 - 0.3 - ref_lp).abs().max().item()
    base_atol = 1e-2 if dtype == torch.bfloat16 else 2e-3
    atol = max(ulp_atol, base_atol) if min_atol is None else min_atol
    bound = 2.0 * lp_max_err + atol

    # Compute cosine similarity only on non-zero reference rows (all-masked rows are 0).
    out_rows = out_f.reshape(-1, out.shape[-1])
    ref_rows = ref_f.reshape(-1, ref_f.shape[-1])
    non_empty = ref_rows.norm(dim=1) > 1e-6
    min_cos = 1.0
    if non_empty.any():
        cos = F.cosine_similarity(out_rows[non_empty], ref_rows[non_empty], dim=1)
        min_cos = cos.min().item()

    assert out_max_err <= bound, (
        f"max abs err {out_max_err:.6f} > bound {bound:.6f} "
        f"(ref {dtype} err={lp_max_err:.6f}, min_cos={min_cos:.6f})"
    )
    assert min_cos >= min_cosine, f"worst-row cosine {min_cos:.6f} < {min_cosine}"


def assert_lse_close(lse: torch.Tensor, lse_ref: torch.Tensor, *, dtype: torch.dtype) -> None:
    assert lse.shape == lse_ref.shape
    assert lse.dtype == torch.float32
    ref_neginf = torch.isneginf(lse_ref)
    assert torch.equal(torch.isneginf(lse), ref_neginf), "LSE -inf mask mismatch"
    finite = ~ref_neginf
    if finite.any():
        tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
        max_err = (lse[finite] - lse_ref[finite]).abs().max().item()
        assert max_err <= tol, f"LSE max abs err {max_err:.6f} > {tol}"


# ===========================================================================
# Baseline kernel tests (aiter gfx1201 copy)
# ===========================================================================


@pytest.mark.baseline
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("seqlen", [128, 257, 512, 1024])
def test_baseline_fwd_self_attention(
    dtype: torch.dtype,
    causal: bool,
    head_dim: int,
    seqlen: int,
) -> None:
    """Validate vendored aiter gfx1201 baseline kernel on self-attention shapes."""
    from fa4_amd.kernels.fwd_baseline_gfx1201 import run_baseline_fwd_gfx1201

    device = _require_gfx1201()
    torch.manual_seed(42)
    batch, num_heads = 2, 8
    q = torch.randn(batch, seqlen, num_heads, head_dim, device=device, dtype=dtype)
    k = torch.randn(batch, seqlen, num_heads, head_dim, device=device, dtype=dtype)
    v = torch.randn(batch, seqlen, num_heads, head_dim, device=device, dtype=dtype)

    out = run_baseline_fwd_gfx1201(q, k, v, causal=causal)
    ref_fp32 = sdpa_math_reference(q, k, v, causal=causal, compute_dtype=torch.float32)
    ref_lp = sdpa_math_reference(q, k, v, causal=causal, compute_dtype=dtype)

    assert_close_fa4(out, ref_fp32, ref_lp, dtype=dtype)


@pytest.mark.baseline
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("seqlen_q,seqlen_kv", [(256, 384), (193, 305)])
def test_baseline_fwd_cross_attention_noncausal(
    dtype: torch.dtype,
    head_dim: int,
    seqlen_q: int,
    seqlen_kv: int,
) -> None:
    """Validate vendored baseline kernel on non-causal cross-attention."""
    from fa4_amd.kernels.fwd_baseline_gfx1201 import run_baseline_fwd_gfx1201

    device = _require_gfx1201()
    torch.manual_seed(7)
    batch, num_heads = 2, 4
    q = torch.randn(batch, seqlen_q, num_heads, head_dim, device=device, dtype=dtype)
    k = torch.randn(batch, seqlen_kv, num_heads, head_dim, device=device, dtype=dtype)
    v = torch.randn(batch, seqlen_kv, num_heads, head_dim, device=device, dtype=dtype)

    out = run_baseline_fwd_gfx1201(q, k, v, causal=False)
    ref_fp32 = sdpa_math_reference(q, k, v, causal=False, compute_dtype=torch.float32)
    ref_lp = sdpa_math_reference(q, k, v, causal=False, compute_dtype=dtype)

    assert_close_fa4(out, ref_fp32, ref_lp, dtype=dtype)


@pytest.mark.baseline
def test_baseline_fwd_custom_softmax_scale() -> None:
    """Validate non-default softmax_scale on baseline kernel."""
    from fa4_amd.kernels.fwd_baseline_gfx1201 import run_baseline_fwd_gfx1201

    device = _require_gfx1201()
    torch.manual_seed(123)
    dtype = torch.bfloat16
    q = torch.randn(2, 256, 4, 128, device=device, dtype=dtype)
    k = torch.randn(2, 256, 4, 128, device=device, dtype=dtype)
    v = torch.randn(2, 256, 4, 128, device=device, dtype=dtype)
    scale = 0.05

    out = run_baseline_fwd_gfx1201(q, k, v, causal=True, softmax_scale=scale)
    ref_fp32 = sdpa_math_reference(
        q, k, v, causal=True, softmax_scale=scale, compute_dtype=torch.float32
    )
    ref_lp = sdpa_math_reference(
        q, k, v, causal=True, softmax_scale=scale, compute_dtype=dtype
    )

    assert_close_fa4(out, ref_fp32, ref_lp, dtype=dtype)


# ===========================================================================
# Phase 1 FA4 kernel tests (src/fa4_amd/kernels/fwd_fa4_gfx1201.py + interface)
# ===========================================================================


@pytest.mark.fa4
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("num_heads,num_heads_kv", [(8, 8), (8, 2), (8, 1)])
@pytest.mark.parametrize("seqlen", [1, 17, 128, 257, 512])
def test_fa4_fwd_mha_gqa_sdpa_math(
    dtype: torch.dtype,
    causal: bool,
    head_dim: int,
    num_heads: int,
    num_heads_kv: int,
    seqlen: int,
) -> None:
    """Validate fa4_amd.flash_attn_func on MHA/GQA/MQA against PyTorch SDPA MATH."""
    from fa4_amd import flash_attn_func

    device = _require_gfx1201()
    torch.manual_seed(42)
    batch = 2
    q = torch.randn(batch, seqlen, num_heads, head_dim, device=device, dtype=dtype)
    k = torch.randn(batch, seqlen, num_heads_kv, head_dim, device=device, dtype=dtype)
    v = torch.randn(batch, seqlen, num_heads_kv, head_dim, device=device, dtype=dtype)

    out, lse = flash_attn_func(q, k, v, causal=causal, return_lse=True)
    ref_fp32 = sdpa_math_reference(q, k, v, causal=causal, compute_dtype=torch.float32)
    ref_lp = sdpa_math_reference(q, k, v, causal=causal, compute_dtype=dtype)
    _, lse_ref = eager_attention_reference(q, k, v, causal=causal, compute_dtype=torch.float32)

    assert_close_fa4(out, ref_fp32, ref_lp, dtype=dtype)
    assert lse is not None
    assert_lse_close(lse, lse_ref, dtype=dtype)


@pytest.mark.fa4
@pytest.mark.parametrize("pack_gqa", [False, True])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("seqlen_q,seqlen_k", [(128, 384), (193, 305), (300, 128)])
def test_fa4_fwd_cross_attention_and_pack_gqa(
    pack_gqa: bool,
    causal: bool,
    seqlen_q: int,
    seqlen_k: int,
) -> None:
    """Validate bottom-right causal cross-attention (including empty rows when Sq > Sk) and pack_gqa."""
    from fa4_amd import flash_attn_func

    device = _require_gfx1201()
    torch.manual_seed(11)
    dtype = torch.bfloat16
    q = torch.randn(2, seqlen_q, 8, 128, device=device, dtype=dtype)
    k = torch.randn(2, seqlen_k, 2, 128, device=device, dtype=dtype)
    v = torch.randn(2, seqlen_k, 2, 128, device=device, dtype=dtype)

    out, lse = flash_attn_func(q, k, v, causal=causal, pack_gqa=pack_gqa, return_lse=True)
    ref_fp32, lse_ref = eager_attention_reference(q, k, v, causal=causal, compute_dtype=torch.float32)
    ref_lp, _ = eager_attention_reference(q, k, v, causal=causal, compute_dtype=dtype)

    assert_close_fa4(out, ref_fp32, ref_lp, dtype=dtype)
    assert lse is not None
    assert_lse_close(lse, lse_ref, dtype=dtype)


@pytest.mark.fa4
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("window_size", [(64, 64), (128, 16), (64, 0), (0, 0)])
@pytest.mark.parametrize("seqlen_q,seqlen_k", [(257, 257), (193, 305)])
def test_fa4_fwd_sliding_window(
    dtype: torch.dtype,
    window_size: tuple[int, int],
    seqlen_q: int,
    seqlen_k: int,
) -> None:
    """Validate sliding window attention (left, right) with block-level skipping."""
    from fa4_amd import flash_attn_func

    device = _require_gfx1201()
    torch.manual_seed(19)
    q = torch.randn(2, seqlen_q, 8, 128, device=device, dtype=dtype)
    k = torch.randn(2, seqlen_k, 2, 128, device=device, dtype=dtype)
    v = torch.randn(2, seqlen_k, 2, 128, device=device, dtype=dtype)

    out, lse = flash_attn_func(q, k, v, window_size=window_size, return_lse=True)
    ref_fp32, lse_ref = eager_attention_reference(
        q, k, v, window_size=window_size, compute_dtype=torch.float32
    )
    ref_lp, _ = eager_attention_reference(
        q, k, v, window_size=window_size, compute_dtype=dtype
    )

    assert_close_fa4(out, ref_fp32, ref_lp, dtype=dtype)
    assert lse is not None
    assert_lse_close(lse, lse_ref, dtype=dtype)


@pytest.mark.fa4
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("softcap", [30.0, 50.0])
def test_fa4_fwd_softcap(dtype: torch.dtype, causal: bool, softcap: float) -> None:
    """Validate overflow-safe logit softcap (Gemma 2/3 style)."""
    from fa4_amd import flash_attn_func

    device = _require_gfx1201()
    torch.manual_seed(29)
    # Use larger scale inputs to stress tanh saturation without NaN.
    q = torch.randn(2, 257, 8, 128, device=device, dtype=dtype) * 2.5
    k = torch.randn(2, 257, 2, 128, device=device, dtype=dtype) * 2.5
    v = torch.randn(2, 257, 2, 128, device=device, dtype=dtype)

    out, lse = flash_attn_func(q, k, v, causal=causal, softcap=softcap, return_lse=True)
    ref_fp32, lse_ref = eager_attention_reference(
        q, k, v, causal=causal, softcap=softcap, compute_dtype=torch.float32
    )
    ref_lp, _ = eager_attention_reference(
        q, k, v, causal=causal, softcap=softcap, compute_dtype=dtype
    )

    assert_close_fa4(out, ref_fp32, ref_lp, dtype=dtype)
    assert lse is not None
    assert_lse_close(lse, lse_ref, dtype=dtype)


@pytest.mark.fa4
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("seqlen_q,seqlen_k", [(257, 257), (200, 100)])
def test_fa4_fwd_learnable_sink(
    dtype: torch.dtype,
    causal: bool,
    seqlen_q: int,
    seqlen_k: int,
) -> None:
    """Validate per-head learnable_sink (including fully-masked rows when Sq > Sk)."""
    from fa4_amd import flash_attn_func

    device = _require_gfx1201()
    torch.manual_seed(37)
    q = torch.randn(2, seqlen_q, 8, 128, device=device, dtype=dtype)
    k = torch.randn(2, seqlen_k, 2, 128, device=device, dtype=dtype)
    v = torch.randn(2, seqlen_k, 2, 128, device=device, dtype=dtype)
    sink = torch.linspace(-2.0, 3.5, 8, device=device, dtype=torch.float32)

    out, lse = flash_attn_func(
        q, k, v, causal=causal, learnable_sink=sink, return_lse=True
    )
    ref_fp32, lse_ref = eager_attention_reference(
        q, k, v, causal=causal, learnable_sink=sink, compute_dtype=torch.float32
    )
    ref_lp, _ = eager_attention_reference(
        q, k, v, causal=causal, learnable_sink=sink, compute_dtype=dtype
    )

    assert_close_fa4(out, ref_fp32, ref_lp, dtype=dtype)
    assert lse is not None
    assert_lse_close(lse, lse_ref, dtype=dtype)


@pytest.mark.fa4
def test_fa4_fwd_noncontiguous_qkv_views() -> None:
    """Validate zero-copy support for non-contiguous views sliced from packed QKV."""
    from fa4_amd import flash_attn_func

    device = _require_gfx1201()
    torch.manual_seed(55)
    qkv = torch.randn(2, 300, 3, 8, 128, device=device, dtype=torch.bfloat16)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    assert not q.is_contiguous()

    out, lse = flash_attn_func(q, k, v, causal=True, return_lse=True)
    ref_fp32 = sdpa_math_reference(q, k, v, causal=True, compute_dtype=torch.float32)
    ref_lp = sdpa_math_reference(q, k, v, causal=True, compute_dtype=torch.bfloat16)

    assert_close_fa4(out, ref_fp32, ref_lp, dtype=torch.bfloat16)
    assert lse is not None and torch.isfinite(lse).all()


@pytest.mark.fa4
@pytest.mark.parametrize("rescale_threshold", [0.0, 8.0])
@pytest.mark.parametrize("ex2_emu_freq", [0, 2])
@pytest.mark.parametrize("prefetch_k", [False, True])
def test_fa4_fwd_optimization_knobs(
    rescale_threshold: float,
    ex2_emu_freq: int,
    prefetch_k: bool,
) -> None:
    """Verify every FA4 optimization toggle preserves full numerical accuracy."""
    from fa4_amd import FwdConfig, flash_attn_func

    device = _require_gfx1201()
    torch.manual_seed(77)
    dtype = torch.bfloat16
    q = torch.randn(2, 513, 8, 128, device=device, dtype=dtype)
    k = torch.randn(2, 513, 2, 128, device=device, dtype=dtype)
    v = torch.randn(2, 513, 2, 128, device=device, dtype=dtype)

    cfg = FwdConfig(
        rescale_threshold=rescale_threshold,
        ex2_emu_freq=ex2_emu_freq,
        prefetch_k=prefetch_k,
    )
    out, lse = flash_attn_func(q, k, v, causal=True, return_lse=True, config=cfg)
    ref_fp32, lse_ref = eager_attention_reference(
        q, k, v, causal=True, compute_dtype=torch.float32
    )
    ref_lp, _ = eager_attention_reference(q, k, v, causal=True, compute_dtype=dtype)

    assert_close_fa4(out, ref_fp32, ref_lp, dtype=dtype)
    assert lse is not None
    assert_lse_close(lse, lse_ref, dtype=dtype)
