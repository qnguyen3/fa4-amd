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
    from fa4_amd import is_rdna4_arch

    if not torch.cuda.is_available():
        pytest.skip("ROCm/CUDA GPU required")
    arch = torch.cuda.get_device_properties(0).gcnArchName.lower().split(":")[0]
    if not is_rdna4_arch(arch):
        pytest.skip(f"RDNA 4 GPU (gfx1200/gfx1201) required, got {arch!r}")
    return torch.device("cuda", 0)


def _require_fa4_gpu() -> torch.device:
    from fa4_amd import is_supported_fa4_arch

    if not torch.cuda.is_available():
        pytest.skip("ROCm/CUDA GPU required")
    arch = torch.cuda.get_device_properties(0).gcnArchName.lower().split(":")[0]
    if not is_supported_fa4_arch(arch):
        pytest.skip(f"Supported FA4 AMD GPU (gfx115x / gfx120x) required, got {arch!r}")
    return torch.device("cuda", 0)


def _get_active_fa4_fwd_cache():
    from fa4_amd import is_rdna35_arch
    from fa4_amd.kernels.fwd_fa4_gfx1151 import get_cached_fa4_fwd_gfx1151
    from fa4_amd.kernels.fwd_fa4_gfx1201 import get_cached_fa4_fwd_gfx1201

    arch = torch.cuda.get_device_properties(0).gcnArchName.lower().split(":")[0]
    return get_cached_fa4_fwd_gfx1151 if is_rdna35_arch(arch) else get_cached_fa4_fwd_gfx1201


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
    del dtype  # LSE is computed and stored in FP32 regardless of Q/K/V dtype.
    assert lse.shape == lse_ref.shape
    assert lse.dtype == torch.float32
    ref_neginf = torch.isneginf(lse_ref)
    assert torch.equal(torch.isneginf(lse), ref_neginf), "LSE -inf mask mismatch"
    finite = ~ref_neginf
    if finite.any():
        tol = 1e-3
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

    device = _require_fa4_gpu()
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

    device = _require_fa4_gpu()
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

    device = _require_fa4_gpu()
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

    device = _require_fa4_gpu()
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

    device = _require_fa4_gpu()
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

    device = _require_fa4_gpu()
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

    device = _require_fa4_gpu()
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


@pytest.mark.fa4
def test_fa4_fwd_return_lse_false() -> None:
    """Verify return_lse=False returns (out, None) with valid output."""
    from fa4_amd import flash_attn_func

    device = _require_fa4_gpu()
    torch.manual_seed(81)
    q = torch.randn(2, 131, 8, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(2, 131, 4, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn(2, 131, 4, 128, device=device, dtype=torch.bfloat16)

    out, lse = flash_attn_func(q, k, v, causal=True, return_lse=False)
    ref_fp32 = sdpa_math_reference(q, k, v, causal=True, compute_dtype=torch.float32)
    ref_lp = sdpa_math_reference(q, k, v, causal=True, compute_dtype=torch.bfloat16)

    assert lse is None
    assert_close_fa4(out, ref_fp32, ref_lp, dtype=torch.bfloat16)


@pytest.mark.fa4
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
def test_fa4_fwd_d64_large_seq_and_extended(dtype: torch.dtype, causal: bool) -> None:
    """Exercise D=64 (256, 64) causal tile path, KV_NEEDS_GUARD=True, and D=64 extended features."""
    from fa4_amd import FwdConfig, flash_attn_func

    device = _require_fa4_gpu()
    torch.manual_seed(82)
    # seqlen=1025 triggers (256, 64, 2) for D=64 causal=True and tests unaligned tail.
    q = torch.randn(1, 1025, 8, 64, device=device, dtype=dtype)
    k = torch.randn(1, 1025, 4, 64, device=device, dtype=dtype)
    v = torch.randn(1, 1025, 4, 64, device=device, dtype=dtype)

    out, lse = flash_attn_func(q, k, v, causal=causal, return_lse=True)
    ref_fp32, lse_ref = eager_attention_reference(
        q, k, v, causal=causal, compute_dtype=torch.float32
    )
    ref_lp, _ = eager_attention_reference(q, k, v, causal=causal, compute_dtype=dtype)
    assert_close_fa4(out, ref_fp32, ref_lp, dtype=dtype)
    assert lse is not None
    assert_lse_close(lse, lse_ref, dtype=dtype)

    # D=64 with (256, 32) exercises KV_NEEDS_GUARD=True (512 threads, 256 KV chunks),
    # combined with window + softcap + learnable_sink + pack_gqa.
    q2 = torch.randn(2, 200, 8, 64, device=device, dtype=dtype) * 1.5
    k2 = torch.randn(2, 150, 4, 64, device=device, dtype=dtype) * 1.5
    v2 = torch.randn(2, 150, 4, 64, device=device, dtype=dtype)
    sink = torch.linspace(-1.5, 2.0, 8, device=device, dtype=torch.float32)
    out2, lse2 = flash_attn_func(
        q2,
        k2,
        v2,
        causal=causal,
        window_size=(48, 0 if causal else 24),
        softcap=30.0,
        learnable_sink=sink,
        pack_gqa=True,
        return_lse=True,
        config=FwdConfig(block_m=256, block_n=32),
    )
    ref2_fp32, lse2_ref = eager_attention_reference(
        q2,
        k2,
        v2,
        causal=causal,
        window_size=(48, 0 if causal else 24),
        softcap=30.0,
        learnable_sink=sink,
        compute_dtype=torch.float32,
    )
    ref2_lp, _ = eager_attention_reference(
        q2,
        k2,
        v2,
        causal=causal,
        window_size=(48, 0 if causal else 24),
        softcap=30.0,
        learnable_sink=sink,
        compute_dtype=dtype,
    )
    assert_close_fa4(out2, ref2_fp32, ref2_lp, dtype=dtype)
    assert lse2 is not None
    assert_lse_close(lse2, lse2_ref, dtype=dtype)


@pytest.mark.fa4
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_heads,num_heads_kv", [(8, 4), (12, 4)])
@pytest.mark.parametrize("pack_gqa", [False, True])
def test_fa4_fwd_gqa_ratio2_and_nonpow2(
    dtype: torch.dtype,
    num_heads: int,
    num_heads_kv: int,
    pack_gqa: bool,
) -> None:
    """Validate GQA ratio 2 and non-power-of-2 ratio 3 with pack_gqa, window, and sink."""
    from fa4_amd import flash_attn_func

    device = _require_fa4_gpu()
    torch.manual_seed(83)
    q = torch.randn(2, 137, num_heads, 128, device=device, dtype=dtype)
    k = torch.randn(2, 199, num_heads_kv, 128, device=device, dtype=dtype)
    v = torch.randn(2, 199, num_heads_kv, 128, device=device, dtype=dtype)
    sink = torch.linspace(-1.0, 2.5, num_heads, device=device, dtype=torch.float32)

    out, lse = flash_attn_func(
        q,
        k,
        v,
        causal=True,
        window_size=(40, 0),
        learnable_sink=sink,
        pack_gqa=pack_gqa,
        return_lse=True,
    )
    ref_fp32, lse_ref = eager_attention_reference(
        q, k, v, causal=True, window_size=(40, 0), learnable_sink=sink, compute_dtype=torch.float32
    )
    ref_lp, _ = eager_attention_reference(
        q, k, v, causal=True, window_size=(40, 0), learnable_sink=sink, compute_dtype=dtype
    )
    assert_close_fa4(out, ref_fp32, ref_lp, dtype=dtype)
    assert lse is not None
    assert_lse_close(lse, lse_ref, dtype=dtype)


@pytest.mark.fa4
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_heads_kv", [8, 2])
def test_fa4_fwd_poly_ex2_empty_rows_regression(dtype: torch.dtype, num_heads_kv: int) -> None:
    """Regression: _exp2_poly must produce exact 0 on all-masked rows (no V leakage, LSE=-inf)."""
    from fa4_amd import FwdConfig, flash_attn_func

    device = _require_fa4_gpu()
    torch.manual_seed(84)
    q = torch.randn(2, 200, 8, 128, device=device, dtype=dtype)
    k = torch.randn(2, 100, num_heads_kv, 128, device=device, dtype=dtype)
    v_const = torch.ones(2, 100, num_heads_kv, 128, device=device, dtype=dtype) * 10.0
    cfg = FwdConfig(ex2_emu_freq=2)

    out_c, lse_c = flash_attn_func(q, k, v_const, causal=True, return_lse=True, config=cfg)
    assert out_c[:, :100].abs().max().item() == 0.0
    assert lse_c is not None and torch.isneginf(lse_c[:, :, :100]).all()

    v = torch.randn(2, 100, num_heads_kv, 128, device=device, dtype=dtype)
    out, lse = flash_attn_func(q, k, v, causal=True, return_lse=True, config=cfg)
    ref_fp32, lse_ref = eager_attention_reference(q, k, v, causal=True, compute_dtype=torch.float32)
    ref_lp, _ = eager_attention_reference(q, k, v, causal=True, compute_dtype=dtype)

    assert_close_fa4(out, ref_fp32, ref_lp, dtype=dtype)
    assert lse is not None
    assert_lse_close(lse, lse_ref, dtype=dtype)


@pytest.mark.fa4
def test_fa4_fwd_window_edge_cases_regression() -> None:
    """Regression: huge window_size clamping, (None, 0) causal canonicalization, 1-sided & tight windows."""
    from fa4_amd import flash_attn_func

    device = _require_fa4_gpu()
    fwd_cache = _get_active_fa4_fwd_cache()
    torch.manual_seed(85)
    q = torch.randn(1, 256, 4, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 256, 4, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 256, 4, 128, device=device, dtype=torch.bfloat16)

    # Huge sentinel window must not overflow 32-bit kernel arithmetic.
    out_huge, lse_huge = flash_attn_func(
        q, k, v, window_size=(2**31 - 1, 2**31 - 1), return_lse=True
    )
    ref_full, lse_full = eager_attention_reference(q, k, v, compute_dtype=torch.float32)
    ref_full_lp, _ = eager_attention_reference(q, k, v, compute_dtype=torch.bfloat16)
    assert_close_fa4(out_huge, ref_full, ref_full_lp, dtype=torch.bfloat16)
    assert lse_huge is not None
    assert_lse_close(lse_huge, lse_full, dtype=torch.bfloat16)

    # window_size=(None, 0) canonicalizes to causal=True and reuses the same cached HSACO.
    fwd_cache.cache_clear()
    out_c1, lse_c1 = flash_attn_func(q, k, v, causal=True, return_lse=True)
    out_c2, lse_c2 = flash_attn_func(q, k, v, causal=False, window_size=(None, 0), return_lse=True)
    assert torch.equal(out_c1, out_c2)
    assert lse_c1 is not None and lse_c2 is not None and torch.equal(lse_c1, lse_c2)
    assert fwd_cache.cache_info().misses == 1

    # One-sided windows and tight window at seqlen=1024 (BM=256).
    q_lg = torch.randn(1, 1024, 8, 128, device=device, dtype=torch.bfloat16)
    k_lg = torch.randn(1, 1024, 2, 128, device=device, dtype=torch.bfloat16)
    v_lg = torch.randn(1, 1024, 2, 128, device=device, dtype=torch.bfloat16)
    for ws in [(32, None), (None, 32), (10, 10)]:
        out_w, lse_w = flash_attn_func(q_lg, k_lg, v_lg, window_size=ws, return_lse=True)
        ref_w, lse_rw = eager_attention_reference(
            q_lg, k_lg, v_lg, window_size=ws, compute_dtype=torch.float32
        )
        ref_w_lp, _ = eager_attention_reference(
            q_lg, k_lg, v_lg, window_size=ws, compute_dtype=torch.bfloat16
        )
        assert_close_fa4(out_w, ref_w, ref_w_lp, dtype=torch.bfloat16)
        assert lse_w is not None
        assert_lse_close(lse_w, lse_rw, dtype=torch.bfloat16)


@pytest.mark.fa4
def test_fa4_fwd_adversarial_rescale_threshold() -> None:
    """Verify wave-divergent rescale_threshold (even lanes jump > 8 log2, odd lanes skip)."""
    from fa4_amd import FwdConfig, flash_attn_func

    device = _require_fa4_gpu()
    torch.manual_seed(86)
    q = torch.randn(1, 256, 4, 128, device=device, dtype=torch.bfloat16) * 0.1
    k = torch.randn(1, 512, 4, 128, device=device, dtype=torch.bfloat16) * 0.1
    v = torch.randn(1, 512, 4, 128, device=device, dtype=torch.bfloat16)
    q[:, 0::2] = 3.0
    k[:, :256] = -0.5
    k[:, 256:] = 3.0

    out, lse = flash_attn_func(
        q, k, v, causal=False, return_lse=True, config=FwdConfig(rescale_threshold=8.0)
    )
    ref_fp32, lse_ref = eager_attention_reference(q, k, v, causal=False, compute_dtype=torch.float32)
    ref_lp, _ = eager_attention_reference(q, k, v, causal=False, compute_dtype=torch.bfloat16)
    assert_close_fa4(out, ref_fp32, ref_lp, dtype=torch.bfloat16)
    assert lse is not None
    assert_lse_close(lse, lse_ref, dtype=torch.bfloat16)


@pytest.mark.fa4
def test_fa4_fwd_transposed_broadcast_and_nan_tail() -> None:
    """Verify transposed BHSD->BSHD returns contiguous BSHD, broadcasted K/V, and NaN tail OOB isolation."""
    from fa4_amd import flash_attn_func

    device = _require_fa4_gpu()
    torch.manual_seed(87)

    # Transposed BHSD -> BSHD must return contiguous BSHD output.
    qb = torch.randn(2, 8, 257, 128, device=device, dtype=torch.bfloat16).transpose(1, 2)
    kb = torch.randn(2, 2, 305, 128, device=device, dtype=torch.bfloat16).transpose(1, 2)
    vb = torch.randn(2, 2, 305, 128, device=device, dtype=torch.bfloat16).transpose(1, 2)
    out_b, lse_b = flash_attn_func(qb, kb, vb, causal=True, return_lse=True)
    assert out_b.is_contiguous()
    ref_b, lse_rb = eager_attention_reference(qb, kb, vb, causal=True, compute_dtype=torch.float32)
    ref_b_lp, _ = eager_attention_reference(qb, kb, vb, causal=True, compute_dtype=torch.bfloat16)
    assert_close_fa4(out_b, ref_b, ref_b_lp, dtype=torch.bfloat16)
    assert lse_b is not None
    assert_lse_close(lse_b, lse_rb, dtype=torch.bfloat16)

    # Broadcasted K/V (stride_ks == 0) + NaN in sliced-off tail (V# OOB_SELECT=3 isolation).
    q = torch.randn(2, 101, 8, 128, device=device, dtype=torch.bfloat16)
    k_bcast = torch.randn(2, 1, 2, 128, device=device, dtype=torch.bfloat16).expand(2, 101, 2, 128)
    v_bcast = torch.randn(2, 1, 2, 128, device=device, dtype=torch.bfloat16).expand(2, 101, 2, 128)
    out_bc, lse_bc = flash_attn_func(q, k_bcast, v_bcast, causal=True, return_lse=True)
    ref_bc, lse_rbc = eager_attention_reference(
        q, k_bcast, v_bcast, causal=True, compute_dtype=torch.float32
    )
    ref_bc_lp, _ = eager_attention_reference(
        q, k_bcast, v_bcast, causal=True, compute_dtype=torch.bfloat16
    )
    assert_close_fa4(out_bc, ref_bc, ref_bc_lp, dtype=torch.bfloat16)
    assert lse_bc is not None
    assert_lse_close(lse_bc, lse_rbc, dtype=torch.bfloat16)

    big_k = torch.full((2, 256, 2, 128), float("nan"), device=device, dtype=torch.bfloat16)
    big_v = torch.full((2, 256, 2, 128), float("nan"), device=device, dtype=torch.bfloat16)
    big_k[:, :101] = torch.randn(2, 101, 2, 128, device=device, dtype=torch.bfloat16)
    big_v[:, :101] = torch.randn(2, 101, 2, 128, device=device, dtype=torch.bfloat16)
    k_s, v_s = big_k[:, :101], big_v[:, :101]
    out_n, lse_n = flash_attn_func(q, k_s, v_s, causal=False, return_lse=True)
    ref_n, lse_rn = eager_attention_reference(q, k_s, v_s, causal=False, compute_dtype=torch.float32)
    ref_n_lp, _ = eager_attention_reference(q, k_s, v_s, causal=False, compute_dtype=torch.bfloat16)
    assert_close_fa4(out_n, ref_n, ref_n_lp, dtype=torch.bfloat16)
    assert lse_n is not None
    assert_lse_close(lse_n, lse_rn, dtype=torch.bfloat16)


@pytest.mark.fa4
def test_fa4_fwd_zero_copy_and_dynamic_cache_reuse() -> None:
    """Verify zero temporary HBM padding copies and single-compile reuse across dynamic shapes."""
    from fa4_amd import FwdConfig, flash_attn_func

    device = _require_fa4_gpu()
    fwd_cache = _get_active_fa4_fwd_cache()
    torch.manual_seed(88)

    # Zero-copy peak memory check on unaligned sequence lengths.
    q = torch.randn(2, 257, 8, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(2, 305, 8, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn(2, 305, 8, 128, device=device, dtype=torch.bfloat16)
    out_warm, _ = flash_attn_func(q, k, v, causal=False)
    del out_warm
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    out, _ = flash_attn_func(q, k, v, causal=False)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(device)
    expected_out_bytes = out.numel() * out.element_size()
    assert (peak - before) - expected_out_bytes <= 4096

    # Dynamic shape/head/stride reuse: 1 cache miss across 3 distinct shapes.
    fwd_cache.cache_clear()
    cfg = FwdConfig(block_m=128, block_n=32)
    for b, sq, sk, hq, hkv in [(2, 128, 128, 8, 2), (3, 77, 193, 8, 2), (1, 150, 90, 16, 4)]:
        q_i = torch.randn(b, sq, hq, 128, device=device, dtype=torch.bfloat16)
        k_i = torch.randn(b, sk, hkv, 128, device=device, dtype=torch.bfloat16)
        v_i = torch.randn(b, sk, hkv, 128, device=device, dtype=torch.bfloat16)
        out_i, _ = flash_attn_func(q_i, k_i, v_i, causal=True, pack_gqa=False, config=cfg)
        ref_i, _ = eager_attention_reference(
            q_i, k_i, v_i, causal=True, compute_dtype=torch.float32
        )
        ref_i_lp, _ = eager_attention_reference(
            q_i, k_i, v_i, causal=True, compute_dtype=torch.bfloat16
        )
        assert_close_fa4(out_i, ref_i, ref_i_lp, dtype=torch.bfloat16)
    ci = fwd_cache.cache_info()
    assert ci.misses == 1 and ci.hits == 2


@pytest.mark.fa4
def test_fa4_fwd_input_validation_and_phase2_guards() -> None:
    """Verify invalid arguments, autograd guard, 32-bit V# limit check, and Phase 2 NotImplementedErrors."""
    from fa4_amd import FwdConfig, flash_attn_func

    device = _require_fa4_gpu()
    q = torch.randn(1, 64, 4, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 64, 4, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 64, 4, 128, device=device, dtype=torch.bfloat16)

    for bad_scale in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="softmax_scale"):
            flash_attn_func(q, k, v, softmax_scale=bad_scale)

    for bad_cap in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="softcap"):
            flash_attn_func(q, k, v, softcap=bad_cap)

    with pytest.raises(ValueError, match="rescale_threshold"):
        flash_attn_func(q, k, v, config=FwdConfig(rescale_threshold=-1.0))

    with pytest.raises(ValueError, match="ex2_emu_freq"):
        flash_attn_func(q, k, v, config=FwdConfig(ex2_emu_freq=-1))

    with pytest.raises(TypeError, match="FwdConfig"):
        flash_attn_func(q, k, v, config="invalid")

    # Autograd is supported in Phase 3; torch.no_grad() skips autograd graph.
    q_grad = q.clone().requires_grad_(True)
    out_ag, _ = flash_attn_func(q_grad, k, v)
    assert out_ag.requires_grad and out_ag.shape == q_grad.shape
    with torch.no_grad():
        out_ng, _ = flash_attn_func(q_grad, k, v)
        assert (not out_ng.requires_grad) and out_ng.shape == q_grad.shape

    # 32-bit V# descriptor byte-span guard (> 2 GiB per (batch, kv_head) slice).
    k_huge = torch.empty((1, 262145, 32, 128), dtype=torch.bfloat16, device=device)
    try:
        with pytest.raises(ValueError, match="32-bit V#"):
            flash_attn_func(q, k_huge[:, :, :4], k_huge[:, :, :4])
    finally:
        del k_huge

    # Unimplemented kwargs must raise explicit NotImplementedError.
    for kw in [
        dict(qv=q),
        dict(gather_kv_indices=torch.zeros(1, 64, 16, dtype=torch.int32, device=device)),
        dict(block_sparse_tensors_bwd=object()),
    ]:
        with pytest.raises(NotImplementedError):
            flash_attn_func(q, k, v, **kw)

    # Invalid Phase 2 types must raise TypeError.
    with pytest.raises(TypeError, match="BlockSparseTensorsTorch"):
        flash_attn_func(q, k, v, block_sparse_tensors=object())
    with pytest.raises(TypeError, match="TensorwiseScales"):
        flash_attn_func(q, k, v, scales=object())


@pytest.mark.fa4
def test_fa4_fwd_thread_safe_dispatch() -> None:
    """Verify concurrent threads compiling and dispatching the same cache key do not race."""
    from concurrent.futures import ThreadPoolExecutor

    from fa4_amd import FwdConfig, flash_attn_func

    device = _require_fa4_gpu()
    fwd_cache = _get_active_fa4_fwd_cache()
    torch.manual_seed(89)
    q = torch.randn(1, 96, 4, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 96, 4, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 96, 4, 128, device=device, dtype=torch.bfloat16)
    cfg = FwdConfig(rescale_threshold=6.0)
    fwd_cache.cache_clear()

    def _worker(_: int) -> torch.Tensor:
        out, _ = flash_attn_func(q, k, v, causal=True, config=cfg)
        torch.cuda.synchronize(device)
        return out

    with ThreadPoolExecutor(max_workers=4) as pool:
        outs = list(pool.map(_worker, range(4)))
    for o in outs[1:]:
        assert torch.equal(outs[0], o)
