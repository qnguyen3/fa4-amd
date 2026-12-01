"""Forward-pass correctness tests for ``fa4_amd.flash_attn_func``.

Compares against PyTorch's SDPA ``MATH`` backend in float32 and mirrors key
test cases from ``ref/flash-attention/tests/cute/test_flash_attn.py``.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


def sdpa_math_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Reference attention using PyTorch SDPA MATH backend in float32.

    Args:
        q, k, v: BSHD tensors ``(batch, seqlen, num_heads, head_dim)``.

    Returns:
        Reference output in BSHD layout with ``q.dtype``.
    """
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q_bhsd = q.transpose(1, 2).float()
    k_bhsd = k.transpose(1, 2).float()
    v_bhsd = v.transpose(1, 2).float()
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
    return out_bhsd.transpose(1, 2).contiguous().to(q.dtype)


@pytest.mark.skip(reason="Placeholder: implement fwd_fa4_gfx1201 and interface.flash_attn_func")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("seqlen_q,seqlen_k", [(128, 128), (257, 257), (1024, 1024)])
def test_flash_attn_fwd_matches_sdpa_math(
    dtype: torch.dtype,
    causal: bool,
    head_dim: int,
    seqlen_q: int,
    seqlen_k: int,
) -> None:
    """Placeholder test comparing ``fa4_amd.flash_attn_func`` vs SDPA MATH."""
    from fa4_amd import flash_attn_func

    if not torch.cuda.is_available():
        pytest.skip("ROCm/CUDA GPU required")

    torch.manual_seed(0)
    batch, num_heads = 2, 8
    q = torch.randn(batch, seqlen_q, num_heads, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(batch, seqlen_k, num_heads, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(batch, seqlen_k, num_heads, head_dim, device="cuda", dtype=dtype)

    out, _lse = flash_attn_func(q, k, v, causal=causal)
    ref = sdpa_math_reference(q, k, v, causal=causal)

    # TODO: adopt FlashAttention's reference-vs-fp16/bf16 relative error checks
    # from ref/flash-attention/flash_attn/cute/testing.py
    atol = 2e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(out, ref, atol=atol, rtol=1e-2)
