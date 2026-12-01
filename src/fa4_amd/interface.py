"""Public Python interface matching ``flash_attn.cute.flash_attn_func``.

Reference signature taken from:
  ``ref/flash-attention/flash_attn/cute/interface.py`` (commit ``a135446e``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple

if TYPE_CHECKING:
    import torch


def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv: Optional[torch.Tensor] = None,
    gather_kv_indices: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[Optional[int], Optional[int]] = (None, None),
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    deterministic: bool = False,
    score_mod: Optional[Callable] = None,
    score_mod_bwd: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensors: Optional[list] = None,
    aux_scalars: Optional[tuple] = None,
    block_sparse_tensors: Optional[Any] = None,
    block_sparse_tensors_bwd: Optional[Any] = None,
    return_lse: bool = False,
    gather_bwd_recompute_p: bool = False,
    gather_bwd_token_chunk: Optional[int] = None,
    config: Optional[Any] = None,
    scales: Optional[Any] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Compute Flash Attention 4 on AMD RDNA 4 GPUs (starting with gfx1201).

    Matches the signature and BSHD tensor convention of
    ``flash_attn.cute.flash_attn_func``:

    Args:
        q: Query tensor of shape ``(batch, seqlen_q, num_heads, head_dim)``.
        k: Key tensor of shape ``(batch, seqlen_k, num_heads_kv, head_dim)``.
        v: Value tensor of shape ``(batch, seqlen_k, num_heads_kv, head_dim_v)``.
        softmax_scale: Scaling factor applied to QK^T (defaults to ``1 / sqrt(head_dim)``).
        causal: Whether to apply causal attention masking.
        return_lse: Whether to return the log-sum-exp tensor alongside the output.
        Other parameters: Kept for signature parity with ``flash_attn.cute.flash_attn_func``.

    Returns:
        ``(out, lse)`` tuple where ``out`` has shape
        ``(batch, seqlen_q, num_heads, head_dim_v)`` and ``lse`` is the
        log-sum-exp tensor (or ``None`` when ``return_lse=False``).
    """
    raise NotImplementedError(
        "TODO: wire interface.flash_attn_func to src/fa4_amd/kernels/fwd_fa4_gfx1201.py"
    )
