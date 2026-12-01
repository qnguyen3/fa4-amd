"""Public Python interface matching ``flash_attn.cute.flash_attn_func``.

Reference signature taken from:
  ``ref/flash-attention/flash_attn/cute/interface.py`` (commit ``a135446e``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class FwdConfig:
    """Optional tuning overrides for ``fa4_amd.flash_attn_func``."""

    block_m: Optional[int] = None
    block_n: Optional[int] = None
    waves_per_eu: Optional[int] = None
    rescale_threshold: float = 8.0
    ex2_emu_freq: int = 0
    prefetch_k: bool = True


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
        causal: Whether to apply bottom-right causal attention masking.
        window_size: ``(left, right)`` sliding window bounds (``None`` or ``-1`` = unbounded).
        learnable_sink: Optional per-query-head natural-log sink logit ``(num_heads,)``.
        softcap: Optional logit softcap ``softcap * tanh(score / softcap)`` (0.0 disables).
        pack_gqa: Optional GQA query-head packing toggle (``None`` uses heuristic).
        return_lse: Whether to return FP32 log-sum-exp ``(batch, num_heads, seqlen_q)``.
        config: Optional :class:`FwdConfig` tuning override.

    Returns:
        ``(out, lse)`` tuple where ``out`` has shape ``q.shape`` and ``lse`` is
        an FP32 tensor of shape ``(batch, num_heads, seqlen_q)`` when
        ``return_lse=True`` else ``None``.
    """
    from .kernels.fwd_fa4_gfx1201 import run_fa4_fwd_gfx1201
    import torch

    if qv is not None:
        raise NotImplementedError("MLA qv is planned for Phase 2")
    if gather_kv_indices is not None or gather_bwd_recompute_p or gather_bwd_token_chunk is not None:
        raise NotImplementedError("Sparse top-k KV gather is planned for Phase 2")
    if num_splits not in (1, None):
        raise NotImplementedError("Split-KV (num_splits != 1) is planned for Phase 2")
    if score_mod is not None or score_mod_bwd is not None or mask_mod is not None:
        raise NotImplementedError("score_mod / mask_mod FlexAttention hooks are planned for Phase 2")
    if aux_tensors is not None or aux_scalars is not None:
        raise NotImplementedError("aux_tensors / aux_scalars are planned for Phase 2")
    if block_sparse_tensors is not None or block_sparse_tensors_bwd is not None:
        raise NotImplementedError("block_sparse_tensors are planned for Phase 2")
    if scales is not None:
        raise NotImplementedError("FP8 scales are planned for Phase 2")
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, learnable_sink)
    ):
        raise NotImplementedError(
            "Autograd / backward pass is planned for Phase 3; wrap inference calls in torch.no_grad()"
        )
    del deterministic  # forward pass is always deterministic

    if config is None:
        cfg = FwdConfig()
    elif isinstance(config, FwdConfig):
        cfg = config
    else:
        raise TypeError(f"config must be FwdConfig or None, got {type(config).__name__}")
    return run_fa4_fwd_gfx1201(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        learnable_sink=learnable_sink,
        softcap=softcap,
        pack_gqa=pack_gqa,
        return_lse=return_lse,
        block_m=cfg.block_m,
        block_n=cfg.block_n,
        waves_per_eu=cfg.waves_per_eu,
        rescale_threshold=cfg.rescale_threshold,
        ex2_emu_freq=cfg.ex2_emu_freq,
        prefetch_k=cfg.prefetch_k,
    )
