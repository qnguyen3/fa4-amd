# SPDX-License-Identifier: MIT
"""Public Python interface matching ``flash_attn.cute``.

Reference signatures taken from:
  ``ref/flash-attention/flash_attn/cute/interface.py`` (commit ``a135446e``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple

from .types import (
    BlockSparseTensorsTorch,
    FwdConfig,
    SeqlenInfoQK,
    TensorwiseScales,
    create_block_sparse_tensors,
)

if TYPE_CHECKING:
    import torch


def _resolve_config(config: Optional[Any]) -> FwdConfig:
    if config is None:
        return FwdConfig()
    if isinstance(config, FwdConfig):
        return config
    raise TypeError(f"config must be FwdConfig or None, got {type(config).__name__}")


def _validate_scales_dispatch(q: torch.Tensor, scales: Optional[Any]) -> bool:
    """Validate ``scales`` against input dtype and return True if FP8 path should run."""
    import torch

    is_fp8 = q.dtype == torch.float8_e4m3fn
    if scales is not None:
        if not isinstance(scales, TensorwiseScales):
            raise TypeError(
                f"scales must be TensorwiseScales or None, got {type(scales).__name__}"
            )
        if any(s is not None for s in scales) and not is_fp8:
            raise AssertionError("TensorwiseScales are only supported for FP8 inputs")
    return is_fp8


def _dispatch_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[Optional[int], Optional[int]] = (None, None),
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    score_mod: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensors: Optional[list] = None,
    aux_scalars: Optional[tuple] = None,
    block_sparse_tensors: Optional[BlockSparseTensorsTorch] = None,
    return_lse: bool = False,
    config: Optional[Any] = None,
    scales: Optional[TensorwiseScales] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    cfg = _resolve_config(config)
    eff_num_splits = cfg.num_splits if cfg.num_splits is not None else num_splits
    is_fp8 = _validate_scales_dispatch(q, scales)

    if is_fp8:
        from .kernels.fwd_fa4_fp8_gfx1201 import run_fa4_fp8_fwd_gfx1201

        return run_fa4_fp8_fwd_gfx1201(
            q,
            k,
            v,
            scales=scales,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            learnable_sink=learnable_sink,
            softcap=softcap,
            num_splits=eff_num_splits,
            pack_gqa=pack_gqa,
            score_mod=score_mod,
            mask_mod=mask_mod,
            aux_tensors=aux_tensors,
            aux_scalars=aux_scalars,
            block_sparse_tensors=block_sparse_tensors,
            return_lse=return_lse,
            block_m=cfg.block_m,
            block_n=cfg.block_n,
            waves_per_eu=cfg.waves_per_eu,
            prefetch_k=cfg.prefetch_k,
            q_in_lds=cfg.q_in_lds,
        )

    from .kernels.fwd_fa4_gfx1201 import run_fa4_fwd_gfx1201

    return run_fa4_fwd_gfx1201(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        learnable_sink=learnable_sink,
        softcap=softcap,
        num_splits=eff_num_splits,
        pack_gqa=pack_gqa,
        score_mod=score_mod,
        mask_mod=mask_mod,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
        block_sparse_tensors=block_sparse_tensors,
        return_lse=return_lse,
        block_m=cfg.block_m,
        block_n=cfg.block_n,
        waves_per_eu=cfg.waves_per_eu,
        rescale_threshold=cfg.rescale_threshold,
        ex2_emu_freq=cfg.ex2_emu_freq,
        prefetch_k=cfg.prefetch_k,
        q_in_lds=cfg.q_in_lds,
    )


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
    """Compute Flash Attention 4 on AMD RDNA 4 GPUs (gfx1201).

    Matches the signature and BSHD tensor convention of
    ``flash_attn.cute.flash_attn_func``:

    Args:
        q: Query tensor ``(batch, seqlen_q, num_heads, head_dim_qk)`` (bf16/fp16/fp8_e4m3fn).
        k: Key tensor ``(batch, seqlen_k, num_heads_kv, head_dim_qk)``.
        v: Value tensor ``(batch, seqlen_k, num_heads_kv, head_dim_v)``.
        softmax_scale: Scaling factor applied to QK^T (defaults to ``1 / sqrt(head_dim_qk)``).
        causal: Whether to apply bottom-right causal attention masking.
        window_size: ``(left, right)`` sliding window bounds (``None`` or ``-1`` = unbounded).
        learnable_sink: Optional per-query-head natural-log sink logit ``(num_heads,)``.
        softcap: Optional logit softcap ``softcap * tanh(score / softcap)`` (0.0 disables).
            When combined with ``score_mod``, softcap is applied after ``score_mod`` without
            re-applying ``softmax_scale`` and preserves masked entries.
        num_splits: Split-KV partition count (``1`` = no split, ``0`` = auto heuristic, ``>1`` = fixed).
        pack_gqa: Optional GQA query-head packing toggle (``None`` uses heuristic).
        score_mod: Optional FlyDSL-traced score modification callable.
        mask_mod: Optional FlyDSL-traced boolean mask callable. When combined with ``causal``
            or ``window_size``, both masks are intersected (logical AND).
        aux_tensors: Optional list of auxiliary device tensors passed to ``score_mod``/``mask_mod``.
        aux_scalars: Optional tuple of runtime scalars passed to ``score_mod``/``mask_mod``.
        block_sparse_tensors: Optional :class:`BlockSparseTensorsTorch` CSR block sparsity metadata.
        return_lse: Whether to return FP32 log-sum-exp ``(batch, num_heads, seqlen_q)``.
        config: Optional :class:`FwdConfig` tuning override.
        scales: Optional :class:`TensorwiseScales` FP8 dequantization scales.

    Returns:
        ``(out, lse)`` tuple where ``out`` has shape
        ``(batch, seqlen_q, num_heads, head_dim_v)`` (bf16 for FP8 inputs, else
        ``q.dtype``) and ``lse`` is an FP32 tensor of shape
        ``(batch, num_heads, seqlen_q)`` when ``return_lse=True`` else ``None``.
    """
    import torch

    if qv is not None:
        raise NotImplementedError("MLA absorbed qv is not yet implemented on gfx1201")
    if gather_kv_indices is not None or gather_bwd_recompute_p or gather_bwd_token_chunk is not None:
        raise NotImplementedError("Sparse top-k KV gather is not yet implemented on gfx1201")
    if score_mod_bwd is not None or block_sparse_tensors_bwd is not None:
        raise NotImplementedError("Backward score_mod / block_sparse is planned for Phase 3")
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, learnable_sink)
    ):
        raise NotImplementedError(
            "Autograd / backward pass is planned for Phase 3; wrap inference calls in torch.no_grad()"
        )
    del deterministic  # forward pass is always deterministic

    return _dispatch_fwd(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        learnable_sink=learnable_sink,
        softcap=softcap,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        score_mod=score_mod,
        mask_mod=mask_mod,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
        block_sparse_tensors=block_sparse_tensors,
        return_lse=return_lse,
        config=config,
        scales=scales,
    )


def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    min_seqlen_k: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    gather_kv_indices: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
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
    block_sparse_tensors: Optional[BlockSparseTensorsTorch] = None,
    aux_tensors: Optional[list] = None,
    aux_scalars: Optional[tuple] = None,
    return_lse: bool = False,
    scheduler_metadata: Optional[Any] = None,
    seqlen_k_per_split: Optional[int] = None,
    disable_scheduler_metadata: bool = False,
    gather_bwd_recompute_p: bool = False,
    gather_bwd_token_chunk: Optional[int] = None,
    config: Optional[Any] = None,
    scales: Optional[TensorwiseScales] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Variable-length / packed THD Flash Attention 4 matching ``flash_attn.cute.flash_attn_varlen_func``.

    Tensor shapes:
      - Packed Q (``cu_seqlens_q`` given): ``q`` ``(total_q, num_heads_q, head_dim_qk)``,
        ``out`` ``(total_q, num_heads_q, head_dim_v)``, ``lse`` ``(num_heads_q, total_q)``.
      - Padded Q (``cu_seqlens_q is None``): ``q`` ``(batch, seqlen_q, num_heads_q, head_dim_qk)``,
        ``out`` ``(batch, seqlen_q, num_heads_q, head_dim_v)``, ``lse`` ``(batch, num_heads_q, seqlen_q)``.
      - Packed K/V (``cu_seqlens_k`` given): ``k/v`` ``(total_k, num_heads_kv, head_dim_{qk,v})``.
      - Padded K/V (``cu_seqlens_k is None``): ``k/v`` ``(batch, seqlen_k, num_heads_kv, head_dim_{qk,v})``.
      - Optional ``seqused_q`` / ``seqused_k`` ``(batch,)`` int32 override active lengths per sequence.
    """
    import torch

    if qv is not None:
        raise NotImplementedError("MLA absorbed qv is not yet implemented on gfx1201")
    if gather_kv_indices is not None or gather_bwd_recompute_p or gather_bwd_token_chunk is not None:
        raise NotImplementedError("Sparse top-k KV gather is not yet implemented on gfx1201")
    if page_table is not None:
        raise NotImplementedError("Paged KV (page_table) is not yet implemented on gfx1201")
    if scheduler_metadata is not None or seqlen_k_per_split is not None:
        raise NotImplementedError("Custom scheduler_metadata / seqlen_k_per_split not supported")
    if score_mod_bwd is not None:
        raise NotImplementedError("Backward score_mod is planned for Phase 3")
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, learnable_sink)
    ):
        raise NotImplementedError(
            "Autograd / backward pass is planned for Phase 3; wrap inference calls in torch.no_grad()"
        )
    del deterministic, min_seqlen_k, disable_scheduler_metadata

    return _dispatch_fwd(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        learnable_sink=learnable_sink,
        softcap=softcap,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        score_mod=score_mod,
        mask_mod=mask_mod,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
        block_sparse_tensors=block_sparse_tensors,
        return_lse=return_lse,
        config=config,
        scales=scales,
    )


def flash_attn_combine(
    out_partial: torch.Tensor,
    lse_partial: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    seqused: Optional[torch.Tensor] = None,
    return_lse: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Combine Split-KV partial outputs and LSEs matching ``flash_attn.cute.flash_attn_combine``."""
    import torch

    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (out_partial, lse_partial)
    ):
        raise NotImplementedError(
            "Autograd / backward pass is planned for Phase 3; wrap inference calls in torch.no_grad()"
        )

    from .kernels.fwd_combine_gfx1201 import run_fa4_combine_gfx1201

    return run_fa4_combine_gfx1201(
        out_partial,
        lse_partial,
        out=out,
        out_dtype=out_dtype,
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        return_lse=return_lse,
    )


__all__ = [
    "BlockSparseTensorsTorch",
    "FwdConfig",
    "SeqlenInfoQK",
    "TensorwiseScales",
    "create_block_sparse_tensors",
    "flash_attn_combine",
    "flash_attn_func",
    "flash_attn_varlen_func",
]
