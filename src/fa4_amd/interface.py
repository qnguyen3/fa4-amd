# SPDX-License-Identifier: MIT
"""Public Python interface matching ``flash_attn.cute``.

Reference signatures taken from:
  ``ref/flash-attention/flash_attn/cute/interface.py`` (commit ``a135446e``).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import torch

from . import ops as _ops  # noqa: F401  # ensure torch.ops.fa4_amd.* custom ops are registered
from .types import (
    BlockSparseTensorsTorch,
    BwdConfig,
    FwdConfig,
    SeqlenInfoQK,
    TensorwiseScales,
    create_block_sparse_tensors,
)


def _is_torch_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and hasattr(compiler, "is_compiling"):
        return bool(compiler.is_compiling())
    return False


def _pack_window_ints(window_size: Tuple[Optional[int], Optional[int]]) -> Tuple[int, int]:
    wl, wr = window_size
    return (-1 if wl is None else int(wl), -1 if wr is None else int(wr))


def _pack_gqa_int(pack_gqa: Optional[bool], cfg: FwdConfig) -> int:
    eff = pack_gqa if pack_gqa is not None else cfg.pack_gqa
    if eff is None:
        return -1
    return 1 if eff else 0


def _unpack_scales_tensors(
    scales: Optional[Any],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    if scales is None:
        return None, None, None
    if not isinstance(scales, TensorwiseScales):
        raise TypeError(f"scales must be TensorwiseScales or None, got {type(scales).__name__}")
    return scales.q, scales.k, scales.v


def _resolve_config(config: Optional[Any]) -> FwdConfig:
    if config is None:
        return FwdConfig()
    if isinstance(config, FwdConfig):
        return config
    raise TypeError(f"config must be FwdConfig or None, got {type(config).__name__}")


def _validate_scales_dispatch(q: torch.Tensor, scales: Optional[Any]) -> bool:
    """Validate ``scales`` against input dtype and return True if FP8 path should run."""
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
    eff_pack_gqa = pack_gqa if pack_gqa is not None else cfg.pack_gqa
    is_fp8 = _validate_scales_dispatch(q, scales)

    from .kernels._common import get_device_arch, is_rdna35_arch

    dev_idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    arch = get_device_arch(dev_idx)

    if is_fp8:
        if is_rdna35_arch(arch):
            raise NotImplementedError(
                f"Native FP8 WMMA is not supported on {arch!r} (RDNA 3/3.5 supports BF16/FP16 WMMA)"
            )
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
            pack_gqa=eff_pack_gqa,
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

    if is_rdna35_arch(arch):
        from .kernels.fwd_fa4_gfx1151 import run_fa4_fwd_gfx1151 as _run_fwd
    else:
        from .kernels.fwd_fa4_gfx1201 import run_fa4_fwd_gfx1201 as _run_fwd

    return _run_fwd(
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
        pack_gqa=eff_pack_gqa,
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


def flash_attn_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    *,
    dlse: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[Optional[int], Optional[int]] = (None, None),
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    deterministic: bool = False,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    score_mod: Optional[Callable] = None,
    score_mod_bwd: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensors: Optional[list] = None,
    aux_scalars: Optional[tuple] = None,
    dq: Optional[torch.Tensor] = None,
    dk: Optional[torch.Tensor] = None,
    dv: Optional[torch.Tensor] = None,
    bwd_config: Optional[BwdConfig] = None,
):
    """Run FlashAttention-4 backward directly on ``gfx1201``.

    Returns:
        ``(dq, dk, dv)`` when ``learnable_sink is None``, else ``(dq, dk, dv, dsink)``.
    """
    from .kernels.bwd_fa4_gfx1201 import run_fa4_bwd_gfx1201

    dq_o, dk_o, dv_o, dsink = run_fa4_bwd_gfx1201(
        q,
        k,
        v,
        out,
        dout,
        lse,
        dlse=dlse,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        learnable_sink=learnable_sink,
        softcap=softcap,
        deterministic=deterministic,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
        dq=dq,
        dk=dk,
        dv=dv,
        bwd_config=bwd_config,
    )
    if learnable_sink is None:
        return dq_o, dk_o, dv_o
    return dq_o, dk_o, dv_o, dsink


class FlashAttnFunc(torch.autograd.Function):
    """PyTorch autograd function matching ``flash_attn.cute.interface.FlashAttnFunc``."""

    @staticmethod
    def forward(
        ctx,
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
    ):
        if qv is not None:
            raise NotImplementedError("MLA absorbed qv is not yet implemented on gfx1201")
        if (
            gather_kv_indices is not None
            or gather_bwd_recompute_p
            or gather_bwd_token_chunk is not None
        ):
            raise NotImplementedError("Sparse top-k KV gather is not yet implemented on gfx1201")
        if q.dtype == torch.float8_e4m3fn:
            raise NotImplementedError(
                "Backward pass for FP8 inputs is not supported; use bf16 or fp16 for training"
            )
        if block_sparse_tensors is not None or block_sparse_tensors_bwd is not None:
            raise NotImplementedError(
                "Block-sparse backward is not yet implemented on gfx1201"
            )

        aux_scalars_t = tuple(aux_scalars) if aux_scalars else None
        out, lse = _dispatch_fwd(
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
            aux_scalars=aux_scalars_t,
            block_sparse_tensors=block_sparse_tensors,
            return_lse=True,
            config=config,
            scales=scales,
        )
        ctx.save_for_backward(q, k, v, out, lse, learnable_sink, *(aux_tensors or ()))
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.softcap = softcap
        ctx.deterministic = deterministic
        ctx.return_lse = return_lse
        ctx.score_mod = score_mod
        ctx.score_mod_bwd = score_mod_bwd
        ctx.mask_mod = mask_mod
        ctx.aux_scalars = aux_scalars_t
        ctx.set_materialize_grads(False)
        if not return_lse:
            ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(ctx, dout, dlse):
        q, k, v, out, lse, learnable_sink, *aux = ctx.saved_tensors
        aux_tensors = aux if aux else None
        if not ctx.return_lse:
            dlse = None
        if dout is None:
            dout = torch.zeros_like(out)

        needs_dq = bool(ctx.needs_input_grad[0])
        needs_dk = bool(ctx.needs_input_grad[1])
        needs_dv = bool(ctx.needs_input_grad[2])
        needs_dsink = learnable_sink is not None and bool(ctx.needs_input_grad[8])

        from .kernels.bwd_fa4_gfx1201 import run_fa4_bwd_gfx1201

        dq, dk, dv, dsink = run_fa4_bwd_gfx1201(
            q,
            k,
            v,
            out,
            dout,
            lse,
            dlse=dlse,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
            window_size=ctx.window_size,
            learnable_sink=learnable_sink if needs_dsink else None,
            softcap=ctx.softcap,
            deterministic=ctx.deterministic,
            score_mod=ctx.score_mod,
            score_mod_bwd=ctx.score_mod_bwd,
            mask_mod=ctx.mask_mod,
            aux_tensors=aux_tensors,
            aux_scalars=ctx.aux_scalars,
            compute_dq=needs_dq,
            compute_dk=needs_dk,
            compute_dv=needs_dv,
        )
        return (
            dq if needs_dq else None,
            dk if needs_dk else None,
            dv if needs_dv else None,
            None,
            None,
            None,
            None,
            None,
            dsink if needs_dsink else None,
            *((None,) * 16),
        )


class FlashAttnVarlenFunc(torch.autograd.Function):
    """PyTorch autograd function matching ``flash_attn.cute.interface.FlashAttnVarlenFunc``."""

    @staticmethod
    def forward(
        ctx,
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
    ):
        if qv is not None:
            raise NotImplementedError("MLA absorbed qv is not yet implemented on gfx1201")
        if (
            gather_kv_indices is not None
            or gather_bwd_recompute_p
            or gather_bwd_token_chunk is not None
        ):
            raise NotImplementedError("Sparse top-k KV gather is not yet implemented on gfx1201")
        if page_table is not None:
            raise NotImplementedError("Paged KV (page_table) is not yet implemented on gfx1201")
        if scheduler_metadata is not None or seqlen_k_per_split is not None:
            raise NotImplementedError("Custom scheduler_metadata / seqlen_k_per_split not supported")
        del min_seqlen_k, disable_scheduler_metadata
        if q.dtype == torch.float8_e4m3fn:
            raise NotImplementedError(
                "Backward pass for FP8 inputs is not supported; use bf16 or fp16 for training"
            )
        if block_sparse_tensors is not None:
            raise NotImplementedError(
                "Block-sparse backward is not yet implemented on gfx1201"
            )

        aux_scalars_t = tuple(aux_scalars) if aux_scalars else None
        out, lse = _dispatch_fwd(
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
            aux_scalars=aux_scalars_t,
            block_sparse_tensors=block_sparse_tensors,
            return_lse=True,
            config=config,
            scales=scales,
        )
        ctx.save_for_backward(
            q,
            k,
            v,
            out,
            lse,
            learnable_sink,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            *(aux_tensors or ()),
        )
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.softcap = softcap
        ctx.deterministic = deterministic
        ctx.return_lse = return_lse
        ctx.score_mod = score_mod
        ctx.score_mod_bwd = score_mod_bwd
        ctx.mask_mod = mask_mod
        ctx.aux_scalars = aux_scalars_t
        ctx.set_materialize_grads(False)
        if not return_lse:
            ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(ctx, dout, dlse):
        (
            q,
            k,
            v,
            out,
            lse,
            learnable_sink,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            *aux,
        ) = ctx.saved_tensors
        aux_tensors = aux if aux else None
        if not ctx.return_lse:
            dlse = None
        if dout is None:
            dout = torch.zeros_like(out)

        needs_dq = bool(ctx.needs_input_grad[0])
        needs_dk = bool(ctx.needs_input_grad[1])
        needs_dv = bool(ctx.needs_input_grad[2])
        needs_dsink = learnable_sink is not None and bool(ctx.needs_input_grad[16])

        from .kernels.bwd_fa4_gfx1201 import run_fa4_bwd_gfx1201

        dq, dk, dv, dsink = run_fa4_bwd_gfx1201(
            q,
            k,
            v,
            out,
            dout,
            lse,
            dlse=dlse,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
            window_size=ctx.window_size,
            learnable_sink=learnable_sink if needs_dsink else None,
            softcap=ctx.softcap,
            deterministic=ctx.deterministic,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            max_seqlen_q=ctx.max_seqlen_q,
            max_seqlen_k=ctx.max_seqlen_k,
            score_mod=ctx.score_mod,
            score_mod_bwd=ctx.score_mod_bwd,
            mask_mod=ctx.mask_mod,
            aux_tensors=aux_tensors,
            aux_scalars=ctx.aux_scalars,
            compute_dq=needs_dq,
            compute_dk=needs_dk,
            compute_dv=needs_dv,
        )
        return (
            dq if needs_dq else None,
            dk if needs_dk else None,
            dv if needs_dv else None,
            *((None,) * 13),
            dsink if needs_dsink else None,
            *((None,) * 18),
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
    ``flash_attn.cute.flash_attn_func``. Supports full PyTorch autograd
    (forward + backward) when ``torch.is_grad_enabled()`` and any input
    requires grad.
    """
    if qv is not None:
        raise NotImplementedError("MLA absorbed qv is not yet implemented on gfx1201")
    if gather_kv_indices is not None or gather_bwd_recompute_p or gather_bwd_token_chunk is not None:
        raise NotImplementedError("Sparse top-k KV gather is not yet implemented on gfx1201")
    if block_sparse_tensors_bwd is not None:
        raise NotImplementedError("Block-sparse backward is not yet implemented on gfx1201")

    needs_autograd = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, learnable_sink)
    )
    if (
        _is_torch_compiling()
        and score_mod is None
        and score_mod_bwd is None
        and mask_mod is None
        and block_sparse_tensors is None
        and block_sparse_tensors_bwd is None
    ):
        if needs_autograd and q.dtype == torch.float8_e4m3fn:
            raise NotImplementedError(
                "Backward pass for FP8 inputs is not supported; use bf16 or fp16 for training"
            )
        cfg = _resolve_config(config)
        eff_num_splits = cfg.num_splits if cfg.num_splits is not None else num_splits
        wl, wr = _pack_window_ints(window_size)
        q_sc, k_sc, v_sc = _unpack_scales_tensors(scales)
        out, lse = torch.ops.fa4_amd.flash_attn_fwd(
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            causal=causal,
            window_left=wl,
            window_right=wr,
            learnable_sink=learnable_sink,
            softcap=float(softcap),
            num_splits=int(eff_num_splits),
            pack_gqa=_pack_gqa_int(pack_gqa, cfg),
            deterministic=bool(deterministic),
            need_lse=bool(needs_autograd or return_lse),
            return_lse=bool(return_lse),
            q_scale=q_sc,
            k_scale=k_sc,
            v_scale=v_sc,
            block_m=cfg.block_m,
            block_n=cfg.block_n,
            waves_per_eu=cfg.waves_per_eu,
            rescale_threshold=cfg.rescale_threshold,
            ex2_emu_freq=cfg.ex2_emu_freq,
            prefetch_k=cfg.prefetch_k,
            q_in_lds=cfg.q_in_lds,
        )
        return out, (lse if return_lse else None)

    if needs_autograd:
        out, lse = FlashAttnFunc.apply(
            q,
            k,
            v,
            qv,
            gather_kv_indices,
            softmax_scale,
            causal,
            window_size,
            learnable_sink,
            softcap,
            num_splits,
            pack_gqa,
            deterministic,
            score_mod,
            score_mod_bwd,
            mask_mod,
            aux_tensors,
            aux_scalars,
            block_sparse_tensors,
            block_sparse_tensors_bwd,
            return_lse,
            gather_bwd_recompute_p,
            gather_bwd_token_chunk,
            config,
            scales,
        )
        return out, (lse if return_lse else None)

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
    """Variable-length / packed THD Flash Attention 4 matching ``flash_attn.cute.flash_attn_varlen_func``."""
    if qv is not None:
        raise NotImplementedError("MLA absorbed qv is not yet implemented on gfx1201")
    if gather_kv_indices is not None or gather_bwd_recompute_p or gather_bwd_token_chunk is not None:
        raise NotImplementedError("Sparse top-k KV gather is not yet implemented on gfx1201")
    if page_table is not None:
        raise NotImplementedError("Paged KV (page_table) is not yet implemented on gfx1201")
    if scheduler_metadata is not None or seqlen_k_per_split is not None:
        raise NotImplementedError("Custom scheduler_metadata / seqlen_k_per_split not supported")

    needs_autograd = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, learnable_sink)
    )
    if (
        _is_torch_compiling()
        and score_mod is None
        and score_mod_bwd is None
        and mask_mod is None
        and block_sparse_tensors is None
    ):
        if needs_autograd and q.dtype == torch.float8_e4m3fn:
            raise NotImplementedError(
                "Backward pass for FP8 inputs is not supported; use bf16 or fp16 for training"
            )
        cfg = _resolve_config(config)
        eff_num_splits = cfg.num_splits if cfg.num_splits is not None else num_splits
        wl, wr = _pack_window_ints(window_size)
        q_sc, k_sc, v_sc = _unpack_scales_tensors(scales)
        out, lse = torch.ops.fa4_amd.flash_attn_varlen_fwd(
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
            window_left=wl,
            window_right=wr,
            learnable_sink=learnable_sink,
            softcap=float(softcap),
            num_splits=int(eff_num_splits),
            pack_gqa=_pack_gqa_int(pack_gqa, cfg),
            deterministic=bool(deterministic),
            need_lse=bool(needs_autograd or return_lse),
            return_lse=bool(return_lse),
            q_scale=q_sc,
            k_scale=k_sc,
            v_scale=v_sc,
            block_m=cfg.block_m,
            block_n=cfg.block_n,
            waves_per_eu=cfg.waves_per_eu,
            rescale_threshold=cfg.rescale_threshold,
            ex2_emu_freq=cfg.ex2_emu_freq,
            prefetch_k=cfg.prefetch_k,
            q_in_lds=cfg.q_in_lds,
        )
        return out, (lse if return_lse else None)

    if needs_autograd:
        out, lse = FlashAttnVarlenFunc.apply(
            q,
            k,
            v,
            qv,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            min_seqlen_k,
            seqused_q,
            seqused_k,
            gather_kv_indices,
            page_table,
            softmax_scale,
            causal,
            window_size,
            learnable_sink,
            softcap,
            num_splits,
            pack_gqa,
            deterministic,
            score_mod,
            score_mod_bwd,
            mask_mod,
            block_sparse_tensors,
            aux_tensors,
            aux_scalars,
            return_lse,
            scheduler_metadata,
            seqlen_k_per_split,
            disable_scheduler_metadata,
            gather_bwd_recompute_p,
            gather_bwd_token_chunk,
            config,
            scales,
        )
        return out, (lse if return_lse else None)

    del deterministic, min_seqlen_k, disable_scheduler_metadata, score_mod_bwd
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
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (out_partial, lse_partial)
    ):
        raise NotImplementedError(
            "Autograd for standalone flash_attn_combine is not implemented; wrap in torch.no_grad()"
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
    "BwdConfig",
    "FlashAttnFunc",
    "FlashAttnVarlenFunc",
    "FwdConfig",
    "SeqlenInfoQK",
    "TensorwiseScales",
    "create_block_sparse_tensors",
    "flash_attn_bwd",
    "flash_attn_combine",
    "flash_attn_func",
    "flash_attn_varlen_func",
]
