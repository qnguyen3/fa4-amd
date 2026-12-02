# SPDX-License-Identifier: MIT
"""PyTorch ``torch.library.custom_op`` registrations for ``torch.compile`` & HIP Graphs.

Registers:
  - ``fa4_amd::flash_attn_fwd``        (dense BSHD BF16/FP16/FP8 forward + autograd)
  - ``fa4_amd::flash_attn_bwd``        (dense BSHD BF16/FP16 backward)
  - ``fa4_amd::flash_attn_varlen_fwd`` (packed varlen THD / seqused forward + autograd)
  - ``fa4_amd::flash_attn_varlen_bwd`` (packed varlen THD / seqused backward)

All ops provide exact ``register_fake`` meta implementations and
``register_autograd`` hooks so ``torch.compile(fullgraph=True)`` captures full
forward and backward graphs with zero graph breaks.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from .types import BwdConfig, FwdConfig, TensorwiseScales


def _unpack_pack_gqa(pack_gqa: int) -> Optional[bool]:
    if pack_gqa < 0:
        return None
    return bool(pack_gqa)


def _unpack_window(window_left: int, window_right: int) -> Tuple[Optional[int], Optional[int]]:
    wl = None if window_left < 0 else int(window_left)
    wr = None if window_right < 0 else int(window_right)
    return (wl, wr)


def _build_fwd_config(
    block_m: Optional[int],
    block_n: Optional[int],
    waves_per_eu: Optional[int],
    rescale_threshold: Optional[float],
    ex2_emu_freq: Optional[int],
    prefetch_k: Optional[bool],
    q_in_lds: Optional[bool],
) -> Optional[FwdConfig]:
    if (
        block_m is None
        and block_n is None
        and waves_per_eu is None
        and rescale_threshold is None
        and ex2_emu_freq is None
        and prefetch_k is None
        and q_in_lds is None
    ):
        return None
    return FwdConfig(
        block_m=block_m,
        block_n=block_n,
        waves_per_eu=waves_per_eu,
        rescale_threshold=rescale_threshold,
        ex2_emu_freq=ex2_emu_freq,
        prefetch_k=prefetch_k,
        q_in_lds=q_in_lds,
    )


def _build_scales(
    q_scale: Optional[torch.Tensor],
    k_scale: Optional[torch.Tensor],
    v_scale: Optional[torch.Tensor],
) -> Optional[TensorwiseScales]:
    if q_scale is None and k_scale is None and v_scale is None:
        return None
    return TensorwiseScales(q=q_scale, k=k_scale, v=v_scale)


# ==============================================================================
# Dense BSHD Custom Ops: fa4_amd::flash_attn_fwd & fa4_amd::flash_attn_bwd
# ==============================================================================


@torch.library.custom_op("fa4_amd::flash_attn_fwd", mutates_args=())
def flash_attn_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: int = -1,
    deterministic: bool = False,
    need_lse: bool = True,
    return_lse: bool = False,
    q_scale: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    block_m: Optional[int] = None,
    block_n: Optional[int] = None,
    waves_per_eu: Optional[int] = None,
    rescale_threshold: Optional[float] = None,
    ex2_emu_freq: Optional[int] = None,
    prefetch_k: Optional[bool] = None,
    q_in_lds: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    del deterministic
    from .interface import _dispatch_fwd

    compute_lse = bool(need_lse or return_lse)
    cfg = _build_fwd_config(
        block_m, block_n, waves_per_eu, rescale_threshold, ex2_emu_freq, prefetch_k, q_in_lds
    )
    scales = _build_scales(q_scale, k_scale, v_scale)
    out, lse = _dispatch_fwd(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=_unpack_window(window_left, window_right),
        learnable_sink=learnable_sink,
        softcap=softcap,
        num_splits=num_splits,
        pack_gqa=_unpack_pack_gqa(pack_gqa),
        return_lse=compute_lse,
        config=cfg,
        scales=scales,
    )
    if lse is None:
        lse = torch.empty((0,), dtype=torch.float32, device=q.device)
    return out, lse


@flash_attn_fwd_op.register_fake
def _flash_attn_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: int = -1,
    deterministic: bool = False,
    need_lse: bool = True,
    return_lse: bool = False,
    q_scale: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    block_m: Optional[int] = None,
    block_n: Optional[int] = None,
    waves_per_eu: Optional[int] = None,
    rescale_threshold: Optional[float] = None,
    ex2_emu_freq: Optional[int] = None,
    prefetch_k: Optional[bool] = None,
    q_in_lds: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    del (
        k,
        softmax_scale,
        causal,
        window_left,
        window_right,
        learnable_sink,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        q_scale,
        k_scale,
        v_scale,
        block_m,
        block_n,
        waves_per_eu,
        rescale_threshold,
        ex2_emu_freq,
        prefetch_k,
        q_in_lds,
    )
    b, sq, hq, _ = q.shape
    dv = v.shape[-1]
    out_dtype = torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
    out = torch.empty((b, sq, hq, dv), dtype=out_dtype, device=q.device)
    if need_lse or return_lse:
        lse = torch.empty((b, hq, sq), dtype=torch.float32, device=q.device)
    else:
        lse = torch.empty((0,), dtype=torch.float32, device=q.device)
    return out, lse


@torch.library.custom_op("fa4_amd::flash_attn_bwd", mutates_args=())
def flash_attn_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    dlse: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    deterministic: bool = False,
    compute_dq: bool = True,
    compute_dk: bool = True,
    compute_dv: bool = True,
    bwd_mode: str = "auto",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from .kernels.bwd_fa4_gfx1201 import run_fa4_bwd_gfx1201

    bwd_cfg = BwdConfig(mode=bwd_mode) if bwd_mode != "auto" else None
    dq, dk, dv, dsink = run_fa4_bwd_gfx1201(
        q,
        k,
        v,
        out,
        dout,
        lse,
        dlse=dlse,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=_unpack_window(window_left, window_right),
        learnable_sink=learnable_sink,
        softcap=softcap,
        deterministic=deterministic,
        bwd_config=bwd_cfg,
        compute_dq=compute_dq,
        compute_dk=compute_dk,
        compute_dv=compute_dv,
    )
    if dq is None:
        dq = torch.empty((0,), dtype=q.dtype, device=q.device)
    if dk is None:
        dk = torch.empty((0,), dtype=k.dtype, device=k.device)
    if dv is None:
        dv = torch.empty((0,), dtype=v.dtype, device=v.device)
    if dsink is None:
        sink_dt = learnable_sink.dtype if learnable_sink is not None else torch.float32
        dsink = torch.empty((0,), dtype=sink_dt, device=q.device)
    return dq, dk, dv, dsink


@flash_attn_bwd_op.register_fake
def _flash_attn_bwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    dlse: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    deterministic: bool = False,
    compute_dq: bool = True,
    compute_dk: bool = True,
    compute_dv: bool = True,
    bwd_mode: str = "auto",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        out,
        dout,
        lse,
        dlse,
        softmax_scale,
        causal,
        window_left,
        window_right,
        softcap,
        deterministic,
        bwd_mode,
    )
    dq = (
        torch.empty_like(q, memory_format=torch.contiguous_format)
        if compute_dq
        else torch.empty((0,), dtype=q.dtype, device=q.device)
    )
    dk = (
        torch.empty_like(k, memory_format=torch.contiguous_format)
        if compute_dk
        else torch.empty((0,), dtype=k.dtype, device=k.device)
    )
    dv = (
        torch.empty_like(v, memory_format=torch.contiguous_format)
        if compute_dv
        else torch.empty((0,), dtype=v.dtype, device=v.device)
    )
    dsink = (
        torch.empty_like(learnable_sink, memory_format=torch.contiguous_format)
        if learnable_sink is not None
        else torch.empty((0,), dtype=torch.float32, device=q.device)
    )
    return dq, dk, dv, dsink


def _setup_fwd_context(ctx, inputs, output):
    (
        q,
        k,
        v,
        softmax_scale,
        causal,
        window_left,
        window_right,
        learnable_sink,
        softcap,
        _num_splits,
        _pack_gqa,
        deterministic,
        _need_lse,
        return_lse,
        _q_scale,
        _k_scale,
        _v_scale,
        _bm,
        _bn,
        _wpe,
        _rt,
        _ex2,
        _pk,
        _ql,
    ) = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse, learnable_sink)
    ctx.softmax_scale = softmax_scale
    ctx.causal = causal
    ctx.window_left = window_left
    ctx.window_right = window_right
    ctx.softcap = softcap
    ctx.deterministic = deterministic
    ctx.return_lse = return_lse
    ctx.needs_dq = bool(q.requires_grad)
    ctx.needs_dk = bool(k.requires_grad)
    ctx.needs_dv = bool(v.requires_grad)
    ctx.needs_dsink = learnable_sink is not None and bool(learnable_sink.requires_grad)


def _backward_fwd(ctx, dout, dlse):
    q, k, v, out, lse, learnable_sink = ctx.saved_tensors
    if not ctx.return_lse:
        dlse = None
    if dout is None:
        dout = torch.zeros_like(out)
    dq, dk, dv, dsink = flash_attn_bwd_op(
        q,
        k,
        v,
        out,
        dout,
        lse,
        dlse=dlse,
        softmax_scale=ctx.softmax_scale,
        causal=ctx.causal,
        window_left=ctx.window_left,
        window_right=ctx.window_right,
        learnable_sink=learnable_sink if ctx.needs_dsink else None,
        softcap=ctx.softcap,
        deterministic=ctx.deterministic,
        compute_dq=ctx.needs_dq,
        compute_dk=ctx.needs_dk,
        compute_dv=ctx.needs_dv,
    )
    # 24 inputs to flash_attn_fwd_op:
    # 0:q, 1:k, 2:v, 3..6, 7:learnable_sink, 8..23
    return (
        dq if ctx.needs_dq else None,
        dk if ctx.needs_dk else None,
        dv if ctx.needs_dv else None,
        None,  # softmax_scale
        None,  # causal
        None,  # window_left
        None,  # window_right
        dsink if ctx.needs_dsink else None,
        None,  # softcap
        None,  # num_splits
        None,  # pack_gqa
        None,  # deterministic
        None,  # need_lse
        None,  # return_lse
        None,  # q_scale
        None,  # k_scale
        None,  # v_scale
        None,  # block_m
        None,  # block_n
        None,  # waves_per_eu
        None,  # rescale_threshold
        None,  # ex2_emu_freq
        None,  # prefetch_k
        None,  # q_in_lds
    )


flash_attn_fwd_op.register_autograd(_backward_fwd, setup_context=_setup_fwd_context)


# ==============================================================================
# Varlen Custom Ops: fa4_amd::flash_attn_varlen_fwd & flash_attn_varlen_bwd
# ==============================================================================


@torch.library.custom_op("fa4_amd::flash_attn_varlen_fwd", mutates_args=())
def flash_attn_varlen_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: int = -1,
    deterministic: bool = False,
    need_lse: bool = True,
    return_lse: bool = False,
    q_scale: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    block_m: Optional[int] = None,
    block_n: Optional[int] = None,
    waves_per_eu: Optional[int] = None,
    rescale_threshold: Optional[float] = None,
    ex2_emu_freq: Optional[int] = None,
    prefetch_k: Optional[bool] = None,
    q_in_lds: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    del deterministic
    from .interface import _dispatch_fwd

    compute_lse = bool(need_lse or return_lse)
    cfg = _build_fwd_config(
        block_m, block_n, waves_per_eu, rescale_threshold, ex2_emu_freq, prefetch_k, q_in_lds
    )
    scales = _build_scales(q_scale, k_scale, v_scale)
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
        window_size=_unpack_window(window_left, window_right),
        learnable_sink=learnable_sink,
        softcap=softcap,
        num_splits=num_splits,
        pack_gqa=_unpack_pack_gqa(pack_gqa),
        return_lse=compute_lse,
        config=cfg,
        scales=scales,
    )
    if lse is None:
        lse = torch.empty((0,), dtype=torch.float32, device=q.device)
    return out, lse


@flash_attn_varlen_fwd_op.register_fake
def _flash_attn_varlen_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: int = -1,
    deterministic: bool = False,
    need_lse: bool = True,
    return_lse: bool = False,
    q_scale: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    block_m: Optional[int] = None,
    block_n: Optional[int] = None,
    waves_per_eu: Optional[int] = None,
    rescale_threshold: Optional[float] = None,
    ex2_emu_freq: Optional[int] = None,
    prefetch_k: Optional[bool] = None,
    q_in_lds: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    del (
        k,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        seqused_q,
        seqused_k,
        softmax_scale,
        causal,
        window_left,
        window_right,
        learnable_sink,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        q_scale,
        k_scale,
        v_scale,
        block_m,
        block_n,
        waves_per_eu,
        rescale_threshold,
        ex2_emu_freq,
        prefetch_k,
        q_in_lds,
    )
    dv = v.shape[-1]
    out_dtype = torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
    out = torch.empty((*q.shape[:-1], dv), dtype=out_dtype, device=q.device)
    if need_lse or return_lse:
        if cu_seqlens_q is not None:
            lse = torch.empty((q.shape[1], q.shape[0]), dtype=torch.float32, device=q.device)
        else:
            lse = torch.empty((q.shape[0], q.shape[2], q.shape[1]), dtype=torch.float32, device=q.device)
    else:
        lse = torch.empty((0,), dtype=torch.float32, device=q.device)
    return out, lse


@torch.library.custom_op("fa4_amd::flash_attn_varlen_bwd", mutates_args=())
def flash_attn_varlen_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    dlse: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    deterministic: bool = False,
    compute_dq: bool = True,
    compute_dk: bool = True,
    compute_dv: bool = True,
    bwd_mode: str = "auto",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from .kernels.bwd_fa4_gfx1201 import run_fa4_bwd_gfx1201

    bwd_cfg = BwdConfig(mode=bwd_mode) if bwd_mode != "auto" else None
    dq, dk, dv, dsink = run_fa4_bwd_gfx1201(
        q,
        k,
        v,
        out,
        dout,
        lse,
        dlse=dlse,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=_unpack_window(window_left, window_right),
        learnable_sink=learnable_sink,
        softcap=softcap,
        deterministic=deterministic,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        bwd_config=bwd_cfg,
        compute_dq=compute_dq,
        compute_dk=compute_dk,
        compute_dv=compute_dv,
    )
    if dq is None:
        dq = torch.empty((0,), dtype=q.dtype, device=q.device)
    if dk is None:
        dk = torch.empty((0,), dtype=k.dtype, device=k.device)
    if dv is None:
        dv = torch.empty((0,), dtype=v.dtype, device=v.device)
    if dsink is None:
        sink_dt = learnable_sink.dtype if learnable_sink is not None else torch.float32
        dsink = torch.empty((0,), dtype=sink_dt, device=q.device)
    return dq, dk, dv, dsink


@flash_attn_varlen_bwd_op.register_fake
def _flash_attn_varlen_bwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    dlse: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_left: int = -1,
    window_right: int = -1,
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    deterministic: bool = False,
    compute_dq: bool = True,
    compute_dk: bool = True,
    compute_dv: bool = True,
    bwd_mode: str = "auto",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        out,
        dout,
        lse,
        dlse,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        seqused_q,
        seqused_k,
        softmax_scale,
        causal,
        window_left,
        window_right,
        softcap,
        deterministic,
        bwd_mode,
    )
    dq = (
        torch.empty_like(q, memory_format=torch.contiguous_format)
        if compute_dq
        else torch.empty((0,), dtype=q.dtype, device=q.device)
    )
    dk = (
        torch.empty_like(k, memory_format=torch.contiguous_format)
        if compute_dk
        else torch.empty((0,), dtype=k.dtype, device=k.device)
    )
    dv = (
        torch.empty_like(v, memory_format=torch.contiguous_format)
        if compute_dv
        else torch.empty((0,), dtype=v.dtype, device=v.device)
    )
    dsink = (
        torch.empty_like(learnable_sink, memory_format=torch.contiguous_format)
        if learnable_sink is not None
        else torch.empty((0,), dtype=torch.float32, device=q.device)
    )
    return dq, dk, dv, dsink


def _setup_varlen_fwd_context(ctx, inputs, output):
    (
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        seqused_q,
        seqused_k,
        softmax_scale,
        causal,
        window_left,
        window_right,
        learnable_sink,
        softcap,
        _num_splits,
        _pack_gqa,
        deterministic,
        _need_lse,
        return_lse,
        _q_scale,
        _k_scale,
        _v_scale,
        _bm,
        _bn,
        _wpe,
        _rt,
        _ex2,
        _pk,
        _ql,
    ) = inputs
    out, lse = output
    ctx.save_for_backward(
        q, k, v, out, lse, learnable_sink, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k
    )
    ctx.max_seqlen_q = max_seqlen_q
    ctx.max_seqlen_k = max_seqlen_k
    ctx.softmax_scale = softmax_scale
    ctx.causal = causal
    ctx.window_left = window_left
    ctx.window_right = window_right
    ctx.softcap = softcap
    ctx.deterministic = deterministic
    ctx.return_lse = return_lse
    ctx.needs_dq = bool(q.requires_grad)
    ctx.needs_dk = bool(k.requires_grad)
    ctx.needs_dv = bool(v.requires_grad)
    ctx.needs_dsink = learnable_sink is not None and bool(learnable_sink.requires_grad)


def _backward_varlen_fwd(ctx, dout, dlse):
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
    ) = ctx.saved_tensors
    if not ctx.return_lse:
        dlse = None
    if dout is None:
        dout = torch.zeros_like(out)
    dq, dk, dv, dsink = flash_attn_varlen_bwd_op(
        q,
        k,
        v,
        out,
        dout,
        lse,
        dlse=dlse,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=ctx.max_seqlen_q,
        max_seqlen_k=ctx.max_seqlen_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        softmax_scale=ctx.softmax_scale,
        causal=ctx.causal,
        window_left=ctx.window_left,
        window_right=ctx.window_right,
        learnable_sink=learnable_sink if ctx.needs_dsink else None,
        softcap=ctx.softcap,
        deterministic=ctx.deterministic,
        compute_dq=ctx.needs_dq,
        compute_dk=ctx.needs_dk,
        compute_dv=ctx.needs_dv,
    )
    # 30 inputs to flash_attn_varlen_fwd_op:
    # 0:q, 1:k, 2:v, 3..12, 13:learnable_sink, 14..29
    return (
        dq if ctx.needs_dq else None,
        dk if ctx.needs_dk else None,
        dv if ctx.needs_dv else None,
        *((None,) * 10),
        dsink if ctx.needs_dsink else None,
        *((None,) * 16),
    )


flash_attn_varlen_fwd_op.register_autograd(
    _backward_varlen_fwd, setup_context=_setup_varlen_fwd_context
)


__all__ = [
    "flash_attn_bwd_op",
    "flash_attn_fwd_op",
    "flash_attn_varlen_bwd_op",
    "flash_attn_varlen_fwd_op",
]
