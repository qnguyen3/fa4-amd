# SPDX-License-Identifier: MIT
"""FlashAttention-4 backward Stage 3 postprocess kernel for AMD RDNA 4 (gfx1201).

Scales the FP32 atomic ``dQ_accum`` buffer by ``softmax_scale`` and converts to
the target query dtype (``bf16`` or ``fp16``):
    dQ[b, i, h, d] = cast(dQ_accum[b, i, h, d] * sm_scale)

Inactive padded tail rows (when ``seqused_q`` is provided) are written as exact
``0.0``. Supports both dense BSHD and packed varlen THD layouts.
"""

from functools import lru_cache
from typing import Optional

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Vector as Vec

from ._common import (
    as_global_ptr,
    check_rdna4_arch,
    current_raw_stream,
    get_dummy_i32,
    run_compiled,
)


def _dtype_str(torch_dtype) -> str:
    import torch

    if torch_dtype == torch.bfloat16:
        return "bf16"
    if torch_dtype == torch.float16:
        return "f16"
    raise ValueError(f"bwd_postprocess supports bf16/f16, got {torch_dtype!r}")


def _fly_dtype(dtype_str: str):
    if dtype_str == "bf16":
        return fx.BFloat16
    if dtype_str == "f16":
        return fx.Float16
    raise ValueError(f"Unsupported dtype_str {dtype_str!r}")


def build_bwd_postprocess_gfx1201_module(
    head_dim_qk: int,
    out_dtype_str: str = "bf16",
    has_cu_seqlens_q: bool = False,
    has_seqused_q: bool = False,
):
    """Build FlyDSL Stage-3 ``dQ_accum -> dQ`` scale+cast kernel for ``gfx1201``."""
    assert head_dim_qk >= 1
    out_numeric = _fly_dtype(out_dtype_str)

    WARP_SIZE = 32
    NUM_WAVES = 4
    BLOCK_SIZE = NUM_WAVES * WARP_SIZE

    VEC = 4 if (head_dim_qk % 4 == 0) else 1
    NUM_CHUNKS = head_dim_qk // VEC
    SUB_LANES = 32
    if VEC == 4 and NUM_CHUNKS <= 8:
        SUB_LANES = 8
    elif VEC == 4 and NUM_CHUNKS <= 16:
        SUB_LANES = 16
    ITERS = (NUM_CHUNKS + SUB_LANES - 1) // SUB_LANES
    NEEDS_GUARD = (ITERS * SUB_LANES) != NUM_CHUNKS
    ROWS_PER_WG = BLOCK_SIZE // SUB_LANES

    kernel_tag = (
        f"fa4_bwd_post_gfx1201_{out_dtype_str}_d{head_dim_qk}_sl{SUB_LANES}"
        f"_cu{int(has_cu_seqlens_q)}_su{int(has_seqused_q)}"
    )

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def bwd_postprocess_kernel(
        DQ_ACCUM: fx.Tensor,
        DQ_OUT: fx.Tensor,
        CU_SEQLENS_Q: fx.Tensor,
        SEQUSED_Q: fx.Tensor,
        batch_size: fx.Int32,
        num_heads_q: fx.Int32,
        max_seqlen_q: fx.Int32,
        stride_dqa_b: fx.Int64,
        stride_dqa_s: fx.Int64,
        stride_dqa_h: fx.Int64,
        stride_dq_b: fx.Int64,
        stride_dq_s: fx.Int64,
        stride_dq_h: fx.Int64,
        sm_scale: fx.Float32,
    ):
        dqa_ptr = as_global_ptr(DQ_ACCUM, fx.Float32)
        dq_ptr = as_global_ptr(DQ_OUT, out_numeric)
        cu_ptr = as_global_ptr(CU_SEQLENS_Q, fx.Int32)
        su_ptr = as_global_ptr(SEQUSED_Q, fx.Int32)

        tid = fx.Int64(gpu.thread_idx.x)
        head_idx = fx.Int64(gpu.block_idx.x)
        q_tile_idx = fx.Int64(gpu.block_idx.y)
        batch_idx = fx.Int64(gpu.block_idx.z)

        row_in_wg = tid // fx.Int64(SUB_LANES)
        lane = tid % fx.Int64(SUB_LANES)
        q_local = q_tile_idx * fx.Int64(ROWS_PER_WG) + row_in_wg
        max_sq_i64 = fx.Int64(max_seqlen_q)

        if q_local < max_sq_i64:
            if const_expr(has_cu_seqlens_q):
                seq_start = fx.Int64(fx.ptr_load(cu_ptr + batch_idx))
                seq_end = fx.Int64(fx.ptr_load(cu_ptr + (batch_idx + fx.Int64(1))))
                seq_phys = seq_end - seq_start
                if const_expr(has_seqused_q):
                    raw_used = fx.Int64(fx.ptr_load(su_ptr + batch_idx))
                    nonneg_used = (raw_used > fx.Int64(0)).select(raw_used, fx.Int64(0))
                    seq_used = (nonneg_used < seq_phys).select(nonneg_used, seq_phys)
                else:
                    seq_used = seq_phys
                in_phys = q_local < seq_phys
                in_active = q_local < seq_used
                q_coord = seq_start + q_local
                b_coord = fx.Int64(0)
            else:
                if const_expr(has_seqused_q):
                    raw_used = fx.Int64(fx.ptr_load(su_ptr + batch_idx))
                    nonneg_used = (raw_used > fx.Int64(0)).select(raw_used, fx.Int64(0))
                    seq_used = (nonneg_used < max_sq_i64).select(nonneg_used, max_sq_i64)
                    in_active = q_local < seq_used
                else:
                    in_active = q_local < max_sq_i64
                in_phys = q_local < max_sq_i64
                q_coord = q_local
                b_coord = batch_idx

            if in_phys:
                dqa_row_base = (
                    b_coord * stride_dqa_b
                    + q_coord * stride_dqa_s
                    + head_idx * stride_dqa_h
                )
                dq_row_base = (
                    b_coord * stride_dq_b
                    + q_coord * stride_dq_s
                    + head_idx * stride_dq_h
                )

                if const_expr(VEC > 1):
                    scale_vec = Vec.from_elements([sm_scale], fx.Float32).broadcast_to(
                        VEC
                    )
                    zero_out = Vec.filled(VEC, 0.0, out_numeric)
                else:
                    zero_out = out_numeric(0.0)

                for ci in range_constexpr(ITERS):
                    chunk_idx = lane + fx.Int64(ci * SUB_LANES)
                    d_off = chunk_idx * fx.Int64(VEC)
                    if const_expr(NEEDS_GUARD):
                        if chunk_idx < fx.Int64(NUM_CHUNKS):
                            if const_expr(VEC > 1):
                                if in_active:
                                    v = Vec(
                                        fx.make_view(
                                            fx.add_offset(dqa_ptr, dqa_row_base + d_off),
                                            fx.make_layout(VEC, 1),
                                        ).load()
                                    )
                                    fx.make_view(
                                        fx.add_offset(dq_ptr, dq_row_base + d_off),
                                        fx.make_layout(VEC, 1),
                                    ).store(Vec(v * scale_vec).to(out_numeric))
                                else:
                                    fx.make_view(
                                        fx.add_offset(dq_ptr, dq_row_base + d_off),
                                        fx.make_layout(VEC, 1),
                                    ).store(zero_out)
                            else:
                                if in_active:
                                    s = fx.Float32(
                                        fx.ptr_load(dqa_ptr + (dqa_row_base + d_off))
                                    )
                                    fx.ptr_store(
                                        (s * sm_scale).to(out_numeric),
                                        dq_ptr + (dq_row_base + d_off),
                                    )
                                else:
                                    fx.ptr_store(
                                        zero_out, dq_ptr + (dq_row_base + d_off)
                                    )
                    else:
                        if const_expr(VEC > 1):
                            if in_active:
                                v = Vec(
                                    fx.make_view(
                                        fx.add_offset(dqa_ptr, dqa_row_base + d_off),
                                        fx.make_layout(VEC, 1),
                                    ).load()
                                )
                                fx.make_view(
                                    fx.add_offset(dq_ptr, dq_row_base + d_off),
                                    fx.make_layout(VEC, 1),
                                ).store(Vec(v * scale_vec).to(out_numeric))
                            else:
                                fx.make_view(
                                    fx.add_offset(dq_ptr, dq_row_base + d_off),
                                    fx.make_layout(VEC, 1),
                                ).store(zero_out)
                        else:
                            if in_active:
                                s = fx.Float32(
                                    fx.ptr_load(dqa_ptr + (dqa_row_base + d_off))
                                )
                                fx.ptr_store(
                                    (s * sm_scale).to(out_numeric),
                                    dq_ptr + (dq_row_base + d_off),
                                )
                            else:
                                fx.ptr_store(zero_out, dq_ptr + (dq_row_base + d_off))

    @flyc.jit
    def launch_bwd_postprocess(
        DQ_ACCUM: fx.Tensor,
        DQ_OUT: fx.Tensor,
        CU_SEQLENS_Q: fx.Tensor,
        SEQUSED_Q: fx.Tensor,
        batch_size: fx.Int32,
        num_heads_q: fx.Int32,
        max_seqlen_q: fx.Int32,
        stride_dqa_b: fx.Int64,
        stride_dqa_s: fx.Int64,
        stride_dqa_h: fx.Int64,
        stride_dq_b: fx.Int64,
        stride_dq_s: fx.Int64,
        stride_dq_h: fx.Int64,
        sm_scale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        grid_q = (fx.Uint64(max_seqlen_q) + fx.Uint64(ROWS_PER_WG - 1)) // fx.Uint64(
            ROWS_PER_WG
        )
        bwd_postprocess_kernel._func.__name__ = kernel_tag
        kernel_attrs = {
            "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
        }
        launcher = bwd_postprocess_kernel(
            DQ_ACCUM,
            DQ_OUT,
            CU_SEQLENS_Q,
            SEQUSED_Q,
            batch_size,
            num_heads_q,
            max_seqlen_q,
            stride_dqa_b,
            stride_dqa_s,
            stride_dqa_h,
            stride_dq_b,
            stride_dq_s,
            stride_dq_h,
            sm_scale,
            value_attrs=kernel_attrs,
        )
        launcher.launch(
            grid=(fx.Uint64(num_heads_q), grid_q, fx.Uint64(batch_size)),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
        )

    def _launch(*args, **kwargs):
        stream = kwargs.pop("stream", fx.Stream(None))
        run_compiled(launch_bwd_postprocess, *args, stream)

    _launch._jit_fn = launch_bwd_postprocess
    return _launch


from ..cache_utils import register_lru_cache as _register_lru_cache


@_register_lru_cache(maxsize=64)
def get_cached_bwd_postprocess_gfx1201(
    device_index: int,
    head_dim_qk: int,
    out_dtype_str: str,
    has_cu_seqlens_q: bool,
    has_seqused_q: bool,
):
    from ..cache_utils import get_persistent_launcher

    spec_key = (head_dim_qk, out_dtype_str, has_cu_seqlens_q, has_seqused_q)
    return get_persistent_launcher(
        kernel_family="fa4_bwd_postprocess",
        device_index=device_index,
        source_files=(__file__,),
        spec_key=spec_key,
        disk_cacheable=True,
        builder_fn=lambda: build_bwd_postprocess_gfx1201_module(
            head_dim_qk=head_dim_qk,
            out_dtype_str=out_dtype_str,
            has_cu_seqlens_q=has_cu_seqlens_q,
            has_seqused_q=has_seqused_q,
        ),
    )


def run_bwd_postprocess_gfx1201(
    dq_accum,
    dq_out,
    *,
    softmax_scale: float,
    cu_seqlens_q=None,
    seqused_q=None,
    max_seqlen_q: Optional[int] = None,
):
    """Run Stage-3 backward postprocess: ``dq_out = cast(dq_accum * softmax_scale)``."""
    import torch

    dev_idx = dq_accum.device.index
    check_rdna4_arch(dev_idx)

    is_cu_q = cu_seqlens_q is not None
    is_su_q = seqused_q is not None
    out_dtype_str = _dtype_str(dq_out.dtype)
    if dq_accum.stride(-1) != 1:
        dq_accum = dq_accum.contiguous()
    dq_work = dq_out if dq_out.stride(-1) == 1 else torch.empty_like(dq_out, memory_format=torch.contiguous_format)

    if is_cu_q:
        total_q, num_heads_q, head_dim_qk = dq_work.shape
        batch_size = int(cu_seqlens_q.shape[0]) - 1
        max_sq = int(max_seqlen_q) if max_seqlen_q is not None else int(total_q)
        stride_dqa_b, stride_dqa_s, stride_dqa_h = (
            0,
            dq_accum.stride(0),
            dq_accum.stride(1),
        )
        stride_dq_b, stride_dq_s, stride_dq_h = 0, dq_work.stride(0), dq_work.stride(1)
    else:
        batch_size, phys_sq, num_heads_q, head_dim_qk = dq_work.shape
        max_sq = phys_sq if max_seqlen_q is None else min(int(max_seqlen_q), phys_sq)
        total_q = phys_sq
        if max_sq < phys_sq:
            dq_work[:, max_sq:].zero_()
        stride_dqa_b, stride_dqa_s, stride_dqa_h = (
            dq_accum.stride(0),
            dq_accum.stride(1),
            dq_accum.stride(2),
        )
        stride_dq_b, stride_dq_s, stride_dq_h = (
            dq_work.stride(0),
            dq_work.stride(1),
            dq_work.stride(2),
        )

    if batch_size == 0 or max_sq == 0 or total_q == 0 or num_heads_q == 0:
        if dq_work is not dq_out:
            dq_out.copy_(dq_work)
        return dq_out

    dummy_i32 = get_dummy_i32(dq_accum.device)
    cu_arg = cu_seqlens_q.contiguous() if is_cu_q else dummy_i32
    su_arg = seqused_q.contiguous() if is_su_q else dummy_i32

    stream = fx.Stream(current_raw_stream(dev_idx))
    launcher = get_cached_bwd_postprocess_gfx1201(
        dev_idx,
        int(head_dim_qk),
        out_dtype_str,
        is_cu_q,
        is_su_q,
    )
    launcher(
        dq_accum,
        dq_work,
        cu_arg,
        su_arg,
        int(batch_size),
        int(num_heads_q),
        int(max_sq),
        int(stride_dqa_b),
        int(stride_dqa_s),
        int(stride_dqa_h),
        int(stride_dq_b),
        int(stride_dq_s),
        int(stride_dq_h),
        float(softmax_scale),
        stream=stream,
    )
    if dq_work is not dq_out:
        dq_out.copy_(dq_work)
    return dq_out
