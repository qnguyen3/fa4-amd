# SPDX-License-Identifier: MIT
"""FlashAttention-4 backward Stage 1 preprocess kernel for AMD RDNA 4 (gfx1201).

Computes per-query-row dot product in FP32:
    D[b, h, i] = sum_{d=0}^{D_v-1} dO[b, h, i, d] * O[b, h, i, d]  (- dLSE[b, h, i] if given)

Optionally:
  - Zeros the FP32 ``dQ_accum`` buffer in the same pass (for fused atomic backward).
  - Computes bitwise-deterministic ``dsink[h] = sum_{b, i} (-p_sink[b, h, i] * D[b, h, i])``
    when ``learnable_sink`` is active (1 WG per query head, zero atomics).

Supports both dense BSHD ``(B, Sq, H, D)`` and packed varlen THD ``(total_q, H, D)``
with optional ``cu_seqlens_q`` and ``seqused_q``.
"""

from functools import lru_cache
from typing import Optional, Tuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Vector as Vec

from ._common import (
    LOG2E,
    as_global_ptr,
    check_gfx1201_arch,
    current_raw_stream,
    get_dummy_f32,
    get_dummy_i32,
    run_compiled,
)


def _dtype_str(torch_dtype) -> str:
    import torch

    if torch_dtype == torch.bfloat16:
        return "bf16"
    if torch_dtype == torch.float16:
        return "f16"
    if torch_dtype == torch.float32:
        return "f32"
    raise ValueError(f"Unsupported dtype {torch_dtype!r}")


def _fly_dtype(dtype_str: str):
    if dtype_str == "bf16":
        return fx.BFloat16
    if dtype_str == "f16":
        return fx.Float16
    if dtype_str == "f32":
        return fx.Float32
    raise ValueError(f"Unsupported dtype_str {dtype_str!r}")


def build_bwd_preprocess_gfx1201_module(
    head_dim_v: int,
    head_dim_qk: int,
    dtype_str: str = "bf16",
    zero_dq_accum: bool = False,
    has_dlse: bool = False,
    has_cu_seqlens_q: bool = False,
    has_seqused_q: bool = False,
):
    """Build FlyDSL Stage-1 backward preprocess kernel (``D`` + optional zero ``dQ_accum``)."""
    assert head_dim_v >= 1
    assert head_dim_qk >= 1
    assert dtype_str in ("bf16", "f16"), f"Unsupported dtype_str {dtype_str!r}"
    elem_numeric = _fly_dtype(dtype_str)

    WARP_SIZE = 32
    NUM_WAVES = 4
    BLOCK_SIZE = NUM_WAVES * WARP_SIZE

    VEC_V = 8 if (head_dim_v % 8 == 0) else 1
    NUM_CHUNKS_V = head_dim_v // VEC_V
    # Pack multiple query rows per wave32 when head_dim_v <= 128 for 100% lane utilization.
    SUB_LANES = 32
    if VEC_V == 8 and NUM_CHUNKS_V <= 8:
        SUB_LANES = 8
    elif VEC_V == 8 and NUM_CHUNKS_V <= 16:
        SUB_LANES = 16
    ITERS_V = (NUM_CHUNKS_V + SUB_LANES - 1) // SUB_LANES
    NEEDS_V_GUARD = (ITERS_V * SUB_LANES) != NUM_CHUNKS_V
    ROWS_PER_WAVE = WARP_SIZE // SUB_LANES
    # Unroll multiple rows per thread to issue multiple 128-bit O/dO loads in flight
    # before butterfly reduction (hides GDDR6 latency and cuts WG launch overhead).
    ROWS_PER_THREAD = (
        4
        if (VEC_V == 8 and not NEEDS_V_GUARD and not zero_dq_accum and not has_dlse)
        else 1
    )
    ROWS_PER_WG = NUM_WAVES * ROWS_PER_WAVE * ROWS_PER_THREAD
    REDUCE_STEPS = SUB_LANES.bit_length() - 1

    VEC_DQ = 4 if (head_dim_qk % 4 == 0) else 1
    NUM_CHUNKS_DQ = head_dim_qk // VEC_DQ
    ITERS_DQ = (NUM_CHUNKS_DQ + SUB_LANES - 1) // SUB_LANES
    NEEDS_DQ_GUARD = (ITERS_DQ * SUB_LANES) != NUM_CHUNKS_DQ

    kernel_tag = (
        f"fa4_bwd_pre_gfx1201_{dtype_str}_dv{head_dim_v}_dqk{head_dim_qk}_sl{SUB_LANES}_rt{ROWS_PER_THREAD}"
        f"_zdq{int(zero_dq_accum)}_dlse{int(has_dlse)}"
        f"_cu{int(has_cu_seqlens_q)}_su{int(has_seqused_q)}"
    )

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def bwd_preprocess_kernel(
        O: fx.Tensor,
        DO: fx.Tensor,
        D_OUT: fx.Tensor,
        DLSE: fx.Tensor,
        DQ_ACCUM: fx.Tensor,
        CU_SEQLENS_Q: fx.Tensor,
        SEQUSED_Q: fx.Tensor,
        batch_size: fx.Int32,
        num_heads_q: fx.Int32,
        max_seqlen_q: fx.Int32,
        total_q_tokens: fx.Int32,
        stride_ob: fx.Int64,
        stride_os: fx.Int64,
        stride_oh: fx.Int64,
        stride_dob: fx.Int64,
        stride_dos: fx.Int64,
        stride_doh: fx.Int64,
        stride_dlse_b: fx.Int64,
        stride_dlse_h: fx.Int64,
        stride_dlse_s: fx.Int64,
        stride_dqa_b: fx.Int64,
        stride_dqa_s: fx.Int64,
        stride_dqa_h: fx.Int64,
    ):
        o_ptr = as_global_ptr(O, elem_numeric)
        do_ptr = as_global_ptr(DO, elem_numeric)
        d_ptr = as_global_ptr(D_OUT, fx.Float32)
        dlse_ptr = as_global_ptr(DLSE, fx.Float32)
        dqa_ptr = as_global_ptr(DQ_ACCUM, fx.Float32)
        cu_ptr = as_global_ptr(CU_SEQLENS_Q, fx.Int32)
        su_ptr = as_global_ptr(SEQUSED_Q, fx.Int32)

        tid = fx.Int64(gpu.thread_idx.x)
        # 3D grid: (num_heads_q, ceil(max_seqlen_q / ROWS_PER_WG), batch_size)
        # Putting head_idx on block_idx.x makes concurrent WGs sweep contiguous
        # BSHD token-head slabs in L2/GDDR6 and eliminates all Int64 div/mod.
        head_idx = fx.Int64(gpu.block_idx.x)
        q_tile_idx = fx.Int64(gpu.block_idx.y)
        batch_idx = fx.Int64(gpu.block_idx.z)

        row_in_wg = tid // fx.Int64(SUB_LANES)
        lane = tid % fx.Int64(SUB_LANES)
        num_heads_i64 = fx.Int64(num_heads_q)
        max_sq_i64 = fx.Int64(max_seqlen_q)
        total_q_i64 = fx.Int64(total_q_tokens)

        if const_expr(has_cu_seqlens_q):
            seq_start = fx.Int64(fx.ptr_load(cu_ptr + batch_idx))
            seq_end = fx.Int64(fx.ptr_load(cu_ptr + (batch_idx + fx.Int64(1))))
            seq_phys = seq_end - seq_start
            if const_expr(has_seqused_q):
                seq_used = fx.Int64(fx.ptr_load(su_ptr + batch_idx))
            else:
                seq_used = seq_phys
            b_coord = fx.Int64(0)
            d_bh_base = head_idx * total_q_i64 + seq_start
        else:
            seq_start = fx.Int64(0)
            seq_phys = max_sq_i64
            if const_expr(has_seqused_q):
                seq_used = fx.Int64(fx.ptr_load(su_ptr + batch_idx))
            else:
                seq_used = max_sq_i64
            b_coord = batch_idx
            d_bh_base = (batch_idx * num_heads_i64 + head_idx) * total_q_i64

        o_bh_base = b_coord * stride_ob + head_idx * stride_oh
        do_bh_base = b_coord * stride_dob + head_idx * stride_doh
        q_tile_base = q_tile_idx * fx.Int64(ROWS_PER_WG)

        c_zero_f = fx.Float32(0.0)
        w32 = fx.Int32(WARP_SIZE)

        if const_expr(ROWS_PER_THREAD > 1):
            # Fast batched multi-row path: issue all ROWS_PER_THREAD O & dO vector
            # loads in flight before reducing, hiding GDDR6 read latency.
            q_base_r = q_tile_base + row_in_wg * fx.Int64(ROWS_PER_THREAD)
            all_active = (q_base_r + fx.Int64(ROWS_PER_THREAD - 1)) < seq_used
            if all_active:
                o_vecs = []
                do_vecs = []
                for r in range_constexpr(ROWS_PER_THREAD):
                    q_coord = seq_start + q_base_r + fx.Int64(r)
                    o_rb = o_bh_base + q_coord * stride_os
                    do_rb = do_bh_base + q_coord * stride_dos
                    ov_list = []
                    dov_list = []
                    for ci in range_constexpr(ITERS_V):
                        chunk_idx = lane + fx.Int64(ci * SUB_LANES)
                        d_off = chunk_idx * fx.Int64(VEC_V)
                        if const_expr(NEEDS_V_GUARD):
                            if chunk_idx < fx.Int64(NUM_CHUNKS_V):
                                ov_list.append(
                                    Vec(
                                        fx.make_view(
                                            fx.add_offset(o_ptr, o_rb + d_off),
                                            fx.make_layout(VEC_V, 1),
                                        ).load()
                                    )
                                )
                                dov_list.append(
                                    Vec(
                                        fx.make_view(
                                            fx.add_offset(do_ptr, do_rb + d_off),
                                            fx.make_layout(VEC_V, 1),
                                        ).load()
                                    )
                                )
                        else:
                            ov_list.append(
                                Vec(
                                    fx.make_view(
                                        fx.add_offset(o_ptr, o_rb + d_off),
                                        fx.make_layout(VEC_V, 1),
                                    ).load()
                                )
                            )
                            dov_list.append(
                                Vec(
                                    fx.make_view(
                                        fx.add_offset(do_ptr, do_rb + d_off),
                                        fx.make_layout(VEC_V, 1),
                                    ).load()
                                )
                            )
                    o_vecs.append(ov_list)
                    do_vecs.append(dov_list)

                accs = []
                for r in range_constexpr(ROWS_PER_THREAD):
                    acc = c_zero_f
                    if const_expr(not NEEDS_V_GUARD):
                        for ci in range_constexpr(ITERS_V):
                            ov = o_vecs[r][ci].to(fx.Float32)
                            dov = do_vecs[r][ci].to(fx.Float32)
                            prod = ov * dov
                            for j in range_constexpr(VEC_V):
                                acc = acc + prod[j]
                    else:
                        q_coord = seq_start + q_base_r + fx.Int64(r)
                        o_rb = o_bh_base + q_coord * stride_os
                        do_rb = do_bh_base + q_coord * stride_dos
                        for ci in range_constexpr(ITERS_V):
                            chunk_idx = lane + fx.Int64(ci * SUB_LANES)
                            d_off = chunk_idx * fx.Int64(VEC_V)
                            if chunk_idx < fx.Int64(NUM_CHUNKS_V):
                                ov = Vec(
                                    fx.make_view(
                                        fx.add_offset(o_ptr, o_rb + d_off),
                                        fx.make_layout(VEC_V, 1),
                                    ).load()
                                ).to(fx.Float32)
                                dov = Vec(
                                    fx.make_view(
                                        fx.add_offset(do_ptr, do_rb + d_off),
                                        fx.make_layout(VEC_V, 1),
                                    ).load()
                                ).to(fx.Float32)
                                prod = ov * dov
                                for j in range_constexpr(VEC_V):
                                    acc = acc + prod[j]
                    for shift in range_constexpr(REDUCE_STEPS):
                        delta = fx.Int32((SUB_LANES >> 1) >> shift)
                        acc = acc + fx.Float32(acc).shuffle_xor(delta, w32)
                    accs.append(acc)

                if lane == fx.Int64(0):
                    d_vec = Vec.from_elements(accs, fx.Float32)
                    fx.make_view(
                        fx.add_offset(d_ptr, d_bh_base + q_base_r),
                        fx.make_layout(ROWS_PER_THREAD, 1),
                    ).store(d_vec)
            else:
                for r in range_constexpr(ROWS_PER_THREAD):
                    q_local = q_base_r + fx.Int64(r)
                    if q_local < seq_phys:
                        acc = c_zero_f
                        if q_local < seq_used:
                            q_coord = seq_start + q_local
                            o_rb = o_bh_base + q_coord * stride_os
                            do_rb = do_bh_base + q_coord * stride_dos
                            for ci in range_constexpr(ITERS_V):
                                chunk_idx = lane + fx.Int64(ci * SUB_LANES)
                                d_off = chunk_idx * fx.Int64(VEC_V)
                                if const_expr(NEEDS_V_GUARD):
                                    if chunk_idx < fx.Int64(NUM_CHUNKS_V):
                                        ov = Vec(
                                            fx.make_view(
                                                fx.add_offset(o_ptr, o_rb + d_off),
                                                fx.make_layout(VEC_V, 1),
                                            ).load()
                                        ).to(fx.Float32)
                                        dov = Vec(
                                            fx.make_view(
                                                fx.add_offset(do_ptr, do_rb + d_off),
                                                fx.make_layout(VEC_V, 1),
                                            ).load()
                                        ).to(fx.Float32)
                                        prod = ov * dov
                                        for j in range_constexpr(VEC_V):
                                            acc = acc + prod[j]
                                else:
                                    ov = Vec(
                                        fx.make_view(
                                            fx.add_offset(o_ptr, o_rb + d_off),
                                            fx.make_layout(VEC_V, 1),
                                        ).load()
                                    ).to(fx.Float32)
                                    dov = Vec(
                                        fx.make_view(
                                            fx.add_offset(do_ptr, do_rb + d_off),
                                            fx.make_layout(VEC_V, 1),
                                        ).load()
                                    ).to(fx.Float32)
                                    prod = ov * dov
                                    for j in range_constexpr(VEC_V):
                                        acc = acc + prod[j]
                        for shift in range_constexpr(REDUCE_STEPS):
                            delta = fx.Int32((SUB_LANES >> 1) >> shift)
                            acc = acc + fx.Float32(acc).shuffle_xor(delta, w32)
                        if lane == fx.Int64(0):
                            fx.ptr_store(acc, d_ptr + (d_bh_base + q_local))
        else:
            q_local = q_tile_base + row_in_wg
            if q_local < seq_phys:
                in_active = q_local < seq_used
                q_coord = seq_start + q_local
                acc = c_zero_f

                if in_active:
                    o_row_base = o_bh_base + q_coord * stride_os
                    do_row_base = do_bh_base + q_coord * stride_dos
                    for ci in range_constexpr(ITERS_V):
                        chunk_idx = lane + fx.Int64(ci * SUB_LANES)
                        d_off = chunk_idx * fx.Int64(VEC_V)
                        if const_expr(NEEDS_V_GUARD):
                            if chunk_idx < fx.Int64(NUM_CHUNKS_V):
                                if const_expr(VEC_V > 1):
                                    ov = Vec(
                                        fx.make_view(
                                            fx.add_offset(o_ptr, o_row_base + d_off),
                                            fx.make_layout(VEC_V, 1),
                                        ).load()
                                    ).to(fx.Float32)
                                    dov = Vec(
                                        fx.make_view(
                                            fx.add_offset(do_ptr, do_row_base + d_off),
                                            fx.make_layout(VEC_V, 1),
                                        ).load()
                                    ).to(fx.Float32)
                                    prod = ov * dov
                                    for j in range_constexpr(VEC_V):
                                        acc = acc + prod[j]
                                else:
                                    os_val = fx.ptr_load(o_ptr + (o_row_base + d_off)).to(
                                        fx.Float32
                                    )
                                    dos_val = fx.ptr_load(
                                        do_ptr + (do_row_base + d_off)
                                    ).to(fx.Float32)
                                    acc = acc + os_val * dos_val
                        else:
                            if const_expr(VEC_V > 1):
                                ov = Vec(
                                    fx.make_view(
                                        fx.add_offset(o_ptr, o_row_base + d_off),
                                        fx.make_layout(VEC_V, 1),
                                    ).load()
                                ).to(fx.Float32)
                                dov = Vec(
                                    fx.make_view(
                                        fx.add_offset(do_ptr, do_row_base + d_off),
                                        fx.make_layout(VEC_V, 1),
                                    ).load()
                                ).to(fx.Float32)
                                prod = ov * dov
                                for j in range_constexpr(VEC_V):
                                    acc = acc + prod[j]
                            else:
                                os_val = fx.ptr_load(o_ptr + (o_row_base + d_off)).to(
                                    fx.Float32
                                )
                                dos_val = fx.ptr_load(
                                    do_ptr + (do_row_base + d_off)
                                ).to(fx.Float32)
                                acc = acc + os_val * dos_val

                # Sub-wave butterfly sum reduction across SUB_LANES lanes.
                for shift in range_constexpr(REDUCE_STEPS):
                    delta = fx.Int32((SUB_LANES >> 1) >> shift)
                    acc = acc + fx.Float32(acc).shuffle_xor(delta, w32)

                if lane == fx.Int64(0):
                    d_val = acc
                    if const_expr(has_dlse):
                        if in_active:
                            dlse_off = (
                                b_coord * stride_dlse_b
                                + head_idx * stride_dlse_h
                                + q_coord * stride_dlse_s
                            )
                            dlse_v = fx.Float32(fx.ptr_load(dlse_ptr + dlse_off))
                            d_val = d_val - dlse_v
                    fx.ptr_store(d_val, d_ptr + (d_bh_base + q_local))

                if const_expr(zero_dq_accum):
                    dqa_row_base = (
                        b_coord * stride_dqa_b
                        + q_coord * stride_dqa_s
                        + head_idx * stride_dqa_h
                    )
                    if const_expr(VEC_DQ > 1):
                        z_vec = Vec.filled(VEC_DQ, 0.0, fx.Float32)
                    for ci in range_constexpr(ITERS_DQ):
                        chunk_idx = lane + fx.Int64(ci * SUB_LANES)
                        d_off = chunk_idx * fx.Int64(VEC_DQ)
                        if const_expr(NEEDS_DQ_GUARD):
                            if chunk_idx < fx.Int64(NUM_CHUNKS_DQ):
                                if const_expr(VEC_DQ > 1):
                                    fx.make_view(
                                        fx.add_offset(dqa_ptr, dqa_row_base + d_off),
                                        fx.make_layout(VEC_DQ, 1),
                                    ).store(z_vec)
                                else:
                                    fx.ptr_store(
                                        c_zero_f, dqa_ptr + (dqa_row_base + d_off)
                                    )
                        else:
                            if const_expr(VEC_DQ > 1):
                                fx.make_view(
                                    fx.add_offset(dqa_ptr, dqa_row_base + d_off),
                                    fx.make_layout(VEC_DQ, 1),
                                ).store(z_vec)
                            else:
                                fx.ptr_store(
                                    c_zero_f, dqa_ptr + (dqa_row_base + d_off)
                                )

    @flyc.jit
    def launch_bwd_preprocess(
        O: fx.Tensor,
        DO: fx.Tensor,
        D_OUT: fx.Tensor,
        DLSE: fx.Tensor,
        DQ_ACCUM: fx.Tensor,
        CU_SEQLENS_Q: fx.Tensor,
        SEQUSED_Q: fx.Tensor,
        batch_size: fx.Int32,
        num_heads_q: fx.Int32,
        max_seqlen_q: fx.Int32,
        total_q_tokens: fx.Int32,
        stride_ob: fx.Int64,
        stride_os: fx.Int64,
        stride_oh: fx.Int64,
        stride_dob: fx.Int64,
        stride_dos: fx.Int64,
        stride_doh: fx.Int64,
        stride_dlse_b: fx.Int64,
        stride_dlse_h: fx.Int64,
        stride_dlse_s: fx.Int64,
        stride_dqa_b: fx.Int64,
        stride_dqa_s: fx.Int64,
        stride_dqa_h: fx.Int64,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        grid_q = (fx.Uint64(max_seqlen_q) + fx.Uint64(ROWS_PER_WG - 1)) // fx.Uint64(
            ROWS_PER_WG
        )
        bwd_preprocess_kernel._func.__name__ = kernel_tag
        kernel_attrs = {
            "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
        }
        launcher = bwd_preprocess_kernel(
            O,
            DO,
            D_OUT,
            DLSE,
            DQ_ACCUM,
            CU_SEQLENS_Q,
            SEQUSED_Q,
            batch_size,
            num_heads_q,
            max_seqlen_q,
            total_q_tokens,
            stride_ob,
            stride_os,
            stride_oh,
            stride_dob,
            stride_dos,
            stride_doh,
            stride_dlse_b,
            stride_dlse_h,
            stride_dlse_s,
            stride_dqa_b,
            stride_dqa_s,
            stride_dqa_h,
            value_attrs=kernel_attrs,
        )
        launcher.launch(
            grid=(fx.Uint64(num_heads_q), grid_q, fx.Uint64(batch_size)),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
        )

    def _launch(*args, **kwargs):
        stream = kwargs.pop("stream", fx.Stream(None))
        run_compiled(launch_bwd_preprocess, *args, stream)

    return _launch


@lru_cache(maxsize=64)
def get_cached_bwd_preprocess_gfx1201(
    device_index: int,
    head_dim_v: int,
    head_dim_qk: int,
    dtype_str: str,
    zero_dq_accum: bool,
    has_dlse: bool,
    has_cu_seqlens_q: bool,
    has_seqused_q: bool,
):
    del device_index
    return build_bwd_preprocess_gfx1201_module(
        head_dim_v=head_dim_v,
        head_dim_qk=head_dim_qk,
        dtype_str=dtype_str,
        zero_dq_accum=zero_dq_accum,
        has_dlse=has_dlse,
        has_cu_seqlens_q=has_cu_seqlens_q,
        has_seqused_q=has_seqused_q,
    )


def build_bwd_dsink_reduce_gfx1201_module(
    sink_dtype_str: str = "f32",
    has_cu_seqlens_q: bool = False,
    has_seqused_q: bool = False,
):
    """Build deterministic per-head ``dsink`` reduction kernel (1 WG per Q head)."""
    sink_numeric = _fly_dtype(sink_dtype_str)
    WARP_SIZE = 32
    NUM_WAVES = 8
    BLOCK_SIZE = NUM_WAVES * WARP_SIZE

    @fx.struct
    class ReduceShared:
        wave_sums: fx.Array[fx.Float32, NUM_WAVES, 16]

    kernel_tag = (
        f"fa4_bwd_dsink_gfx1201_{sink_dtype_str}"
        f"_cu{int(has_cu_seqlens_q)}_su{int(has_seqused_q)}"
    )

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def dsink_reduce_kernel(
        D_IN: fx.Tensor,
        LSE: fx.Tensor,
        SINK: fx.Tensor,
        DSINK: fx.Tensor,
        CU_SEQLENS_Q: fx.Tensor,
        SEQUSED_Q: fx.Tensor,
        batch_size: fx.Int32,
        num_heads_q: fx.Int32,
        max_seqlen_q: fx.Int32,
        total_q_tokens: fx.Int32,
        stride_lse_b: fx.Int64,
        stride_lse_h: fx.Int64,
        stride_lse_s: fx.Int64,
    ):
        d_ptr = as_global_ptr(D_IN, fx.Float32)
        lse_ptr = as_global_ptr(LSE, fx.Float32)
        sink_ptr = as_global_ptr(SINK, sink_numeric)
        dsink_ptr = as_global_ptr(DSINK, sink_numeric)
        cu_ptr = as_global_ptr(CU_SEQLENS_Q, fx.Int32)
        su_ptr = as_global_ptr(SEQUSED_Q, fx.Int32)

        lds = fx.SharedAllocator().allocate(ReduceShared).peek()
        wave_sums_ptr = lds.wave_sums.ptr

        head_idx = fx.Int64(gpu.block_idx.x)
        tid = fx.Int64(gpu.thread_idx.x)
        wave_id = tid // fx.Int64(WARP_SIZE)
        lane = tid % fx.Int64(WARP_SIZE)

        raw_sink = fx.ptr_load(sink_ptr + head_idx)
        sink_f = (
            fx.Float32(raw_sink)
            if const_expr(sink_dtype_str == "f32")
            else raw_sink.to(fx.Float32)
        )

        c_zero_f = fx.Float32(0.0)
        c_one_f = fx.Float32(1.0)
        c_neg_inf = fx.Float32(float("-inf"))
        c_log2e = fx.Float32(LOG2E)
        sink_is_finite = sink_f > c_neg_inf

        num_heads_i64 = fx.Int64(num_heads_q)
        max_sq_i64 = fx.Int64(max_seqlen_q)
        total_slots = fx.Int64(batch_size) * max_sq_i64

        init_acc = [c_zero_f]
        for idx, st in range(tid, total_slots, fx.Int64(BLOCK_SIZE), init=init_acc):
            cur = fx.Float32(st[0])
            idx_i64 = fx.Int64(idx)
            q_local = idx_i64 % max_sq_i64
            batch_idx = idx_i64 // max_sq_i64

            if const_expr(has_cu_seqlens_q):
                seq_start = fx.Int64(fx.ptr_load(cu_ptr + batch_idx))
                if const_expr(has_seqused_q):
                    seq_len = fx.Int64(fx.ptr_load(su_ptr + batch_idx))
                else:
                    seq_end = fx.Int64(fx.ptr_load(cu_ptr + (batch_idx + fx.Int64(1))))
                    seq_len = seq_end - seq_start
                active = q_local < seq_len
                q_coord = seq_start + q_local
                b_coord = fx.Int64(0)
            else:
                if const_expr(has_seqused_q):
                    seq_len = fx.Int64(fx.ptr_load(su_ptr + batch_idx))
                    active = q_local < seq_len
                else:
                    active = q_local < max_sq_i64
                q_coord = q_local
                b_coord = batch_idx

            if active & sink_is_finite:
                if const_expr(has_cu_seqlens_q):
                    d_off = head_idx * fx.Int64(total_q_tokens) + q_coord
                else:
                    d_off = (
                        (batch_idx * num_heads_i64 + head_idx)
                        * fx.Int64(total_q_tokens)
                        + q_coord
                    )
                lse_off = (
                    b_coord * stride_lse_b
                    + head_idx * stride_lse_h
                    + q_coord * stride_lse_s
                )
                d_val = fx.Float32(fx.ptr_load(d_ptr + d_off))
                lse_val = fx.Float32(fx.ptr_load(lse_ptr + lse_off))
                lse_is_valid = lse_val > c_neg_inf
                safe_diff = lse_is_valid.select((sink_f - lse_val) * c_log2e, c_zero_f)
                p_sink = lse_is_valid.select(fx.exp2(safe_diff), c_one_f)
                cur = cur - p_sink * d_val

            res = yield [cur]

        acc = fx.Float32(res[0] if isinstance(res, (list, tuple)) else res)
        w32 = fx.Int32(WARP_SIZE)
        for shift in range_constexpr(5):
            delta = fx.Int32(16 >> shift)
            acc = acc + fx.Float32(acc).shuffle_xor(delta, w32)

        if lane == fx.Int64(0):
            fx.ptr_store(acc, wave_sums_ptr + fx.Int32(wave_id))
        gpu.barrier()

        if wave_id == fx.Int64(0):
            w_val = (lane < fx.Int64(NUM_WAVES)).select(
                fx.Float32(fx.ptr_load(wave_sums_ptr + fx.Int32(lane))),
                c_zero_f,
            )
            for shift in range_constexpr(5):
                delta = fx.Int32(16 >> shift)
                w_val = w_val + fx.Float32(w_val).shuffle_xor(delta, w32)
            if lane == fx.Int64(0):
                out_val = (
                    w_val
                    if const_expr(sink_dtype_str == "f32")
                    else w_val.to(sink_numeric)
                )
                fx.ptr_store(out_val, dsink_ptr + head_idx)

    @flyc.jit
    def launch_dsink_reduce(
        D_IN: fx.Tensor,
        LSE: fx.Tensor,
        SINK: fx.Tensor,
        DSINK: fx.Tensor,
        CU_SEQLENS_Q: fx.Tensor,
        SEQUSED_Q: fx.Tensor,
        batch_size: fx.Int32,
        num_heads_q: fx.Int32,
        max_seqlen_q: fx.Int32,
        total_q_tokens: fx.Int32,
        stride_lse_b: fx.Int64,
        stride_lse_h: fx.Int64,
        stride_lse_s: fx.Int64,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        dsink_reduce_kernel._func.__name__ = kernel_tag
        kernel_attrs = {
            "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
        }
        launcher = dsink_reduce_kernel(
            D_IN,
            LSE,
            SINK,
            DSINK,
            CU_SEQLENS_Q,
            SEQUSED_Q,
            batch_size,
            num_heads_q,
            max_seqlen_q,
            total_q_tokens,
            stride_lse_b,
            stride_lse_h,
            stride_lse_s,
            value_attrs=kernel_attrs,
        )
        launcher.launch(
            grid=(fx.Uint64(num_heads_q), 1, 1),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
        )

    # Strict IEEE math so -inf checks on LSE/sink are never folded away.
    launch_dsink_reduce.compile_hints = {
        "fast_fp_math": False,
        "unsafe_fp_math": False,
    }

    def _launch(*args, **kwargs):
        stream = kwargs.pop("stream", fx.Stream(None))
        run_compiled(launch_dsink_reduce, *args, stream)

    return _launch


@lru_cache(maxsize=32)
def get_cached_bwd_dsink_reduce_gfx1201(
    device_index: int,
    sink_dtype_str: str,
    has_cu_seqlens_q: bool,
    has_seqused_q: bool,
):
    del device_index
    return build_bwd_dsink_reduce_gfx1201_module(
        sink_dtype_str=sink_dtype_str,
        has_cu_seqlens_q=has_cu_seqlens_q,
        has_seqused_q=has_seqused_q,
    )


def run_bwd_preprocess_gfx1201(
    o,
    do,
    lse,
    *,
    head_dim_qk: int,
    dq_accum=None,
    dlse=None,
    learnable_sink=None,
    cu_seqlens_q=None,
    seqused_q=None,
    max_seqlen_q: Optional[int] = None,
) -> Tuple[object, Optional[object]]:
    """Run Stage-1 backward preprocess on ``gfx1201``.

    Returns:
        ``(d_buf, dsink)`` where ``d_buf`` is FP32 with the same logical shape as
        ``lse`` (``(B, H, Sq)`` dense or ``(H, total_q)`` varlen) and ``dsink`` is
        a tensor matching ``learnable_sink`` if provided else ``None``.
    """
    import torch

    dev_idx = o.device.index
    check_gfx1201_arch(dev_idx)

    is_cu_q = cu_seqlens_q is not None
    is_su_q = seqused_q is not None
    dtype_str = _dtype_str(o.dtype)
    if o.stride(-1) != 1:
        o = o.contiguous()
    if do.stride(-1) != 1:
        do = do.contiguous()

    if is_cu_q:
        total_q, num_heads_q, head_dim_v = o.shape
        batch_size = int(cu_seqlens_q.shape[0]) - 1
        max_sq = int(max_seqlen_q) if max_seqlen_q is not None else int(total_q)
        d_buf = torch.zeros((num_heads_q, total_q), dtype=torch.float32, device=o.device)
        stride_ob, stride_os, stride_oh = 0, o.stride(0), o.stride(1)
        stride_dob, stride_dos, stride_doh = 0, do.stride(0), do.stride(1)
        stride_lse_b, stride_lse_h, stride_lse_s = 0, lse.stride(0), lse.stride(1)
        if dlse is not None:
            stride_dlse_b, stride_dlse_h, stride_dlse_s = (
                0,
                dlse.stride(0),
                dlse.stride(1),
            )
        else:
            stride_dlse_b = stride_dlse_h = stride_dlse_s = 0
        if dq_accum is not None:
            stride_dqa_b, stride_dqa_s, stride_dqa_h = (
                0,
                dq_accum.stride(0),
                dq_accum.stride(1),
            )
        else:
            stride_dqa_b = stride_dqa_s = stride_dqa_h = 0
    else:
        batch_size, max_sq, num_heads_q, head_dim_v = o.shape
        total_q = max_sq
        d_buf = torch.empty(
            (batch_size, num_heads_q, max_sq), dtype=torch.float32, device=o.device
        )
        stride_ob, stride_os, stride_oh = o.stride(0), o.stride(1), o.stride(2)
        stride_dob, stride_dos, stride_doh = do.stride(0), do.stride(1), do.stride(2)
        stride_lse_b, stride_lse_h, stride_lse_s = (
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
        )
        if dlse is not None:
            stride_dlse_b, stride_dlse_h, stride_dlse_s = (
                dlse.stride(0),
                dlse.stride(1),
                dlse.stride(2),
            )
        else:
            stride_dlse_b = stride_dlse_h = stride_dlse_s = 0
        if dq_accum is not None:
            stride_dqa_b, stride_dqa_s, stride_dqa_h = (
                dq_accum.stride(0),
                dq_accum.stride(1),
                dq_accum.stride(2),
            )
        else:
            stride_dqa_b = stride_dqa_s = stride_dqa_h = 0

    if batch_size == 0 or max_sq == 0 or total_q == 0 or num_heads_q == 0:
        if dq_accum is not None:
            dq_accum.zero_()
        dsink = torch.zeros_like(learnable_sink) if learnable_sink is not None else None
        return d_buf, dsink

    dummy_f32 = get_dummy_f32(o.device)
    dummy_i32 = get_dummy_i32(o.device)
    cu_arg = cu_seqlens_q.contiguous() if is_cu_q else dummy_i32
    su_arg = seqused_q.contiguous() if is_su_q else dummy_i32
    dlse_arg = dlse if dlse is not None else dummy_f32
    dqa_arg = dq_accum if dq_accum is not None else dummy_f32

    stream = fx.Stream(current_raw_stream(dev_idx))
    launcher = get_cached_bwd_preprocess_gfx1201(
        dev_idx,
        int(head_dim_v),
        int(head_dim_qk),
        dtype_str,
        dq_accum is not None,
        dlse is not None,
        is_cu_q,
        is_su_q,
    )
    launcher(
        o,
        do,
        d_buf,
        dlse_arg,
        dqa_arg,
        cu_arg,
        su_arg,
        int(batch_size),
        int(num_heads_q),
        int(max_sq),
        int(total_q),
        int(stride_ob),
        int(stride_os),
        int(stride_oh),
        int(stride_dob),
        int(stride_dos),
        int(stride_doh),
        int(stride_dlse_b),
        int(stride_dlse_h),
        int(stride_dlse_s),
        int(stride_dqa_b),
        int(stride_dqa_s),
        int(stride_dqa_h),
        stream=stream,
    )

    dsink = None
    if learnable_sink is not None:
        sink_contig = learnable_sink.contiguous()
        dsink = torch.empty_like(sink_contig)
        dsink_launcher = get_cached_bwd_dsink_reduce_gfx1201(
            dev_idx,
            _dtype_str(sink_contig.dtype),
            is_cu_q,
            is_su_q,
        )
        dsink_launcher(
            d_buf,
            lse,
            sink_contig,
            dsink,
            cu_arg,
            su_arg,
            int(batch_size),
            int(num_heads_q),
            int(max_sq),
            int(total_q),
            int(stride_lse_b),
            int(stride_lse_h),
            int(stride_lse_s),
            stream=stream,
        )

    return d_buf, dsink
