# SPDX-License-Identifier: MIT
"""Split-KV LSE combine kernel for AMD RDNA 4 (gfx1201).

Combines partial attention outputs ``O_partial`` and natural log-sum-exp
``LSE_partial`` across ``num_splits`` KV partitions into final ``(O, LSE)``:

    lse_max = max_s(LSE_partial[s])
    w_s     = exp(LSE_partial[s] - lse_max)       (0 if LSE_partial[s] == -inf)
    O       = sum_s(w_s * O_partial[s]) / sum_s(w_s)
    LSE     = lse_max + log(sum_s(w_s))

Safety guarantees (matching ``ref/flash-attention/flash_attn/cute/flash_fwd_combine.py``):
  - Compiled with IEEE-strict float comparisons (no ``no-nans-fp-math`` / ``ninf``)
    so ``-inf`` sentinel checks are never folded away.
  - Empty splits (``LSE_partial[s] == -inf``) are skipped before loading
    ``O_partial[s]``, preventing ``0.0 * NaN`` even on uninitialized/poisoned
    partial output buffers.
  - Rows where all splits are empty write exact ``O = 0.0`` and ``LSE = -inf``.
  - Supports both dense 5D ``(S, B, Sq, H, D)`` and varlen 4D ``(S, total_q, H, D)``
    with arbitrary ``LSE_partial`` / ``LSE`` strides and optional ``cu_seqlens`` /
    ``seqused``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Vector as Vec

from ._common import (
    LN2,
    LOG2E,
    as_global_ptr,
    check_rdna4_arch,
    current_raw_stream,
    ensure_flydsl_unit_stride,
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
    raise ValueError(f"fwd_combine supports bf16/f16/f32, got {torch_dtype!r}")


def _fly_dtype(dtype_str: str):
    if dtype_str == "bf16":
        return fx.BFloat16
    if dtype_str == "f16":
        return fx.Float16
    if dtype_str == "f32":
        return fx.Float32
    raise ValueError(f"unsupported dtype_str {dtype_str!r}")


def build_fa4_combine_gfx1201_module(
    head_dim: int,
    out_dtype_str: str = "bf16",
    partial_dtype_str: str = "f32",
    return_lse: bool = True,
    is_varlen: bool = False,
    has_cu_seqlens: bool = False,
    has_seqused: bool = False,
):
    """Build FlyDSL Split-KV combine kernel for ``gfx1201``."""
    assert head_dim >= 1
    out_numeric = _fly_dtype(out_dtype_str)
    partial_numeric = _fly_dtype(partial_dtype_str)

    # Vectorize along head_dim when divisible by 4 (128-bit FP32 loads on gfx1201).
    VEC = 4 if (head_dim % 4 == 0) else 1
    NUM_CHUNKS = head_dim // VEC
    # One wave32 handles 1 (batch, q, head) row; 64 threads when head_dim > 128.
    BLOCK_SIZE = 32 if NUM_CHUNKS <= 32 else 64
    ITERS_PER_THREAD = (NUM_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    NEEDS_D_GUARD = (ITERS_PER_THREAD * BLOCK_SIZE) != NUM_CHUNKS

    kernel_tag = (
        f"fa4_combine_gfx1201_{partial_dtype_str}_to_{out_dtype_str}"
        f"_d{head_dim}_lse{int(return_lse)}_vl{int(is_varlen)}"
        f"_cu{int(has_cu_seqlens)}_su{int(has_seqused)}"
    )

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def fa4_combine_kernel(
        O_PARTIAL: fx.Tensor,
        LSE_PARTIAL: fx.Tensor,
        O: fx.Tensor,
        LSE: fx.Tensor,
        CU_SEQLENS: fx.Tensor,
        SEQUSED: fx.Tensor,
        num_splits: fx.Int32,
        num_heads: fx.Int32,
        max_seqlen_q: fx.Int32,
        stride_op_split: fx.Int64,
        stride_op_b: fx.Int64,
        stride_op_s: fx.Int64,
        stride_op_h: fx.Int64,
        stride_lp_split: fx.Int64,
        stride_lp_b: fx.Int64,
        stride_lp_s: fx.Int64,
        stride_lp_h: fx.Int64,
        stride_o_b: fx.Int64,
        stride_o_s: fx.Int64,
        stride_o_h: fx.Int64,
        stride_l_b: fx.Int64,
        stride_l_s: fx.Int64,
        stride_l_h: fx.Int64,
    ):
        op_ptr = as_global_ptr(O_PARTIAL, partial_numeric)
        lp_ptr = as_global_ptr(LSE_PARTIAL, fx.Float32)
        o_ptr = as_global_ptr(O, out_numeric)
        lse_ptr = as_global_ptr(LSE, fx.Float32)
        cu_ptr = as_global_ptr(CU_SEQLENS, fx.Int32)
        su_ptr = as_global_ptr(SEQUSED, fx.Int32)

        tid = fx.Int64(gpu.thread_idx.x)
        bid = fx.Int64(gpu.block_idx.x)

        num_heads_i64 = fx.Int64(num_heads)
        max_sq_i64 = fx.Int64(max_seqlen_q)

        head_idx = bid % num_heads_i64
        batch_q = bid // num_heads_i64
        q_local = batch_q % max_sq_i64
        batch_idx = batch_q // max_sq_i64

        if const_expr(has_cu_seqlens):
            seq_start = fx.Int64(fx.ptr_load(cu_ptr + batch_idx))
            if const_expr(has_seqused):
                seq_len = fx.Int64(fx.ptr_load(su_ptr + batch_idx))
            else:
                seq_end = fx.Int64(fx.ptr_load(cu_ptr + (batch_idx + fx.Int64(1))))
                seq_len = seq_end - seq_start
            row_active = q_local < seq_len
            q_coord = seq_start + q_local
            b_coord = fx.Int64(0)
        else:
            if const_expr(has_seqused):
                seq_len = fx.Int64(fx.ptr_load(su_ptr + batch_idx))
                row_active = q_local < seq_len
            else:
                row_active = q_local < max_sq_i64
            q_coord = q_local
            b_coord = batch_idx

        if row_active:
            op_row_base = (
                b_coord * stride_op_b + q_coord * stride_op_s + head_idx * stride_op_h
            )
            lp_row_base = (
                b_coord * stride_lp_b + q_coord * stride_lp_s + head_idx * stride_lp_h
            )
            o_row_base = (
                b_coord * stride_o_b + q_coord * stride_o_s + head_idx * stride_o_h
            )
            l_row_base = (
                b_coord * stride_l_b + q_coord * stride_l_s + head_idx * stride_l_h
            )

            c_neg_inf = fx.Float32(float("-inf"))
            c_zero_f = fx.Float32(0.0)
            c_one_f = fx.Float32(1.0)
            c_log2e = fx.Float32(LOG2E)
            c_ln2 = fx.Float32(LN2)
            c_zero_acc = (
                Vec.filled(VEC, 0.0, fx.Float32) if const_expr(VEC > 1) else c_zero_f
            )

            # Pass 1: find maximum finite LSE across splits.
            num_splits_i64 = fx.Int64(num_splits)
            max_init = [c_neg_inf]
            for s, st in range(fx.Int64(0), num_splits_i64, fx.Int64(1), init=max_init):
                s_i64 = fx.Int64(s)
                cur_max = fx.Float32(st[0])
                lse_s = fx.Float32(fx.ptr_load(lp_ptr + (lp_row_base + s_i64 * stride_lp_split)))
                is_valid = lse_s > c_neg_inf
                next_max = is_valid.select(fx.maxnumf(cur_max, lse_s), cur_max)
                max_res = yield [next_max]

            lse_max = fx.Float32(max_res[0] if isinstance(max_res, (list, tuple)) else max_res)
            row_has_valid = lse_max > c_neg_inf

            # Pass 2: weighted sum across valid splits (skipping empty splits completely).
            acc_init = [c_zero_f] + [c_zero_acc for _ in range_constexpr(ITERS_PER_THREAD)]
            sum_w_final = c_zero_f
            accs_final = [c_zero_acc for _ in range_constexpr(ITERS_PER_THREAD)]
            if row_has_valid:
                for s, st in range(
                    fx.Int64(0), num_splits_i64, fx.Int64(1), init=acc_init
                ):
                    s_i64 = fx.Int64(s)
                    sum_w = st[0]
                    accs = [st[1 + ci] for ci in range_constexpr(ITERS_PER_THREAD)]
                    lse_s = fx.Float32(
                        fx.ptr_load(lp_ptr + (lp_row_base + s_i64 * stride_lp_split))
                    )
                    split_valid = lse_s > c_neg_inf
                    if split_valid:
                        w = fx.exp2((lse_s - lse_max) * c_log2e)
                        sum_w = sum_w + w
                        if const_expr(VEC > 1):
                            w_vec = Vec.from_elements([w], fx.Float32).broadcast_to(VEC)
                        split_op_base = op_row_base + s_i64 * stride_op_split
                        new_accs = []
                        for ci in range_constexpr(ITERS_PER_THREAD):
                            chunk_idx = tid + fx.Int64(ci * BLOCK_SIZE)
                            d_off = chunk_idx * fx.Int64(VEC)
                            if const_expr(NEEDS_D_GUARD):
                                d_valid = chunk_idx < fx.Int64(NUM_CHUNKS)
                                safe_off = d_valid.select(d_off, fx.Int64(0))
                            else:
                                safe_off = d_off
                            if const_expr(VEC > 1):
                                view = fx.make_view(
                                    fx.add_offset(op_ptr, split_op_base + safe_off),
                                    fx.make_layout(VEC, 1),
                                )
                                raw_v = Vec(view.load())
                                val_v = (
                                    raw_v
                                    if const_expr(partial_dtype_str == "f32")
                                    else raw_v.to(fx.Float32)
                                )
                                new_accs.append(accs[ci] + val_v * w_vec)
                            else:
                                raw_s = fx.ptr_load(op_ptr + (split_op_base + safe_off))
                                val_s = (
                                    fx.Float32(raw_s)
                                    if const_expr(partial_dtype_str == "f32")
                                    else raw_s.to(fx.Float32)
                                )
                                new_accs.append(accs[ci] + val_s * w)
                        accs = new_accs
                    acc_res = yield [sum_w] + accs
                sum_w_final = acc_res[0]
                accs_final = [acc_res[1 + ci] for ci in range_constexpr(ITERS_PER_THREAD)]

            row_ok = row_has_valid & (sum_w_final > c_zero_f)
            safe_sum = row_ok.select(sum_w_final, c_one_f)
            inv_sum = row_ok.select(c_one_f / safe_sum, c_zero_f)
            if const_expr(VEC > 1):
                inv_vec = Vec.from_elements([inv_sum], fx.Float32).broadcast_to(VEC)

            for ci in range_constexpr(ITERS_PER_THREAD):
                chunk_idx = tid + fx.Int64(ci * BLOCK_SIZE)
                d_off = chunk_idx * fx.Int64(VEC)
                if const_expr(NEEDS_D_GUARD):
                    if chunk_idx < fx.Int64(NUM_CHUNKS):
                        if const_expr(VEC > 1):
                            norm_v = accs_final[ci] * inv_vec
                            out_v = (
                                norm_v
                                if const_expr(out_dtype_str == "f32")
                                else Vec(norm_v).to(out_numeric)
                            )
                            view = fx.make_view(
                                fx.add_offset(o_ptr, o_row_base + d_off),
                                fx.make_layout(VEC, 1),
                            )
                            view.store(Vec(out_v))
                        else:
                            norm_s = accs_final[ci] * inv_sum
                            out_s = (
                                norm_s
                                if const_expr(out_dtype_str == "f32")
                                else norm_s.to(out_numeric)
                            )
                            fx.ptr_store(out_s, o_ptr + (o_row_base + d_off))
                else:
                    if const_expr(VEC > 1):
                        norm_v = accs_final[ci] * inv_vec
                        out_v = (
                            norm_v
                            if const_expr(out_dtype_str == "f32")
                            else Vec(norm_v).to(out_numeric)
                        )
                        view = fx.make_view(
                            fx.add_offset(o_ptr, o_row_base + d_off),
                            fx.make_layout(VEC, 1),
                        )
                        view.store(Vec(out_v))
                    else:
                        norm_s = accs_final[ci] * inv_sum
                        out_s = (
                            norm_s
                            if const_expr(out_dtype_str == "f32")
                            else norm_s.to(out_numeric)
                        )
                        fx.ptr_store(out_s, o_ptr + (o_row_base + d_off))

            if const_expr(return_lse):
                if tid == fx.Int64(0):
                    lse_final = row_ok.select(
                        lse_max + fx.log2(safe_sum) * c_ln2,
                        c_neg_inf,
                    )
                    fx.ptr_store(lse_final, lse_ptr + l_row_base)

    @flyc.jit
    def launch_fa4_combine(
        O_PARTIAL: fx.Tensor,
        LSE_PARTIAL: fx.Tensor,
        O: fx.Tensor,
        LSE: fx.Tensor,
        CU_SEQLENS: fx.Tensor,
        SEQUSED: fx.Tensor,
        batch_size: fx.Int32,
        num_splits: fx.Int32,
        num_heads: fx.Int32,
        max_seqlen_q: fx.Int32,
        stride_op_split: fx.Int64,
        stride_op_b: fx.Int64,
        stride_op_s: fx.Int64,
        stride_op_h: fx.Int64,
        stride_lp_split: fx.Int64,
        stride_lp_b: fx.Int64,
        stride_lp_s: fx.Int64,
        stride_lp_h: fx.Int64,
        stride_o_b: fx.Int64,
        stride_o_s: fx.Int64,
        stride_o_h: fx.Int64,
        stride_l_b: fx.Int64,
        stride_l_s: fx.Int64,
        stride_l_h: fx.Int64,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        grid_x = (
            fx.Uint64(batch_size) * fx.Uint64(max_seqlen_q) * fx.Uint64(num_heads)
        )
        fa4_combine_kernel._func.__name__ = kernel_tag
        kernel_attrs = {
            "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
        }
        launcher = fa4_combine_kernel(
            O_PARTIAL,
            LSE_PARTIAL,
            O,
            LSE,
            CU_SEQLENS,
            SEQUSED,
            num_splits,
            num_heads,
            max_seqlen_q,
            stride_op_split,
            stride_op_b,
            stride_op_s,
            stride_op_h,
            stride_lp_split,
            stride_lp_b,
            stride_lp_s,
            stride_lp_h,
            stride_o_b,
            stride_o_s,
            stride_o_h,
            stride_l_b,
            stride_l_s,
            stride_l_h,
            value_attrs=kernel_attrs,
        )
        launcher.launch(grid=(grid_x, 1, 1), block=(BLOCK_SIZE, 1, 1), stream=stream)

    # Strict IEEE math so -inf sentinel comparisons are never folded away.
    launch_fa4_combine.compile_hints = {
        "fast_fp_math": False,
        "unsafe_fp_math": False,
    }

    def _launch(*args, **kwargs):
        stream = kwargs.pop("stream", fx.Stream(None))
        run_compiled(launch_fa4_combine, *args, stream)

    _launch._jit_fn = launch_fa4_combine
    return _launch


from ..cache_utils import register_lru_cache as _register_lru_cache


@_register_lru_cache(maxsize=64)
def get_cached_fa4_combine_gfx1201(
    device_index: int,
    head_dim: int,
    out_dtype_str: str,
    partial_dtype_str: str,
    return_lse: bool,
    is_varlen: bool,
    has_cu_seqlens: bool,
    has_seqused: bool,
):
    from ..cache_utils import get_persistent_launcher

    spec_key = (
        head_dim,
        out_dtype_str,
        partial_dtype_str,
        return_lse,
        is_varlen,
        has_cu_seqlens,
        has_seqused,
    )
    return get_persistent_launcher(
        kernel_family="fa4_combine",
        device_index=device_index,
        source_files=(__file__,),
        spec_key=spec_key,
        disk_cacheable=True,
        builder_fn=lambda: build_fa4_combine_gfx1201_module(
            head_dim=head_dim,
            out_dtype_str=out_dtype_str,
            partial_dtype_str=partial_dtype_str,
            return_lse=return_lse,
            is_varlen=is_varlen,
            has_cu_seqlens=has_cu_seqlens,
            has_seqused=has_seqused,
        ),
    )


def run_fa4_combine_gfx1201(
    out_partial,
    lse_partial,
    *,
    out=None,
    out_dtype=None,
    cu_seqlens=None,
    seqused=None,
    max_seqlen_q: Optional[int] = None,
    return_lse: bool = True,
    lse_out=None,
    lse_layout: str = "auto",
) -> Tuple[object, Optional[object]]:
    """Combine Split-KV ``(out_partial, lse_partial)`` into final ``(out, lse)``.

    Accepted shapes:
      - Dense: ``out_partial`` ``(S, B, Sq, H, D)`` and ``lse_partial`` either
        ``(S, B, H, Sq)`` or ``(S, B, Sq, H)`` (detected via ``lse_layout``).
      - Varlen: ``out_partial`` ``(S, total_q, H, D)`` and ``lse_partial`` either
        ``(S, H, total_q)`` or ``(S, total_q, H)``.
    """
    import torch

    if not (out_partial.is_cuda and lse_partial.is_cuda):
        raise ValueError("out_partial and lse_partial must be CUDA/HIP tensors")
    if out_partial.device != lse_partial.device:
        raise ValueError("out_partial and lse_partial must be on the same device")
    if out_partial.dim() not in (4, 5):
        raise ValueError(f"out_partial must be 4D or 5D, got {out_partial.dim()}D")
    if lse_partial.dtype != torch.float32:
        raise ValueError(f"lse_partial must be float32, got {lse_partial.dtype}")
    if lse_layout not in ("auto", "hq", "qh", "bhq", "bqh"):
        raise ValueError(f"Invalid lse_layout {lse_layout!r}")

    dev_idx = out_partial.device.index
    check_rdna4_arch(dev_idx)

    if out_partial.stride(-1) != 1:
        out_partial = out_partial.contiguous()

    is_varlen = out_partial.dim() == 4
    lse_partial_t, lp_strides = ensure_flydsl_unit_stride(lse_partial)
    lse_out_copy_back = False

    if is_varlen:
        num_splits, total_q, num_heads, head_dim = out_partial.shape
        if head_dim < 1:
            raise ValueError(f"head_dim must be >= 1, got {head_dim}")
        if cu_seqlens is not None:
            if (
                not cu_seqlens.is_cuda
                or cu_seqlens.device != out_partial.device
                or cu_seqlens.dtype != torch.int32
                or cu_seqlens.dim() != 1
                or cu_seqlens.shape[0] < 1
            ):
                raise ValueError(
                    f"cu_seqlens must be a 1D int32 CUDA tensor of length >= 1 on {out_partial.device}"
                )
            cu_seqlens = cu_seqlens.contiguous()
            batch_size = int(cu_seqlens.shape[0] - 1)
            if max_seqlen_q is None:
                if batch_size == 0:
                    max_seqlen_q = 0
                else:
                    max_seqlen_q = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
            else:
                max_seqlen_q = int(max_seqlen_q)
                if max_seqlen_q < 0:
                    raise ValueError(f"max_seqlen_q must be >= 0, got {max_seqlen_q}")
        else:
            batch_size = 1
            max_seqlen_q = total_q if max_seqlen_q is None else min(int(max_seqlen_q), total_q)
            if max_seqlen_q < 0:
                raise ValueError(f"max_seqlen_q must be >= 0, got {max_seqlen_q}")

        if lse_layout in ("bhq", "bqh"):
            raise ValueError(f"lse_layout={lse_layout!r} is only valid for 5D dense out_partial")
        if lse_partial.dim() != 3 or lse_partial.shape[0] != num_splits:
            raise ValueError(f"lse_partial shape mismatch: {tuple(lse_partial.shape)}")
        if lse_layout == "hq":
            if lse_partial.shape[1] != num_heads or lse_partial.shape[2] != total_q:
                raise ValueError(
                    f"lse_partial shape {tuple(lse_partial.shape)} does not match hq "
                    f"({num_splits}, {num_heads}, {total_q})"
                )
            stride_lp_b, stride_lp_s, stride_lp_h = 0, lp_strides[2], lp_strides[1]
            lse_is_hq = True
        elif lse_layout == "qh":
            if lse_partial.shape[1] != total_q or lse_partial.shape[2] != num_heads:
                raise ValueError(
                    f"lse_partial shape {tuple(lse_partial.shape)} does not match qh "
                    f"({num_splits}, {total_q}, {num_heads})"
                )
            stride_lp_b, stride_lp_s, stride_lp_h = 0, lp_strides[1], lp_strides[2]
            lse_is_hq = False
        elif (
            lse_partial.shape[1] == num_heads
            and lse_partial.shape[2] == total_q
            and num_heads != total_q
        ):
            stride_lp_b, stride_lp_s, stride_lp_h = 0, lp_strides[2], lp_strides[1]
            lse_is_hq = True
        elif lse_partial.shape[1] == total_q and lse_partial.shape[2] == num_heads:
            stride_lp_b, stride_lp_s, stride_lp_h = 0, lp_strides[1], lp_strides[2]
            lse_is_hq = False
        else:
            raise ValueError(
                f"lse_partial shape {tuple(lse_partial.shape)} does not match "
                f"(num_splits={num_splits}, total_q={total_q}, num_heads={num_heads})"
            )

        stride_op_split = out_partial.stride(0)
        stride_op_b = 0
        stride_op_s = out_partial.stride(1)
        stride_op_h = out_partial.stride(2)

        expected_out_shape = (total_q, num_heads, head_dim)
        if out is not None:
            if not out.is_cuda or out.device != out_partial.device:
                raise ValueError(f"out must be on device {out_partial.device}")
            if tuple(out.shape) != expected_out_shape:
                raise ValueError(f"out shape {tuple(out.shape)} != expected {expected_out_shape}")
            if out_dtype is not None and out.dtype != out_dtype:
                raise ValueError(f"out dtype {out.dtype} != requested out_dtype {out_dtype}")
            target_out_dtype = out.dtype
            out_t = (
                out
                if out.stride(-1) == 1
                else torch.empty(expected_out_shape, dtype=target_out_dtype, device=out_partial.device)
            )
        else:
            target_out_dtype = out_partial.dtype if out_dtype is None else out_dtype
            out_t = torch.empty(
                expected_out_shape, dtype=target_out_dtype, device=out_partial.device
            )
        stride_o_b, stride_o_s, stride_o_h = 0, out_t.stride(0), out_t.stride(1)

        if return_lse:
            expected_lse_shape = (num_heads, total_q) if lse_is_hq else (total_q, num_heads)
            if lse_out is not None:
                if (
                    not lse_out.is_cuda
                    or lse_out.device != out_partial.device
                    or lse_out.dtype != torch.float32
                    or tuple(lse_out.shape) != expected_lse_shape
                ):
                    raise ValueError(
                        f"lse_out must be float32 CUDA tensor of shape {expected_lse_shape} on {out_partial.device}"
                    )
                if 1 in lse_out.stride():
                    lse_t = lse_out
                else:
                    lse_t = torch.empty(expected_lse_shape, dtype=torch.float32, device=out_partial.device)
                    lse_out_copy_back = True
            else:
                lse_t = torch.empty(expected_lse_shape, dtype=torch.float32, device=out_partial.device)
            if lse_is_hq:
                stride_l_b, stride_l_s, stride_l_h = 0, lse_t.stride(1), lse_t.stride(0)
            else:
                stride_l_b, stride_l_s, stride_l_h = 0, lse_t.stride(0), lse_t.stride(1)
        else:
            lse_t = get_dummy_f32(out_partial.device)
            stride_l_b = stride_l_s = stride_l_h = 0
    else:
        num_splits, batch_size, seqlen_q, num_heads, head_dim = out_partial.shape
        if head_dim < 1:
            raise ValueError(f"head_dim must be >= 1, got {head_dim}")
        if max_seqlen_q is None:
            max_seqlen_q = seqlen_q
        else:
            max_seqlen_q = int(max_seqlen_q)
            if max_seqlen_q < 0:
                raise ValueError(f"max_seqlen_q must be >= 0, got {max_seqlen_q}")
            max_seqlen_q = min(max_seqlen_q, seqlen_q)

        if lse_layout in ("hq", "qh"):
            raise ValueError(f"lse_layout={lse_layout!r} is only valid for 4D varlen out_partial")
        if lse_partial.dim() != 4 or lse_partial.shape[0] != num_splits or lse_partial.shape[1] != batch_size:
            raise ValueError(f"lse_partial shape mismatch: {tuple(lse_partial.shape)}")
        if lse_layout == "bhq":
            if lse_partial.shape[2] != num_heads or lse_partial.shape[3] != seqlen_q:
                raise ValueError(
                    f"lse_partial shape {tuple(lse_partial.shape)} does not match bhq "
                    f"({num_splits}, {batch_size}, {num_heads}, {seqlen_q})"
                )
            stride_lp_b, stride_lp_s, stride_lp_h = lp_strides[1], lp_strides[3], lp_strides[2]
            lse_is_bhq = True
        elif lse_layout == "bqh":
            if lse_partial.shape[2] != seqlen_q or lse_partial.shape[3] != num_heads:
                raise ValueError(
                    f"lse_partial shape {tuple(lse_partial.shape)} does not match bqh "
                    f"({num_splits}, {batch_size}, {seqlen_q}, {num_heads})"
                )
            stride_lp_b, stride_lp_s, stride_lp_h = lp_strides[1], lp_strides[2], lp_strides[3]
            lse_is_bhq = False
        elif (
            lse_partial.shape[2] == num_heads
            and lse_partial.shape[3] == seqlen_q
            and num_heads != seqlen_q
        ):
            stride_lp_b, stride_lp_s, stride_lp_h = lp_strides[1], lp_strides[3], lp_strides[2]
            lse_is_bhq = True
        elif lse_partial.shape[2] == seqlen_q and lse_partial.shape[3] == num_heads:
            stride_lp_b, stride_lp_s, stride_lp_h = lp_strides[1], lp_strides[2], lp_strides[3]
            lse_is_bhq = False
        else:
            raise ValueError(
                f"lse_partial shape {tuple(lse_partial.shape)} does not match "
                f"(S={num_splits}, B={batch_size}, Sq={seqlen_q}, H={num_heads})"
            )

        stride_op_split = out_partial.stride(0)
        stride_op_b = out_partial.stride(1)
        stride_op_s = out_partial.stride(2)
        stride_op_h = out_partial.stride(3)

        expected_out_shape = (batch_size, seqlen_q, num_heads, head_dim)
        if out is not None:
            if not out.is_cuda or out.device != out_partial.device:
                raise ValueError(f"out must be on device {out_partial.device}")
            if tuple(out.shape) != expected_out_shape:
                raise ValueError(f"out shape {tuple(out.shape)} != expected {expected_out_shape}")
            if out_dtype is not None and out.dtype != out_dtype:
                raise ValueError(f"out dtype {out.dtype} != requested out_dtype {out_dtype}")
            target_out_dtype = out.dtype
            out_t = (
                out
                if out.stride(-1) == 1
                else torch.empty(expected_out_shape, dtype=target_out_dtype, device=out_partial.device)
            )
        else:
            target_out_dtype = out_partial.dtype if out_dtype is None else out_dtype
            out_t = torch.empty(
                expected_out_shape, dtype=target_out_dtype, device=out_partial.device
            )
        stride_o_b, stride_o_s, stride_o_h = out_t.stride(0), out_t.stride(1), out_t.stride(2)

        if return_lse:
            expected_lse_shape = (
                (batch_size, num_heads, seqlen_q) if lse_is_bhq else (batch_size, seqlen_q, num_heads)
            )
            if lse_out is not None:
                if (
                    not lse_out.is_cuda
                    or lse_out.device != out_partial.device
                    or lse_out.dtype != torch.float32
                    or tuple(lse_out.shape) != expected_lse_shape
                ):
                    raise ValueError(
                        f"lse_out must be float32 CUDA tensor of shape {expected_lse_shape} on {out_partial.device}"
                    )
                if 1 in lse_out.stride():
                    lse_t = lse_out
                else:
                    lse_t = torch.empty(expected_lse_shape, dtype=torch.float32, device=out_partial.device)
                    lse_out_copy_back = True
            else:
                lse_t = torch.empty(expected_lse_shape, dtype=torch.float32, device=out_partial.device)
            if lse_is_bhq:
                stride_l_b, stride_l_s, stride_l_h = lse_t.stride(0), lse_t.stride(2), lse_t.stride(1)
            else:
                stride_l_b, stride_l_s, stride_l_h = lse_t.stride(0), lse_t.stride(1), lse_t.stride(2)
        else:
            lse_t = get_dummy_f32(out_partial.device)
            stride_l_b = stride_l_s = stride_l_h = 0

    has_cu = is_varlen and (cu_seqlens is not None)
    has_su = seqused is not None
    if has_su:
        if (
            not seqused.is_cuda
            or seqused.device != out_partial.device
            or seqused.dtype != torch.int32
            or seqused.dim() != 1
            or seqused.shape != (batch_size,)
        ):
            raise ValueError(
                f"seqused must be a 1D int32 CUDA tensor of shape ({batch_size},) on {out_partial.device}"
            )
        seqused_t = seqused.contiguous()
    else:
        seqused_t = get_dummy_i32(out_partial.device)
    cu_t = cu_seqlens if has_cu else get_dummy_i32(out_partial.device)

    out_dtype_tag = _dtype_str(out_t.dtype)
    partial_dtype_tag = _dtype_str(out_partial.dtype)

    if batch_size > 0 and max_seqlen_q > 0 and num_heads > 0:
        exe = get_cached_fa4_combine_gfx1201(
            device_index=dev_idx,
            head_dim=head_dim,
            out_dtype_str=out_dtype_tag,
            partial_dtype_str=partial_dtype_tag,
            return_lse=return_lse,
            is_varlen=is_varlen,
            has_cu_seqlens=has_cu,
            has_seqused=has_su,
        )
        exe(
            out_partial,
            lse_partial_t,
            out_t,
            lse_t,
            cu_t,
            seqused_t,
            int(batch_size),
            int(num_splits),
            int(num_heads),
            int(max_seqlen_q),
            int(stride_op_split),
            int(stride_op_b),
            int(stride_op_s),
            int(stride_op_h),
            int(lp_strides[0]),
            int(stride_lp_b),
            int(stride_lp_s),
            int(stride_lp_h),
            int(stride_o_b),
            int(stride_o_s),
            int(stride_o_h),
            int(stride_l_b),
            int(stride_l_s),
            int(stride_l_h),
            stream=fx.Stream(current_raw_stream(dev_idx)),
        )

    if out is not None and out_t is not out:
        out.copy_(out_t)
        out_t = out
    if return_lse and lse_out_copy_back:
        lse_out.copy_(lse_t)
        lse_t = lse_out

    return out_t, (lse_t if return_lse else None)
