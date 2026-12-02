# SPDX-License-Identifier: MIT
"""FlashAttention-4 backward kernels for AMD RDNA 4 (gfx1201 / Radeon AI PRO R9700).

Implements the Stage-2 compute kernels of the 3-stage FlashAttention backward pipeline:
  - Milestone 3A (Deterministic Two-Role, zero atomics):
      * Role 1 (``build_bwd_dkv_gfx1201_module``): KV-outer workgroups owning ``BLOCK_N``
        rows of ``K, V`` in LDS and iterating over ``group_size`` query heads and
        ``BLOCK_M`` tiles of ``(Q, dO, LSE, D)`` to produce ``dK, dV`` with zero atomics.
        Supports ``dkv_mode ∈ {"both", "dv_only", "dk_only"}`` so ``D > 128`` (e.g.
        ``D=256`` or asymmetric ``(192, 128)``) fits cleanly within 64 KB LDS and
        256 VGPRs with zero scratch spilling.
      * Role 2 (``build_bwd_dq_gfx1201_module``): Q-outer workgroups owning ``BLOCK_M``
        rows of ``Q, dO, LSE, D`` and streaming ``BLOCK_N`` tiles of ``(K, V)`` to
        produce ``dQ`` with zero atomics (27.9 KB LDS at ``D=128`` -> 2 WGs/CU).
  - Milestone 3B (Fused KV-Outer 5-GEMM + FP32 atomic ``dQ`` + postprocess):
      * Single KV-outer workgroup computing all 5 GEMMs (``S, dV, dP, dK, dQ``) per
        tile pair via an LDS ``dS`` exchange tile and ``global_atomic_add_f32`` into
        ``dQ_accum`` (for ``D_qk <= 128, D_v <= 128`` and ``deterministic=False``).

Full feature parity with Phase 1 & Phase 2 forward:
  - ``bf16`` / ``fp16``
  - Symmetric & asymmetric ``head_dim_qk``, ``head_dim_v`` (multiples of 8 up to 256)
  - MHA / GQA / MQA
  - Bottom-right ``causal`` & sliding window ``(left, right)`` with tile skipping
  - ``softcap`` (with exact ``1 - tanh²`` chain rule)
  - ``learnable_sink`` (``dsink`` via Stage 1 deterministic reduction)
  - FlexAttention ``score_mod`` / ``score_mod_bwd`` / ``mask_mod`` + ``aux_tensors`` / ``aux_scalars``
  - Ragged varlen ``cu_seqlens_q/k`` & ``seqused_q/k`` (including zero-length sequences)
"""

import math as host_math
from functools import lru_cache
from typing import Any, Callable, Optional, Tuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from ..types import AuxTensorView, BwdConfig, SeqlenInfoQK
from ._common import (
    GFX1201_LDS_CAPACITY_BYTES,
    LOG2E,
    MAX_BUFFER_DESC_BYTES,
    as_global_ptr,
    aux_scalar_to_flydsl_type,
    bounds_checked_buf_ptr,
    check_gfx1201_arch,
    current_raw_stream,
    ensure_flydsl_unit_stride,
    get_dummy_f32,
    get_dummy_i32,
    invoke_mask_mod,
    invoke_score_mod,
    invoke_score_mod_bwd,
    run_compiled,
    torch_dtype_tag,
    torch_dtype_to_flydsl,
)
from .bwd_postprocess_gfx1201 import run_bwd_postprocess_gfx1201
from .bwd_preprocess_gfx1201 import run_bwd_preprocess_gfx1201

_MAX_AUX_TENSORS = 4
_MAX_AUX_SCALARS = 4

_TAG_TO_FLY = {
    "f32": fx.Float32,
    "bf16": fx.BFloat16,
    "f16": fx.Float16,
    "i32": fx.Int32,
    "i64": fx.Int64,
    "i8": fx.Int8,
    "u8": fx.Uint8,
    "bool": fx.Boolean,
}


def _pad_hdim(d: int) -> int:
    return ((d + 15) // 16) * 16


def _pack_half_v8_fn(dtype_str: str, elem_dtype):
    if dtype_str == "f16":

        def _pack_f16(f32_vals):
            return Vec.from_elements(
                [fx.Float32(f32_vals[j]) for j in range_constexpr(8)], fx.Float32
            ).to(elem_dtype)

        return _pack_f16

    def _pack_bf16(f32_vals):
        # Fast branchless IEEE round-to-nearest-even FP32 -> BF16 for gfx1201.
        # gfx1201 lacks hardware v_cvt_pk_bf16_f32, so LLVM lowers fptrunc to
        # ~10 NaN-checking VALU ops per element. For finite inputs:
        #   r = bits + 0x7FFF + ((bits >> 16) & 1)
        #   packed = (r_lo >> 16) | (r_hi & 0xFFFF0000)
        c_7fff = fx.Int32(0x7FFF)
        c_one = fx.Int32(1)
        c_16 = fx.Int32(16)
        c_hi = fx.Int32(0xFFFF0000)
        dwords = []
        for j in range_constexpr(4):
            b0 = fx.Float32(f32_vals[2 * j]).bitcast(fx.Int32)
            b1 = fx.Float32(f32_vals[2 * j + 1]).bitcast(fx.Int32)
            r0 = b0 + c_7fff + (b0.shrui(c_16) & c_one)
            r1 = b1 + c_7fff + (b1.shrui(c_16) & c_one)
            dwords.append(r0.shrui(c_16) | (r1 & c_hi))
        return Vec.from_elements(dwords, fx.Int32).bitcast(fx.BFloat16)

    return _pack_bf16


# ==============================================================================
# Milestone 3A — Role 1: Deterministic KV-Outer Backward Kernel (dK, dV)
# ==============================================================================


def get_bwd_dkv_lds_bytes(
    head_dim_qk: int,
    head_dim_v: int,
    block_n: int,
    block_m: int,
    dkv_mode: str = "both",
    compact_scratch: bool = False,
    kv_in_regs: bool = False,
) -> int:
    """Return static LDS allocation in bytes for Role 1 (KV-outer dK/dV) kernel."""
    d_qk_pad = _pad_hdim(head_dim_qk)
    d_v_pad = _pad_hdim(head_dim_v)
    k_elems = 0 if kv_in_regs else block_n * (d_qk_pad + 8)
    v_elems = 0 if (kv_in_regs or dkv_mode == "dv_only") else block_n * (d_v_pad + 8)
    q_elems = block_m * (d_qk_pad + 8)
    qt_elems = d_qk_pad * (block_m + 8) + (d_qk_pad // 8) * 8
    do_elems = block_m * (d_v_pad + 8)
    dot_elems = d_v_pad * (block_m + 8) + (d_v_pad // 8) * 8
    meta_elems = 2 * block_m * 2  # LSE (f32) + D (f32) in half-elem units

    if kv_in_regs:
        # All 4 scratch slots (Q, Q_T, dO, dO_T) live simultaneously -> only 2 barriers/iter!
        scratch = q_elems + qt_elems + do_elems + dot_elems
    elif dkv_mode == "dv_only":
        scratch = max(q_elems, dot_elems)
    elif dkv_mode == "dk_only":
        scratch = max(q_elems, do_elems, qt_elems)
    elif compact_scratch:
        scratch = qt_elems + max(q_elems, do_elems, dot_elems)
    else:
        scratch = qt_elems + do_elems + max(q_elems, dot_elems)
    meta_start = ((k_elems + v_elems + scratch + 7) // 8) * 8
    return (meta_start + meta_elems) * 2


def pick_bwd_dkv_tiles(
    head_dim_qk: int,
    head_dim_v: int,
    dkv_mode: str = "both",
) -> Tuple[int, int, int, bool, bool]:
    """Return ``(block_n, block_m, waves_per_eu, compact_scratch, kv_in_regs)`` for Role 1."""
    d_qk_pad = _pad_hdim(head_dim_qk)
    d_v_pad = _pad_hdim(head_dim_v)

    if dkv_mode != "both":
        # Large head dims (D > 128 split into dv_only + dk_only): BN=32, BM=32 fits in <= 55 KB.
        return 32, 32, 1, True, False

    if d_qk_pad <= 64 and d_v_pad <= 64:
        # KV in VGPRs -> BN=128, BM=32 (8 waves = 256 threads), 19.5 KB LDS <= 32 KB -> 2 WGs/CU!
        return 128, 32, 2, False, True

    # Standard D <= 128: KV in VGPRs -> BN=128, BM=32 (8 waves = 256 threads), 37.75 KB LDS, 2 barriers/iter!
    return 128, 32, 2, False, True


def build_bwd_dkv_gfx1201_module(
    head_dim_qk: int,
    head_dim_v: int,
    group_size: int = 1,
    causal: bool = False,
    dtype_str: str = "bf16",
    has_window_left: bool = False,
    has_window_right: bool = False,
    has_softcap: bool = False,
    block_n: int = 128,
    block_m: int = 32,
    waves_per_eu: int = 1,
    dkv_mode: str = "both",
    compact_scratch: bool = False,
    kv_in_regs: bool = True,
    has_cu_seqlens_q: bool = False,
    has_cu_seqlens_k: bool = False,
    has_seqused_q: bool = False,
    has_seqused_k: bool = False,
    score_mod: Optional[Callable] = None,
    score_mod_bwd: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensor_specs: Tuple[Tuple[str, int], ...] = (),
    aux_scalar_specs: Tuple[str, ...] = (),
    unsafe_fp_math: bool = True,
    fast_fp_math: bool = True,
    daz: bool = True,
):
    """Build FlyDSL Role-1 deterministic KV-outer kernel computing ``dK`` and/or ``dV``."""
    WARP_SIZE = 32
    WMMA_M = 16
    WMMA_N = 16
    WMMA_K = 16
    WMMA_LANE_K = 8

    assert dkv_mode in ("both", "dv_only", "dk_only"), f"Invalid dkv_mode {dkv_mode!r}"
    DO_DV = dkv_mode in ("both", "dv_only")
    DO_DK = dkv_mode in ("both", "dk_only")

    HEAD_DIM_QK = int(head_dim_qk)
    HEAD_DIM_V = int(head_dim_v)
    assert 16 <= HEAD_DIM_QK <= 256 and HEAD_DIM_QK % 8 == 0
    assert 16 <= HEAD_DIM_V <= 256 and HEAD_DIM_V % 8 == 0
    HEAD_DIM_QK_PAD = _pad_hdim(HEAD_DIM_QK)
    HEAD_DIM_V_PAD = _pad_hdim(HEAD_DIM_V)
    CHECK_HDIM_QK_OOB = HEAD_DIM_QK != HEAD_DIM_QK_PAD
    CHECK_HDIM_V_OOB = HEAD_DIM_V != HEAD_DIM_V_PAD

    assert dtype_str in ("bf16", "f16")
    assert block_n % WMMA_M == 0 and block_m % WMMA_K == 0
    assert group_size >= 1

    BLOCK_N = int(block_n)
    BLOCK_M = int(block_m)
    GROUP_SIZE = int(group_size)
    CAUSAL = bool(causal)
    HAS_WINDOW_LEFT = bool(has_window_left)
    HAS_WINDOW_RIGHT = bool(has_window_right or causal)
    HAS_SOFTCAP = bool(has_softcap)
    HAS_CU_Q = bool(has_cu_seqlens_q)
    HAS_CU_K = bool(has_cu_seqlens_k)
    HAS_SU_Q = bool(has_seqused_q)
    HAS_SU_K = bool(has_seqused_k)
    HAS_VARLEN_K = HAS_CU_K or HAS_SU_K
    HAS_SCORE_MOD = score_mod is not None
    HAS_SCORE_MOD_BWD = score_mod_bwd is not None
    HAS_MASK_MOD = mask_mod is not None
    NUM_AUX_TENSORS = len(aux_tensor_specs)
    NUM_AUX_SCALARS = len(aux_scalar_specs)
    assert NUM_AUX_TENSORS <= _MAX_AUX_TENSORS
    assert NUM_AUX_SCALARS <= _MAX_AUX_SCALARS

    if HAS_SCORE_MOD or HAS_SCORE_MOD_BWD:
        fast_fp_math = False
        unsafe_fp_math = False
        daz = False

    NUM_WAVES = BLOCK_N // WMMA_M
    BLOCK_SIZE = NUM_WAVES * WARP_SIZE

    M_SUB_TILES = BLOCK_M // WMMA_K
    NUM_S_VALS = M_SUB_TILES * 8

    K_STEPS_QK = HEAD_DIM_QK_PAD // WMMA_K
    K_STEPS_V = HEAD_DIM_V_PAD // WMMA_K
    D_QK_CHUNKS = HEAD_DIM_QK_PAD // WMMA_N
    D_V_CHUNKS = HEAD_DIM_V_PAD // WMMA_N

    # Cooperative global->LDS load geometry (128-bit = 8 halfs per load).
    VEC_WIDTH = 8
    TPR_QK = HEAD_DIM_QK_PAD // VEC_WIDTH
    TPR_V = HEAD_DIM_V_PAD // VEC_WIDTH

    NUM_K_CHUNKS = BLOCK_N * TPR_QK
    NUM_BATCHES_K = (NUM_K_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    K_NEEDS_GUARD = NUM_BATCHES_K * BLOCK_SIZE != NUM_K_CHUNKS

    NUM_V_CHUNKS = BLOCK_N * TPR_V
    NUM_BATCHES_V = (NUM_V_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    V_NEEDS_GUARD = NUM_BATCHES_V * BLOCK_SIZE != NUM_V_CHUNKS

    NUM_Q_CHUNKS = BLOCK_M * TPR_QK
    NUM_BATCHES_Q = (NUM_Q_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    Q_NEEDS_GUARD = NUM_BATCHES_Q * BLOCK_SIZE != NUM_Q_CHUNKS

    NUM_DO_CHUNKS = BLOCK_M * TPR_V
    NUM_BATCHES_DO = (NUM_DO_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    DO_NEEDS_GUARD = NUM_BATCHES_DO * BLOCK_SIZE != NUM_DO_CHUNKS

    # Bank-conflict-free LDS strides (16-byte aligned).
    K_STRIDE = HEAD_DIM_QK_PAD + 8
    V_STRIDE = HEAD_DIM_V_PAD + 8
    Q_STRIDE = HEAD_DIM_QK_PAD + 8
    DO_STRIDE = HEAD_DIM_V_PAD + 8
    QT_STRIDE = BLOCK_M + 8
    QT_STRIDE_I32 = QT_STRIDE // 2
    DOT_STRIDE = BLOCK_M + 8
    DOT_STRIDE_I32 = DOT_STRIDE // 2

    KV_IN_REGS = bool(kv_in_regs) and (dkv_mode == "both") and (HEAD_DIM_QK_PAD <= 128) and (HEAD_DIM_V_PAD <= 128)

    LDS_K_SIZE = 0 if KV_IN_REGS else BLOCK_N * K_STRIDE
    LDS_V_SIZE = 0 if (KV_IN_REGS or not DO_DK) else BLOCK_N * V_STRIDE
    LDS_Q_SIZE = BLOCK_M * Q_STRIDE
    LDS_QT_SIZE = HEAD_DIM_QK_PAD * QT_STRIDE + (HEAD_DIM_QK_PAD // 8) * 8
    LDS_DO_SIZE = BLOCK_M * DO_STRIDE
    LDS_DOT_SIZE = HEAD_DIM_V_PAD * DOT_STRIDE + (HEAD_DIM_V_PAD // 8) * 8

    # LDS arena layout:
    #   [K (if not KV_IN_REGS)] [V (if DO_DK and not KV_IN_REGS)] [scratch slots] [LSE] [D]
    LDS_K_BASE = 0
    LDS_V_BASE = LDS_K_SIZE
    SCRATCH_START = LDS_V_BASE + LDS_V_SIZE

    if KV_IN_REGS:
        # All 4 scratch slots live simultaneously (Q, Q_T, dO, dO_T) -> only 2 barriers/tile!
        LDS_Q_BASE = SCRATCH_START
        LDS_QT_BASE = LDS_Q_BASE + LDS_Q_SIZE
        LDS_DO_BASE = LDS_QT_BASE + LDS_QT_SIZE
        LDS_DOT_BASE = LDS_DO_BASE + LDS_DO_SIZE
        SCRATCH_SIZE = LDS_Q_SIZE + LDS_QT_SIZE + LDS_DO_SIZE + LDS_DOT_SIZE
        COMPACT_SCRATCH = False
    elif dkv_mode == "dv_only":
        LDS_Q_BASE = SCRATCH_START
        LDS_DOT_BASE = SCRATCH_START
        LDS_QT_BASE = SCRATCH_START
        LDS_DO_BASE = SCRATCH_START
        SCRATCH_SIZE = max(LDS_Q_SIZE, LDS_DOT_SIZE)
        COMPACT_SCRATCH = True
    elif dkv_mode == "dk_only":
        LDS_Q_BASE = SCRATCH_START
        LDS_DO_BASE = SCRATCH_START
        LDS_QT_BASE = SCRATCH_START
        LDS_DOT_BASE = SCRATCH_START
        SCRATCH_SIZE = max(LDS_Q_SIZE, LDS_DO_SIZE, LDS_QT_SIZE)
        COMPACT_SCRATCH = True
    elif compact_scratch:
        LDS_QT_BASE = SCRATCH_START
        LDS_Q_BASE = SCRATCH_START + LDS_QT_SIZE
        LDS_DO_BASE = LDS_Q_BASE
        LDS_DOT_BASE = LDS_Q_BASE
        SCRATCH_SIZE = LDS_QT_SIZE + max(LDS_Q_SIZE, LDS_DO_SIZE, LDS_DOT_SIZE)
        COMPACT_SCRATCH = True
    else:
        LDS_QT_BASE = SCRATCH_START
        LDS_DO_BASE = SCRATCH_START + LDS_QT_SIZE
        LDS_Q_BASE = LDS_DO_BASE + LDS_DO_SIZE
        LDS_DOT_BASE = LDS_Q_BASE
        SCRATCH_SIZE = LDS_QT_SIZE + LDS_DO_SIZE + max(LDS_Q_SIZE, LDS_DOT_SIZE)
        COMPACT_SCRATCH = False

    # Align LSE/D base to 8 halfs (16 bytes).
    META_START = ((SCRATCH_START + SCRATCH_SIZE + 7) // 8) * 8
    LDS_LSE_BASE_F32 = META_START // 2
    LDS_D_BASE_F32 = LDS_LSE_BASE_F32 + BLOCK_M
    LDS_TOTAL_ELEMS = META_START + 2 * BLOCK_M * 2

    lds_bytes = LDS_TOTAL_ELEMS * 2
    assert lds_bytes <= GFX1201_LDS_CAPACITY_BYTES, (
        f"Role-1 LDS {lds_bytes}B exceeds gfx1201 64KB limit "
        f"(D_qk={HEAD_DIM_QK}, D_v={HEAD_DIM_V}, BN={BLOCK_N}, BM={BLOCK_M}, mode={dkv_mode})"
    )

    # Stream global->LDS in runtime loop when D > 128 to keep VGPRs ultra-low.
    STREAM_STAGING = dkv_mode != "both"

    elem_numeric_cls = fx.BFloat16 if dtype_str == "bf16" else fx.Float16
    AUX_TENSOR_TYPES = tuple(_TAG_TO_FLY[tag] for tag, _ in aux_tensor_specs)
    AUX_TENSOR_NDIMS = tuple(ndim for _, ndim in aux_tensor_specs)

    @fx.struct
    class SharedStorage:
        arena: fx.Array[elem_numeric_cls, LDS_TOTAL_ELEMS, 16]

    mod_tag = ""
    if HAS_SCORE_MOD:
        mod_tag += f"_sm{id(score_mod) & 0xFFFF:x}"
    if HAS_SCORE_MOD_BWD:
        mod_tag += f"_smb{id(score_mod_bwd) & 0xFFFF:x}"
    if HAS_MASK_MOD:
        mod_tag += f"_mm{id(mask_mod) & 0xFFFF:x}"
    kernel_tag = (
        f"fa4_bwd_dkv_gfx1201_{dtype_str}_{dkv_mode}_dqk{HEAD_DIM_QK}_dv{HEAD_DIM_V}"
        f"_g{GROUP_SIZE}_bn{BLOCK_N}_bm{BLOCK_M}_wpe{waves_per_eu}_cs{int(COMPACT_SCRATCH)}_kvr{int(KV_IN_REGS)}"
        f"_c{int(CAUSAL)}_wl{int(HAS_WINDOW_LEFT)}_wr{int(HAS_WINDOW_RIGHT)}"
        f"_sc{int(HAS_SOFTCAP)}_vl{int(HAS_CU_Q)}{int(HAS_CU_K)}{int(HAS_SU_Q)}{int(HAS_SU_K)}{mod_tag}"
    )

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def bwd_dkv_kernel(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        DO: fx.Tensor,
        LSE: fx.Tensor,
        D_BUF: fx.Tensor,
        DK: fx.Tensor,
        DV: fx.Tensor,
        CU_SEQLENS_Q: fx.Tensor,
        CU_SEQLENS_K: fx.Tensor,
        SEQUSED_Q: fx.Tensor,
        SEQUSED_K: fx.Tensor,
        AUX0: fx.Tensor,
        AUX1: fx.Tensor,
        AUX2: fx.Tensor,
        AUX3: fx.Tensor,
        AUX_STRIDES: fx.Tensor,
        AUX_SCALARS_I32: fx.Tensor,
        AUX_SCALARS_F32: fx.Tensor,
        batch_size: fx.Int32,
        num_heads_q: fx.Int32,
        num_heads_kv: fx.Int32,
        max_seq_len_q: fx.Int32,
        max_seq_len_kv: fx.Int32,
        total_q_tokens: fx.Int32,
        stride_qb: fx.Int64,
        stride_qs: fx.Int64,
        stride_qh: fx.Int64,
        stride_kb: fx.Int64,
        stride_ks: fx.Int64,
        stride_kh: fx.Int64,
        stride_vb: fx.Int64,
        stride_vs: fx.Int64,
        stride_vh: fx.Int64,
        stride_dob: fx.Int64,
        stride_dos: fx.Int64,
        stride_doh: fx.Int64,
        stride_lse_b: fx.Int64,
        stride_lse_h: fx.Int64,
        stride_lse_s: fx.Int64,
        stride_dkb: fx.Int64,
        stride_dks: fx.Int64,
        stride_dkh: fx.Int64,
        stride_dvb: fx.Int64,
        stride_dvs: fx.Int64,
        stride_dvh: fx.Int64,
        sm_scale: fx.Float32,
        softcap_val: fx.Float32,
        window_left: fx.Int32,
        window_right: fx.Int32,
    ):
        elem_dtype = elem_numeric_cls
        _pack_half_v8 = _pack_half_v8_fn(dtype_str, elem_dtype)

        q_elem_ptr = as_global_ptr(Q, elem_dtype)
        k_elem_ptr = as_global_ptr(K, elem_dtype)
        v_elem_ptr = as_global_ptr(V, elem_dtype)
        do_elem_ptr = as_global_ptr(DO, elem_dtype)
        lse_ptr = as_global_ptr(LSE, fx.Float32)
        d_ptr = as_global_ptr(D_BUF, fx.Float32)
        dk_elem_ptr = as_global_ptr(DK, elem_dtype)
        dv_elem_ptr = as_global_ptr(DV, elem_dtype)
        cu_q_ptr = as_global_ptr(CU_SEQLENS_Q, fx.Int32)
        cu_k_ptr = as_global_ptr(CU_SEQLENS_K, fx.Int32)
        su_q_ptr = as_global_ptr(SEQUSED_Q, fx.Int32)
        su_k_ptr = as_global_ptr(SEQUSED_K, fx.Int32)

        if const_expr(NUM_AUX_TENSORS > 0):
            aux_raw_tensors = (AUX0, AUX1, AUX2, AUX3)
            aux_strides_ptr = as_global_ptr(AUX_STRIDES, fx.Int64)
            aux_views = []
            for ai in range_constexpr(NUM_AUX_TENSORS):
                a_ptr = as_global_ptr(aux_raw_tensors[ai], AUX_TENSOR_TYPES[ai])
                a_ndim = AUX_TENSOR_NDIMS[ai]
                a_strides = tuple(
                    fx.Int64(fx.ptr_load(aux_strides_ptr + fx.Int64(ai * 4 + di)))
                    for di in range_constexpr(a_ndim)
                )
                aux_views.append(
                    AuxTensorView(a_ptr, a_strides, AUX_TENSOR_TYPES[ai], a_ndim)
                )
        else:
            aux_views = None

        if const_expr(NUM_AUX_SCALARS > 0):
            aux_si_ptr = as_global_ptr(AUX_SCALARS_I32, fx.Int32)
            aux_sf_ptr = as_global_ptr(AUX_SCALARS_F32, fx.Float32)
            aux_scalar_vals = []
            for si in range_constexpr(NUM_AUX_SCALARS):
                stag = aux_scalar_specs[si]
                if const_expr(stag == "f32"):
                    aux_scalar_vals.append(
                        fx.Float32(fx.ptr_load(aux_sf_ptr + fx.Int64(si)))
                    )
                elif const_expr(stag == "bool"):
                    aux_scalar_vals.append(
                        fx.Int32(fx.ptr_load(aux_si_ptr + fx.Int64(si))) != fx.Int32(0)
                    )
                else:
                    aux_scalar_vals.append(
                        fx.Int32(fx.ptr_load(aux_si_ptr + fx.Int64(si)))
                    )
            aux_scalar_vals = tuple(aux_scalar_vals)
        else:
            aux_scalar_vals = None

        wmma_atom = fx.make_mma_atom(
            fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, elem_dtype, fx.Float32)
        )

        def wmma_acc(a_v8, b_v8, c_v8):
            a_frag = fx.make_rmem_tensor(8, elem_dtype)
            b_frag = fx.make_rmem_tensor(8, elem_dtype)
            c_frag = fx.make_rmem_tensor(8, fx.Float32)
            a_frag.store(Vec(a_v8))
            b_frag.store(Vec(b_v8))
            c_frag.store(Vec(c_v8))
            fx.gemm(wmma_atom, c_frag, a_frag, b_frag, c_frag)
            return Vec(c_frag.load())

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_half = lds.arena.ptr
        lds_i32_ptr = fx.inttoptr(
            fx.PointerType.get(
                fx.Int32.ir_type,
                address_space=fx.AddressSpace.Shared,
                alignment=4,
            ),
            fx.Int32(ptrtoint(lds_half)),
        )
        lds_f32_ptr = fx.inttoptr(
            fx.PointerType.get(
                fx.Float32.ir_type,
                address_space=fx.AddressSpace.Shared,
                alignment=4,
            ),
            fx.Int32(ptrtoint(lds_half)),
        )

        def lds_load(offset, width=8):
            return fx.make_view(
                lds_half + fx.Int32(offset), fx.make_layout(width, 1)
            ).load()

        def lds_store(offset, value):
            fx.make_view(
                lds_half + fx.Int32(offset), fx.make_layout(value.numel, 1)
            ).store(value)

        def _load_global_v8(elem_ptr, base_idx):
            return Vec(
                fx.make_view(
                    fx.add_offset(elem_ptr, fx.Int64(base_idx)),
                    fx.make_layout(8, 1),
                ).load()
            )

        def _store_global_v8_half(elem_ptr, base_idx, val):
            fx.make_view(
                fx.add_offset(elem_ptr, fx.Int64(base_idx)),
                fx.make_layout(8, 1),
            ).store(Vec(val))

        # ---- Thread / workgroup coordinates ----
        block_id = fx.Int64(gpu.block_idx.x)
        tid = fx.Int64(gpu.thread_idx.x)
        wave_id = tid // fx.Int64(WARP_SIZE)
        lane = tid % fx.Int64(WARP_SIZE)
        lane16 = lane % fx.Int64(16)
        klane = lane // fx.Int64(16)
        tid_i32 = fx.Int32(tid)
        lane16_i32 = fx.Int32(lane16)
        klane_i32 = fx.Int32(klane)
        wave_kv_offset = wave_id * fx.Int64(WMMA_M)

        batch_i64 = fx.Int64(batch_size)
        num_heads_q_i64 = fx.Int64(num_heads_q)
        num_heads_kv_i64 = fx.Int64(num_heads_kv)
        max_sq_i64 = fx.Int64(max_seq_len_q)
        max_skv_i64 = fx.Int64(max_seq_len_kv)

        num_kv_tiles = (max_skv_i64 + fx.Int64(BLOCK_N - 1)) // fx.Int64(BLOCK_N)
        if const_expr(CAUSAL and not HAS_VARLEN_K):
            # Heaviest kv_tile=0 runs first across all (batch, kv_head) -> balanced wave tail!
            bh_total = batch_i64 * num_heads_kv_i64
            bh = block_id % bh_total
            kv_tile_idx = block_id // bh_total
            kv_head_idx = bh % num_heads_kv_i64
            batch_idx = bh // num_heads_kv_i64
        else:
            kv_tile_idx = block_id % num_kv_tiles
            bh = block_id // num_kv_tiles
            kv_head_idx = bh % num_heads_kv_i64
            batch_idx = bh // num_heads_kv_i64

        kv_start = kv_tile_idx * fx.Int64(BLOCK_N)

        # ---- Per-sequence varlen resolution ----
        if const_expr(HAS_CU_Q):
            q_seq_start = fx.Int64(fx.ptr_load(cu_q_ptr + batch_idx))
            if const_expr(HAS_SU_Q):
                seq_len_q_i64 = fx.Int64(fx.ptr_load(su_q_ptr + batch_idx))
            else:
                q_seq_end = fx.Int64(fx.ptr_load(cu_q_ptr + (batch_idx + fx.Int64(1))))
                seq_len_q_i64 = q_seq_end - q_seq_start
        else:
            q_seq_start = fx.Int64(0)
            if const_expr(HAS_SU_Q):
                seq_len_q_i64 = fx.Int64(fx.ptr_load(su_q_ptr + batch_idx))
            else:
                seq_len_q_i64 = max_sq_i64

        if const_expr(HAS_CU_K):
            k_seq_start = fx.Int64(fx.ptr_load(cu_k_ptr + batch_idx))
            k_seq_end = fx.Int64(fx.ptr_load(cu_k_ptr + (batch_idx + fx.Int64(1))))
            seq_phys_kv_i64 = k_seq_end - k_seq_start
            if const_expr(HAS_SU_K):
                seq_len_kv_i64 = fx.Int64(fx.ptr_load(su_k_ptr + batch_idx))
            else:
                seq_len_kv_i64 = seq_phys_kv_i64
        else:
            k_seq_start = fx.Int64(0)
            seq_phys_kv_i64 = max_skv_i64
            if const_expr(HAS_SU_K):
                seq_len_kv_i64 = fx.Int64(fx.ptr_load(su_k_ptr + batch_idx))
            else:
                seq_len_kv_i64 = max_skv_i64

        kv_tile_active = kv_start < seq_phys_kv_i64

        def _run_workgroup_body():
            c_zero_f = fx.Float32(0.0)
            c_one_f = fx.Float32(1.0)
            c_neg_large = fx.Float32(-1.0e30)
            c_empty_thresh = fx.Float32(-1.0e29)
            c_log2e = fx.Float32(LOG2E)
            c_zero_v8f32 = Vec.filled(8, 0.0, fx.Float32)
            c_zero_v8half = Vec.filled(8, 0.0, elem_dtype)

            seq_len_q_i32 = fx.Int32(seq_len_q_i64)
            seq_len_kv_i32 = fx.Int32(seq_len_kv_i64)
            batch_idx_i32 = fx.Int32(batch_idx)

            kv_row = kv_start + wave_kv_offset + lane16
            kv_row_i32 = fx.Int32(kv_row)
            kv_in_bounds = kv_row < seq_len_kv_i64
            kv_in_phys = kv_row < seq_phys_kv_i64

            # ---- Load K (and V if DO_DK) ONCE into VGPRs (KV_IN_REGS) or LDS ----
            has_kv = seq_len_kv_i64 > fx.Int64(0)
            if const_expr(HAS_CU_K):
                k_bh_off_raw = k_seq_start * stride_ks + kv_head_idx * stride_kh
                v_bh_off_raw = k_seq_start * stride_vs + kv_head_idx * stride_vh
            else:
                k_bh_off_raw = batch_idx * stride_kb + kv_head_idx * stride_kh
                v_bh_off_raw = batch_idx * stride_vb + kv_head_idx * stride_vh
            k_bh_off = has_kv.select(k_bh_off_raw, fx.Int64(0))
            v_bh_off = has_kv.select(v_bh_off_raw, fx.Int64(0))
            k_max_elems = has_kv.select(
                (seq_len_kv_i64 - fx.Int64(1)) * stride_ks + fx.Int64(HEAD_DIM_QK),
                fx.Int64(0),
            )
            v_max_elems = has_kv.select(
                (seq_len_kv_i64 - fx.Int64(1)) * stride_vs + fx.Int64(HEAD_DIM_V),
                fx.Int64(0),
            )
            k_buf_ptr = bounds_checked_buf_ptr(
                fx.add_offset(k_elem_ptr, k_bh_off), k_max_elems * fx.Int64(2)
            )
            v_buf_ptr = bounds_checked_buf_ptr(
                fx.add_offset(v_elem_ptr, v_bh_off), v_max_elems * fx.Int64(2)
            )

            k_reg_packs = []
            v_reg_packs = []
            if const_expr(KV_IN_REGS):
                kv_row_safe = kv_in_bounds.select(kv_row, fx.Int64(0))
                k_row_off = kv_row_safe * stride_ks
                v_row_off = kv_row_safe * stride_vs
                for ks in range_constexpr(K_STEPS_QK):
                    col = fx.Int64(ks * WMMA_K) + klane * fx.Int64(WMMA_LANE_K)
                    ok = kv_in_bounds
                    if const_expr(CHECK_HDIM_QK_OOB and (ks + 1) * WMMA_K > HEAD_DIM_QK):
                        ok = ok & (col < fx.Int64(HEAD_DIM_QK))
                    off = ok.select(k_row_off + col, k_max_elems)
                    k_reg_packs.append(_load_global_v8(k_buf_ptr, off))
                for ks in range_constexpr(K_STEPS_V):
                    col = fx.Int64(ks * WMMA_K) + klane * fx.Int64(WMMA_LANE_K)
                    ok = kv_in_bounds
                    if const_expr(CHECK_HDIM_V_OOB and (ks + 1) * WMMA_K > HEAD_DIM_V):
                        ok = ok & (col < fx.Int64(HEAD_DIM_V))
                    off = ok.select(v_row_off + col, v_max_elems)
                    v_reg_packs.append(_load_global_v8(v_buf_ptr, off))
            else:
                # Load K into LDS[LDS_K_BASE]
                for b_iv in range(fx.Int64(0), fx.Int64(NUM_BATCHES_K), fx.Int64(1)):
                    lc = tid + fx.Int64(b_iv) * fx.Int64(BLOCK_SIZE)
                    lds_r = lc // fx.Int64(TPR_QK)
                    lds_c = (lc % fx.Int64(TPR_QK)) * fx.Int64(VEC_WIDTH)
                    g_r = kv_start + lds_r
                    ok = g_r < seq_len_kv_i64
                    if const_expr(K_NEEDS_GUARD):
                        ok = ok & (lc < fx.Int64(NUM_K_CHUNKS))
                    if const_expr(CHECK_HDIM_QK_OOB):
                        ok = ok & (lds_c < fx.Int64(HEAD_DIM_QK))
                    off = ok.select(g_r * stride_ks + lds_c, k_max_elems)
                    vec = _load_global_v8(k_buf_ptr, off)
                    lds_idx = (
                        fx.Int32(LDS_K_BASE)
                        + fx.Int32(lds_r) * fx.Int32(K_STRIDE)
                        + fx.Int32(lds_c)
                    )
                    if const_expr(K_NEEDS_GUARD):
                        if lc < fx.Int64(NUM_K_CHUNKS):
                            lds_store(lds_idx, vec)
                    else:
                        lds_store(lds_idx, vec)

                # Load V into LDS[LDS_V_BASE] (needed whenever DO_DK)
                if const_expr(DO_DK):
                    for b_iv in range(fx.Int64(0), fx.Int64(NUM_BATCHES_V), fx.Int64(1)):
                        lc = tid + fx.Int64(b_iv) * fx.Int64(BLOCK_SIZE)
                        lds_r = lc // fx.Int64(TPR_V)
                        lds_c = (lc % fx.Int64(TPR_V)) * fx.Int64(VEC_WIDTH)
                        g_r = kv_start + lds_r
                        ok = g_r < seq_len_kv_i64
                        if const_expr(V_NEEDS_GUARD):
                            ok = ok & (lc < fx.Int64(NUM_V_CHUNKS))
                        if const_expr(CHECK_HDIM_V_OOB):
                            ok = ok & (lds_c < fx.Int64(HEAD_DIM_V))
                        off = ok.select(g_r * stride_vs + lds_c, v_max_elems)
                        vec = _load_global_v8(v_buf_ptr, off)
                        lds_idx = (
                            fx.Int32(LDS_V_BASE)
                            + fx.Int32(lds_r) * fx.Int32(V_STRIDE)
                            + fx.Int32(lds_c)
                        )
                        if const_expr(V_NEEDS_GUARD):
                            if lc < fx.Int64(NUM_V_CHUNKS):
                                lds_store(lds_idx, vec)
                        else:
                            lds_store(lds_idx, vec)

            # ---- Active Q-tile range for this KV tile ----
            causal_offset_i64 = seq_len_kv_i64 - seq_len_q_i64
            causal_offset_i32 = fx.Int32(causal_offset_i64)
            kv_end_excl = kv_start + fx.Int64(BLOCK_N)
            kv_end_clamped = (kv_end_excl < seq_len_kv_i64).select(
                kv_end_excl, seq_len_kv_i64
            )
            kv_tile_nonempty = kv_start < seq_len_kv_i64

            if const_expr(HAS_WINDOW_RIGHT):
                # k <= q + causal_offset + window_right  =>  q >= kv_start - causal_offset - window_right
                raw_q_min = kv_start - causal_offset_i64 - fx.Int64(window_right)
                clamped_q_min = (raw_q_min > fx.Int64(0)).select(
                    raw_q_min, fx.Int64(0)
                )
                q_tile_min = (clamped_q_min // fx.Int64(BLOCK_M)) * fx.Int64(BLOCK_M)
            else:
                q_tile_min = fx.Int64(0)

            if const_expr(HAS_WINDOW_LEFT):
                # k >= q + causal_offset - window_left  =>  q <= (kv_end_clamped - 1) - causal_offset + window_left
                raw_q_max = (
                    (kv_end_clamped - fx.Int64(1))
                    - causal_offset_i64
                    + fx.Int64(window_left)
                    + fx.Int64(1)
                )
                pos_q_max = (raw_q_max > fx.Int64(0)).select(raw_q_max, fx.Int64(0))
                q_tile_max_raw = (pos_q_max < seq_len_q_i64).select(
                    pos_q_max, seq_len_q_i64
                )
            else:
                q_tile_max_raw = seq_len_q_i64

            q_tile_max = kv_tile_nonempty.select(q_tile_max_raw, fx.Int64(0))
            q_tile_min_clamped = (q_tile_min < q_tile_max).select(
                q_tile_min, q_tile_max
            )

            # Softcap / score_mod scale constants
            if const_expr(HAS_SOFTCAP and HAS_SCORE_MOD):
                pre_tanh_scale = (c_one_f / softcap_val) * fx.Float32(2.0 * LOG2E)
            elif const_expr(HAS_SOFTCAP):
                pre_tanh_scale = (sm_scale / softcap_val) * fx.Float32(2.0 * LOG2E)
            sm_scale_log2 = sm_scale * c_log2e

            seqlen_info = SeqlenInfoQK(
                seqlen_q=seq_len_q_i32,
                seqlen_k=seq_len_kv_i32,
                offset_q=fx.Int32(q_seq_start),
                offset_k=fx.Int32(k_seq_start),
            )
            max_q_idx_clamp = (seq_len_q_i32 > fx.Int32(0)).select(
                seq_len_q_i32 - fx.Int32(1), fx.Int32(0)
            )
            max_k_idx_clamp = (seq_len_kv_i32 > fx.Int32(0)).select(
                seq_len_kv_i32 - fx.Int32(1), fx.Int32(0)
            )
            kv_mod_idx_clamped = (kv_row_i32 < max_k_idx_clamp).select(
                kv_row_i32, max_k_idx_clamp
            )

            # Lane-invariant LDS bases for WMMA loads (folds offsets into 16-bit ds_load immediates).
            k_wave_lane_base = (
                fx.Int32(LDS_K_BASE)
                + (fx.Int32(wave_kv_offset) + lane16_i32) * fx.Int32(K_STRIDE)
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            v_wave_lane_base = (
                fx.Int32(LDS_V_BASE)
                + (fx.Int32(wave_kv_offset) + lane16_i32) * fx.Int32(V_STRIDE)
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            q_lds_lane_base = (
                fx.Int32(LDS_Q_BASE)
                + lane16_i32 * fx.Int32(Q_STRIDE)
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            do_lds_lane_base = (
                fx.Int32(LDS_DO_BASE)
                + lane16_i32 * fx.Int32(DO_STRIDE)
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            qt_lds_lane_base = (
                fx.Int32(LDS_QT_BASE)
                + lane16_i32 * fx.Int32(QT_STRIDE)
                + ((lane16_i32 >> fx.Int32(3)) << fx.Int32(3))
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            dot_lds_lane_base = (
                fx.Int32(LDS_DOT_BASE)
                + lane16_i32 * fx.Int32(DOT_STRIDE)
                + ((lane16_i32 >> fx.Int32(3)) << fx.Int32(3))
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            QT_CHUNK_STEP = WMMA_N * QT_STRIDE + (WMMA_N // 8) * 8
            DOT_CHUNK_STEP = WMMA_N * DOT_STRIDE + (WMMA_N // 8) * 8

            # Row-pair cooperative store helpers (non-transposed AND transposed from same regs!)
            c_shuf_1 = fx.Int32(1)
            c_w32 = fx.Int32(WARP_SIZE)
            c_mask_lo = fx.Int32(0xFFFF)
            c_mask_hi = fx.Int32(0xFFFF0000)
            c_shift16 = fx.Int32(16)
            is_odd_i64 = tid & fx.Int64(1)
            is_odd_lane = (fx.Int32(lane) & c_shuf_1) != fx.Int32(0)
            d_half_off = is_odd_lane.select(fx.Int32(4), fx.Int32(0))

            def _store_pair_normal_and_transposed(
                vec,
                lc_i32,
                tpr,
                normal_base,
                normal_stride,
                t_base_i32,
                t_stride_i32,
                needs_guard,
                num_chunks,
                do_normal: bool,
                do_transposed: bool,
            ):
                pair_idx_i32 = lc_i32 >> fx.Int32(1)
                row_pair = pair_idx_i32 // fx.Int32(tpr)
                load_lane = pair_idx_i32 % fx.Int32(tpr)
                load_col = load_lane * fx.Int32(VEC_WIDTH)
                lds_r = row_pair * fx.Int32(2) + fx.Int32(is_odd_i64)

                if const_expr(do_normal):
                    n_off = (
                        fx.Int32(normal_base)
                        + lds_r * fx.Int32(normal_stride)
                        + load_col
                    )
                    if const_expr(needs_guard):
                        if lc_i32 < fx.Int32(num_chunks):
                            lds_store(n_off, vec)
                    else:
                        lds_store(n_off, vec)

                if const_expr(do_transposed):
                    v_i32 = Vec(vec).bitcast(fx.Int32)
                    dw0, dw1, dw2, dw3 = v_i32[0], v_i32[1], v_i32[2], v_i32[3]
                    send0 = is_odd_lane.select(dw0, dw2)
                    send1 = is_odd_lane.select(dw1, dw3)
                    recv0 = fx.Int32(send0).shuffle_xor(c_shuf_1, c_w32)
                    recv1 = fx.Int32(send1).shuffle_xor(c_shuf_1, c_w32)
                    ev0 = is_odd_lane.select(recv0, dw0)
                    od0 = is_odd_lane.select(dw2, recv0)
                    ev1 = is_odd_lane.select(recv1, dw1)
                    od1 = is_odd_lane.select(dw3, recv1)
                    w0 = (ev0 & c_mask_lo) | (od0 << c_shift16)
                    w1 = ev0.shrui(c_shift16) | (od0 & c_mask_hi)
                    w2 = (ev1 & c_mask_lo) | (od1 << c_shift16)
                    w3 = ev1.shrui(c_shift16) | (od1 & c_mask_hi)

                    d_base = load_col + d_half_off
                    stagger = (load_col >> fx.Int32(3)) * fx.Int32(4)
                    row0_off = (
                        fx.Int32(t_base_i32)
                        + d_base * fx.Int32(t_stride_i32)
                        + stagger
                        + row_pair
                    )
                    if const_expr(needs_guard):
                        if lc_i32 < fx.Int32(num_chunks):
                            fx.ptr_store(w0, lds_i32_ptr + row0_off)
                            fx.ptr_store(
                                w1, lds_i32_ptr + (row0_off + fx.Int32(t_stride_i32))
                            )
                            fx.ptr_store(
                                w2,
                                lds_i32_ptr + (row0_off + fx.Int32(2 * t_stride_i32)),
                            )
                            fx.ptr_store(
                                w3,
                                lds_i32_ptr + (row0_off + fx.Int32(3 * t_stride_i32)),
                            )
                    else:
                        fx.ptr_store(w0, lds_i32_ptr + row0_off)
                        fx.ptr_store(
                            w1, lds_i32_ptr + (row0_off + fx.Int32(t_stride_i32))
                        )
                        fx.ptr_store(
                            w2, lds_i32_ptr + (row0_off + fx.Int32(2 * t_stride_i32))
                        )
                        fx.ptr_store(
                            w3, lds_i32_ptr + (row0_off + fx.Int32(3 * t_stride_i32))
                        )

            gpu.barrier()  # K and V are now ready in LDS for the entire WG lifetime.

            # Persistent dK and dV accumulators in VGPRs across all GQA heads & Q tiles.
            init_accs = []
            if const_expr(DO_DK):
                for _ in range_constexpr(D_QK_CHUNKS):
                    init_accs.append(c_zero_v8f32)
            if const_expr(DO_DV):
                for _ in range_constexpr(D_V_CHUNKS):
                    init_accs.append(c_zero_v8f32)

            NUM_DK_ACCS = D_QK_CHUNKS if DO_DK else 0
            NUM_DV_ACCS = D_V_CHUNKS if DO_DV else 0

            # Outer loop over GQA query heads belonging to this kv_head.
            g_state = init_accs
            for g_iv, g_st in range(
                fx.Int64(0), fx.Int64(GROUP_SIZE), fx.Int64(1), init=g_state
            ):
                q_head_idx = kv_head_idx * fx.Int64(GROUP_SIZE) + fx.Int64(g_iv)
                q_head_i32 = fx.Int32(q_head_idx)

                has_q = seq_len_q_i64 > fx.Int64(0)
                if const_expr(HAS_CU_Q):
                    q_bh_off_raw = q_seq_start * stride_qs + q_head_idx * stride_qh
                    do_bh_off_raw = q_seq_start * stride_dos + q_head_idx * stride_doh
                else:
                    q_bh_off_raw = batch_idx * stride_qb + q_head_idx * stride_qh
                    do_bh_off_raw = batch_idx * stride_dob + q_head_idx * stride_doh
                q_bh_off = has_q.select(q_bh_off_raw, fx.Int64(0))
                do_bh_off = has_q.select(do_bh_off_raw, fx.Int64(0))
                q_max_elems = has_q.select(
                    (seq_len_q_i64 - fx.Int64(1)) * stride_qs + fx.Int64(HEAD_DIM_QK),
                    fx.Int64(0),
                )
                do_max_elems = has_q.select(
                    (seq_len_q_i64 - fx.Int64(1)) * stride_dos + fx.Int64(HEAD_DIM_V),
                    fx.Int64(0),
                )
                q_buf_ptr = bounds_checked_buf_ptr(
                    fx.add_offset(q_elem_ptr, q_bh_off), q_max_elems * fx.Int64(2)
                )
                do_buf_ptr = bounds_checked_buf_ptr(
                    fx.add_offset(do_elem_ptr, do_bh_off), do_max_elems * fx.Int64(2)
                )

                def coop_load_q_pair(q_tile_start):
                    qts = fx.Int64(q_tile_start)
                    vecs = []
                    for bi in range_constexpr(NUM_BATCHES_Q):
                        lc = tid + fx.Int64(bi * BLOCK_SIZE)
                        pair_idx = lc >> fx.Int64(1)
                        r_pair = pair_idx // fx.Int64(TPR_QK)
                        l_lane = pair_idx % fx.Int64(TPR_QK)
                        lds_r = r_pair * fx.Int64(2) + is_odd_i64
                        lds_c = l_lane * fx.Int64(VEC_WIDTH)
                        g_r = qts + lds_r
                        ok = g_r < seq_len_q_i64
                        if const_expr(Q_NEEDS_GUARD):
                            ok = ok & (lc < fx.Int64(NUM_Q_CHUNKS))
                        if const_expr(CHECK_HDIM_QK_OOB):
                            ok = ok & (lds_c < fx.Int64(HEAD_DIM_QK))
                        off = ok.select(g_r * stride_qs + lds_c, q_max_elems)
                        vecs.append(_load_global_v8(q_buf_ptr, off))
                    return vecs

                def coop_load_do_pair(q_tile_start):
                    qts = fx.Int64(q_tile_start)
                    vecs = []
                    for bi in range_constexpr(NUM_BATCHES_DO):
                        lc = tid + fx.Int64(bi * BLOCK_SIZE)
                        pair_idx = lc >> fx.Int64(1)
                        r_pair = pair_idx // fx.Int64(TPR_V)
                        l_lane = pair_idx % fx.Int64(TPR_V)
                        lds_r = r_pair * fx.Int64(2) + is_odd_i64
                        lds_c = l_lane * fx.Int64(VEC_WIDTH)
                        g_r = qts + lds_r
                        ok = g_r < seq_len_q_i64
                        if const_expr(DO_NEEDS_GUARD):
                            ok = ok & (lc < fx.Int64(NUM_DO_CHUNKS))
                        if const_expr(CHECK_HDIM_V_OOB):
                            ok = ok & (lds_c < fx.Int64(HEAD_DIM_V))
                        off = ok.select(g_r * stride_dos + lds_c, do_max_elems)
                        vecs.append(_load_global_v8(do_buf_ptr, off))
                    return vecs

                def coop_stream_q_lds(q_tile_start, do_normal: bool, do_transposed: bool):
                    qts = fx.Int64(q_tile_start)
                    for b_iv in range(
                        fx.Int64(0), fx.Int64(NUM_BATCHES_Q), fx.Int64(1)
                    ):
                        lc = tid + fx.Int64(b_iv) * fx.Int64(BLOCK_SIZE)
                        pair_idx = lc >> fx.Int64(1)
                        r_pair = pair_idx // fx.Int64(TPR_QK)
                        l_lane = pair_idx % fx.Int64(TPR_QK)
                        lds_r = r_pair * fx.Int64(2) + is_odd_i64
                        lds_c = l_lane * fx.Int64(VEC_WIDTH)
                        g_r = qts + lds_r
                        ok = g_r < seq_len_q_i64
                        if const_expr(Q_NEEDS_GUARD):
                            ok = ok & (lc < fx.Int64(NUM_Q_CHUNKS))
                        if const_expr(CHECK_HDIM_QK_OOB):
                            ok = ok & (lds_c < fx.Int64(HEAD_DIM_QK))
                        off = ok.select(g_r * stride_qs + lds_c, q_max_elems)
                        vec = _load_global_v8(q_buf_ptr, off)
                        _store_pair_normal_and_transposed(
                            vec,
                            fx.Int32(lc),
                            TPR_QK,
                            LDS_Q_BASE,
                            Q_STRIDE,
                            LDS_QT_BASE // 2,
                            QT_STRIDE_I32,
                            Q_NEEDS_GUARD,
                            NUM_Q_CHUNKS,
                            do_normal,
                            do_transposed,
                        )

                def coop_stream_do_lds(q_tile_start, do_normal: bool, do_transposed: bool):
                    qts = fx.Int64(q_tile_start)
                    for b_iv in range(
                        fx.Int64(0), fx.Int64(NUM_BATCHES_DO), fx.Int64(1)
                    ):
                        lc = tid + fx.Int64(b_iv) * fx.Int64(BLOCK_SIZE)
                        pair_idx = lc >> fx.Int64(1)
                        r_pair = pair_idx // fx.Int64(TPR_V)
                        l_lane = pair_idx % fx.Int64(TPR_V)
                        lds_r = r_pair * fx.Int64(2) + is_odd_i64
                        lds_c = l_lane * fx.Int64(VEC_WIDTH)
                        g_r = qts + lds_r
                        ok = g_r < seq_len_q_i64
                        if const_expr(DO_NEEDS_GUARD):
                            ok = ok & (lc < fx.Int64(NUM_DO_CHUNKS))
                        if const_expr(CHECK_HDIM_V_OOB):
                            ok = ok & (lds_c < fx.Int64(HEAD_DIM_V))
                        off = ok.select(g_r * stride_dos + lds_c, do_max_elems)
                        vec = _load_global_v8(do_buf_ptr, off)
                        _store_pair_normal_and_transposed(
                            vec,
                            fx.Int32(lc),
                            TPR_V,
                            LDS_DO_BASE,
                            DO_STRIDE,
                            LDS_DOT_BASE // 2,
                            DOT_STRIDE_I32,
                            DO_NEEDS_GUARD,
                            NUM_DO_CHUNKS,
                            do_normal,
                            do_transposed,
                        )

                def coop_load_lse_d_lds(q_tile_start):
                    if tid < fx.Int64(BLOCK_M):
                        q_idx = fx.Int64(q_tile_start) + tid
                        in_q = q_idx < seq_len_q_i64
                        q_safe = in_q.select(q_idx, fx.Int64(0))
                        if const_expr(HAS_CU_Q):
                            lse_off = (
                                q_head_idx * stride_lse_h
                                + (q_seq_start + q_safe) * stride_lse_s
                            )
                            d_off = q_head_idx * fx.Int64(total_q_tokens) + (
                                q_seq_start + q_safe
                            )
                        else:
                            lse_off = (
                                batch_idx * stride_lse_b
                                + q_head_idx * stride_lse_h
                                + q_safe * stride_lse_s
                            )
                            d_off = (
                                (batch_idx * num_heads_q_i64 + q_head_idx)
                                * fx.Int64(total_q_tokens)
                                + q_safe
                            )
                        raw_lse = in_q.select(
                            fx.Float32(fx.ptr_load(lse_ptr + lse_off)), c_neg_large
                        )
                        # Bitwise -inf / NaN guard immune to -ffast-math!
                        lse_bits = raw_lse.bitcast(fx.Int32)
                        lse_nonfinite = (lse_bits & fx.Int32(0x7F800000)) == fx.Int32(
                            0x7F800000
                        )
                        lse_ok = in_q & (~lse_nonfinite)
                        if const_expr(not HAS_SOFTCAP and not HAS_SCORE_MOD):
                            # Pre-scale -(LSE * LOG2E) once per row instead of 16x per wave.
                            # Non-finite (-inf) or OOB maps to -1e30 -> exp2(-1e30) == 0.
                            lse_lds_val = lse_ok.select(
                                c_zero_f - raw_lse * c_log2e, c_neg_large
                            )
                        else:
                            lse_lds_val = lse_ok.select(raw_lse, c_neg_large)
                        fx.ptr_store(
                            lse_lds_val,
                            lds_f32_ptr + (fx.Int32(LDS_LSE_BASE_F32) + tid_i32),
                        )
                        if const_expr(DO_DK):
                            raw_d = in_q.select(
                                fx.Float32(fx.ptr_load(d_ptr + d_off)), c_zero_f
                            )
                            fx.ptr_store(
                                raw_d, lds_f32_ptr + (fx.Int32(LDS_D_BASE_F32) + tid_i32)
                            )

                def _store_q_do_to_lds(q_vecs_in, do_vecs_in):
                    for bi in range_constexpr(NUM_BATCHES_Q):
                        _store_pair_normal_and_transposed(
                            q_vecs_in[bi],
                            tid_i32 + fx.Int32(bi * BLOCK_SIZE),
                            TPR_QK,
                            LDS_Q_BASE,
                            Q_STRIDE,
                            LDS_QT_BASE // 2,
                            QT_STRIDE_I32,
                            Q_NEEDS_GUARD,
                            NUM_Q_CHUNKS,
                            do_normal=True,
                            do_transposed=True,
                        )
                    for bi in range_constexpr(NUM_BATCHES_DO):
                        _store_pair_normal_and_transposed(
                            do_vecs_in[bi],
                            tid_i32 + fx.Int32(bi * BLOCK_SIZE),
                            TPR_V,
                            LDS_DO_BASE,
                            DO_STRIDE,
                            LDS_DOT_BASE // 2,
                            DOT_STRIDE_I32,
                            DO_NEEDS_GUARD,
                            NUM_DO_CHUNKS,
                            do_normal=True,
                            do_transposed=True,
                        )

                # Main Q-tile loop for this query head.
                q_init = [g_st[i] for i in range_constexpr(NUM_DK_ACCS + NUM_DV_ACCS)]
                q_res = q_init
                for q_block_start, q_st in range(
                    q_tile_min_clamped, q_tile_max, fx.Int64(BLOCK_M), init=q_init
                ):
                    dk_accs = [q_st[i] for i in range_constexpr(NUM_DK_ACCS)]
                    dv_accs = [
                        q_st[NUM_DK_ACCS + i] for i in range_constexpr(NUM_DV_ACCS)
                    ]

                    # 1. Stage Q/Q_T (+ dO/dO_T in KV_IN_REGS 4-slot mode) + LSE/D into LDS.
                    coop_load_lse_d_lds(q_block_start)
                    if const_expr(KV_IN_REGS):
                        q_vecs = coop_load_q_pair(q_block_start)
                        do_vecs = coop_load_do_pair(q_block_start)
                        _store_q_do_to_lds(q_vecs, do_vecs)
                        gpu.barrier()
                    elif const_expr(STREAM_STAGING):
                        coop_stream_q_lds(
                            q_block_start, do_normal=True, do_transposed=False
                        )
                        gpu.barrier()
                    else:
                        q_vecs = coop_load_q_pair(q_block_start)
                        for bi in range_constexpr(NUM_BATCHES_Q):
                            _store_pair_normal_and_transposed(
                                q_vecs[bi],
                                tid_i32 + fx.Int32(bi * BLOCK_SIZE),
                                TPR_QK,
                                LDS_Q_BASE,
                                Q_STRIDE,
                                LDS_QT_BASE // 2,
                                QT_STRIDE_I32,
                                Q_NEEDS_GUARD,
                                NUM_Q_CHUNKS,
                                do_normal=True,
                                do_transposed=DO_DK,
                            )
                        gpu.barrier()
                        do_vecs = coop_load_do_pair(q_block_start)

                    q_start_i32 = fx.Int32(q_block_start)
                    klane_off_i32 = klane_i32 * fx.Int32(8)
                    kv_idx_arg = (
                        kv_mod_idx_clamped
                        if const_expr(NUM_AUX_TENSORS > 0)
                        else kv_row_i32
                    )

                    # Wave-uniform causal/window skip (saves ~10%+ diagonal FLOPs at BN=128!)
                    wave_kv_start_i32 = fx.Int32(kv_start + wave_kv_offset)
                    wave_kv_last_i32 = wave_kv_start_i32 + fx.Int32(WMMA_M - 1)
                    wave_active = wave_kv_start_i32 < seq_len_kv_i32
                    if const_expr(HAS_WINDOW_RIGHT):
                        wave_active = wave_active & (
                            wave_kv_start_i32
                            <= (
                                q_start_i32
                                + fx.Int32(BLOCK_M - 1)
                                + causal_offset_i32
                                + window_right
                            )
                        )
                    if const_expr(HAS_WINDOW_LEFT):
                        wave_active = wave_active & (
                            wave_kv_last_i32
                            >= (q_start_i32 + causal_offset_i32 - window_left)
                        )

                    if const_expr(KV_IN_REGS):
                        if wave_active:
                            # 2. GEMM 1: S^T = K @ Q^T (software-pipelined Q LDS loads)
                            s_accs = [c_zero_v8f32 for _ in range_constexpr(M_SUB_TILES)]
                            cur_q = [
                                Vec(
                                    lds_load(
                                        q_lds_lane_base + fx.Int32(ms * WMMA_M * Q_STRIDE),
                                        8,
                                    )
                                )
                                for ms in range_constexpr(M_SUB_TILES)
                            ]
                            for ks in range_constexpr(K_STEPS_QK):
                                has_next_k = const_expr(ks + 1 < K_STEPS_QK)
                                if const_expr(has_next_k):
                                    next_q = [
                                        Vec(
                                            lds_load(
                                                q_lds_lane_base
                                                + fx.Int32(
                                                    ms * WMMA_M * Q_STRIDE
                                                    + (ks + 1) * WMMA_K
                                                ),
                                                8,
                                            )
                                        )
                                        for ms in range_constexpr(M_SUB_TILES)
                                    ]
                                k_pack = k_reg_packs[ks]
                                for ms in range_constexpr(M_SUB_TILES):
                                    s_accs[ms] = wmma_acc(cur_q[ms], k_pack, s_accs[ms])
                                rocdl.sched_barrier(0)
                                if const_expr(has_next_k):
                                    cur_q = next_q

                            # 3. Recompute P^T in registers (real wave-uniform interior branch!)
                            p_vals = [
                                c_zero_f for _ in range_constexpr(M_SUB_TILES * 8)
                            ]
                            valid_flags = []
                            th_vals = []
                            s_pre_vals = []
                            p_packs = [
                                c_zero_v8half for _ in range_constexpr(M_SUB_TILES)
                            ]

                            use_fast_interior = const_expr(
                                (not HAS_SCORE_MOD)
                                and (not HAS_SCORE_MOD_BWD)
                                and (not HAS_MASK_MOD)
                                and (not HAS_SOFTCAP)
                            )
                            if const_expr(use_fast_interior):
                                tile_interior = (
                                    (q_start_i32 + fx.Int32(BLOCK_M) <= seq_len_q_i32)
                                    & (wave_kv_last_i32 < seq_len_kv_i32)
                                )
                                if const_expr(HAS_WINDOW_RIGHT):
                                    tile_interior = tile_interior & (
                                        wave_kv_last_i32
                                        <= (
                                            q_start_i32
                                            + causal_offset_i32
                                            + window_right
                                        )
                                    )
                                if const_expr(HAS_WINDOW_LEFT):
                                    tile_interior = tile_interior & (
                                        wave_kv_start_i32
                                        >= (
                                            q_start_i32
                                            + fx.Int32(BLOCK_M - 1)
                                            + causal_offset_i32
                                            - window_left
                                        )
                                    )

                                if tile_interior:
                                    p_vals_in = []
                                    for ms in range_constexpr(M_SUB_TILES):
                                        for r in range_constexpr(8):
                                            s_raw = Vec(s_accs[ms])[r]
                                            neg_lse_l2 = fx.Float32(
                                                fx.ptr_load(
                                                    lds_f32_ptr
                                                    + (
                                                        fx.Int32(
                                                            LDS_LSE_BASE_F32
                                                            + ms * 16
                                                            + r
                                                        )
                                                        + klane_off_i32
                                                    )
                                                )
                                            )
                                            p_v = fx.exp2(
                                                fx.math.fma(
                                                    s_raw, sm_scale_log2, neg_lse_l2
                                                ),
                                                fastmath="fast",
                                            )
                                            p_vals_in.append(p_v)
                                    p_vals = p_vals_in
                                else:
                                    p_vals_bd = []
                                    for ms in range_constexpr(M_SUB_TILES):
                                        for r in range_constexpr(8):
                                            q_off_tile = (
                                                fx.Int32(ms * 16 + r) + klane_off_i32
                                            )
                                            q_idx_i32 = q_start_i32 + q_off_tile
                                            s_raw = Vec(s_accs[ms])[r]
                                            neg_lse_l2 = fx.Float32(
                                                fx.ptr_load(
                                                    lds_f32_ptr
                                                    + (
                                                        fx.Int32(LDS_LSE_BASE_F32)
                                                        + q_off_tile
                                                    )
                                                )
                                            )
                                            oob = (q_idx_i32 >= seq_len_q_i32) | (
                                                kv_row_i32 >= seq_len_kv_i32
                                            )
                                            if const_expr(HAS_WINDOW_RIGHT):
                                                oob = oob | (
                                                    kv_row_i32
                                                    > (
                                                        q_idx_i32
                                                        + causal_offset_i32
                                                        + window_right
                                                    )
                                                )
                                            if const_expr(HAS_WINDOW_LEFT):
                                                oob = oob | (
                                                    kv_row_i32
                                                    < (
                                                        q_idx_i32
                                                        + causal_offset_i32
                                                        - window_left
                                                    )
                                                )
                                            raw_arg = fx.math.fma(
                                                s_raw, sm_scale_log2, neg_lse_l2
                                            )
                                            p_v = oob.select(
                                                c_zero_f,
                                                fx.exp2(raw_arg, fastmath="fast"),
                                            )
                                            p_vals_bd.append(p_v)
                                    p_vals = p_vals_bd
                                p_packs = [
                                    _pack_half_v8(
                                        [
                                            p_vals[ms * 8 + r]
                                            for r in range_constexpr(8)
                                        ]
                                    )
                                    for ms in range_constexpr(M_SUB_TILES)
                                ]
                            else:
                                p_vals_g = []
                                p_packs_g = []
                                for ms in range_constexpr(M_SUB_TILES):
                                    p_slice = []
                                    for r in range_constexpr(8):
                                        q_off_tile = (
                                            fx.Int32(ms * 16 + r) + klane_off_i32
                                        )
                                        q_idx_i32 = q_start_i32 + q_off_tile
                                        s_raw = Vec(s_accs[ms])[r]
                                        lse_val = fx.Float32(
                                            fx.ptr_load(
                                                lds_f32_ptr
                                                + (
                                                    fx.Int32(LDS_LSE_BASE_F32)
                                                    + q_off_tile
                                                )
                                            )
                                        )
                                        q_idx_arg = (
                                            (q_idx_i32 < max_q_idx_clamp).select(
                                                q_idx_i32, max_q_idx_clamp
                                            )
                                            if const_expr(NUM_AUX_TENSORS > 0)
                                            else q_idx_i32
                                        )
                                        s_pre = s_raw * sm_scale
                                        if const_expr(HAS_SCORE_MOD_BWD):
                                            s_pre_vals.append(s_pre)
                                        if const_expr(HAS_SCORE_MOD):
                                            s_mod = fx.Float32(
                                                invoke_score_mod(
                                                    score_mod,
                                                    s_pre,
                                                    batch_idx_i32,
                                                    q_head_i32,
                                                    q_idx_arg,
                                                    kv_idx_arg,
                                                    seqlen_info,
                                                    aux_views,
                                                    aux_scalar_vals,
                                                )
                                            )
                                            sm_masked = s_mod < c_empty_thresh
                                            s_mod_clean = sm_masked.select(
                                                c_zero_f, s_mod
                                            )
                                        else:
                                            sm_masked = False
                                            s_mod_clean = s_raw
                                        if const_expr(HAS_SOFTCAP):
                                            x_sc = s_mod_clean * pre_tanh_scale
                                            abs_x = fx.absf(x_sc)
                                            t = fx.exp2(
                                                c_zero_f - abs_x, fastmath="fast"
                                            )
                                            abs_th = (c_one_f - t) / (c_one_f + t)
                                            th = (x_sc >= c_zero_f).select(
                                                abs_th, c_zero_f - abs_th
                                            )
                                            s_eff = th * softcap_val
                                            th_vals.append(th)
                                        elif const_expr(HAS_SCORE_MOD):
                                            s_eff = s_mod_clean
                                        oob = (q_idx_i32 >= seq_len_q_i32) | (
                                            kv_row_i32 >= seq_len_kv_i32
                                        )
                                        if const_expr(HAS_WINDOW_RIGHT):
                                            oob = oob | (
                                                kv_row_i32
                                                > (
                                                    q_idx_i32
                                                    + causal_offset_i32
                                                    + window_right
                                                )
                                            )
                                        if const_expr(HAS_WINDOW_LEFT):
                                            oob = oob | (
                                                kv_row_i32
                                                < (
                                                    q_idx_i32
                                                    + causal_offset_i32
                                                    - window_left
                                                )
                                            )
                                        if const_expr(HAS_MASK_MOD):
                                            keep = fx.Boolean(
                                                invoke_mask_mod(
                                                    mask_mod,
                                                    batch_idx_i32,
                                                    q_head_i32,
                                                    q_idx_arg,
                                                    kv_idx_arg,
                                                    seqlen_info,
                                                    aux_views,
                                                    aux_scalar_vals,
                                                )
                                            )
                                            oob = oob | (~keep)
                                        if const_expr(HAS_SCORE_MOD):
                                            oob = oob | sm_masked
                                        valid = (~oob) & (lse_val > c_empty_thresh)
                                        if const_expr(HAS_SOFTCAP or HAS_SCORE_MOD):
                                            raw_arg = (s_eff - lse_val) * c_log2e
                                        else:
                                            raw_arg = fx.math.fma(
                                                s_raw, sm_scale_log2, lse_val
                                            )
                                        safe_arg = valid.select(raw_arg, c_neg_large)
                                        p_v = valid.select(
                                            fx.exp2(safe_arg, fastmath="fast"), c_zero_f
                                        )
                                        p_slice.append(p_v)
                                        p_vals_g.append(p_v)
                                        valid_flags.append(valid)
                                    p_packs_g.append(_pack_half_v8(p_slice))
                                p_vals = p_vals_g
                                p_packs = p_packs_g

                            # 4. GEMM 2: dV += P^T @ dO (2-deep prefetched dO_T LDS loads)
                            dv_tmp = list(dv_accs)
                            for ms in range_constexpr(M_SUB_TILES):
                                p_cur = p_packs[ms]
                                dot_buf = [
                                    Vec(
                                        lds_load(
                                            dot_lds_lane_base
                                            + fx.Int32(
                                                dc * DOT_CHUNK_STEP + ms * WMMA_K
                                            ),
                                            8,
                                        )
                                    )
                                    for dc in range_constexpr(min(2, D_V_CHUNKS))
                                ]
                                for dc in range_constexpr(D_V_CHUNKS):
                                    dv_tmp[dc] = wmma_acc(
                                        dot_buf[dc % 2], p_cur, dv_tmp[dc]
                                    )
                                    if const_expr(dc + 2 < D_V_CHUNKS):
                                        dot_buf[dc % 2] = Vec(
                                            lds_load(
                                                dot_lds_lane_base
                                                + fx.Int32(
                                                    (dc + 2) * DOT_CHUNK_STEP
                                                    + ms * WMMA_K
                                                ),
                                                8,
                                            )
                                        )
                                    if const_expr((dc % 2) == 1 or dc + 1 == D_V_CHUNKS):
                                        rocdl.sched_barrier(0)
                            dv_accs = dv_tmp

                            # 5. GEMM 3: dP^T = V @ dO^T (pipelined dO LDS loads)
                            dp_accs = [c_zero_v8f32 for _ in range_constexpr(M_SUB_TILES)]
                            cur_do = [
                                Vec(
                                    lds_load(
                                        do_lds_lane_base
                                        + fx.Int32(ms * WMMA_M * DO_STRIDE),
                                        8,
                                    )
                                )
                                for ms in range_constexpr(M_SUB_TILES)
                            ]
                            for ks in range_constexpr(K_STEPS_V):
                                has_next_k = const_expr(ks + 1 < K_STEPS_V)
                                if const_expr(has_next_k):
                                    next_do = [
                                        Vec(
                                            lds_load(
                                                do_lds_lane_base
                                                + fx.Int32(
                                                    ms * WMMA_M * DO_STRIDE
                                                    + (ks + 1) * WMMA_K
                                                ),
                                                8,
                                            )
                                        )
                                        for ms in range_constexpr(M_SUB_TILES)
                                    ]
                                v_pack = v_reg_packs[ks]
                                for ms in range_constexpr(M_SUB_TILES):
                                    dp_accs[ms] = wmma_acc(
                                        cur_do[ms], v_pack, dp_accs[ms]
                                    )
                                rocdl.sched_barrier(0)
                                if const_expr(has_next_k):
                                    cur_do = next_do

                            # 6. Compute dS^T = P^T * (dP^T - D)
                            ds_packs = []
                            for ms in range_constexpr(M_SUB_TILES):
                                ds_slice = []
                                for r in range_constexpr(8):
                                    idx = ms * 8 + r
                                    q_off_tile = fx.Int32(ms * 16 + r) + klane_off_i32
                                    d_val = fx.Float32(
                                        fx.ptr_load(
                                            lds_f32_ptr
                                            + (fx.Int32(LDS_D_BASE_F32) + q_off_tile)
                                        )
                                    )
                                    dp_v = Vec(dp_accs[ms])[r]
                                    ds_v = p_vals[idx] * (dp_v - d_val)
                                    if const_expr(HAS_SOFTCAP):
                                        th_v = th_vals[idx]
                                        ds_v = ds_v * (c_one_f - th_v * th_v)
                                    if const_expr(HAS_SCORE_MOD_BWD):
                                        q_idx_i32 = q_start_i32 + q_off_tile
                                        q_idx_arg = (
                                            (q_idx_i32 < max_q_idx_clamp).select(
                                                q_idx_i32, max_q_idx_clamp
                                            )
                                            if const_expr(NUM_AUX_TENSORS > 0)
                                            else q_idx_i32
                                        )
                                        ds_mod = fx.Float32(
                                            invoke_score_mod_bwd(
                                                score_mod_bwd,
                                                ds_v,
                                                s_pre_vals[idx],
                                                batch_idx_i32,
                                                q_head_i32,
                                                q_idx_arg,
                                                kv_idx_arg,
                                                seqlen_info,
                                                aux_views,
                                                aux_scalar_vals,
                                            )
                                        )
                                        ds_v = valid_flags[idx].select(ds_mod, c_zero_f)
                                    ds_slice.append(ds_v)
                                ds_packs.append(_pack_half_v8(ds_slice))

                            # 7. GEMM 4: dK += dS^T @ Q (2-deep prefetched Q_T LDS loads)
                            dk_tmp = list(dk_accs)
                            for ms in range_constexpr(M_SUB_TILES):
                                ds_cur = ds_packs[ms]
                                qt_buf = [
                                    Vec(
                                        lds_load(
                                            qt_lds_lane_base
                                            + fx.Int32(
                                                dc * QT_CHUNK_STEP + ms * WMMA_K
                                            ),
                                            8,
                                        )
                                    )
                                    for dc in range_constexpr(min(2, D_QK_CHUNKS))
                                ]
                                for dc in range_constexpr(D_QK_CHUNKS):
                                    dk_tmp[dc] = wmma_acc(
                                        qt_buf[dc % 2], ds_cur, dk_tmp[dc]
                                    )
                                    if const_expr(dc + 2 < D_QK_CHUNKS):
                                        qt_buf[dc % 2] = Vec(
                                            lds_load(
                                                qt_lds_lane_base
                                                + fx.Int32(
                                                    (dc + 2) * QT_CHUNK_STEP
                                                    + ms * WMMA_K
                                                ),
                                                8,
                                            )
                                        )
                                    if const_expr((dc % 2) == 1 or dc + 1 == D_QK_CHUNKS):
                                        rocdl.sched_barrier(0)
                            dk_accs = dk_tmp

                        # Barrier #2: all waves done reading scratch LDS before next Q tile writes it.
                        gpu.barrier()
                    else:
                        # Non-KV_IN_REGS path (large head dims D > 128 split into dv_only / dk_only)
                        s_accs = [c_zero_v8f32 for _ in range_constexpr(M_SUB_TILES)]
                        for ks in range_constexpr(K_STEPS_QK):
                            k_pack = Vec(
                                lds_load(k_wave_lane_base + fx.Int32(ks * WMMA_K), 8)
                            )
                            for ms in range_constexpr(M_SUB_TILES):
                                q_pack = Vec(
                                    lds_load(
                                        q_lds_lane_base
                                        + fx.Int32(ms * WMMA_M * Q_STRIDE + ks * WMMA_K),
                                        8,
                                    )
                                )
                                s_accs[ms] = wmma_acc(q_pack, k_pack, s_accs[ms])
                            rocdl.sched_barrier(0)

                        p_vals = []
                        valid_flags = []
                        th_vals = []
                        s_pre_vals = []
                        p_packs = []

                        for ms in range_constexpr(M_SUB_TILES):
                            p_slice = []
                            for r in range_constexpr(8):
                                q_off_tile = fx.Int32(ms * 16 + r) + klane_off_i32
                                q_idx_i32 = q_start_i32 + q_off_tile
                                q_idx_arg = (
                                    (q_idx_i32 < max_q_idx_clamp).select(
                                        q_idx_i32, max_q_idx_clamp
                                    )
                                    if const_expr(NUM_AUX_TENSORS > 0)
                                    else q_idx_i32
                                )

                                s_raw = Vec(s_accs[ms])[r]
                                s_pre = s_raw * sm_scale
                                if const_expr(HAS_SCORE_MOD_BWD):
                                    s_pre_vals.append(s_pre)

                                if const_expr(HAS_SCORE_MOD):
                                    s_mod = fx.Float32(
                                        invoke_score_mod(
                                            score_mod,
                                            s_pre,
                                            batch_idx_i32,
                                            q_head_i32,
                                            q_idx_arg,
                                            kv_idx_arg,
                                            seqlen_info,
                                            aux_views,
                                            aux_scalar_vals,
                                        )
                                    )
                                    sm_masked = s_mod < c_empty_thresh
                                    s_mod_clean = sm_masked.select(c_zero_f, s_mod)
                                else:
                                    sm_masked = False
                                    s_mod_clean = s_raw

                                if const_expr(HAS_SOFTCAP):
                                    x_sc = s_mod_clean * pre_tanh_scale
                                    abs_x = fx.absf(x_sc)
                                    t = fx.exp2(c_zero_f - abs_x, fastmath="fast")
                                    abs_th = (c_one_f - t) / (c_one_f + t)
                                    th = (x_sc >= c_zero_f).select(abs_th, c_zero_f - abs_th)
                                    s_eff = th * softcap_val
                                    th_vals.append(th)
                                elif const_expr(HAS_SCORE_MOD):
                                    s_eff = s_mod_clean

                                oob = (q_idx_i32 >= seq_len_q_i32) | (
                                    kv_row_i32 >= seq_len_kv_i32
                                )
                                if const_expr(HAS_WINDOW_RIGHT):
                                    oob = oob | (
                                        kv_row_i32
                                        > (q_idx_i32 + causal_offset_i32 + window_right)
                                    )
                                if const_expr(HAS_WINDOW_LEFT):
                                    oob = oob | (
                                        kv_row_i32
                                        < (q_idx_i32 + causal_offset_i32 - window_left)
                                    )
                                if const_expr(HAS_MASK_MOD):
                                    keep = fx.Boolean(
                                        invoke_mask_mod(
                                            mask_mod,
                                            batch_idx_i32,
                                            q_head_i32,
                                            q_idx_arg,
                                            kv_idx_arg,
                                            seqlen_info,
                                            aux_views,
                                            aux_scalar_vals,
                                        )
                                    )
                                    oob = oob | (~keep)
                                if const_expr(HAS_SCORE_MOD):
                                    oob = oob | sm_masked

                                lse_val = fx.Float32(
                                    fx.ptr_load(
                                        lds_f32_ptr
                                        + (fx.Int32(LDS_LSE_BASE_F32) + q_off_tile)
                                    )
                                )
                                valid = (~oob) & (lse_val > c_empty_thresh)
                                if const_expr(HAS_SOFTCAP or HAS_SCORE_MOD):
                                    raw_arg = (s_eff - lse_val) * c_log2e
                                else:
                                    raw_arg = fx.math.fma(
                                        s_raw, sm_scale_log2, lse_val
                                    )
                                safe_arg = valid.select(raw_arg, c_neg_large)
                                p_v = valid.select(
                                    fx.exp2(safe_arg, fastmath="fast"), c_zero_f
                                )
                                p_slice.append(p_v)
                                if const_expr(DO_DK):
                                    p_vals.append(p_v)
                                    valid_flags.append(valid)
                            if const_expr(DO_DV):
                                p_packs.append(_pack_half_v8(p_slice))

                        gpu.barrier()

                        if const_expr(DO_DV):
                            if const_expr(STREAM_STAGING):
                                coop_stream_do_lds(
                                    q_block_start, do_normal=False, do_transposed=True
                                )
                            else:
                                for bi in range_constexpr(NUM_BATCHES_DO):
                                    _store_pair_normal_and_transposed(
                                        do_vecs[bi],
                                        tid_i32 + fx.Int32(bi * BLOCK_SIZE),
                                        TPR_V,
                                        LDS_DO_BASE,
                                        DO_STRIDE,
                                        LDS_DOT_BASE // 2,
                                        DOT_STRIDE_I32,
                                        DO_NEEDS_GUARD,
                                        NUM_DO_CHUNKS,
                                        do_normal=(not COMPACT_SCRATCH) and DO_DK,
                                        do_transposed=True,
                                    )
                            gpu.barrier()

                            dv_tmp = list(dv_accs)
                            for ms in range_constexpr(M_SUB_TILES):
                                p_cur = p_packs[ms]
                                for dc in range_constexpr(D_V_CHUNKS):
                                    dot_pack = Vec(
                                        lds_load(
                                            dot_lds_lane_base
                                            + fx.Int32(dc * DOT_CHUNK_STEP + ms * WMMA_K),
                                            8,
                                        )
                                    )
                                    dv_tmp[dc] = wmma_acc(dot_pack, p_cur, dv_tmp[dc])
                                rocdl.sched_barrier(0)
                            dv_accs = dv_tmp

                        if const_expr(DO_DK):
                            if const_expr(COMPACT_SCRATCH):
                                if const_expr(DO_DV):
                                    gpu.barrier()
                                if const_expr(STREAM_STAGING):
                                    coop_stream_do_lds(
                                        q_block_start, do_normal=True, do_transposed=False
                                    )
                                else:
                                    for bi in range_constexpr(NUM_BATCHES_DO):
                                        _store_pair_normal_and_transposed(
                                            do_vecs[bi],
                                            tid_i32 + fx.Int32(bi * BLOCK_SIZE),
                                            TPR_V,
                                            LDS_DO_BASE,
                                            DO_STRIDE,
                                            LDS_DOT_BASE // 2,
                                            DOT_STRIDE_I32,
                                            DO_NEEDS_GUARD,
                                            NUM_DO_CHUNKS,
                                            do_normal=True,
                                            do_transposed=False,
                                        )
                                gpu.barrier()

                            dp_accs = [c_zero_v8f32 for _ in range_constexpr(M_SUB_TILES)]
                            for ks in range_constexpr(K_STEPS_V):
                                v_pack = Vec(
                                    lds_load(v_wave_lane_base + fx.Int32(ks * WMMA_K), 8)
                                )
                                for ms in range_constexpr(M_SUB_TILES):
                                    do_pack = Vec(
                                        lds_load(
                                            do_lds_lane_base
                                            + fx.Int32(
                                                ms * WMMA_M * DO_STRIDE + ks * WMMA_K
                                            ),
                                            8,
                                        )
                                    )
                                    dp_accs[ms] = wmma_acc(do_pack, v_pack, dp_accs[ms])
                                rocdl.sched_barrier(0)

                            ds_packs = []
                            for ms in range_constexpr(M_SUB_TILES):
                                ds_slice = []
                                for r in range_constexpr(8):
                                    idx = ms * 8 + r
                                    q_off_tile = fx.Int32(ms * 16 + r) + klane_off_i32
                                    d_val = fx.Float32(
                                        fx.ptr_load(
                                            lds_f32_ptr
                                            + (fx.Int32(LDS_D_BASE_F32) + q_off_tile)
                                        )
                                    )
                                    dp_v = Vec(dp_accs[ms])[r]
                                    ds_v = p_vals[idx] * (dp_v - d_val)
                                    if const_expr(HAS_SOFTCAP):
                                        th_v = th_vals[idx]
                                        ds_v = ds_v * (c_one_f - th_v * th_v)
                                    if const_expr(HAS_SCORE_MOD_BWD):
                                        q_idx_i32 = q_start_i32 + q_off_tile
                                        q_idx_arg = (
                                            (q_idx_i32 < max_q_idx_clamp).select(
                                                q_idx_i32, max_q_idx_clamp
                                            )
                                            if const_expr(NUM_AUX_TENSORS > 0)
                                            else q_idx_i32
                                        )
                                        ds_mod = fx.Float32(
                                            invoke_score_mod_bwd(
                                                score_mod_bwd,
                                                ds_v,
                                                s_pre_vals[idx],
                                                batch_idx_i32,
                                                q_head_i32,
                                                q_idx_arg,
                                                kv_idx_arg,
                                                seqlen_info,
                                                aux_views,
                                                aux_scalar_vals,
                                            )
                                        )
                                        ds_v = valid_flags[idx].select(ds_mod, c_zero_f)
                                    ds_slice.append(ds_v)
                                ds_packs.append(_pack_half_v8(ds_slice))

                            if const_expr(STREAM_STAGING):
                                gpu.barrier()
                                coop_stream_q_lds(
                                    q_block_start, do_normal=False, do_transposed=True
                                )
                                gpu.barrier()

                            dk_tmp = list(dk_accs)
                            for ms in range_constexpr(M_SUB_TILES):
                                ds_cur = ds_packs[ms]
                                for dc in range_constexpr(D_QK_CHUNKS):
                                    qt_pack = Vec(
                                        lds_load(
                                            qt_lds_lane_base
                                            + fx.Int32(dc * QT_CHUNK_STEP + ms * WMMA_K),
                                            8,
                                        )
                                    )
                                    dk_tmp[dc] = wmma_acc(qt_pack, ds_cur, dk_tmp[dc])
                                rocdl.sched_barrier(0)
                            dk_accs = dk_tmp

                        gpu.barrier()

                    q_res = yield dk_accs + dv_accs

                g_state = yield q_res

            # ---- Epilogue: scale dK by sm_scale and store dK / dV (zero atomics!) ----
            scale_vec = Vec.from_elements([sm_scale], fx.Float32).broadcast_to(8)
            if kv_in_phys:
                if const_expr(DO_DK):
                    if const_expr(HAS_CU_K):
                        dk_row_base = (
                            (k_seq_start + kv_row) * stride_dks
                            + kv_head_idx * stride_dkh
                        )
                    else:
                        dk_row_base = (
                            batch_idx * stride_dkb
                            + kv_row * stride_dks
                            + kv_head_idx * stride_dkh
                        )
                    for dc in range_constexpr(D_QK_CHUNKS):
                        d_col = fx.Int64(dc * WMMA_N) + klane * fx.Int64(8)
                        dk_scaled = Vec(g_state[dc] * scale_vec).to(elem_dtype)
                        dk_out_v = kv_in_bounds.select(dk_scaled, c_zero_v8half)
                        if const_expr(
                            CHECK_HDIM_QK_OOB and (dc + 1) * WMMA_N > HEAD_DIM_QK
                        ):
                            if klane == fx.Int64(0):
                                _store_global_v8_half(
                                    dk_elem_ptr, dk_row_base + d_col, dk_out_v
                                )
                        else:
                            _store_global_v8_half(
                                dk_elem_ptr, dk_row_base + d_col, dk_out_v
                            )

                if const_expr(DO_DV):
                    if const_expr(HAS_CU_K):
                        dv_row_base = (
                            (k_seq_start + kv_row) * stride_dvs
                            + kv_head_idx * stride_dvh
                        )
                    else:
                        dv_row_base = (
                            batch_idx * stride_dvb
                            + kv_row * stride_dvs
                            + kv_head_idx * stride_dvh
                        )
                    for dc in range_constexpr(D_V_CHUNKS):
                        d_col = fx.Int64(dc * WMMA_N) + klane * fx.Int64(8)
                        dv_cast = Vec(g_state[NUM_DK_ACCS + dc]).to(elem_dtype)
                        dv_out_v = kv_in_bounds.select(dv_cast, c_zero_v8half)
                        if const_expr(
                            CHECK_HDIM_V_OOB and (dc + 1) * WMMA_N > HEAD_DIM_V
                        ):
                            if klane == fx.Int64(0):
                                _store_global_v8_half(
                                    dv_elem_ptr, dv_row_base + d_col, dv_out_v
                                )
                        else:
                            _store_global_v8_half(
                                dv_elem_ptr, dv_row_base + d_col, dv_out_v
                            )

        if const_expr(HAS_VARLEN_K):
            if kv_tile_active:
                _run_workgroup_body()
        else:
            _run_workgroup_body()

    @flyc.jit
    def launch_bwd_dkv(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        DO: fx.Tensor,
        LSE: fx.Tensor,
        D_BUF: fx.Tensor,
        DK: fx.Tensor,
        DV: fx.Tensor,
        CU_SEQLENS_Q: fx.Tensor,
        CU_SEQLENS_K: fx.Tensor,
        SEQUSED_Q: fx.Tensor,
        SEQUSED_K: fx.Tensor,
        AUX0: fx.Tensor,
        AUX1: fx.Tensor,
        AUX2: fx.Tensor,
        AUX3: fx.Tensor,
        AUX_STRIDES: fx.Tensor,
        AUX_SCALARS_I32: fx.Tensor,
        AUX_SCALARS_F32: fx.Tensor,
        batch_size: fx.Int32,
        num_heads_q: fx.Int32,
        num_heads_kv: fx.Int32,
        max_seq_len_q: fx.Int32,
        max_seq_len_kv: fx.Int32,
        total_q_tokens: fx.Int32,
        stride_qb: fx.Int64,
        stride_qs: fx.Int64,
        stride_qh: fx.Int64,
        stride_kb: fx.Int64,
        stride_ks: fx.Int64,
        stride_kh: fx.Int64,
        stride_vb: fx.Int64,
        stride_vs: fx.Int64,
        stride_vh: fx.Int64,
        stride_dob: fx.Int64,
        stride_dos: fx.Int64,
        stride_doh: fx.Int64,
        stride_lse_b: fx.Int64,
        stride_lse_h: fx.Int64,
        stride_lse_s: fx.Int64,
        stride_dkb: fx.Int64,
        stride_dks: fx.Int64,
        stride_dkh: fx.Int64,
        stride_dvb: fx.Int64,
        stride_dvs: fx.Int64,
        stride_dvh: fx.Int64,
        sm_scale: fx.Float32,
        softcap_val: fx.Float32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        num_kv_tiles = (fx.Uint64(max_seq_len_kv) + fx.Uint64(BLOCK_N - 1)) // fx.Uint64(
            BLOCK_N
        )
        grid_x = fx.Uint64(batch_size) * fx.Uint64(num_heads_kv) * num_kv_tiles
        bwd_dkv_kernel._func.__name__ = kernel_tag
        kernel_attrs = {
            "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
            "rocdl.waves_per_eu": int(waves_per_eu),
        }
        launcher = bwd_dkv_kernel(
            Q,
            K,
            V,
            DO,
            LSE,
            D_BUF,
            DK,
            DV,
            CU_SEQLENS_Q,
            CU_SEQLENS_K,
            SEQUSED_Q,
            SEQUSED_K,
            AUX0,
            AUX1,
            AUX2,
            AUX3,
            AUX_STRIDES,
            AUX_SCALARS_I32,
            AUX_SCALARS_F32,
            batch_size,
            num_heads_q,
            num_heads_kv,
            max_seq_len_q,
            max_seq_len_kv,
            total_q_tokens,
            stride_qb,
            stride_qs,
            stride_qh,
            stride_kb,
            stride_ks,
            stride_kh,
            stride_vb,
            stride_vs,
            stride_vh,
            stride_dob,
            stride_dos,
            stride_doh,
            stride_lse_b,
            stride_lse_h,
            stride_lse_s,
            stride_dkb,
            stride_dks,
            stride_dkh,
            stride_dvb,
            stride_dvs,
            stride_dvh,
            sm_scale,
            softcap_val,
            window_left,
            window_right,
            value_attrs=kernel_attrs,
        )
        launcher.launch(grid=(grid_x, 1, 1), block=(BLOCK_SIZE, 1, 1), stream=stream)

    launch_bwd_dkv.compile_hints = {
        "fast_fp_math": fast_fp_math,
        "unsafe_fp_math": unsafe_fp_math,
        "llvm_options": {"enable-post-misched": False, "lsr-drop-solution": True},
    }

    def _launch(*args, **kwargs):
        stream = kwargs.pop("stream", fx.Stream(None))
        run_compiled(launch_bwd_dkv, *args, stream)

    return _launch


# ==============================================================================
# Milestone 3A — Role 2: Deterministic Q-Outer Backward Kernel (dQ)
# ==============================================================================


def get_bwd_dq_lds_bytes(
    head_dim_qk: int,
    head_dim_v: int,
    block_m: int,
    block_n: int,
    qdo_in_lds: bool = False,
) -> int:
    """Return static LDS allocation in bytes for Role 2 (Q-outer dQ) kernel."""
    d_qk_pad = _pad_hdim(head_dim_qk)
    d_v_pad = _pad_hdim(head_dim_v)
    k_elems = block_n * (d_qk_pad + 8)
    v_elems = block_n * (d_v_pad + 8)
    kt_elems = d_qk_pad * (block_n + 8) + (d_qk_pad // 8) * 8
    if qdo_in_lds:
        q_elems = block_m * (d_qk_pad + 8)
        do_elems = block_m * (d_v_pad + 8)
        kv_elems = max(k_elems, v_elems, kt_elems)
        return (q_elems + do_elems + kv_elems) * 2
    return (k_elems + v_elems + kt_elems) * 2


def pick_bwd_dq_tiles(
    head_dim_qk: int,
    head_dim_v: int,
) -> Tuple[int, int, int, bool]:
    """Return ``(block_m, block_n, waves_per_eu, qdo_in_lds)`` for Role 2."""
    d_qk_pad = _pad_hdim(head_dim_qk)
    d_v_pad = _pad_hdim(head_dim_v)
    if d_qk_pad > 128 or d_v_pad > 128:
        return 32, 32, 1, True
    if d_qk_pad <= 64 and d_v_pad <= 64:
        return 128, 64, 2, False
    # D <= 128: BM=128, BN=32 -> 27.9 KB LDS (<= 32 KB -> 2 WGs/CU!)
    return 128, 32, 2, False


def build_bwd_dq_gfx1201_module(
    head_dim_qk: int,
    head_dim_v: int,
    group_size: int = 1,
    causal: bool = False,
    dtype_str: str = "bf16",
    has_window_left: bool = False,
    has_window_right: bool = False,
    has_softcap: bool = False,
    block_m: int = 128,
    block_n: int = 32,
    waves_per_eu: int = 1,
    qdo_in_lds: bool = False,
    has_cu_seqlens_q: bool = False,
    has_cu_seqlens_k: bool = False,
    has_seqused_q: bool = False,
    has_seqused_k: bool = False,
    score_mod: Optional[Callable] = None,
    score_mod_bwd: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensor_specs: Tuple[Tuple[str, int], ...] = (),
    aux_scalar_specs: Tuple[str, ...] = (),
    unsafe_fp_math: bool = True,
    fast_fp_math: bool = True,
    daz: bool = True,
):
    """Build FlyDSL Role-2 deterministic Q-outer kernel computing ``dQ``."""
    WARP_SIZE = 32
    WMMA_M = 16
    WMMA_N = 16
    WMMA_K = 16
    WMMA_LANE_K = 8

    HEAD_DIM_QK = int(head_dim_qk)
    HEAD_DIM_V = int(head_dim_v)
    assert 16 <= HEAD_DIM_QK <= 256 and HEAD_DIM_QK % 8 == 0
    assert 16 <= HEAD_DIM_V <= 256 and HEAD_DIM_V % 8 == 0
    HEAD_DIM_QK_PAD = _pad_hdim(HEAD_DIM_QK)
    HEAD_DIM_V_PAD = _pad_hdim(HEAD_DIM_V)
    CHECK_HDIM_QK_OOB = HEAD_DIM_QK != HEAD_DIM_QK_PAD
    CHECK_HDIM_V_OOB = HEAD_DIM_V != HEAD_DIM_V_PAD

    assert dtype_str in ("bf16", "f16")
    assert block_m % WMMA_M == 0 and block_n % WMMA_K == 0
    assert group_size >= 1

    BLOCK_M = int(block_m)
    BLOCK_N = int(block_n)
    GROUP_SIZE = int(group_size)
    CAUSAL = bool(causal)
    HAS_WINDOW_LEFT = bool(has_window_left)
    HAS_WINDOW_RIGHT = bool(has_window_right or causal)
    HAS_SOFTCAP = bool(has_softcap)
    QDO_IN_LDS = bool(qdo_in_lds)
    HAS_CU_Q = bool(has_cu_seqlens_q)
    HAS_CU_K = bool(has_cu_seqlens_k)
    HAS_SU_Q = bool(has_seqused_q)
    HAS_SU_K = bool(has_seqused_k)
    HAS_VARLEN_Q = HAS_CU_Q or HAS_SU_Q
    HAS_SCORE_MOD = score_mod is not None
    HAS_SCORE_MOD_BWD = score_mod_bwd is not None
    HAS_MASK_MOD = mask_mod is not None
    NUM_AUX_TENSORS = len(aux_tensor_specs)
    NUM_AUX_SCALARS = len(aux_scalar_specs)
    assert NUM_AUX_TENSORS <= _MAX_AUX_TENSORS
    assert NUM_AUX_SCALARS <= _MAX_AUX_SCALARS

    if HAS_SCORE_MOD or HAS_SCORE_MOD_BWD:
        fast_fp_math = False
        unsafe_fp_math = False
        daz = False

    NUM_WAVES = BLOCK_M // WMMA_M
    BLOCK_SIZE = NUM_WAVES * WARP_SIZE

    N_SUB_TILES = BLOCK_N // WMMA_K
    K_STEPS_QK = HEAD_DIM_QK_PAD // WMMA_K
    K_STEPS_V = HEAD_DIM_V_PAD // WMMA_K
    D_QK_CHUNKS = HEAD_DIM_QK_PAD // WMMA_N

    VEC_WIDTH = 8
    TPR_QK = HEAD_DIM_QK_PAD // VEC_WIDTH
    TPR_V = HEAD_DIM_V_PAD // VEC_WIDTH

    NUM_K_CHUNKS = BLOCK_N * TPR_QK
    NUM_BATCHES_K = (NUM_K_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    K_NEEDS_GUARD = NUM_BATCHES_K * BLOCK_SIZE != NUM_K_CHUNKS

    NUM_V_CHUNKS = BLOCK_N * TPR_V
    NUM_BATCHES_V = (NUM_V_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    V_NEEDS_GUARD = NUM_BATCHES_V * BLOCK_SIZE != NUM_V_CHUNKS

    Q_STRIDE = HEAD_DIM_QK_PAD + 8
    DO_STRIDE = HEAD_DIM_V_PAD + 8
    K_STRIDE = HEAD_DIM_QK_PAD + 8
    V_STRIDE = HEAD_DIM_V_PAD + 8
    KT_STRIDE = BLOCK_N + 8
    KT_STRIDE_I32 = KT_STRIDE // 2

    LDS_Q_SIZE = BLOCK_M * Q_STRIDE if QDO_IN_LDS else 0
    LDS_DO_SIZE = BLOCK_M * DO_STRIDE if QDO_IN_LDS else 0
    LDS_K_SIZE = BLOCK_N * K_STRIDE
    LDS_V_SIZE = BLOCK_N * V_STRIDE
    LDS_KT_SIZE = HEAD_DIM_QK_PAD * KT_STRIDE + (HEAD_DIM_QK_PAD // 8) * 8

    LDS_Q_BASE = 0
    LDS_DO_BASE = LDS_Q_SIZE
    KV_START = LDS_DO_BASE + LDS_DO_SIZE
    if QDO_IN_LDS:
        LDS_K_BASE = KV_START
        LDS_V_BASE = KV_START
        LDS_KT_BASE = KV_START
        LDS_TOTAL_ELEMS = KV_START + max(LDS_K_SIZE, LDS_V_SIZE, LDS_KT_SIZE)
    else:
        LDS_K_BASE = KV_START
        LDS_V_BASE = LDS_K_BASE + LDS_K_SIZE
        LDS_KT_BASE = LDS_V_BASE + LDS_V_SIZE
        LDS_TOTAL_ELEMS = LDS_KT_BASE + LDS_KT_SIZE

    lds_bytes = LDS_TOTAL_ELEMS * 2
    assert lds_bytes <= GFX1201_LDS_CAPACITY_BYTES, (
        f"Role-2 LDS {lds_bytes}B exceeds gfx1201 64KB limit "
        f"(D_qk={HEAD_DIM_QK}, D_v={HEAD_DIM_V}, BM={BLOCK_M}, BN={BLOCK_N}, qdo_lds={QDO_IN_LDS})"
    )

    elem_numeric_cls = fx.BFloat16 if dtype_str == "bf16" else fx.Float16
    AUX_TENSOR_TYPES = tuple(_TAG_TO_FLY[tag] for tag, _ in aux_tensor_specs)
    AUX_TENSOR_NDIMS = tuple(ndim for _, ndim in aux_tensor_specs)

    @fx.struct
    class SharedStorage:
        arena: fx.Array[elem_numeric_cls, LDS_TOTAL_ELEMS, 16]

    mod_tag = ""
    if HAS_SCORE_MOD:
        mod_tag += f"_sm{id(score_mod) & 0xFFFF:x}"
    if HAS_SCORE_MOD_BWD:
        mod_tag += f"_smb{id(score_mod_bwd) & 0xFFFF:x}"
    if HAS_MASK_MOD:
        mod_tag += f"_mm{id(mask_mod) & 0xFFFF:x}"
    kernel_tag = (
        f"fa4_bwd_dq_gfx1201_{dtype_str}_dqk{HEAD_DIM_QK}_dv{HEAD_DIM_V}"
        f"_g{GROUP_SIZE}_bm{BLOCK_M}_bn{BLOCK_N}_wpe{waves_per_eu}_ql{int(QDO_IN_LDS)}"
        f"_c{int(CAUSAL)}_wl{int(HAS_WINDOW_LEFT)}_wr{int(HAS_WINDOW_RIGHT)}"
        f"_sc{int(HAS_SOFTCAP)}_vl{int(HAS_CU_Q)}{int(HAS_CU_K)}{int(HAS_SU_Q)}{int(HAS_SU_K)}{mod_tag}"
    )

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def bwd_dq_kernel(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        DO: fx.Tensor,
        LSE: fx.Tensor,
        D_BUF: fx.Tensor,
        DQ: fx.Tensor,
        CU_SEQLENS_Q: fx.Tensor,
        CU_SEQLENS_K: fx.Tensor,
        SEQUSED_Q: fx.Tensor,
        SEQUSED_K: fx.Tensor,
        AUX0: fx.Tensor,
        AUX1: fx.Tensor,
        AUX2: fx.Tensor,
        AUX3: fx.Tensor,
        AUX_STRIDES: fx.Tensor,
        AUX_SCALARS_I32: fx.Tensor,
        AUX_SCALARS_F32: fx.Tensor,
        batch_size: fx.Int32,
        num_heads_q: fx.Int32,
        num_heads_kv: fx.Int32,
        max_seq_len_q: fx.Int32,
        max_seq_len_kv: fx.Int32,
        total_q_tokens: fx.Int32,
        stride_qb: fx.Int64,
        stride_qs: fx.Int64,
        stride_qh: fx.Int64,
        stride_kb: fx.Int64,
        stride_ks: fx.Int64,
        stride_kh: fx.Int64,
        stride_vb: fx.Int64,
        stride_vs: fx.Int64,
        stride_vh: fx.Int64,
        stride_dob: fx.Int64,
        stride_dos: fx.Int64,
        stride_doh: fx.Int64,
        stride_lse_b: fx.Int64,
        stride_lse_h: fx.Int64,
        stride_lse_s: fx.Int64,
        stride_dqb: fx.Int64,
        stride_dqs: fx.Int64,
        stride_dqh: fx.Int64,
        sm_scale: fx.Float32,
        softcap_val: fx.Float32,
        window_left: fx.Int32,
        window_right: fx.Int32,
    ):
        elem_dtype = elem_numeric_cls
        _pack_half_v8 = _pack_half_v8_fn(dtype_str, elem_dtype)

        q_elem_ptr = as_global_ptr(Q, elem_dtype)
        k_elem_ptr = as_global_ptr(K, elem_dtype)
        v_elem_ptr = as_global_ptr(V, elem_dtype)
        do_elem_ptr = as_global_ptr(DO, elem_dtype)
        lse_ptr = as_global_ptr(LSE, fx.Float32)
        d_ptr = as_global_ptr(D_BUF, fx.Float32)
        dq_elem_ptr = as_global_ptr(DQ, elem_dtype)
        cu_q_ptr = as_global_ptr(CU_SEQLENS_Q, fx.Int32)
        cu_k_ptr = as_global_ptr(CU_SEQLENS_K, fx.Int32)
        su_q_ptr = as_global_ptr(SEQUSED_Q, fx.Int32)
        su_k_ptr = as_global_ptr(SEQUSED_K, fx.Int32)

        if const_expr(NUM_AUX_TENSORS > 0):
            aux_raw_tensors = (AUX0, AUX1, AUX2, AUX3)
            aux_strides_ptr = as_global_ptr(AUX_STRIDES, fx.Int64)
            aux_views = []
            for ai in range_constexpr(NUM_AUX_TENSORS):
                a_ptr = as_global_ptr(aux_raw_tensors[ai], AUX_TENSOR_TYPES[ai])
                a_ndim = AUX_TENSOR_NDIMS[ai]
                a_strides = tuple(
                    fx.Int64(fx.ptr_load(aux_strides_ptr + fx.Int64(ai * 4 + di)))
                    for di in range_constexpr(a_ndim)
                )
                aux_views.append(
                    AuxTensorView(a_ptr, a_strides, AUX_TENSOR_TYPES[ai], a_ndim)
                )
        else:
            aux_views = None

        if const_expr(NUM_AUX_SCALARS > 0):
            aux_si_ptr = as_global_ptr(AUX_SCALARS_I32, fx.Int32)
            aux_sf_ptr = as_global_ptr(AUX_SCALARS_F32, fx.Float32)
            aux_scalar_vals = []
            for si in range_constexpr(NUM_AUX_SCALARS):
                stag = aux_scalar_specs[si]
                if const_expr(stag == "f32"):
                    aux_scalar_vals.append(
                        fx.Float32(fx.ptr_load(aux_sf_ptr + fx.Int64(si)))
                    )
                elif const_expr(stag == "bool"):
                    aux_scalar_vals.append(
                        fx.Int32(fx.ptr_load(aux_si_ptr + fx.Int64(si))) != fx.Int32(0)
                    )
                else:
                    aux_scalar_vals.append(
                        fx.Int32(fx.ptr_load(aux_si_ptr + fx.Int64(si)))
                    )
            aux_scalar_vals = tuple(aux_scalar_vals)
        else:
            aux_scalar_vals = None

        wmma_atom = fx.make_mma_atom(
            fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, elem_dtype, fx.Float32)
        )

        def wmma_acc(a_v8, b_v8, c_v8):
            a_frag = fx.make_rmem_tensor(8, elem_dtype)
            b_frag = fx.make_rmem_tensor(8, elem_dtype)
            c_frag = fx.make_rmem_tensor(8, fx.Float32)
            a_frag.store(Vec(a_v8))
            b_frag.store(Vec(b_v8))
            c_frag.store(Vec(c_v8))
            fx.gemm(wmma_atom, c_frag, a_frag, b_frag, c_frag)
            return Vec(c_frag.load())

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_half = lds.arena.ptr
        lds_i32_ptr = fx.inttoptr(
            fx.PointerType.get(
                fx.Int32.ir_type,
                address_space=fx.AddressSpace.Shared,
                alignment=4,
            ),
            fx.Int32(ptrtoint(lds_half)),
        )

        def lds_load(offset, width=8):
            return fx.make_view(
                lds_half + fx.Int32(offset), fx.make_layout(width, 1)
            ).load()

        def lds_store(offset, value):
            fx.make_view(
                lds_half + fx.Int32(offset), fx.make_layout(value.numel, 1)
            ).store(value)

        def _load_global_v8(elem_ptr, base_idx):
            return Vec(
                fx.make_view(
                    fx.add_offset(elem_ptr, fx.Int64(base_idx)),
                    fx.make_layout(8, 1),
                ).load()
            )

        def _store_global_v8_half(elem_ptr, base_idx, val):
            fx.make_view(
                fx.add_offset(elem_ptr, fx.Int64(base_idx)),
                fx.make_layout(8, 1),
            ).store(Vec(val))

        # ---- Thread / workgroup coordinates ----
        block_id = fx.Int64(gpu.block_idx.x)
        tid = fx.Int64(gpu.thread_idx.x)
        wave_id = tid // fx.Int64(WARP_SIZE)
        lane = tid % fx.Int64(WARP_SIZE)
        lane16 = lane % fx.Int64(16)
        klane = lane // fx.Int64(16)
        tid_i32 = fx.Int32(tid)
        lane16_i32 = fx.Int32(lane16)
        klane_i32 = fx.Int32(klane)
        wave_q_offset = wave_id * fx.Int64(WMMA_M)

        num_heads_q_i64 = fx.Int64(num_heads_q)
        max_sq_i64 = fx.Int64(max_seq_len_q)
        max_skv_i64 = fx.Int64(max_seq_len_kv)
        num_q_tiles = (max_sq_i64 + fx.Int64(BLOCK_M - 1)) // fx.Int64(BLOCK_M)

        if const_expr(CAUSAL and not HAS_VARLEN_Q):
            # Launch heaviest q_tile=(num_q_tiles-1) across ALL (batch, head) first!
            bh_total_q = fx.Int64(batch_size) * num_heads_q_i64
            bh = block_id % bh_total_q
            q_tile_linear = block_id // bh_total_q
            q_head_idx = bh % num_heads_q_i64
            batch_idx = bh // num_heads_q_i64
            q_tile_idx = num_q_tiles - fx.Int64(1) - q_tile_linear
        else:
            q_tile_idx = block_id % num_q_tiles
            bh = block_id // num_q_tiles
            q_head_idx = bh % num_heads_q_i64
            batch_idx = bh // num_heads_q_i64
        kv_head_idx = q_head_idx // fx.Int64(GROUP_SIZE)
        q_start = q_tile_idx * fx.Int64(BLOCK_M)

        # ---- Varlen resolution ----
        if const_expr(HAS_CU_Q):
            q_seq_start = fx.Int64(fx.ptr_load(cu_q_ptr + batch_idx))
            q_seq_end = fx.Int64(fx.ptr_load(cu_q_ptr + (batch_idx + fx.Int64(1))))
            seq_phys_q_i64 = q_seq_end - q_seq_start
            if const_expr(HAS_SU_Q):
                seq_len_q_i64 = fx.Int64(fx.ptr_load(su_q_ptr + batch_idx))
            else:
                seq_len_q_i64 = seq_phys_q_i64
        else:
            q_seq_start = fx.Int64(0)
            seq_phys_q_i64 = max_sq_i64
            if const_expr(HAS_SU_Q):
                seq_len_q_i64 = fx.Int64(fx.ptr_load(su_q_ptr + batch_idx))
            else:
                seq_len_q_i64 = max_sq_i64

        if const_expr(HAS_CU_K):
            k_seq_start = fx.Int64(fx.ptr_load(cu_k_ptr + batch_idx))
            if const_expr(HAS_SU_K):
                seq_len_kv_i64 = fx.Int64(fx.ptr_load(su_k_ptr + batch_idx))
            else:
                k_seq_end = fx.Int64(fx.ptr_load(cu_k_ptr + (batch_idx + fx.Int64(1))))
                seq_len_kv_i64 = k_seq_end - k_seq_start
        else:
            k_seq_start = fx.Int64(0)
            if const_expr(HAS_SU_K):
                seq_len_kv_i64 = fx.Int64(fx.ptr_load(su_k_ptr + batch_idx))
            else:
                seq_len_kv_i64 = max_skv_i64

        q_tile_active = q_start < seq_phys_q_i64

        def _run_workgroup_body():
            c_zero_f = fx.Float32(0.0)
            c_one_f = fx.Float32(1.0)
            c_neg_large = fx.Float32(-1.0e30)
            c_empty_thresh = fx.Float32(-1.0e29)
            c_log2e = fx.Float32(LOG2E)
            c_zero_v8f32 = Vec.filled(8, 0.0, fx.Float32)
            c_zero_v8half = Vec.filled(8, 0.0, elem_dtype)

            seq_len_q_i32 = fx.Int32(seq_len_q_i64)
            seq_len_kv_i32 = fx.Int32(seq_len_kv_i64)
            batch_idx_i32 = fx.Int32(batch_idx)
            q_head_i32 = fx.Int32(q_head_idx)

            q_row = q_start + wave_q_offset + lane16
            q_row_i32 = fx.Int32(q_row)
            q_in_bounds = q_row < seq_len_q_i64
            q_in_phys = q_row < seq_phys_q_i64
            q_row_safe = q_in_bounds.select(q_row, fx.Int64(0))

            # ---- Load Q, dO, LSE, D for this wave's 16 Q rows ----
            if const_expr(HAS_CU_Q):
                q_row_base = (q_seq_start + q_row_safe) * stride_qs + q_head_idx * stride_qh
                do_row_base = (q_seq_start + q_row_safe) * stride_dos + q_head_idx * stride_doh
                lse_off = q_head_idx * stride_lse_h + (q_seq_start + q_row_safe) * stride_lse_s
                d_off = q_head_idx * fx.Int64(total_q_tokens) + (q_seq_start + q_row_safe)
            else:
                q_row_base = batch_idx * stride_qb + q_row_safe * stride_qs + q_head_idx * stride_qh
                do_row_base = batch_idx * stride_dob + q_row_safe * stride_dos + q_head_idx * stride_doh
                lse_off = batch_idx * stride_lse_b + q_head_idx * stride_lse_h + q_row_safe * stride_lse_s
                d_off = (batch_idx * num_heads_q_i64 + q_head_idx) * fx.Int64(total_q_tokens) + q_row_safe

            raw_lse = q_in_bounds.select(fx.Float32(fx.ptr_load(lse_ptr + lse_off)), c_neg_large)
            lse_bits = raw_lse.bitcast(fx.Int32)
            lse_nonfinite = (lse_bits & fx.Int32(0x7F800000)) == fx.Int32(0x7F800000)
            lse_row = lse_nonfinite.select(c_neg_large, raw_lse)
            lse_row_valid = q_in_bounds & (~lse_nonfinite) & (lse_row > c_empty_thresh)
            neg_lse_row_log2 = lse_row_valid.select(
                c_zero_f - lse_row * c_log2e, c_neg_large
            )
            d_row = q_in_bounds.select(fx.Float32(fx.ptr_load(d_ptr + d_off)), c_zero_f)

            q_lds_lane_base = (
                fx.Int32(LDS_Q_BASE)
                + (fx.Int32(wave_q_offset) + lane16_i32) * fx.Int32(Q_STRIDE)
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            do_lds_lane_base = (
                fx.Int32(LDS_DO_BASE)
                + (fx.Int32(wave_q_offset) + lane16_i32) * fx.Int32(DO_STRIDE)
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )

            q_packs = []
            for ks in range_constexpr(K_STEPS_QK):
                q_col = fx.Int64(ks * WMMA_K) + klane * fx.Int64(WMMA_LANE_K)
                if const_expr(CHECK_HDIM_QK_OOB and (ks + 1) * WMMA_K > HEAD_DIM_QK):
                    col_ok = q_col < fx.Int64(HEAD_DIM_QK)
                    col_safe = col_ok.select(q_col, fx.Int64(0))
                    raw = _load_global_v8(q_elem_ptr, q_row_base + col_safe)
                    val = (q_in_bounds & col_ok).select(raw, c_zero_v8half)
                else:
                    raw = _load_global_v8(q_elem_ptr, q_row_base + q_col)
                    val = q_in_bounds.select(raw, c_zero_v8half)
                if const_expr(QDO_IN_LDS):
                    lds_store(q_lds_lane_base + fx.Int32(ks * WMMA_K), val)
                else:
                    q_packs.append(val)

            do_packs = []
            for ks in range_constexpr(K_STEPS_V):
                d_col = fx.Int64(ks * WMMA_K) + klane * fx.Int64(WMMA_LANE_K)
                if const_expr(CHECK_HDIM_V_OOB and (ks + 1) * WMMA_K > HEAD_DIM_V):
                    col_ok = d_col < fx.Int64(HEAD_DIM_V)
                    col_safe = col_ok.select(d_col, fx.Int64(0))
                    raw = _load_global_v8(do_elem_ptr, do_row_base + col_safe)
                    val = (q_in_bounds & col_ok).select(raw, c_zero_v8half)
                else:
                    raw = _load_global_v8(do_elem_ptr, do_row_base + d_col)
                    val = q_in_bounds.select(raw, c_zero_v8half)
                if const_expr(QDO_IN_LDS):
                    lds_store(do_lds_lane_base + fx.Int32(ks * WMMA_K), val)
                else:
                    do_packs.append(val)

            if const_expr(QDO_IN_LDS):
                gpu.barrier()

            def _get_q(ks_val):
                if const_expr(QDO_IN_LDS):
                    return Vec(lds_load(q_lds_lane_base + fx.Int32(ks_val * WMMA_K), 8))
                return q_packs[ks_val]

            def _get_do(ks_val):
                if const_expr(QDO_IN_LDS):
                    return Vec(lds_load(do_lds_lane_base + fx.Int32(ks_val * WMMA_K), 8))
                return do_packs[ks_val]

            # ---- Per-(batch, kv_head) V# descriptors for K and V ----
            has_kv = seq_len_kv_i64 > fx.Int64(0)
            if const_expr(HAS_CU_K):
                k_bh_off_raw = k_seq_start * stride_ks + kv_head_idx * stride_kh
                v_bh_off_raw = k_seq_start * stride_vs + kv_head_idx * stride_vh
            else:
                k_bh_off_raw = batch_idx * stride_kb + kv_head_idx * stride_kh
                v_bh_off_raw = batch_idx * stride_vb + kv_head_idx * stride_vh
            k_bh_off = has_kv.select(k_bh_off_raw, fx.Int64(0))
            v_bh_off = has_kv.select(v_bh_off_raw, fx.Int64(0))
            k_max_elems = has_kv.select(
                (seq_len_kv_i64 - fx.Int64(1)) * stride_ks + fx.Int64(HEAD_DIM_QK),
                fx.Int64(0),
            )
            v_max_elems = has_kv.select(
                (seq_len_kv_i64 - fx.Int64(1)) * stride_vs + fx.Int64(HEAD_DIM_V),
                fx.Int64(0),
            )
            k_buf_ptr = bounds_checked_buf_ptr(
                fx.add_offset(k_elem_ptr, k_bh_off), k_max_elems * fx.Int64(2)
            )
            v_buf_ptr = bounds_checked_buf_ptr(
                fx.add_offset(v_elem_ptr, v_bh_off), v_max_elems * fx.Int64(2)
            )

            # ---- KV loop bounds (causal / window skipping) ----
            causal_offset_i64 = seq_len_kv_i64 - seq_len_q_i64
            causal_offset_i32 = fx.Int32(causal_offset_i64)
            q_diag_i32 = q_row_i32 + causal_offset_i32
            q_tile_nonempty = q_start < seq_len_q_i64

            if const_expr(HAS_WINDOW_LEFT):
                raw_kv_min = q_start + causal_offset_i64 - fx.Int64(window_left)
                clamped_kv_min = (raw_kv_min > fx.Int64(0)).select(
                    raw_kv_min, fx.Int64(0)
                )
                kv_tile_min = (clamped_kv_min // fx.Int64(BLOCK_N)) * fx.Int64(BLOCK_N)
                col_min_i32 = q_diag_i32 - window_left
            else:
                kv_tile_min = fx.Int64(0)

            if const_expr(HAS_WINDOW_RIGHT):
                raw_kv_max = (
                    (q_start + fx.Int64(BLOCK_M - 1))
                    + causal_offset_i64
                    + fx.Int64(window_right)
                    + fx.Int64(1)
                )
                pos_kv_max = (raw_kv_max > fx.Int64(0)).select(raw_kv_max, fx.Int64(0))
                kv_tile_max_raw = (pos_kv_max < seq_len_kv_i64).select(
                    pos_kv_max, seq_len_kv_i64
                )
                col_max_i32 = q_diag_i32 + window_right
            else:
                kv_tile_max_raw = seq_len_kv_i64

            kv_tile_max = q_tile_nonempty.select(kv_tile_max_raw, fx.Int64(0))
            kv_tile_min_clamped = (kv_tile_min < kv_tile_max).select(
                kv_tile_min, kv_tile_max
            )

            if const_expr(HAS_SOFTCAP and HAS_SCORE_MOD):
                pre_tanh_scale = (c_one_f / softcap_val) * fx.Float32(2.0 * LOG2E)
            elif const_expr(HAS_SOFTCAP):
                pre_tanh_scale = (sm_scale / softcap_val) * fx.Float32(2.0 * LOG2E)
            sm_scale_log2 = sm_scale * c_log2e

            seqlen_info = SeqlenInfoQK(
                seqlen_q=seq_len_q_i32,
                seqlen_k=seq_len_kv_i32,
                offset_q=fx.Int32(q_seq_start),
                offset_k=fx.Int32(k_seq_start),
            )
            max_q_idx_clamp = (seq_len_q_i32 > fx.Int32(0)).select(
                seq_len_q_i32 - fx.Int32(1), fx.Int32(0)
            )
            max_k_idx_clamp = (seq_len_kv_i32 > fx.Int32(0)).select(
                seq_len_kv_i32 - fx.Int32(1), fx.Int32(0)
            )
            q_mod_idx_clamped = (q_row_i32 < max_q_idx_clamp).select(
                q_row_i32, max_q_idx_clamp
            )

            k_lds_lane_base = (
                fx.Int32(LDS_K_BASE)
                + lane16_i32 * fx.Int32(K_STRIDE)
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            v_lds_lane_base = (
                fx.Int32(LDS_V_BASE)
                + lane16_i32 * fx.Int32(V_STRIDE)
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            kt_lds_lane_base = (
                fx.Int32(LDS_KT_BASE)
                + lane16_i32 * fx.Int32(KT_STRIDE)
                + ((lane16_i32 >> fx.Int32(3)) << fx.Int32(3))
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            KT_CHUNK_STEP = WMMA_N * KT_STRIDE + (WMMA_N // 8) * 8

            c_shuf_1 = fx.Int32(1)
            c_w32 = fx.Int32(WARP_SIZE)
            c_mask_lo = fx.Int32(0xFFFF)
            c_mask_hi = fx.Int32(0xFFFF0000)
            c_shift16 = fx.Int32(16)
            is_odd_i64 = tid & fx.Int64(1)
            is_odd_lane = (fx.Int32(lane) & c_shuf_1) != fx.Int32(0)
            d_half_off = is_odd_lane.select(fx.Int32(4), fx.Int32(0))

            def _store_k_pair(vec, lc_i32, do_normal: bool, do_transposed: bool):
                pair_idx_i32 = lc_i32 >> fx.Int32(1)
                row_pair = pair_idx_i32 // fx.Int32(TPR_QK)
                load_lane = pair_idx_i32 % fx.Int32(TPR_QK)
                load_col = load_lane * fx.Int32(VEC_WIDTH)
                lds_r = row_pair * fx.Int32(2) + fx.Int32(is_odd_i64)
                if const_expr(do_normal):
                    n_off = fx.Int32(LDS_K_BASE) + lds_r * fx.Int32(K_STRIDE) + load_col
                    if const_expr(K_NEEDS_GUARD):
                        if lc_i32 < fx.Int32(NUM_K_CHUNKS):
                            lds_store(n_off, vec)
                    else:
                        lds_store(n_off, vec)
                if const_expr(do_transposed):
                    v_i32 = Vec(vec).bitcast(fx.Int32)
                    dw0, dw1, dw2, dw3 = v_i32[0], v_i32[1], v_i32[2], v_i32[3]
                    send0 = is_odd_lane.select(dw0, dw2)
                    send1 = is_odd_lane.select(dw1, dw3)
                    recv0 = fx.Int32(send0).shuffle_xor(c_shuf_1, c_w32)
                    recv1 = fx.Int32(send1).shuffle_xor(c_shuf_1, c_w32)
                    ev0 = is_odd_lane.select(recv0, dw0)
                    od0 = is_odd_lane.select(dw2, recv0)
                    ev1 = is_odd_lane.select(recv1, dw1)
                    od1 = is_odd_lane.select(dw3, recv1)
                    w0 = (ev0 & c_mask_lo) | (od0 << c_shift16)
                    w1 = ev0.shrui(c_shift16) | (od0 & c_mask_hi)
                    w2 = (ev1 & c_mask_lo) | (od1 << c_shift16)
                    w3 = ev1.shrui(c_shift16) | (od1 & c_mask_hi)
                    d_base = load_col + d_half_off
                    stagger = (load_col >> fx.Int32(3)) * fx.Int32(4)
                    row0_off = (
                        fx.Int32(LDS_KT_BASE // 2)
                        + d_base * fx.Int32(KT_STRIDE_I32)
                        + stagger
                        + row_pair
                    )
                    if const_expr(K_NEEDS_GUARD):
                        if lc_i32 < fx.Int32(NUM_K_CHUNKS):
                            fx.ptr_store(w0, lds_i32_ptr + row0_off)
                            fx.ptr_store(
                                w1, lds_i32_ptr + (row0_off + fx.Int32(KT_STRIDE_I32))
                            )
                            fx.ptr_store(
                                w2,
                                lds_i32_ptr + (row0_off + fx.Int32(2 * KT_STRIDE_I32)),
                            )
                            fx.ptr_store(
                                w3,
                                lds_i32_ptr + (row0_off + fx.Int32(3 * KT_STRIDE_I32)),
                            )
                    else:
                        fx.ptr_store(w0, lds_i32_ptr + row0_off)
                        fx.ptr_store(
                            w1, lds_i32_ptr + (row0_off + fx.Int32(KT_STRIDE_I32))
                        )
                        fx.ptr_store(
                            w2, lds_i32_ptr + (row0_off + fx.Int32(2 * KT_STRIDE_I32))
                        )
                        fx.ptr_store(
                            w3, lds_i32_ptr + (row0_off + fx.Int32(3 * KT_STRIDE_I32))
                        )

            def coop_stream_k(kv_tile_start, do_normal: bool, do_transposed: bool):
                kvts = fx.Int64(kv_tile_start)
                for b_iv in range(fx.Int64(0), fx.Int64(NUM_BATCHES_K), fx.Int64(1)):
                    lc = tid + fx.Int64(b_iv) * fx.Int64(BLOCK_SIZE)
                    pair_idx = lc >> fx.Int64(1)
                    r_pair = pair_idx // fx.Int64(TPR_QK)
                    l_lane = pair_idx % fx.Int64(TPR_QK)
                    lds_r = r_pair * fx.Int64(2) + is_odd_i64
                    lds_c = l_lane * fx.Int64(VEC_WIDTH)
                    g_r = kvts + lds_r
                    ok = g_r < seq_len_kv_i64
                    if const_expr(K_NEEDS_GUARD):
                        ok = ok & (lc < fx.Int64(NUM_K_CHUNKS))
                    if const_expr(CHECK_HDIM_QK_OOB):
                        ok = ok & (lds_c < fx.Int64(HEAD_DIM_QK))
                    off = ok.select(g_r * stride_ks + lds_c, k_max_elems)
                    vec = _load_global_v8(k_buf_ptr, off)
                    _store_k_pair(vec, fx.Int32(lc), do_normal, do_transposed)

            def coop_stream_v(kv_tile_start):
                kvts = fx.Int64(kv_tile_start)
                for b_iv in range(fx.Int64(0), fx.Int64(NUM_BATCHES_V), fx.Int64(1)):
                    lc = tid + fx.Int64(b_iv) * fx.Int64(BLOCK_SIZE)
                    lds_r = lc // fx.Int64(TPR_V)
                    lds_c = (lc % fx.Int64(TPR_V)) * fx.Int64(VEC_WIDTH)
                    g_r = kvts + lds_r
                    ok = g_r < seq_len_kv_i64
                    if const_expr(V_NEEDS_GUARD):
                        ok = ok & (lc < fx.Int64(NUM_V_CHUNKS))
                    if const_expr(CHECK_HDIM_V_OOB):
                        ok = ok & (lds_c < fx.Int64(HEAD_DIM_V))
                    off = ok.select(g_r * stride_vs + lds_c, v_max_elems)
                    vec = _load_global_v8(v_buf_ptr, off)
                    lds_idx = (
                        fx.Int32(LDS_V_BASE)
                        + fx.Int32(lds_r) * fx.Int32(V_STRIDE)
                        + fx.Int32(lds_c)
                    )
                    if const_expr(V_NEEDS_GUARD):
                        if lc < fx.Int64(NUM_V_CHUNKS):
                            lds_store(lds_idx, vec)
                    else:
                        lds_store(lds_idx, vec)

            def coop_load_k_pair(kv_tile_start):
                kvts = fx.Int64(kv_tile_start)
                vecs = []
                for bi in range_constexpr(NUM_BATCHES_K):
                    lc = tid + fx.Int64(bi * BLOCK_SIZE)
                    pair_idx = lc >> fx.Int64(1)
                    r_pair = pair_idx // fx.Int64(TPR_QK)
                    l_lane = pair_idx % fx.Int64(TPR_QK)
                    lds_r = r_pair * fx.Int64(2) + is_odd_i64
                    lds_c = l_lane * fx.Int64(VEC_WIDTH)
                    g_r = kvts + lds_r
                    ok = g_r < seq_len_kv_i64
                    if const_expr(K_NEEDS_GUARD):
                        ok = ok & (lc < fx.Int64(NUM_K_CHUNKS))
                    if const_expr(CHECK_HDIM_QK_OOB):
                        ok = ok & (lds_c < fx.Int64(HEAD_DIM_QK))
                    off = ok.select(g_r * stride_ks + lds_c, k_max_elems)
                    vecs.append(_load_global_v8(k_buf_ptr, off))
                return vecs

            def coop_load_v_flat(kv_tile_start):
                kvts = fx.Int64(kv_tile_start)
                vecs = []
                for bi in range_constexpr(NUM_BATCHES_V):
                    lc = tid + fx.Int64(bi * BLOCK_SIZE)
                    lds_r = lc // fx.Int64(TPR_V)
                    lds_c = (lc % fx.Int64(TPR_V)) * fx.Int64(VEC_WIDTH)
                    g_r = kvts + lds_r
                    ok = g_r < seq_len_kv_i64
                    if const_expr(V_NEEDS_GUARD):
                        ok = ok & (lc < fx.Int64(NUM_V_CHUNKS))
                    if const_expr(CHECK_HDIM_V_OOB):
                        ok = ok & (lds_c < fx.Int64(HEAD_DIM_V))
                    off = ok.select(g_r * stride_vs + lds_c, v_max_elems)
                    vecs.append(_load_global_v8(v_buf_ptr, off))
                return vecs

            def _store_kv_to_lds(k_vecs_in, v_vecs_in):
                for bi in range_constexpr(NUM_BATCHES_K):
                    _store_k_pair(
                        k_vecs_in[bi],
                        tid_i32 + fx.Int32(bi * BLOCK_SIZE),
                        do_normal=True,
                        do_transposed=True,
                    )
                for bi in range_constexpr(NUM_BATCHES_V):
                    lc_i32 = tid_i32 + fx.Int32(bi * BLOCK_SIZE)
                    lds_r = lc_i32 // fx.Int32(TPR_V)
                    lds_c = (lc_i32 % fx.Int32(TPR_V)) * fx.Int32(VEC_WIDTH)
                    lds_idx = (
                        fx.Int32(LDS_V_BASE) + lds_r * fx.Int32(V_STRIDE) + lds_c
                    )
                    if const_expr(V_NEEDS_GUARD):
                        if lc_i32 < fx.Int32(NUM_V_CHUNKS):
                            lds_store(lds_idx, v_vecs_in[bi])
                    else:
                        lds_store(lds_idx, v_vecs_in[bi])

            # ---- Main KV-tile loop ----
            dq_init = [c_zero_v8f32 for _ in range_constexpr(D_QK_CHUNKS)]
            dq_res = dq_init
            for kv_block_start, st in range(
                kv_tile_min_clamped, kv_tile_max, fx.Int64(BLOCK_N), init=dq_init
            ):
                dq_accs = [st[dc] for dc in range_constexpr(D_QK_CHUNKS)]

                if const_expr(QDO_IN_LDS):
                    # Shared KV arena: K -> GEMM1 -> V -> GEMM3 -> K_T -> GEMM5
                    coop_stream_k(kv_block_start, do_normal=True, do_transposed=False)
                    gpu.barrier()
                else:
                    # Non-overlapping K + V + K_T arenas: 1 barrier before all 3 GEMMs!
                    k_vecs = coop_load_k_pair(kv_block_start)
                    v_vecs = coop_load_v_flat(kv_block_start)
                    _store_kv_to_lds(k_vecs, v_vecs)
                    gpu.barrier()

                kv_start_i32 = fx.Int32(kv_block_start)
                wave_q_start_i32 = fx.Int32(q_start + wave_q_offset)
                wave_q_last_i32 = wave_q_start_i32 + fx.Int32(WMMA_M - 1)
                wave_active = wave_q_start_i32 < seq_len_q_i32
                if const_expr(HAS_WINDOW_RIGHT):
                    wave_active = wave_active & (
                        kv_start_i32 <= (wave_q_last_i32 + causal_offset_i32 + window_right)
                    )
                if const_expr(HAS_WINDOW_LEFT):
                    wave_active = wave_active & (
                        (kv_start_i32 + fx.Int32(BLOCK_N - 1))
                        >= (wave_q_start_i32 + causal_offset_i32 - window_left)
                    )

                if const_expr(not QDO_IN_LDS):
                    if wave_active:
                        # GEMM 1: S = Q @ K^T (software-pipelined K LDS loads)
                        s_accs = [c_zero_v8f32 for _ in range_constexpr(N_SUB_TILES)]
                        cur_k = [
                            Vec(
                                lds_load(
                                    k_lds_lane_base + fx.Int32(ns * WMMA_M * K_STRIDE),
                                    8,
                                )
                            )
                            for ns in range_constexpr(N_SUB_TILES)
                        ]
                        for ks in range_constexpr(K_STEPS_QK):
                            has_next_k = const_expr(ks + 1 < K_STEPS_QK)
                            if const_expr(has_next_k):
                                next_k = [
                                    Vec(
                                        lds_load(
                                            k_lds_lane_base
                                            + fx.Int32(
                                                ns * WMMA_M * K_STRIDE
                                                + (ks + 1) * WMMA_K
                                            ),
                                            8,
                                        )
                                    )
                                    for ns in range_constexpr(N_SUB_TILES)
                                ]
                            q_pack = _get_q(ks)
                            for ns in range_constexpr(N_SUB_TILES):
                                s_accs[ns] = wmma_acc(cur_k[ns], q_pack, s_accs[ns])
                            rocdl.sched_barrier(0)
                            if const_expr(has_next_k):
                                cur_k = next_k

                        # Recompute P in registers
                        klane_off_i32 = klane_i32 * fx.Int32(8)
                        q_idx_arg = (
                            q_mod_idx_clamped
                            if const_expr(NUM_AUX_TENSORS > 0)
                            else q_row_i32
                        )
                        use_fast_interior = const_expr(
                            (not HAS_SCORE_MOD)
                            and (not HAS_SCORE_MOD_BWD)
                            and (not HAS_MASK_MOD)
                            and (not HAS_SOFTCAP)
                        )
                        if const_expr(use_fast_interior):
                            tile_interior = (
                                (wave_q_last_i32 < seq_len_q_i32)
                                & (kv_start_i32 + fx.Int32(BLOCK_N) <= seq_len_kv_i32)
                            )
                            if const_expr(HAS_WINDOW_RIGHT):
                                tile_interior = tile_interior & (
                                    (kv_start_i32 + fx.Int32(BLOCK_N - 1))
                                    <= (
                                        wave_q_start_i32
                                        + causal_offset_i32
                                        + window_right
                                    )
                                )
                            if const_expr(HAS_WINDOW_LEFT):
                                tile_interior = tile_interior & (
                                    kv_start_i32
                                    >= (
                                        wave_q_last_i32
                                        + causal_offset_i32
                                        - window_left
                                    )
                                )

                        p_vals = [c_zero_f for _ in range_constexpr(N_SUB_TILES * 8)]
                        valid_flags = []
                        th_vals = []
                        s_pre_vals = []
                        if const_expr(use_fast_interior):
                            if tile_interior:
                                p_vals_in = []
                                for ns in range_constexpr(N_SUB_TILES):
                                    for r in range_constexpr(8):
                                        s_raw = Vec(s_accs[ns])[r]
                                        p_vals_in.append(
                                            fx.exp2(
                                                fx.math.fma(
                                                    s_raw,
                                                    sm_scale_log2,
                                                    neg_lse_row_log2,
                                                ),
                                                fastmath="fast",
                                            )
                                        )
                                p_vals = p_vals_in
                            else:
                                p_vals_bd = []
                                for ns in range_constexpr(N_SUB_TILES):
                                    for r in range_constexpr(8):
                                        col_i32 = (
                                            kv_start_i32
                                            + fx.Int32(ns * 16 + r)
                                            + klane_off_i32
                                        )
                                        s_raw = Vec(s_accs[ns])[r]
                                        oob = (q_row_i32 >= seq_len_q_i32) | (
                                            col_i32 >= seq_len_kv_i32
                                        )
                                        if const_expr(HAS_WINDOW_RIGHT):
                                            oob = oob | (col_i32 > col_max_i32)
                                        if const_expr(HAS_WINDOW_LEFT):
                                            oob = oob | (col_i32 < col_min_i32)
                                        raw_arg = fx.math.fma(
                                            s_raw,
                                            sm_scale_log2,
                                            neg_lse_row_log2,
                                        )
                                        p_vals_bd.append(
                                            oob.select(
                                                c_zero_f,
                                                fx.exp2(raw_arg, fastmath="fast"),
                                            )
                                        )
                                p_vals = p_vals_bd
                        else:
                            p_vals_g = []
                            for ns in range_constexpr(N_SUB_TILES):
                                for r in range_constexpr(8):
                                    col_i32 = (
                                        kv_start_i32
                                        + fx.Int32(ns * 16 + r)
                                        + klane_off_i32
                                    )
                                    s_raw = Vec(s_accs[ns])[r]
                                    kv_idx_arg = (
                                        (col_i32 < max_k_idx_clamp).select(
                                            col_i32, max_k_idx_clamp
                                        )
                                        if const_expr(NUM_AUX_TENSORS > 0)
                                        else col_i32
                                    )
                                    s_pre = s_raw * sm_scale
                                    if const_expr(HAS_SCORE_MOD_BWD):
                                        s_pre_vals.append(s_pre)
                                    if const_expr(HAS_SCORE_MOD):
                                        s_mod = fx.Float32(
                                            invoke_score_mod(
                                                score_mod,
                                                s_pre,
                                                batch_idx_i32,
                                                q_head_i32,
                                                q_idx_arg,
                                                kv_idx_arg,
                                                seqlen_info,
                                                aux_views,
                                                aux_scalar_vals,
                                            )
                                        )
                                        sm_masked = s_mod < c_empty_thresh
                                        s_mod_clean = sm_masked.select(c_zero_f, s_mod)
                                    else:
                                        sm_masked = False
                                        s_mod_clean = s_raw
                                    if const_expr(HAS_SOFTCAP):
                                        x_sc = s_mod_clean * pre_tanh_scale
                                        abs_x = fx.absf(x_sc)
                                        t = fx.exp2(c_zero_f - abs_x, fastmath="fast")
                                        abs_th = (c_one_f - t) / (c_one_f + t)
                                        th = (x_sc >= c_zero_f).select(
                                            abs_th, c_zero_f - abs_th
                                        )
                                        s_eff = th * softcap_val
                                        th_vals.append(th)
                                    elif const_expr(HAS_SCORE_MOD):
                                        s_eff = s_mod_clean
                                    oob = (q_row_i32 >= seq_len_q_i32) | (
                                        col_i32 >= seq_len_kv_i32
                                    )
                                    if const_expr(HAS_WINDOW_RIGHT):
                                        oob = oob | (col_i32 > col_max_i32)
                                    if const_expr(HAS_WINDOW_LEFT):
                                        oob = oob | (col_i32 < col_min_i32)
                                    if const_expr(HAS_MASK_MOD):
                                        keep = fx.Boolean(
                                            invoke_mask_mod(
                                                mask_mod,
                                                batch_idx_i32,
                                                q_head_i32,
                                                q_idx_arg,
                                                kv_idx_arg,
                                                seqlen_info,
                                                aux_views,
                                                aux_scalar_vals,
                                            )
                                        )
                                        oob = oob | (~keep)
                                    if const_expr(HAS_SCORE_MOD):
                                        oob = oob | sm_masked
                                    valid = (~oob) & lse_row_valid
                                    if const_expr(HAS_SOFTCAP or HAS_SCORE_MOD):
                                        raw_arg = (s_eff - lse_row) * c_log2e
                                    else:
                                        raw_arg = fx.math.fma(
                                            s_raw,
                                            sm_scale_log2,
                                            neg_lse_row_log2,
                                        )
                                    safe_arg = valid.select(raw_arg, c_neg_large)
                                    p_v = valid.select(
                                        fx.exp2(safe_arg, fastmath="fast"), c_zero_f
                                    )
                                    p_vals_g.append(p_v)
                                    valid_flags.append(valid)
                            p_vals = p_vals_g

                        # GEMM 3: dP = dO @ V^T (software-pipelined V LDS loads)
                        dp_accs = [c_zero_v8f32 for _ in range_constexpr(N_SUB_TILES)]
                        cur_v = [
                            Vec(
                                lds_load(
                                    v_lds_lane_base + fx.Int32(ns * WMMA_M * V_STRIDE),
                                    8,
                                )
                            )
                            for ns in range_constexpr(N_SUB_TILES)
                        ]
                        for ks in range_constexpr(K_STEPS_V):
                            has_next_k = const_expr(ks + 1 < K_STEPS_V)
                            if const_expr(has_next_k):
                                next_v = [
                                    Vec(
                                        lds_load(
                                            v_lds_lane_base
                                            + fx.Int32(
                                                ns * WMMA_M * V_STRIDE
                                                + (ks + 1) * WMMA_K
                                            ),
                                            8,
                                        )
                                    )
                                    for ns in range_constexpr(N_SUB_TILES)
                                ]
                            do_pack = _get_do(ks)
                            for ns in range_constexpr(N_SUB_TILES):
                                dp_accs[ns] = wmma_acc(cur_v[ns], do_pack, dp_accs[ns])
                            rocdl.sched_barrier(0)
                            if const_expr(has_next_k):
                                cur_v = next_v

                        # Compute dS = P * (dP - D) and pack to half
                        ds_packs = []
                        for ns in range_constexpr(N_SUB_TILES):
                            ds_slice = []
                            for r in range_constexpr(8):
                                idx = ns * 8 + r
                                dp_v = Vec(dp_accs[ns])[r]
                                ds_v = p_vals[idx] * (dp_v - d_row)
                                if const_expr(HAS_SOFTCAP):
                                    th_v = th_vals[idx]
                                    ds_v = ds_v * (c_one_f - th_v * th_v)
                                if const_expr(HAS_SCORE_MOD_BWD):
                                    col_i32 = (
                                        kv_start_i32
                                        + fx.Int32(ns * 16 + r)
                                        + klane_off_i32
                                    )
                                    kv_idx_arg = (
                                        (col_i32 < max_k_idx_clamp).select(
                                            col_i32, max_k_idx_clamp
                                        )
                                        if const_expr(NUM_AUX_TENSORS > 0)
                                        else col_i32
                                    )
                                    ds_mod = fx.Float32(
                                        invoke_score_mod_bwd(
                                            score_mod_bwd,
                                            ds_v,
                                            s_pre_vals[idx],
                                            batch_idx_i32,
                                            q_head_i32,
                                            q_idx_arg,
                                            kv_idx_arg,
                                            seqlen_info,
                                            aux_views,
                                            aux_scalar_vals,
                                        )
                                    )
                                    ds_v = valid_flags[idx].select(ds_mod, c_zero_f)
                                ds_slice.append(ds_v)
                            ds_packs.append(_pack_half_v8(ds_slice))

                        # GEMM 5: dQ += dS @ K (2-deep prefetched K_T LDS loads)
                        dq_tmp = list(dq_accs)
                        for ns in range_constexpr(N_SUB_TILES):
                            ds_cur = ds_packs[ns]
                            kt_buf = [
                                Vec(
                                    lds_load(
                                        kt_lds_lane_base
                                        + fx.Int32(
                                            dc * KT_CHUNK_STEP + ns * WMMA_K
                                        ),
                                        8,
                                    )
                                )
                                for dc in range_constexpr(min(2, D_QK_CHUNKS))
                            ]
                            for dc in range_constexpr(D_QK_CHUNKS):
                                dq_tmp[dc] = wmma_acc(
                                    kt_buf[dc % 2], ds_cur, dq_tmp[dc]
                                )
                                if const_expr(dc + 2 < D_QK_CHUNKS):
                                    kt_buf[dc % 2] = Vec(
                                        lds_load(
                                            kt_lds_lane_base
                                            + fx.Int32(
                                                (dc + 2) * KT_CHUNK_STEP
                                                + ns * WMMA_K
                                            ),
                                            8,
                                        )
                                    )
                                if const_expr((dc % 2) == 1 or dc + 1 == D_QK_CHUNKS):
                                    rocdl.sched_barrier(0)
                        dq_accs = dq_tmp

                    gpu.barrier()
                else:
                    # QDO_IN_LDS path (large head dims D > 128)
                    s_accs = [c_zero_v8f32 for _ in range_constexpr(N_SUB_TILES)]
                    for ks in range_constexpr(K_STEPS_QK):
                        q_pack = _get_q(ks)
                        for ns in range_constexpr(N_SUB_TILES):
                            k_pack = Vec(
                                lds_load(
                                    k_lds_lane_base
                                    + fx.Int32(ns * WMMA_M * K_STRIDE + ks * WMMA_K),
                                    8,
                                )
                            )
                            s_accs[ns] = wmma_acc(k_pack, q_pack, s_accs[ns])
                        rocdl.sched_barrier(0)

                    klane_off_i32 = klane_i32 * fx.Int32(8)
                    q_idx_arg = (
                        q_mod_idx_clamped
                        if const_expr(NUM_AUX_TENSORS > 0)
                        else q_row_i32
                    )
                    p_vals = []
                    valid_flags = []
                    th_vals = []
                    s_pre_vals = []
                    for ns in range_constexpr(N_SUB_TILES):
                        for r in range_constexpr(8):
                            col_i32 = (
                                kv_start_i32 + fx.Int32(ns * 16 + r) + klane_off_i32
                            )
                            kv_idx_arg = (
                                (col_i32 < max_k_idx_clamp).select(
                                    col_i32, max_k_idx_clamp
                                )
                                if const_expr(NUM_AUX_TENSORS > 0)
                                else col_i32
                            )
                            s_raw = Vec(s_accs[ns])[r]
                            s_pre = s_raw * sm_scale
                            if const_expr(HAS_SCORE_MOD_BWD):
                                s_pre_vals.append(s_pre)
                            if const_expr(HAS_SCORE_MOD):
                                s_mod = fx.Float32(
                                    invoke_score_mod(
                                        score_mod,
                                        s_pre,
                                        batch_idx_i32,
                                        q_head_i32,
                                        q_idx_arg,
                                        kv_idx_arg,
                                        seqlen_info,
                                        aux_views,
                                        aux_scalar_vals,
                                    )
                                )
                                sm_masked = s_mod < c_empty_thresh
                                s_mod_clean = sm_masked.select(c_zero_f, s_mod)
                            else:
                                sm_masked = False
                                s_mod_clean = s_raw
                            if const_expr(HAS_SOFTCAP):
                                x_sc = s_mod_clean * pre_tanh_scale
                                abs_x = fx.absf(x_sc)
                                t = fx.exp2(c_zero_f - abs_x, fastmath="fast")
                                abs_th = (c_one_f - t) / (c_one_f + t)
                                th = (x_sc >= c_zero_f).select(abs_th, c_zero_f - abs_th)
                                s_eff = th * softcap_val
                                th_vals.append(th)
                            elif const_expr(HAS_SCORE_MOD):
                                s_eff = s_mod_clean
                            oob = (q_row_i32 >= seq_len_q_i32) | (
                                col_i32 >= seq_len_kv_i32
                            )
                            if const_expr(HAS_WINDOW_RIGHT):
                                oob = oob | (col_i32 > col_max_i32)
                            if const_expr(HAS_WINDOW_LEFT):
                                oob = oob | (col_i32 < col_min_i32)
                            if const_expr(HAS_MASK_MOD):
                                keep = fx.Boolean(
                                    invoke_mask_mod(
                                        mask_mod,
                                        batch_idx_i32,
                                        q_head_i32,
                                        q_idx_arg,
                                        kv_idx_arg,
                                        seqlen_info,
                                        aux_views,
                                        aux_scalar_vals,
                                    )
                                )
                                oob = oob | (~keep)
                            if const_expr(HAS_SCORE_MOD):
                                oob = oob | sm_masked
                            valid = (~oob) & lse_row_valid
                            if const_expr(HAS_SOFTCAP or HAS_SCORE_MOD):
                                raw_arg = (s_eff - lse_row) * c_log2e
                            else:
                                raw_arg = fx.math.fma(
                                    s_raw, sm_scale_log2, c_zero_f - lse_row * c_log2e
                                )
                            safe_arg = valid.select(raw_arg, c_neg_large)
                            p_v = valid.select(
                                fx.exp2(safe_arg, fastmath="fast"), c_zero_f
                            )
                            p_vals.append(p_v)
                            valid_flags.append(valid)

                    gpu.barrier()
                    coop_stream_v(kv_block_start)
                    gpu.barrier()

                    dp_accs = [c_zero_v8f32 for _ in range_constexpr(N_SUB_TILES)]
                    for ks in range_constexpr(K_STEPS_V):
                        do_pack = _get_do(ks)
                        for ns in range_constexpr(N_SUB_TILES):
                            v_pack = Vec(
                                lds_load(
                                    v_lds_lane_base
                                    + fx.Int32(ns * WMMA_M * V_STRIDE + ks * WMMA_K),
                                    8,
                                )
                            )
                            dp_accs[ns] = wmma_acc(v_pack, do_pack, dp_accs[ns])
                        rocdl.sched_barrier(0)

                    ds_packs = []
                    for ns in range_constexpr(N_SUB_TILES):
                        ds_slice = []
                        for r in range_constexpr(8):
                            idx = ns * 8 + r
                            dp_v = Vec(dp_accs[ns])[r]
                            ds_v = p_vals[idx] * (dp_v - d_row)
                            if const_expr(HAS_SOFTCAP):
                                th_v = th_vals[idx]
                                ds_v = ds_v * (c_one_f - th_v * th_v)
                            if const_expr(HAS_SCORE_MOD_BWD):
                                col_i32 = (
                                    kv_start_i32 + fx.Int32(ns * 16 + r) + klane_off_i32
                                )
                                kv_idx_arg = (
                                    (col_i32 < max_k_idx_clamp).select(
                                        col_i32, max_k_idx_clamp
                                    )
                                    if const_expr(NUM_AUX_TENSORS > 0)
                                    else col_i32
                                )
                                ds_mod = fx.Float32(
                                    invoke_score_mod_bwd(
                                        score_mod_bwd,
                                        ds_v,
                                        s_pre_vals[idx],
                                        batch_idx_i32,
                                        q_head_i32,
                                        q_idx_arg,
                                        kv_idx_arg,
                                        seqlen_info,
                                        aux_views,
                                        aux_scalar_vals,
                                    )
                                )
                                ds_v = valid_flags[idx].select(ds_mod, c_zero_f)
                            ds_slice.append(ds_v)
                        ds_packs.append(_pack_half_v8(ds_slice))

                    gpu.barrier()
                    coop_stream_k(kv_block_start, do_normal=False, do_transposed=True)
                    gpu.barrier()

                    dq_tmp = list(dq_accs)
                    for ns in range_constexpr(N_SUB_TILES):
                        ds_cur = ds_packs[ns]
                        for dc in range_constexpr(D_QK_CHUNKS):
                            kt_pack = Vec(
                                lds_load(
                                    kt_lds_lane_base
                                    + fx.Int32(dc * KT_CHUNK_STEP + ns * WMMA_K),
                                    8,
                                )
                            )
                            dq_tmp[dc] = wmma_acc(kt_pack, ds_cur, dq_tmp[dc])
                        rocdl.sched_barrier(0)
                    dq_accs = dq_tmp
                    gpu.barrier()

                dq_res = yield dq_accs

            # ---- Epilogue: scale dQ by sm_scale and store (zero atomics!) ----
            scale_vec = Vec.from_elements([sm_scale], fx.Float32).broadcast_to(8)
            if q_in_phys:
                if const_expr(HAS_CU_Q):
                    dq_row_base = (
                        (q_seq_start + q_row) * stride_dqs + q_head_idx * stride_dqh
                    )
                else:
                    dq_row_base = (
                        batch_idx * stride_dqb
                        + q_row * stride_dqs
                        + q_head_idx * stride_dqh
                    )
                for dc in range_constexpr(D_QK_CHUNKS):
                    d_col = fx.Int64(dc * WMMA_N) + klane * fx.Int64(8)
                    dq_scaled = Vec(dq_res[dc] * scale_vec).to(elem_dtype)
                    dq_out_v = q_in_bounds.select(dq_scaled, c_zero_v8half)
                    if const_expr(
                        CHECK_HDIM_QK_OOB and (dc + 1) * WMMA_N > HEAD_DIM_QK
                    ):
                        if klane == fx.Int64(0):
                            _store_global_v8_half(
                                dq_elem_ptr, dq_row_base + d_col, dq_out_v
                            )
                    else:
                        _store_global_v8_half(
                            dq_elem_ptr, dq_row_base + d_col, dq_out_v
                        )

        if const_expr(HAS_VARLEN_Q):
            if q_tile_active:
                _run_workgroup_body()
        else:
            _run_workgroup_body()

    @flyc.jit
    def launch_bwd_dq(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        DO: fx.Tensor,
        LSE: fx.Tensor,
        D_BUF: fx.Tensor,
        DQ: fx.Tensor,
        CU_SEQLENS_Q: fx.Tensor,
        CU_SEQLENS_K: fx.Tensor,
        SEQUSED_Q: fx.Tensor,
        SEQUSED_K: fx.Tensor,
        AUX0: fx.Tensor,
        AUX1: fx.Tensor,
        AUX2: fx.Tensor,
        AUX3: fx.Tensor,
        AUX_STRIDES: fx.Tensor,
        AUX_SCALARS_I32: fx.Tensor,
        AUX_SCALARS_F32: fx.Tensor,
        batch_size: fx.Int32,
        num_heads_q: fx.Int32,
        num_heads_kv: fx.Int32,
        max_seq_len_q: fx.Int32,
        max_seq_len_kv: fx.Int32,
        total_q_tokens: fx.Int32,
        stride_qb: fx.Int64,
        stride_qs: fx.Int64,
        stride_qh: fx.Int64,
        stride_kb: fx.Int64,
        stride_ks: fx.Int64,
        stride_kh: fx.Int64,
        stride_vb: fx.Int64,
        stride_vs: fx.Int64,
        stride_vh: fx.Int64,
        stride_dob: fx.Int64,
        stride_dos: fx.Int64,
        stride_doh: fx.Int64,
        stride_lse_b: fx.Int64,
        stride_lse_h: fx.Int64,
        stride_lse_s: fx.Int64,
        stride_dqb: fx.Int64,
        stride_dqs: fx.Int64,
        stride_dqh: fx.Int64,
        sm_scale: fx.Float32,
        softcap_val: fx.Float32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        num_q_tiles = (fx.Uint64(max_seq_len_q) + fx.Uint64(BLOCK_M - 1)) // fx.Uint64(
            BLOCK_M
        )
        grid_x = fx.Uint64(batch_size) * fx.Uint64(num_heads_q) * num_q_tiles
        bwd_dq_kernel._func.__name__ = kernel_tag
        kernel_attrs = {
            "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
            "rocdl.waves_per_eu": int(waves_per_eu),
        }
        launcher = bwd_dq_kernel(
            Q,
            K,
            V,
            DO,
            LSE,
            D_BUF,
            DQ,
            CU_SEQLENS_Q,
            CU_SEQLENS_K,
            SEQUSED_Q,
            SEQUSED_K,
            AUX0,
            AUX1,
            AUX2,
            AUX3,
            AUX_STRIDES,
            AUX_SCALARS_I32,
            AUX_SCALARS_F32,
            batch_size,
            num_heads_q,
            num_heads_kv,
            max_seq_len_q,
            max_seq_len_kv,
            total_q_tokens,
            stride_qb,
            stride_qs,
            stride_qh,
            stride_kb,
            stride_ks,
            stride_kh,
            stride_vb,
            stride_vs,
            stride_vh,
            stride_dob,
            stride_dos,
            stride_doh,
            stride_lse_b,
            stride_lse_h,
            stride_lse_s,
            stride_dqb,
            stride_dqs,
            stride_dqh,
            sm_scale,
            softcap_val,
            window_left,
            window_right,
            value_attrs=kernel_attrs,
        )
        launcher.launch(grid=(grid_x, 1, 1), block=(BLOCK_SIZE, 1, 1), stream=stream)

    launch_bwd_dq.compile_hints = {
        "fast_fp_math": fast_fp_math,
        "unsafe_fp_math": unsafe_fp_math,
        "llvm_options": {"enable-post-misched": False, "lsr-drop-solution": True},
    }

    def _launch(*args, **kwargs):
        stream = kwargs.pop("stream", fx.Stream(None))
        run_compiled(launch_bwd_dq, *args, stream)

    return _launch


# ==============================================================================
# Milestone 3B — Fused KV-Outer 5-GEMM Kernel (Atomic FP32 dQ, D <= 128)
# ==============================================================================


def get_bwd_fused_lds_bytes(
    head_dim_qk: int,
    head_dim_v: int,
    block_n: int,
    block_m: int,
) -> int:
    """Return static LDS allocation in bytes for the fused 5-GEMM backward kernel."""
    d_qk_pad = _pad_hdim(head_dim_qk)
    d_v_pad = _pad_hdim(head_dim_v)
    k_elems = block_n * (d_qk_pad + 8)
    v_elems = block_n * (d_v_pad + 8)
    kt_elems = d_qk_pad * (block_n + 8) + (d_qk_pad // 8) * 8
    q_elems = block_m * (d_qk_pad + 8)
    qt_elems = d_qk_pad * (block_m + 8) + (d_qk_pad // 8) * 8
    do_elems = block_m * (d_v_pad + 8)
    dot_elems = d_v_pad * (block_m + 8) + (d_v_pad // 8) * 8
    ds_elems = block_m * (block_n + 8)
    num_waves = block_n // 16
    ds_plus_dq_elems = ((ds_elems + 7) // 8) * 8 + num_waves * 256 * 2
    scratch = max(q_elems, qt_elems, do_elems, dot_elems, ds_plus_dq_elems)
    meta_start = ((k_elems + v_elems + kt_elems + scratch + 7) // 8) * 8
    return (meta_start + 2 * block_m * 2) * 2


def pick_bwd_fused_tiles(
    head_dim_qk: int,
    head_dim_v: int,
) -> Tuple[int, int, int]:
    """Return ``(block_n, block_m, waves_per_eu)`` for Milestone 3B fused 5-GEMM."""
    d_qk_pad = _pad_hdim(head_dim_qk)
    d_v_pad = _pad_hdim(head_dim_v)
    if d_qk_pad <= 64 and d_v_pad <= 64:
        return 64, 64, 1
    return 64, 32, 1


def build_bwd_fused_gfx1201_module(
    head_dim_qk: int,
    head_dim_v: int,
    group_size: int = 1,
    causal: bool = False,
    dtype_str: str = "bf16",
    has_window_left: bool = False,
    has_window_right: bool = False,
    has_softcap: bool = False,
    block_n: int = 64,
    block_m: int = 32,
    waves_per_eu: int = 1,
    has_cu_seqlens_q: bool = False,
    has_cu_seqlens_k: bool = False,
    has_seqused_q: bool = False,
    has_seqused_k: bool = False,
    score_mod: Optional[Callable] = None,
    score_mod_bwd: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensor_specs: Tuple[Tuple[str, int], ...] = (),
    aux_scalar_specs: Tuple[str, ...] = (),
    unsafe_fp_math: bool = True,
    fast_fp_math: bool = True,
):
    """Build FlyDSL fused KV-outer 5-GEMM backward kernel (atomic FP32 ``dQ_accum``)."""
    WARP_SIZE = 32
    WMMA_M = 16
    WMMA_N = 16
    WMMA_K = 16
    WMMA_LANE_K = 8

    HEAD_DIM_QK = int(head_dim_qk)
    HEAD_DIM_V = int(head_dim_v)
    assert 16 <= HEAD_DIM_QK <= 128 and HEAD_DIM_QK % 8 == 0
    assert 16 <= HEAD_DIM_V <= 128 and HEAD_DIM_V % 8 == 0
    HEAD_DIM_QK_PAD = _pad_hdim(HEAD_DIM_QK)
    HEAD_DIM_V_PAD = _pad_hdim(HEAD_DIM_V)
    CHECK_HDIM_QK_OOB = HEAD_DIM_QK != HEAD_DIM_QK_PAD
    CHECK_HDIM_V_OOB = HEAD_DIM_V != HEAD_DIM_V_PAD

    assert dtype_str in ("bf16", "f16")
    assert block_n % WMMA_M == 0 and block_m % WMMA_K == 0
    assert group_size >= 1

    BLOCK_N = int(block_n)
    BLOCK_M = int(block_m)
    GROUP_SIZE = int(group_size)
    CAUSAL = bool(causal)
    HAS_WINDOW_LEFT = bool(has_window_left)
    HAS_WINDOW_RIGHT = bool(has_window_right or causal)
    HAS_SOFTCAP = bool(has_softcap)
    HAS_CU_Q = bool(has_cu_seqlens_q)
    HAS_CU_K = bool(has_cu_seqlens_k)
    HAS_SU_Q = bool(has_seqused_q)
    HAS_SU_K = bool(has_seqused_k)
    HAS_VARLEN_K = HAS_CU_K or HAS_SU_K
    HAS_SCORE_MOD = score_mod is not None
    HAS_SCORE_MOD_BWD = score_mod_bwd is not None
    HAS_MASK_MOD = mask_mod is not None
    NUM_AUX_TENSORS = len(aux_tensor_specs)
    NUM_AUX_SCALARS = len(aux_scalar_specs)
    assert NUM_AUX_TENSORS <= _MAX_AUX_TENSORS
    assert NUM_AUX_SCALARS <= _MAX_AUX_SCALARS

    if HAS_SCORE_MOD or HAS_SCORE_MOD_BWD:
        fast_fp_math = False
        unsafe_fp_math = False

    NUM_WAVES = BLOCK_N // WMMA_M
    BLOCK_SIZE = NUM_WAVES * WARP_SIZE
    M_SUB_TILES = BLOCK_M // WMMA_K
    N_SUB_TILES = BLOCK_N // WMMA_K
    assert NUM_WAVES % M_SUB_TILES == 0, (
        f"Fused backward requires NUM_WAVES ({NUM_WAVES}) divisible by M_SUB_TILES ({M_SUB_TILES})"
    )
    WAVES_PER_M_SUB = NUM_WAVES // M_SUB_TILES

    K_STEPS_QK = HEAD_DIM_QK_PAD // WMMA_K
    K_STEPS_V = HEAD_DIM_V_PAD // WMMA_K
    D_QK_CHUNKS = HEAD_DIM_QK_PAD // WMMA_N
    D_V_CHUNKS = HEAD_DIM_V_PAD // WMMA_N
    DQ_DC_ITERS = (D_QK_CHUNKS + WAVES_PER_M_SUB - 1) // WAVES_PER_M_SUB
    DQ_DC_NEEDS_GUARD = (DQ_DC_ITERS * WAVES_PER_M_SUB) != D_QK_CHUNKS

    VEC_WIDTH = 8
    TPR_QK = HEAD_DIM_QK_PAD // VEC_WIDTH
    TPR_V = HEAD_DIM_V_PAD // VEC_WIDTH

    NUM_K_CHUNKS = BLOCK_N * TPR_QK
    NUM_BATCHES_K = (NUM_K_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    K_NEEDS_GUARD = NUM_BATCHES_K * BLOCK_SIZE != NUM_K_CHUNKS

    NUM_V_CHUNKS = BLOCK_N * TPR_V
    NUM_BATCHES_V = (NUM_V_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    V_NEEDS_GUARD = NUM_BATCHES_V * BLOCK_SIZE != NUM_V_CHUNKS

    NUM_Q_CHUNKS = BLOCK_M * TPR_QK
    NUM_BATCHES_Q = (NUM_Q_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    Q_NEEDS_GUARD = NUM_BATCHES_Q * BLOCK_SIZE != NUM_Q_CHUNKS

    NUM_DO_CHUNKS = BLOCK_M * TPR_V
    NUM_BATCHES_DO = (NUM_DO_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    DO_NEEDS_GUARD = NUM_BATCHES_DO * BLOCK_SIZE != NUM_DO_CHUNKS

    K_STRIDE = HEAD_DIM_QK_PAD + 8
    V_STRIDE = HEAD_DIM_V_PAD + 8
    KT_STRIDE = BLOCK_N + 8
    KT_STRIDE_I32 = KT_STRIDE // 2
    Q_STRIDE = HEAD_DIM_QK_PAD + 8
    DO_STRIDE = HEAD_DIM_V_PAD + 8
    QT_STRIDE = BLOCK_M + 8
    QT_STRIDE_I32 = QT_STRIDE // 2
    DOT_STRIDE = BLOCK_M + 8
    DOT_STRIDE_I32 = DOT_STRIDE // 2
    DS_STRIDE = BLOCK_N + 8
    DS_STRIDE_I32 = DS_STRIDE // 2

    LDS_K_BASE = 0
    LDS_K_SIZE = BLOCK_N * K_STRIDE
    LDS_V_BASE = LDS_K_BASE + LDS_K_SIZE
    LDS_V_SIZE = BLOCK_N * V_STRIDE
    LDS_KT_BASE = LDS_V_BASE + LDS_V_SIZE
    LDS_KT_SIZE = HEAD_DIM_QK_PAD * KT_STRIDE + (HEAD_DIM_QK_PAD // 8) * 8

    # Time-shared scratch slot: Q -> dO_T -> dO -> Q_T -> (dS + per-wave FP32 dQ coalescing tile).
    LDS_SCRATCH_BASE = LDS_KT_BASE + LDS_KT_SIZE
    LDS_Q_SIZE = BLOCK_M * Q_STRIDE
    LDS_QT_SIZE = HEAD_DIM_QK_PAD * QT_STRIDE + (HEAD_DIM_QK_PAD // 8) * 8
    LDS_DO_SIZE = BLOCK_M * DO_STRIDE
    LDS_DOT_SIZE = HEAD_DIM_V_PAD * DOT_STRIDE + (HEAD_DIM_V_PAD // 8) * 8
    LDS_DS_SIZE = BLOCK_M * DS_STRIDE
    # 16x16 FP32 coalescing tile per wave (= 256 floats = 512 halfs/wave) right after dS.
    LDS_DQ_STAGE_OFF = ((LDS_DS_SIZE + 7) // 8) * 8
    LDS_DQ_STAGE_BASE_F32 = (LDS_SCRATCH_BASE + LDS_DQ_STAGE_OFF) // 2
    LDS_DS_PLUS_DQ_SIZE = LDS_DQ_STAGE_OFF + NUM_WAVES * 256 * 2
    LDS_SCRATCH_SIZE = max(
        LDS_Q_SIZE, LDS_QT_SIZE, LDS_DO_SIZE, LDS_DOT_SIZE, LDS_DS_PLUS_DQ_SIZE
    )

    META_START = ((LDS_SCRATCH_BASE + LDS_SCRATCH_SIZE + 7) // 8) * 8
    LDS_LSE_BASE_F32 = META_START // 2
    LDS_D_BASE_F32 = LDS_LSE_BASE_F32 + BLOCK_M
    LDS_TOTAL_ELEMS = META_START + 2 * BLOCK_M * 2

    lds_bytes = LDS_TOTAL_ELEMS * 2
    assert lds_bytes <= GFX1201_LDS_CAPACITY_BYTES, (
        f"Fused bwd LDS {lds_bytes}B exceeds gfx1201 64KB limit "
        f"(D_qk={HEAD_DIM_QK}, D_v={HEAD_DIM_V}, BN={BLOCK_N}, BM={BLOCK_M})"
    )

    elem_numeric_cls = fx.BFloat16 if dtype_str == "bf16" else fx.Float16
    AUX_TENSOR_TYPES = tuple(_TAG_TO_FLY[tag] for tag, _ in aux_tensor_specs)
    AUX_TENSOR_NDIMS = tuple(ndim for _, ndim in aux_tensor_specs)

    @fx.struct
    class SharedStorage:
        arena: fx.Array[elem_numeric_cls, LDS_TOTAL_ELEMS, 16]

    mod_tag = ""
    if HAS_SCORE_MOD:
        mod_tag += f"_sm{id(score_mod) & 0xFFFF:x}"
    if HAS_SCORE_MOD_BWD:
        mod_tag += f"_smb{id(score_mod_bwd) & 0xFFFF:x}"
    if HAS_MASK_MOD:
        mod_tag += f"_mm{id(mask_mod) & 0xFFFF:x}"
    kernel_tag = (
        f"fa4_bwd_fused_gfx1201_{dtype_str}_dqk{HEAD_DIM_QK}_dv{HEAD_DIM_V}"
        f"_g{GROUP_SIZE}_bn{BLOCK_N}_bm{BLOCK_M}_wpe{waves_per_eu}"
        f"_c{int(CAUSAL)}_wl{int(HAS_WINDOW_LEFT)}_wr{int(HAS_WINDOW_RIGHT)}"
        f"_sc{int(HAS_SOFTCAP)}_vl{int(HAS_CU_Q)}{int(HAS_CU_K)}{int(HAS_SU_Q)}{int(HAS_SU_K)}{mod_tag}"
    )

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def bwd_fused_kernel(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        DO: fx.Tensor,
        LSE: fx.Tensor,
        D_BUF: fx.Tensor,
        DK: fx.Tensor,
        DV: fx.Tensor,
        DQ_ACCUM: fx.Tensor,
        CU_SEQLENS_Q: fx.Tensor,
        CU_SEQLENS_K: fx.Tensor,
        SEQUSED_Q: fx.Tensor,
        SEQUSED_K: fx.Tensor,
        AUX0: fx.Tensor,
        AUX1: fx.Tensor,
        AUX2: fx.Tensor,
        AUX3: fx.Tensor,
        AUX_STRIDES: fx.Tensor,
        AUX_SCALARS_I32: fx.Tensor,
        AUX_SCALARS_F32: fx.Tensor,
        batch_size: fx.Int32,
        num_heads_q: fx.Int32,
        num_heads_kv: fx.Int32,
        max_seq_len_q: fx.Int32,
        max_seq_len_kv: fx.Int32,
        total_q_tokens: fx.Int32,
        stride_qb: fx.Int64,
        stride_qs: fx.Int64,
        stride_qh: fx.Int64,
        stride_kb: fx.Int64,
        stride_ks: fx.Int64,
        stride_kh: fx.Int64,
        stride_vb: fx.Int64,
        stride_vs: fx.Int64,
        stride_vh: fx.Int64,
        stride_dob: fx.Int64,
        stride_dos: fx.Int64,
        stride_doh: fx.Int64,
        stride_lse_b: fx.Int64,
        stride_lse_h: fx.Int64,
        stride_lse_s: fx.Int64,
        stride_dkb: fx.Int64,
        stride_dks: fx.Int64,
        stride_dkh: fx.Int64,
        stride_dvb: fx.Int64,
        stride_dvs: fx.Int64,
        stride_dvh: fx.Int64,
        stride_dqab: fx.Int64,
        stride_dqas: fx.Int64,
        stride_dqah: fx.Int64,
        sm_scale: fx.Float32,
        softcap_val: fx.Float32,
        window_left: fx.Int32,
        window_right: fx.Int32,
    ):
        elem_dtype = elem_numeric_cls
        _pack_half_v8 = _pack_half_v8_fn(dtype_str, elem_dtype)

        q_elem_ptr = as_global_ptr(Q, elem_dtype)
        k_elem_ptr = as_global_ptr(K, elem_dtype)
        v_elem_ptr = as_global_ptr(V, elem_dtype)
        do_elem_ptr = as_global_ptr(DO, elem_dtype)
        lse_ptr = as_global_ptr(LSE, fx.Float32)
        d_ptr = as_global_ptr(D_BUF, fx.Float32)
        dk_elem_ptr = as_global_ptr(DK, elem_dtype)
        dv_elem_ptr = as_global_ptr(DV, elem_dtype)
        dqa_ptr = as_global_ptr(DQ_ACCUM, fx.Float32)
        cu_q_ptr = as_global_ptr(CU_SEQLENS_Q, fx.Int32)
        cu_k_ptr = as_global_ptr(CU_SEQLENS_K, fx.Int32)
        su_q_ptr = as_global_ptr(SEQUSED_Q, fx.Int32)
        su_k_ptr = as_global_ptr(SEQUSED_K, fx.Int32)

        if const_expr(NUM_AUX_TENSORS > 0):
            aux_raw_tensors = (AUX0, AUX1, AUX2, AUX3)
            aux_strides_ptr = as_global_ptr(AUX_STRIDES, fx.Int64)
            aux_views = []
            for ai in range_constexpr(NUM_AUX_TENSORS):
                a_ptr = as_global_ptr(aux_raw_tensors[ai], AUX_TENSOR_TYPES[ai])
                a_ndim = AUX_TENSOR_NDIMS[ai]
                a_strides = tuple(
                    fx.Int64(fx.ptr_load(aux_strides_ptr + fx.Int64(ai * 4 + di)))
                    for di in range_constexpr(a_ndim)
                )
                aux_views.append(
                    AuxTensorView(a_ptr, a_strides, AUX_TENSOR_TYPES[ai], a_ndim)
                )
        else:
            aux_views = None

        if const_expr(NUM_AUX_SCALARS > 0):
            aux_si_ptr = as_global_ptr(AUX_SCALARS_I32, fx.Int32)
            aux_sf_ptr = as_global_ptr(AUX_SCALARS_F32, fx.Float32)
            aux_scalar_vals = []
            for si in range_constexpr(NUM_AUX_SCALARS):
                stag = aux_scalar_specs[si]
                if const_expr(stag == "f32"):
                    aux_scalar_vals.append(
                        fx.Float32(fx.ptr_load(aux_sf_ptr + fx.Int64(si)))
                    )
                elif const_expr(stag == "bool"):
                    aux_scalar_vals.append(
                        fx.Int32(fx.ptr_load(aux_si_ptr + fx.Int64(si))) != fx.Int32(0)
                    )
                else:
                    aux_scalar_vals.append(
                        fx.Int32(fx.ptr_load(aux_si_ptr + fx.Int64(si)))
                    )
            aux_scalar_vals = tuple(aux_scalar_vals)
        else:
            aux_scalar_vals = None

        wmma_atom = fx.make_mma_atom(
            fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, elem_dtype, fx.Float32)
        )

        def wmma_acc(a_v8, b_v8, c_v8):
            a_frag = fx.make_rmem_tensor(8, elem_dtype)
            b_frag = fx.make_rmem_tensor(8, elem_dtype)
            c_frag = fx.make_rmem_tensor(8, fx.Float32)
            a_frag.store(Vec(a_v8))
            b_frag.store(Vec(b_v8))
            c_frag.store(Vec(c_v8))
            fx.gemm(wmma_atom, c_frag, a_frag, b_frag, c_frag)
            return Vec(c_frag.load())

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_half = lds.arena.ptr
        lds_i32_ptr = fx.inttoptr(
            fx.PointerType.get(
                fx.Int32.ir_type,
                address_space=fx.AddressSpace.Shared,
                alignment=4,
            ),
            fx.Int32(ptrtoint(lds_half)),
        )
        lds_f32_ptr = fx.inttoptr(
            fx.PointerType.get(
                fx.Float32.ir_type,
                address_space=fx.AddressSpace.Shared,
                alignment=4,
            ),
            fx.Int32(ptrtoint(lds_half)),
        )

        def lds_load(offset, width=8):
            return fx.make_view(
                lds_half + fx.Int32(offset), fx.make_layout(width, 1)
            ).load()

        def lds_store(offset, value):
            fx.make_view(
                lds_half + fx.Int32(offset), fx.make_layout(value.numel, 1)
            ).store(value)

        def _load_global_v8(elem_ptr, base_idx):
            return Vec(
                fx.make_view(
                    fx.add_offset(elem_ptr, fx.Int64(base_idx)),
                    fx.make_layout(8, 1),
                ).load()
            )

        def _store_global_v8_half(elem_ptr, base_idx, val):
            fx.make_view(
                fx.add_offset(elem_ptr, fx.Int64(base_idx)),
                fx.make_layout(8, 1),
            ).store(Vec(val))

        block_id = fx.Int64(gpu.block_idx.x)
        tid = fx.Int64(gpu.thread_idx.x)
        wave_id = tid // fx.Int64(WARP_SIZE)
        lane = tid % fx.Int64(WARP_SIZE)
        lane16 = lane % fx.Int64(16)
        klane = lane // fx.Int64(16)
        tid_i32 = fx.Int32(tid)
        wave_id_i32 = fx.Int32(wave_id)
        lane16_i32 = fx.Int32(lane16)
        klane_i32 = fx.Int32(klane)
        wave_kv_offset = wave_id * fx.Int64(WMMA_M)

        batch_i64 = fx.Int64(batch_size)
        num_heads_q_i64 = fx.Int64(num_heads_q)
        num_heads_kv_i64 = fx.Int64(num_heads_kv)
        max_sq_i64 = fx.Int64(max_seq_len_q)
        max_skv_i64 = fx.Int64(max_seq_len_kv)

        num_kv_tiles = (max_skv_i64 + fx.Int64(BLOCK_N - 1)) // fx.Int64(BLOCK_N)
        if const_expr(CAUSAL and not HAS_VARLEN_K):
            bh_total = batch_i64 * num_heads_kv_i64
            bh = block_id % bh_total
            kv_tile_idx = block_id // bh_total
            kv_head_idx = bh % num_heads_kv_i64
            batch_idx = bh // num_heads_kv_i64
        else:
            kv_tile_idx = block_id % num_kv_tiles
            bh = block_id // num_kv_tiles
            kv_head_idx = bh % num_heads_kv_i64
            batch_idx = bh // num_heads_kv_i64

        kv_start = kv_tile_idx * fx.Int64(BLOCK_N)

        if const_expr(HAS_CU_Q):
            q_seq_start = fx.Int64(fx.ptr_load(cu_q_ptr + batch_idx))
            if const_expr(HAS_SU_Q):
                seq_len_q_i64 = fx.Int64(fx.ptr_load(su_q_ptr + batch_idx))
            else:
                q_seq_end = fx.Int64(fx.ptr_load(cu_q_ptr + (batch_idx + fx.Int64(1))))
                seq_len_q_i64 = q_seq_end - q_seq_start
        else:
            q_seq_start = fx.Int64(0)
            if const_expr(HAS_SU_Q):
                seq_len_q_i64 = fx.Int64(fx.ptr_load(su_q_ptr + batch_idx))
            else:
                seq_len_q_i64 = max_sq_i64

        if const_expr(HAS_CU_K):
            k_seq_start = fx.Int64(fx.ptr_load(cu_k_ptr + batch_idx))
            k_seq_end = fx.Int64(fx.ptr_load(cu_k_ptr + (batch_idx + fx.Int64(1))))
            seq_phys_kv_i64 = k_seq_end - k_seq_start
            if const_expr(HAS_SU_K):
                seq_len_kv_i64 = fx.Int64(fx.ptr_load(su_k_ptr + batch_idx))
            else:
                seq_len_kv_i64 = seq_phys_kv_i64
        else:
            k_seq_start = fx.Int64(0)
            seq_phys_kv_i64 = max_skv_i64
            if const_expr(HAS_SU_K):
                seq_len_kv_i64 = fx.Int64(fx.ptr_load(su_k_ptr + batch_idx))
            else:
                seq_len_kv_i64 = max_skv_i64

        kv_tile_active = kv_start < seq_phys_kv_i64

        def _run_workgroup_body():
            c_zero_f = fx.Float32(0.0)
            c_one_f = fx.Float32(1.0)
            c_neg_large = fx.Float32(-1.0e30)
            c_empty_thresh = fx.Float32(-1.0e29)
            c_log2e = fx.Float32(LOG2E)
            c_zero_v8f32 = Vec.filled(8, 0.0, fx.Float32)
            c_zero_v8half = Vec.filled(8, 0.0, elem_dtype)

            seq_len_q_i32 = fx.Int32(seq_len_q_i64)
            seq_len_kv_i32 = fx.Int32(seq_len_kv_i64)
            batch_idx_i32 = fx.Int32(batch_idx)

            kv_row = kv_start + wave_kv_offset + lane16
            kv_row_i32 = fx.Int32(kv_row)
            kv_in_bounds = kv_row < seq_len_kv_i64
            kv_in_phys = kv_row < seq_phys_kv_i64

            c_shuf_1 = fx.Int32(1)
            c_w32 = fx.Int32(WARP_SIZE)
            c_mask_lo = fx.Int32(0xFFFF)
            c_mask_hi = fx.Int32(0xFFFF0000)
            c_shift16 = fx.Int32(16)
            is_odd_i64 = tid & fx.Int64(1)
            is_odd_lane = (fx.Int32(lane) & c_shuf_1) != fx.Int32(0)
            d_half_off = is_odd_lane.select(fx.Int32(4), fx.Int32(0))

            def _store_pair(
                vec,
                lc_i32,
                tpr,
                normal_base,
                normal_stride,
                t_base_i32,
                t_stride_i32,
                needs_guard,
                num_chunks,
                do_normal: bool,
                do_transposed: bool,
            ):
                pair_idx_i32 = lc_i32 >> fx.Int32(1)
                row_pair = pair_idx_i32 // fx.Int32(tpr)
                load_lane = pair_idx_i32 % fx.Int32(tpr)
                load_col = load_lane * fx.Int32(VEC_WIDTH)
                lds_r = row_pair * fx.Int32(2) + fx.Int32(is_odd_i64)

                if const_expr(do_normal):
                    n_off = (
                        fx.Int32(normal_base)
                        + lds_r * fx.Int32(normal_stride)
                        + load_col
                    )
                    if const_expr(needs_guard):
                        if lc_i32 < fx.Int32(num_chunks):
                            lds_store(n_off, vec)
                    else:
                        lds_store(n_off, vec)

                if const_expr(do_transposed):
                    v_i32 = Vec(vec).bitcast(fx.Int32)
                    dw0, dw1, dw2, dw3 = v_i32[0], v_i32[1], v_i32[2], v_i32[3]
                    send0 = is_odd_lane.select(dw0, dw2)
                    send1 = is_odd_lane.select(dw1, dw3)
                    recv0 = fx.Int32(send0).shuffle_xor(c_shuf_1, c_w32)
                    recv1 = fx.Int32(send1).shuffle_xor(c_shuf_1, c_w32)
                    ev0 = is_odd_lane.select(recv0, dw0)
                    od0 = is_odd_lane.select(dw2, recv0)
                    ev1 = is_odd_lane.select(recv1, dw1)
                    od1 = is_odd_lane.select(dw3, recv1)
                    w0 = (ev0 & c_mask_lo) | (od0 << c_shift16)
                    w1 = ev0.shrui(c_shift16) | (od0 & c_mask_hi)
                    w2 = (ev1 & c_mask_lo) | (od1 << c_shift16)
                    w3 = ev1.shrui(c_shift16) | (od1 & c_mask_hi)
                    d_base = load_col + d_half_off
                    stagger = (load_col >> fx.Int32(3)) * fx.Int32(4)
                    row0_off = (
                        fx.Int32(t_base_i32)
                        + d_base * fx.Int32(t_stride_i32)
                        + stagger
                        + row_pair
                    )
                    if const_expr(needs_guard):
                        if lc_i32 < fx.Int32(num_chunks):
                            fx.ptr_store(w0, lds_i32_ptr + row0_off)
                            fx.ptr_store(
                                w1, lds_i32_ptr + (row0_off + fx.Int32(t_stride_i32))
                            )
                            fx.ptr_store(
                                w2,
                                lds_i32_ptr + (row0_off + fx.Int32(2 * t_stride_i32)),
                            )
                            fx.ptr_store(
                                w3,
                                lds_i32_ptr + (row0_off + fx.Int32(3 * t_stride_i32)),
                            )
                    else:
                        fx.ptr_store(w0, lds_i32_ptr + row0_off)
                        fx.ptr_store(
                            w1, lds_i32_ptr + (row0_off + fx.Int32(t_stride_i32))
                        )
                        fx.ptr_store(
                            w2, lds_i32_ptr + (row0_off + fx.Int32(2 * t_stride_i32))
                        )
                        fx.ptr_store(
                            w3, lds_i32_ptr + (row0_off + fx.Int32(3 * t_stride_i32))
                        )

            # ---- Stage K, K_T, and V ONCE into LDS (zero second HBM read of K!) ----
            has_kv = seq_len_kv_i64 > fx.Int64(0)
            if const_expr(HAS_CU_K):
                k_bh_off_raw = k_seq_start * stride_ks + kv_head_idx * stride_kh
                v_bh_off_raw = k_seq_start * stride_vs + kv_head_idx * stride_vh
            else:
                k_bh_off_raw = batch_idx * stride_kb + kv_head_idx * stride_kh
                v_bh_off_raw = batch_idx * stride_vb + kv_head_idx * stride_vh
            k_bh_off = has_kv.select(k_bh_off_raw, fx.Int64(0))
            v_bh_off = has_kv.select(v_bh_off_raw, fx.Int64(0))
            k_max_elems = has_kv.select(
                (seq_len_kv_i64 - fx.Int64(1)) * stride_ks + fx.Int64(HEAD_DIM_QK),
                fx.Int64(0),
            )
            v_max_elems = has_kv.select(
                (seq_len_kv_i64 - fx.Int64(1)) * stride_vs + fx.Int64(HEAD_DIM_V),
                fx.Int64(0),
            )
            k_buf_ptr = bounds_checked_buf_ptr(
                fx.add_offset(k_elem_ptr, k_bh_off), k_max_elems * fx.Int64(2)
            )
            v_buf_ptr = bounds_checked_buf_ptr(
                fx.add_offset(v_elem_ptr, v_bh_off), v_max_elems * fx.Int64(2)
            )

            for b_iv in range(fx.Int64(0), fx.Int64(NUM_BATCHES_K), fx.Int64(1)):
                lc = tid + fx.Int64(b_iv) * fx.Int64(BLOCK_SIZE)
                pair_idx = lc >> fx.Int64(1)
                r_pair = pair_idx // fx.Int64(TPR_QK)
                l_lane = pair_idx % fx.Int64(TPR_QK)
                lds_r = r_pair * fx.Int64(2) + is_odd_i64
                lds_c = l_lane * fx.Int64(VEC_WIDTH)
                g_r = kv_start + lds_r
                ok = g_r < seq_len_kv_i64
                if const_expr(K_NEEDS_GUARD):
                    ok = ok & (lc < fx.Int64(NUM_K_CHUNKS))
                if const_expr(CHECK_HDIM_QK_OOB):
                    ok = ok & (lds_c < fx.Int64(HEAD_DIM_QK))
                off = ok.select(g_r * stride_ks + lds_c, k_max_elems)
                vec = _load_global_v8(k_buf_ptr, off)
                _store_pair(
                    vec,
                    fx.Int32(lc),
                    TPR_QK,
                    LDS_K_BASE,
                    K_STRIDE,
                    LDS_KT_BASE // 2,
                    KT_STRIDE_I32,
                    K_NEEDS_GUARD,
                    NUM_K_CHUNKS,
                    do_normal=True,
                    do_transposed=True,
                )

            for b_iv in range(fx.Int64(0), fx.Int64(NUM_BATCHES_V), fx.Int64(1)):
                lc = tid + fx.Int64(b_iv) * fx.Int64(BLOCK_SIZE)
                lds_r = lc // fx.Int64(TPR_V)
                lds_c = (lc % fx.Int64(TPR_V)) * fx.Int64(VEC_WIDTH)
                g_r = kv_start + lds_r
                ok = g_r < seq_len_kv_i64
                if const_expr(V_NEEDS_GUARD):
                    ok = ok & (lc < fx.Int64(NUM_V_CHUNKS))
                if const_expr(CHECK_HDIM_V_OOB):
                    ok = ok & (lds_c < fx.Int64(HEAD_DIM_V))
                off = ok.select(g_r * stride_vs + lds_c, v_max_elems)
                vec = _load_global_v8(v_buf_ptr, off)
                lds_idx = (
                    fx.Int32(LDS_V_BASE)
                    + fx.Int32(lds_r) * fx.Int32(V_STRIDE)
                    + fx.Int32(lds_c)
                )
                if const_expr(V_NEEDS_GUARD):
                    if lc < fx.Int64(NUM_V_CHUNKS):
                        lds_store(lds_idx, vec)
                else:
                    lds_store(lds_idx, vec)

            # ---- Active Q-tile range ----
            causal_offset_i64 = seq_len_kv_i64 - seq_len_q_i64
            causal_offset_i32 = fx.Int32(causal_offset_i64)
            kv_end_excl = kv_start + fx.Int64(BLOCK_N)
            kv_end_clamped = (kv_end_excl < seq_len_kv_i64).select(
                kv_end_excl, seq_len_kv_i64
            )
            kv_tile_nonempty = kv_start < seq_len_kv_i64

            if const_expr(HAS_WINDOW_RIGHT):
                raw_q_min = kv_start - causal_offset_i64 - fx.Int64(window_right)
                clamped_q_min = (raw_q_min > fx.Int64(0)).select(
                    raw_q_min, fx.Int64(0)
                )
                q_tile_min = (clamped_q_min // fx.Int64(BLOCK_M)) * fx.Int64(BLOCK_M)
            else:
                q_tile_min = fx.Int64(0)

            if const_expr(HAS_WINDOW_LEFT):
                raw_q_max = (
                    (kv_end_clamped - fx.Int64(1))
                    - causal_offset_i64
                    + fx.Int64(window_left)
                    + fx.Int64(1)
                )
                pos_q_max = (raw_q_max > fx.Int64(0)).select(raw_q_max, fx.Int64(0))
                q_tile_max_raw = (pos_q_max < seq_len_q_i64).select(
                    pos_q_max, seq_len_q_i64
                )
            else:
                q_tile_max_raw = seq_len_q_i64

            q_tile_max = kv_tile_nonempty.select(q_tile_max_raw, fx.Int64(0))
            q_tile_min_clamped = (q_tile_min < q_tile_max).select(
                q_tile_min, q_tile_max
            )

            if const_expr(HAS_SOFTCAP and HAS_SCORE_MOD):
                pre_tanh_scale = (c_one_f / softcap_val) * fx.Float32(2.0 * LOG2E)
            elif const_expr(HAS_SOFTCAP):
                pre_tanh_scale = (sm_scale / softcap_val) * fx.Float32(2.0 * LOG2E)
            sm_scale_log2 = sm_scale * c_log2e

            seqlen_info = SeqlenInfoQK(
                seqlen_q=seq_len_q_i32,
                seqlen_k=seq_len_kv_i32,
                offset_q=fx.Int32(q_seq_start),
                offset_k=fx.Int32(k_seq_start),
            )
            max_q_idx_clamp = (seq_len_q_i32 > fx.Int32(0)).select(
                seq_len_q_i32 - fx.Int32(1), fx.Int32(0)
            )
            max_k_idx_clamp = (seq_len_kv_i32 > fx.Int32(0)).select(
                seq_len_kv_i32 - fx.Int32(1), fx.Int32(0)
            )
            kv_mod_idx_clamped = (kv_row_i32 < max_k_idx_clamp).select(
                kv_row_i32, max_k_idx_clamp
            )

            k_wave_lane_base = (
                fx.Int32(LDS_K_BASE)
                + (fx.Int32(wave_kv_offset) + lane16_i32) * fx.Int32(K_STRIDE)
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            v_wave_lane_base = (
                fx.Int32(LDS_V_BASE)
                + (fx.Int32(wave_kv_offset) + lane16_i32) * fx.Int32(V_STRIDE)
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            kt_lds_lane_base = (
                fx.Int32(LDS_KT_BASE)
                + lane16_i32 * fx.Int32(KT_STRIDE)
                + ((lane16_i32 >> fx.Int32(3)) << fx.Int32(3))
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            q_lds_lane_base = (
                fx.Int32(LDS_SCRATCH_BASE)
                + lane16_i32 * fx.Int32(Q_STRIDE)
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            do_lds_lane_base = (
                fx.Int32(LDS_SCRATCH_BASE)
                + lane16_i32 * fx.Int32(DO_STRIDE)
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            qt_lds_lane_base = (
                fx.Int32(LDS_SCRATCH_BASE)
                + lane16_i32 * fx.Int32(QT_STRIDE)
                + ((lane16_i32 >> fx.Int32(3)) << fx.Int32(3))
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            dot_lds_lane_base = (
                fx.Int32(LDS_SCRATCH_BASE)
                + lane16_i32 * fx.Int32(DOT_STRIDE)
                + ((lane16_i32 >> fx.Int32(3)) << fx.Int32(3))
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            KT_CHUNK_STEP = WMMA_N * KT_STRIDE + (WMMA_N // 8) * 8
            QT_CHUNK_STEP = WMMA_N * QT_STRIDE + (WMMA_N // 8) * 8
            DOT_CHUNK_STEP = WMMA_N * DOT_STRIDE + (WMMA_N // 8) * 8

            # Wave assignment for GEMM 5 (dQ_tile = dS @ K)
            dq_w_m = wave_id // fx.Int64(WAVES_PER_M_SUB)
            dq_w_d = wave_id % fx.Int64(WAVES_PER_M_SUB)
            ds_wave_lane_base = (
                fx.Int32(LDS_SCRATCH_BASE)
                + (fx.Int32(dq_w_m) * fx.Int32(WMMA_M) + lane16_i32)
                * fx.Int32(DS_STRIDE)
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )

            gpu.barrier()

            init_accs = [c_zero_v8f32 for _ in range_constexpr(D_QK_CHUNKS + D_V_CHUNKS)]
            g_state = init_accs
            for g_iv, g_st in range(
                fx.Int64(0), fx.Int64(GROUP_SIZE), fx.Int64(1), init=g_state
            ):
                q_head_idx = kv_head_idx * fx.Int64(GROUP_SIZE) + fx.Int64(g_iv)
                q_head_i32 = fx.Int32(q_head_idx)

                has_q = seq_len_q_i64 > fx.Int64(0)
                if const_expr(HAS_CU_Q):
                    q_bh_off_raw = q_seq_start * stride_qs + q_head_idx * stride_qh
                    do_bh_off_raw = q_seq_start * stride_dos + q_head_idx * stride_doh
                else:
                    q_bh_off_raw = batch_idx * stride_qb + q_head_idx * stride_qh
                    do_bh_off_raw = batch_idx * stride_dob + q_head_idx * stride_doh
                q_bh_off = has_q.select(q_bh_off_raw, fx.Int64(0))
                do_bh_off = has_q.select(do_bh_off_raw, fx.Int64(0))
                q_max_elems = has_q.select(
                    (seq_len_q_i64 - fx.Int64(1)) * stride_qs + fx.Int64(HEAD_DIM_QK),
                    fx.Int64(0),
                )
                do_max_elems = has_q.select(
                    (seq_len_q_i64 - fx.Int64(1)) * stride_dos + fx.Int64(HEAD_DIM_V),
                    fx.Int64(0),
                )
                q_buf_ptr = bounds_checked_buf_ptr(
                    fx.add_offset(q_elem_ptr, q_bh_off), q_max_elems * fx.Int64(2)
                )
                do_buf_ptr = bounds_checked_buf_ptr(
                    fx.add_offset(do_elem_ptr, do_bh_off), do_max_elems * fx.Int64(2)
                )

                def coop_stream_q_lds(q_tile_start, do_normal: bool, do_transposed: bool):
                    qts = fx.Int64(q_tile_start)
                    for b_iv in range(
                        fx.Int32(0), fx.Int32(NUM_BATCHES_Q), fx.Int32(1)
                    ):
                        lc_i32 = tid_i32 + fx.Int32(b_iv) * fx.Int32(BLOCK_SIZE)
                        pair_idx = lc_i32 >> fx.Int32(1)
                        r_pair = pair_idx // fx.Int32(TPR_QK)
                        l_lane = pair_idx % fx.Int32(TPR_QK)
                        lds_r = r_pair * fx.Int32(2) + (tid_i32 & fx.Int32(1))
                        lds_c = l_lane * fx.Int32(VEC_WIDTH)
                        g_r = qts + fx.Int64(lds_r)
                        ok = g_r < seq_len_q_i64
                        if const_expr(Q_NEEDS_GUARD):
                            ok = ok & (lc_i32 < fx.Int32(NUM_Q_CHUNKS))
                        if const_expr(CHECK_HDIM_QK_OOB):
                            ok = ok & (lds_c < fx.Int32(HEAD_DIM_QK))
                        off = ok.select(g_r * stride_qs + fx.Int64(lds_c), q_max_elems)
                        vec = _load_global_v8(q_buf_ptr, off)
                        _store_pair(
                            vec,
                            lc_i32,
                            TPR_QK,
                            LDS_SCRATCH_BASE,
                            Q_STRIDE,
                            LDS_SCRATCH_BASE // 2,
                            QT_STRIDE_I32,
                            Q_NEEDS_GUARD,
                            NUM_Q_CHUNKS,
                            do_normal=do_normal,
                            do_transposed=do_transposed,
                        )

                def coop_stream_do_lds(q_tile_start, do_normal: bool, do_transposed: bool):
                    qts = fx.Int64(q_tile_start)
                    for b_iv in range(
                        fx.Int32(0), fx.Int32(NUM_BATCHES_DO), fx.Int32(1)
                    ):
                        lc_i32 = tid_i32 + fx.Int32(b_iv) * fx.Int32(BLOCK_SIZE)
                        pair_idx = lc_i32 >> fx.Int32(1)
                        r_pair = pair_idx // fx.Int32(TPR_V)
                        l_lane = pair_idx % fx.Int32(TPR_V)
                        lds_r = r_pair * fx.Int32(2) + (tid_i32 & fx.Int32(1))
                        lds_c = l_lane * fx.Int32(VEC_WIDTH)
                        g_r = qts + fx.Int64(lds_r)
                        ok = g_r < seq_len_q_i64
                        if const_expr(DO_NEEDS_GUARD):
                            ok = ok & (lc_i32 < fx.Int32(NUM_DO_CHUNKS))
                        if const_expr(CHECK_HDIM_V_OOB):
                            ok = ok & (lds_c < fx.Int32(HEAD_DIM_V))
                        off = ok.select(g_r * stride_dos + fx.Int64(lds_c), do_max_elems)
                        vec = _load_global_v8(do_buf_ptr, off)
                        _store_pair(
                            vec,
                            lc_i32,
                            TPR_V,
                            LDS_SCRATCH_BASE,
                            DO_STRIDE,
                            LDS_SCRATCH_BASE // 2,
                            DOT_STRIDE_I32,
                            DO_NEEDS_GUARD,
                            NUM_DO_CHUNKS,
                            do_normal=do_normal,
                            do_transposed=do_transposed,
                        )

                def coop_load_lse_d_lds(q_tile_start):
                    if tid < fx.Int64(BLOCK_M):
                        q_idx = fx.Int64(q_tile_start) + tid
                        in_q = q_idx < seq_len_q_i64
                        q_safe = in_q.select(q_idx, fx.Int64(0))
                        if const_expr(HAS_CU_Q):
                            lse_off = (
                                q_head_idx * stride_lse_h
                                + (q_seq_start + q_safe) * stride_lse_s
                            )
                            d_off = q_head_idx * fx.Int64(total_q_tokens) + (
                                q_seq_start + q_safe
                            )
                        else:
                            lse_off = (
                                batch_idx * stride_lse_b
                                + q_head_idx * stride_lse_h
                                + q_safe * stride_lse_s
                            )
                            d_off = (
                                (batch_idx * num_heads_q_i64 + q_head_idx)
                                * fx.Int64(total_q_tokens)
                                + q_safe
                            )
                        raw_lse = in_q.select(
                            fx.Float32(fx.ptr_load(lse_ptr + lse_off)), c_neg_large
                        )
                        lse_bits = raw_lse.bitcast(fx.Int32)
                        lse_nonfinite = (lse_bits & fx.Int32(0x7F800000)) == fx.Int32(
                            0x7F800000
                        )
                        safe_lse = lse_nonfinite.select(c_neg_large, raw_lse)
                        fx.ptr_store(
                            safe_lse, lds_f32_ptr + (fx.Int32(LDS_LSE_BASE_F32) + tid_i32)
                        )
                        raw_d = in_q.select(
                            fx.Float32(fx.ptr_load(d_ptr + d_off)), c_zero_f
                        )
                        fx.ptr_store(
                            raw_d, lds_f32_ptr + (fx.Int32(LDS_D_BASE_F32) + tid_i32)
                        )

                num_q_active_tiles = (
                    (q_tile_max - q_tile_min_clamped) + fx.Int64(BLOCK_M - 1)
                ) // fx.Int64(BLOCK_M)
                has_active_q = num_q_active_tiles > fx.Int64(0)
                safe_num_q_i32 = has_active_q.select(
                    fx.Int32(num_q_active_tiles), fx.Int32(1)
                )
                kv_rot_off_i32 = fx.Int32(kv_tile_idx) % safe_num_q_i32
                q_init = [g_st[i] for i in range_constexpr(D_QK_CHUNKS + D_V_CHUNKS)]
                q_res = q_init
                for q_iter, q_st in range(
                    fx.Int64(0), num_q_active_tiles, fx.Int64(1), init=q_init
                ):
                    # Branchless rotated Q-tile index (no i64 div/mod inside loop!)
                    raw_qi = fx.Int32(q_iter) + kv_rot_off_i32
                    rot_qi = (raw_qi >= safe_num_q_i32).select(
                        raw_qi - safe_num_q_i32, raw_qi
                    )
                    q_block_start = q_tile_min_clamped + fx.Int64(rot_qi) * fx.Int64(BLOCK_M)
                    dk_accs = [q_st[i] for i in range_constexpr(D_QK_CHUNKS)]
                    dv_accs = [
                        q_st[D_QK_CHUNKS + i] for i in range_constexpr(D_V_CHUNKS)
                    ]

                    # 1. Stream Q + LSE/D into LDS (1 batch live -> zero VGPR spills at D=128!).
                    coop_load_lse_d_lds(q_block_start)
                    coop_stream_q_lds(q_block_start, do_normal=True, do_transposed=False)
                    gpu.barrier()

                    # 2. GEMM 1: S^T = K @ Q^T
                    s_accs = [c_zero_v8f32 for _ in range_constexpr(M_SUB_TILES)]
                    for ks in range_constexpr(K_STEPS_QK):
                        k_pack = Vec(
                            lds_load(k_wave_lane_base + fx.Int32(ks * WMMA_K), 8)
                        )
                        for ms in range_constexpr(M_SUB_TILES):
                            q_pack = Vec(
                                lds_load(
                                    q_lds_lane_base
                                    + fx.Int32(ms * WMMA_M * Q_STRIDE + ks * WMMA_K),
                                    8,
                                )
                            )
                            s_accs[ms] = wmma_acc(q_pack, k_pack, s_accs[ms])
                        rocdl.sched_barrier(0)

                    # 3. Recompute P^T in registers
                    q_start_i32 = fx.Int32(q_block_start)
                    klane_off_i32 = klane_i32 * fx.Int32(8)
                    kv_idx_arg = (
                        kv_mod_idx_clamped
                        if const_expr(NUM_AUX_TENSORS > 0)
                        else kv_row_i32
                    )

                    p_vals = []
                    valid_flags = []
                    th_vals = []
                    s_pre_vals = []
                    p_packs = []
                    for ms in range_constexpr(M_SUB_TILES):
                        p_slice = []
                        for r in range_constexpr(8):
                            q_off_tile = fx.Int32(ms * 16 + r) + klane_off_i32
                            q_idx_i32 = q_start_i32 + q_off_tile
                            q_idx_arg = (
                                (q_idx_i32 < max_q_idx_clamp).select(
                                    q_idx_i32, max_q_idx_clamp
                                )
                                if const_expr(NUM_AUX_TENSORS > 0)
                                else q_idx_i32
                            )
                            s_raw = Vec(s_accs[ms])[r]
                            s_pre = s_raw * sm_scale
                            if const_expr(HAS_SCORE_MOD_BWD):
                                s_pre_vals.append(s_pre)

                            if const_expr(HAS_SCORE_MOD):
                                s_mod = fx.Float32(
                                    invoke_score_mod(
                                        score_mod,
                                        s_pre,
                                        batch_idx_i32,
                                        q_head_i32,
                                        q_idx_arg,
                                        kv_idx_arg,
                                        seqlen_info,
                                        aux_views,
                                        aux_scalar_vals,
                                    )
                                )
                                sm_masked = s_mod < c_empty_thresh
                                s_mod_clean = sm_masked.select(c_zero_f, s_mod)
                            else:
                                sm_masked = False
                                s_mod_clean = s_raw

                            if const_expr(HAS_SOFTCAP):
                                x_sc = s_mod_clean * pre_tanh_scale
                                abs_x = fx.absf(x_sc)
                                t = fx.exp2(c_zero_f - abs_x, fastmath="fast")
                                abs_th = (c_one_f - t) / (c_one_f + t)
                                th = (x_sc >= c_zero_f).select(abs_th, c_zero_f - abs_th)
                                s_eff = th * softcap_val
                                th_vals.append(th)
                            elif const_expr(HAS_SCORE_MOD):
                                s_eff = s_mod_clean

                            oob = (q_idx_i32 >= seq_len_q_i32) | (
                                kv_row_i32 >= seq_len_kv_i32
                            )
                            if const_expr(HAS_WINDOW_RIGHT):
                                oob = oob | (
                                    kv_row_i32
                                    > (q_idx_i32 + causal_offset_i32 + window_right)
                                )
                            if const_expr(HAS_WINDOW_LEFT):
                                oob = oob | (
                                    kv_row_i32
                                    < (q_idx_i32 + causal_offset_i32 - window_left)
                                )
                            if const_expr(HAS_MASK_MOD):
                                keep = fx.Boolean(
                                    invoke_mask_mod(
                                        mask_mod,
                                        batch_idx_i32,
                                        q_head_i32,
                                        q_idx_arg,
                                        kv_idx_arg,
                                        seqlen_info,
                                        aux_views,
                                        aux_scalar_vals,
                                    )
                                )
                                oob = oob | (~keep)
                            if const_expr(HAS_SCORE_MOD):
                                oob = oob | sm_masked

                            lse_val = fx.Float32(
                                fx.ptr_load(
                                    lds_f32_ptr
                                    + (fx.Int32(LDS_LSE_BASE_F32) + q_off_tile)
                                )
                            )
                            valid = (~oob) & (lse_val > c_empty_thresh)
                            if const_expr(HAS_SOFTCAP or HAS_SCORE_MOD):
                                raw_arg = (s_eff - lse_val) * c_log2e
                            else:
                                raw_arg = fx.math.fma(
                                    s_raw, sm_scale_log2, c_zero_f - lse_val * c_log2e
                                )
                            safe_arg = valid.select(raw_arg, c_neg_large)
                            p_v = valid.select(
                                fx.exp2(safe_arg, fastmath="fast"), c_zero_f
                            )
                            p_slice.append(p_v)
                            p_vals.append(p_v)
                            valid_flags.append(valid)
                        p_packs.append(_pack_half_v8(p_slice))

                    # 4. Stream dO_T into scratch LDS -> GEMM 2 (dV += P^T @ dO)
                    gpu.barrier()
                    coop_stream_do_lds(q_block_start, do_normal=False, do_transposed=True)
                    gpu.barrier()

                    dv_tmp = list(dv_accs)
                    for ms in range_constexpr(M_SUB_TILES):
                        p_cur = p_packs[ms]
                        for dc in range_constexpr(D_V_CHUNKS):
                            dot_pack = Vec(
                                lds_load(
                                    dot_lds_lane_base
                                    + fx.Int32(dc * DOT_CHUNK_STEP + ms * WMMA_K),
                                    8,
                                )
                            )
                            dv_tmp[dc] = wmma_acc(dot_pack, p_cur, dv_tmp[dc])
                        rocdl.sched_barrier(0)
                    dv_accs = dv_tmp

                    # 5. Stream dO (normal) into scratch LDS -> GEMM 3 (dP^T = V @ dO^T)
                    gpu.barrier()
                    coop_stream_do_lds(q_block_start, do_normal=True, do_transposed=False)
                    gpu.barrier()

                    dp_accs = [c_zero_v8f32 for _ in range_constexpr(M_SUB_TILES)]
                    for ks in range_constexpr(K_STEPS_V):
                        v_pack = Vec(
                            lds_load(v_wave_lane_base + fx.Int32(ks * WMMA_K), 8)
                        )
                        for ms in range_constexpr(M_SUB_TILES):
                            do_pack = Vec(
                                lds_load(
                                    do_lds_lane_base
                                    + fx.Int32(ms * WMMA_M * DO_STRIDE + ks * WMMA_K),
                                    8,
                                )
                            )
                            dp_accs[ms] = wmma_acc(do_pack, v_pack, dp_accs[ms])
                        rocdl.sched_barrier(0)

                    # 6. Compute dS^T in registers
                    ds_packs = []
                    for ms in range_constexpr(M_SUB_TILES):
                        ds_slice = []
                        for r in range_constexpr(8):
                            idx = ms * 8 + r
                            q_off_tile = fx.Int32(ms * 16 + r) + klane_off_i32
                            d_val = fx.Float32(
                                fx.ptr_load(
                                    lds_f32_ptr
                                    + (fx.Int32(LDS_D_BASE_F32) + q_off_tile)
                                )
                            )
                            dp_v = Vec(dp_accs[ms])[r]
                            ds_v = p_vals[idx] * (dp_v - d_val)
                            if const_expr(HAS_SOFTCAP):
                                th_v = th_vals[idx]
                                ds_v = ds_v * (c_one_f - th_v * th_v)
                            if const_expr(HAS_SCORE_MOD_BWD):
                                q_idx_i32 = q_start_i32 + q_off_tile
                                q_idx_arg = (
                                    (q_idx_i32 < max_q_idx_clamp).select(
                                        q_idx_i32, max_q_idx_clamp
                                    )
                                    if const_expr(NUM_AUX_TENSORS > 0)
                                    else q_idx_i32
                                )
                                ds_mod = fx.Float32(
                                    invoke_score_mod_bwd(
                                        score_mod_bwd,
                                        ds_v,
                                        s_pre_vals[idx],
                                        batch_idx_i32,
                                        q_head_i32,
                                        q_idx_arg,
                                        kv_idx_arg,
                                        seqlen_info,
                                        aux_views,
                                        aux_scalar_vals,
                                    )
                                )
                                ds_v = valid_flags[idx].select(ds_mod, c_zero_f)
                            ds_slice.append(ds_v)
                        ds_packs.append(_pack_half_v8(ds_slice))

                    # 7. Stream Q_T into scratch LDS -> GEMM 4 (dK += dS^T @ Q)
                    gpu.barrier()
                    coop_stream_q_lds(q_block_start, do_normal=False, do_transposed=True)
                    gpu.barrier()

                    dk_tmp = list(dk_accs)
                    for ms in range_constexpr(M_SUB_TILES):
                        ds_cur = ds_packs[ms]
                        for dc in range_constexpr(D_QK_CHUNKS):
                            qt_pack = Vec(
                                lds_load(
                                    qt_lds_lane_base
                                    + fx.Int32(dc * QT_CHUNK_STEP + ms * WMMA_K),
                                    8,
                                )
                            )
                            dk_tmp[dc] = wmma_acc(qt_pack, ds_cur, dk_tmp[dc])
                        rocdl.sched_barrier(0)
                    dk_accs = dk_tmp

                    # 8. Transpose-store dS_T -> dS[BM, BN] in scratch LDS via shuffle_xor(1, 32)
                    gpu.barrier()
                    kv_pair_ds = wave_id_i32 * fx.Int32(8) + (lane16_i32 >> fx.Int32(1))
                    for ms in range_constexpr(M_SUB_TILES):
                        v_i32 = Vec(ds_packs[ms]).bitcast(fx.Int32)
                        dw0, dw1, dw2, dw3 = v_i32[0], v_i32[1], v_i32[2], v_i32[3]
                        send0 = is_odd_lane.select(dw0, dw2)
                        send1 = is_odd_lane.select(dw1, dw3)
                        recv0 = fx.Int32(send0).shuffle_xor(c_shuf_1, c_w32)
                        recv1 = fx.Int32(send1).shuffle_xor(c_shuf_1, c_w32)
                        ev0 = is_odd_lane.select(recv0, dw0)
                        od0 = is_odd_lane.select(dw2, recv0)
                        ev1 = is_odd_lane.select(recv1, dw1)
                        od1 = is_odd_lane.select(dw3, recv1)
                        w0 = (ev0 & c_mask_lo) | (od0 << c_shift16)
                        w1 = ev0.shrui(c_shift16) | (od0 & c_mask_hi)
                        w2 = (ev1 & c_mask_lo) | (od1 << c_shift16)
                        w3 = ev1.shrui(c_shift16) | (od1 & c_mask_hi)

                        q_row0 = fx.Int32(ms * 16) + klane_i32 * fx.Int32(8) + d_half_off
                        ds_off0 = (
                            fx.Int32(LDS_SCRATCH_BASE // 2)
                            + q_row0 * fx.Int32(DS_STRIDE_I32)
                            + kv_pair_ds
                        )
                        fx.ptr_store(w0, lds_i32_ptr + ds_off0)
                        fx.ptr_store(
                            w1, lds_i32_ptr + (ds_off0 + fx.Int32(DS_STRIDE_I32))
                        )
                        fx.ptr_store(
                            w2, lds_i32_ptr + (ds_off0 + fx.Int32(2 * DS_STRIDE_I32))
                        )
                        fx.ptr_store(
                            w3, lds_i32_ptr + (ds_off0 + fx.Int32(3 * DS_STRIDE_I32))
                        )
                    gpu.barrier()

                    # 9. GEMM 5: dQ_tile = dS @ K + intra-wave LDS coalesced FP32 atomic_add
                    dq_stage_wave_base = fx.Int32(LDS_DQ_STAGE_BASE_F32) + wave_id_i32 * fx.Int32(256)
                    dq_q_tile_base = fx.Int64(q_block_start) + dq_w_m * fx.Int64(WMMA_M)

                    def _emit_coalesced_dq_atomics(dq_acc_v, dc_idx_val):
                        # Store wave's 16x16 FP32 tile to its private 1 KB LDS slot (intra-wave: no barrier!).
                        st_off = dq_stage_wave_base + lane16_i32 * fx.Int32(16) + klane_i32 * fx.Int32(8)
                        for r in range_constexpr(8):
                            fx.ptr_store(dq_acc_v[r], lds_f32_ptr + (st_off + fx.Int32(r)))
                        # Now lanes 0..15 / 16..31 issue 16-wide contiguous (coalesced!) atomics along D!
                        d_col = dc_idx_val * fx.Int64(WMMA_N) + lane16
                        col_ok = (
                            d_col < fx.Int64(HEAD_DIM_QK)
                            if const_expr(CHECK_HDIM_QK_OOB)
                            else True
                        )
                        for rp in range(fx.Int64(0), fx.Int64(8), fx.Int64(1)):
                            local_r = fx.Int64(rp) * fx.Int64(2) + klane
                            q_r = dq_q_tile_base + local_r
                            if (q_r < seq_len_q_i64) & col_ok:
                                val = fx.Float32(
                                    fx.ptr_load(
                                        lds_f32_ptr
                                        + (
                                            dq_stage_wave_base
                                            + fx.Int32(local_r) * fx.Int32(16)
                                            + lane16_i32
                                        )
                                    )
                                )
                                if const_expr(HAS_CU_Q):
                                    g_off = (
                                        (q_seq_start + q_r) * stride_dqas
                                        + q_head_idx * stride_dqah
                                        + d_col
                                    )
                                else:
                                    g_off = (
                                        batch_idx * stride_dqab
                                        + q_r * stride_dqas
                                        + q_head_idx * stride_dqah
                                        + d_col
                                    )
                                fx.atomic_add(
                                    dqa_ptr + g_off,
                                    val,
                                    syncscope=fx.rocdl.SyncScope.Agent,
                                )

                    for dci in range(fx.Int64(0), fx.Int64(DQ_DC_ITERS), fx.Int64(1)):
                        dc_idx = fx.Int64(dci) * fx.Int64(WAVES_PER_M_SUB) + dq_w_d
                        dc_idx_i32 = fx.Int32(dc_idx)
                        if const_expr(DQ_DC_NEEDS_GUARD):
                            if dc_idx < fx.Int64(D_QK_CHUNKS):
                                dq_acc = c_zero_v8f32
                                for ns in range_constexpr(N_SUB_TILES):
                                    ds_p = Vec(
                                        lds_load(
                                            ds_wave_lane_base + fx.Int32(ns * WMMA_K), 8
                                        )
                                    )
                                    kt_p = Vec(
                                        lds_load(
                                            kt_lds_lane_base
                                            + dc_idx_i32 * fx.Int32(KT_CHUNK_STEP)
                                            + fx.Int32(ns * WMMA_K),
                                            8,
                                        )
                                    )
                                    dq_acc = wmma_acc(kt_p, ds_p, dq_acc)
                                _emit_coalesced_dq_atomics(dq_acc, dc_idx)
                        else:
                            dq_acc = c_zero_v8f32
                            for ns in range_constexpr(N_SUB_TILES):
                                ds_p = Vec(
                                    lds_load(
                                        ds_wave_lane_base + fx.Int32(ns * WMMA_K), 8
                                    )
                                )
                                kt_p = Vec(
                                    lds_load(
                                        kt_lds_lane_base
                                        + dc_idx_i32 * fx.Int32(KT_CHUNK_STEP)
                                        + fx.Int32(ns * WMMA_K),
                                        8,
                                    )
                                )
                                dq_acc = wmma_acc(kt_p, ds_p, dq_acc)
                            _emit_coalesced_dq_atomics(dq_acc, dc_idx)

                    gpu.barrier()
                    q_res = yield dk_accs + dv_accs

                g_state = yield q_res

            # ---- Epilogue: scale dK by sm_scale and store dK, dV ----
            scale_vec = Vec.from_elements([sm_scale], fx.Float32).broadcast_to(8)
            if kv_in_phys:
                if const_expr(HAS_CU_K):
                    dk_row_base = (
                        (k_seq_start + kv_row) * stride_dks + kv_head_idx * stride_dkh
                    )
                    dv_row_base = (
                        (k_seq_start + kv_row) * stride_dvs + kv_head_idx * stride_dvh
                    )
                else:
                    dk_row_base = (
                        batch_idx * stride_dkb
                        + kv_row * stride_dks
                        + kv_head_idx * stride_dkh
                    )
                    dv_row_base = (
                        batch_idx * stride_dvb
                        + kv_row * stride_dvs
                        + kv_head_idx * stride_dvh
                    )
                for dc in range_constexpr(D_QK_CHUNKS):
                    d_col = fx.Int64(dc * WMMA_N) + klane * fx.Int64(8)
                    dk_scaled = Vec(g_state[dc] * scale_vec).to(elem_dtype)
                    dk_out_v = kv_in_bounds.select(dk_scaled, c_zero_v8half)
                    if const_expr(
                        CHECK_HDIM_QK_OOB and (dc + 1) * WMMA_N > HEAD_DIM_QK
                    ):
                        if klane == fx.Int64(0):
                            _store_global_v8_half(
                                dk_elem_ptr, dk_row_base + d_col, dk_out_v
                            )
                    else:
                        _store_global_v8_half(
                            dk_elem_ptr, dk_row_base + d_col, dk_out_v
                        )
                for dc in range_constexpr(D_V_CHUNKS):
                    d_col = fx.Int64(dc * WMMA_N) + klane * fx.Int64(8)
                    dv_cast = Vec(g_state[D_QK_CHUNKS + dc]).to(elem_dtype)
                    dv_out_v = kv_in_bounds.select(dv_cast, c_zero_v8half)
                    if const_expr(
                        CHECK_HDIM_V_OOB and (dc + 1) * WMMA_N > HEAD_DIM_V
                    ):
                        if klane == fx.Int64(0):
                            _store_global_v8_half(
                                dv_elem_ptr, dv_row_base + d_col, dv_out_v
                            )
                    else:
                        _store_global_v8_half(
                            dv_elem_ptr, dv_row_base + d_col, dv_out_v
                        )

        if const_expr(HAS_VARLEN_K):
            if kv_tile_active:
                _run_workgroup_body()
        else:
            _run_workgroup_body()

    @flyc.jit
    def launch_bwd_fused(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        DO: fx.Tensor,
        LSE: fx.Tensor,
        D_BUF: fx.Tensor,
        DK: fx.Tensor,
        DV: fx.Tensor,
        DQ_ACCUM: fx.Tensor,
        CU_SEQLENS_Q: fx.Tensor,
        CU_SEQLENS_K: fx.Tensor,
        SEQUSED_Q: fx.Tensor,
        SEQUSED_K: fx.Tensor,
        AUX0: fx.Tensor,
        AUX1: fx.Tensor,
        AUX2: fx.Tensor,
        AUX3: fx.Tensor,
        AUX_STRIDES: fx.Tensor,
        AUX_SCALARS_I32: fx.Tensor,
        AUX_SCALARS_F32: fx.Tensor,
        batch_size: fx.Int32,
        num_heads_q: fx.Int32,
        num_heads_kv: fx.Int32,
        max_seq_len_q: fx.Int32,
        max_seq_len_kv: fx.Int32,
        total_q_tokens: fx.Int32,
        stride_qb: fx.Int64,
        stride_qs: fx.Int64,
        stride_qh: fx.Int64,
        stride_kb: fx.Int64,
        stride_ks: fx.Int64,
        stride_kh: fx.Int64,
        stride_vb: fx.Int64,
        stride_vs: fx.Int64,
        stride_vh: fx.Int64,
        stride_dob: fx.Int64,
        stride_dos: fx.Int64,
        stride_doh: fx.Int64,
        stride_lse_b: fx.Int64,
        stride_lse_h: fx.Int64,
        stride_lse_s: fx.Int64,
        stride_dkb: fx.Int64,
        stride_dks: fx.Int64,
        stride_dkh: fx.Int64,
        stride_dvb: fx.Int64,
        stride_dvs: fx.Int64,
        stride_dvh: fx.Int64,
        stride_dqab: fx.Int64,
        stride_dqas: fx.Int64,
        stride_dqah: fx.Int64,
        sm_scale: fx.Float32,
        softcap_val: fx.Float32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        num_kv_tiles = (fx.Uint64(max_seq_len_kv) + fx.Uint64(BLOCK_N - 1)) // fx.Uint64(
            BLOCK_N
        )
        grid_x = fx.Uint64(batch_size) * fx.Uint64(num_heads_kv) * num_kv_tiles
        bwd_fused_kernel._func.__name__ = kernel_tag
        kernel_attrs = {
            "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
            "rocdl.waves_per_eu": int(waves_per_eu),
        }
        launcher = bwd_fused_kernel(
            Q,
            K,
            V,
            DO,
            LSE,
            D_BUF,
            DK,
            DV,
            DQ_ACCUM,
            CU_SEQLENS_Q,
            CU_SEQLENS_K,
            SEQUSED_Q,
            SEQUSED_K,
            AUX0,
            AUX1,
            AUX2,
            AUX3,
            AUX_STRIDES,
            AUX_SCALARS_I32,
            AUX_SCALARS_F32,
            batch_size,
            num_heads_q,
            num_heads_kv,
            max_seq_len_q,
            max_seq_len_kv,
            total_q_tokens,
            stride_qb,
            stride_qs,
            stride_qh,
            stride_kb,
            stride_ks,
            stride_kh,
            stride_vb,
            stride_vs,
            stride_vh,
            stride_dob,
            stride_dos,
            stride_doh,
            stride_lse_b,
            stride_lse_h,
            stride_lse_s,
            stride_dkb,
            stride_dks,
            stride_dkh,
            stride_dvb,
            stride_dvs,
            stride_dvh,
            stride_dqab,
            stride_dqas,
            stride_dqah,
            sm_scale,
            softcap_val,
            window_left,
            window_right,
            value_attrs=kernel_attrs,
        )
        launcher.launch(grid=(grid_x, 1, 1), block=(BLOCK_SIZE, 1, 1), stream=stream)

    launch_bwd_fused.compile_hints = {
        "fast_fp_math": fast_fp_math,
        "unsafe_fp_math": unsafe_fp_math,
        "llvm_options": {"enable-post-misched": False, "lsr-drop-solution": True},
    }

    def _launch(*args, **kwargs):
        stream = kwargs.pop("stream", fx.Stream(None))
        run_compiled(launch_bwd_fused, *args, stream)

    return _launch


@lru_cache(maxsize=64)
def get_cached_bwd_fused_gfx1201(
    device_index: int,
    head_dim_qk: int,
    head_dim_v: int,
    group_size: int,
    causal: bool,
    dtype_str: str,
    has_window_left: bool,
    has_window_right: bool,
    has_softcap: bool,
    block_n: int,
    block_m: int,
    waves_per_eu: int,
    has_cu_seqlens_q: bool,
    has_cu_seqlens_k: bool,
    has_seqused_q: bool,
    has_seqused_k: bool,
    score_mod: Optional[Callable],
    score_mod_bwd: Optional[Callable],
    mask_mod: Optional[Callable],
    aux_tensor_specs: Tuple[Tuple[str, int], ...],
    aux_scalar_specs: Tuple[str, ...],
):
    del device_index
    return build_bwd_fused_gfx1201_module(
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        group_size=group_size,
        causal=causal,
        dtype_str=dtype_str,
        has_window_left=has_window_left,
        has_window_right=has_window_right,
        has_softcap=has_softcap,
        block_n=block_n,
        block_m=block_m,
        waves_per_eu=waves_per_eu,
        has_cu_seqlens_q=has_cu_seqlens_q,
        has_cu_seqlens_k=has_cu_seqlens_k,
        has_seqused_q=has_seqused_q,
        has_seqused_k=has_seqused_k,
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        aux_tensor_specs=aux_tensor_specs,
        aux_scalar_specs=aux_scalar_specs,
    )


# ==============================================================================
# Cached Builders & High-Level Backward Driver
# ==============================================================================


@lru_cache(maxsize=64)
def get_cached_bwd_dkv_gfx1201(
    device_index: int,
    head_dim_qk: int,
    head_dim_v: int,
    group_size: int,
    causal: bool,
    dtype_str: str,
    has_window_left: bool,
    has_window_right: bool,
    has_softcap: bool,
    block_n: int,
    block_m: int,
    waves_per_eu: int,
    dkv_mode: str,
    compact_scratch: bool,
    kv_in_regs: bool,
    has_cu_seqlens_q: bool,
    has_cu_seqlens_k: bool,
    has_seqused_q: bool,
    has_seqused_k: bool,
    score_mod: Optional[Callable],
    score_mod_bwd: Optional[Callable],
    mask_mod: Optional[Callable],
    aux_tensor_specs: Tuple[Tuple[str, int], ...],
    aux_scalar_specs: Tuple[str, ...],
):
    del device_index
    return build_bwd_dkv_gfx1201_module(
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        group_size=group_size,
        causal=causal,
        dtype_str=dtype_str,
        has_window_left=has_window_left,
        has_window_right=has_window_right,
        has_softcap=has_softcap,
        block_n=block_n,
        block_m=block_m,
        waves_per_eu=waves_per_eu,
        dkv_mode=dkv_mode,
        compact_scratch=compact_scratch,
        kv_in_regs=kv_in_regs,
        has_cu_seqlens_q=has_cu_seqlens_q,
        has_cu_seqlens_k=has_cu_seqlens_k,
        has_seqused_q=has_seqused_q,
        has_seqused_k=has_seqused_k,
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        aux_tensor_specs=aux_tensor_specs,
        aux_scalar_specs=aux_scalar_specs,
    )


@lru_cache(maxsize=64)
def get_cached_bwd_dq_gfx1201(
    device_index: int,
    head_dim_qk: int,
    head_dim_v: int,
    group_size: int,
    causal: bool,
    dtype_str: str,
    has_window_left: bool,
    has_window_right: bool,
    has_softcap: bool,
    block_m: int,
    block_n: int,
    waves_per_eu: int,
    qdo_in_lds: bool,
    has_cu_seqlens_q: bool,
    has_cu_seqlens_k: bool,
    has_seqused_q: bool,
    has_seqused_k: bool,
    score_mod: Optional[Callable],
    score_mod_bwd: Optional[Callable],
    mask_mod: Optional[Callable],
    aux_tensor_specs: Tuple[Tuple[str, int], ...],
    aux_scalar_specs: Tuple[str, ...],
):
    del device_index
    return build_bwd_dq_gfx1201_module(
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        group_size=group_size,
        causal=causal,
        dtype_str=dtype_str,
        has_window_left=has_window_left,
        has_window_right=has_window_right,
        has_softcap=has_softcap,
        block_m=block_m,
        block_n=block_n,
        waves_per_eu=waves_per_eu,
        qdo_in_lds=qdo_in_lds,
        has_cu_seqlens_q=has_cu_seqlens_q,
        has_cu_seqlens_k=has_cu_seqlens_k,
        has_seqused_q=has_seqused_q,
        has_seqused_k=has_seqused_k,
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        aux_tensor_specs=aux_tensor_specs,
        aux_scalar_specs=aux_scalar_specs,
    )


def _prepare_aux_args(aux_tensors, aux_scalars, device):
    import torch

    dummy_f32 = get_dummy_f32(device)
    dummy_i32 = get_dummy_i32(device)

    aux_t_list = list(aux_tensors) if aux_tensors is not None else []
    assert len(aux_t_list) <= _MAX_AUX_TENSORS, f"max {_MAX_AUX_TENSORS} aux_tensors supported"
    aux_tensor_specs_list = []
    aux_dl_tensors = []
    aux_stride_vals = [0] * (_MAX_AUX_TENSORS * 4)
    for ai, t in enumerate(aux_t_list):
        if not t.is_cuda or t.device != device:
            raise ValueError(f"aux_tensors[{ai}] must be on {device}")
        if t.dim() > 4:
            raise ValueError(f"aux_tensors[{ai}] has ndim={t.dim()} > 4")
        dl_t, logical_strides = ensure_flydsl_unit_stride(t)
        torch_dtype_to_flydsl(dl_t.dtype)
        aux_tensor_specs_list.append((torch_dtype_tag(dl_t.dtype), len(logical_strides)))
        aux_dl_tensors.append(dl_t)
        for di, st in enumerate(logical_strides):
            aux_stride_vals[ai * 4 + di] = int(st)
    while len(aux_dl_tensors) < _MAX_AUX_TENSORS:
        aux_dl_tensors.append(dummy_f32)
    aux_tensor_specs = tuple(aux_tensor_specs_list)
    if aux_tensor_specs:
        aux_strides_dev = torch.tensor(aux_stride_vals, dtype=torch.int64, device=device)
    else:
        aux_strides_dev = dummy_i32

    aux_s_list = list(aux_scalars) if aux_scalars is not None else []
    assert len(aux_s_list) <= _MAX_AUX_SCALARS, f"max {_MAX_AUX_SCALARS} aux_scalars supported"
    aux_scalar_specs_list = []
    aux_si_vals = [0] * _MAX_AUX_SCALARS
    aux_sf_vals = [0.0] * _MAX_AUX_SCALARS
    for si, val in enumerate(aux_s_list):
        _, stag = aux_scalar_to_flydsl_type(val)
        aux_scalar_specs_list.append(stag)
        if stag == "f32":
            aux_sf_vals[si] = float(val)
        else:
            aux_si_vals[si] = int(val)
    aux_scalar_specs = tuple(aux_scalar_specs_list)
    if aux_scalar_specs:
        aux_si_dev = torch.tensor(aux_si_vals, dtype=torch.int32, device=device)
        aux_sf_dev = torch.tensor(aux_sf_vals, dtype=torch.float32, device=device)
    else:
        aux_si_dev = dummy_i32
        aux_sf_dev = dummy_f32

    return (
        aux_dl_tensors,
        aux_strides_dev,
        aux_si_dev,
        aux_sf_dev,
        aux_tensor_specs,
        aux_scalar_specs,
    )


def run_fa4_bwd_gfx1201(
    q,
    k,
    v,
    out,
    dout,
    lse,
    *,
    dlse=None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[Optional[int], Optional[int]] = (None, None),
    learnable_sink=None,
    softcap: float = 0.0,
    deterministic: bool = False,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    score_mod: Optional[Callable] = None,
    score_mod_bwd: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensors: Optional[list] = None,
    aux_scalars: Optional[tuple] = None,
    dq=None,
    dk=None,
    dv=None,
    bwd_config: Optional[BwdConfig] = None,
):
    """Run FlashAttention-4 backward pass on AMD RDNA 4 (``gfx1201``).

    Returns:
        ``(dq, dk, dv, dsink)`` where ``dsink`` is ``None`` if ``learnable_sink is None``.
    """
    import torch

    if not (q.is_cuda and k.is_cuda and v.is_cuda and out.is_cuda and dout.is_cuda and lse.is_cuda):
        raise ValueError("All backward input tensors must be CUDA/HIP tensors")
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise NotImplementedError(
            f"Backward pass supports bfloat16 and float16, got {q.dtype!r}"
        )
    if k.dtype != q.dtype or v.dtype != q.dtype or out.dtype != q.dtype or dout.dtype != q.dtype:
        raise ValueError("q, k, v, out, dout must all have the same dtype")
    if lse.dtype != torch.float32:
        raise ValueError(f"lse must be float32, got {lse.dtype!r}")

    dev_idx = q.device.index
    check_gfx1201_arch(dev_idx)

    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    if out.stride(-1) != 1:
        out = out.contiguous()
    if dout.stride(-1) != 1:
        dout = dout.contiguous()

    is_cu_q = cu_seqlens_q is not None
    is_cu_k = cu_seqlens_k is not None
    is_su_q = seqused_q is not None
    is_su_k = seqused_k is not None

    if is_cu_q:
        assert q.dim() == 3 and out.dim() == 3 and dout.dim() == 3
        total_q, num_heads_q, head_dim_qk = q.shape
        head_dim_v = out.shape[-1]
        batch_size = int(cu_seqlens_q.shape[0]) - 1
        max_sq = (
            int(max_seqlen_q)
            if max_seqlen_q is not None
            else (int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item()) if batch_size > 0 else 0)
        )
        stride_qb, stride_qs, stride_qh = 0, q.stride(0), q.stride(1)
        stride_dob, stride_dos, stride_doh = 0, dout.stride(0), dout.stride(1)
        stride_lse_b, stride_lse_h, stride_lse_s = 0, lse.stride(0), lse.stride(1)
    else:
        assert q.dim() == 4 and out.dim() == 4 and dout.dim() == 4
        batch_size, max_sq, num_heads_q, head_dim_qk = q.shape
        head_dim_v = out.shape[-1]
        total_q = max_sq
        stride_qb, stride_qs, stride_qh = q.stride(0), q.stride(1), q.stride(2)
        stride_dob, stride_dos, stride_doh = dout.stride(0), dout.stride(1), dout.stride(2)
        stride_lse_b, stride_lse_h, stride_lse_s = lse.stride(0), lse.stride(1), lse.stride(2)

    if is_cu_k:
        assert k.dim() == 3 and v.dim() == 3
        total_k, num_heads_kv, k_d = k.shape
        assert k_d == head_dim_qk and v.shape[-1] == head_dim_v
        assert int(cu_seqlens_k.shape[0]) - 1 == batch_size
        max_skv = (
            int(max_seqlen_k)
            if max_seqlen_k is not None
            else (int((cu_seqlens_k[1:] - cu_seqlens_k[:-1]).max().item()) if batch_size > 0 else 0)
        )
        stride_kb, stride_ks, stride_kh = 0, k.stride(0), k.stride(1)
        stride_vb, stride_vs, stride_vh = 0, v.stride(0), v.stride(1)
    else:
        assert k.dim() == 4 and v.dim() == 4
        b_k, max_skv, num_heads_kv, k_d = k.shape
        assert b_k == batch_size and k_d == head_dim_qk and v.shape[-1] == head_dim_v
        total_k = max_skv
        stride_kb, stride_ks, stride_kh = k.stride(0), k.stride(1), k.stride(2)
        stride_vb, stride_vs, stride_vh = v.stride(0), v.stride(1), v.stride(2)

    assert num_heads_q % num_heads_kv == 0, "num_heads_q must be a multiple of num_heads_kv"
    group_size = num_heads_q // num_heads_kv
    assert 16 <= head_dim_qk <= 256 and head_dim_qk % 8 == 0
    assert 16 <= head_dim_v <= 256 and head_dim_v % 8 == 0

    if dq is None:
        dq = torch.empty_like(q)
    if dk is None:
        dk = torch.empty_like(k)
    if dv is None:
        dv = torch.empty_like(v)

    # Empty batch / empty sequence fast exit.
    if batch_size == 0 or total_q == 0 or max_sq == 0 or total_k == 0 or max_skv == 0:
        dq.zero_()
        dk.zero_()
        dv.zero_()
        dsink = torch.zeros_like(learnable_sink) if learnable_sink is not None else None
        return dq, dk, dv, dsink

    # Guard V# 32-bit byte offset limit.
    if (max_skv - 1) * stride_ks * 2 + head_dim_qk * 2 > MAX_BUFFER_DESC_BYTES:
        raise ValueError("K sequence slice exceeds 2 GiB V# buffer descriptor limit")
    if (max_skv - 1) * stride_vs * 2 + head_dim_v * 2 > MAX_BUFFER_DESC_BYTES:
        raise ValueError("V sequence slice exceeds 2 GiB V# buffer descriptor limit")
    if (max_sq - 1) * stride_qs * 2 + head_dim_qk * 2 > MAX_BUFFER_DESC_BYTES:
        raise ValueError("Q sequence slice exceeds 2 GiB V# buffer descriptor limit")
    if (max_sq - 1) * stride_dos * 2 + head_dim_v * 2 > MAX_BUFFER_DESC_BYTES:
        raise ValueError("dO sequence slice exceeds 2 GiB V# buffer descriptor limit")

    scale = (1.0 / host_math.sqrt(head_dim_qk)) if softmax_scale is None else float(softmax_scale)
    has_softcap = float(softcap) > 0.0
    softcap_val = float(softcap) if has_softcap else 0.0

    w_left, w_right = window_size
    if w_left is not None and w_left < 0:
        w_left = None
    if w_right is not None and w_right < 0:
        w_right = None
    if causal:
        w_right = 0 if w_right is None else min(w_right, 0)
    has_wl = w_left is not None
    has_wr = w_right is not None
    wl_i32 = int(w_left) if has_wl else 0
    wr_i32 = int(w_right) if has_wr else 0

    dtype_str = "bf16" if q.dtype == torch.bfloat16 else "f16"
    cfg = bwd_config if bwd_config is not None else BwdConfig()
    if cfg.mode not in ("auto", "two_role", "fused"):
        raise ValueError(f"Invalid BwdConfig.mode {cfg.mode!r}")

    can_fuse = (
        (not deterministic)
        and (_pad_hdim(head_dim_qk) <= 128)
        and (_pad_hdim(head_dim_v) <= 128)
        and (globals().get("get_cached_bwd_fused_gfx1201") is not None)
    )
    use_fused = (cfg.mode == "fused" and can_fuse) or (
        cfg.mode == "auto" and can_fuse and _should_use_fused(head_dim_qk, head_dim_v, max_sq, max_skv, group_size)
    )
    if cfg.mode == "fused" and not can_fuse:
        if deterministic:
            raise ValueError("BwdConfig(mode='fused') cannot be used with deterministic=True")
        raise ValueError("Fused 5-GEMM backward requires head_dim_qk <= 128 and head_dim_v <= 128")

    # ---- Stage 1: Preprocess (compute D, optional zero dQ_accum, optional dsink) ----
    dq_accum = (
        torch.empty(dq.shape, dtype=torch.float32, device=q.device) if use_fused else None
    )
    d_buf, dsink = run_bwd_preprocess_gfx1201(
        out,
        dout,
        lse,
        head_dim_qk=head_dim_qk,
        dq_accum=dq_accum,
        dlse=dlse,
        learnable_sink=learnable_sink,
        cu_seqlens_q=cu_seqlens_q,
        seqused_q=seqused_q,
        max_seqlen_q=max_sq,
    )

    dummy_i32 = get_dummy_i32(q.device)
    cu_q_arg = cu_seqlens_q.contiguous() if is_cu_q else dummy_i32
    cu_k_arg = cu_seqlens_k.contiguous() if is_cu_k else dummy_i32
    su_q_arg = seqused_q.contiguous() if is_su_q else dummy_i32
    su_k_arg = seqused_k.contiguous() if is_su_k else dummy_i32

    (
        aux_dl_tensors,
        aux_strides_dev,
        aux_si_dev,
        aux_sf_dev,
        aux_tensor_specs,
        aux_scalar_specs,
    ) = _prepare_aux_args(aux_tensors, aux_scalars, q.device)

    stream = fx.Stream(current_raw_stream(dev_idx))

    if is_cu_k:
        stride_dkb, stride_dks, stride_dkh = 0, dk.stride(0), dk.stride(1)
        stride_dvb, stride_dvs, stride_dvh = 0, dv.stride(0), dv.stride(1)
    else:
        stride_dkb, stride_dks, stride_dkh = dk.stride(0), dk.stride(1), dk.stride(2)
        stride_dvb, stride_dvs, stride_dvh = dv.stride(0), dv.stride(1), dv.stride(2)

    if is_cu_q:
        stride_dqb, stride_dqs, stride_dqh = 0, dq.stride(0), dq.stride(1)
    else:
        stride_dqb, stride_dqs, stride_dqh = dq.stride(0), dq.stride(1), dq.stride(2)

    if use_fused:
        # ---- Milestone 3B: Fused KV-Outer 5-GEMM + Atomic dQ + Postprocess ----
        bn, bm, wpe = pick_bwd_fused_tiles(head_dim_qk, head_dim_v)
        if cfg.block_n is not None:
            bn = int(cfg.block_n)
        if cfg.block_m is not None:
            bm = int(cfg.block_m)
        if cfg.waves_per_eu is not None:
            wpe = int(cfg.waves_per_eu)

        if is_cu_q:
            stride_dqab, stride_dqas, stride_dqah = 0, dq_accum.stride(0), dq_accum.stride(1)
        else:
            stride_dqab, stride_dqas, stride_dqah = (
                dq_accum.stride(0),
                dq_accum.stride(1),
                dq_accum.stride(2),
            )

        fused_launcher = get_cached_bwd_fused_gfx1201(
            dev_idx,
            int(head_dim_qk),
            int(head_dim_v),
            int(group_size),
            bool(causal),
            dtype_str,
            has_wl,
            has_wr,
            has_softcap,
            bn,
            bm,
            wpe,
            is_cu_q,
            is_cu_k,
            is_su_q,
            is_su_k,
            score_mod,
            score_mod_bwd,
            mask_mod,
            aux_tensor_specs,
            aux_scalar_specs,
        )
        fused_launcher(
            q,
            k,
            v,
            dout,
            lse,
            d_buf,
            dk,
            dv,
            dq_accum,
            cu_q_arg,
            cu_k_arg,
            su_q_arg,
            su_k_arg,
            aux_dl_tensors[0],
            aux_dl_tensors[1],
            aux_dl_tensors[2],
            aux_dl_tensors[3],
            aux_strides_dev,
            aux_si_dev,
            aux_sf_dev,
            int(batch_size),
            int(num_heads_q),
            int(num_heads_kv),
            int(max_sq),
            int(max_skv),
            int(total_q),
            int(stride_qb),
            int(stride_qs),
            int(stride_qh),
            int(stride_kb),
            int(stride_ks),
            int(stride_kh),
            int(stride_vb),
            int(stride_vs),
            int(stride_vh),
            int(stride_dob),
            int(stride_dos),
            int(stride_doh),
            int(stride_lse_b),
            int(stride_lse_h),
            int(stride_lse_s),
            int(stride_dkb),
            int(stride_dks),
            int(stride_dkh),
            int(stride_dvb),
            int(stride_dvs),
            int(stride_dvh),
            int(stride_dqab),
            int(stride_dqas),
            int(stride_dqah),
            float(scale),
            float(softcap_val),
            int(wl_i32),
            int(wr_i32),
            stream=stream,
        )
        run_bwd_postprocess_gfx1201(
            dq_accum,
            dq,
            softmax_scale=scale,
            cu_seqlens_q=cu_seqlens_q,
            seqused_q=seqused_q,
            max_seqlen_q=max_sq,
        )
        return dq, dk, dv, dsink

    # ---- Milestone 3A: Deterministic Two-Role Backward (Role 1 dK/dV + Role 2 dQ) ----
    split_dkv = (_pad_hdim(head_dim_qk) + _pad_hdim(head_dim_v)) > 256
    dkv_modes = ("dv_only", "dk_only") if split_dkv else ("both",)

    for mode in dkv_modes:
        bn, bm, wpe, compact, kv_regs = pick_bwd_dkv_tiles(head_dim_qk, head_dim_v, mode)
        if cfg.block_n is not None and not split_dkv:
            bn = int(cfg.block_n)
        if cfg.block_m is not None and not split_dkv:
            bm = int(cfg.block_m)
        if cfg.waves_per_eu is not None:
            wpe = int(cfg.waves_per_eu)
        if not split_dkv and not kv_regs:
            lds_try = get_bwd_dkv_lds_bytes(head_dim_qk, head_dim_v, bn, bm, mode, False, False)
            compact = lds_try > GFX1201_LDS_CAPACITY_BYTES

        dkv_launcher = get_cached_bwd_dkv_gfx1201(
            dev_idx,
            int(head_dim_qk),
            int(head_dim_v),
            int(group_size),
            bool(causal),
            dtype_str,
            has_wl,
            has_wr,
            has_softcap,
            bn,
            bm,
            wpe,
            mode,
            compact,
            kv_regs,
            is_cu_q,
            is_cu_k,
            is_su_q,
            is_su_k,
            score_mod,
            score_mod_bwd,
            mask_mod,
            aux_tensor_specs,
            aux_scalar_specs,
        )
        dkv_launcher(
            q,
            k,
            v,
            dout,
            lse,
            d_buf,
            dk,
            dv,
            cu_q_arg,
            cu_k_arg,
            su_q_arg,
            su_k_arg,
            aux_dl_tensors[0],
            aux_dl_tensors[1],
            aux_dl_tensors[2],
            aux_dl_tensors[3],
            aux_strides_dev,
            aux_si_dev,
            aux_sf_dev,
            int(batch_size),
            int(num_heads_q),
            int(num_heads_kv),
            int(max_sq),
            int(max_skv),
            int(total_q),
            int(stride_qb),
            int(stride_qs),
            int(stride_qh),
            int(stride_kb),
            int(stride_ks),
            int(stride_kh),
            int(stride_vb),
            int(stride_vs),
            int(stride_vh),
            int(stride_dob),
            int(stride_dos),
            int(stride_doh),
            int(stride_lse_b),
            int(stride_lse_h),
            int(stride_lse_s),
            int(stride_dkb),
            int(stride_dks),
            int(stride_dkh),
            int(stride_dvb),
            int(stride_dvs),
            int(stride_dvh),
            float(scale),
            float(softcap_val),
            int(wl_i32),
            int(wr_i32),
            stream=stream,
        )

    dq_bm, dq_bn, dq_wpe, dq_qdo_lds = pick_bwd_dq_tiles(head_dim_qk, head_dim_v)
    if cfg.waves_per_eu is not None:
        dq_wpe = int(cfg.waves_per_eu)
    dq_launcher = get_cached_bwd_dq_gfx1201(
        dev_idx,
        int(head_dim_qk),
        int(head_dim_v),
        int(group_size),
        bool(causal),
        dtype_str,
        has_wl,
        has_wr,
        has_softcap,
        dq_bm,
        dq_bn,
        dq_wpe,
        dq_qdo_lds,
        is_cu_q,
        is_cu_k,
        is_su_q,
        is_su_k,
        score_mod,
        score_mod_bwd,
        mask_mod,
        aux_tensor_specs,
        aux_scalar_specs,
    )
    dq_launcher(
        q,
        k,
        v,
        dout,
        lse,
        d_buf,
        dq,
        cu_q_arg,
        cu_k_arg,
        su_q_arg,
        su_k_arg,
        aux_dl_tensors[0],
        aux_dl_tensors[1],
        aux_dl_tensors[2],
        aux_dl_tensors[3],
        aux_strides_dev,
        aux_si_dev,
        aux_sf_dev,
        int(batch_size),
        int(num_heads_q),
        int(num_heads_kv),
        int(max_sq),
        int(max_skv),
        int(total_q),
        int(stride_qb),
        int(stride_qs),
        int(stride_qh),
        int(stride_kb),
        int(stride_ks),
        int(stride_kh),
        int(stride_vb),
        int(stride_vs),
        int(stride_vh),
        int(stride_dob),
        int(stride_dos),
        int(stride_doh),
        int(stride_lse_b),
        int(stride_lse_h),
        int(stride_lse_s),
        int(stride_dqb),
        int(stride_dqs),
        int(stride_dqh),
        float(scale),
        float(softcap_val),
        int(wl_i32),
        int(wr_i32),
        stream=stream,
    )

    return dq, dk, dv, dsink


def _should_use_fused(
    head_dim_qk: int,
    head_dim_v: int,
    max_sq: int,
    max_skv: int,
    group_size: int,
) -> bool:
    """Dispatch heuristic between Milestone 3B (fused atomic) and 3A (two-role).

    Empirical benchmarks on R9700 (gfx1201) show deterministic two-role with
    register-resident K/V and zero atomics significantly outperforms global FP32
    atomic dQ contention across LLM training shapes.
    """
    del head_dim_qk, head_dim_v, max_sq, max_skv, group_size
    return False
