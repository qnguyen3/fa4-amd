# SPDX-License-Identifier: MIT
"""Milestone 3B: Register-resident XOR-swizzled Fused 5-GEMM Backward Kernel (gfx1201).

Computes all 5 FlashAttention-4 backward GEMMs (``S^T, dV, dP^T, dK, dQ``) in a
single KV-outer workgroup with FP32 coalesced ``global_atomic_add_f32`` into
``dQ_accum`` (followed by Stage-3 ``bwd_postprocess_gfx1201``):
  - ``K`` and ``V`` stay in per-wave VGPRs (zero LDS reads for K/V in GEMMs 1 & 3).
  - ``K_T`` is transposed directly from ``k_reg_packs`` in the prologue (zero
    second global read of ``K``) into a zero-padding XOR-swizzled LDS slot.
  - ``Q, Q_T, dO, dO_T`` share a zero-padding XOR-swizzled scratch arena that
    holds all 4 tiles simultaneously (only 1 read of ``Q`` and 1 read of ``dO``
    per Q-tile, zero barriers between GEMMs 1–4), then time-shares with
    XOR-swizzled ``dS`` + per-wave ``dQ`` FP32 coalescing tiles for GEMM 5
    (4 LDS-only barriers per Q-tile total).
  - ``LSE`` and ``D`` are loaded directly from L0/L1-cached global memory (0 LDS
    bytes), allowing exact 64 KB LDS at ``D=128, BN=128, BM=32`` (2 WGs/WGP =
    4 waves/SIMD) and exact 32 KB LDS at ``D=64, BN=128, BM=32`` (3 WGs/WGP =
    6 waves/SIMD, 0 VGPR spills).
"""

from functools import lru_cache
from typing import Callable, Optional, Tuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from ..types import AuxTensorView, SeqlenInfoQK
from ._common import (
    GFX1201_LDS_CAPACITY_BYTES,
    LOG2E,
    as_global_ptr,
    bounds_checked_buf_ptr,
    invoke_mask_mod,
    invoke_score_mod,
    invoke_score_mod_bwd,
    run_compiled,
)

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


def _lds_barrier():
    """LDS-only workgroup barrier on gfx1201 (no L0 global_inv or s_wait_loadcnt)."""
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier()


def _swz_pow2(n_chunks: int) -> int:
    """Largest power-of-2 dividing ``n_chunks``, capped at 8 (32 LDS banks / 4)."""
    return min(8, n_chunks & -n_chunks)


def _swz_bits(row_i32, swz_p2: int):
    """Bank-conflict-free 8-half chunk XOR swizzle in ``[0, swz_p2 - 1]``."""
    if swz_p2 == 8:
        return ((row_i32 & fx.Int32(1)) << fx.Int32(2)) | (
            (row_i32 >> fx.Int32(1)) & fx.Int32(3)
        )
    if swz_p2 == 4:
        return (row_i32 >> fx.Int32(1)) & fx.Int32(3)
    if swz_p2 == 2:
        return (row_i32 >> fx.Int32(2)) & fx.Int32(1)
    return fx.Int32(0)


def _pack_half_v8_fn(dtype_str: str, elem_dtype):
    if dtype_str == "f16":

        def _pack_f16(f32_vals):
            return Vec.from_elements(
                [fx.Float32(f32_vals[j]) for j in range_constexpr(8)], fx.Float32
            ).to(elem_dtype)

        return _pack_f16

    def _pack_bf16(f32_vals):
        c_7fff = fx.Int32(0x7FFF)
        c_one = fx.Int32(1)
        c_16 = fx.Int32(16)
        c_perm_hi = fx.Int32(0x07060302)
        dwords = []
        for j in range_constexpr(4):
            b0 = fx.Float32(f32_vals[2 * j]).bitcast(fx.Int32)
            b1 = fx.Float32(f32_vals[2 * j + 1]).bitcast(fx.Int32)
            r0 = b0 + c_7fff + (b0.shrui(c_16) & c_one)
            r1 = b1 + c_7fff + (b1.shrui(c_16) & c_one)
            dwords.append(fx.Int32(rocdl.perm_b32(r1, r0, c_perm_hi)))
        return Vec.from_elements(dwords, fx.Int32).bitcast(fx.BFloat16)

    return _pack_bf16


def get_bwd_fused_lds_bytes(
    head_dim_qk: int,
    head_dim_v: int,
    block_n: int,
    block_m: int,
) -> int:
    """Return static LDS allocation in bytes for the fused 5-GEMM backward kernel."""
    d_qk_pad = _pad_hdim(head_dim_qk)
    d_v_pad = _pad_hdim(head_dim_v)
    kt_elems = d_qk_pad * block_n
    four_slot_elems = (
        block_m * d_qk_pad
        + d_qk_pad * block_m
        + block_m * d_v_pad
        + d_v_pad * block_m
    )
    num_waves = block_n // 16
    ds_plus_dq_elems = block_m * block_n + num_waves * 256 * 2
    scratch_elems = max(four_slot_elems, ds_plus_dq_elems)
    return (kt_elems + scratch_elems) * 2


def pick_bwd_fused_tiles(
    head_dim_qk: int,
    head_dim_v: int,
) -> Tuple[int, int, int]:
    """Return ``(block_n, block_m, waves_per_eu)`` for Milestone 3B fused 5-GEMM."""
    d_qk_pad = _pad_hdim(head_dim_qk)
    d_v_pad = _pad_hdim(head_dim_v)
    if d_qk_pad <= 64 and d_v_pad <= 64:
        # 32.0 KB LDS, 0 VGPR spills -> 3 WGs/WGP x 8 waves = 6 waves/SIMD.
        return 128, 32, 2
    # D <= 128: 64.0 KB LDS -> 2 WGs/WGP x 8 waves = 4 waves/SIMD.
    return 128, 32, 2


def build_bwd_fused_gfx1201_module(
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
    waves_per_eu: int = 2,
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
    """Build FlyDSL register-resident fused KV-outer 5-GEMM backward kernel."""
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
        daz = False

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

    NUM_Q_CHUNKS = BLOCK_M * TPR_QK
    NUM_BATCHES_Q = (NUM_Q_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    Q_NEEDS_GUARD = NUM_BATCHES_Q * BLOCK_SIZE != NUM_Q_CHUNKS

    NUM_DO_CHUNKS = BLOCK_M * TPR_V
    NUM_BATCHES_DO = (NUM_DO_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    DO_NEEDS_GUARD = NUM_BATCHES_DO * BLOCK_SIZE != NUM_DO_CHUNKS

    # Zero-padding XOR-swizzled LDS layout:
    #   [0 .. KT_SIZE):           K_T[D_qk_pad, BN]  (resident across entire WG)
    #   [SCRATCH .. TOTAL):       Phase A: Q[BM, D_qk] + Q_T[D_qk, BM] + dO[BM, D_v] + dO_T[D_v, BM]
    #                             Phase B: dS[BM, BN]  + dQ_stage[NUM_WAVES, 16, 16] (f32)
    KT_STRIDE = BLOCK_N
    KT_STRIDE_I32 = KT_STRIDE // 2
    Q_STRIDE = HEAD_DIM_QK_PAD
    QT_STRIDE = BLOCK_M
    QT_STRIDE_I32 = QT_STRIDE // 2
    DO_STRIDE = HEAD_DIM_V_PAD
    DOT_STRIDE = BLOCK_M
    DOT_STRIDE_I32 = DOT_STRIDE // 2
    DS_STRIDE = BLOCK_N
    DS_STRIDE_I32 = DS_STRIDE // 2

    KT_SWZ = _swz_pow2(BLOCK_N // VEC_WIDTH)
    Q_SWZ = _swz_pow2(TPR_QK)
    QT_SWZ = _swz_pow2(BLOCK_M // VEC_WIDTH)
    DO_SWZ = _swz_pow2(TPR_V)
    DOT_SWZ = _swz_pow2(BLOCK_M // VEC_WIDTH)
    DS_SWZ = _swz_pow2(BLOCK_N // VEC_WIDTH)

    LDS_KT_BASE = 0
    LDS_KT_BASE_I32 = 0
    LDS_KT_SIZE = HEAD_DIM_QK_PAD * KT_STRIDE

    LDS_SCRATCH_BASE = LDS_KT_SIZE
    LDS_Q_BASE = LDS_SCRATCH_BASE
    LDS_Q_SIZE = BLOCK_M * Q_STRIDE
    LDS_QT_BASE = LDS_Q_BASE + LDS_Q_SIZE
    LDS_QT_BASE_I32 = LDS_QT_BASE // 2
    LDS_QT_SIZE = HEAD_DIM_QK_PAD * QT_STRIDE
    LDS_DO_BASE = LDS_QT_BASE + LDS_QT_SIZE
    LDS_DO_SIZE = BLOCK_M * DO_STRIDE
    LDS_DOT_BASE = LDS_DO_BASE + LDS_DO_SIZE
    LDS_DOT_BASE_I32 = LDS_DOT_BASE // 2
    LDS_DOT_SIZE = HEAD_DIM_V_PAD * DOT_STRIDE
    LDS_FOUR_SLOT_SIZE = LDS_Q_SIZE + LDS_QT_SIZE + LDS_DO_SIZE + LDS_DOT_SIZE

    LDS_DS_BASE = LDS_SCRATCH_BASE
    LDS_DS_BASE_I32 = LDS_DS_BASE // 2
    LDS_DS_SIZE = BLOCK_M * DS_STRIDE
    LDS_DQ_STAGE_BASE_F32 = (LDS_DS_BASE + LDS_DS_SIZE) // 2
    LDS_DS_PLUS_DQ_SIZE = LDS_DS_SIZE + NUM_WAVES * 256 * 2

    LDS_SCRATCH_SIZE = max(LDS_FOUR_SLOT_SIZE, LDS_DS_PLUS_DQ_SIZE)
    LDS_TOTAL_ELEMS = LDS_KT_SIZE + LDS_SCRATCH_SIZE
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
                    fx.add_offset(elem_ptr, base_idx),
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
        tid_i32 = fx.Int32(tid)
        wave_id_i32 = fx.Int32(
            rocdl.readfirstlane(fx.Int32.ir_type, tid_i32 >> fx.Int32(5))
        )
        wave_id = fx.Int64(wave_id_i32)
        lane_i32 = tid_i32 & fx.Int32(WARP_SIZE - 1)
        lane16_i32 = lane_i32 & fx.Int32(15)
        klane_i32 = lane_i32 >> fx.Int32(4)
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
            q_seq_end = fx.Int64(fx.ptr_load(cu_q_ptr + (batch_idx + fx.Int64(1))))
            seq_phys_q_i64 = q_seq_end - q_seq_start
            if const_expr(HAS_SU_Q):
                raw_sq = fx.Int64(fx.ptr_load(su_q_ptr + batch_idx))
                nn_sq = (raw_sq > fx.Int64(0)).select(raw_sq, fx.Int64(0))
                seq_len_q_i64 = (nn_sq < seq_phys_q_i64).select(nn_sq, seq_phys_q_i64)
            else:
                seq_len_q_i64 = seq_phys_q_i64
        else:
            q_seq_start = fx.Int64(0)
            if const_expr(HAS_SU_Q):
                raw_sq = fx.Int64(fx.ptr_load(su_q_ptr + batch_idx))
                nn_sq = (raw_sq > fx.Int64(0)).select(raw_sq, fx.Int64(0))
                seq_len_q_i64 = (nn_sq < max_sq_i64).select(nn_sq, max_sq_i64)
            else:
                seq_len_q_i64 = max_sq_i64

        if const_expr(HAS_CU_K):
            k_seq_start = fx.Int64(fx.ptr_load(cu_k_ptr + batch_idx))
            k_seq_end = fx.Int64(fx.ptr_load(cu_k_ptr + (batch_idx + fx.Int64(1))))
            seq_phys_kv_i64 = k_seq_end - k_seq_start
            if const_expr(HAS_SU_K):
                raw_sk = fx.Int64(fx.ptr_load(su_k_ptr + batch_idx))
                nn_sk = (raw_sk > fx.Int64(0)).select(raw_sk, fx.Int64(0))
                seq_len_kv_i64 = (nn_sk < seq_phys_kv_i64).select(nn_sk, seq_phys_kv_i64)
            else:
                seq_len_kv_i64 = seq_phys_kv_i64
        else:
            k_seq_start = fx.Int64(0)
            seq_phys_kv_i64 = max_skv_i64
            if const_expr(HAS_SU_K):
                raw_sk = fx.Int64(fx.ptr_load(su_k_ptr + batch_idx))
                nn_sk = (raw_sk > fx.Int64(0)).select(raw_sk, fx.Int64(0))
                seq_len_kv_i64 = (nn_sk < max_skv_i64).select(nn_sk, max_skv_i64)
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

            kv_row_i32 = fx.Int32(kv_start + wave_kv_offset) + lane16_i32
            kv_in_bounds = kv_row_i32 < seq_len_kv_i32
            kv_row_safe = kv_in_bounds.select(fx.Int64(kv_row_i32), fx.Int64(0))

            c_shuf_1 = fx.Int32(1)
            c_w32 = fx.Int32(WARP_SIZE)
            is_odd_i32 = tid_i32 & fx.Int32(1)
            is_odd_lane = (lane_i32 & c_shuf_1) != fx.Int32(0)
            d_half_off = is_odd_lane.select(fx.Int32(4), fx.Int32(0))
            klane_off_i32 = klane_i32 * fx.Int32(8)

            def _transpose_2x8_to_lds_swz(
                vec, d_base_i32, col_pair_i32, t_base_i32, t_stride_i32, swz_p2
            ):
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
                w0 = fx.Int32(rocdl.perm_b32(od0, ev0, fx.Int32(0x05040100)))
                w1 = fx.Int32(rocdl.perm_b32(od0, ev0, fx.Int32(0x07060302)))
                w2 = fx.Int32(rocdl.perm_b32(od1, ev1, fx.Int32(0x05040100)))
                w3 = fx.Int32(rocdl.perm_b32(od1, ev1, fx.Int32(0x07060302)))
                ws = (w0, w1, w2, w3)
                for k in range_constexpr(4):
                    dr = d_base_i32 + fx.Int32(k)
                    swz = _swz_bits(dr, swz_p2)
                    off = (
                        fx.Int32(t_base_i32)
                        + dr * fx.Int32(t_stride_i32)
                        + (col_pair_i32 ^ (swz << fx.Int32(2)))
                    )
                    fx.ptr_store(ws[k], lds_i32_ptr + off)

            # ---- Prologue: Load K & V into per-wave VGPRs AND transpose K -> K_T in LDS ----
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

            kv_pair_kt = wave_id_i32 * fx.Int32(8) + (lane16_i32 >> fx.Int32(1))
            k_reg_packs = []
            for ks in range_constexpr(K_STEPS_QK):
                col = fx.Int32(ks * WMMA_K) + klane_off_i32
                ok = kv_in_bounds
                if const_expr(CHECK_HDIM_QK_OOB and (ks + 1) * WMMA_K > HEAD_DIM_QK):
                    ok = ok & (col < fx.Int32(HEAD_DIM_QK))
                off = ok.select(
                    kv_row_safe * stride_ks + fx.Int64(col), k_max_elems
                )
                kv_vec = _load_global_v8(k_buf_ptr, off)
                k_reg_packs.append(kv_vec)
                _transpose_2x8_to_lds_swz(
                    kv_vec,
                    col + d_half_off,
                    kv_pair_kt,
                    LDS_KT_BASE_I32,
                    KT_STRIDE_I32,
                    KT_SWZ,
                )

            v_reg_packs = []
            for ks in range_constexpr(K_STEPS_V):
                col = fx.Int32(ks * WMMA_K) + klane_off_i32
                ok = kv_in_bounds
                if const_expr(CHECK_HDIM_V_OOB and (ks + 1) * WMMA_K > HEAD_DIM_V):
                    ok = ok & (col < fx.Int32(HEAD_DIM_V))
                off = ok.select(
                    kv_row_safe * stride_vs + fx.Int64(col), v_max_elems
                )
                v_reg_packs.append(_load_global_v8(v_buf_ptr, off))

            # K_T is now ready in LDS for the entire workgroup lifetime.
            _lds_barrier()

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
            q_tile_max_i32 = fx.Int32(q_tile_max)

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
            kv_idx_arg = (
                kv_mod_idx_clamped
                if const_expr(NUM_AUX_TENSORS > 0)
                else kv_row_i32
            )

            wave_kv_start_i32 = fx.Int32(kv_start + wave_kv_offset)
            wave_kv_last_i32 = wave_kv_start_i32 + fx.Int32(WMMA_M - 1)

            # Swizzle bits for lane16 (invariant across all 16-aligned subtiles ms/dc/dq_w_m!)
            q_lane_swz = _swz_bits(lane16_i32, Q_SWZ)
            qt_lane_swz = _swz_bits(lane16_i32, QT_SWZ)
            do_lane_swz = _swz_bits(lane16_i32, DO_SWZ)
            dot_lane_swz = _swz_bits(lane16_i32, DOT_SWZ)
            kt_lane_swz = _swz_bits(lane16_i32, KT_SWZ)
            ds_lane_swz = _swz_bits(lane16_i32, DS_SWZ)

            q_row_base = fx.Int32(LDS_Q_BASE) + lane16_i32 * fx.Int32(Q_STRIDE)
            do_row_base = fx.Int32(LDS_DO_BASE) + lane16_i32 * fx.Int32(DO_STRIDE)
            qt_row_base = fx.Int32(LDS_QT_BASE) + lane16_i32 * fx.Int32(QT_STRIDE)
            dot_row_base = fx.Int32(LDS_DOT_BASE) + lane16_i32 * fx.Int32(DOT_STRIDE)
            kt_row_base = fx.Int32(LDS_KT_BASE) + lane16_i32 * fx.Int32(KT_STRIDE)

            # Wave assignment for GEMM 5 (uniform per wave via readfirstlane wave_id_i32!)
            dq_w_m_i32 = wave_id_i32 // fx.Int32(WAVES_PER_M_SUB)
            dq_w_d_i32 = wave_id_i32 % fx.Int32(WAVES_PER_M_SUB)
            ds_row_base = fx.Int32(LDS_DS_BASE) + (
                dq_w_m_i32 * fx.Int32(WMMA_M) + lane16_i32
            ) * fx.Int32(DS_STRIDE)
            dq_stage_wave_base = fx.Int32(LDS_DQ_STAGE_BASE_F32) + wave_id_i32 * fx.Int32(
                256
            )
            dq_st_swz = (lane16_i32 >> fx.Int32(1)) & fx.Int32(3)

            def _store_pair_swz(
                vec,
                lc_i32,
                tpr,
                normal_base,
                normal_stride,
                normal_swz,
                t_base_i32,
                t_stride_i32,
                t_swz,
                needs_guard,
                num_chunks,
            ):
                pair_idx_i32 = lc_i32 >> fx.Int32(1)
                row_pair = pair_idx_i32 // fx.Int32(tpr)
                load_lane = pair_idx_i32 % fx.Int32(tpr)
                lds_r = row_pair * fx.Int32(2) + is_odd_i32
                n_swz = _swz_bits(lds_r, normal_swz)
                n_off = (
                    fx.Int32(normal_base)
                    + lds_r * fx.Int32(normal_stride)
                    + ((load_lane ^ n_swz) << fx.Int32(3))
                )
                d_base = load_lane * fx.Int32(VEC_WIDTH) + d_half_off
                if const_expr(needs_guard):
                    if lc_i32 < fx.Int32(num_chunks):
                        lds_store(n_off, vec)
                        _transpose_2x8_to_lds_swz(
                            vec, d_base, row_pair, t_base_i32, t_stride_i32, t_swz
                        )
                else:
                    lds_store(n_off, vec)
                    _transpose_2x8_to_lds_swz(
                        vec, d_base, row_pair, t_base_i32, t_stride_i32, t_swz
                    )

            num_q_active_tiles = (
                (q_tile_max - q_tile_min_clamped) + fx.Int64(BLOCK_M - 1)
            ) // fx.Int64(BLOCK_M)
            has_active_q = num_q_active_tiles > fx.Int64(0)
            safe_num_q_i32 = has_active_q.select(
                fx.Int32(num_q_active_tiles), fx.Int32(1)
            )
            kv_rot_off_i32 = fx.Int32(kv_tile_idx) % safe_num_q_i32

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
                    lse_head_off = q_head_idx * stride_lse_h + q_seq_start * stride_lse_s
                    d_head_off = q_head_idx * fx.Int64(total_q_tokens) + q_seq_start
                    dqa_head_off = q_seq_start * stride_dqas + q_head_idx * stride_dqah
                else:
                    q_bh_off_raw = batch_idx * stride_qb + q_head_idx * stride_qh
                    do_bh_off_raw = batch_idx * stride_dob + q_head_idx * stride_doh
                    lse_head_off = batch_idx * stride_lse_b + q_head_idx * stride_lse_h
                    d_head_off = (batch_idx * num_heads_q_i64 + q_head_idx) * fx.Int64(
                        total_q_tokens
                    )
                    dqa_head_off = batch_idx * stride_dqab + q_head_idx * stride_dqah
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
                lse_head_ptr = fx.add_offset(
                    lse_ptr, has_q.select(lse_head_off, fx.Int64(0))
                )
                d_head_ptr = fx.add_offset(
                    d_ptr, has_q.select(d_head_off, fx.Int64(0))
                )
                dqa_head_ptr = fx.add_offset(
                    dqa_ptr, has_q.select(dqa_head_off, fx.Int64(0))
                )

                q_max_elems_i32 = fx.Int32(q_max_elems)
                do_max_elems_i32 = fx.Int32(do_max_elems)
                stride_qs_i32 = fx.Int32(stride_qs)
                stride_dos_i32 = fx.Int32(stride_dos)

                def coop_load_q_pair(q_tile_start_i32):
                    vecs = []
                    for bi in range_constexpr(NUM_BATCHES_Q):
                        lc = tid_i32 + fx.Int32(bi * BLOCK_SIZE)
                        pair_idx = lc >> fx.Int32(1)
                        r_pair = pair_idx // fx.Int32(TPR_QK)
                        l_lane = pair_idx % fx.Int32(TPR_QK)
                        lds_r = r_pair * fx.Int32(2) + is_odd_i32
                        lds_c = l_lane * fx.Int32(VEC_WIDTH)
                        g_r = q_tile_start_i32 + lds_r
                        ok = g_r < q_tile_max_i32
                        if const_expr(Q_NEEDS_GUARD):
                            ok = ok & (lc < fx.Int32(NUM_Q_CHUNKS))
                        if const_expr(CHECK_HDIM_QK_OOB):
                            ok = ok & (lds_c < fx.Int32(HEAD_DIM_QK))
                        off = ok.select(g_r * stride_qs_i32 + lds_c, q_max_elems_i32)
                        vecs.append(_load_global_v8(q_buf_ptr, off))
                    return vecs

                def coop_load_do_pair(q_tile_start_i32):
                    vecs = []
                    for bi in range_constexpr(NUM_BATCHES_DO):
                        lc = tid_i32 + fx.Int32(bi * BLOCK_SIZE)
                        pair_idx = lc >> fx.Int32(1)
                        r_pair = pair_idx // fx.Int32(TPR_V)
                        l_lane = pair_idx % fx.Int32(TPR_V)
                        lds_r = r_pair * fx.Int32(2) + is_odd_i32
                        lds_c = l_lane * fx.Int32(VEC_WIDTH)
                        g_r = q_tile_start_i32 + lds_r
                        ok = g_r < q_tile_max_i32
                        if const_expr(DO_NEEDS_GUARD):
                            ok = ok & (lc < fx.Int32(NUM_DO_CHUNKS))
                        if const_expr(CHECK_HDIM_V_OOB):
                            ok = ok & (lds_c < fx.Int32(HEAD_DIM_V))
                        off = ok.select(g_r * stride_dos_i32 + lds_c, do_max_elems_i32)
                        vecs.append(_load_global_v8(do_buf_ptr, off))
                    return vecs

                def _store_q_do_to_lds(q_vecs_in, do_vecs_in):
                    for bi in range_constexpr(NUM_BATCHES_Q):
                        _store_pair_swz(
                            q_vecs_in[bi],
                            tid_i32 + fx.Int32(bi * BLOCK_SIZE),
                            TPR_QK,
                            LDS_Q_BASE,
                            Q_STRIDE,
                            Q_SWZ,
                            LDS_QT_BASE_I32,
                            QT_STRIDE_I32,
                            QT_SWZ,
                            Q_NEEDS_GUARD,
                            NUM_Q_CHUNKS,
                        )
                    rocdl.sched_barrier(0)
                    for bi in range_constexpr(NUM_BATCHES_DO):
                        _store_pair_swz(
                            do_vecs_in[bi],
                            tid_i32 + fx.Int32(bi * BLOCK_SIZE),
                            TPR_V,
                            LDS_DO_BASE,
                            DO_STRIDE,
                            DO_SWZ,
                            LDS_DOT_BASE_I32,
                            DOT_STRIDE_I32,
                            DOT_SWZ,
                            DO_NEEDS_GUARD,
                            NUM_DO_CHUNKS,
                        )

                q_init = [g_st[i] for i in range_constexpr(D_QK_CHUNKS + D_V_CHUNKS)]
                q_res = q_init
                for q_iter, q_st in range(
                    fx.Int64(0), num_q_active_tiles, fx.Int64(1), init=q_init
                ):
                    raw_qi = fx.Int32(q_iter) + kv_rot_off_i32
                    rot_qi = (raw_qi >= safe_num_q_i32).select(
                        raw_qi - safe_num_q_i32, raw_qi
                    )
                    q_start_i32 = fx.Int32(q_tile_min_clamped) + rot_qi * fx.Int32(
                        BLOCK_M
                    )
                    dk_accs = [q_st[i] for i in range_constexpr(D_QK_CHUNKS)]
                    dv_accs = [
                        q_st[D_QK_CHUNKS + i] for i in range_constexpr(D_V_CHUNKS)
                    ]

                    # 1. Stage Q, Q_T, dO, dO_T ONCE into XOR-swizzled scratch LDS.
                    q_vecs = coop_load_q_pair(q_start_i32)
                    do_vecs = coop_load_do_pair(q_start_i32)
                    _store_q_do_to_lds(q_vecs, do_vecs)
                    _lds_barrier()  # Barrier #1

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

                    ds_packs = [c_zero_v8half for _ in range_constexpr(M_SUB_TILES)]
                    if wave_active:
                        # 2. GEMM 1: S^T = K @ Q^T (software-pipelined XOR-swizzled Q LDS loads)
                        s_accs = [c_zero_v8f32 for _ in range_constexpr(M_SUB_TILES)]
                        cur_q = [
                            Vec(
                                lds_load(
                                    q_row_base
                                    + fx.Int32(ms * WMMA_M * Q_STRIDE)
                                    + ((klane_i32 ^ q_lane_swz) << fx.Int32(3)),
                                    8,
                                )
                            )
                            for ms in range_constexpr(M_SUB_TILES)
                        ]
                        for ks in range_constexpr(K_STEPS_QK):
                            has_next_k = const_expr(ks + 1 < K_STEPS_QK)
                            if const_expr(has_next_k):
                                next_c = fx.Int32((ks + 1) * 2) + klane_i32
                                next_col_off = (next_c ^ q_lane_swz) << fx.Int32(3)
                                next_q = [
                                    Vec(
                                        lds_load(
                                            q_row_base
                                            + fx.Int32(ms * WMMA_M * Q_STRIDE)
                                            + next_col_off,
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

                        # 3. Recompute P^T in registers (direct L0/L1-cached LSE load, 0 LDS bytes!)
                        p_vals = [c_zero_f for _ in range_constexpr(M_SUB_TILES * 8)]
                        valid_flags = []
                        th_vals = []
                        s_pre_vals = []
                        p_packs = [c_zero_v8half for _ in range_constexpr(M_SUB_TILES)]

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
                                        q_idx_i32 = (
                                            q_start_i32
                                            + fx.Int32(ms * 16 + r)
                                            + klane_off_i32
                                        )
                                        raw_lse = fx.Float32(
                                            fx.ptr_load(
                                                lse_head_ptr
                                                + fx.Int64(q_idx_i32) * stride_lse_s
                                            )
                                        )
                                        lse_bits = raw_lse.bitcast(fx.Int32)
                                        lse_nonfin = (
                                            lse_bits & fx.Int32(0x7F800000)
                                        ) == fx.Int32(0x7F800000)
                                        neg_lse_l2 = lse_nonfin.select(
                                            c_neg_large, c_zero_f - raw_lse * c_log2e
                                        )
                                        s_raw = Vec(s_accs[ms])[r]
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
                                        q_idx_i32 = (
                                            q_start_i32
                                            + fx.Int32(ms * 16 + r)
                                            + klane_off_i32
                                        )
                                        in_q = q_idx_i32 < seq_len_q_i32
                                        q_safe = in_q.select(
                                            fx.Int64(q_idx_i32), fx.Int64(0)
                                        )
                                        raw_lse = in_q.select(
                                            fx.Float32(
                                                fx.ptr_load(
                                                    lse_head_ptr + q_safe * stride_lse_s
                                                )
                                            ),
                                            c_neg_large,
                                        )
                                        lse_bits = raw_lse.bitcast(fx.Int32)
                                        lse_nonfin = (
                                            lse_bits & fx.Int32(0x7F800000)
                                        ) == fx.Int32(0x7F800000)
                                        neg_lse_l2 = (in_q & (~lse_nonfin)).select(
                                            c_zero_f - raw_lse * c_log2e, c_neg_large
                                        )
                                        oob = (~in_q) | (kv_row_i32 >= seq_len_kv_i32)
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
                                        s_raw = Vec(s_accs[ms])[r]
                                        raw_arg = fx.math.fma(
                                            s_raw, sm_scale_log2, neg_lse_l2
                                        )
                                        p_v = oob.select(
                                            c_zero_f,
                                            fx.exp2(raw_arg, fastmath="fast"),
                                        )
                                        p_vals_bd.append(p_v)
                                p_vals = p_vals_bd
                        else:
                            p_vals_g = []
                            for ms in range_constexpr(M_SUB_TILES):
                                for r in range_constexpr(8):
                                    q_idx_i32 = (
                                        q_start_i32
                                        + fx.Int32(ms * 16 + r)
                                        + klane_off_i32
                                    )
                                    in_q = q_idx_i32 < seq_len_q_i32
                                    q_safe = in_q.select(
                                        fx.Int64(q_idx_i32), fx.Int64(0)
                                    )
                                    raw_lse = in_q.select(
                                        fx.Float32(
                                            fx.ptr_load(
                                                lse_head_ptr + q_safe * stride_lse_s
                                            )
                                        ),
                                        c_neg_large,
                                    )
                                    lse_bits = raw_lse.bitcast(fx.Int32)
                                    lse_nonfin = (
                                        lse_bits & fx.Int32(0x7F800000)
                                    ) == fx.Int32(0x7F800000)
                                    lse_val = (in_q & (~lse_nonfin)).select(
                                        raw_lse, c_neg_large
                                    )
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
                                        th = (x_sc >= c_zero_f).select(
                                            abs_th, c_zero_f - abs_th
                                        )
                                        s_eff = th * softcap_val
                                        th_vals.append(th)
                                    elif const_expr(HAS_SCORE_MOD):
                                        s_eff = s_mod_clean
                                    oob = (~in_q) | (kv_row_i32 >= seq_len_kv_i32)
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
                                            s_raw,
                                            sm_scale_log2,
                                            c_zero_f - lse_val * c_log2e,
                                        )
                                    safe_arg = valid.select(raw_arg, c_neg_large)
                                    p_v = valid.select(
                                        fx.exp2(safe_arg, fastmath="fast"), c_zero_f
                                    )
                                    p_vals_g.append(p_v)
                                    valid_flags.append(valid)
                            p_vals = p_vals_g

                        # 4. GEMM 2: dV += P^T @ dO (2-deep prefetched XOR-swizzled dO_T;
                        # pack p_cur per ms underneath initial ds_load_b128s -> saves 8 VGPRs!)
                        dv_tmp = list(dv_accs)
                        for ms in range_constexpr(M_SUB_TILES):
                            dot_ms_base = dot_row_base + (
                                ((fx.Int32(ms * 2) + klane_i32) ^ dot_lane_swz)
                                << fx.Int32(3)
                            )
                            dot_buf = [
                                Vec(
                                    lds_load(
                                        dot_ms_base
                                        + fx.Int32(dc * WMMA_N * DOT_STRIDE),
                                        8,
                                    )
                                )
                                for dc in range_constexpr(min(2, D_V_CHUNKS))
                            ]
                            p_cur = _pack_half_v8(
                                [p_vals[ms * 8 + r] for r in range_constexpr(8)]
                            )
                            for dc in range_constexpr(D_V_CHUNKS):
                                dv_tmp[dc] = wmma_acc(
                                    dot_buf[dc % 2], p_cur, dv_tmp[dc]
                                )
                                if const_expr(dc + 2 < D_V_CHUNKS):
                                    dot_buf[dc % 2] = Vec(
                                        lds_load(
                                            dot_ms_base
                                            + fx.Int32((dc + 2) * WMMA_N * DOT_STRIDE),
                                            8,
                                        )
                                    )
                                if const_expr((dc % 2) == 1 or dc + 1 == D_V_CHUNKS):
                                    rocdl.sched_barrier(0)
                        dv_accs = dv_tmp

                        # 5. GEMM 3: dP^T = V @ dO^T (pipelined XOR-swizzled dO LDS loads)
                        dp_accs = [c_zero_v8f32 for _ in range_constexpr(M_SUB_TILES)]
                        cur_do = [
                            Vec(
                                lds_load(
                                    do_row_base
                                    + fx.Int32(ms * WMMA_M * DO_STRIDE)
                                    + ((klane_i32 ^ do_lane_swz) << fx.Int32(3)),
                                    8,
                                )
                            )
                            for ms in range_constexpr(M_SUB_TILES)
                        ]
                        for ks in range_constexpr(K_STEPS_V):
                            has_next_k = const_expr(ks + 1 < K_STEPS_V)
                            if const_expr(has_next_k):
                                next_c = fx.Int32((ks + 1) * 2) + klane_i32
                                next_col_off = (next_c ^ do_lane_swz) << fx.Int32(3)
                                next_do = [
                                    Vec(
                                        lds_load(
                                            do_row_base
                                            + fx.Int32(ms * WMMA_M * DO_STRIDE)
                                            + next_col_off,
                                            8,
                                        )
                                    )
                                    for ms in range_constexpr(M_SUB_TILES)
                                ]
                            v_pack = v_reg_packs[ks]
                            for ms in range_constexpr(M_SUB_TILES):
                                dp_accs[ms] = wmma_acc(cur_do[ms], v_pack, dp_accs[ms])
                            rocdl.sched_barrier(0)
                            if const_expr(has_next_k):
                                cur_do = next_do

                        # 6. Compute dS^T = P^T * (dP^T - D) (direct L0/L1-cached D load)
                        ds_packs_active = []
                        for ms in range_constexpr(M_SUB_TILES):
                            ds_slice = []
                            for r in range_constexpr(8):
                                idx = ms * 8 + r
                                q_idx_i32 = (
                                    q_start_i32
                                    + fx.Int32(ms * 16 + r)
                                    + klane_off_i32
                                )
                                in_q = q_idx_i32 < seq_len_q_i32
                                q_safe = in_q.select(fx.Int64(q_idx_i32), fx.Int64(0))
                                d_val = in_q.select(
                                    fx.Float32(fx.ptr_load(d_head_ptr + q_safe)),
                                    c_zero_f,
                                )
                                dp_v = Vec(dp_accs[ms])[r]
                                ds_v = p_vals[idx] * (dp_v - d_val)
                                if const_expr(HAS_SOFTCAP):
                                    th_v = th_vals[idx]
                                    ds_v = ds_v * (c_one_f - th_v * th_v)
                                if const_expr(HAS_SCORE_MOD_BWD):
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
                            ds_packs_active.append(_pack_half_v8(ds_slice))
                        ds_packs = ds_packs_active

                        # 7. GEMM 4: dK += dS^T @ Q (2-deep prefetched XOR-swizzled Q_T)
                        dk_tmp = list(dk_accs)
                        for ms in range_constexpr(M_SUB_TILES):
                            ds_cur = ds_packs[ms]
                            qt_ms_base = qt_row_base + (
                                ((fx.Int32(ms * 2) + klane_i32) ^ qt_lane_swz)
                                << fx.Int32(3)
                            )
                            qt_buf = [
                                Vec(
                                    lds_load(
                                        qt_ms_base + fx.Int32(dc * WMMA_N * QT_STRIDE),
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
                                            qt_ms_base
                                            + fx.Int32((dc + 2) * WMMA_N * QT_STRIDE),
                                            8,
                                        )
                                    )
                                if const_expr((dc % 2) == 1 or dc + 1 == D_QK_CHUNKS):
                                    rocdl.sched_barrier(0)
                        dk_accs = dk_tmp

                    # 8. Transpose-store dS^T -> XOR-swizzled dS[BM, BN] in scratch LDS.
                    _lds_barrier()  # Barrier #2: all waves done reading Q_T/dO_T/Q/dO
                    for ms in range_constexpr(M_SUB_TILES):
                        q_row0 = fx.Int32(ms * 16) + klane_off_i32 + d_half_off
                        _transpose_2x8_to_lds_swz(
                            ds_packs[ms],
                            q_row0,
                            kv_pair_kt,
                            LDS_DS_BASE_I32,
                            DS_STRIDE_I32,
                            DS_SWZ,
                        )
                    _lds_barrier()  # Barrier #3: dS ready for GEMM 5

                    # 9. GEMM 5: dQ_tile = dS @ K_T + intra-wave coalesced FP32 atomic_add
                    dq_q_tile_base = q_start_i32 + dq_w_m_i32 * fx.Int32(WMMA_M)

                    def _emit_coalesced_dq_atomics(dq_acc_v, dc_idx_i32_val):
                        # Store wave's 16x16 FP32 tile via 2 bank-conflict-free ds_store_b128s.
                        st_row_base = dq_stage_wave_base + lane16_i32 * fx.Int32(16)
                        for rg in range_constexpr(2):
                            ch = (klane_i32 << fx.Int32(1)) + fx.Int32(rg)
                            swz_ch = ch ^ dq_st_swz
                            v4 = Vec.from_elements(
                                [dq_acc_v[rg * 4 + j] for j in range_constexpr(4)],
                                fx.Float32,
                            )
                            fx.make_view(
                                lds_f32_ptr + (st_row_base + (swz_ch << fx.Int32(2))),
                                fx.make_layout(4, 1),
                            ).store(v4)
                        rocdl.s_wait_dscnt(0)

                        # Lanes 0..15 / 16..31 issue 16-wide coalesced FP32 atomics along D!
                        d_col_i32 = dc_idx_i32_val * fx.Int32(WMMA_N) + lane16_i32
                        col_ok = (
                            d_col_i32 < fx.Int32(HEAD_DIM_QK)
                            if const_expr(CHECK_HDIM_QK_OOB)
                            else True
                        )
                        dqa_col_ptr = fx.add_offset(dqa_head_ptr, fx.Int64(d_col_i32))
                        for rp in range(fx.Int32(0), fx.Int32(8), fx.Int32(1)):
                            rp_i32 = fx.Int32(rp)
                            local_r = (rp_i32 << fx.Int32(1)) + klane_i32
                            q_r = dq_q_tile_base + local_r
                            swz_col = lane16_i32 ^ (
                                (rp_i32 & fx.Int32(3)) << fx.Int32(2)
                            )
                            val = fx.Float32(
                                fx.ptr_load(
                                    lds_f32_ptr
                                    + (
                                        dq_stage_wave_base
                                        + (local_r << fx.Int32(4))
                                        + swz_col
                                    )
                                )
                            )
                            if (q_r < seq_len_q_i32) & col_ok & (val != c_zero_f):
                                fx.atomic_add(
                                    dqa_col_ptr + fx.Int64(q_r) * stride_dqas,
                                    val,
                                    syncscope=fx.rocdl.SyncScope.Agent,
                                )

                    if dq_q_tile_base < seq_len_q_i32:
                        def _run_dq_dc(dc_idx_i32):
                            kt_dc_base = kt_row_base + dc_idx_i32 * fx.Int32(
                                WMMA_N * KT_STRIDE
                            )
                            dq_acc = c_zero_v8f32
                            ds_c0 = klane_i32 ^ ds_lane_swz
                            kt_c0 = klane_i32 ^ kt_lane_swz
                            cur_ds = Vec(
                                lds_load(ds_row_base + (ds_c0 << fx.Int32(3)), 8)
                            )
                            cur_kt = Vec(
                                lds_load(kt_dc_base + (kt_c0 << fx.Int32(3)), 8)
                            )
                            for ns in range_constexpr(N_SUB_TILES):
                                has_next_n = const_expr(ns + 1 < N_SUB_TILES)
                                if const_expr(has_next_n):
                                    nc = fx.Int32((ns + 1) * 2) + klane_i32
                                    next_ds = Vec(
                                        lds_load(
                                            ds_row_base
                                            + ((nc ^ ds_lane_swz) << fx.Int32(3)),
                                            8,
                                        )
                                    )
                                    next_kt = Vec(
                                        lds_load(
                                            kt_dc_base
                                            + ((nc ^ kt_lane_swz) << fx.Int32(3)),
                                            8,
                                        )
                                    )
                                dq_acc = wmma_acc(cur_kt, cur_ds, dq_acc)
                                rocdl.sched_barrier(0)
                                if const_expr(has_next_n):
                                    cur_ds = next_ds
                                    cur_kt = next_kt
                            _emit_coalesced_dq_atomics(dq_acc, dc_idx_i32)

                        if const_expr(DQ_DC_ITERS == 1):
                            dc_idx_i32 = dq_w_d_i32
                            if const_expr(DQ_DC_NEEDS_GUARD):
                                if dc_idx_i32 < fx.Int32(D_QK_CHUNKS):
                                    _run_dq_dc(dc_idx_i32)
                            else:
                                _run_dq_dc(dc_idx_i32)
                        else:
                            for dci in range(
                                fx.Int32(0), fx.Int32(DQ_DC_ITERS), fx.Int32(1)
                            ):
                                dc_idx_i32 = (
                                    fx.Int32(dci) * fx.Int32(WAVES_PER_M_SUB)
                                    + dq_w_d_i32
                                )
                                if const_expr(DQ_DC_NEEDS_GUARD):
                                    if dc_idx_i32 < fx.Int32(D_QK_CHUNKS):
                                        _run_dq_dc(dc_idx_i32)
                                else:
                                    _run_dq_dc(dc_idx_i32)

                    _lds_barrier()  # Barrier #4: done reading dS before next Q-tile writes scratch
                    q_res = yield dk_accs + dv_accs

                g_state = yield q_res

            # ---- Epilogue: scale dK by sm_scale and store dK, dV ----
            scale_vec = Vec.from_elements([sm_scale], fx.Float32).broadcast_to(8)
            kv_row_ep = fx.Int64(kv_row_i32)
            if kv_row_ep < seq_phys_kv_i64:
                kv_in_bounds_ep = kv_row_i32 < seq_len_kv_i32
                if const_expr(HAS_CU_K):
                    dk_row_base = (
                        (k_seq_start + kv_row_ep) * stride_dks
                        + kv_head_idx * stride_dkh
                    )
                    dv_row_base = (
                        (k_seq_start + kv_row_ep) * stride_dvs
                        + kv_head_idx * stride_dvh
                    )
                else:
                    dk_row_base = (
                        batch_idx * stride_dkb
                        + kv_row_ep * stride_dks
                        + kv_head_idx * stride_dkh
                    )
                    dv_row_base = (
                        batch_idx * stride_dvb
                        + kv_row_ep * stride_dvs
                        + kv_head_idx * stride_dvh
                    )
                for dc in range_constexpr(D_QK_CHUNKS):
                    d_col = fx.Int64(dc * WMMA_N) + fx.Int64(klane_i32) * fx.Int64(8)
                    dk_scaled = Vec(g_state[dc] * scale_vec).to(elem_dtype)
                    dk_out_v = kv_in_bounds_ep.select(dk_scaled, c_zero_v8half)
                    if const_expr(
                        CHECK_HDIM_QK_OOB and (dc + 1) * WMMA_N > HEAD_DIM_QK
                    ):
                        if klane_i32 == fx.Int32(0):
                            _store_global_v8_half(
                                dk_elem_ptr, dk_row_base + d_col, dk_out_v
                            )
                    else:
                        _store_global_v8_half(
                            dk_elem_ptr, dk_row_base + d_col, dk_out_v
                        )
                for dc in range_constexpr(D_V_CHUNKS):
                    d_col = fx.Int64(dc * WMMA_N) + fx.Int64(klane_i32) * fx.Int64(8)
                    dv_cast = Vec(g_state[D_QK_CHUNKS + dc]).to(elem_dtype)
                    dv_out_v = kv_in_bounds_ep.select(dv_cast, c_zero_v8half)
                    if const_expr(
                        CHECK_HDIM_V_OOB and (dc + 1) * WMMA_N > HEAD_DIM_V
                    ):
                        if klane_i32 == fx.Int32(0):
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
        passthrough_entries = (
            [
                ["denormal-fp-math-f32", "preserve-sign,preserve-sign"],
                ["no-nans-fp-math", "true"],
                ["unsafe-fp-math", "true"],
            ]
            if const_expr(daz)
            else None
        )
        kernel_attrs = {
            "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
            "rocdl.waves_per_eu": int(waves_per_eu),
            "passthrough": passthrough_entries,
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

    _launch._jit_fn = launch_bwd_fused
    return _launch


from ..cache_utils import register_lru_cache as _register_lru_cache


@_register_lru_cache(maxsize=64)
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
    from ..cache_utils import get_persistent_launcher

    spec_key = (
        head_dim_qk,
        head_dim_v,
        group_size,
        causal,
        dtype_str,
        has_window_left,
        has_window_right,
        has_softcap,
        block_n,
        block_m,
        waves_per_eu,
        has_cu_seqlens_q,
        has_cu_seqlens_k,
        has_seqused_q,
        has_seqused_k,
        score_mod,
        score_mod_bwd,
        mask_mod,
        aux_tensor_specs,
        aux_scalar_specs,
    )
    return get_persistent_launcher(
        kernel_family="fa4_bwd_fused",
        device_index=device_index,
        source_files=(__file__,),
        spec_key=spec_key,
        disk_cacheable=(score_mod is None and score_mod_bwd is None and mask_mod is None),
        builder_fn=lambda: build_bwd_fused_gfx1201_module(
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
        ),
    )
