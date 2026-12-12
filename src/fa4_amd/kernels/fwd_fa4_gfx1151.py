# SPDX-License-Identifier: MIT
"""Flash Attention 4 forward kernel for AMD RDNA 3.5 / Strix Halo (gfx1151 / Radeon 8060S).

Phase 1 + Phase 2 full BF16/FP16 inference kernel:
  - Wave32 16x16x16 BF16/FP16 WMMA -> FP32 accumulation.
  - Universal transposed bank-conflict-free V_T[d, kv] in LDS using adjacent-lane
    row-pair shuffle (``shuffle_xor(1, 32)``) + 128-bit ``ds_load_b128`` in GEMM2.
  - Decoupled ``HEAD_DIM_QK`` and ``HEAD_DIM_V`` supporting symmetric and
    asymmetric head dims (multiples of 8 up to 256: 64, 80, 96, 128, 192, 256, ...).
  - Zero-spill ``head_dim = 256`` mode via LDS-resident Q (``q_in_lds=True``) +
    shared K/V LDS arena (53.5 KB <= 64 KB).
  - Unified dense BSHD and packed varlen THD scheduler (``cu_seqlens_q/k``,
    ``seqused_q/k``) with zero-length sequence handling and exact per-sequence
    V# ``OOB_SELECT=3`` descriptors.
  - FlexAttention Python-traced ``score_mod`` / ``mask_mod`` (with ``aux_tensors``
    and ``aux_scalars``) + CSR ``block_sparse_tensors`` (``full_blocks`` +
    ``mask_blocks``).
  - Split-KV decode mode (``num_splits > 1`` and auto ``num_splits == 0``) chained
    into ``fwd_combine_gfx1201``.
  - GQA/MQA (with ``pack_gqa``), ``return_lse``, bottom-right causal
    cross-attention, sliding window ``(left, right)``, overflow-safe ``softcap``,
    ``learnable_sink``, FA4 conditional O-rescaling (``rescale_threshold``), and
    optional hybrid Horner polynomial ``exp2`` emulation (``ex2_emu_freq``).
"""

import math as host_math
from functools import lru_cache
from typing import Any, Callable, Optional, Tuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl.compiler.protocol import extract_to_ir_values
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..types import AuxTensorView, BlockSparseTensorsTorch, SeqlenInfoQK
from ._common import (
    GFX1151_LDS_CAPACITY_BYTES,
    LN2,
    LOG2E,
    MAX_BUFFER_DESC_BYTES,
    as_global_ptr,
    aux_scalar_to_flydsl_type,
    bounds_checked_buf_ptr,
    check_fa4_arch,
    choose_auto_num_splits,
    current_raw_stream,
    ensure_flydsl_unit_stride,
    get_device_num_cus,
    get_dummy_f32,
    get_dummy_i32,
    get_split_kv_workspace,
    invoke_mask_mod,
    invoke_score_mod,
    run_compiled,
    torch_dtype_tag,
    torch_dtype_to_flydsl,
)
from .fwd_combine_gfx1201 import run_fa4_combine_gfx1201

_MAX_AUX_TENSORS = 4
_MAX_AUX_SCALARS = 4

# Degree-3 minimax polynomial for 2^x on x in [0, 1) (from FlashAttention-4 utils.py).
_POLY_EX2_DEG3 = (
    0.9999999995,
    0.69514614,
    0.22756439,
    0.07711909,
)


def _pad_hdim(d: int) -> int:
    return ((d + 15) // 16) * 16


def get_fa4_fwd_lds_bytes(
    head_dim_qk: int,
    block_n: int,
    head_dim_v: Optional[int] = None,
    *,
    block_m: int = 128,
    q_in_lds: bool = False,
    share_kv_lds: Optional[bool] = None,
) -> int:
    """Return static LDS allocation in bytes for the FA4 gfx1201 forward kernel."""
    d_qk_pad = _pad_hdim(head_dim_qk)
    d_v_pad = _pad_hdim(head_dim_qk if head_dim_v is None else head_dim_v)
    k_stride = d_qk_pad + 8
    v_t_stride = block_n + 8
    k_elems = block_n * k_stride
    v_elems = d_v_pad * v_t_stride + (d_v_pad // 8) * 8
    q_elems = block_m * (d_qk_pad + 8) if q_in_lds else 0
    if share_kv_lds is None:
        share_kv_lds = q_in_lds
    kv_elems = max(k_elems, v_elems) if share_kv_lds else (k_elems + v_elems)
    return (q_elems + kv_elems) * 2


def pick_fa4_gfx1151_tiles(
    seqlen_q: int,
    seqlen_kv: int,
    head_dim: int,
    causal: bool,
    *,
    head_dim_v: Optional[int] = None,
    has_window: bool = False,
    split_kv: bool = False,
    has_block_sparse: bool = False,
    sparse_block_size: Optional[Tuple[int, int]] = None,
) -> Tuple[int, int, int]:
    """Return ``(block_m, block_n, waves_per_eu)`` tuned for gfx1201."""
    del seqlen_kv, has_window
    d_qk_pad = _pad_hdim(head_dim)
    d_v_pad = _pad_hdim(head_dim if head_dim_v is None else head_dim_v)

    if has_block_sparse and sparse_block_size is not None:
        sp_m, sp_n = sparse_block_size
        # Pick BLOCK_M dividing sp_m (<=128, or <=64 for D=256) and BLOCK_N dividing sp_n.
        max_bm = 64 if (d_qk_pad + d_v_pad > 320) else 128
        bm = max_bm
        while bm > 16 and (sp_m % bm != 0):
            bm //= 2
        if sp_m % bm != 0:
            raise ValueError(
                f"block_sparse_tensors block_size[0]={sp_m} must be a multiple of 16"
            )
        bn = 64 if (sp_n % 64 == 0 and d_qk_pad <= 64) else 32
        if sp_n % bn != 0:
            raise ValueError(
                f"block_sparse_tensors block_size[1]={sp_n} must be a multiple of 32"
            )
        wpe = 1 if (d_qk_pad + d_v_pad > 320) else 2
        return bm, bn, wpe

    # Large head dims (e.g. D=256, or (256, 128)): Q in LDS + shared KV arena fits in 64 KB at BM=64.
    if d_qk_pad + d_v_pad > 320:
        return 64, 32, 1

    # Asymmetric large QK (e.g. MLA 192 / 128): fits in VGPRs cleanly at BM=128, BN=32.
    if d_qk_pad > 128 or d_v_pad > 128:
        return (64, 32, 1) if (split_kv and seqlen_q <= 16) else (128, 32, 1)

    if d_qk_pad <= 64 and d_v_pad <= 64:
        if split_kv and seqlen_q <= 16:
            return 64, 32, 2
        if causal:
            return (256, 64, 2) if seqlen_q >= 1024 else (128, 32, 2)
        return 128, 64, 2

    # Standard D <= 128 (e.g. D=80, 96, 128):
    if split_kv and seqlen_q <= 16:
        return 64, 32, 2
    if seqlen_q >= 512 and not split_kv:
        return 256, 32, 2
    return 128, 32, 2


def build_fa4_fwd_gfx1151_module(
    head_dim: int,
    head_dim_v: Optional[int] = None,
    group_size: int = 1,
    causal: bool = False,
    dtype_str: str = "bf16",
    has_window_left: bool = False,
    has_window_right: bool = False,
    has_softcap: bool = False,
    has_sink: bool = False,
    pack_gqa: bool = False,
    return_lse: bool = False,
    block_m: int = 128,
    block_n: int = 32,
    waves_per_eu: int = 2,
    rescale_threshold: float = 8.0,
    ex2_emu_freq: int = 0,
    prefetch_k: bool = True,
    q_in_lds: bool = False,
    share_kv_lds: Optional[bool] = None,
    has_cu_seqlens_q: bool = False,
    has_cu_seqlens_k: bool = False,
    has_seqused_q: bool = False,
    has_seqused_k: bool = False,
    split_kv: bool = False,
    fused_combine: bool = False,
    write_final_lse: bool = False,
    score_mod: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensor_specs: Tuple[Tuple[str, int], ...] = (),
    aux_scalar_specs: Tuple[str, ...] = (),
    has_block_sparse: bool = False,
    has_full_blocks: bool = False,
    sparse_block_m: int = 0,
    sparse_block_n: int = 0,
    sparse_uses_kv_head: bool = False,
    unsafe_fp_math: bool = True,
    fast_fp_math: bool = True,
    daz: bool = True,
):
    """Build and return the FlyDSL launcher for the FA4 gfx1201 forward kernel."""
    WARP_SIZE = 32
    WMMA_M = 16
    WMMA_N = 16
    WMMA_K = 16
    K_SUB_N = 32
    ROWS_PER_WAVE = WMMA_M

    HEAD_DIM_QK = int(head_dim)
    HEAD_DIM_V = int(head_dim if head_dim_v is None else head_dim_v)
    assert HEAD_DIM_QK >= 16 and HEAD_DIM_QK <= 256 and HEAD_DIM_QK % 8 == 0, (
        f"head_dim_qk must be a multiple of 8 in [16, 256], got {HEAD_DIM_QK}"
    )
    assert HEAD_DIM_V >= 16 and HEAD_DIM_V <= 256 and HEAD_DIM_V % 8 == 0, (
        f"head_dim_v must be a multiple of 8 in [16, 256], got {HEAD_DIM_V}"
    )
    HEAD_DIM_QK_PAD = _pad_hdim(HEAD_DIM_QK)
    HEAD_DIM_V_PAD = _pad_hdim(HEAD_DIM_V)
    CHECK_HDIM_QK_OOB = HEAD_DIM_QK != HEAD_DIM_QK_PAD
    CHECK_HDIM_V_OOB = HEAD_DIM_V != HEAD_DIM_V_PAD

    assert dtype_str in ("bf16", "f16"), f"unsupported dtype_str {dtype_str!r}"
    assert block_m % ROWS_PER_WAVE == 0, f"block_m={block_m} must be a multiple of {ROWS_PER_WAVE}"
    assert block_n % K_SUB_N == 0, f"block_n={block_n} must be a multiple of {K_SUB_N}"
    assert group_size >= 1
    if pack_gqa and group_size == 1:
        pack_gqa = False

    BLOCK_M = int(block_m)
    BLOCK_N = int(block_n)
    GROUP_SIZE = int(group_size)
    CAUSAL = bool(causal)
    HAS_WINDOW_LEFT = bool(has_window_left)
    HAS_WINDOW_RIGHT = bool(has_window_right or causal)
    HAS_SOFTCAP = bool(has_softcap)
    HAS_SINK = bool(has_sink)
    PACK_GQA = bool(pack_gqa)
    SPLIT_KV = bool(split_kv)
    FUSED_COMBINE = bool(fused_combine and split_kv)
    WRITE_FINAL_LSE = bool(write_final_lse and FUSED_COMBINE)
    RETURN_LSE = bool(return_lse or split_kv)
    HAS_CU_Q = bool(has_cu_seqlens_q)
    HAS_CU_K = bool(has_cu_seqlens_k)
    HAS_SU_Q = bool(has_seqused_q)
    HAS_SU_K = bool(has_seqused_k)
    HAS_VARLEN_Q = HAS_CU_Q or HAS_SU_Q
    HAS_SCORE_MOD = score_mod is not None
    HAS_MASK_MOD = mask_mod is not None
    HAS_BLOCK_SPARSE = bool(has_block_sparse)
    HAS_FULL_BLOCKS = bool(has_full_blocks and has_block_sparse)
    SPARSE_USES_KV_HEAD = bool(sparse_uses_kv_head)
    NUM_AUX_TENSORS = len(aux_tensor_specs)
    NUM_AUX_SCALARS = len(aux_scalar_specs)
    assert NUM_AUX_TENSORS <= _MAX_AUX_TENSORS, f"max {_MAX_AUX_TENSORS} aux_tensors supported"
    assert NUM_AUX_SCALARS <= _MAX_AUX_SCALARS, f"max {_MAX_AUX_SCALARS} aux_scalars supported"

    if HAS_BLOCK_SPARSE:
        SPARSE_BM = sparse_block_m if sparse_block_m > 0 else BLOCK_M
        SPARSE_BN = sparse_block_n if sparse_block_n > 0 else BLOCK_N
        if PACK_GQA:
            assert BLOCK_M % GROUP_SIZE == 0, (
                f"pack_gqa with block_sparse requires block_m ({BLOCK_M}) divisible by group_size ({GROUP_SIZE})"
            )
            Q_TOKS_PER_TILE = BLOCK_M // GROUP_SIZE
        else:
            Q_TOKS_PER_TILE = BLOCK_M
        assert SPARSE_BM >= Q_TOKS_PER_TILE and SPARSE_BM % Q_TOKS_PER_TILE == 0, (
            f"sparse block_m ({SPARSE_BM}) must be a multiple of kernel Q tokens/tile ({Q_TOKS_PER_TILE})"
        )
        assert SPARSE_BN >= BLOCK_N and SPARSE_BN % BLOCK_N == 0, (
            f"sparse block_n ({SPARSE_BN}) must be a multiple of kernel block_n ({BLOCK_N})"
        )
        Q_SUB_BLOCKS = SPARSE_BM // Q_TOKS_PER_TILE
        KV_SUB_BLOCKS = SPARSE_BN // BLOCK_N
    else:
        SPARSE_BM = BLOCK_M
        SPARSE_BN = BLOCK_N
        Q_SUB_BLOCKS = 1
        KV_SUB_BLOCKS = 1

    Q_IN_LDS = bool(q_in_lds)
    if share_kv_lds is None:
        SHARE_KV_LDS = Q_IN_LDS
    else:
        SHARE_KV_LDS = bool(share_kv_lds)

    # Check LDS budget; fall back to shared K/V arena automatically if needed.
    lds_bytes = get_fa4_fwd_lds_bytes(
        HEAD_DIM_QK, BLOCK_N, HEAD_DIM_V, block_m=BLOCK_M, q_in_lds=Q_IN_LDS, share_kv_lds=SHARE_KV_LDS
    )
    if lds_bytes > GFX1151_LDS_CAPACITY_BYTES and not SHARE_KV_LDS:
        SHARE_KV_LDS = True
        lds_bytes = get_fa4_fwd_lds_bytes(
            HEAD_DIM_QK, BLOCK_N, HEAD_DIM_V, block_m=BLOCK_M, q_in_lds=Q_IN_LDS, share_kv_lds=True
        )
    assert lds_bytes <= GFX1151_LDS_CAPACITY_BYTES, (
        f"LDS {lds_bytes}B exceeds gfx1201 64KB limit "
        f"(D_qk={HEAD_DIM_QK}, D_v={HEAD_DIM_V}, BM={BLOCK_M}, BN={BLOCK_N}, q_in_lds={Q_IN_LDS})"
    )

    RESCALE_THRESHOLD = 0.0 if (HAS_SOFTCAP or HAS_SCORE_MOD) else float(rescale_threshold)
    EX2_EMU_FREQ = int(ex2_emu_freq)
    # Disable K cross-tile prefetch in block-sparse mode or Q_IN_LDS (keeps VGPRs low & loop clean).
    PREFETCH_K = bool(prefetch_k) and (not HAS_BLOCK_SPARSE) and (not Q_IN_LDS)

    # Preserve IEEE -inf comparisons if user score_mod can return -inf.
    if HAS_SCORE_MOD:
        fast_fp_math = False
        unsafe_fp_math = False
        daz = False

    NUM_WAVES = BLOCK_M // ROWS_PER_WAVE
    BLOCK_SIZE = NUM_WAVES * WARP_SIZE

    N_SUB_TILES = BLOCK_N // K_SUB_N
    NUM_S_ACCS = N_SUB_TILES * 2
    NUM_S_VALS = NUM_S_ACCS * 8

    K_STEP_QK = WMMA_K
    K_STEPS_QK = HEAD_DIM_QK_PAD // K_STEP_QK
    WMMA_LANE_K = 8

    D_CHUNK = WMMA_N
    D_CHUNKS = HEAD_DIM_V_PAD // D_CHUNK

    PV_K_STEP = WMMA_K
    PV_K_STEPS = K_SUB_N // PV_K_STEP

    # Cooperative global->LDS load geometry (128-bit = 8 halfs per load), decoupled for K and V.
    VEC_WIDTH = 8
    THREADS_PER_ROW_K = HEAD_DIM_QK_PAD // VEC_WIDTH
    NUM_K_CHUNKS = BLOCK_N * THREADS_PER_ROW_K
    NUM_BATCHES_K = (NUM_K_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    K_NEEDS_GUARD = NUM_BATCHES_K * BLOCK_SIZE != NUM_K_CHUNKS

    THREADS_PER_ROW_V = HEAD_DIM_V_PAD // VEC_WIDTH
    NUM_V_CHUNKS = BLOCK_N * THREADS_PER_ROW_V
    NUM_BATCHES_V = (NUM_V_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    V_NEEDS_GUARD = NUM_BATCHES_V * BLOCK_SIZE != NUM_V_CHUNKS

    # 16-byte aligned, bank-conflict-free LDS strides for ds_load_b128.
    Q_STRIDE = HEAD_DIM_QK_PAD + 8
    K_STRIDE = HEAD_DIM_QK_PAD + 8
    V_T_STRIDE = BLOCK_N + 8
    V_T_STRIDE_I32 = V_T_STRIDE // 2

    LDS_Q_SIZE = BLOCK_M * Q_STRIDE if Q_IN_LDS else 0
    LDS_K_BASE = LDS_Q_SIZE
    LDS_K_SIZE = BLOCK_N * K_STRIDE
    LDS_V_BASE = LDS_K_BASE if SHARE_KV_LDS else (LDS_K_BASE + LDS_K_SIZE)
    LDS_V_BASE_I32 = LDS_V_BASE // 2
    LDS_V_SIZE = HEAD_DIM_V_PAD * V_T_STRIDE + (HEAD_DIM_V_PAD // 8) * 8
    LDS_TOTAL_ELEMS = LDS_Q_SIZE + (
        max(LDS_K_SIZE, LDS_V_SIZE) if SHARE_KV_LDS else (LDS_K_SIZE + LDS_V_SIZE)
    )
    if FUSED_COMBINE:
        # Reserve (1 + NUM_WAVES) * 32 FP32 slots (= 2 half elements per FP32) for fused combine scratch.
        LDS_TOTAL_ELEMS = max(LDS_TOTAL_ELEMS, (1 + NUM_WAVES) * 32 * 2)
    COMBINE_NUM_D4 = HEAD_DIM_V // 4
    COMBINE_ITERS_D = (COMBINE_NUM_D4 + WARP_SIZE - 1) // WARP_SIZE
    COMBINE_NEEDS_D_GUARD = (COMBINE_ITERS_D * WARP_SIZE) != COMBINE_NUM_D4

    elem_numeric_cls = fx.BFloat16 if dtype_str == "bf16" else fx.Float16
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
    AUX_TENSOR_TYPES = tuple(_TAG_TO_FLY[tag] for tag, _ in aux_tensor_specs)
    AUX_TENSOR_NDIMS = tuple(ndim for _, ndim in aux_tensor_specs)

    @fx.struct
    class SharedStorage:
        kv: fx.Array[elem_numeric_cls, LDS_TOTAL_ELEMS, 16]

    rt_tag = f"{RESCALE_THRESHOLD:g}".replace(".", "p")
    mod_tag = ""
    if HAS_SCORE_MOD:
        mod_tag += f"_sm{id(score_mod) & 0xFFFF:x}"
    if HAS_MASK_MOD:
        mod_tag += f"_mm{id(mask_mod) & 0xFFFF:x}"
    if HAS_BLOCK_SPARSE:
        mod_tag += f"_bs{SPARSE_BM}x{SPARSE_BN}f{int(HAS_FULL_BLOCKS)}"
    kernel_tag = (
        f"fa4_fwd_gfx1151_{dtype_str}_dqk{HEAD_DIM_QK}_dv{HEAD_DIM_V}_g{GROUP_SIZE}"
        f"_bm{BLOCK_M}_bn{BLOCK_N}_wpe{waves_per_eu}_c{int(CAUSAL)}"
        f"_wl{int(HAS_WINDOW_LEFT)}_wr{int(HAS_WINDOW_RIGHT)}"
        f"_sc{int(HAS_SOFTCAP)}_sk{int(HAS_SINK)}_pg{int(PACK_GQA)}"
        f"_lse{int(RETURN_LSE)}_sp{int(SPLIT_KV)}_fc{int(FUSED_COMBINE)}{int(WRITE_FINAL_LSE)}"
        f"_vl{int(HAS_CU_Q)}{int(HAS_CU_K)}{int(HAS_SU_Q)}{int(HAS_SU_K)}"
        f"_ql{int(Q_IN_LDS)}_rt{rt_tag}_ex{EX2_EMU_FREQ}_pk{int(PREFETCH_K)}{mod_tag}"
    )

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def fa4_fwd_kernel(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,
        LSE: fx.Tensor,
        O_FINAL: fx.Tensor,
        LSE_FINAL: fx.Tensor,
        SPLIT_COUNTER: fx.Tensor,
        SINK: fx.Tensor,
        CU_SEQLENS_Q: fx.Tensor,
        CU_SEQLENS_K: fx.Tensor,
        SEQUSED_Q: fx.Tensor,
        SEQUSED_K: fx.Tensor,
        SP_MASK_CNT: fx.Tensor,
        SP_MASK_IDX: fx.Tensor,
        SP_FULL_CNT: fx.Tensor,
        SP_FULL_IDX: fx.Tensor,
        AUX0: fx.Tensor,
        AUX1: fx.Tensor,
        AUX2: fx.Tensor,
        AUX3: fx.Tensor,
        AUX_STRIDES: fx.Tensor,
        AUX_SCALARS_I32: fx.Tensor,
        AUX_SCALARS_F32: fx.Tensor,
        num_heads_q: fx.Int32,
        num_heads_kv: fx.Int32,
        max_seq_len_q: fx.Int32,
        max_seq_len_kv: fx.Int32,
        total_q_tokens: fx.Int32,
        num_splits: fx.Int32,
        stride_qb: fx.Int64,
        stride_qs: fx.Int64,
        stride_qh: fx.Int64,
        stride_kb: fx.Int64,
        stride_ks: fx.Int64,
        stride_kh: fx.Int64,
        stride_vb: fx.Int64,
        stride_vs: fx.Int64,
        stride_vh: fx.Int64,
        stride_ob: fx.Int64,
        stride_os: fx.Int64,
        stride_oh: fx.Int64,
        stride_o_split: fx.Int64,
        stride_lse_split: fx.Int64,
        stride_of_b: fx.Int64,
        stride_of_s: fx.Int64,
        stride_of_h: fx.Int64,
        sp_mc_sb: fx.Int64,
        sp_mc_sh: fx.Int64,
        sp_mc_sm: fx.Int64,
        sp_mi_sb: fx.Int64,
        sp_mi_sh: fx.Int64,
        sp_mi_sm: fx.Int64,
        sp_fc_sb: fx.Int64,
        sp_fc_sh: fx.Int64,
        sp_fc_sm: fx.Int64,
        sp_fi_sb: fx.Int64,
        sp_fi_sh: fx.Int64,
        sp_fi_sm: fx.Int64,
        sm_scale: fx.Float32,
        softcap_val: fx.Float32,
        window_left: fx.Int32,
        window_right: fx.Int32,
    ):
        elem_dtype = elem_numeric_cls

        def _fmax(a, b):
            return fx.maxnumf(fx.Float32(a), fx.Float32(b))

        q_elem_ptr = as_global_ptr(Q, elem_dtype)
        k_elem_ptr = as_global_ptr(K, elem_dtype)
        v_elem_ptr = as_global_ptr(V, elem_dtype)
        o_elem_ptr = as_global_ptr(O, fx.Float32 if const_expr(SPLIT_KV) else elem_dtype)
        lse_ptr = as_global_ptr(LSE, fx.Float32)
        if const_expr(FUSED_COMBINE):
            o_final_ptr = as_global_ptr(O_FINAL, elem_dtype)
            lse_final_ptr = as_global_ptr(LSE_FINAL, fx.Float32)
            split_counter_ptr = as_global_ptr(SPLIT_COUNTER, fx.Int32)
        sink_ptr = as_global_ptr(SINK, fx.Float32)
        cu_q_ptr = as_global_ptr(CU_SEQLENS_Q, fx.Int32)
        cu_k_ptr = as_global_ptr(CU_SEQLENS_K, fx.Int32)
        su_q_ptr = as_global_ptr(SEQUSED_Q, fx.Int32)
        su_k_ptr = as_global_ptr(SEQUSED_K, fx.Int32)

        # Build FlexAttention AuxTensorView / aux_scalars objects at compile time.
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
                aux_views.append(AuxTensorView(a_ptr, a_strides, AUX_TENSOR_TYPES[ai], a_ndim))
        else:
            aux_views = None

        if const_expr(NUM_AUX_SCALARS > 0):
            aux_si_ptr = as_global_ptr(AUX_SCALARS_I32, fx.Int32)
            aux_sf_ptr = as_global_ptr(AUX_SCALARS_F32, fx.Float32)
            aux_scalar_vals = []
            for si in range_constexpr(NUM_AUX_SCALARS):
                stag = aux_scalar_specs[si]
                if const_expr(stag == "f32"):
                    aux_scalar_vals.append(fx.Float32(fx.ptr_load(aux_sf_ptr + fx.Int64(si))))
                elif const_expr(stag == "bool"):
                    aux_scalar_vals.append(
                        fx.Int32(fx.ptr_load(aux_si_ptr + fx.Int64(si))) != fx.Int32(0)
                    )
                else:
                    aux_scalar_vals.append(fx.Int32(fx.ptr_load(aux_si_ptr + fx.Int64(si))))
            aux_scalar_vals = tuple(aux_scalar_vals)
        else:
            aux_scalar_vals = None

        wmma_atom = fx.make_mma_atom(
            fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, elem_dtype, fx.Float32)
        )

        def wmma_acc(a_v16, b_v16, c_v8):
            a_frag = fx.make_rmem_tensor(16, elem_dtype)
            b_frag = fx.make_rmem_tensor(16, elem_dtype)
            c_frag = fx.make_rmem_tensor(8, fx.Float32)
            a_frag.store(Vec(a_v16))
            b_frag.store(Vec(b_v16))
            c_frag.store(Vec(c_v8))
            fx.gemm(wmma_atom, c_frag, a_frag, b_frag, c_frag)
            return Vec(c_frag.load())

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_kv = lds.kv.ptr
        lds_i32_ptr = fx.inttoptr(
            fx.PointerType.get(
                fx.Int32.ir_type,
                address_space=fx.AddressSpace.Shared,
                alignment=4,
            ),
            fx.Int32(ptrtoint(lds_kv)),
        )
        if const_expr(FUSED_COMBINE):
            lds_f32_ptr = fx.inttoptr(
                fx.PointerType.get(
                    fx.Float32.ir_type,
                    address_space=fx.AddressSpace.Shared,
                    alignment=4,
                ),
                fx.Int32(ptrtoint(lds_kv)),
            )

        def lds_view(offset, width):
            return fx.make_view(
                lds_kv + fx.Int32(offset),
                fx.make_layout(width, 1),
            )

        def lds_load(offset, width=8):
            return lds_view(offset, width).load()

        def lds_store(offset, value):
            lds_view(offset, value.numel).store(value)

        def _load_global_v8(elem_ptr, base_idx):
            view = fx.make_view(
                fx.add_offset(elem_ptr, fx.Int64(base_idx)),
                fx.make_layout(8, 1),
            )
            return Vec(view.load())

        def _store_global_v8_half(elem_ptr, base_idx, val):
            view = fx.make_view(
                fx.add_offset(elem_ptr, fx.Int64(base_idx)),
                fx.make_layout(8, 1),
            )
            view.store(Vec(val))

        def _load_global_v16(elem_ptr, base_idx):
            lo = _load_global_v8(elem_ptr, base_idx)
            hi = _load_global_v8(elem_ptr, fx.Int64(base_idx) + fx.Int64(8))
            return Vec.from_elements(
                [lo[j] for j in range_constexpr(8)] + [hi[j] for j in range_constexpr(8)],
                elem_dtype,
            )

        def _lds_load_v16(offset):
            lo = Vec(lds_load(offset, 8))
            hi = Vec(lds_load(offset + fx.Int32(8), 8))
            return Vec.from_elements(
                [lo[j] for j in range_constexpr(8)] + [hi[j] for j in range_constexpr(8)],
                elem_dtype,
            )

        def _lds_store_v16(offset, val_v16):
            v = Vec(val_v16)
            lo = Vec.from_elements([v[j] for j in range_constexpr(8)], elem_dtype)
            hi = Vec.from_elements([v[8 + j] for j in range_constexpr(8)], elem_dtype)
            lds_store(offset, lo)
            lds_store(offset + fx.Int32(8), hi)

        def _lds_barrier():
            """LDS workgroup barrier on gfx1151 (s_waitcnt lgkmcnt(0) + s_barrier)."""
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()

        def _pack_p_v16_gfx11(f32_vals):
            """Pack 8 local FP32 probabilities (at rows 2*j + klane) + partner half-wave's 8
            into the complete 16-element half/bf16 RHS fragment required by RDNA 3.5 WMMA!"""
            c_shuf_16 = fx.Int32(16)
            c_w32 = fx.Int32(WARP_SIZE)
            is_hi_half = klane_i32 != fx.Int32(0)
            if const_expr(dtype_str == "f16"):
                local_h8 = Vec.from_elements(
                    [fx.Float32(f32_vals[j]) for j in range_constexpr(8)], fx.Float32
                ).to(elem_dtype)
                local_dw = local_h8.bitcast(fx.Int32)
            else:
                c_7fff = fx.Int32(0x7FFF)
                c_one = fx.Int32(1)
                c_16 = fx.Int32(16)
                c_perm_hi = fx.Int32(0x07060302)
                dwords_loc = []
                for j in range_constexpr(4):
                    b0 = fx.Float32(f32_vals[2 * j]).bitcast(fx.Int32)
                    b1 = fx.Float32(f32_vals[2 * j + 1]).bitcast(fx.Int32)
                    r0 = b0 + c_7fff + (b0.shrui(c_16) & c_one)
                    r1 = b1 + c_7fff + (b1.shrui(c_16) & c_one)
                    dwords_loc.append(fx.Int32(rocdl.perm_b32(r1, r0, c_perm_hi)))
                local_dw = Vec.from_elements(dwords_loc, fx.Int32)

            # Each local_dw[j] holds [p_{4j + klane}, p_{4j + 2 + klane}].
            # Partner lane (lane ^ 16) holds [p_{4j + (1-klane)}, p_{4j + 2 + (1-klane)}].
            # Interleaving halfwords yields [p_{4j}, p_{4j+1}] and [p_{4j+2}, p_{4j+3}] identically on both halves!
            out_dwords = []
            for j in range_constexpr(4):
                mine = fx.Int32(local_dw[j])
                peer = mine.shuffle_xor(c_shuf_16, c_w32)
                ev = is_hi_half.select(peer, mine)
                od = is_hi_half.select(mine, peer)
                out_dwords.append(fx.Int32(rocdl.perm_b32(od, ev, fx.Int32(0x05040100))))
                out_dwords.append(fx.Int32(rocdl.perm_b32(od, ev, fx.Int32(0x07060302))))
            return Vec.from_elements(out_dwords, fx.Int32).bitcast(elem_dtype)

        def _exp2_poly(x):
            """FA4 degree-3 Horner polynomial approximation of 2^x on VALU FMA."""
            x_clamped = _fmax(x, fx.Float32(-127.0))
            xf = fx.math.floor(x_clamped)
            frac = x_clamped - xf
            p = fx.Float32(_POLY_EX2_DEG3[3])
            p = fx.math.fma(p, frac, fx.Float32(_POLY_EX2_DEG3[2]))
            p = fx.math.fma(p, frac, fx.Float32(_POLY_EX2_DEG3[1]))
            p = fx.math.fma(p, frac, fx.Float32(_POLY_EX2_DEG3[0]))
            exp_i32 = (fx.Int32(xf) + fx.Int32(127)) << fx.Int32(23)
            scale_f = exp_i32.bitcast(fx.Float32)
            return p * scale_f

        # ---- Thread / workgroup coordinates ----
        block_id = fx.Int64(gpu.block_idx.x)
        split_idx = fx.Int64(gpu.block_idx.y) if const_expr(SPLIT_KV) else fx.Int64(0)
        tid = fx.Int64(gpu.thread_idx.x)
        tid_i32 = fx.Int32(tid)
        wave_id_i32 = fx.Int32(
            rocdl.readfirstlane(fx.Int32.ir_type, tid_i32 >> fx.Int32(5))
        )
        wave_id = fx.Int64(wave_id_i32)
        lane = tid % WARP_SIZE
        lane16 = lane % 16
        klane = lane // 16
        lane16_i32 = fx.Int32(lane16)
        klane_i32 = fx.Int32(klane)
        wave_q_offset = wave_id * ROWS_PER_WAVE

        max_sq_i64 = fx.Int64(max_seq_len_q)
        max_skv_i64 = fx.Int64(max_seq_len_kv)
        num_heads_q_i64 = fx.Int64(num_heads_q)
        num_heads_kv_i64 = fx.Int64(num_heads_kv)

        if const_expr(PACK_GQA):
            packed_max_sq = max_sq_i64 * fx.Int64(GROUP_SIZE)
            num_q_tiles = (packed_max_sq + BLOCK_M - 1) // BLOCK_M
            if const_expr(CAUSAL and not HAS_VARLEN_Q and not SPLIT_KV):
                kv_head_idx = block_id % num_heads_kv_i64
                batch_q_tile = block_id // num_heads_kv_i64
                q_tile_linear = batch_q_tile % num_q_tiles
                batch_idx = batch_q_tile // num_q_tiles
            else:
                q_tile_linear = block_id % num_q_tiles
                batch_head = block_id // num_q_tiles
                kv_head_idx = batch_head % num_heads_kv_i64
                batch_idx = batch_head // num_heads_kv_i64
        else:
            num_q_tiles = (max_sq_i64 + BLOCK_M - 1) // BLOCK_M
            if const_expr(CAUSAL and not HAS_VARLEN_Q and not SPLIT_KV):
                q_head_block = block_id % num_heads_q_i64
                kv_head_idx = q_head_block // fx.Int64(GROUP_SIZE)
                batch_q_tile = block_id // num_heads_q_i64
                q_tile_linear = batch_q_tile % num_q_tiles
                batch_idx = batch_q_tile // num_q_tiles
            else:
                q_tile_linear = block_id % num_q_tiles
                batch_head = block_id // num_q_tiles
                q_head_block = batch_head % num_heads_q_i64
                kv_head_idx = q_head_block // fx.Int64(GROUP_SIZE)
                batch_idx = batch_head // num_heads_q_i64

        if const_expr(CAUSAL and not HAS_VARLEN_Q and not SPLIT_KV):
            q_tile_idx = num_q_tiles - fx.Int64(1) - q_tile_linear
        else:
            q_tile_idx = q_tile_linear
        q_start = q_tile_idx * BLOCK_M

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

        seq_len_q_i32 = fx.Int32(seq_len_q_i64)
        seq_len_kv_i32 = fx.Int32(seq_len_kv_i64)

        if const_expr(PACK_GQA):
            active_q_rows = seq_len_q_i64 * fx.Int64(GROUP_SIZE)
        else:
            active_q_rows = seq_len_q_i64

        # Workgroup-uniform early-exit condition for ragged varlen batches.
        q_tile_active = q_start < active_q_rows

        def _run_workgroup_body():
            if const_expr(PACK_GQA):
                packed_row = q_start + wave_q_offset + lane16
                q_row = packed_row // fx.Int64(GROUP_SIZE)
                q_head_idx = kv_head_idx * fx.Int64(GROUP_SIZE) + (
                    packed_row % fx.Int64(GROUP_SIZE)
                )
                q_tile_tok_start = q_start // fx.Int64(GROUP_SIZE)
                q_tile_tok_end_excl = (q_start + BLOCK_M - 1) // fx.Int64(GROUP_SIZE) + 1
                wave_tok_end_excl = (
                    q_start + wave_q_offset + ROWS_PER_WAVE - 1
                ) // fx.Int64(GROUP_SIZE) + 1
                q_in_bounds = packed_row < active_q_rows
            else:
                q_row = q_start + wave_q_offset + lane16
                q_head_idx = q_head_block
                q_tile_tok_start = q_start
                q_tile_tok_end_excl = q_start + BLOCK_M
                wave_tok_end_excl = q_start + wave_q_offset + ROWS_PER_WAVE
                q_in_bounds = q_row < seq_len_q_i64

            q_row_i32 = fx.Int32(q_row)
            q_head_i32 = fx.Int32(q_head_idx)
            batch_idx_i32 = fx.Int32(batch_idx)
            q_row_safe = q_in_bounds.select(q_row, fx.Int64(0))
            q_head_safe = q_in_bounds.select(q_head_idx, fx.Int64(0))

            # ---- Per-(batch, kv_head) hardware bounds-checked V# descriptors for K and V ----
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
                fx.add_offset(k_elem_ptr, k_bh_off),
                k_max_elems * fx.Int64(2),
            )
            v_buf_ptr = bounds_checked_buf_ptr(
                fx.add_offset(v_elem_ptr, v_bh_off),
                v_max_elems * fx.Int64(2),
            )

            k_max_elems_i32 = fx.Int32(k_max_elems)
            v_max_elems_i32 = fx.Int32(v_max_elems)
            stride_ks_i32 = fx.Int32(stride_ks)
            stride_vs_i32 = fx.Int32(stride_vs)
            FAST_BATCH_K = (not K_NEEDS_GUARD) and ((BLOCK_SIZE % THREADS_PER_ROW_K) == 0)
            K_BATCH_ROW_STEP = BLOCK_SIZE // THREADS_PER_ROW_K if FAST_BATCH_K else 0
            FAST_BATCH_V = (not V_NEEDS_GUARD) and ((BLOCK_SIZE % (2 * THREADS_PER_ROW_V)) == 0)
            V_BATCH_ROW_STEP = (BLOCK_SIZE // (2 * THREADS_PER_ROW_V)) * 2 if FAST_BATCH_V else 0

            k_lds_row0 = tid_i32 // fx.Int32(THREADS_PER_ROW_K)
            k_lds_lane0 = tid_i32 % fx.Int32(THREADS_PER_ROW_K)
            k_lds_col0 = k_lds_lane0 * fx.Int32(VEC_WIDTH)
            v_is_odd_i32 = tid_i32 & fx.Int32(1)
            v_pair0 = tid_i32 >> fx.Int32(1)
            v_kv_pair0 = v_pair0 // fx.Int32(THREADS_PER_ROW_V)
            v_load_lane0 = v_pair0 % fx.Int32(THREADS_PER_ROW_V)
            v_lds_row0 = v_kv_pair0 * fx.Int32(2) + v_is_odd_i32
            v_lds_col0 = v_load_lane0 * fx.Int32(VEC_WIDTH)

            # ---- Cooperative global K/V loaders & LDS storers (32-bit FAST_BATCH) ----
            def coop_load_k_global(tile_start, kv_bound=None):
                tile_start_i32 = fx.Int32(tile_start)
                bound_i32 = seq_len_kv_i32 if kv_bound is None else fx.Int32(kv_bound)
                vecs = []
                if const_expr(FAST_BATCH_K):
                    r0 = tile_start_i32 + k_lds_row0
                    off0 = r0 * stride_ks_i32 + k_lds_col0
                    step_stride = fx.Int32(K_BATCH_ROW_STEP) * stride_ks_i32
                    col_ok = (
                        k_lds_col0 < fx.Int32(HEAD_DIM_QK)
                        if const_expr(CHECK_HDIM_QK_OOB)
                        else True
                    )
                    for batch in range_constexpr(NUM_BATCHES_K):
                        row_idx = r0 + fx.Int32(batch * K_BATCH_ROW_STEP)
                        in_range = (row_idx < bound_i32) & col_ok
                        raw_off = off0 if const_expr(batch == 0) else (off0 + fx.Int32(batch) * step_stride)
                        elem_off = in_range.select(raw_off, k_max_elems_i32)
                        vecs.append(_load_global_v8(k_buf_ptr, elem_off))
                else:
                    for batch in range_constexpr(NUM_BATCHES_K):
                        linear_chunk = tid_i32 + fx.Int32(batch * BLOCK_SIZE)
                        lds_row = linear_chunk // fx.Int32(THREADS_PER_ROW_K)
                        load_col = (linear_chunk % fx.Int32(THREADS_PER_ROW_K)) * fx.Int32(VEC_WIDTH)
                        row_idx = tile_start_i32 + lds_row
                        in_range = row_idx < bound_i32
                        if const_expr(K_NEEDS_GUARD):
                            in_range = in_range & (linear_chunk < fx.Int32(NUM_K_CHUNKS))
                        if const_expr(CHECK_HDIM_QK_OOB):
                            in_range = in_range & (load_col < fx.Int32(HEAD_DIM_QK))
                        elem_off = in_range.select(row_idx * stride_ks_i32 + load_col, k_max_elems_i32)
                        vecs.append(_load_global_v8(k_buf_ptr, elem_off))
                return vecs

            def coop_store_k_lds(vecs):
                k_base_i32 = fx.Int32(LDS_K_BASE)
                if const_expr(FAST_BATCH_K):
                    lds_base0 = k_base_i32 + k_lds_row0 * fx.Int32(K_STRIDE) + k_lds_col0
                    for batch in range_constexpr(NUM_BATCHES_K):
                        lds_store(
                            lds_base0 + fx.Int32(batch * K_BATCH_ROW_STEP * K_STRIDE),
                            vecs[batch],
                        )
                else:
                    for batch in range_constexpr(NUM_BATCHES_K):
                        linear_chunk_i32 = tid_i32 + fx.Int32(batch * BLOCK_SIZE)
                        lds_row = linear_chunk_i32 // fx.Int32(THREADS_PER_ROW_K)
                        load_col = (linear_chunk_i32 % fx.Int32(THREADS_PER_ROW_K)) * fx.Int32(VEC_WIDTH)
                        lds_idx = k_base_i32 + lds_row * fx.Int32(K_STRIDE) + load_col
                        if const_expr(K_NEEDS_GUARD):
                            if linear_chunk_i32 < fx.Int32(NUM_K_CHUNKS):
                                lds_store(lds_idx, vecs[batch])
                        else:
                            lds_store(lds_idx, vecs[batch])

            # Universal row-pair V loader: adjacent lanes (2k, 2k+1) hold identical d-cols
            # for adjacent KV rows (2r, 2r+1) so shuffle_xor(1, 32) works for EVERY D_v!
            def coop_load_v_global(tile_start, kv_bound=None):
                tile_start_i32 = fx.Int32(tile_start)
                bound_i32 = seq_len_kv_i32 if kv_bound is None else fx.Int32(kv_bound)
                vecs = []
                if const_expr(FAST_BATCH_V):
                    r0 = tile_start_i32 + v_lds_row0
                    off0 = r0 * stride_vs_i32 + v_lds_col0
                    step_stride = fx.Int32(V_BATCH_ROW_STEP) * stride_vs_i32
                    col_ok = (
                        v_lds_col0 < fx.Int32(HEAD_DIM_V)
                        if const_expr(CHECK_HDIM_V_OOB)
                        else True
                    )
                    for batch in range_constexpr(NUM_BATCHES_V):
                        row_idx = r0 + fx.Int32(batch * V_BATCH_ROW_STEP)
                        in_range = (row_idx < bound_i32) & col_ok
                        raw_off = off0 if const_expr(batch == 0) else (off0 + fx.Int32(batch) * step_stride)
                        elem_off = in_range.select(raw_off, v_max_elems_i32)
                        vecs.append(_load_global_v8(v_buf_ptr, elem_off))
                else:
                    for batch in range_constexpr(NUM_BATCHES_V):
                        linear_chunk = tid_i32 + fx.Int32(batch * BLOCK_SIZE)
                        pair_idx = linear_chunk >> fx.Int32(1)
                        kv_pair = pair_idx // fx.Int32(THREADS_PER_ROW_V)
                        load_lane = pair_idx % fx.Int32(THREADS_PER_ROW_V)
                        lds_row = kv_pair * fx.Int32(2) + v_is_odd_i32
                        load_col = load_lane * fx.Int32(VEC_WIDTH)
                        row_idx = tile_start_i32 + lds_row
                        in_range = row_idx < bound_i32
                        if const_expr(V_NEEDS_GUARD):
                            in_range = in_range & (linear_chunk < fx.Int32(NUM_V_CHUNKS))
                        if const_expr(CHECK_HDIM_V_OOB):
                            in_range = in_range & (load_col < fx.Int32(HEAD_DIM_V))
                        elem_off = in_range.select(row_idx * stride_vs_i32 + load_col, v_max_elems_i32)
                        vecs.append(_load_global_v8(v_buf_ptr, elem_off))
                return vecs

            def coop_store_v_lds_transposed(vecs):
                """Pack adjacent kv_row pairs via 1-cycle quad shuffle_xor(1, 32) and store V_T[d, kv]."""
                c_shuf_1 = fx.Int32(1)
                c_w32 = fx.Int32(WARP_SIZE)
                is_odd_lane = (fx.Int32(lane) & c_shuf_1) != fx.Int32(0)
                d_half_off = is_odd_lane.select(fx.Int32(4), fx.Int32(0))
                v_base_i32 = fx.Int32(LDS_V_BASE_I32)

                for batch in range_constexpr(NUM_BATCHES_V):
                    if const_expr(FAST_BATCH_V):
                        kv_pair = v_kv_pair0 + fx.Int32(batch * (V_BATCH_ROW_STEP // 2))
                        load_col = v_lds_col0
                    else:
                        linear_chunk_i32 = tid_i32 + fx.Int32(batch * BLOCK_SIZE)
                        pair_idx_i32 = linear_chunk_i32 >> fx.Int32(1)
                        kv_pair = pair_idx_i32 // fx.Int32(THREADS_PER_ROW_V)
                        load_lane = pair_idx_i32 % fx.Int32(THREADS_PER_ROW_V)
                        load_col = load_lane * fx.Int32(VEC_WIDTH)

                    v_i32 = Vec(vecs[batch]).bitcast(fx.Int32)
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

                    d_base = load_col + d_half_off
                    stagger = (load_col >> fx.Int32(3)) * fx.Int32(4)
                    row0_off = (
                        v_base_i32
                        + d_base * fx.Int32(V_T_STRIDE_I32)
                        + stagger
                        + kv_pair
                    )

                    if const_expr(V_NEEDS_GUARD):
                        if linear_chunk_i32 < fx.Int32(NUM_V_CHUNKS):
                            fx.ptr_store(w0, lds_i32_ptr + row0_off)
                            fx.ptr_store(w1, lds_i32_ptr + (row0_off + fx.Int32(V_T_STRIDE_I32)))
                            fx.ptr_store(w2, lds_i32_ptr + (row0_off + fx.Int32(2 * V_T_STRIDE_I32)))
                            fx.ptr_store(w3, lds_i32_ptr + (row0_off + fx.Int32(3 * V_T_STRIDE_I32)))
                    else:
                        fx.ptr_store(w0, lds_i32_ptr + row0_off)
                        fx.ptr_store(w1, lds_i32_ptr + (row0_off + fx.Int32(V_T_STRIDE_I32)))
                        fx.ptr_store(w2, lds_i32_ptr + (row0_off + fx.Int32(2 * V_T_STRIDE_I32)))
                        fx.ptr_store(w3, lds_i32_ptr + (row0_off + fx.Int32(3 * V_T_STRIDE_I32)))

            def coop_load_and_store_k_lds_streaming(tile_start, kv_bound=None):
                """Low-VGPR K global->LDS staging (runtime loop, 1 batch live) for D=256."""
                tile_start_i64 = fx.Int64(tile_start)
                bound_i64 = seq_len_kv_i64 if kv_bound is None else fx.Int64(kv_bound)
                k_base_i32 = fx.Int32(LDS_K_BASE)
                for b_iv in range(fx.Int64(0), fx.Int64(NUM_BATCHES_K), fx.Int64(1)):
                    b_i64 = fx.Int64(b_iv)
                    linear_chunk = tid + b_i64 * fx.Int64(BLOCK_SIZE)
                    lds_row = linear_chunk // THREADS_PER_ROW_K
                    load_lane = linear_chunk % THREADS_PER_ROW_K
                    load_col = load_lane * VEC_WIDTH
                    row_idx = tile_start_i64 + lds_row
                    in_range = row_idx < bound_i64
                    if const_expr(K_NEEDS_GUARD):
                        in_range = in_range & (linear_chunk < fx.Int64(NUM_K_CHUNKS))
                    if const_expr(CHECK_HDIM_QK_OOB):
                        in_range = in_range & (load_col < fx.Int64(HEAD_DIM_QK))
                    elem_off = in_range.select(row_idx * stride_ks + load_col, k_max_elems)
                    vec = _load_global_v8(k_buf_ptr, elem_off)
                    lds_idx = (
                        k_base_i32
                        + fx.Int32(lds_row) * fx.Int32(K_STRIDE)
                        + fx.Int32(load_col)
                    )
                    if const_expr(K_NEEDS_GUARD):
                        if linear_chunk < fx.Int64(NUM_K_CHUNKS):
                            lds_store(lds_idx, vec)
                    else:
                        lds_store(lds_idx, vec)

            def coop_load_and_store_v_lds_streaming(tile_start, kv_bound=None):
                """Low-VGPR V global->LDS transposed staging (runtime loop, 1 batch live) for D=256."""
                tile_start_i64 = fx.Int64(tile_start)
                bound_i64 = seq_len_kv_i64 if kv_bound is None else fx.Int64(kv_bound)
                is_odd_i64 = tid & fx.Int64(1)
                c_shuf_1 = fx.Int32(1)
                c_w32 = fx.Int32(WARP_SIZE)
                is_odd_lane = (fx.Int32(lane) & c_shuf_1) != fx.Int32(0)
                d_half_off = is_odd_lane.select(fx.Int32(4), fx.Int32(0))
                v_base_i32 = fx.Int32(LDS_V_BASE_I32)

                for b_iv in range(fx.Int64(0), fx.Int64(NUM_BATCHES_V), fx.Int64(1)):
                    b_i64 = fx.Int64(b_iv)
                    linear_chunk = tid + b_i64 * fx.Int64(BLOCK_SIZE)
                    pair_idx = linear_chunk >> fx.Int64(1)
                    kv_pair = pair_idx // THREADS_PER_ROW_V
                    load_lane = pair_idx % THREADS_PER_ROW_V
                    lds_row = kv_pair * fx.Int64(2) + is_odd_i64
                    load_col = load_lane * VEC_WIDTH
                    row_idx = tile_start_i64 + lds_row
                    in_range = row_idx < bound_i64
                    if const_expr(V_NEEDS_GUARD):
                        in_range = in_range & (linear_chunk < fx.Int64(NUM_V_CHUNKS))
                    if const_expr(CHECK_HDIM_V_OOB):
                        in_range = in_range & (load_col < fx.Int64(HEAD_DIM_V))
                    elem_off = in_range.select(row_idx * stride_vs + load_col, v_max_elems)
                    vec = _load_global_v8(v_buf_ptr, elem_off)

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

                    load_col_i32 = fx.Int32(load_col)
                    d_base = load_col_i32 + d_half_off
                    stagger = (load_col_i32 >> fx.Int32(3)) * fx.Int32(4)
                    row0_off = (
                        v_base_i32
                        + d_base * fx.Int32(V_T_STRIDE_I32)
                        + stagger
                        + fx.Int32(kv_pair)
                    )
                    if const_expr(V_NEEDS_GUARD):
                        if linear_chunk < fx.Int64(NUM_V_CHUNKS):
                            fx.ptr_store(w0, lds_i32_ptr + row0_off)
                            fx.ptr_store(w1, lds_i32_ptr + (row0_off + fx.Int32(V_T_STRIDE_I32)))
                            fx.ptr_store(w2, lds_i32_ptr + (row0_off + fx.Int32(2 * V_T_STRIDE_I32)))
                            fx.ptr_store(w3, lds_i32_ptr + (row0_off + fx.Int32(3 * V_T_STRIDE_I32)))
                    else:
                        fx.ptr_store(w0, lds_i32_ptr + row0_off)
                        fx.ptr_store(w1, lds_i32_ptr + (row0_off + fx.Int32(V_T_STRIDE_I32)))
                        fx.ptr_store(w2, lds_i32_ptr + (row0_off + fx.Int32(2 * V_T_STRIDE_I32)))
                        fx.ptr_store(w3, lds_i32_ptr + (row0_off + fx.Int32(3 * V_T_STRIDE_I32)))

            # Base VGPR for conflict-free 2x ds_load_b128 (v16 WMMA LHS on RDNA 3.5).
            v_lds_lane_base = (
                fx.Int32(LDS_V_BASE)
                + lane16_i32 * fx.Int32(V_T_STRIDE)
                + ((lane16_i32 >> fx.Int32(3)) << fx.Int32(3))
            )
            V_CHUNK_LDS_STEP = D_CHUNK * V_T_STRIDE + (D_CHUNK // 8) * 8

            def _load_v_transposed(st_kv_base_val, pks_val, dc_val):
                """Load 16 elements along K=16 from transposed bank-staggered V_T[d, kv] for RDNA 3.5 WMMA."""
                const_off = (
                    dc_val * V_CHUNK_LDS_STEP
                    + st_kv_base_val
                    + pks_val * PV_K_STEP
                )
                return _lds_load_v16(v_lds_lane_base + fx.Int32(const_off))

            # ---- Load Q tile into VGPRs (or LDS when Q_IN_LDS=True for D > 128) ----
            if const_expr(HAS_CU_Q):
                q_row_base_off = (q_seq_start + q_row_safe) * stride_qs + q_head_safe * stride_qh
            else:
                q_row_base_off = (
                    batch_idx * stride_qb + q_row_safe * stride_qs + q_head_safe * stride_qh
                )
            c_zero_v8half = Vec.filled(8, 0.0, elem_dtype)
            c_zero_v16half = Vec.filled(16, 0.0, elem_dtype)
            q_lds_lane_base = (fx.Int32(wave_q_offset) + lane16_i32) * fx.Int32(Q_STRIDE)
            q_lds_write_base = q_lds_lane_base + klane_i32 * fx.Int32(WMMA_LANE_K)
            q_b_packs = []
            if const_expr(Q_IN_LDS):
                # Cooperative half-wave 8-element global load -> LDS store (lanes 0..15 write 0..7, 16..31 write 8..15)
                for ks in range_constexpr(K_STEPS_QK):
                    q_col = fx.Int64(ks * K_STEP_QK) + klane * WMMA_LANE_K
                    if const_expr(CHECK_HDIM_QK_OOB and (ks + 1) * K_STEP_QK > HEAD_DIM_QK):
                        q_col_ok = q_col < fx.Int64(HEAD_DIM_QK)
                        q_col_safe = q_col_ok.select(q_col, fx.Int64(0))
                        raw = _load_global_v8(q_elem_ptr, q_row_base_off + q_col_safe)
                        q_val8 = (q_in_bounds & q_col_ok).select(raw, c_zero_v8half)
                    else:
                        raw = _load_global_v8(q_elem_ptr, q_row_base_off + q_col)
                        q_val8 = q_in_bounds.select(raw, c_zero_v8half)
                    lds_store(q_lds_write_base + fx.Int32(ks * K_STEP_QK), q_val8)
                _lds_barrier()
            else:
                for ks in range_constexpr(K_STEPS_QK):
                    q_col0 = fx.Int64(ks * K_STEP_QK)
                    if const_expr(CHECK_HDIM_QK_OOB and (ks + 1) * K_STEP_QK > HEAD_DIM_QK):
                        lo_ok = q_col0 < fx.Int64(HEAD_DIM_QK)
                        hi_ok = (q_col0 + fx.Int64(8)) < fx.Int64(HEAD_DIM_QK)
                        lo_raw = _load_global_v8(q_elem_ptr, q_row_base_off + lo_ok.select(q_col0, fx.Int64(0)))
                        hi_raw = _load_global_v8(q_elem_ptr, q_row_base_off + hi_ok.select(q_col0 + fx.Int64(8), fx.Int64(0)))
                        lo = (q_in_bounds & lo_ok).select(lo_raw, c_zero_v8half)
                        hi = (q_in_bounds & hi_ok).select(hi_raw, c_zero_v8half)
                        q_val16 = Vec.from_elements(
                            [lo[j] for j in range_constexpr(8)] + [hi[j] for j in range_constexpr(8)],
                            elem_dtype,
                        )
                    else:
                        raw16 = _load_global_v16(q_elem_ptr, q_row_base_off + q_col0)
                        q_val16 = q_in_bounds.select(raw16, c_zero_v16half)
                    q_b_packs.append(q_val16)

            def _get_q_step(ks_val):
                if const_expr(Q_IN_LDS):
                    return _lds_load_v16(q_lds_lane_base + fx.Int32(ks_val * K_STEP_QK))
                return q_b_packs[ks_val]

            # ---- Constants & softmax scaling ----
            c_neg_inf = fx.Float32(float("-inf"))
            c_neg_large = fx.Float32(-1.0e30)
            c_empty_thresh = fx.Float32(-1.0e29)
            c_zero_f = fx.Float32(0.0)
            c_one_f = fx.Float32(1.0)
            c_log2e = fx.Float32(LOG2E)
            c_ln2 = fx.Float32(LN2)
            c_zero_v8f32 = Vec.filled(8, 0.0, fx.Float32)
            width_i32 = fx.Int32(WARP_SIZE)
            shuf_16_i32 = fx.Int32(16)

            if const_expr(HAS_SOFTCAP and HAS_SCORE_MOD):
                # score_mod already receives s_raw * sm_scale; do not double-scale in softcap.
                pre_tanh_scale = (c_one_f / softcap_val) * fx.Float32(2.0 * LOG2E)
                eff_scale_log2 = c_log2e
            elif const_expr(HAS_SOFTCAP):
                pre_tanh_scale = (sm_scale / softcap_val) * fx.Float32(2.0 * LOG2E)
                eff_scale_log2 = c_log2e
            elif const_expr(HAS_SCORE_MOD):
                eff_scale_log2 = c_log2e
            else:
                eff_scale_log2 = sm_scale * c_log2e

            def reduction_peer(v_f32):
                return fx.Float32(v_f32).shuffle_xor(shuf_16_i32, width_i32)

            # ---- Bottom-right causal & sliding-window KV loop bounds ----
            causal_offset_i64 = seq_len_kv_i64 - seq_len_q_i64
            causal_offset_i32 = fx.Int32(causal_offset_i64)
            q_diag_i32 = q_row_i32 + causal_offset_i32

            if const_expr(HAS_WINDOW_LEFT):
                win_left_i64 = fx.Int64(window_left)
                raw_kv_min = q_tile_tok_start + causal_offset_i64 - win_left_i64
                clamped_min = (raw_kv_min > fx.Int64(0)).select(raw_kv_min, fx.Int64(0))
                kv_tile_min = (clamped_min // fx.Int64(BLOCK_N)) * fx.Int64(BLOCK_N)
                col_min_i32 = q_diag_i32 - window_left
                tile_max_col_min_i32 = (
                    fx.Int32(q_tile_tok_end_excl - fx.Int64(1))
                    + causal_offset_i32
                    - window_left
                )
                wave_kv_min_i32 = (
                    fx.Int32(q_start + wave_q_offset) // fx.Int32(GROUP_SIZE)
                    if const_expr(PACK_GQA)
                    else fx.Int32(q_start + wave_q_offset)
                ) + causal_offset_i32 - window_left
            else:
                kv_tile_min = fx.Int64(0)
                col_min_i32 = fx.Int32(0)

            if const_expr(HAS_WINDOW_RIGHT):
                win_right_i64 = fx.Int64(window_right)
                raw_kv_max = (
                    (q_tile_tok_end_excl - fx.Int64(1))
                    + causal_offset_i64
                    + win_right_i64
                    + fx.Int64(1)
                )
                pos_kv_max = (raw_kv_max > fx.Int64(0)).select(raw_kv_max, fx.Int64(0))
                kv_tile_max = (pos_kv_max < seq_len_kv_i64).select(
                    pos_kv_max, seq_len_kv_i64
                )
                col_max_i32 = q_diag_i32 + window_right
                tile_min_col_max_i32 = (
                    fx.Int32(q_tile_tok_start) + causal_offset_i32 + window_right
                )
                wave_kv_limit_i32 = (
                    fx.Int32(wave_tok_end_excl - fx.Int64(1))
                    + causal_offset_i32
                    + window_right
                    + fx.Int32(1)
                )
            else:
                kv_tile_max = seq_len_kv_i64
                col_max_i32 = seq_len_kv_i32 - fx.Int32(1)

            kv_tile_min_clamped = (kv_tile_min < kv_tile_max).select(
                kv_tile_min, kv_tile_max
            )

            # SeqlenInfoQK exposed to score_mod / mask_mod.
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

            k_lds_lane_base = fx.Int32(LDS_K_BASE) + lane16_i32 * fx.Int32(K_STRIDE)

            def _load_k_step(ks_val):
                packs = []
                for st_idx in range_constexpr(N_SUB_TILES):
                    st_base_row = st_idx * K_SUB_N
                    off_a = st_base_row * K_STRIDE + ks_val * K_STEP_QK
                    off_b = (st_base_row + 16) * K_STRIDE + ks_val * K_STEP_QK
                    packs.append(_lds_load_v16(k_lds_lane_base + fx.Int32(off_a)))
                    packs.append(_lds_load_v16(k_lds_lane_base + fx.Int32(off_b)))
                return packs

            def _process_kv_tile(
                kv_block_start,
                m_running,
                l_running,
                o_accs,
                k_vecs_cur,
                *,
                apply_mask_mod_tile: bool,
                do_prefetch_k_next: bool,
                kv_bound=None,
            ):
                # Stage K tile in LDS, launch async V global load BEFORE _lds_barrier()
                # so V fetch overlaps with LDS store drain + barrier wait + GEMM1 + Softmax!
                if const_expr(Q_IN_LDS):
                    coop_load_and_store_k_lds_streaming(kv_block_start, kv_bound=kv_bound)
                else:
                    coop_store_k_lds(k_vecs_cur)
                    v_vecs_cur = coop_load_v_global(kv_block_start, kv_bound=kv_bound)
                _lds_barrier()

                kv_start_i32 = fx.Int32(kv_block_start)
                wave_has_q = (q_start + wave_q_offset) < active_q_rows
                if const_expr(HAS_WINDOW_RIGHT and HAS_WINDOW_LEFT and not HAS_BLOCK_SPARSE):
                    wave_needs_kv_tile = (
                        wave_has_q
                        & (kv_start_i32 < wave_kv_limit_i32)
                        & ((kv_start_i32 + fx.Int32(BLOCK_N)) > wave_kv_min_i32)
                    )
                elif const_expr(HAS_WINDOW_RIGHT and not HAS_BLOCK_SPARSE):
                    wave_needs_kv_tile = wave_has_q & (kv_start_i32 < wave_kv_limit_i32)
                elif const_expr(HAS_WINDOW_LEFT and not HAS_BLOCK_SPARSE):
                    wave_needs_kv_tile = wave_has_q & (
                        (kv_start_i32 + fx.Int32(BLOCK_N)) > wave_kv_min_i32
                    )
                else:
                    wave_needs_kv_tile = wave_has_q

                p_packs_flat = [c_zero_v16half for _ in range(NUM_S_ACCS)]

                if wave_needs_kv_tile:
                    s_accs = [c_zero_v8f32 for _ in range(NUM_S_ACCS)]
                    cur_k_packs = _load_k_step(0)
                    for ks in range_constexpr(K_STEPS_QK):
                        has_next_k = const_expr(ks + 1 < K_STEPS_QK)
                        if const_expr(has_next_k):
                            next_k_packs = _load_k_step(ks + 1)
                        q_ks_pack = _get_q_step(ks)
                        for st_idx in range_constexpr(N_SUB_TILES):
                            acc_idx_a = st_idx * 2
                            acc_idx_b = st_idx * 2 + 1
                            s_accs[acc_idx_a] = wmma_acc(
                                cur_k_packs[acc_idx_a], q_ks_pack, s_accs[acc_idx_a]
                            )
                            s_accs[acc_idx_b] = wmma_acc(
                                cur_k_packs[acc_idx_b], q_ks_pack, s_accs[acc_idx_b]
                            )
                        rocdl.sched_barrier(0)
                        if const_expr(has_next_k):
                            cur_k_packs = next_k_packs

                    s_raw = []
                    for acc in range_constexpr(NUM_S_ACCS):
                        for r in range_constexpr(8):
                            s_raw.append(fx.Vector(s_accs[acc])[r])

                    klane_off_i32 = klane_i32
                    q_idx_arg = (
                        q_mod_idx_clamped
                        if const_expr(NUM_AUX_TENSORS > 0)
                        else q_row_i32
                    )

                    # ---- Optional user score_mod (receives pre-scaled FP32 score) ----
                    if const_expr(HAS_SCORE_MOD):
                        s_mod = []
                        for acc in range_constexpr(NUM_S_ACCS):
                            for r in range_constexpr(8):
                                idx = acc * 8 + r
                                col_i32 = (
                                    kv_start_i32
                                    + fx.Int32(acc * 16 + 2 * r)
                                    + klane_off_i32
                                )
                                kv_idx_arg = (
                                    (col_i32 < max_k_idx_clamp).select(
                                        col_i32, max_k_idx_clamp
                                    )
                                    if const_expr(NUM_AUX_TENSORS > 0)
                                    else col_i32
                                )
                                s_pre = s_raw[idx] * sm_scale
                                s_out = fx.Float32(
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
                                # Normalize any -inf returned by user score_mod to c_neg_large.
                                s_out = (s_out < c_empty_thresh).select(c_neg_large, s_out)
                                s_mod.append(s_out)
                        s_raw = s_mod

                    # ---- Optional logit softcap: softcap * tanh(s * scale / softcap) ----
                    if const_expr(HAS_SOFTCAP):
                        s_capped = []
                        for idx in range_constexpr(NUM_S_VALS):
                            x_scaled = s_raw[idx] * pre_tanh_scale
                            abs_x = fx.absf(x_scaled)
                            t = fx.exp2(c_zero_f - abs_x, fastmath="fast")
                            abs_th = (c_one_f - t) / (c_one_f + t)
                            th = (x_scaled >= c_zero_f).select(abs_th, c_zero_f - abs_th)
                            capped = th * softcap_val
                            if const_expr(HAS_SCORE_MOD):
                                capped = (s_raw[idx] < c_empty_thresh).select(c_neg_large, capped)
                            s_capped.append(capped)
                        s_raw = s_capped

                    # ---- Masking (skipped completely on interior tiles unless mask_mod active) ----
                    kv_end_i32 = kv_start_i32 + fx.Int32(BLOCK_N)
                    needs_tail = kv_end_i32 > seq_len_kv_i32
                    if const_expr(HAS_MASK_MOD and apply_mask_mod_tile):
                        tile_needs_mask = True
                    elif const_expr(HAS_WINDOW_RIGHT and HAS_WINDOW_LEFT):
                        tile_needs_mask = (
                            needs_tail
                            | (kv_end_i32 - fx.Int32(1) > tile_min_col_max_i32)
                            | (kv_start_i32 < tile_max_col_min_i32)
                        )
                    elif const_expr(HAS_WINDOW_RIGHT):
                        tile_needs_mask = needs_tail | (
                            kv_end_i32 - fx.Int32(1) > tile_min_col_max_i32
                        )
                    elif const_expr(HAS_WINDOW_LEFT):
                        tile_needs_mask = needs_tail | (
                            kv_start_i32 < tile_max_col_min_i32
                        )
                    else:
                        tile_needs_mask = needs_tail

                    if tile_needs_mask:
                        s_masked = []
                        for acc in range_constexpr(NUM_S_ACCS):
                            for r in range_constexpr(8):
                                idx = acc * 8 + r
                                col_i32 = (
                                    kv_start_i32
                                    + fx.Int32(acc * 16 + 2 * r)
                                    + klane_off_i32
                                )
                                oob = col_i32 >= seq_len_kv_i32
                                if const_expr(HAS_WINDOW_RIGHT):
                                    oob = oob | (col_i32 > col_max_i32)
                                if const_expr(HAS_WINDOW_LEFT):
                                    oob = oob | (col_i32 < col_min_i32)
                                if const_expr(HAS_MASK_MOD and apply_mask_mod_tile):
                                    kv_idx_arg = (
                                        (col_i32 < max_k_idx_clamp).select(
                                            col_i32, max_k_idx_clamp
                                        )
                                        if const_expr(NUM_AUX_TENSORS > 0)
                                        else col_i32
                                    )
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
                                s_masked.append(oob.select(c_neg_large, s_raw[idx]))
                        s_raw = s_masked

                    # ---- Online Softmax with FA4 conditional O-rescaling ----
                    local_max = s_raw[0]
                    for r in range_constexpr(NUM_S_VALS - 1):
                        local_max = _fmax(local_max, s_raw[r + 1])
                    peer_max = reduction_peer(local_max)
                    row_max = _fmax(local_max, peer_max)
                    m_candidate = _fmax(m_running, row_max)

                    m_cand_is_empty = m_candidate < c_empty_thresh
                    m_run_is_empty = m_running < c_empty_thresh
                    m_cand_safe = m_cand_is_empty.select(c_zero_f, m_candidate)

                    diff_m_scaled = (m_running - m_cand_safe) * eff_scale_log2

                    if const_expr(RESCALE_THRESHOLD > 0.0):
                        skip_rescale = (~m_run_is_empty) & (
                            diff_m_scaled >= fx.Float32(-RESCALE_THRESHOLD)
                        )
                        m_new = skip_rescale.select(m_running, m_candidate)
                        m_new_safe = (m_new < c_empty_thresh).select(c_zero_f, m_new)
                        lane_needs_rescale = (~skip_rescale) & (~m_run_is_empty)
                        any_rescale_mask = fx.Int32(
                            rocdl.ballot(
                                T.i32, extract_to_ir_values(lane_needs_rescale)[0]
                            )
                        )
                        wave_needs_rescale = any_rescale_mask != fx.Int32(0)
                        corr = m_run_is_empty.select(c_zero_f, c_one_f)
                    else:
                        m_new = m_candidate
                        m_new_safe = m_cand_safe
                        corr = m_run_is_empty.select(
                            c_zero_f, fx.exp2(diff_m_scaled, fastmath="fast")
                        )
                        wave_needs_rescale = True

                    neg_scaled_max = c_zero_f - (eff_scale_log2 * m_new_safe)

                    # Compute exp2 and pack each 8-element slice immediately into half/bf16
                    # so only 8 FP32 probabilities are live at once (saves 24 VGPRs -> 0 spills at D=256!).
                    p_packs_tmp = []
                    local_sum = c_zero_f
                    for st_idx in range_constexpr(N_SUB_TILES):
                        for pks in range_constexpr(PV_K_STEPS):
                            acc_idx = st_idx * 2 + pks
                            p_base = acc_idx * 8
                            p_slice = []
                            for j in range_constexpr(8):
                                r = p_base + j
                                diff = fx.math.fma(s_raw[r], eff_scale_log2, neg_scaled_max)
                                if const_expr(EX2_EMU_FREQ > 0 and (r % EX2_EMU_FREQ == 0)):
                                    p = _exp2_poly(diff)
                                else:
                                    p = fx.exp2(diff, fastmath="fast")
                                p_slice.append(p)
                                local_sum = local_sum + p
                            p_packs_tmp.append(_pack_p_v16_gfx11(p_slice))
                    p_packs_flat = p_packs_tmp

                    peer_sum = reduction_peer(local_sum)
                    tile_sum = local_sum + peer_sum

                    if const_expr(RESCALE_THRESHOLD > 0.0):
                        if wave_needs_rescale:
                            corr_raw = fx.exp2(diff_m_scaled, fastmath="fast")
                            corr = skip_rescale.select(
                                c_one_f, m_run_is_empty.select(c_zero_f, corr_raw)
                            )
                            corr_vec = Vec.from_elements([corr], fx.Float32).broadcast_to(8)
                            o_tmp_r = [
                                o_accs[dc] * corr_vec for dc in range_constexpr(D_CHUNKS)
                            ]
                            o_accs = o_tmp_r
                    else:
                        corr_vec = Vec.from_elements([corr], fx.Float32).broadcast_to(8)
                        o_tmp_r = [
                            o_accs[dc] * corr_vec for dc in range_constexpr(D_CHUNKS)
                        ]
                        o_accs = o_tmp_r

                    m_running = m_new
                    l_running = corr * l_running + tile_sum

                # If K and V share one LDS arena, ensure all waves finished GEMM1 K reads.
                if const_expr(SHARE_KV_LDS):
                    _lds_barrier()

                # ---- Store V transposed in LDS, launch next K prefetch BEFORE _lds_barrier() ----
                if const_expr(Q_IN_LDS):
                    coop_load_and_store_v_lds_streaming(kv_block_start, kv_bound=kv_bound)
                else:
                    coop_store_v_lds_transposed(v_vecs_cur)

                k_vecs_next = None
                if const_expr(do_prefetch_k_next):
                    next_kv_start = fx.Int64(kv_block_start) + fx.Int64(BLOCK_N)
                    k_vecs_next = coop_load_k_global(next_kv_start, kv_bound=kv_bound)

                _lds_barrier()

                # ---- GEMM2: O += V_T @ P (continuous 2-deep cross-boundary ring buffer!) ----
                if wave_needs_kv_tile:
                    o_tmp = list(o_accs)
                    steps = [
                        (pks, st_idx, dc)
                        for pks in range_constexpr(PV_K_STEPS)
                        for st_idx in range_constexpr(N_SUB_TILES)
                        for dc in range_constexpr(D_CHUNKS)
                    ]
                    PREF_DEPTH = min(2, len(steps))
                    v_ring = [
                        _load_v_transposed(steps[i][1] * K_SUB_N, steps[i][0], steps[i][2])
                        for i in range_constexpr(PREF_DEPTH)
                    ]
                    for i in range_constexpr(len(steps)):
                        pks, st_idx, dc = steps[i]
                        p_cur = p_packs_flat[st_idx * PV_K_STEPS + pks]
                        o_tmp[dc] = wmma_acc(v_ring[i % PREF_DEPTH], p_cur, o_tmp[dc])
                        if const_expr(i + PREF_DEPTH < len(steps)):
                            npks, nst, ndc = steps[i + PREF_DEPTH]
                            v_ring[i % PREF_DEPTH] = _load_v_transposed(
                                nst * K_SUB_N, npks, ndc
                            )
                        if const_expr((i % 2) == 1 or i + 1 == len(steps)):
                            rocdl.sched_barrier(0)
                    o_accs = o_tmp

                if const_expr(SHARE_KV_LDS):
                    _lds_barrier()

                return m_running, l_running, o_accs, k_vecs_next

            # ---- Main KV Loop (Block-Sparse OR Dense/Window/Split-KV) ----
            if const_expr(HAS_BLOCK_SPARSE):
                sp_mc_ptr = as_global_ptr(SP_MASK_CNT, fx.Int32)
                sp_mi_ptr = as_global_ptr(SP_MASK_IDX, fx.Int32)
                sp_h = kv_head_idx if const_expr(SPARSE_USES_KV_HEAD or PACK_GQA) else q_head_block
                sp_m = (
                    q_tile_tok_start // fx.Int64(SPARSE_BM)
                    if const_expr(PACK_GQA)
                    else q_tile_idx // fx.Int64(Q_SUB_BLOCKS)
                )

                sp_state = [c_neg_large, c_zero_f] + [
                    c_zero_v8f32 for _ in range_constexpr(D_CHUNKS)
                ]

                if const_expr(HAS_FULL_BLOCKS):
                    sp_fc_ptr = as_global_ptr(SP_FULL_CNT, fx.Int32)
                    sp_fi_ptr = as_global_ptr(SP_FULL_IDX, fx.Int32)
                    full_cnt_total = fx.Int64(
                        fx.ptr_load(
                            sp_fc_ptr
                            + (batch_idx * sp_fc_sb + sp_h * sp_fc_sh + sp_m * sp_fc_sm)
                        )
                    )
                    if const_expr(SPLIT_KV):
                        ns_i64 = fx.Int64(num_splits)
                        f_per = (full_cnt_total + ns_i64 - fx.Int64(1)) // ns_i64
                        f_start = split_idx * f_per
                        f_start = (f_start < full_cnt_total).select(f_start, full_cnt_total)
                        f_end = f_start + f_per
                        f_end = (f_end < full_cnt_total).select(f_end, full_cnt_total)
                    else:
                        f_start = fx.Int64(0)
                        f_end = full_cnt_total

                    fi_row_base = batch_idx * sp_fi_sb + sp_h * sp_fi_sh + sp_m * sp_fi_sm
                    for bi, st in range(f_start, f_end, fx.Int64(1), init=sp_state):
                        m_r = st[0]
                        l_r = st[1]
                        o_a = [st[2 + dc] for dc in range_constexpr(D_CHUNKS)]
                        kv_blk = fx.Int64(fx.ptr_load(sp_fi_ptr + (fi_row_base + fx.Int64(bi))))
                        for sub in range_constexpr(KV_SUB_BLOCKS):
                            kv_bs = kv_blk * fx.Int64(SPARSE_BN) + fx.Int64(sub * BLOCK_N)
                            k_vecs_c = None if const_expr(Q_IN_LDS) else coop_load_k_global(kv_bs)
                            m_r, l_r, o_a, _ = _process_kv_tile(
                                kv_bs,
                                m_r,
                                l_r,
                                o_a,
                                k_vecs_c,
                                apply_mask_mod_tile=False,
                                do_prefetch_k_next=False,
                            )
                        sp_state = yield [m_r, l_r] + o_a

                mask_cnt_total = fx.Int64(
                    fx.ptr_load(
                        sp_mc_ptr
                        + (batch_idx * sp_mc_sb + sp_h * sp_mc_sh + sp_m * sp_mc_sm)
                    )
                )
                if const_expr(SPLIT_KV):
                    ns_i64 = fx.Int64(num_splits)
                    m_per = (mask_cnt_total + ns_i64 - fx.Int64(1)) // ns_i64
                    m_start = split_idx * m_per
                    m_start = (m_start < mask_cnt_total).select(m_start, mask_cnt_total)
                    m_end = m_start + m_per
                    m_end = (m_end < mask_cnt_total).select(m_end, mask_cnt_total)
                else:
                    m_start = fx.Int64(0)
                    m_end = mask_cnt_total

                mi_row_base = batch_idx * sp_mi_sb + sp_h * sp_mi_sh + sp_m * sp_mi_sm
                for bi, st in range(m_start, m_end, fx.Int64(1), init=sp_state):
                    m_r = st[0]
                    l_r = st[1]
                    o_a = [st[2 + dc] for dc in range_constexpr(D_CHUNKS)]
                    kv_blk = fx.Int64(fx.ptr_load(sp_mi_ptr + (mi_row_base + fx.Int64(bi))))
                    for sub in range_constexpr(KV_SUB_BLOCKS):
                        kv_bs = kv_blk * fx.Int64(SPARSE_BN) + fx.Int64(sub * BLOCK_N)
                        k_vecs_c = None if const_expr(Q_IN_LDS) else coop_load_k_global(kv_bs)
                        m_r, l_r, o_a, _ = _process_kv_tile(
                            kv_bs,
                            m_r,
                            l_r,
                            o_a,
                            k_vecs_c,
                            apply_mask_mod_tile=True,
                            do_prefetch_k_next=False,
                        )
                    loop_results = yield [m_r, l_r] + o_a
            else:
                if const_expr(SPLIT_KV):
                    total_kv_tiles = (
                        kv_tile_max - kv_tile_min_clamped + fx.Int64(BLOCK_N - 1)
                    ) // fx.Int64(BLOCK_N)
                    ns_i64 = fx.Int64(num_splits)
                    tiles_per_split = (total_kv_tiles + ns_i64 - fx.Int64(1)) // ns_i64
                    s_tile_start = split_idx * tiles_per_split
                    s_tile_start_c = (s_tile_start < total_kv_tiles).select(
                        s_tile_start, total_kv_tiles
                    )
                    s_tile_end_raw = s_tile_start + tiles_per_split
                    s_tile_end = (s_tile_end_raw < total_kv_tiles).select(
                        s_tile_end_raw, total_kv_tiles
                    )
                    loop_kv_start = kv_tile_min_clamped + s_tile_start_c * fx.Int64(BLOCK_N)
                    loop_kv_end_raw = kv_tile_min_clamped + s_tile_end * fx.Int64(BLOCK_N)
                    loop_kv_end = (loop_kv_end_raw < kv_tile_max).select(
                        loop_kv_end_raw, kv_tile_max
                    )
                    loop_kv_start = (loop_kv_start < loop_kv_end).select(
                        loop_kv_start, loop_kv_end
                    )
                else:
                    loop_kv_start = kv_tile_min_clamped
                    loop_kv_end = kv_tile_max

                if const_expr(PREFETCH_K):
                    k_vecs_init = coop_load_k_global(loop_kv_start, kv_bound=loop_kv_end)

                init_args = [c_neg_large, c_zero_f]
                for _ in range_constexpr(D_CHUNKS):
                    init_args.append(c_zero_v8f32)
                if const_expr(PREFETCH_K):
                    for bi in range_constexpr(NUM_BATCHES_K):
                        init_args.append(k_vecs_init[bi])

                for kv_block_start, inner_iter_args in range(
                    loop_kv_start, loop_kv_end, fx.Int64(BLOCK_N), init=init_args
                ):
                    m_running = inner_iter_args[0]
                    l_running = inner_iter_args[1]
                    o_accs = [inner_iter_args[2 + i] for i in range_constexpr(D_CHUNKS)]

                    if const_expr(PREFETCH_K):
                        k_vecs_cur = [
                            inner_iter_args[2 + D_CHUNKS + bi]
                            for bi in range_constexpr(NUM_BATCHES_K)
                        ]
                    elif const_expr(Q_IN_LDS):
                        k_vecs_cur = None
                    else:
                        k_vecs_cur = coop_load_k_global(kv_block_start, kv_bound=loop_kv_end)

                    m_running, l_running, o_accs, k_vecs_next = _process_kv_tile(
                        kv_block_start,
                        m_running,
                        l_running,
                        o_accs,
                        k_vecs_cur,
                        apply_mask_mod_tile=True,
                        do_prefetch_k_next=PREFETCH_K,
                        kv_bound=loop_kv_end,
                    )

                    yield_args = [m_running, l_running] + o_accs
                    if const_expr(PREFETCH_K):
                        for bi in range_constexpr(NUM_BATCHES_K):
                            yield_args.append(k_vecs_next[bi])
                    loop_results = yield yield_args

            # ---- Epilogue: optional learnable_sink, normalize O, optional LSE ----
            m_final = loop_results[0]
            l_final = loop_results[1]
            o_finals = [loop_results[2 + dc] for dc in range_constexpr(D_CHUNKS)]

            m_final_is_empty = m_final < c_empty_thresh
            m_final_log2 = m_final_is_empty.select(c_neg_large, m_final * eff_scale_log2)
            o_extra_scale = c_one_f

            if const_expr(HAS_SINK):
                sink_val = fx.ptr_load(sink_ptr + fx.Int32(q_head_safe))
                sink_log2 = sink_val * c_log2e
                sink_gt = m_final_is_empty | (sink_log2 > m_final_log2)
                if const_expr(SPLIT_KV):
                    # In Split-KV, fold learnable_sink ONLY into split 0 so combine
                    # receives the exact sink weight once!
                    sink_valid = (sink_log2 > c_empty_thresh) & (split_idx == fx.Int64(0))
                else:
                    sink_valid = sink_log2 > c_empty_thresh
                sink_corr = m_final_is_empty.select(
                    c_zero_f, fx.exp2(m_final_log2 - sink_log2, fastmath="fast")
                )
                l_when_gt = sink_valid.select(l_final * sink_corr + c_one_f, l_final)
                l_when_le = sink_valid.select(
                    l_final + fx.exp2(sink_log2 - m_final_log2, fastmath="fast"),
                    l_final,
                )
                l_final = sink_gt.select(l_when_gt, l_when_le)
                o_extra_scale = sink_gt.select(
                    sink_valid.select(sink_corr, c_one_f), c_one_f
                )
                m_final_log2 = sink_gt.select(
                    sink_valid.select(sink_log2, m_final_log2), m_final_log2
                )

            if const_expr(HAS_SINK):
                row_is_empty = l_final <= c_zero_f
            else:
                row_is_empty = m_final_is_empty | (l_final <= c_zero_f)
            safe_l = row_is_empty.select(c_one_f, l_final)
            inv_l = row_is_empty.select(c_zero_f, o_extra_scale / safe_l)
            inv_l_vec = Vec.from_elements([inv_l], fx.Float32).broadcast_to(8)

            o_split_off = split_idx * stride_o_split if const_expr(SPLIT_KV) else fx.Int64(0)
            if const_expr(HAS_CU_Q):
                o_row_base_off = (
                    o_split_off
                    + (q_seq_start + q_row_safe) * stride_os
                    + q_head_safe * stride_oh
                )
            else:
                o_row_base_off = (
                    o_split_off
                    + batch_idx * stride_ob
                    + q_row_safe * stride_os
                    + q_head_safe * stride_oh
                )

            # Note: shuffle_xor across klane (0 <-> 16) MUST run outside divergent q_in_bounds if-guards!
            c_shuf_16_ep = fx.Int32(16)
            is_hi_klane = klane_i32 != fx.Int32(0)
            o_contig_vecs = []
            for dc in range_constexpr(D_CHUNKS):
                o_norm_vec = Vec(o_finals[dc] * inv_l_vec)
                # Lane in klane=0 holds [d0, d2, d4, d6, d8, d10, d12, d14];
                # Lane in klane=1 holds [d1, d3, d5, d7, d9, d11, d13, d15].
                # Exchange upper/lower 4 elements so klane=0 gets [d0..d7] and klane=1 gets [d8..d15] contiguously!
                reordered = []
                for pair_j in range_constexpr(4):
                    keep_val = is_hi_klane.select(
                        fx.Float32(o_norm_vec[4 + pair_j]), fx.Float32(o_norm_vec[pair_j])
                    )
                    send_val = is_hi_klane.select(
                        fx.Float32(o_norm_vec[pair_j]), fx.Float32(o_norm_vec[4 + pair_j])
                    )
                    recv_val = send_val.shuffle_xor(c_shuf_16_ep, width_i32)
                    ev_f = is_hi_klane.select(recv_val, keep_val)
                    od_f = is_hi_klane.select(keep_val, recv_val)
                    reordered.append(ev_f)
                    reordered.append(od_f)
                o_contig_vecs.append(Vec.from_elements(reordered, fx.Float32))

            if q_in_bounds:
                for dc in range_constexpr(D_CHUNKS):
                    o_c_vec = o_contig_vecs[dc]
                    d_col = fx.Int64(dc * D_CHUNK) + klane * fx.Int64(8)
                    if const_expr(CHECK_HDIM_V_OOB and (dc + 1) * D_CHUNK > HEAD_DIM_V):
                        if klane == fx.Int64(0):
                            if const_expr(SPLIT_KV):
                                lo = Vec.from_elements([o_c_vec[0], o_c_vec[1], o_c_vec[2], o_c_vec[3]], fx.Float32)
                                hi = Vec.from_elements([o_c_vec[4], o_c_vec[5], o_c_vec[6], o_c_vec[7]], fx.Float32)
                                fx.make_view(fx.add_offset(o_elem_ptr, o_row_base_off + d_col), fx.make_layout(4, 1)).store(lo)
                                fx.make_view(fx.add_offset(o_elem_ptr, o_row_base_off + d_col + fx.Int64(4)), fx.make_layout(4, 1)).store(hi)
                            else:
                                _store_global_v8_half(o_elem_ptr, o_row_base_off + d_col, o_c_vec.to(elem_dtype))
                    else:
                        if const_expr(SPLIT_KV):
                            lo = Vec.from_elements([o_c_vec[0], o_c_vec[1], o_c_vec[2], o_c_vec[3]], fx.Float32)
                            hi = Vec.from_elements([o_c_vec[4], o_c_vec[5], o_c_vec[6], o_c_vec[7]], fx.Float32)
                            fx.make_view(fx.add_offset(o_elem_ptr, o_row_base_off + d_col), fx.make_layout(4, 1)).store(lo)
                            fx.make_view(fx.add_offset(o_elem_ptr, o_row_base_off + d_col + fx.Int64(4)), fx.make_layout(4, 1)).store(hi)
                        else:
                            _store_global_v8_half(o_elem_ptr, o_row_base_off + d_col, o_c_vec.to(elem_dtype))

                if const_expr(RETURN_LSE):
                    if klane == fx.Int64(0):
                        lse_val = row_is_empty.select(
                            c_neg_inf,
                            (m_final_log2 + fx.log2(safe_l, fastmath="fast")) * c_ln2,
                        )
                        lse_split_off = (
                            split_idx * stride_lse_split
                            if const_expr(SPLIT_KV)
                            else fx.Int64(0)
                        )
                        if const_expr(HAS_CU_Q):
                            lse_off = (
                                lse_split_off
                                + q_head_safe * fx.Int64(total_q_tokens)
                                + (q_seq_start + q_row_safe)
                            )
                        else:
                            lse_off = (
                                lse_split_off
                                + (batch_idx * num_heads_q_i64 + q_head_safe)
                                * fx.Int64(total_q_tokens)
                                + q_row_safe
                            )
                        fx.ptr_store(lse_val, lse_ptr + fx.Int64(lse_off))

            if const_expr(FUSED_COMBINE):
                # On GFX11 (RDNA 3.5), global stores track vscnt (not vmcnt), and each wave
                # must drain its store queue + GL0/GL1 to coherent GL2 BEFORE the workgroup
                # barrier allows tid 0 (Wave 0) to publish completion via split_counter!
                llvm_dialect.FenceOp(
                    llvm_dialect.AtomicOrdering.release, syncscope="agent"
                )
                _lds_barrier()

                if tid_i32 == fx.Int32(0):
                    old_done = fx.Int32(
                        fx.atomic_add(split_counter_ptr + block_id, fx.Int32(1))
                    )
                    is_last_i32 = (old_done == (num_splits - fx.Int32(1))).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                    fx.ptr_store(is_last_i32, lds_i32_ptr)
                _lds_barrier()

                do_combine = fx.Int32(fx.ptr_load(lds_i32_ptr)) != fx.Int32(0)
                if do_combine:
                    # Invalidate local L0/L1 caches so loads fetch coherent L2 partial results.
                    llvm_dialect.FenceOp(
                        llvm_dialect.AtomicOrdering.acquire, syncscope="agent"
                    )
                    rem_rows = active_q_rows - q_start
                    tile_rows = (rem_rows < fx.Int64(BLOCK_M)).select(
                        rem_rows, fx.Int64(BLOCK_M)
                    )
                    num_splits_i64 = fx.Int64(num_splits)
                    wave_lse_base = fx.Int32(WARP_SIZE) + wave_id_i32 * fx.Int32(WARP_SIZE)
                    c_zero_v4f32 = Vec.filled(4, 0.0, fx.Float32)
                    c_exp_mask = fx.Int32(0x7F800000)

                    for r_local in range(wave_id, tile_rows, fx.Int64(NUM_WAVES)):
                        r_local_i64 = fx.Int64(r_local)
                        if const_expr(PACK_GQA):
                            r_packed = q_start + r_local_i64
                            r_q = r_packed // fx.Int64(GROUP_SIZE)
                            r_h = kv_head_idx * fx.Int64(GROUP_SIZE) + (
                                r_packed % fx.Int64(GROUP_SIZE)
                            )
                        else:
                            r_q = q_start + r_local_i64
                            r_h = q_head_block

                        if const_expr(HAS_CU_Q):
                            op_row_base = (q_seq_start + r_q) * stride_os + r_h * stride_oh
                            lp_row_base = r_h * fx.Int64(total_q_tokens) + (q_seq_start + r_q)
                            of_row_base = (q_seq_start + r_q) * stride_of_s + r_h * stride_of_h
                        else:
                            op_row_base = batch_idx * stride_ob + r_q * stride_os + r_h * stride_oh
                            lp_row_base = (
                                (batch_idx * num_heads_q_i64 + r_h) * fx.Int64(total_q_tokens)
                                + r_q
                            )
                            of_row_base = (
                                batch_idx * stride_of_b + r_q * stride_of_s + r_h * stride_of_h
                            )

                        # Pass 1: 32 lanes load LSE_PARTIAL[0..num_splits-1] in parallel,
                        # filter -inf/NaN via bitwise exponent check (immune to fast-math ninf),
                        # cache into wave-local LDS slice, and reduce lse_max across Wave32.
                        lane_in_splits = lane < num_splits_i64
                        safe_s = lane_in_splits.select(lane, fx.Int64(0))
                        lse_raw = fx.Float32(
                            fx.ptr_load(lse_ptr + (lp_row_base + safe_s * stride_lse_split))
                        )
                        lse_bits = lse_raw.bitcast(fx.Int32)
                        lse_is_finite = (lse_bits & c_exp_mask) != c_exp_mask
                        lse_valid = lane_in_splits & lse_is_finite & (lse_raw > c_empty_thresh)
                        lse_safe = lse_valid.select(lse_raw, c_neg_large)
                        fx.ptr_store(lse_safe, lds_f32_ptr + (wave_lse_base + fx.Int32(lane)))

                        lse_max = lse_safe
                        for xor_mask in (16, 8, 4, 2, 1):
                            peer_m = fx.Float32(lse_max).shuffle_xor(
                                fx.Int32(xor_mask), width_i32
                            )
                            lse_max = _fmax(lse_max, peer_m)
                        rocdl.s_waitcnt(lgkmcnt=0)

                        row_has_valid = lse_max > c_empty_thresh

                        # Pass 2: deterministic split order weighted sum from hot L2 cache.
                        acc_init = [c_zero_f] + [
                            c_zero_v4f32 for _ in range_constexpr(COMBINE_ITERS_D)
                        ]
                        sum_w_final = c_zero_f
                        accs_final = [
                            c_zero_v4f32 for _ in range_constexpr(COMBINE_ITERS_D)
                        ]
                        if row_has_valid:
                            for s, st in range(
                                fx.Int64(0), num_splits_i64, fx.Int64(1), init=acc_init
                            ):
                                s_i64 = fx.Int64(s)
                                sum_w = st[0]
                                accs = [
                                    st[1 + ci] for ci in range_constexpr(COMBINE_ITERS_D)
                                ]
                                lse_s = fx.Float32(
                                    fx.ptr_load(
                                        lds_f32_ptr + (wave_lse_base + fx.Int32(s_i64))
                                    )
                                )
                                split_valid = lse_s > c_empty_thresh
                                if split_valid:
                                    w = fx.exp2((lse_s - lse_max) * c_log2e, fastmath="fast")
                                    sum_w = sum_w + w
                                    w_vec = Vec.from_elements([w], fx.Float32).broadcast_to(4)
                                    split_op_base = op_row_base + s_i64 * stride_o_split
                                    new_accs = []
                                    for ci in range_constexpr(COMBINE_ITERS_D):
                                        chunk_idx = lane + fx.Int64(ci * WARP_SIZE)
                                        d_off = chunk_idx * fx.Int64(4)
                                        if const_expr(COMBINE_NEEDS_D_GUARD):
                                            d_valid = chunk_idx < fx.Int64(COMBINE_NUM_D4)
                                            safe_off = d_valid.select(d_off, fx.Int64(0))
                                        else:
                                            safe_off = d_off
                                        val_v = Vec(
                                            fx.make_view(
                                                fx.add_offset(
                                                    o_elem_ptr, split_op_base + safe_off
                                                ),
                                                fx.make_layout(4, 1),
                                            ).load()
                                        )
                                        new_accs.append(accs[ci] + val_v * w_vec)
                                    accs = new_accs
                                acc_res = yield [sum_w] + accs
                            sum_w_final = acc_res[0]
                            accs_final = [
                                acc_res[1 + ci] for ci in range_constexpr(COMBINE_ITERS_D)
                            ]

                        row_ok = row_has_valid & (sum_w_final > c_zero_f)
                        safe_sum = row_ok.select(sum_w_final, c_one_f)
                        inv_sum = row_ok.select(c_one_f / safe_sum, c_zero_f)
                        inv_vec = Vec.from_elements([inv_sum], fx.Float32).broadcast_to(4)

                        for ci in range_constexpr(COMBINE_ITERS_D):
                            chunk_idx = lane + fx.Int64(ci * WARP_SIZE)
                            d_off = chunk_idx * fx.Int64(4)
                            norm_v = accs_final[ci] * inv_vec
                            out_v = Vec(norm_v).to(elem_dtype)
                            if const_expr(COMBINE_NEEDS_D_GUARD):
                                if chunk_idx < fx.Int64(COMBINE_NUM_D4):
                                    fx.make_view(
                                        fx.add_offset(o_final_ptr, of_row_base + d_off),
                                        fx.make_layout(4, 1),
                                    ).store(out_v)
                            else:
                                fx.make_view(
                                    fx.add_offset(o_final_ptr, of_row_base + d_off),
                                    fx.make_layout(4, 1),
                                ).store(out_v)

                        if const_expr(WRITE_FINAL_LSE):
                            if lane == fx.Int64(0):
                                lse_out = row_ok.select(
                                    lse_max + fx.log2(safe_sum, fastmath="fast") * c_ln2,
                                    c_neg_inf,
                                )
                                fx.ptr_store(lse_out, lse_final_ptr + lp_row_base)

                    _lds_barrier()
                    if tid_i32 == fx.Int32(0):
                        fx.ptr_store(fx.Int32(0), split_counter_ptr + block_id)
                        llvm_dialect.FenceOp(
                            llvm_dialect.AtomicOrdering.release, syncscope="agent"
                        )

        if const_expr(HAS_VARLEN_Q):
            if q_tile_active:
                _run_workgroup_body()
        else:
            _run_workgroup_body()

    @flyc.jit
    def launch_fa4_fwd(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,
        LSE: fx.Tensor,
        O_FINAL: fx.Tensor,
        LSE_FINAL: fx.Tensor,
        SPLIT_COUNTER: fx.Tensor,
        SINK: fx.Tensor,
        CU_SEQLENS_Q: fx.Tensor,
        CU_SEQLENS_K: fx.Tensor,
        SEQUSED_Q: fx.Tensor,
        SEQUSED_K: fx.Tensor,
        SP_MASK_CNT: fx.Tensor,
        SP_MASK_IDX: fx.Tensor,
        SP_FULL_CNT: fx.Tensor,
        SP_FULL_IDX: fx.Tensor,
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
        num_splits: fx.Int32,
        stride_qb: fx.Int64,
        stride_qs: fx.Int64,
        stride_qh: fx.Int64,
        stride_kb: fx.Int64,
        stride_ks: fx.Int64,
        stride_kh: fx.Int64,
        stride_vb: fx.Int64,
        stride_vs: fx.Int64,
        stride_vh: fx.Int64,
        stride_ob: fx.Int64,
        stride_os: fx.Int64,
        stride_oh: fx.Int64,
        stride_o_split: fx.Int64,
        stride_lse_split: fx.Int64,
        stride_of_b: fx.Int64,
        stride_of_s: fx.Int64,
        stride_of_h: fx.Int64,
        sp_mc_sb: fx.Int64,
        sp_mc_sh: fx.Int64,
        sp_mc_sm: fx.Int64,
        sp_mi_sb: fx.Int64,
        sp_mi_sh: fx.Int64,
        sp_mi_sm: fx.Int64,
        sp_fc_sb: fx.Int64,
        sp_fc_sh: fx.Int64,
        sp_fc_sm: fx.Int64,
        sp_fi_sb: fx.Int64,
        sp_fi_sh: fx.Int64,
        sp_fi_sm: fx.Int64,
        sm_scale: fx.Float32,
        softcap_val: fx.Float32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        bs_u64 = fx.Uint64(batch_size)
        sq_u64 = fx.Uint64(max_seq_len_q)
        if const_expr(PACK_GQA):
            packed_sq = sq_u64 * fx.Uint64(GROUP_SIZE)
            num_q_tiles = (packed_sq + BLOCK_M - 1) // BLOCK_M
            grid_x = bs_u64 * num_q_tiles * fx.Uint64(num_heads_kv)
        else:
            num_q_tiles = (sq_u64 + BLOCK_M - 1) // BLOCK_M
            grid_x = bs_u64 * num_q_tiles * fx.Uint64(num_heads_q)

        grid_y = fx.Uint64(num_splits) if const_expr(SPLIT_KV) else fx.Uint64(1)

        fa4_fwd_kernel._func.__name__ = kernel_tag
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
            "rocdl.waves_per_eu": waves_per_eu,
            "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
            "passthrough": passthrough_entries,
        }

        launcher = fa4_fwd_kernel(
            Q,
            K,
            V,
            O,
            LSE,
            O_FINAL,
            LSE_FINAL,
            SPLIT_COUNTER,
            SINK,
            CU_SEQLENS_Q,
            CU_SEQLENS_K,
            SEQUSED_Q,
            SEQUSED_K,
            SP_MASK_CNT,
            SP_MASK_IDX,
            SP_FULL_CNT,
            SP_FULL_IDX,
            AUX0,
            AUX1,
            AUX2,
            AUX3,
            AUX_STRIDES,
            AUX_SCALARS_I32,
            AUX_SCALARS_F32,
            num_heads_q,
            num_heads_kv,
            max_seq_len_q,
            max_seq_len_kv,
            total_q_tokens,
            num_splits,
            stride_qb,
            stride_qs,
            stride_qh,
            stride_kb,
            stride_ks,
            stride_kh,
            stride_vb,
            stride_vs,
            stride_vh,
            stride_ob,
            stride_os,
            stride_oh,
            stride_o_split,
            stride_lse_split,
            stride_of_b,
            stride_of_s,
            stride_of_h,
            sp_mc_sb,
            sp_mc_sh,
            sp_mc_sm,
            sp_mi_sb,
            sp_mi_sh,
            sp_mi_sm,
            sp_fc_sb,
            sp_fc_sh,
            sp_fc_sm,
            sp_fi_sb,
            sp_fi_sh,
            sp_fi_sm,
            sm_scale,
            softcap_val,
            window_left,
            window_right,
            value_attrs=kernel_attrs,
        )
        launcher.launch(grid=(grid_x, grid_y, 1), block=(BLOCK_SIZE, 1, 1), stream=stream)

    launch_fa4_fwd.compile_hints = {
        "fast_fp_math": fast_fp_math,
        "unsafe_fp_math": unsafe_fp_math,
        "llvm_options": {"enable-post-misched": False, "lsr-drop-solution": True},
    }

    def _launch(*args, **kwargs):
        stream = kwargs.pop("stream", fx.Stream(None))
        run_compiled(launch_fa4_fwd, *args, stream)

    _launch._jit_fn = launch_fa4_fwd
    return _launch


from ..cache_utils import register_lru_cache as _register_lru_cache


@_register_lru_cache(maxsize=256)
def get_cached_fa4_fwd_gfx1151(
    device_index: int,
    head_dim: int,
    head_dim_v: int,
    group_size: int,
    causal: bool,
    dtype_str: str,
    has_window_left: bool,
    has_window_right: bool,
    has_softcap: bool,
    has_sink: bool,
    pack_gqa: bool,
    return_lse: bool,
    block_m: int,
    block_n: int,
    waves_per_eu: int,
    rescale_threshold: float,
    ex2_emu_freq: int,
    prefetch_k: bool,
    q_in_lds: bool,
    has_cu_seqlens_q: bool,
    has_cu_seqlens_k: bool,
    has_seqused_q: bool,
    has_seqused_k: bool,
    split_kv: bool,
    fused_combine: bool = False,
    write_final_lse: bool = False,
    score_mod: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensor_specs: Tuple[Tuple[str, int], ...] = (),
    aux_scalar_specs: Tuple[str, ...] = (),
    has_block_sparse: bool = False,
    has_full_blocks: bool = False,
    sparse_block_m: int = 0,
    sparse_block_n: int = 0,
    sparse_uses_kv_head: bool = False,
):
    from ..cache_utils import get_persistent_launcher

    spec_key = (
        head_dim,
        head_dim_v,
        group_size,
        causal,
        dtype_str,
        has_window_left,
        has_window_right,
        has_softcap,
        has_sink,
        pack_gqa,
        return_lse,
        block_m,
        block_n,
        waves_per_eu,
        rescale_threshold,
        ex2_emu_freq,
        prefetch_k,
        q_in_lds,
        has_cu_seqlens_q,
        has_cu_seqlens_k,
        has_seqused_q,
        has_seqused_k,
        split_kv,
        fused_combine,
        write_final_lse,
        score_mod,
        mask_mod,
        aux_tensor_specs,
        aux_scalar_specs,
        has_block_sparse,
        has_full_blocks,
        sparse_block_m,
        sparse_block_n,
        sparse_uses_kv_head,
    )
    return get_persistent_launcher(
        kernel_family="fa4_fwd_gfx1151",
        device_index=device_index,
        source_files=(__file__,),
        spec_key=spec_key,
        disk_cacheable=(score_mod is None and mask_mod is None),
        builder_fn=lambda: build_fa4_fwd_gfx1151_module(
            head_dim=head_dim,
            head_dim_v=head_dim_v,
            group_size=group_size,
            causal=causal,
            dtype_str=dtype_str,
            has_window_left=has_window_left,
            has_window_right=has_window_right,
            has_softcap=has_softcap,
            has_sink=has_sink,
            pack_gqa=pack_gqa,
            return_lse=return_lse,
            block_m=block_m,
            block_n=block_n,
            waves_per_eu=waves_per_eu,
            rescale_threshold=rescale_threshold,
            ex2_emu_freq=ex2_emu_freq,
            prefetch_k=prefetch_k,
            q_in_lds=q_in_lds,
            has_cu_seqlens_q=has_cu_seqlens_q,
            has_cu_seqlens_k=has_cu_seqlens_k,
            has_seqused_q=has_seqused_q,
            has_seqused_k=has_seqused_k,
            split_kv=split_kv,
            fused_combine=fused_combine,
            write_final_lse=write_final_lse,
            score_mod=score_mod,
            mask_mod=mask_mod,
            aux_tensor_specs=aux_tensor_specs,
            aux_scalar_specs=aux_scalar_specs,
            has_block_sparse=has_block_sparse,
            has_full_blocks=has_full_blocks,
            sparse_block_m=sparse_block_m,
            sparse_block_n=sparse_block_n,
            sparse_uses_kv_head=sparse_uses_kv_head,
        ),
    )


def _prepare_aux_args(aux_tensors, aux_scalars, device):
    """Validate and pack aux_tensors / aux_scalars for kernel launch."""
    import torch

    dummy_i32 = get_dummy_i32(device)
    dummy_f32 = get_dummy_f32(device)

    aux_tensor_list = list(aux_tensors) if aux_tensors is not None else []
    if len(aux_tensor_list) > _MAX_AUX_TENSORS:
        raise ValueError(
            f"At most {_MAX_AUX_TENSORS} aux_tensors supported, got {len(aux_tensor_list)}"
        )
    aux_specs = []
    padded_tensors = []
    stride_vals = [0] * (_MAX_AUX_TENSORS * 4)
    for i, t in enumerate(aux_tensor_list):
        if not isinstance(t, torch.Tensor) or not t.is_cuda or t.device != device:
            raise ValueError(f"aux_tensors[{i}] must be a CUDA tensor on {device}")
        if t.dim() < 1 or t.dim() > 4:
            raise ValueError(f"aux_tensors[{i}] must be 1D..4D, got {t.dim()}D")
        torch_dtype_to_flydsl(t.dtype)  # validates dtype
        t_dl, t_strides = ensure_flydsl_unit_stride(t)
        aux_specs.append((torch_dtype_tag(t.dtype), int(t.dim())))
        padded_tensors.append(t_dl)
        for d in range(t.dim()):
            stride_vals[i * 4 + d] = t_strides[d]
    while len(padded_tensors) < _MAX_AUX_TENSORS:
        padded_tensors.append(dummy_i32)

    if aux_tensor_list:
        aux_strides_t = torch.tensor(stride_vals, dtype=torch.int64, device=device)
    else:
        aux_strides_t = dummy_i32

    scalar_list = list(aux_scalars) if aux_scalars is not None else []
    if len(scalar_list) > _MAX_AUX_SCALARS:
        raise ValueError(
            f"At most {_MAX_AUX_SCALARS} aux_scalars supported, got {len(scalar_list)}"
        )
    scalar_specs = []
    si_vals = [0] * _MAX_AUX_SCALARS
    sf_vals = [0.0] * _MAX_AUX_SCALARS
    for i, v in enumerate(scalar_list):
        _, stag = aux_scalar_to_flydsl_type(v)
        scalar_specs.append(stag)
        if stag == "f32":
            sf_vals[i] = float(v)
        elif stag == "bool":
            si_vals[i] = 1 if v else 0
        else:
            si_vals[i] = int(v)
    if scalar_list:
        aux_si_t = torch.tensor(si_vals, dtype=torch.int32, device=device)
        aux_sf_t = torch.tensor(sf_vals, dtype=torch.float32, device=device)
    else:
        aux_si_t = dummy_i32
        aux_sf_t = dummy_f32

    return (
        tuple(aux_specs),
        tuple(scalar_specs),
        padded_tensors,
        aux_strides_t,
        aux_si_t,
        aux_sf_t,
    )


def _prepare_block_sparse(
    block_sparse_tensors: Optional[BlockSparseTensorsTorch],
    *,
    batch: int,
    num_heads_q: int,
    num_heads_kv: int,
    max_seqlen_q: int,
    device,
):
    """Validate and extract CSR block-sparse tensors + broadcast-aware strides."""
    import torch

    dummy_i32 = get_dummy_i32(device)
    if block_sparse_tensors is None:
        return (
            False,
            False,
            0,
            0,
            False,
            (dummy_i32, dummy_i32, dummy_i32, dummy_i32),
            (0,) * 12,
            None,
        )

    if not isinstance(block_sparse_tensors, BlockSparseTensorsTorch):
        raise TypeError(
            f"block_sparse_tensors must be BlockSparseTensorsTorch, "
            f"got {type(block_sparse_tensors).__name__}"
        )
    if (
        block_sparse_tensors.cu_total_m_blocks is not None
        or block_sparse_tensors.cu_block_idx_offsets is not None
    ):
        raise NotImplementedError(
            "Flattened varlen cu_total_m_blocks / cu_block_idx_offsets is not yet supported "
            "on gfx1201; pass 3D/4D padded (B, H, num_m[, max_k]) block_sparse_tensors"
        )
    mc = block_sparse_tensors.mask_block_cnt
    mi = block_sparse_tensors.mask_block_idx
    fc = block_sparse_tensors.full_block_cnt
    fi = block_sparse_tensors.full_block_idx

    if mc is None or mi is None:
        raise ValueError("block_sparse_tensors requires mask_block_cnt and mask_block_idx")
    if (fc is None) != (fi is None):
        raise ValueError("full_block_cnt and full_block_idx must both be provided or both None")

    for name, t in (("mask_block_cnt", mc), ("mask_block_idx", mi)):
        if not t.is_cuda or t.device != device or t.dtype != torch.int32:
            raise ValueError(f"{name} must be an int32 CUDA tensor on {device}")
    if mc.dim() != 3 or mi.dim() != 4:
        raise ValueError(
            f"mask_block_cnt must be 3D (B, H, num_m) and mask_block_idx 4D (B, H, num_m, max_k), "
            f"got {tuple(mc.shape)} and {tuple(mi.shape)}"
        )
    if mi.stride(-1) != 1:
        mi = mi.contiguous()

    sp_b, sp_h, sp_num_m = mc.shape
    sp_block_size = block_sparse_tensors.block_size
    if sp_block_size is None:
        if (max_seqlen_q + 127) // 128 == sp_num_m:
            sp_bm = 128
        elif (max_seqlen_q + 63) // 64 == sp_num_m:
            sp_bm = 64
        else:
            raise ValueError(
                f"Cannot infer block_sparse_tensors.block_size for max_seqlen_q={max_seqlen_q}, "
                f"mask_block_cnt.shape[2]={sp_num_m}; pass block_size=(q_block_size, kv_block_size) explicitly"
            )
        sp_bn = 32
        sp_block_size = (sp_bm, sp_bn)
    else:
        sp_bm, sp_bn = int(sp_block_size[0]), int(sp_block_size[1])
        if sp_bm <= 0 or sp_bm % 16 != 0:
            raise ValueError(
                f"block_sparse_tensors block_size[0]={sp_bm} must be a positive multiple of 16"
            )
        if sp_bn <= 0 or sp_bn % 32 != 0:
            raise ValueError(
                f"block_sparse_tensors block_size[1]={sp_bn} must be a positive multiple of 32"
            )
        sp_block_size = (sp_bm, sp_bn)

    expected_m = (max_seqlen_q + sp_bm - 1) // sp_bm

    has_full = fc is not None and fi is not None
    active_named = [("mask_block_cnt", mc), ("mask_block_idx", mi)]
    if has_full:
        for name, t in (("full_block_cnt", fc), ("full_block_idx", fi)):
            if not t.is_cuda or t.device != device or t.dtype != torch.int32:
                raise ValueError(f"{name} must be an int32 CUDA tensor on {device}")
        if fc.dim() != 3 or fi.dim() != 4:
            raise ValueError(
                f"full_block_cnt must be 3D and full_block_idx 4D, got {tuple(fc.shape)} / {tuple(fi.shape)}"
            )
        if fi.stride(-1) != 1:
            fi = fi.contiguous()
        active_named.extend([("full_block_cnt", fc), ("full_block_idx", fi)])

    # Validate batch, head, and num_m dims across ALL sparse tensors and determine head indexing mode.
    seen_hq = False
    seen_hkv = False
    for name, t in active_named:
        tb, th, tm = t.shape[0], t.shape[1], t.shape[2]
        if tb not in (1, batch):
            raise ValueError(f"{name} batch dim {tb} incompatible with batch={batch}")
        if tm < expected_m:
            raise ValueError(
                f"{name} num_m={tm} < expected {expected_m} for block_size={sp_block_size}"
            )
        if th == 1:
            continue
        elif th == num_heads_q and num_heads_q != num_heads_kv:
            seen_hq = True
        elif th == num_heads_kv:
            seen_hkv = True
        else:
            raise ValueError(
                f"{name} head dim {th} incompatible with H_q={num_heads_q}, H_kv={num_heads_kv}"
            )
    if seen_hq and seen_hkv:
        raise ValueError(
            f"block_sparse_tensors cannot mix H_q ({num_heads_q}) and H_kv ({num_heads_kv}) head dimensions"
        )
    uses_kv_head = not seen_hq

    mc, (mc_sb, mc_sh, mc_sm) = ensure_flydsl_unit_stride(mc)
    mi_sb = int(mi.stride(0)) if mi.shape[0] > 1 else 0
    mi_sh = int(mi.stride(1)) if mi.shape[1] > 1 else 0
    mi_sm = int(mi.stride(2))

    if has_full:
        fc, (fc_sb, fc_sh, fc_sm) = ensure_flydsl_unit_stride(fc)
        fi_sb = int(fi.stride(0)) if fi.shape[0] > 1 else 0
        fi_sh = int(fi.stride(1)) if fi.shape[1] > 1 else 0
        fi_sm = int(fi.stride(2))
    else:
        fc, fi = dummy_i32, dummy_i32
        fc_sb = fc_sh = fc_sm = fi_sb = fi_sh = fi_sm = 0

    return (
        True,
        has_full,
        sp_bm,
        sp_bn,
        uses_kv_head,
        (mc, mi, fc, fi),
        (mc_sb, mc_sh, mc_sm, mi_sb, mi_sh, mi_sm, fc_sb, fc_sh, fc_sm, fi_sb, fi_sh, fi_sm),
        sp_block_size,
    )


def run_fa4_fwd_gfx1151(
    q,
    k,
    v,
    *,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    seqused_q=None,
    seqused_k=None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[Optional[int], Optional[int]] = (None, None),
    learnable_sink=None,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    score_mod: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensors: Optional[list] = None,
    aux_scalars: Optional[tuple] = None,
    block_sparse_tensors: Optional[BlockSparseTensorsTorch] = None,
    return_lse: bool = False,
    block_m: Optional[int] = None,
    block_n: Optional[int] = None,
    waves_per_eu: Optional[int] = None,
    rescale_threshold: Optional[float] = None,
    ex2_emu_freq: Optional[int] = None,
    prefetch_k: Optional[bool] = None,
    q_in_lds: Optional[bool] = None,
    out=None,
):
    """Execute the FA4 gfx1201 BF16/FP16 forward kernel (dense BSHD or varlen THD).

    Returns:
        ``(out, lse)`` where ``out`` has shape ``(*q.shape[:-1], v.shape[-1])``
        and ``lse`` is an FP32 tensor of shape ``(B, H_q, S_q)`` (dense) or
        ``(H_q, total_q)`` (packed varlen Q) when ``return_lse=True``, else ``None``.
    """
    import torch

    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("fa4_amd requires CUDA/HIP tensors")
    if not (q.device == k.device == v.device):
        raise ValueError(f"q/k/v must reside on the same device: {q.device}/{k.device}/{v.device}")

    dev_idx = q.device.index
    arch = check_fa4_arch(dev_idx)

    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(f"q/k/v dtypes must match: {q.dtype}/{k.dtype}/{v.dtype}")
    if q.dtype == torch.bfloat16:
        dtype_str = "bf16"
    elif q.dtype == torch.float16:
        dtype_str = "f16"
    else:
        raise ValueError(f"fwd_fa4_gfx1201 supports bf16/f16, got {q.dtype!r}")

    has_cu_q = cu_seqlens_q is not None
    has_cu_k = cu_seqlens_k is not None
    has_su_q = seqused_q is not None
    has_su_k = seqused_k is not None

    # Validate varlen index tensors and extract shapes/strides.
    if has_cu_q:
        if q.dim() != 3:
            raise ValueError(f"with cu_seqlens_q, q must be 3D (total_q, H, D), got {q.dim()}D")
        if (
            not cu_seqlens_q.is_cuda
            or cu_seqlens_q.device != q.device
            or cu_seqlens_q.dtype != torch.int32
            or cu_seqlens_q.dim() != 1
            or cu_seqlens_q.shape[0] < 1
        ):
            raise ValueError(
                f"cu_seqlens_q must be a 1D int32 CUDA tensor of length >= 1 on {q.device}"
            )
        cu_seqlens_q = cu_seqlens_q.contiguous()
        batch = int(cu_seqlens_q.shape[0] - 1)
        total_q, num_heads_q, head_dim_qk = q.shape
    else:
        if q.dim() != 4:
            raise ValueError(f"expected 4D BSHD q tensor, got {q.dim()}D")
        batch, seqlen_q, num_heads_q, head_dim_qk = q.shape
        total_q = batch * seqlen_q

    if has_cu_k:
        if k.dim() != 3 or v.dim() != 3:
            raise ValueError(f"with cu_seqlens_k, k/v must be 3D, got {k.dim()}D/{v.dim()}D")
        if (
            not cu_seqlens_k.is_cuda
            or cu_seqlens_k.device != q.device
            or cu_seqlens_k.dtype != torch.int32
            or cu_seqlens_k.dim() != 1
            or cu_seqlens_k.shape[0] < 1
        ):
            raise ValueError(
                f"cu_seqlens_k must be a 1D int32 CUDA tensor of length >= 1 on {q.device}"
            )
        cu_seqlens_k = cu_seqlens_k.contiguous()
        batch_k = int(cu_seqlens_k.shape[0] - 1)
        total_k, num_heads_kv, head_dim_k = k.shape
        total_v, num_heads_v, head_dim_v = v.shape
        if total_k != total_v or num_heads_kv != num_heads_v:
            raise ValueError(f"k/v leading shapes must match: {tuple(k.shape)} vs {tuple(v.shape)}")
    else:
        if k.dim() != 4 or v.dim() != 4:
            raise ValueError(f"expected 4D BSHD k/v tensors, got {k.dim()}D/{v.dim()}D")
        batch_k, seqlen_kv, num_heads_kv, head_dim_k = k.shape
        batch_v, seqlen_v, num_heads_v, head_dim_v = v.shape
        if (batch_k, seqlen_kv, num_heads_kv) != (batch_v, seqlen_v, num_heads_v):
            raise ValueError(f"k/v (B, Sk, Hkv) must match: {tuple(k.shape)} vs {tuple(v.shape)}")

    if batch != batch_k or head_dim_qk != head_dim_k:
        raise ValueError(
            f"q/k batch and head_dim must match, got batch={batch}/{batch_k}, D={head_dim_qk}/{head_dim_k}"
        )
    if num_heads_q % num_heads_kv != 0:
        raise ValueError(
            f"num_heads_q ({num_heads_q}) must be divisible by num_heads_kv ({num_heads_kv})"
        )
    if head_dim_qk < 16 or head_dim_qk > 256 or head_dim_qk % 8 != 0:
        raise ValueError(
            f"head_dim_qk must be a multiple of 8 in [16, 256], got {head_dim_qk}"
        )
    if head_dim_v < 16 or head_dim_v > 256 or head_dim_v % 8 != 0:
        raise ValueError(
            f"head_dim_v must be a multiple of 8 in [16, 256], got {head_dim_v}"
        )

    if has_su_q:
        if (
            not seqused_q.is_cuda
            or seqused_q.device != q.device
            or seqused_q.dtype != torch.int32
            or seqused_q.dim() != 1
            or seqused_q.shape != (batch,)
        ):
            raise ValueError(f"seqused_q must be int32 CUDA tensor of shape ({batch},) on {q.device}")
        seqused_q = seqused_q.contiguous()
    if has_su_k:
        if (
            not seqused_k.is_cuda
            or seqused_k.device != q.device
            or seqused_k.dtype != torch.int32
            or seqused_k.dim() != 1
            or seqused_k.shape != (batch,)
        ):
            raise ValueError(f"seqused_k must be int32 CUDA tensor of shape ({batch},) on {q.device}")
        seqused_k = seqused_k.contiguous()

    if has_cu_q:
        if max_seqlen_q is None:
            if has_su_q:
                max_seqlen_q = int(seqused_q.max().item()) if batch > 0 else 0
            else:
                max_seqlen_q = int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item()) if batch > 0 else 0
        else:
            max_seqlen_q = int(max_seqlen_q)
    else:
        max_seqlen_q = seqlen_q if max_seqlen_q is None else int(max_seqlen_q)

    if has_cu_k:
        if max_seqlen_k is None:
            if has_su_k:
                max_seqlen_k = int(seqused_k.max().item()) if batch_k > 0 else 0
            else:
                max_seqlen_k = int((cu_seqlens_k[1:] - cu_seqlens_k[:-1]).max().item()) if batch_k > 0 else 0
        else:
            max_seqlen_k = int(max_seqlen_k)
    else:
        max_seqlen_k = seqlen_kv if max_seqlen_k is None else int(max_seqlen_k)

    if max_seqlen_q < 0 or max_seqlen_k < 0:
        raise ValueError(
            f"max_seqlen_q ({max_seqlen_q}) and max_seqlen_k ({max_seqlen_k}) must be >= 0"
        )
    if not has_cu_q and max_seqlen_q > q.shape[1]:
        raise ValueError(
            f"max_seqlen_q ({max_seqlen_q}) exceeds 4D q.shape[1] ({q.shape[1]})"
        )
    if not has_cu_k and max_seqlen_k > k.shape[1]:
        raise ValueError(
            f"max_seqlen_k ({max_seqlen_k}) exceeds 4D k.shape[1] ({k.shape[1]})"
        )

    # In dense non-varlen mode, reject 0 dimensions cleanly as before.
    if not (has_cu_q or has_cu_k or has_su_q or has_su_k):
        if batch == 0 or max_seqlen_q == 0 or max_seqlen_k == 0 or num_heads_q == 0:
            raise ValueError("batch, seqlen_q, seqlen_kv, and num_heads must all be non-zero")
    else:
        if num_heads_q == 0:
            raise ValueError("num_heads must be non-zero")

    out_shape = (total_q, num_heads_q, head_dim_v) if has_cu_q else (batch, q.shape[1], num_heads_q, head_dim_v)
    lse_shape = (num_heads_q, total_q) if has_cu_q else (batch, num_heads_q, q.shape[1])

    if out is not None:
        if tuple(out.shape) != out_shape or out.dtype != q.dtype or out.device != q.device:
            raise ValueError(f"out must match ({out_shape}, {q.dtype}, {q.device})")

    # Fast return when varlen batch has 0 active query tokens.
    if batch == 0 or total_q == 0 or max_seqlen_q == 0:
        out_empty = (
            torch.zeros(out_shape, dtype=q.dtype, device=q.device)
            if out is None
            else out.zero_()
        )
        lse_empty = (
            torch.full(lse_shape, float("-inf"), dtype=torch.float32, device=q.device)
            if return_lse
            else None
        )
        return out_empty, lse_empty

    # Ensure innermost head_dim is contiguous (arbitrary B/S/H strides are supported zero-copy!).
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()

    if has_cu_q:
        stride_qb, stride_qs, stride_qh = 0, q.stride(0), q.stride(1)
    else:
        stride_qb, stride_qs, stride_qh = q.stride(0), q.stride(1), q.stride(2)
    if has_cu_k:
        stride_kb, stride_ks, stride_kh = 0, k.stride(0), k.stride(1)
        stride_vb, stride_vs, stride_vh = 0, v.stride(0), v.stride(1)
    else:
        stride_kb, stride_ks, stride_kh = k.stride(0), k.stride(1), k.stride(2)
        stride_vb, stride_vs, stride_vh = v.stride(0), v.stride(1), v.stride(2)

    # Validate 32-bit V# buffer descriptor span for per-(batch, kv_head) K/V slices.
    if max_seqlen_k > 0:
        k_span_bytes = ((max_seqlen_k - 1) * stride_ks + head_dim_qk) * 2
        v_span_bytes = ((max_seqlen_k - 1) * stride_vs + head_dim_v) * 2
        if k_span_bytes > MAX_BUFFER_DESC_BYTES or v_span_bytes > MAX_BUFFER_DESC_BYTES:
            raise ValueError(
                f"K/V per-(batch, kv_head) slice span ({max(k_span_bytes, v_span_bytes)} bytes) "
                f"exceeds gfx1201 32-bit V# buffer descriptor limit ({MAX_BUFFER_DESC_BYTES} bytes)"
            )

    sm_scale = (
        float(softmax_scale)
        if softmax_scale is not None
        else 1.0 / host_math.sqrt(head_dim_qk)
    )
    if not host_math.isfinite(sm_scale) or sm_scale <= 0.0:
        raise ValueError(f"softmax_scale must be positive finite, got {sm_scale}")

    softcap_f = float(softcap)
    if not host_math.isfinite(softcap_f) or softcap_f < 0.0:
        raise ValueError(f"softcap must be finite and >= 0, got {softcap_f}")
    has_softcap = softcap_f > 0.0

    if rescale_threshold is not None:
        rescale_f = float(rescale_threshold)
        if not host_math.isfinite(rescale_f) or rescale_f < 0.0:
            raise ValueError(f"rescale_threshold must be finite and >= 0, got {rescale_f}")
    if ex2_emu_freq is not None and int(ex2_emu_freq) < 0:
        raise ValueError(f"ex2_emu_freq must be >= 0, got {ex2_emu_freq}")

    # Normalize & clamp window_size=(left, right).
    w_left, w_right = window_size
    if w_left is not None and w_left < 0:
        w_left = None
    if w_right is not None and w_right < 0:
        w_right = None
    if causal:
        w_right = 0 if w_right is None else min(w_right, 0)
    if w_left is not None:
        w_left = min(int(w_left), max(max_seqlen_k, 1))
    if w_right is not None:
        w_right = min(int(w_right), max(max_seqlen_q, 1))
    eff_causal = bool(causal or (w_right == 0))
    has_window_left = w_left is not None
    has_window_right = w_right is not None
    win_left_i32 = int(w_left) if has_window_left else -1
    win_right_i32 = int(w_right) if has_window_right else -1

    has_sink = learnable_sink is not None
    if has_sink:
        if (
            learnable_sink.dim() != 1
            or learnable_sink.shape[0] != num_heads_q
            or learnable_sink.device != q.device
        ):
            raise ValueError(
                f"learnable_sink must have shape ({num_heads_q},) on {q.device}"
            )
        sink_f32 = learnable_sink.to(torch.float32).contiguous()
    else:
        sink_f32 = get_dummy_f32(q.device)

    (
        has_bs,
        has_full_bs,
        sp_bm,
        sp_bn,
        sp_uses_kv_head,
        sp_tensors,
        sp_strides,
        sp_block_size,
    ) = _prepare_block_sparse(
        block_sparse_tensors,
        batch=batch,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        max_seqlen_q=max_seqlen_q,
        device=q.device,
    )
    (
        aux_tensor_specs,
        aux_scalar_specs,
        aux_padded_tensors,
        aux_strides_t,
        aux_si_t,
        aux_sf_t,
    ) = _prepare_aux_args(aux_tensors, aux_scalars, q.device)

    from ..config import FwdConfig as _FwdConfig, select_fwd_config

    group_size = num_heads_q // num_heads_kv
    num_cus = get_device_num_cus(dev_idx)

    # Resolve Split-KV split count.
    if num_splits is None:
        num_splits_req = 1
    else:
        num_splits_req = int(num_splits)
        if num_splits_req < 0:
            raise ValueError(f"num_splits must be >= 0 (0 = auto), got {num_splits_req}")

    # Pick initial config (may refine once auto num_splits is resolved).
    prelim_split = num_splits_req == 0 or num_splits_req > 1
    user_override = _FwdConfig(
        block_m=block_m,
        block_n=block_n,
        waves_per_eu=waves_per_eu,
        rescale_threshold=rescale_threshold,
        ex2_emu_freq=ex2_emu_freq,
        prefetch_k=prefetch_k,
        q_in_lds=q_in_lds,
        pack_gqa=pack_gqa,
    )
    sel_cfg = select_fwd_config(
        arch=arch,
        cu_count=num_cus,
        dtype=dtype_str,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        causal=eff_causal,
        seqlen_q=max_seqlen_q,
        seqlen_kv=max_seqlen_k,
        has_gqa=group_size > 1,
        split_kv=prelim_split,
        has_block_sparse=has_bs,
        sparse_block_size=sp_block_size,
        override=user_override,
    )
    bm = int(sel_cfg.block_m)
    bn = int(sel_cfg.block_n)
    wpe = int(sel_cfg.waves_per_eu)
    if pack_gqa is None:
        use_pack_gqa = bool(sel_cfg.pack_gqa) and (group_size > 1) and (not has_bs)
    else:
        use_pack_gqa = bool(pack_gqa) and group_size > 1

    if use_pack_gqa and has_bs:
        use_pack_gqa = (
            sp_uses_kv_head
            and (bm % group_size == 0)
            and (sp_bm % (bm // group_size) == 0)
        )
    if has_bs:
        q_toks_per_tile = (bm // group_size) if use_pack_gqa else bm
        if sp_bm < q_toks_per_tile or sp_bm % q_toks_per_tile != 0:
            raise ValueError(
                f"block_sparse_tensors block_size[0]={sp_bm} must be a multiple of "
                f"kernel Q tokens/tile ({q_toks_per_tile})"
            )
        if sp_bn < bn or sp_bn % bn != 0:
            raise ValueError(
                f"block_sparse_tensors block_size[1]={sp_bn} must be a multiple of kernel block_n ({bn})"
            )

    if num_splits_req == 0:
        eff_num_splits = choose_auto_num_splits(
            batch=batch,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_k,
            num_heads_grid=num_heads_kv if use_pack_gqa else num_heads_q,
            block_m=bm,
            block_n=bn,
            pack_gqa=use_pack_gqa,
            group_size=group_size,
            num_cus=num_cus,
        )
        # Re-select non-split config if auto heuristic chose num_splits == 1.
        if eff_num_splits == 1:
            sel_cfg = select_fwd_config(
                arch=arch,
                cu_count=num_cus,
                dtype=dtype_str,
                head_dim_qk=head_dim_qk,
                head_dim_v=head_dim_v,
                causal=eff_causal,
                seqlen_q=max_seqlen_q,
                seqlen_kv=max_seqlen_k,
                has_gqa=group_size > 1,
                split_kv=False,
                has_block_sparse=has_bs,
                sparse_block_size=sp_block_size,
                override=user_override,
            )
            bm = int(sel_cfg.block_m)
            bn = int(sel_cfg.block_n)
            wpe = int(sel_cfg.waves_per_eu)
            if pack_gqa is None:
                use_pack_gqa = bool(sel_cfg.pack_gqa) and (group_size > 1) and (not has_bs)
            if use_pack_gqa and has_bs:
                use_pack_gqa = (
                    sp_uses_kv_head
                    and (bm % group_size == 0)
                    and (sp_bm % (bm // group_size) == 0)
                )
            if has_bs:
                q_toks_per_tile = (bm // group_size) if use_pack_gqa else bm
                if sp_bm < q_toks_per_tile or sp_bm % q_toks_per_tile != 0:
                    raise ValueError(
                        f"block_sparse_tensors block_size[0]={sp_bm} must be a multiple of "
                        f"kernel Q tokens/tile ({q_toks_per_tile})"
                    )
                if sp_bn < bn or sp_bn % bn != 0:
                    raise ValueError(
                        f"block_sparse_tensors block_size[1]={sp_bn} must be a multiple of kernel block_n ({bn})"
                    )
    else:
        eff_num_splits = num_splits_req

    use_split_kv = eff_num_splits > 1
    use_q_in_lds = bool(sel_cfg.q_in_lds)
    eff_prefetch_k = bool(sel_cfg.prefetch_k) and (not has_bs) and (not use_q_in_lds)
    rescale_f = float(sel_cfg.rescale_threshold if sel_cfg.rescale_threshold is not None else 8.0)
    ex2_emu_freq = int(sel_cfg.ex2_emu_freq if sel_cfg.ex2_emu_freq is not None else 0)
    eff_rescale = 0.0 if (has_softcap or score_mod is not None) else rescale_f

    if out is None:
        out_final = torch.empty(out_shape, dtype=q.dtype, device=q.device)
    else:
        if tuple(out.shape) != out_shape or out.dtype != q.dtype or out.device != q.device:
            raise ValueError(f"out must match ({out_shape}, {q.dtype}, {q.device})")
        out_final = (
            out
            if out.stride(-1) == 1
            else torch.empty(out_shape, dtype=q.dtype, device=q.device)
        )

    dummy_i32 = get_dummy_i32(q.device)
    dummy_f32 = get_dummy_f32(q.device)
    raw_stream = current_raw_stream(dev_idx)

    if has_cu_q:
        stride_of_b, stride_of_s, stride_of_h = 0, out_final.stride(0), out_final.stride(1)
    else:
        stride_of_b, stride_of_s, stride_of_h = (
            out_final.stride(0),
            out_final.stride(1),
            out_final.stride(2),
        )

    use_fused_combine = False
    split_counter_t = dummy_i32
    lse_final_t = dummy_f32

    if use_split_kv:
        if use_pack_gqa:
            num_q_tiles = (max_seqlen_q * group_size + bm - 1) // bm
            num_tiles = batch * num_q_tiles * num_heads_kv
        else:
            num_q_tiles = (max_seqlen_q + bm - 1) // bm
            num_tiles = batch * num_q_tiles * num_heads_q

        ws = get_split_kv_workspace(
            q.device,
            raw_stream,
            num_splits=eff_num_splits,
            out_shape=out_shape,
            lse_shape=lse_shape,
            num_tiles=num_tiles,
        )
        if ws is not None:
            out_partial, lse_partial, split_counter_t = ws
            use_fused_combine = True
            if return_lse:
                lse_final_t = torch.empty(lse_shape, dtype=torch.float32, device=q.device)
        else:
            out_partial = torch.empty(
                (eff_num_splits, *out_shape), dtype=torch.float32, device=q.device
            )
            lse_partial = torch.empty(
                (eff_num_splits, *lse_shape), dtype=torch.float32, device=q.device
            )

        o_kernel_t = out_partial
        lse_kernel_t = lse_partial
        stride_o_split = out_partial.stride(0)
        stride_lse_split = lse_partial.stride(0)
        if has_cu_q:
            stride_ob, stride_os, stride_oh = 0, out_partial.stride(1), out_partial.stride(2)
        else:
            stride_ob, stride_os, stride_oh = (
                out_partial.stride(1),
                out_partial.stride(2),
                out_partial.stride(3),
            )
    else:
        o_kernel_t = out_final
        lse_kernel_t = (
            torch.empty(lse_shape, dtype=torch.float32, device=q.device)
            if return_lse
            else dummy_f32
        )
        stride_o_split = 0
        stride_lse_split = 0
        stride_ob, stride_os, stride_oh = stride_of_b, stride_of_s, stride_of_h

    cu_q_t = cu_seqlens_q if has_cu_q else dummy_i32
    cu_k_t = cu_seqlens_k if has_cu_k else dummy_i32
    su_q_t = seqused_q if has_su_q else dummy_i32
    su_k_t = seqused_k if has_su_k else dummy_i32

    exe = get_cached_fa4_fwd_gfx1151(
        device_index=dev_idx,
        head_dim=head_dim_qk,
        head_dim_v=head_dim_v,
        group_size=group_size,
        causal=eff_causal,
        dtype_str=dtype_str,
        has_window_left=has_window_left,
        has_window_right=has_window_right,
        has_softcap=has_softcap,
        has_sink=has_sink,
        pack_gqa=use_pack_gqa,
        return_lse=return_lse or use_split_kv,
        block_m=bm,
        block_n=bn,
        waves_per_eu=wpe,
        rescale_threshold=eff_rescale,
        ex2_emu_freq=int(ex2_emu_freq),
        prefetch_k=eff_prefetch_k,
        q_in_lds=use_q_in_lds,
        has_cu_seqlens_q=has_cu_q,
        has_cu_seqlens_k=has_cu_k,
        has_seqused_q=has_su_q,
        has_seqused_k=has_su_k,
        split_kv=use_split_kv,
        fused_combine=use_fused_combine,
        write_final_lse=bool(use_fused_combine and return_lse),
        score_mod=score_mod,
        mask_mod=mask_mod,
        aux_tensor_specs=aux_tensor_specs,
        aux_scalar_specs=aux_scalar_specs,
        has_block_sparse=has_bs,
        has_full_blocks=has_full_bs,
        sparse_block_m=sp_bm,
        sparse_block_n=sp_bn,
        sparse_uses_kv_head=sp_uses_kv_head,
    )
    lse_head_stride = total_q if has_cu_q else q.shape[1]
    exe(
        q,
        k,
        v,
        o_kernel_t,
        lse_kernel_t,
        out_final,
        lse_final_t,
        split_counter_t,
        sink_f32,
        cu_q_t,
        cu_k_t,
        su_q_t,
        su_k_t,
        sp_tensors[0],
        sp_tensors[1],
        sp_tensors[2],
        sp_tensors[3],
        aux_padded_tensors[0],
        aux_padded_tensors[1],
        aux_padded_tensors[2],
        aux_padded_tensors[3],
        aux_strides_t,
        aux_si_t,
        aux_sf_t,
        batch,
        num_heads_q,
        num_heads_kv,
        max_seqlen_q,
        max_seqlen_k,
        lse_head_stride,
        eff_num_splits,
        stride_qb,
        stride_qs,
        stride_qh,
        stride_kb,
        stride_ks,
        stride_kh,
        stride_vb,
        stride_vs,
        stride_vh,
        stride_ob,
        stride_os,
        stride_oh,
        stride_o_split,
        stride_lse_split,
        stride_of_b,
        stride_of_s,
        stride_of_h,
        *sp_strides,
        sm_scale,
        softcap_f if has_softcap else 1.0,
        win_left_i32,
        win_right_i32,
        stream=fx.Stream(raw_stream),
    )

    if use_split_kv:
        if use_fused_combine:
            lse_final = lse_final_t if return_lse else None
        else:
            out_final, lse_final = run_fa4_combine_gfx1201(
                out_partial,
                lse_partial,
                out=out_final,
                out_dtype=q.dtype,
                cu_seqlens=cu_seqlens_q if has_cu_q else None,
                seqused=seqused_q if has_su_q else None,
                max_seqlen_q=max_seqlen_q,
                return_lse=return_lse,
                lse_layout="hq" if has_cu_q else "bhq",
            )
    else:
        lse_final = lse_kernel_t if return_lse else None

    if out is not None and out_final is not out:
        out.copy_(out_final)
        out_final = out

    return out_final, lse_final
