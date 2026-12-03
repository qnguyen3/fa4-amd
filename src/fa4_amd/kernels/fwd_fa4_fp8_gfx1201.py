# SPDX-License-Identifier: MIT
"""Native FP8 E4M3FN Flash Attention 4 forward kernel for AMD RDNA 4 (gfx1201).

Key architectural features on Radeon AI PRO R9700 (gfx1201):
  - Native Wave32 16x16x16 OCP FP8 (``Float8E4M3FN``) WMMA -> FP32 accumulation
    (2x BF16/FP16 peak compute, 2x lower K/V HBM bandwidth).
  - Fast 32-bit transposed V_T[d, kv] LDS store using 4-lane quad DPP transpose
    (``shuffle_xor(2, 32)`` + ``shuffle_xor(1, 32)`` + in-register 4x4 byte
    interleave -> 4x ``ds_store_b32`` instead of 16x scalar ``ds_store_b8``).
  - Conflict-free 64-bit ``ds_load_b64`` for both K (stride ``D_qk + 8``) and
    V_T (stride ``BLOCK_N + 8``) with immediate offsets.
  - FA4 FP8 numerical contract:
      * ``max_offset = 8.0`` (2^8 = 256.0 < E4M3FN max 448.0) probability lift
      * ``rescale_threshold = 0.0`` and hardware ``v_exp_f32`` (no poly exp2)
      * ``fx.rocdl.cvt_pk_fp8_f32`` packing + ``fx.rocdl.dot4_f32_fp8_fp8_``
        unbiased quantized-P rowsum
      * Device-side ``TensorwiseScales(q, k, v)`` folding (no host sync)
  - Full Phase 1 + Phase 2 feature parity: GQA/MQA + ``pack_gqa``, ``return_lse``,
    zero-copy arbitrary seqlens & BSHD strides via V# ``OOB_SELECT=3``,
    bottom-right causal cross-attention, sliding window, ``softcap``,
    ``learnable_sink``, packed varlen (``cu_seqlens_q/k``, ``seqused_q/k``),
    Split-KV + ``fwd_combine_gfx1201``, FlexAttention ``score_mod``/``mask_mod``/
    ``block_sparse_tensors``, and decoupled ``D_qk / D_v`` up to 256.
"""

import math as host_math
from functools import lru_cache
from typing import Callable, Optional, Tuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from ..types import AuxTensorView, BlockSparseTensorsTorch, SeqlenInfoQK, TensorwiseScales
from ._common import (
    GFX1201_LDS_CAPACITY_BYTES,
    LN2,
    LOG2E,
    MAX_BUFFER_DESC_BYTES,
    as_global_ptr,
    bounds_checked_buf_ptr,
    check_rdna4_arch,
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
)
from .fwd_combine_gfx1201 import run_fa4_combine_gfx1201
from .fwd_fa4_gfx1201 import _MAX_AUX_SCALARS, _MAX_AUX_TENSORS, _prepare_aux_args, _prepare_block_sparse

# E4M3FN max finite value is 448.0 -> 2^8 = 256.0 is the largest exact power-of-2 lift.
_FP8_MAX_OFFSET = 8.0
_FP8_INV_LIFT = 1.0 / 256.0


def _pad_hdim_fp8(d: int) -> int:
    return ((d + 15) // 16) * 16


def get_fa4_fp8_fwd_lds_bytes(
    head_dim_qk: int,
    block_n: int,
    head_dim_v: Optional[int] = None,
    *,
    block_m: int = 128,
    q_in_lds: bool = False,
    share_kv_lds: Optional[bool] = None,
) -> int:
    """Return static LDS allocation in bytes for the FP8 gfx1201 forward kernel."""
    d_qk_pad = _pad_hdim_fp8(head_dim_qk)
    d_v_pad = _pad_hdim_fp8(head_dim_qk if head_dim_v is None else head_dim_v)
    k_stride = d_qk_pad + 8
    v_t_stride = block_n + 8
    k_bytes = block_n * k_stride
    v_bytes = d_v_pad * v_t_stride
    q_bytes = block_m * (d_qk_pad + 8) if q_in_lds else 0
    if share_kv_lds is None:
        share_kv_lds = q_in_lds
    kv_bytes = max(k_bytes, v_bytes) if share_kv_lds else (k_bytes + v_bytes)
    return q_bytes + kv_bytes


def pick_fa4_fp8_gfx1201_tiles(
    seqlen_q: int,
    seqlen_kv: int,
    head_dim: int,
    causal: bool,
    *,
    head_dim_v: Optional[int] = None,
    split_kv: bool = False,
    has_block_sparse: bool = False,
    sparse_block_size: Optional[Tuple[int, int]] = None,
) -> Tuple[int, int, int]:
    """Return ``(block_m, block_n, waves_per_eu)`` tuned for gfx1201 FP8."""
    d_qk_pad = _pad_hdim_fp8(head_dim)
    d_v_pad = _pad_hdim_fp8(head_dim if head_dim_v is None else head_dim_v)

    if has_block_sparse and sparse_block_size is not None:
        sp_m, sp_n = sparse_block_size
        max_bm = 64 if (d_qk_pad + d_v_pad > 320) else 128
        bm = max_bm
        while bm > 16 and (sp_m % bm != 0):
            bm //= 2
        if sp_m % bm != 0:
            raise ValueError(
                f"block_sparse_tensors block_size[0]={sp_m} must be a multiple of 16"
            )
        bn = 64 if (sp_n % 64 == 0 and d_qk_pad + d_v_pad <= 320) else 32
        if sp_n % bn != 0:
            raise ValueError(
                f"block_sparse_tensors block_size[1]={sp_n} must be a multiple of 32"
            )
        wpe = 1 if (d_qk_pad + d_v_pad > 320) else 2
        return bm, bn, wpe

    if d_qk_pad + d_v_pad > 320:
        return 64, 32, 1

    if d_qk_pad > 128 or d_v_pad > 128:
        return (64, 32, 1) if (split_kv and seqlen_q <= 16) else (128, 32, 1)

    if split_kv and seqlen_q <= 16:
        return 64, 64, 2

    # For D <= 64 FP8: BN=128 gives higher arithmetic intensity on non-causal long-seq
    # (17.9 KB LDS, 0 spills, 1.57x vs BF16); BN=64 stays optimal for causal/short seqs.
    if d_qk_pad <= 64 and d_v_pad <= 64:
        if not causal and not split_kv and seqlen_kv >= 512:
            return 128, 128, 2
        return 128, 64, 2

    # For D <= 128 FP8: BM=256, BN=64 gives 512 threads == 512 KV chunks (17.5 KB LDS, 1 batch/thread).
    if seqlen_q >= 512 and not split_kv:
        return (256, 64, 2) if (not causal or seqlen_q >= 1024) else (128, 64, 2)
    return 128, 64, 2


def _validate_and_prepare_scales(
    scales: Optional[TensorwiseScales],
    *,
    batch: int,
    num_heads_kv: int,
    device,
    k_is_v: bool = False,
):
    """Validate ``TensorwiseScales`` and return 2D unit-stride tensors + flags + (sb, sh) strides."""
    import torch

    dummy_f32 = get_dummy_f32(device)
    if scales is None:
        return (False, False, False), (dummy_f32, dummy_f32, dummy_f32), (0, 0, 0, 0, 0, 0)
    if not isinstance(scales, TensorwiseScales):
        raise TypeError(
            f"scales must be TensorwiseScales or None, got {type(scales).__name__}"
        )
    if k_is_v and scales.k is not scales.v:
        raise AssertionError(
            "k is v: scales.k and scales.v must be the same tensor (or both None)"
        )

    flags = []
    tensors = []
    strides = []
    for t, name in zip((scales.q, scales.k, scales.v), ("scales.q", "scales.k", "scales.v")):
        if t is None:
            flags.append(False)
            tensors.append(dummy_f32)
            strides.extend([0, 0])
            continue
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor or None, got {type(t).__name__}")
        if not t.is_cuda or t.device != device:
            raise ValueError(f"{name} must be on device {device}, got {t.device}")
        if t.dtype != torch.float32:
            raise AssertionError(f"{name} dtype {t.dtype} != expected torch.float32")
        # Always normalize to a 2D unit-stride tensor so FlyDSL's rank-specialized JIT cache
        # and auto-dynamic layout lowering work for 0D, (1,), broadcast .expand(), and 2D scales.
        if t.dim() == 0 or (t.dim() == 1 and t.shape[0] == 1):
            t_dl = t.reshape(1, 1)
            sb, sh = 0, 0
        elif t.dim() == 2:
            b_s, h_s = t.shape
            if b_s not in (1, batch) or h_s not in (1, num_heads_kv):
                raise AssertionError(
                    f"{name} shape {tuple(t.shape)} != expected ({batch}, {num_heads_kv})"
                )
            t_dl, (sb, sh) = ensure_flydsl_unit_stride(t)
        else:
            raise AssertionError(
                f"{name} shape {tuple(t.shape)} != expected ({batch}, {num_heads_kv})"
            )
        flags.append(True)
        tensors.append(t_dl)
        strides.extend([sb, sh])

    return tuple(flags), tuple(tensors), tuple(strides)


def build_fa4_fp8_fwd_gfx1201_module(
    head_dim: int,
    head_dim_v: Optional[int] = None,
    group_size: int = 1,
    causal: bool = False,
    out_dtype_str: str = "bf16",
    has_q_scale: bool = False,
    has_k_scale: bool = False,
    has_v_scale: bool = False,
    has_window_left: bool = False,
    has_window_right: bool = False,
    has_softcap: bool = False,
    has_sink: bool = False,
    pack_gqa: bool = False,
    return_lse: bool = False,
    block_m: int = 128,
    block_n: int = 64,
    waves_per_eu: int = 2,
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
    """Build and return the FlyDSL launcher for the FA4 gfx1201 FP8 forward kernel."""
    WARP_SIZE = 32
    WMMA_M = 16
    WMMA_N = 16
    WMMA_K = 16
    K_SUB_N = 32
    ROWS_PER_WAVE = WMMA_M

    HEAD_DIM_QK = int(head_dim)
    HEAD_DIM_V = int(head_dim if head_dim_v is None else head_dim_v)
    assert HEAD_DIM_QK >= 16 and HEAD_DIM_QK <= 256 and HEAD_DIM_QK % 16 == 0, (
        f"FP8 head_dim_qk must be a multiple of 16 in [16, 256], got {HEAD_DIM_QK}"
    )
    assert HEAD_DIM_V >= 16 and HEAD_DIM_V <= 256 and HEAD_DIM_V % 16 == 0, (
        f"FP8 head_dim_v must be a multiple of 16 in [16, 256], got {HEAD_DIM_V}"
    )
    HEAD_DIM_QK_PAD = _pad_hdim_fp8(HEAD_DIM_QK)
    HEAD_DIM_V_PAD = _pad_hdim_fp8(HEAD_DIM_V)

    assert out_dtype_str in ("bf16", "f16"), f"unsupported out_dtype_str {out_dtype_str!r}"
    assert block_m % ROWS_PER_WAVE == 0
    assert block_n % K_SUB_N == 0
    assert group_size >= 1
    if pack_gqa and group_size == 1:
        pack_gqa = False

    BLOCK_M = int(block_m)
    BLOCK_N = int(block_n)
    GROUP_SIZE = int(group_size)
    CAUSAL = bool(causal)
    HAS_Q_SCALE = bool(has_q_scale)
    HAS_K_SCALE = bool(has_k_scale)
    HAS_V_SCALE = bool(has_v_scale)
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

    lds_bytes = get_fa4_fp8_fwd_lds_bytes(
        HEAD_DIM_QK, BLOCK_N, HEAD_DIM_V, block_m=BLOCK_M, q_in_lds=Q_IN_LDS, share_kv_lds=SHARE_KV_LDS
    )
    if lds_bytes > GFX1201_LDS_CAPACITY_BYTES and not SHARE_KV_LDS:
        SHARE_KV_LDS = True
        lds_bytes = get_fa4_fp8_fwd_lds_bytes(
            HEAD_DIM_QK, BLOCK_N, HEAD_DIM_V, block_m=BLOCK_M, q_in_lds=Q_IN_LDS, share_kv_lds=True
        )
    assert lds_bytes <= GFX1201_LDS_CAPACITY_BYTES, (
        f"FP8 LDS {lds_bytes}B exceeds gfx1201 64KB limit"
    )

    PREFETCH_K = bool(prefetch_k) and (not HAS_BLOCK_SPARSE) and (not Q_IN_LDS)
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
    WMMA_LANE_K = 8  # 8 fp8 elements = 2 i32 words

    D_CHUNK = WMMA_N
    D_CHUNKS = HEAD_DIM_V_PAD // D_CHUNK

    PV_K_STEP = WMMA_K
    PV_K_STEPS = K_SUB_N // PV_K_STEP

    # Cooperative global->LDS 128-bit load geometry: 16 FP8 bytes (= 4 i32 words) per load.
    VEC_BYTES = 16
    THREADS_PER_ROW_K = HEAD_DIM_QK_PAD // VEC_BYTES
    NUM_K_CHUNKS = BLOCK_N * THREADS_PER_ROW_K
    NUM_BATCHES_K = (NUM_K_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    K_NEEDS_GUARD = NUM_BATCHES_K * BLOCK_SIZE != NUM_K_CHUNKS

    THREADS_PER_ROW_V = HEAD_DIM_V_PAD // VEC_BYTES
    NUM_V_CHUNKS = BLOCK_N * THREADS_PER_ROW_V
    NUM_BATCHES_V = (NUM_V_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    V_NEEDS_GUARD = NUM_BATCHES_V * BLOCK_SIZE != NUM_V_CHUNKS

    # Bank-conflict-free 8-byte-aligned i32 LDS layout for ds_load_b64 (v2i32):
    # gcd((D_pad + 8)//4, 32) == 2 and gcd((BN + 8)//4, 32) == 2 -> 0 bank conflicts!
    Q_STRIDE_BYTES = HEAD_DIM_QK_PAD + 8
    Q_STRIDE_I32 = Q_STRIDE_BYTES // 4
    K_STRIDE_BYTES = HEAD_DIM_QK_PAD + 8
    K_STRIDE_I32 = K_STRIDE_BYTES // 4
    V_T_STRIDE_BYTES = BLOCK_N + 8
    V_T_STRIDE_I32 = V_T_STRIDE_BYTES // 4

    LDS_Q_I32 = BLOCK_M * Q_STRIDE_I32 if Q_IN_LDS else 0
    LDS_K_BASE_I32 = LDS_Q_I32
    LDS_K_I32 = BLOCK_N * K_STRIDE_I32
    LDS_V_BASE_I32 = LDS_K_BASE_I32 if SHARE_KV_LDS else (LDS_K_BASE_I32 + LDS_K_I32)
    LDS_V_I32 = HEAD_DIM_V_PAD * V_T_STRIDE_I32
    LDS_TOTAL_I32 = LDS_Q_I32 + (
        max(LDS_K_I32, LDS_V_I32) if SHARE_KV_LDS else (LDS_K_I32 + LDS_V_I32)
    )
    if FUSED_COMBINE:
        # Reserve (1 + NUM_WAVES) * 32 FP32/I32 slots for fused atomic-ticket combine scratch.
        LDS_TOTAL_I32 = max(LDS_TOTAL_I32, (1 + NUM_WAVES) * 32)
    COMBINE_NUM_D4 = HEAD_DIM_V // 4
    COMBINE_ITERS_D = (COMBINE_NUM_D4 + WARP_SIZE - 1) // WARP_SIZE
    COMBINE_NEEDS_D_GUARD = (COMBINE_ITERS_D * WARP_SIZE) != COMBINE_NUM_D4

    out_numeric_cls = fx.BFloat16 if out_dtype_str == "bf16" else fx.Float16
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
        kv: fx.Array[fx.Int32, LDS_TOTAL_I32, 16]

    mod_tag = ""
    if HAS_SCORE_MOD:
        mod_tag += f"_sm{id(score_mod) & 0xFFFF:x}"
    if HAS_MASK_MOD:
        mod_tag += f"_mm{id(mask_mod) & 0xFFFF:x}"
    if HAS_BLOCK_SPARSE:
        mod_tag += f"_bs{SPARSE_BM}x{SPARSE_BN}f{int(HAS_FULL_BLOCKS)}"
    kernel_tag = (
        f"fa4_fp8_fwd_gfx1201_{out_dtype_str}_dqk{HEAD_DIM_QK}_dv{HEAD_DIM_V}_g{GROUP_SIZE}"
        f"_bm{BLOCK_M}_bn{BLOCK_N}_wpe{waves_per_eu}_c{int(CAUSAL)}"
        f"_sc{int(HAS_Q_SCALE)}{int(HAS_K_SCALE)}{int(HAS_V_SCALE)}"
        f"_wl{int(HAS_WINDOW_LEFT)}_wr{int(HAS_WINDOW_RIGHT)}"
        f"_cap{int(HAS_SOFTCAP)}_sk{int(HAS_SINK)}_pg{int(PACK_GQA)}"
        f"_lse{int(RETURN_LSE)}_sp{int(SPLIT_KV)}_fc{int(FUSED_COMBINE)}{int(WRITE_FINAL_LSE)}"
        f"_vl{int(HAS_CU_Q)}{int(HAS_CU_K)}{int(HAS_SU_Q)}{int(HAS_SU_K)}"
        f"_ql{int(Q_IN_LDS)}_pk{int(PREFETCH_K)}{mod_tag}"
    )

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def fa4_fp8_fwd_kernel(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,
        LSE: fx.Tensor,
        O_FINAL: fx.Tensor,
        LSE_FINAL: fx.Tensor,
        SPLIT_COUNTER: fx.Tensor,
        SINK: fx.Tensor,
        Q_SCALE: fx.Tensor,
        K_SCALE: fx.Tensor,
        V_SCALE: fx.Tensor,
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
        stride_qb_i32: fx.Int64,
        stride_qs_i32: fx.Int64,
        stride_qh_i32: fx.Int64,
        stride_kb_i32: fx.Int64,
        stride_ks_i32: fx.Int64,
        stride_kh_i32: fx.Int64,
        stride_vb_i32: fx.Int64,
        stride_vs_i32: fx.Int64,
        stride_vh_i32: fx.Int64,
        stride_ob: fx.Int64,
        stride_os: fx.Int64,
        stride_oh: fx.Int64,
        stride_o_split: fx.Int64,
        stride_lse_split: fx.Int64,
        stride_of_b: fx.Int64,
        stride_of_s: fx.Int64,
        stride_of_h: fx.Int64,
        qs_sb: fx.Int64,
        qs_sh: fx.Int64,
        ks_sb: fx.Int64,
        ks_sh: fx.Int64,
        vs_sb: fx.Int64,
        vs_sh: fx.Int64,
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
        out_dtype = out_numeric_cls

        def _fmax(a, b):
            return fx.maxnumf(fx.Float32(a), fx.Float32(b))

        # Q, K, V are FP8 byte buffers addressed in packed i32 words (4 fp8/i32).
        q_i32_ptr = as_global_ptr(Q, fx.Int32)
        k_i32_ptr = as_global_ptr(K, fx.Int32)
        v_i32_ptr = as_global_ptr(V, fx.Int32)
        o_elem_ptr = as_global_ptr(O, fx.Float32 if const_expr(SPLIT_KV) else out_dtype)
        lse_ptr = as_global_ptr(LSE, fx.Float32)
        if const_expr(FUSED_COMBINE):
            o_final_ptr = as_global_ptr(O_FINAL, out_dtype)
            lse_final_ptr = as_global_ptr(LSE_FINAL, fx.Float32)
            split_counter_ptr = as_global_ptr(SPLIT_COUNTER, fx.Int32)
        sink_ptr = as_global_ptr(SINK, fx.Float32)
        qs_ptr = as_global_ptr(Q_SCALE, fx.Float32)
        ks_ptr = as_global_ptr(K_SCALE, fx.Float32)
        vs_ptr = as_global_ptr(V_SCALE, fx.Float32)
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
            fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, fx.Float8E4M3FN, fx.Float32)
        )

        def wmma_acc_fp8(a_v2i32, b_v2i32, c_v8f32):
            a_frag = fx.make_rmem_tensor(2, fx.Int32)
            b_frag = fx.make_rmem_tensor(2, fx.Int32)
            c_frag = fx.make_rmem_tensor(8, fx.Float32)
            a_frag.store(Vec(a_v2i32))
            b_frag.store(Vec(b_v2i32))
            c_frag.store(Vec(c_v8f32))
            fx.gemm(wmma_atom, c_frag, a_frag, b_frag, c_frag)
            return Vec(c_frag.load())

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_i32_ptr = lds.kv.ptr
        if const_expr(FUSED_COMBINE):
            lds_f32_ptr = fx.inttoptr(
                fx.PointerType.get(
                    fx.Float32.ir_type,
                    address_space=fx.AddressSpace.Shared,
                    alignment=4,
                ),
                fx.Int32(ptrtoint(lds_i32_ptr)),
            )

        def lds_i32_load(offset, width=2):
            return Vec(
                fx.make_view(
                    lds_i32_ptr + fx.Int32(offset),
                    fx.make_layout(width, 1),
                ).load()
            )

        def lds_i32_store(offset, value):
            fx.make_view(
                lds_i32_ptr + fx.Int32(offset),
                fx.make_layout(value.numel, 1),
            ).store(Vec(value))

        def _load_global_v4i32(i32_ptr, base_i32_idx):
            return Vec(
                fx.make_view(
                    fx.add_offset(i32_ptr, fx.Int64(base_i32_idx)),
                    fx.make_layout(4, 1),
                ).load()
            )

        def _load_global_v2i32(i32_ptr, base_i32_idx):
            return Vec(
                fx.make_view(
                    fx.add_offset(i32_ptr, fx.Int64(base_i32_idx)),
                    fx.make_layout(2, 1),
                ).load()
            )

        def _store_global_v8_half(elem_ptr, base_idx, val):
            fx.make_view(
                fx.add_offset(elem_ptr, fx.Int64(base_idx)),
                fx.make_layout(8, 1),
            ).store(Vec(val))

        def _store_global_v8_f32(f32_ptr, base_idx, val_v8f32):
            v = Vec(val_v8f32)
            lo = Vec.from_elements([v[0], v[1], v[2], v[3]], fx.Float32)
            hi = Vec.from_elements([v[4], v[5], v[6], v[7]], fx.Float32)
            fx.make_view(
                fx.add_offset(f32_ptr, fx.Int64(base_idx)), fx.make_layout(4, 1)
            ).store(lo)
            fx.make_view(
                fx.add_offset(f32_ptr, fx.Int64(base_idx) + fx.Int64(4)), fx.make_layout(4, 1)
            ).store(hi)

        def _lds_barrier():
            """LDS-only workgroup barrier on gfx1201 (avoids L0 global_inv + s_wait_loadcnt)."""
            rocdl.s_wait_dscnt(0)
            rocdl.s_barrier()

        def _pack_probs_fp8_and_sum(probs_8, local_sum_raw):
            """Pack 8 FP32 probabilities -> v2i32 E4M3FN and add exact quantized sum."""
            i32_ty = fx.Int32.ir_type
            zero_i32 = fx.Int32(0).ir_value()
            p0 = fx.rocdl.cvt_pk_fp8_f32(
                i32_ty, _raw(probs_8[0]), _raw(probs_8[1]), zero_i32, 0
            )
            p0 = fx.rocdl.cvt_pk_fp8_f32(
                i32_ty, _raw(probs_8[2]), _raw(probs_8[3]), p0, 1
            )
            p1 = fx.rocdl.cvt_pk_fp8_f32(
                i32_ty, _raw(probs_8[4]), _raw(probs_8[5]), zero_i32, 0
            )
            p1 = fx.rocdl.cvt_pk_fp8_f32(
                i32_ty, _raw(probs_8[6]), _raw(probs_8[7]), p1, 1
            )
            packed_ones = fx.Int32(0x38383838).ir_value()  # Four OCP E4M3FN 1.0 values.
            local_sum_raw = fx.rocdl.dot4_f32_fp8_fp8_(
                T.f32, p0, packed_ones, local_sum_raw
            )
            local_sum_raw = fx.rocdl.dot4_f32_fp8_fp8_(
                T.f32, p1, packed_ones, local_sum_raw
            )
            return Vec.from_elements([fx.Int32(p0), fx.Int32(p1)], fx.Int32), local_sum_raw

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
        lane_i32 = fx.Int32(lane)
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

            # Load per-(batch, kv_head) FP8 descales directly on device (no host sync).
            c_one_f = fx.Float32(1.0)
            q_descale = (
                fx.Float32(fx.ptr_load(qs_ptr + (batch_idx * qs_sb + kv_head_idx * qs_sh)))
                if const_expr(HAS_Q_SCALE)
                else c_one_f
            )
            k_descale = (
                fx.Float32(fx.ptr_load(ks_ptr + (batch_idx * ks_sb + kv_head_idx * ks_sh)))
                if const_expr(HAS_K_SCALE)
                else c_one_f
            )
            v_descale = (
                fx.Float32(fx.ptr_load(vs_ptr + (batch_idx * vs_sb + kv_head_idx * vs_sh)))
                if const_expr(HAS_V_SCALE)
                else c_one_f
            )
            qk_descale = q_descale * k_descale

            # ---- Per-(batch, kv_head) hardware bounds-checked V# descriptors for K and V ----
            has_kv = seq_len_kv_i64 > fx.Int64(0)
            if const_expr(HAS_CU_K):
                k_bh_off_raw = k_seq_start * stride_ks_i32 + kv_head_idx * stride_kh_i32
                v_bh_off_raw = k_seq_start * stride_vs_i32 + kv_head_idx * stride_vh_i32
            else:
                k_bh_off_raw = batch_idx * stride_kb_i32 + kv_head_idx * stride_kh_i32
                v_bh_off_raw = batch_idx * stride_vb_i32 + kv_head_idx * stride_vh_i32
            k_bh_off = has_kv.select(k_bh_off_raw, fx.Int64(0))
            v_bh_off = has_kv.select(v_bh_off_raw, fx.Int64(0))
            k_max_i32 = has_kv.select(
                (seq_len_kv_i64 - fx.Int64(1)) * stride_ks_i32
                + fx.Int64(HEAD_DIM_QK // 4),
                fx.Int64(0),
            )
            v_max_i32 = has_kv.select(
                (seq_len_kv_i64 - fx.Int64(1)) * stride_vs_i32
                + fx.Int64(HEAD_DIM_V // 4),
                fx.Int64(0),
            )

            k_buf_ptr = bounds_checked_buf_ptr(
                fx.add_offset(k_i32_ptr, k_bh_off),
                k_max_i32 * fx.Int64(4),
            )
            v_buf_ptr = bounds_checked_buf_ptr(
                fx.add_offset(v_i32_ptr, v_bh_off),
                v_max_i32 * fx.Int64(4),
            )

            k_max_i32_v32 = fx.Int32(k_max_i32)
            v_max_i32_v32 = fx.Int32(v_max_i32)
            stride_ks_i32_v32 = fx.Int32(stride_ks_i32)
            stride_vs_i32_v32 = fx.Int32(stride_vs_i32)
            FAST_BATCH_K = (not K_NEEDS_GUARD) and ((BLOCK_SIZE % THREADS_PER_ROW_K) == 0)
            K_BATCH_ROW_STEP = BLOCK_SIZE // THREADS_PER_ROW_K if FAST_BATCH_K else 0
            FAST_BATCH_V = (not V_NEEDS_GUARD) and ((BLOCK_SIZE % (4 * THREADS_PER_ROW_V)) == 0)
            V_BATCH_ROW_STEP = (BLOCK_SIZE // (4 * THREADS_PER_ROW_V)) * 4 if FAST_BATCH_V else 0
            k_lds_row0 = tid_i32 // fx.Int32(THREADS_PER_ROW_K)
            k_lds_col0 = (tid_i32 % fx.Int32(THREADS_PER_ROW_K)) * fx.Int32(4)
            v_sub_row_i32 = tid_i32 & fx.Int32(3)
            v_quad0 = tid_i32 >> fx.Int32(2)
            v_lds_row0 = (v_quad0 // fx.Int32(THREADS_PER_ROW_V)) * fx.Int32(4) + v_sub_row_i32
            v_lds_col0 = (v_quad0 % fx.Int32(THREADS_PER_ROW_V)) * fx.Int32(4)

            # ---- Cooperative K loaders & LDS storers (16 bytes = v4i32 per lane) ----
            def coop_load_k_global(tile_start, kv_bound=None):
                tile_start_i32 = fx.Int32(tile_start)
                bound_i32 = seq_len_kv_i32 if kv_bound is None else fx.Int32(kv_bound)
                vecs = []
                if const_expr(FAST_BATCH_K):
                    r0 = tile_start_i32 + k_lds_row0
                    off0 = r0 * stride_ks_i32_v32 + k_lds_col0
                    step_stride = fx.Int32(K_BATCH_ROW_STEP) * stride_ks_i32_v32
                    for batch in range_constexpr(NUM_BATCHES_K):
                        row_idx = r0 + fx.Int32(batch * K_BATCH_ROW_STEP)
                        in_range = row_idx < bound_i32
                        raw_off = off0 if const_expr(batch == 0) else (off0 + fx.Int32(batch) * step_stride)
                        elem_off = in_range.select(raw_off, k_max_i32_v32)
                        vecs.append(_load_global_v4i32(k_buf_ptr, elem_off))
                else:
                    for batch in range_constexpr(NUM_BATCHES_K):
                        linear_chunk = tid_i32 + fx.Int32(batch * BLOCK_SIZE)
                        lds_row = linear_chunk // fx.Int32(THREADS_PER_ROW_K)
                        load_col_i32 = (linear_chunk % fx.Int32(THREADS_PER_ROW_K)) * fx.Int32(4)
                        row_idx = tile_start_i32 + lds_row
                        in_range = row_idx < bound_i32
                        if const_expr(K_NEEDS_GUARD):
                            in_range = in_range & (linear_chunk < fx.Int32(NUM_K_CHUNKS))
                        elem_off = in_range.select(
                            row_idx * stride_ks_i32_v32 + load_col_i32, k_max_i32_v32
                        )
                        vecs.append(_load_global_v4i32(k_buf_ptr, elem_off))
                return vecs

            def coop_store_k_lds(vecs):
                k_base_i32 = fx.Int32(LDS_K_BASE_I32)
                if const_expr(FAST_BATCH_K):
                    lds_base0 = k_base_i32 + k_lds_row0 * fx.Int32(K_STRIDE_I32) + k_lds_col0
                    for batch in range_constexpr(NUM_BATCHES_K):
                        lds_idx = lds_base0 + fx.Int32(batch * K_BATCH_ROW_STEP * K_STRIDE_I32)
                        v4 = vecs[batch]
                        lo = Vec.from_elements([v4[0], v4[1]], fx.Int32)
                        hi = Vec.from_elements([v4[2], v4[3]], fx.Int32)
                        lds_i32_store(lds_idx, lo)
                        lds_i32_store(lds_idx + fx.Int32(2), hi)
                else:
                    for batch in range_constexpr(NUM_BATCHES_K):
                        linear_chunk_i32 = tid_i32 + fx.Int32(batch * BLOCK_SIZE)
                        lds_row = linear_chunk_i32 // fx.Int32(THREADS_PER_ROW_K)
                        load_lane = linear_chunk_i32 % fx.Int32(THREADS_PER_ROW_K)
                        load_col_i32 = load_lane * fx.Int32(4)
                        lds_idx = k_base_i32 + lds_row * fx.Int32(K_STRIDE_I32) + load_col_i32
                        v4 = vecs[batch]
                        if const_expr(K_NEEDS_GUARD):
                            if linear_chunk_i32 < fx.Int32(NUM_K_CHUNKS):
                                lo = Vec.from_elements([v4[0], v4[1]], fx.Int32)
                                hi = Vec.from_elements([v4[2], v4[3]], fx.Int32)
                                lds_i32_store(lds_idx, lo)
                                lds_i32_store(lds_idx + fx.Int32(2), hi)
                        else:
                            lo = Vec.from_elements([v4[0], v4[1]], fx.Int32)
                            hi = Vec.from_elements([v4[2], v4[3]], fx.Int32)
                            lds_i32_store(lds_idx, lo)
                            lds_i32_store(lds_idx + fx.Int32(2), hi)

            # ---- Quad-paired V loader & 32-bit transposed LDS storer (4x fewer stores!) ----
            # 4 adjacent lanes (4k+0..3) load identical 16B d-slice for 4 adjacent KV rows,
            # perform a 4x4 byte transpose via quad DPP shuffles (xor 2, xor 1) + v_perm_b32,
            # and write 4 contiguous 32-bit words (ds_store_b32) to V_T[d, kv_quad].
            def coop_load_v_global(tile_start, kv_bound=None):
                tile_start_i32 = fx.Int32(tile_start)
                bound_i32 = seq_len_kv_i32 if kv_bound is None else fx.Int32(kv_bound)
                vecs = []
                if const_expr(FAST_BATCH_V):
                    r0 = tile_start_i32 + v_lds_row0
                    off0 = r0 * stride_vs_i32_v32 + v_lds_col0
                    step_stride = fx.Int32(V_BATCH_ROW_STEP) * stride_vs_i32_v32
                    for batch in range_constexpr(NUM_BATCHES_V):
                        row_idx = r0 + fx.Int32(batch * V_BATCH_ROW_STEP)
                        in_range = row_idx < bound_i32
                        raw_off = off0 if const_expr(batch == 0) else (off0 + fx.Int32(batch) * step_stride)
                        elem_off = in_range.select(raw_off, v_max_i32_v32)
                        vecs.append(_load_global_v4i32(v_buf_ptr, elem_off))
                else:
                    for batch in range_constexpr(NUM_BATCHES_V):
                        linear_chunk = tid_i32 + fx.Int32(batch * BLOCK_SIZE)
                        quad_idx = linear_chunk >> fx.Int32(2)
                        kv_quad = quad_idx // fx.Int32(THREADS_PER_ROW_V)
                        load_lane = quad_idx % fx.Int32(THREADS_PER_ROW_V)
                        lds_row = kv_quad * fx.Int32(4) + v_sub_row_i32
                        load_col_i32 = load_lane * fx.Int32(4)
                        row_idx = tile_start_i32 + lds_row
                        in_range = row_idx < bound_i32
                        if const_expr(V_NEEDS_GUARD):
                            in_range = in_range & (linear_chunk < fx.Int32(NUM_V_CHUNKS))
                        elem_off = in_range.select(
                            row_idx * stride_vs_i32_v32 + load_col_i32, v_max_i32_v32
                        )
                        vecs.append(_load_global_v4i32(v_buf_ptr, elem_off))
                return vecs

            def _quad_transpose_and_store_v(v4, kv_quad_i32, load_col_bytes_i32):
                c_w32 = fx.Int32(WARP_SIZE)
                c_shuf_2 = fx.Int32(2)
                c_shuf_1 = fx.Int32(1)

                is_hi2 = (lane_i32 & c_shuf_2) != fx.Int32(0)
                is_odd = (lane_i32 & c_shuf_1) != fx.Int32(0)
                sub_row = lane_i32 & fx.Int32(3)

                dw0, dw1, dw2, dw3 = v4[0], v4[1], v4[2], v4[3]

                # Stage 1: xor-2 swaps rows (0<->2) and (1<->3)
                s1_0 = is_hi2.select(dw0, dw2)
                s1_1 = is_hi2.select(dw1, dw3)
                r1_0 = fx.Int32(s1_0).shuffle_xor(c_shuf_2, c_w32)
                r1_1 = fx.Int32(s1_1).shuffle_xor(c_shuf_2, c_w32)

                a02 = is_hi2.select(r1_0, dw0)
                b02 = is_hi2.select(dw2, r1_0)
                a13 = is_hi2.select(r1_1, dw1)
                b13 = is_hi2.select(dw3, r1_1)

                # Stage 2: xor-1 swaps rows (0<->1) and (2<->3)
                s2_0 = is_odd.select(a02, a13)
                s2_1 = is_odd.select(b02, b13)
                r2_0 = fx.Int32(s2_0).shuffle_xor(c_shuf_1, c_w32)
                r2_1 = fx.Int32(s2_1).shuffle_xor(c_shuf_1, c_w32)

                row0 = is_odd.select(r2_0, a02)
                row1 = is_odd.select(a13, r2_0)
                row2 = is_odd.select(r2_1, b02)
                row3 = is_odd.select(b13, r2_1)

                # Stage 3: 4x4 byte transpose via hardware v_perm_b32 (8 single-cycle ops).
                c_p_even = fx.Int32(0x06020400)
                c_p_odd = fx.Int32(0x07030501)
                c_p_lo16 = fx.Int32(0x05040100)
                c_p_hi16 = fx.Int32(0x07060302)
                t0 = fx.Int32(rocdl.perm_b32(row1, row0, c_p_even))
                t1 = fx.Int32(rocdl.perm_b32(row1, row0, c_p_odd))
                t2 = fx.Int32(rocdl.perm_b32(row3, row2, c_p_even))
                t3 = fx.Int32(rocdl.perm_b32(row3, row2, c_p_odd))

                w0 = fx.Int32(rocdl.perm_b32(t2, t0, c_p_lo16))
                w1 = fx.Int32(rocdl.perm_b32(t3, t1, c_p_lo16))
                w2 = fx.Int32(rocdl.perm_b32(t2, t0, c_p_hi16))
                w3 = fx.Int32(rocdl.perm_b32(t3, t1, c_p_hi16))

                d_base = load_col_bytes_i32 + (sub_row << fx.Int32(2))
                row0_off = (
                    fx.Int32(LDS_V_BASE_I32)
                    + d_base * fx.Int32(V_T_STRIDE_I32)
                    + kv_quad_i32
                )
                fx.ptr_store(w0, lds_i32_ptr + row0_off)
                fx.ptr_store(w1, lds_i32_ptr + (row0_off + fx.Int32(V_T_STRIDE_I32)))
                fx.ptr_store(w2, lds_i32_ptr + (row0_off + fx.Int32(2 * V_T_STRIDE_I32)))
                fx.ptr_store(w3, lds_i32_ptr + (row0_off + fx.Int32(3 * V_T_STRIDE_I32)))

            def coop_store_v_lds_transposed(vecs):
                for batch in range_constexpr(NUM_BATCHES_V):
                    linear_chunk_i32 = tid_i32 + fx.Int32(batch * BLOCK_SIZE)
                    quad_idx_i32 = linear_chunk_i32 >> fx.Int32(2)
                    kv_quad = quad_idx_i32 // fx.Int32(THREADS_PER_ROW_V)
                    load_lane = quad_idx_i32 % fx.Int32(THREADS_PER_ROW_V)
                    load_col_bytes = load_lane * fx.Int32(VEC_BYTES)
                    if const_expr(V_NEEDS_GUARD):
                        if linear_chunk_i32 < fx.Int32(NUM_V_CHUNKS):
                            _quad_transpose_and_store_v(vecs[batch], kv_quad, load_col_bytes)
                    else:
                        _quad_transpose_and_store_v(vecs[batch], kv_quad, load_col_bytes)

            def coop_load_and_store_k_lds_streaming(tile_start):
                """Low-VGPR K global->LDS staging for D=256."""
                tile_start_i64 = fx.Int64(tile_start)
                k_base_i32 = fx.Int32(LDS_K_BASE_I32)
                for b_iv in range(fx.Int64(0), fx.Int64(NUM_BATCHES_K), fx.Int64(1)):
                    b_i64 = fx.Int64(b_iv)
                    linear_chunk = tid + b_i64 * fx.Int64(BLOCK_SIZE)
                    lds_row = linear_chunk // THREADS_PER_ROW_K
                    load_lane = linear_chunk % THREADS_PER_ROW_K
                    load_col_i32 = load_lane * fx.Int64(4)
                    row_idx = tile_start_i64 + lds_row
                    in_range = row_idx < seq_len_kv_i64
                    if const_expr(K_NEEDS_GUARD):
                        in_range = in_range & (linear_chunk < fx.Int64(NUM_K_CHUNKS))
                    elem_off = in_range.select(row_idx * stride_ks_i32 + load_col_i32, k_max_i32)
                    v4 = _load_global_v4i32(k_buf_ptr, elem_off)
                    lds_idx = (
                        k_base_i32
                        + fx.Int32(lds_row) * fx.Int32(K_STRIDE_I32)
                        + fx.Int32(load_col_i32)
                    )
                    lo = Vec.from_elements([v4[0], v4[1]], fx.Int32)
                    hi = Vec.from_elements([v4[2], v4[3]], fx.Int32)
                    if const_expr(K_NEEDS_GUARD):
                        if linear_chunk < fx.Int64(NUM_K_CHUNKS):
                            lds_i32_store(lds_idx, lo)
                            lds_i32_store(lds_idx + fx.Int32(2), hi)
                    else:
                        lds_i32_store(lds_idx, lo)
                        lds_i32_store(lds_idx + fx.Int32(2), hi)

            def coop_load_and_store_v_lds_streaming(tile_start):
                """Low-VGPR V global->LDS transposed staging for D=256."""
                tile_start_i64 = fx.Int64(tile_start)
                sub_row_i64 = tid & fx.Int64(3)
                for b_iv in range(fx.Int64(0), fx.Int64(NUM_BATCHES_V), fx.Int64(1)):
                    b_i64 = fx.Int64(b_iv)
                    linear_chunk = tid + b_i64 * fx.Int64(BLOCK_SIZE)
                    quad_idx = linear_chunk >> fx.Int64(2)
                    kv_quad = quad_idx // THREADS_PER_ROW_V
                    load_lane = quad_idx % THREADS_PER_ROW_V
                    lds_row = kv_quad * fx.Int64(4) + sub_row_i64
                    load_col_i32 = load_lane * fx.Int64(4)
                    row_idx = tile_start_i64 + lds_row
                    in_range = row_idx < seq_len_kv_i64
                    if const_expr(V_NEEDS_GUARD):
                        in_range = in_range & (linear_chunk < fx.Int64(NUM_V_CHUNKS))
                    elem_off = in_range.select(row_idx * stride_vs_i32 + load_col_i32, v_max_i32)
                    v4 = _load_global_v4i32(v_buf_ptr, elem_off)
                    if const_expr(V_NEEDS_GUARD):
                        if linear_chunk < fx.Int64(NUM_V_CHUNKS):
                            _quad_transpose_and_store_v(
                                v4, fx.Int32(kv_quad), fx.Int32(load_lane * VEC_BYTES)
                            )
                    else:
                        _quad_transpose_and_store_v(
                            v4, fx.Int32(kv_quad), fx.Int32(load_lane * VEC_BYTES)
                        )

            # Single lane-invariant base VGPRs for conflict-free ds_load_b64 + immediate offsets.
            v_lds_lane_base = (
                fx.Int32(LDS_V_BASE_I32)
                + lane16_i32 * fx.Int32(V_T_STRIDE_I32)
                + klane_i32 * fx.Int32(WMMA_LANE_K // 4)
            )

            def _load_v_transposed(st_kv_base_val, pks_val, dc_val):
                const_off = (
                    dc_val * D_CHUNK * V_T_STRIDE_I32
                    + (st_kv_base_val + pks_val * PV_K_STEP) // 4
                )
                return lds_i32_load(v_lds_lane_base + fx.Int32(const_off), 2)

            k_lds_lane_base = (
                fx.Int32(LDS_K_BASE_I32)
                + lane16_i32 * fx.Int32(K_STRIDE_I32)
                + klane_i32 * fx.Int32(WMMA_LANE_K // 4)
            )

            def _load_k_step(ks_val):
                packs = []
                k_col_const = (ks_val * K_STEP_QK) // 4
                for st_idx in range_constexpr(N_SUB_TILES):
                    st_base_row = st_idx * K_SUB_N
                    off_a = st_base_row * K_STRIDE_I32 + k_col_const
                    off_b = (st_base_row + 16) * K_STRIDE_I32 + k_col_const
                    packs.append(lds_i32_load(k_lds_lane_base + fx.Int32(off_a), 2))
                    packs.append(lds_i32_load(k_lds_lane_base + fx.Int32(off_b), 2))
                return packs

            # ---- Load Q tile into VGPRs (or LDS for D=256) ----
            if const_expr(HAS_CU_Q):
                q_row_base_i32 = (
                    (q_seq_start + q_row_safe) * stride_qs_i32 + q_head_safe * stride_qh_i32
                )
            else:
                q_row_base_i32 = (
                    batch_idx * stride_qb_i32
                    + q_row_safe * stride_qs_i32
                    + q_head_safe * stride_qh_i32
                )
            c_zero_v2i32 = Vec.filled(2, 0, fx.Int32)
            q_lds_lane_base = (
                (fx.Int32(wave_q_offset) + lane16_i32) * fx.Int32(Q_STRIDE_I32)
                + klane_i32 * fx.Int32(WMMA_LANE_K // 4)
            )
            q_b_packs = []
            for ks in range_constexpr(K_STEPS_QK):
                q_col_i32 = fx.Int64((ks * K_STEP_QK) // 4) + klane * fx.Int64(WMMA_LANE_K // 4)
                raw = _load_global_v2i32(q_i32_ptr, q_row_base_i32 + q_col_i32)
                q_val = q_in_bounds.select(raw, c_zero_v2i32)
                if const_expr(Q_IN_LDS):
                    lds_i32_store(q_lds_lane_base + fx.Int32((ks * K_STEP_QK) // 4), q_val)
                else:
                    q_b_packs.append(q_val)

            if const_expr(Q_IN_LDS):
                _lds_barrier()

            def _get_q_step(ks_val):
                if const_expr(Q_IN_LDS):
                    return lds_i32_load(q_lds_lane_base + fx.Int32((ks_val * K_STEP_QK) // 4), 2)
                return q_b_packs[ks_val]

            # ---- Constants & FP8 scale folding ----
            c_neg_inf = fx.Float32(float("-inf"))
            c_neg_large = fx.Float32(-1.0e30)
            c_empty_thresh = fx.Float32(-1.0e29)
            c_zero_f = fx.Float32(0.0)
            c_log2e = fx.Float32(LOG2E)
            c_ln2 = fx.Float32(LN2)
            c_max_offset = fx.Float32(_FP8_MAX_OFFSET)
            c_inv_lift = fx.Float32(_FP8_INV_LIFT)
            c_zero_v8f32 = Vec.filled(8, 0.0, fx.Float32)
            width_i32 = fx.Int32(WARP_SIZE)
            shuf_16_i32 = fx.Int32(16)

            # Effective QK^T scale = sm_scale * q_descale * k_descale.
            eff_sm_scale = sm_scale * qk_descale
            if const_expr(HAS_SOFTCAP and HAS_SCORE_MOD):
                # score_mod already receives s_raw * eff_sm_scale; do not double-scale in softcap.
                pre_tanh_scale = (c_one_f / softcap_val) * fx.Float32(2.0 * LOG2E)
                eff_scale_log2 = c_log2e
            elif const_expr(HAS_SOFTCAP):
                pre_tanh_scale = (eff_sm_scale / softcap_val) * fx.Float32(2.0 * LOG2E)
                eff_scale_log2 = c_log2e
            elif const_expr(HAS_SCORE_MOD):
                eff_scale_log2 = c_log2e
            else:
                # Floor at 1e-20 so zero q/k scales keep masked -1e30 -> exp2(-1e10) == 0.0
                # while finite FP8 scores (<= 5e7) scale to ~5e-13 (indistinguishable from 0).
                eff_scale_log2 = _fmax(eff_sm_scale * c_log2e, fx.Float32(1.0e-20))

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
                if const_expr(Q_IN_LDS):
                    coop_load_and_store_k_lds_streaming(kv_block_start)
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

                p_packs_flat = [c_zero_v2i32 for _ in range(NUM_S_ACCS)]
                corr_for_o = c_one_f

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
                            s_accs[acc_idx_a] = wmma_acc_fp8(
                                cur_k_packs[acc_idx_a], q_ks_pack, s_accs[acc_idx_a]
                            )
                            s_accs[acc_idx_b] = wmma_acc_fp8(
                                cur_k_packs[acc_idx_b], q_ks_pack, s_accs[acc_idx_b]
                            )
                        rocdl.sched_barrier(0)
                        if const_expr(has_next_k):
                            cur_k_packs = next_k_packs

                    s_raw = []
                    for acc in range_constexpr(NUM_S_ACCS):
                        for r in range_constexpr(8):
                            s_raw.append(fx.Vector(s_accs[acc])[r])

                    klane_off_i32 = klane_i32 * fx.Int32(8)
                    q_idx_arg = (
                        q_mod_idx_clamped
                        if const_expr(NUM_AUX_TENSORS > 0)
                        else q_row_i32
                    )

                    if const_expr(HAS_SCORE_MOD):
                        s_mod = []
                        for acc in range_constexpr(NUM_S_ACCS):
                            for r in range_constexpr(8):
                                idx = acc * 8 + r
                                col_i32 = (
                                    kv_start_i32
                                    + fx.Int32(acc * 16 + r)
                                    + klane_off_i32
                                )
                                kv_idx_arg = (
                                    (col_i32 < max_k_idx_clamp).select(
                                        col_i32, max_k_idx_clamp
                                    )
                                    if const_expr(NUM_AUX_TENSORS > 0)
                                    else col_i32
                                )
                                s_pre = s_raw[idx] * eff_sm_scale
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
                                s_out = (s_out < c_empty_thresh).select(c_neg_large, s_out)
                                s_mod.append(s_out)
                        s_raw = s_mod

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
                                    + fx.Int32(acc * 16 + r)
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

                    # ---- FA4 FP8 Online Softmax (rescale_threshold=0, max_offset=8, hw exp2) ----
                    local_max = s_raw[0]
                    for r in range_constexpr(NUM_S_VALS - 1):
                        local_max = _fmax(local_max, s_raw[r + 1])
                    peer_max = reduction_peer(local_max)
                    row_max = _fmax(local_max, peer_max)
                    m_new = _fmax(m_running, row_max)

                    m_new_is_empty = m_new < c_empty_thresh
                    m_run_is_empty = m_running < c_empty_thresh
                    m_new_safe = m_new_is_empty.select(c_zero_f, m_new)

                    diff_m_scaled = (m_running - m_new_safe) * eff_scale_log2
                    corr = m_run_is_empty.select(
                        c_zero_f, fx.exp2(diff_m_scaled, fastmath="fast")
                    )
                    neg_scaled_max_lifted = (
                        c_zero_f - (eff_scale_log2 * m_new_safe) + c_max_offset
                    )

                    # Compute hardware exp2, pack to E4M3FN via cvt_pk_fp8_f32,
                    # and sum exact quantized P via dot4_f32_fp8_fp8_.
                    p_packs_tmp = []
                    local_sum_raw = _raw(c_zero_f)
                    for st_idx in range_constexpr(N_SUB_TILES):
                        for pks in range_constexpr(PV_K_STEPS):
                            acc_idx = st_idx * 2 + pks
                            p_base = acc_idx * 8
                            p_slice = []
                            for j in range_constexpr(8):
                                r = p_base + j
                                diff = fx.math.fma(
                                    s_raw[r], eff_scale_log2, neg_scaled_max_lifted
                                )
                                p_slice.append(fx.exp2(diff, fastmath="fast"))
                            pk_v2, local_sum_raw = _pack_probs_fp8_and_sum(
                                p_slice, local_sum_raw
                            )
                            p_packs_tmp.append(pk_v2)
                    p_packs_flat = p_packs_tmp

                    local_sum_f32 = fx.Float32(local_sum_raw)
                    tile_sum = local_sum_f32 + reduction_peer(local_sum_f32)

                    corr_for_o = corr
                    m_running = m_new
                    l_running = corr * l_running + tile_sum

                if const_expr(SHARE_KV_LDS):
                    _lds_barrier()

                # Issue transposed V LDS stores + next K global prefetch BEFORE O-rescaling
                # and _lds_barrier() so next-K fetch overlaps with rescaling, barrier, and GEMM2!
                if const_expr(Q_IN_LDS):
                    coop_load_and_store_v_lds_streaming(kv_block_start)
                else:
                    coop_store_v_lds_transposed(v_vecs_cur)

                k_vecs_next = None
                if const_expr(do_prefetch_k_next):
                    next_kv_start = fx.Int64(kv_block_start) + fx.Int64(BLOCK_N)
                    k_vecs_next = coop_load_k_global(next_kv_start, kv_bound=kv_bound)

                if wave_needs_kv_tile:
                    corr_vec = Vec.from_elements([corr_for_o], fx.Float32).broadcast_to(8)
                    o_accs = [o_accs[dc] * corr_vec for dc in range_constexpr(D_CHUNKS)]

                _lds_barrier()

                # ---- GEMM2: O += V_T @ P (continuous 4-deep cross-boundary ring buffer!) ----
                if wave_needs_kv_tile:
                    o_tmp = list(o_accs)
                    steps = [
                        (pks, st_idx, dc)
                        for pks in range_constexpr(PV_K_STEPS)
                        for st_idx in range_constexpr(N_SUB_TILES)
                        for dc in range_constexpr(D_CHUNKS)
                    ]
                    PREF_DEPTH = min(4, len(steps))
                    v_ring = [
                        _load_v_transposed(steps[i][1] * K_SUB_N, steps[i][0], steps[i][2])
                        for i in range_constexpr(PREF_DEPTH)
                    ]
                    for i in range_constexpr(len(steps)):
                        pks, st_idx, dc = steps[i]
                        p_cur = p_packs_flat[st_idx * PV_K_STEPS + pks]
                        o_tmp[dc] = wmma_acc_fp8(v_ring[i % PREF_DEPTH], p_cur, o_tmp[dc])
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

            # ---- Epilogue: remove 2^8 probability lift, fold v_descale & sink, write O & LSE ----
            m_final = loop_results[0]
            # Remove the exact 2^8 lift from l_final so learnable_sink and LSE match BF16 math,
            # while folding (v_descale / 256.0) into the O normalizer!
            l_final = loop_results[1] * c_inv_lift
            o_finals = [loop_results[2 + dc] for dc in range_constexpr(D_CHUNKS)]

            m_final_is_empty = m_final < c_empty_thresh
            m_final_log2 = m_final_is_empty.select(c_neg_large, m_final * eff_scale_log2)
            o_extra_scale = c_one_f

            if const_expr(HAS_SINK):
                sink_val = fx.ptr_load(sink_ptr + fx.Int32(q_head_safe))
                sink_log2 = sink_val * c_log2e
                sink_gt = m_final_is_empty | (sink_log2 > m_final_log2)
                if const_expr(SPLIT_KV):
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
            # o_finals carries both the 2^8 probability lift and missing v_descale.
            inv_l = row_is_empty.select(
                c_zero_f, (v_descale * c_inv_lift * o_extra_scale) / safe_l
            )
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

            if q_in_bounds:
                for dc in range_constexpr(D_CHUNKS):
                    o_norm_vec = o_finals[dc] * inv_l_vec
                    d_col = fx.Int64(dc * D_CHUNK) + klane * fx.Int64(8)
                    if const_expr(SPLIT_KV):
                        _store_global_v8_f32(o_elem_ptr, o_row_base_off + d_col, o_norm_vec)
                    else:
                        _store_global_v8_half(
                            o_elem_ptr,
                            o_row_base_off + d_col,
                            Vec(o_norm_vec).to(out_dtype),
                        )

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
                # Flush all global stores from this split WG into coherent L2 before signaling.
                rocdl.s_wait_storecnt(0)
                _lds_barrier()

                if tid_i32 == fx.Int32(0):
                    llvm_dialect.FenceOp(
                        llvm_dialect.AtomicOrdering.release, syncscope="agent"
                    )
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
                        rocdl.s_wait_dscnt(0)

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
                            out_v = Vec(norm_v).to(out_dtype)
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

        if const_expr(HAS_VARLEN_Q):
            if q_tile_active:
                _run_workgroup_body()
        else:
            _run_workgroup_body()

    @flyc.jit
    def launch_fa4_fp8_fwd(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,
        LSE: fx.Tensor,
        O_FINAL: fx.Tensor,
        LSE_FINAL: fx.Tensor,
        SPLIT_COUNTER: fx.Tensor,
        SINK: fx.Tensor,
        Q_SCALE: fx.Tensor,
        K_SCALE: fx.Tensor,
        V_SCALE: fx.Tensor,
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
        stride_qb_i32: fx.Int64,
        stride_qs_i32: fx.Int64,
        stride_qh_i32: fx.Int64,
        stride_kb_i32: fx.Int64,
        stride_ks_i32: fx.Int64,
        stride_kh_i32: fx.Int64,
        stride_vb_i32: fx.Int64,
        stride_vs_i32: fx.Int64,
        stride_vh_i32: fx.Int64,
        stride_ob: fx.Int64,
        stride_os: fx.Int64,
        stride_oh: fx.Int64,
        stride_o_split: fx.Int64,
        stride_lse_split: fx.Int64,
        stride_of_b: fx.Int64,
        stride_of_s: fx.Int64,
        stride_of_h: fx.Int64,
        qs_sb: fx.Int64,
        qs_sh: fx.Int64,
        ks_sb: fx.Int64,
        ks_sh: fx.Int64,
        vs_sb: fx.Int64,
        vs_sh: fx.Int64,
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

        fa4_fp8_fwd_kernel._func.__name__ = kernel_tag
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

        launcher = fa4_fp8_fwd_kernel(
            Q,
            K,
            V,
            O,
            LSE,
            O_FINAL,
            LSE_FINAL,
            SPLIT_COUNTER,
            SINK,
            Q_SCALE,
            K_SCALE,
            V_SCALE,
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
            stride_qb_i32,
            stride_qs_i32,
            stride_qh_i32,
            stride_kb_i32,
            stride_ks_i32,
            stride_kh_i32,
            stride_vb_i32,
            stride_vs_i32,
            stride_vh_i32,
            stride_ob,
            stride_os,
            stride_oh,
            stride_o_split,
            stride_lse_split,
            stride_of_b,
            stride_of_s,
            stride_of_h,
            qs_sb,
            qs_sh,
            ks_sb,
            ks_sh,
            vs_sb,
            vs_sh,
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

    launch_fa4_fp8_fwd.compile_hints = {
        "fast_fp_math": fast_fp_math,
        "unsafe_fp_math": unsafe_fp_math,
        "llvm_options": {"enable-post-misched": False, "lsr-drop-solution": True},
    }

    def _launch(*args, **kwargs):
        stream = kwargs.pop("stream", fx.Stream(None))
        run_compiled(launch_fa4_fp8_fwd, *args, stream)

    _launch._jit_fn = launch_fa4_fp8_fwd
    return _launch


from ..cache_utils import register_lru_cache as _register_lru_cache


@_register_lru_cache(maxsize=256)
def get_cached_fa4_fp8_fwd_gfx1201(
    device_index: int,
    head_dim: int,
    head_dim_v: int,
    group_size: int,
    causal: bool,
    out_dtype_str: str,
    has_q_scale: bool,
    has_k_scale: bool,
    has_v_scale: bool,
    has_window_left: bool,
    has_window_right: bool,
    has_softcap: bool,
    has_sink: bool,
    pack_gqa: bool,
    return_lse: bool,
    block_m: int,
    block_n: int,
    waves_per_eu: int,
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
        out_dtype_str,
        has_q_scale,
        has_k_scale,
        has_v_scale,
        has_window_left,
        has_window_right,
        has_softcap,
        has_sink,
        pack_gqa,
        return_lse,
        block_m,
        block_n,
        waves_per_eu,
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
        kernel_family="fa4_fp8_fwd",
        device_index=device_index,
        source_files=(__file__,),
        spec_key=spec_key,
        disk_cacheable=(score_mod is None and mask_mod is None),
        builder_fn=lambda: build_fa4_fp8_fwd_gfx1201_module(
            head_dim=head_dim,
            head_dim_v=head_dim_v,
            group_size=group_size,
            causal=causal,
            out_dtype_str=out_dtype_str,
            has_q_scale=has_q_scale,
            has_k_scale=has_k_scale,
            has_v_scale=has_v_scale,
            has_window_left=has_window_left,
            has_window_right=has_window_right,
            has_softcap=has_softcap,
            has_sink=has_sink,
            pack_gqa=pack_gqa,
            return_lse=return_lse,
            block_m=block_m,
            block_n=block_n,
            waves_per_eu=waves_per_eu,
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


def run_fa4_fp8_fwd_gfx1201(
    q,
    k,
    v,
    *,
    scales: Optional[TensorwiseScales] = None,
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
    prefetch_k: Optional[bool] = None,
    q_in_lds: Optional[bool] = None,
    out=None,
    out_dtype=None,
):
    """Execute the native gfx1201 FP8 E4M3FN forward attention kernel."""
    import torch

    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("fa4_amd requires CUDA/HIP tensors")
    if not (q.device == k.device == v.device):
        raise ValueError(f"q/k/v must reside on the same device: {q.device}/{k.device}/{v.device}")

    dev_idx = q.device.index
    arch = check_rdna4_arch(dev_idx)

    if not (q.dtype == k.dtype == v.dtype == torch.float8_e4m3fn):
        raise ValueError(
            f"fwd_fa4_fp8_gfx1201 requires torch.float8_e4m3fn Q/K/V, "
            f"got {q.dtype}/{k.dtype}/{v.dtype}"
        )

    has_cu_q = cu_seqlens_q is not None
    has_cu_k = cu_seqlens_k is not None
    has_su_q = seqused_q is not None
    has_su_k = seqused_k is not None

    if has_cu_q:
        if q.dim() != 3:
            raise ValueError(f"with cu_seqlens_q, q must be 3D, got {q.dim()}D")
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
    if head_dim_qk < 16 or head_dim_qk > 256 or head_dim_qk % 16 != 0:
        raise ValueError(
            f"FP8 head_dim_qk must be a multiple of 16 in [16, 256], got {head_dim_qk}"
        )
    if head_dim_v < 16 or head_dim_v > 256 or head_dim_v % 16 != 0:
        raise ValueError(
            f"FP8 head_dim_v must be a multiple of 16 in [16, 256], got {head_dim_v}"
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

    if not (has_cu_q or has_cu_k or has_su_q or has_su_k):
        if batch == 0 or max_seqlen_q == 0 or max_seqlen_k == 0 or num_heads_q == 0:
            raise ValueError("batch, seqlen_q, seqlen_kv, and num_heads must all be non-zero")
    else:
        if num_heads_q == 0:
            raise ValueError("num_heads must be non-zero")

    scale_flags, scale_tensors, scale_strides = _validate_and_prepare_scales(
        scales,
        batch=batch,
        num_heads_kv=num_heads_kv,
        device=q.device,
        k_is_v=(k is v),
    )

    if out is not None:
        if out_dtype is not None and out.dtype != out_dtype:
            raise ValueError(f"out dtype {out.dtype} != requested out_dtype {out_dtype}")
        target_out_dtype = out.dtype
    elif out_dtype is not None:
        target_out_dtype = out_dtype
    else:
        target_out_dtype = torch.bfloat16

    if target_out_dtype == torch.bfloat16:
        out_dtype_str = "bf16"
    elif target_out_dtype == torch.float16:
        out_dtype_str = "f16"
    else:
        raise ValueError(f"FP8 output dtype must be bf16 or f16, got {target_out_dtype!r}")

    out_shape = (total_q, num_heads_q, head_dim_v) if has_cu_q else (batch, q.shape[1], num_heads_q, head_dim_v)
    lse_shape = (num_heads_q, total_q) if has_cu_q else (batch, num_heads_q, q.shape[1])

    if out is not None:
        if tuple(out.shape) != out_shape or out.dtype != target_out_dtype or out.device != q.device:
            raise ValueError(f"out must match ({out_shape}, {target_out_dtype}, {q.device})")

    if batch == 0 or total_q == 0 or max_seqlen_q == 0:
        out_empty = (
            torch.zeros(out_shape, dtype=target_out_dtype, device=q.device)
            if out is None
            else out.zero_()
        )
        lse_empty = (
            torch.full(lse_shape, float("-inf"), dtype=torch.float32, device=q.device)
            if return_lse
            else None
        )
        return out_empty, lse_empty

    # Ensure 4-byte-aligned pointer & strides and unit innermost stride so packed i32 loads work cleanly.
    def _ensure_fp8_aligned(t):
        if t.data_ptr() % 4 != 0:
            # .contiguous() is a no-op if strides are already contiguous; clone forces aligned allocation.
            return t.clone(memory_format=torch.contiguous_format)
        if t.stride(-1) != 1 or any(s % 4 != 0 for s in t.stride()[:-1]):
            return t.contiguous()
        return t

    q = _ensure_fp8_aligned(q)
    k = _ensure_fp8_aligned(k)
    v = _ensure_fp8_aligned(v)

    # View Q, K, V as uint8/int32-compatible flat views for FlyDSL DLPack (FlyDSL DLPack
    # handles int32 cleanly while torch.float8_e4m3fn may not round-trip through DLPack).
    q_u8 = q.view(torch.uint8)
    k_u8 = k.view(torch.uint8)
    v_u8 = v.view(torch.uint8)

    if has_cu_q:
        stride_qb_i32, stride_qs_i32, stride_qh_i32 = 0, q.stride(0) // 4, q.stride(1) // 4
    else:
        stride_qb_i32, stride_qs_i32, stride_qh_i32 = (
            q.stride(0) // 4,
            q.stride(1) // 4,
            q.stride(2) // 4,
        )
    if has_cu_k:
        stride_kb_i32, stride_ks_i32, stride_kh_i32 = 0, k.stride(0) // 4, k.stride(1) // 4
        stride_vb_i32, stride_vs_i32, stride_vh_i32 = 0, v.stride(0) // 4, v.stride(1) // 4
    else:
        stride_kb_i32, stride_ks_i32, stride_kh_i32 = (
            k.stride(0) // 4,
            k.stride(1) // 4,
            k.stride(2) // 4,
        )
        stride_vb_i32, stride_vs_i32, stride_vh_i32 = (
            v.stride(0) // 4,
            v.stride(1) // 4,
            v.stride(2) // 4,
        )

    if max_seqlen_k > 0:
        k_span_bytes = (max_seqlen_k - 1) * (stride_ks_i32 * 4) + head_dim_qk
        v_span_bytes = (max_seqlen_k - 1) * (stride_vs_i32 * 4) + head_dim_v
        if k_span_bytes > MAX_BUFFER_DESC_BYTES or v_span_bytes > MAX_BUFFER_DESC_BYTES:
            raise ValueError(
                f"FP8 K/V slice span ({max(k_span_bytes, v_span_bytes)} bytes) exceeds 32-bit V# limit"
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
            raise ValueError(f"learnable_sink must have shape ({num_heads_q},) on {q.device}")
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

    if num_splits is None:
        num_splits_req = 1
    else:
        num_splits_req = int(num_splits)
        if num_splits_req < 0:
            raise ValueError(f"num_splits must be >= 0, got {num_splits_req}")

    prelim_split = num_splits_req == 0 or num_splits_req > 1
    user_override = _FwdConfig(
        block_m=block_m,
        block_n=block_n,
        waves_per_eu=waves_per_eu,
        prefetch_k=prefetch_k,
        q_in_lds=q_in_lds,
        pack_gqa=pack_gqa,
    )
    sel_cfg = select_fwd_config(
        arch=arch,
        cu_count=num_cus,
        dtype="fp8",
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
        if eff_num_splits == 1:
            sel_cfg = select_fwd_config(
                arch=arch,
                cu_count=num_cus,
                dtype="fp8",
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

    if out is None:
        out_final = torch.empty(out_shape, dtype=target_out_dtype, device=q.device)
    else:
        if tuple(out.shape) != out_shape or out.dtype != target_out_dtype or out.device != q.device:
            raise ValueError(f"out must match ({out_shape}, {target_out_dtype}, {q.device})")
        out_final = (
            out
            if out.stride(-1) == 1
            else torch.empty(out_shape, dtype=target_out_dtype, device=q.device)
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

    exe = get_cached_fa4_fp8_fwd_gfx1201(
        device_index=dev_idx,
        head_dim=head_dim_qk,
        head_dim_v=head_dim_v,
        group_size=group_size,
        causal=eff_causal,
        out_dtype_str=out_dtype_str,
        has_q_scale=scale_flags[0],
        has_k_scale=scale_flags[1],
        has_v_scale=scale_flags[2],
        has_window_left=has_window_left,
        has_window_right=has_window_right,
        has_softcap=has_softcap,
        has_sink=has_sink,
        pack_gqa=use_pack_gqa,
        return_lse=return_lse or use_split_kv,
        block_m=bm,
        block_n=bn,
        waves_per_eu=wpe,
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
        q_u8,
        k_u8,
        v_u8,
        o_kernel_t,
        lse_kernel_t,
        out_final,
        lse_final_t,
        split_counter_t,
        sink_f32,
        scale_tensors[0],
        scale_tensors[1],
        scale_tensors[2],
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
        stride_qb_i32,
        stride_qs_i32,
        stride_qh_i32,
        stride_kb_i32,
        stride_ks_i32,
        stride_kh_i32,
        stride_vb_i32,
        stride_vs_i32,
        stride_vh_i32,
        stride_ob,
        stride_os,
        stride_oh,
        stride_o_split,
        stride_lse_split,
        stride_of_b,
        stride_of_s,
        stride_of_h,
        *scale_strides,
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
                out_dtype=target_out_dtype,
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
