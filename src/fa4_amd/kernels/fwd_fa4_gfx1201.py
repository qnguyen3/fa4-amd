# SPDX-License-Identifier: MIT
"""Flash Attention 4 forward kernel for AMD RDNA 4 (gfx1201 / Radeon AI PRO R9700).

Key RDNA 4 + FA4 architectural features:
  - Wave32 16x16x16 BF16/FP16 WMMA -> FP32 accumulation.
  - Transposed, 16-byte-aligned bank-conflict-free V_T[d, kv] in LDS so GEMM2
    reads packed v8bf16/v8f16 operands via single 128-bit ``ds_load_b128``
    instructions (eliminating the baseline's 66.7% scalar V LDS load stalls).
  - Double-overlapped K/V global-to-LDS pipeline: K_{t+1} global loads overlap
    with GEMM2_t and V_t global loads overlap with GEMM1_t + Softmax_t.
  - Hardware OOB-checked V# buffer descriptors (OOB_SELECT=3) for zero-copy
    arbitrary sequence lengths and arbitrary BSHD tensor strides.
  - GQA/MQA (with optional ``pack_gqa`` query-head interleaving), ``return_lse``,
    bottom-right causal cross-attention, sliding window ``(left, right)``,
    overflow-safe logit ``softcap``, and ``learnable_sink``.
  - FA4 conditional O-rescaling (``rescale_threshold``) with wave-uniform skip,
    plus optional hybrid Horner polynomial ``exp2`` emulation (``ex2_emu_freq``).
"""

import math as host_math
import threading
from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly, llvm
from flydsl.compiler.protocol import extract_to_ir_values
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.utils import env as _fly_env

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453
_GFX1201_LDS_CAPACITY_BYTES = 65536
# AMDGPU V# buffer descriptors use 32-bit byte offsets/num_records; cap at 2 GiB
# per (batch, kv_head) slice to stay safe against both signed and unsigned wrap.
_MAX_BUFFER_DESC_BYTES = (1 << 31) - 1

_COMPILE_LOCK = threading.Lock()
_DUMMY_LOCK = threading.Lock()

# Degree-3 minimax polynomial for 2^x on x in [0, 1) (from FlashAttention-4 utils.py).
_POLY_EX2_DEG3 = (
    0.9999999995,
    0.69514614,
    0.22756439,
    0.07711909,
)


def _buf_base_i64(base):
    """Return i64 base address of a FlyDSL tensor/memref/pointer argument."""
    raw = extract_to_ir_values(base)[0]
    if str(raw.type).startswith(("!fly.ptr", "!llvm.ptr")):
        return fx.Int64(ptrtoint(base))
    if isinstance(raw.type, (ir.IntegerType, ir.IndexType)):
        return fx.Int64(base)
    aligned = fly.extract_aligned_pointer_as_index(ir.Type.parse("!llvm.ptr<1>"), raw)
    return fx.Int64(llvm.PtrToIntOp(T.i64, aligned).result)


def _compile_and_run(exe, *args):
    """Compile and execute a FlyDSL JIT function, cleaning up MLIR context on error."""
    try:
        return flyc.compile(exe, *args)
    except Exception:
        try:
            while ir.Context.current is not None:
                ir.Context.current.__exit__(None, None, None)
        except Exception:  # noqa: BLE001, S110
            pass
        raise


def _run_compiled(exe, *args):
    """Compile on first call and dispatch via cached CompiledFunction thereafter."""
    if _fly_env.compile.compile_only:
        with _COMPILE_LOCK:
            _compile_and_run(exe, *args)
        return
    cf = getattr(exe, "_cf", None)
    if cf is not None:
        cf(*args)
        return
    with _COMPILE_LOCK:
        cf = getattr(exe, "_cf", None)
        if cf is None:
            exe._cf = _compile_and_run(exe, *args)
            return
    cf(*args)


def get_fa4_fwd_lds_bytes(head_dim: int, block_n: int) -> int:
    """Return static LDS allocation in bytes for the FA4 gfx1201 forward kernel."""
    k_stride = head_dim + 8
    v_t_stride = block_n + 8
    k_elems = block_n * k_stride
    # Extra 8-half (16B) stagger pad per 8 d-rows breaks store bank conflicts
    # while keeping every V_T row 16-byte aligned for ds_load_b128.
    v_elems = head_dim * v_t_stride + (head_dim // 8) * 8
    return (k_elems + v_elems) * 2


def pick_fa4_gfx1201_tiles(
    seqlen_q: int,
    seqlen_kv: int,
    head_dim: int,
    causal: bool,
    *,
    has_window: bool = False,
) -> tuple[int, int, int]:
    """Return ``(block_m, block_n, waves_per_eu)`` tuned for gfx1201."""
    del seqlen_kv, has_window
    if head_dim <= 64:
        if causal:
            return (256, 64, 2) if seqlen_q >= 1024 else (128, 32, 2)
        return 128, 64, 2
    # head_dim == 128:
    # (256, 32) gives 16 waves/WG (512 threads == 32*16 KV chunks -> 1 batch/thread),
    # 2x K/V HBM reuse, 19.5 KB LDS, and lowest VGPR pressure on gfx1201.
    if seqlen_q >= 512:
        return 256, 32, 2
    return 128, 32, 2


def build_fa4_fwd_gfx1201_module(
    head_dim: int,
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

    assert head_dim in (64, 128), f"Phase 1 supports head_dim in (64, 128), got {head_dim}"
    assert dtype_str in ("bf16", "f16"), f"unsupported dtype_str {dtype_str!r}"
    assert block_m % ROWS_PER_WAVE == 0, f"block_m={block_m} must be a multiple of {ROWS_PER_WAVE}"
    assert block_n % K_SUB_N == 0, f"block_n={block_n} must be a multiple of {K_SUB_N}"
    assert group_size >= 1
    if pack_gqa and group_size == 1:
        pack_gqa = False

    lds_bytes = get_fa4_fwd_lds_bytes(head_dim, block_n)
    assert (
        lds_bytes <= _GFX1201_LDS_CAPACITY_BYTES
    ), f"LDS {lds_bytes}B exceeds gfx1201 64KB limit"

    BLOCK_M = block_m
    BLOCK_N = block_n
    HEAD_DIM = head_dim
    GROUP_SIZE = group_size
    CAUSAL = causal
    HAS_WINDOW_LEFT = has_window_left
    HAS_WINDOW_RIGHT = has_window_right or causal
    HAS_SOFTCAP = has_softcap
    HAS_SINK = has_sink
    PACK_GQA = pack_gqa
    RETURN_LSE = return_lse
    RESCALE_THRESHOLD = float(rescale_threshold)
    EX2_EMU_FREQ = int(ex2_emu_freq)
    PREFETCH_K = bool(prefetch_k)

    NUM_WAVES = BLOCK_M // ROWS_PER_WAVE
    BLOCK_SIZE = NUM_WAVES * WARP_SIZE

    N_SUB_TILES = BLOCK_N // K_SUB_N
    NUM_S_ACCS = N_SUB_TILES * 2
    NUM_S_VALS = NUM_S_ACCS * 8

    K_STEP_QK = WMMA_K
    K_STEPS_QK = HEAD_DIM // K_STEP_QK
    WMMA_LANE_K = 8

    D_CHUNK = WMMA_N
    D_CHUNKS = HEAD_DIM // D_CHUNK

    PV_K_STEP = WMMA_K
    PV_K_STEPS = K_SUB_N // PV_K_STEP

    # Cooperative global->LDS load geometry (128-bit = 8 halfs per load).
    VEC_WIDTH = 8
    THREADS_PER_ROW_LOAD = HEAD_DIM // VEC_WIDTH
    NUM_KV_CHUNKS = BLOCK_N * THREADS_PER_ROW_LOAD
    NUM_BATCHES_KV = (NUM_KV_CHUNKS + BLOCK_SIZE - 1) // BLOCK_SIZE
    KV_NEEDS_GUARD = NUM_BATCHES_KV * BLOCK_SIZE != NUM_KV_CHUNKS

    # 16-byte aligned, bank-conflict-free LDS strides for ds_load_b128.
    K_STRIDE = HEAD_DIM + 8
    V_T_STRIDE = BLOCK_N + 8
    V_T_STRIDE_I32 = V_T_STRIDE // 2
    LDS_K_SIZE = BLOCK_N * K_STRIDE
    LDS_V_BASE = LDS_K_SIZE
    LDS_V_BASE_I32 = LDS_V_BASE // 2
    LDS_V_SIZE = HEAD_DIM * V_T_STRIDE + (HEAD_DIM // 8) * 8
    LDS_TOTAL_ELEMS = LDS_K_SIZE + LDS_V_SIZE

    elem_numeric_cls = fx.BFloat16 if dtype_str == "bf16" else fx.Float16

    @fx.struct
    class SharedStorage:
        kv: fx.Array[elem_numeric_cls, LDS_TOTAL_ELEMS, 16]

    rt_tag = f"{RESCALE_THRESHOLD:g}".replace(".", "p")
    kernel_tag = (
        f"fa4_fwd_gfx1201_{dtype_str}_d{HEAD_DIM}_g{GROUP_SIZE}"
        f"_bm{BLOCK_M}_bn{BLOCK_N}_wpe{waves_per_eu}_c{int(CAUSAL)}"
        f"_wl{int(HAS_WINDOW_LEFT)}_wr{int(HAS_WINDOW_RIGHT)}"
        f"_sc{int(HAS_SOFTCAP)}_sk{int(HAS_SINK)}_pg{int(PACK_GQA)}"
        f"_lse{int(RETURN_LSE)}_rt{rt_tag}_ex{EX2_EMU_FREQ}_pk{int(PREFETCH_K)}"
    )

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def fa4_fwd_kernel(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,
        LSE: fx.Tensor,
        SINK: fx.Tensor,
        num_heads_q: fx.Int32,
        num_heads_kv: fx.Int32,
        seq_len_q: fx.Int32,
        seq_len_kv: fx.Int32,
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
        sm_scale: fx.Float32,
        softcap_val: fx.Float32,
        window_left: fx.Int32,
        window_right: fx.Int32,
    ):
        elem_dtype = elem_numeric_cls

        def _fmax(a, b):
            return fx.maxnumf(fx.Float32(a), fx.Float32(b))

        def _as_elem_ptr(tensor, ty=elem_dtype):
            ptr_ty = fx.PointerType.get(
                ty.ir_type,
                address_space=fx.AddressSpace.Global,
            )
            return fx.inttoptr(ptr_ty, _buf_base_i64(tensor))

        def _bounds_checked_buf_ptr(ptr, num_records_bytes):
            # OOB_SELECT=3 zero-fills reads past num_records_bytes.
            flags = (7 << 12) | (4 << 15) | (1 << 24) | (3 << 28)
            buf_ptr_ty = fx.PointerType.get(
                elem_ty=ptr.element_type.ir_type,
                address_space=fx.rocdl.TargetAddressSpace.BufferDesc,
                alignment=ptr.alignment,
            )
            return fx.make_ptr(
                buf_ptr_ty,
                [
                    ptr,
                    fx.Int16(0).ir_value(),
                    fx.Int64(num_records_bytes).ir_value(),
                    fx.Int32(flags).ir_value(),
                ],
            )

        q_elem_ptr = _as_elem_ptr(Q)
        k_elem_ptr = _as_elem_ptr(K)
        v_elem_ptr = _as_elem_ptr(V)
        o_elem_ptr = _as_elem_ptr(O)
        lse_ptr = _as_elem_ptr(LSE, fx.Float32)
        sink_ptr = _as_elem_ptr(SINK, fx.Float32)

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
        lds_kv = lds.kv.ptr
        lds_i32_ptr = fx.inttoptr(
            fx.PointerType.get(
                fx.Int32.ir_type,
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

        def _store_global_v8(elem_ptr, base_idx, val):
            view = fx.make_view(
                fx.add_offset(elem_ptr, fx.Int64(base_idx)),
                fx.make_layout(8, 1),
            )
            view.store(Vec(val))

        def _pack_bf16_v8(f32_vals):
            """Pack 8 f32 values into v8bf16 via upper-16-bit bitwise truncation."""
            c16 = fx.Int32(16)
            cmask = fx.Int32(0xFFFF0000)
            pairs = []
            for j in range_constexpr(4):
                lo = fx.Float32(f32_vals[j * 2]).bitcast(fx.Int32)
                hi = fx.Float32(f32_vals[j * 2 + 1]).bitcast(fx.Int32)
                pairs.append((hi & cmask) | lo.shrui(c16))
            return Vec.from_elements(pairs, fx.Int32).bitcast(elem_dtype)

        def _pack_half_v8(f32_vals):
            if const_expr(dtype_str == "bf16"):
                return _pack_bf16_v8(f32_vals)
            elems = [fx.Float32(f32_vals[j]).to(elem_dtype) for j in range_constexpr(8)]
            return Vec.from_elements(elems, elem_dtype)

        def _exp2_poly(x):
            """FA4 degree-3 Horner polynomial approximation of 2^x on VALU FMA."""
            # Clamp to -127.0 (not -126.0) so masked entries produce exponent 0 -> exact 0.0.
            x_clamped = _fmax(x, fx.Float32(-127.0))
            xf = fx.math.floor(x_clamped)
            frac = x_clamped - xf
            p = fx.Float32(_POLY_EX2_DEG3[3])
            p = fx.math.fma(p, frac, fx.Float32(_POLY_EX2_DEG3[2]))
            p = fx.math.fma(p, frac, fx.Float32(_POLY_EX2_DEG3[1]))
            p = fx.math.fma(p, frac, fx.Float32(_POLY_EX2_DEG3[0]))
            # Scale by 2^floor(x) via IEEE-754 exponent bits.
            exp_i32 = (fx.Int32(xf) + fx.Int32(127)) << fx.Int32(23)
            scale_f = exp_i32.bitcast(fx.Float32)
            return p * scale_f

        # ---- Thread / workgroup coordinates ----
        block_id = fx.Int64(gpu.block_idx.x)
        tid = fx.Int64(gpu.thread_idx.x)
        wave_id = tid // WARP_SIZE
        lane = tid % WARP_SIZE
        lane16 = lane % 16
        klane = lane // 16
        tid_i32 = fx.Int32(tid)
        lane16_i32 = fx.Int32(lane16)
        klane_i32 = fx.Int32(klane)
        wave_q_offset = wave_id * ROWS_PER_WAVE

        seq_len_q_i64 = fx.Int64(seq_len_q)
        seq_len_kv_i64 = fx.Int64(seq_len_kv)
        num_heads_q_i64 = fx.Int64(num_heads_q)
        num_heads_kv_i64 = fx.Int64(num_heads_kv)

        if const_expr(PACK_GQA):
            packed_seq_q = seq_len_q_i64 * fx.Int64(GROUP_SIZE)
            num_q_tiles = (packed_seq_q + BLOCK_M - 1) // BLOCK_M
            if const_expr(CAUSAL):
                # Head-inner + reversed Q-tile: longest causal tiles across all
                # heads launch first, eliminating tail load imbalance.
                kv_head_idx = block_id % num_heads_kv_i64
                batch_q_tile = block_id // num_heads_kv_i64
                q_tile_linear = batch_q_tile % num_q_tiles
                batch_idx = batch_q_tile // num_q_tiles
            else:
                # Tile-inner: co-locate Q-tiles of the same KV head in L2 cache.
                q_tile_linear = block_id % num_q_tiles
                batch_head = block_id // num_q_tiles
                kv_head_idx = batch_head % num_heads_kv_i64
                batch_idx = batch_head // num_heads_kv_i64
        else:
            num_q_tiles = (seq_len_q_i64 + BLOCK_M - 1) // BLOCK_M
            if const_expr(CAUSAL):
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

        if const_expr(CAUSAL):
            q_tile_idx = num_q_tiles - fx.Int64(1) - q_tile_linear
        else:
            q_tile_idx = q_tile_linear
        q_start = q_tile_idx * BLOCK_M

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
            q_in_bounds = packed_row < packed_seq_q
        else:
            q_row = q_start + wave_q_offset + lane16
            q_head_idx = q_head_block
            q_tile_tok_start = q_start
            q_tile_tok_end_excl = q_start + BLOCK_M
            wave_tok_end_excl = q_start + wave_q_offset + ROWS_PER_WAVE
            q_in_bounds = q_row < seq_len_q_i64

        q_row_i32 = fx.Int32(q_row)
        q_row_safe = q_in_bounds.select(q_row, fx.Int64(0))
        q_head_safe = q_in_bounds.select(q_head_idx, fx.Int64(0))

        # ---- Per-(batch, kv_head) hardware bounds-checked V# descriptors for K and V ----
        # Using a per-(batch, kv_head) slice base + OOB_SELECT=3 guarantees branch-free
        # zero-fill for any unaligned seq_len_kv and any strided BSHD view (zero HBM padding!).
        k_bh_off = batch_idx * stride_kb + kv_head_idx * stride_kh
        v_bh_off = batch_idx * stride_vb + kv_head_idx * stride_vh
        k_max_elems = (seq_len_kv_i64 - fx.Int64(1)) * stride_ks + fx.Int64(HEAD_DIM)
        v_max_elems = (seq_len_kv_i64 - fx.Int64(1)) * stride_vs + fx.Int64(HEAD_DIM)

        k_buf_ptr = _bounds_checked_buf_ptr(
            fx.add_offset(k_elem_ptr, k_bh_off),
            k_max_elems * fx.Int64(2),
        )
        v_buf_ptr = _bounds_checked_buf_ptr(
            fx.add_offset(v_elem_ptr, v_bh_off),
            v_max_elems * fx.Int64(2),
        )

        # ---- Cooperative global K/V loaders & LDS storers ----
        def coop_load_kv_global(buf_ptr, stride_s, oob_elem, tile_start):
            tile_start_i64 = fx.Int64(tile_start)
            vecs = []
            for batch in range_constexpr(NUM_BATCHES_KV):
                linear_chunk = tid + fx.Int64(batch * BLOCK_SIZE)
                lds_row = linear_chunk // THREADS_PER_ROW_LOAD
                load_lane = linear_chunk % THREADS_PER_ROW_LOAD
                load_col = load_lane * VEC_WIDTH
                if const_expr(KV_NEEDS_GUARD):
                    chunk_valid = linear_chunk < fx.Int64(NUM_KV_CHUNKS)
                    row_idx = tile_start_i64 + lds_row
                    in_range = chunk_valid & (row_idx < seq_len_kv_i64)
                else:
                    row_idx = tile_start_i64 + lds_row
                    in_range = row_idx < seq_len_kv_i64
                elem_off = in_range.select(row_idx * stride_s + load_col, oob_elem)
                vecs.append(_load_global_v8(buf_ptr, elem_off))
            return vecs

        def coop_store_k_lds(vecs):
            for batch in range_constexpr(NUM_BATCHES_KV):
                linear_chunk_i32 = tid_i32 + fx.Int32(batch * BLOCK_SIZE)
                lds_row = linear_chunk_i32 // fx.Int32(THREADS_PER_ROW_LOAD)
                load_lane = linear_chunk_i32 % fx.Int32(THREADS_PER_ROW_LOAD)
                load_col = load_lane * fx.Int32(VEC_WIDTH)
                lds_idx = lds_row * fx.Int32(K_STRIDE) + load_col
                if const_expr(KV_NEEDS_GUARD):
                    if linear_chunk_i32 < fx.Int32(NUM_KV_CHUNKS):
                        lds_store(lds_idx, vecs[batch])
                else:
                    lds_store(lds_idx, vecs[batch])

        def coop_store_v_lds_transposed(vecs):
            """Pack adjacent kv_row pairs in-wave and store V_T[d, kv] via ds_store_b32."""
            c_shuf_row = fx.Int32(THREADS_PER_ROW_LOAD)
            c_w32 = fx.Int32(WARP_SIZE)
            c_mask_lo = fx.Int32(0xFFFF)
            c_mask_hi = fx.Int32(0xFFFF0000)
            c_shift16 = fx.Int32(16)
            is_odd_lane = (fx.Int32(lane) & c_shuf_row) != fx.Int32(0)
            d_half_off = is_odd_lane.select(fx.Int32(4), fx.Int32(0))
            v_base_i32 = fx.Int32(LDS_V_BASE_I32)

            for batch in range_constexpr(NUM_BATCHES_KV):
                linear_chunk = tid + fx.Int64(batch * BLOCK_SIZE)
                lds_row = linear_chunk // THREADS_PER_ROW_LOAD
                load_lane = linear_chunk % THREADS_PER_ROW_LOAD
                load_col = fx.Int32(load_lane * VEC_WIDTH)

                # Cast v8{bf16,f16} -> v4i32: dw[k] holds (d_{2k}, d_{2k+1})
                v_i32 = Vec(vecs[batch]).bitcast(fx.Int32)
                dw0, dw1, dw2, dw3 = v_i32[0], v_i32[1], v_i32[2], v_i32[3]

                # Exchange 2 dwords with peer lane holding adjacent kv_row (even <-> odd).
                send0 = is_odd_lane.select(dw0, dw2)
                send1 = is_odd_lane.select(dw1, dw3)
                recv0 = fx.Int32(send0).shuffle_xor(c_shuf_row, c_w32)
                recv1 = fx.Int32(send1).shuffle_xor(c_shuf_row, c_w32)

                ev0 = is_odd_lane.select(recv0, dw0)
                od0 = is_odd_lane.select(dw2, recv0)
                ev1 = is_odd_lane.select(recv1, dw1)
                od1 = is_odd_lane.select(dw3, recv1)

                w0 = (ev0 & c_mask_lo) | (od0 << c_shift16)
                w1 = ev0.shrui(c_shift16) | (od0 & c_mask_hi)
                w2 = (ev1 & c_mask_lo) | (od1 << c_shift16)
                w3 = ev1.shrui(c_shift16) | (od1 & c_mask_hi)

                kv_pair = fx.Int32(lds_row) >> fx.Int32(1)
                d_base = load_col + d_half_off
                # Every 8 d-rows add +4 dwords (16B) bank stagger pad.
                stagger = (load_col >> fx.Int32(3)) * fx.Int32(4)
                row0_off = v_base_i32 + d_base * fx.Int32(V_T_STRIDE_I32) + stagger + kv_pair

                if const_expr(KV_NEEDS_GUARD):
                    if linear_chunk < fx.Int64(NUM_KV_CHUNKS):
                        fx.ptr_store(w0, lds_i32_ptr + row0_off)
                        fx.ptr_store(w1, lds_i32_ptr + (row0_off + fx.Int32(V_T_STRIDE_I32)))
                        fx.ptr_store(w2, lds_i32_ptr + (row0_off + fx.Int32(2 * V_T_STRIDE_I32)))
                        fx.ptr_store(w3, lds_i32_ptr + (row0_off + fx.Int32(3 * V_T_STRIDE_I32)))
                else:
                    fx.ptr_store(w0, lds_i32_ptr + row0_off)
                    fx.ptr_store(w1, lds_i32_ptr + (row0_off + fx.Int32(V_T_STRIDE_I32)))
                    fx.ptr_store(w2, lds_i32_ptr + (row0_off + fx.Int32(2 * V_T_STRIDE_I32)))
                    fx.ptr_store(w3, lds_i32_ptr + (row0_off + fx.Int32(3 * V_T_STRIDE_I32)))

        def _load_v_transposed(st_kv_base_val, pks_val, dc_val):
            """Single 128-bit ds_load_b128 from transposed bank-staggered V_T[d, kv]."""
            d_pos = fx.Int32(dc_val * D_CHUNK) + lane16_i32
            stagger_elems = (d_pos >> fx.Int32(3)) << fx.Int32(3)
            kv_col = (
                fx.Int32(st_kv_base_val + pks_val * PV_K_STEP)
                + klane_i32 * fx.Int32(WMMA_LANE_K)
            )
            v_lds_idx = (
                fx.Int32(LDS_V_BASE)
                + d_pos * fx.Int32(V_T_STRIDE)
                + stagger_elems
                + kv_col
            )
            return Vec(lds_load(v_lds_idx, 8))

        # ---- Load Q tile into VGPRs (held resident across all KV tiles) ----
        q_row_base_off = (
            batch_idx * stride_qb + q_row_safe * stride_qs + q_head_safe * stride_qh
        )
        c_zero_v8half = Vec.filled(8, 0.0, elem_dtype)
        q_b_packs = []
        for ks in range_constexpr(K_STEPS_QK):
            q_col = fx.Int64(ks * K_STEP_QK) + klane * WMMA_LANE_K
            raw = _load_global_v8(q_elem_ptr, q_row_base_off + q_col)
            q_b_packs.append(q_in_bounds.select(raw, c_zero_v8half))

        # ---- Constants & softmax scaling ----
        # Use a finite large-negative sentinel (-1e30) internally so fast_fp_math
        # (ninf/nnan) can never constant-fold empty-row checks or produce (-inf)-(-inf)=NaN.
        c_neg_inf = fx.Float32(float("-inf"))
        c_neg_large = fx.Float32(-1.0e30)
        c_empty_thresh = fx.Float32(-1.0e29)
        c_zero_f = fx.Float32(0.0)
        c_one_f = fx.Float32(1.0)
        c_log2e = fx.Float32(_LOG2E)
        c_ln2 = fx.Float32(_LN2)
        c_zero_v8f32 = Vec.filled(8, 0.0, fx.Float32)
        width_i32 = fx.Int32(WARP_SIZE)
        shuf_16_i32 = fx.Int32(16)

        if const_expr(HAS_SOFTCAP):
            # Apply S_cap = softcap * tanh(S * sm_scale / softcap);
            # then softmax uses eff_scale_log2 = LOG2E directly on S_cap.
            pre_tanh_scale = (sm_scale / softcap_val) * fx.Float32(2.0 * _LOG2E)
            eff_scale_log2 = c_log2e
        else:
            eff_scale_log2 = sm_scale * c_log2e

        def reduction_peer(v_f32):
            return fx.Float32(v_f32).shuffle_xor(shuf_16_i32, width_i32)

        # ---- Bottom-right causal & sliding-window KV loop bounds ----
        # Diagonal for query token i is key position (i + causal_offset).
        causal_offset_i64 = seq_len_kv_i64 - seq_len_q_i64
        causal_offset_i32 = fx.Int32(causal_offset_i64)
        q_diag_i32 = q_row_i32 + causal_offset_i32

        if const_expr(HAS_WINDOW_LEFT):
            win_left_i64 = fx.Int64(window_left)
            raw_kv_min = q_tile_tok_start + causal_offset_i64 - win_left_i64
            clamped_min = (raw_kv_min > fx.Int64(0)).select(raw_kv_min, fx.Int64(0))
            kv_tile_min = (clamped_min // fx.Int64(BLOCK_N)) * fx.Int64(BLOCK_N)
            col_min_i32 = q_diag_i32 - window_left
            # Largest col_min across the whole Q tile (at its last token).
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
            col_max_i32 = seq_len_kv - fx.Int32(1)

        # Ensure kv_tile_min <= kv_tile_max so range executes 0 times when empty.
        kv_tile_min_clamped = (kv_tile_min < kv_tile_max).select(
            kv_tile_min, kv_tile_max
        )

        # ---- Prologue K prefetch ----
        if const_expr(PREFETCH_K):
            k_vecs_init = coop_load_kv_global(
                k_buf_ptr, stride_ks, k_max_elems, kv_tile_min_clamped
            )

        init_args = [c_neg_large, c_zero_f]
        for _ in range_constexpr(D_CHUNKS):
            init_args.append(c_zero_v8f32)
        if const_expr(PREFETCH_K):
            for bi in range_constexpr(NUM_BATCHES_KV):
                init_args.append(k_vecs_init[bi])

        # ---- Main KV tile loop ----
        for kv_block_start, inner_iter_args in range(
            kv_tile_min_clamped, kv_tile_max, fx.Int64(BLOCK_N), init=init_args
        ):
            m_running = inner_iter_args[0]
            l_running = inner_iter_args[1]
            o_accs = [inner_iter_args[2 + i] for i in range_constexpr(D_CHUNKS)]

            if const_expr(PREFETCH_K):
                k_vecs_cur = [
                    inner_iter_args[2 + D_CHUNKS + bi]
                    for bi in range_constexpr(NUM_BATCHES_KV)
                ]
            else:
                k_vecs_cur = coop_load_kv_global(
                    k_buf_ptr, stride_ks, k_max_elems, kv_block_start
                )

            # Stage K tile in LDS and synchronize.
            coop_store_k_lds(k_vecs_cur)
            gpu.barrier()

            # Launch V global load asynchronously — overlaps with GEMM1 + Softmax!
            v_vecs_cur = coop_load_kv_global(
                v_buf_ptr, stride_vs, v_max_elems, kv_block_start
            )

            kv_start_i32 = fx.Int32(kv_block_start)
            if const_expr(HAS_WINDOW_RIGHT and HAS_WINDOW_LEFT):
                wave_needs_kv_tile = (kv_start_i32 < wave_kv_limit_i32) & (
                    (kv_start_i32 + fx.Int32(BLOCK_N)) > wave_kv_min_i32
                )
            elif const_expr(HAS_WINDOW_RIGHT):
                wave_needs_kv_tile = kv_start_i32 < wave_kv_limit_i32
            elif const_expr(HAS_WINDOW_LEFT):
                wave_needs_kv_tile = (
                    kv_start_i32 + fx.Int32(BLOCK_N)
                ) > wave_kv_min_i32
            else:
                wave_needs_kv_tile = True

            # ---- GEMM1 + Softmax + P-pack (skipped completely by idle causal/window waves) ----
            def _load_k_step(ks_val):
                k_col = fx.Int32(ks_val * K_STEP_QK) + klane_i32 * fx.Int32(WMMA_LANE_K)
                packs = []
                for st_idx in range_constexpr(N_SUB_TILES):
                    st_base_row = st_idx * K_SUB_N
                    k_row_a = lane16_i32 + fx.Int32(st_base_row)
                    k_row_b = lane16_i32 + fx.Int32(st_base_row + 16)
                    packs.append(Vec(lds_load(k_row_a * fx.Int32(K_STRIDE) + k_col, 8)))
                    packs.append(Vec(lds_load(k_row_b * fx.Int32(K_STRIDE) + k_col, 8)))
                return packs

            p_packs_flat = [c_zero_v8half for _ in range(NUM_S_ACCS)]

            if wave_needs_kv_tile:
                s_accs = [c_zero_v8f32 for _ in range(NUM_S_ACCS)]
                cur_k_packs = _load_k_step(0)
                for ks in range_constexpr(K_STEPS_QK):
                    has_next_k = const_expr(ks + 1 < K_STEPS_QK)
                    if const_expr(has_next_k):
                        next_k_packs = _load_k_step(ks + 1)
                    for st_idx in range_constexpr(N_SUB_TILES):
                        acc_idx_a = st_idx * 2
                        acc_idx_b = st_idx * 2 + 1
                        s_accs[acc_idx_a] = wmma_acc(
                            cur_k_packs[acc_idx_a], q_b_packs[ks], s_accs[acc_idx_a]
                        )
                        s_accs[acc_idx_b] = wmma_acc(
                            cur_k_packs[acc_idx_b], q_b_packs[ks], s_accs[acc_idx_b]
                        )
                    rocdl.sched_barrier(0)
                    if const_expr(has_next_k):
                        cur_k_packs = next_k_packs

                # Flatten S fragments in logical column order.
                s_raw = []
                for acc in range_constexpr(NUM_S_ACCS):
                    for r in range_constexpr(8):
                        s_raw.append(fx.Vector(s_accs[acc])[r])

                # ---- Optional logit softcap: softcap * tanh(s * scale / softcap) ----
                if const_expr(HAS_SOFTCAP):
                    s_capped = []
                    for idx in range_constexpr(NUM_S_VALS):
                        x_scaled = s_raw[idx] * pre_tanh_scale
                        # Overflow-safe tanh: t = exp2(-|2*log2e*x|), |tanh| = (1-t)/(1+t)
                        abs_x = fx.absf(x_scaled)
                        t = fx.exp2(c_zero_f - abs_x, fastmath="fast")
                        abs_th = (c_one_f - t) / (c_one_f + t)
                        th = (x_scaled >= c_zero_f).select(abs_th, c_zero_f - abs_th)
                        s_capped.append(th * softcap_val)
                    s_raw = s_capped

                # ---- Masking (skipped completely on interior tiles) ----
                kv_end_i32 = kv_start_i32 + fx.Int32(BLOCK_N)
                needs_tail = kv_end_i32 > seq_len_kv
                if const_expr(HAS_WINDOW_RIGHT and HAS_WINDOW_LEFT):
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
                    tile_needs_mask = needs_tail | (kv_start_i32 < tile_max_col_min_i32)
                else:
                    tile_needs_mask = needs_tail

                if tile_needs_mask:
                    klane_off_i32 = klane_i32 * fx.Int32(8)
                    s_masked = []
                    for acc in range_constexpr(NUM_S_ACCS):
                        for r in range_constexpr(8):
                            idx = acc * 8 + r
                            col_i32 = (
                                kv_start_i32
                                + fx.Int32(acc * 16 + r)
                                + klane_off_i32
                            )
                            oob = col_i32 >= seq_len_kv
                            if const_expr(HAS_WINDOW_RIGHT):
                                oob = oob | (col_i32 > col_max_i32)
                            if const_expr(HAS_WINDOW_LEFT):
                                oob = oob | (col_i32 < col_min_i32)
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
                    # FA4 lazy rescaling: if old max was valid and shifted by less
                    # than RESCALE_THRESHOLD log2 units, keep m_running and skip both
                    # corr exp2 and all O-accumulator multiplies!
                    skip_rescale = (~m_run_is_empty) & (
                        diff_m_scaled >= fx.Float32(-RESCALE_THRESHOLD)
                    )
                    m_new = skip_rescale.select(m_running, m_candidate)
                    m_new_safe = (m_new < c_empty_thresh).select(c_zero_f, m_new)
                    lane_needs_rescale = (~skip_rescale) & (~m_run_is_empty)
                    any_rescale_mask = fx.Int32(
                        rocdl.ballot(T.i32, extract_to_ir_values(lane_needs_rescale)[0])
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

                p_vals = []
                local_sum = c_zero_f
                for r in range_constexpr(NUM_S_VALS):
                    diff = fx.math.fma(s_raw[r], eff_scale_log2, neg_scaled_max)
                    if const_expr(EX2_EMU_FREQ > 0 and (r % EX2_EMU_FREQ == 0)):
                        p = _exp2_poly(diff)
                    else:
                        p = fx.exp2(diff, fastmath="fast")
                    p_vals.append(p)
                    local_sum = local_sum + p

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

                # ---- Pack P fragments immediately to halve live P VGPRs across barrier ----
                p_packs_tmp = []
                for st_idx in range_constexpr(N_SUB_TILES):
                    for pks in range_constexpr(PV_K_STEPS):
                        acc_idx = st_idx * 2 + pks
                        p_base = acc_idx * 8
                        p_slice = [p_vals[p_base + j] for j in range(8)]
                        p_packs_tmp.append(_pack_half_v8(p_slice))
                p_packs_flat = p_packs_tmp

            # ---- Store V transposed in LDS & synchronize ----
            coop_store_v_lds_transposed(v_vecs_cur)
            gpu.barrier()

            # ---- Prefetch next K tile asynchronously (overlaps with GEMM2!) ----
            if const_expr(PREFETCH_K):
                next_kv_start = fx.Int64(kv_block_start) + fx.Int64(BLOCK_N)
                k_vecs_next = coop_load_kv_global(
                    k_buf_ptr, stride_ks, k_max_elems, next_kv_start
                )

            # ---- GEMM2: O += V_T @ P (vectorized ds_load_b128 + sched-bounded pipeline) ----
            if wave_needs_kv_tile:
                o_tmp = list(o_accs)
                cur_v_packs = [
                    _load_v_transposed(st_idx * K_SUB_N, 0, 0)
                    for st_idx in range_constexpr(N_SUB_TILES)
                ]
                for pks in range_constexpr(PV_K_STEPS):
                    for dc in range_constexpr(D_CHUNKS):
                        next_dc = dc + 1
                        next_pks = pks
                        if const_expr(next_dc >= D_CHUNKS):
                            next_dc = 0
                            next_pks = pks + 1
                        has_next = const_expr(next_pks < PV_K_STEPS)

                        next_v_packs = []
                        if const_expr(has_next):
                            for st_idx in range_constexpr(N_SUB_TILES):
                                next_v_packs.append(
                                    _load_v_transposed(
                                        st_idx * K_SUB_N, next_pks, next_dc
                                    )
                                )

                        for st_idx in range_constexpr(N_SUB_TILES):
                            o_tmp[dc] = wmma_acc(
                                cur_v_packs[st_idx],
                                p_packs_flat[st_idx * PV_K_STEPS + pks],
                                o_tmp[dc],
                            )

                        rocdl.sched_barrier(0)
                        if const_expr(has_next):
                            cur_v_packs = next_v_packs
                o_accs = o_tmp

            yield_args = [m_running, l_running] + o_accs
            if const_expr(PREFETCH_K):
                for bi in range_constexpr(NUM_BATCHES_KV):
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

        o_row_base_off = (
            batch_idx * stride_ob + q_row_safe * stride_os + q_head_safe * stride_oh
        )
        if q_in_bounds:
            for dc in range_constexpr(D_CHUNKS):
                o_norm_vec = o_finals[dc] * inv_l_vec
                o_out = Vec(o_norm_vec).to(elem_dtype)
                d_col = fx.Int64(dc * D_CHUNK) + klane * fx.Int64(8)
                _store_global_v8(o_elem_ptr, o_row_base_off + d_col, o_out)

            if const_expr(RETURN_LSE):
                if klane == fx.Int64(0):
                    lse_val = row_is_empty.select(
                        c_neg_inf,
                        (m_final_log2 + fx.log2(safe_l, fastmath="fast")) * c_ln2,
                    )
                    lse_off = (
                        batch_idx * num_heads_q_i64 + q_head_safe
                    ) * seq_len_q_i64 + q_row_safe
                    fx.ptr_store(lse_val, lse_ptr + fx.Int64(lse_off))

    @flyc.jit
    def launch_fa4_fwd(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,
        LSE: fx.Tensor,
        SINK: fx.Tensor,
        batch_size: fx.Int32,
        num_heads_q: fx.Int32,
        num_heads_kv: fx.Int32,
        seq_len_q: fx.Int32,
        seq_len_kv: fx.Int32,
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
        sm_scale: fx.Float32,
        softcap_val: fx.Float32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        bs_u64 = fx.Uint64(batch_size)
        sq_u64 = fx.Uint64(seq_len_q)
        if const_expr(PACK_GQA):
            packed_sq = sq_u64 * fx.Uint64(GROUP_SIZE)
            num_q_tiles = (packed_sq + BLOCK_M - 1) // BLOCK_M
            grid_x = bs_u64 * num_q_tiles * fx.Uint64(num_heads_kv)
        else:
            num_q_tiles = (sq_u64 + BLOCK_M - 1) // BLOCK_M
            grid_x = bs_u64 * num_q_tiles * fx.Uint64(num_heads_q)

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
            SINK,
            num_heads_q,
            num_heads_kv,
            seq_len_q,
            seq_len_kv,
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
            sm_scale,
            softcap_val,
            window_left,
            window_right,
            value_attrs=kernel_attrs,
        )
        launcher.launch(grid=(grid_x, 1, 1), block=(BLOCK_SIZE, 1, 1), stream=stream)

    launch_fa4_fwd.compile_hints = {
        "fast_fp_math": fast_fp_math,
        "unsafe_fp_math": unsafe_fp_math,
        "llvm_options": {"enable-post-misched": False, "lsr-drop-solution": True},
    }

    def _launch(*args, **kwargs):
        stream = kwargs.pop("stream", fx.Stream(None))
        _run_compiled(launch_fa4_fwd, *args, stream)

    return _launch


@lru_cache(maxsize=128)
def get_cached_fa4_fwd_gfx1201(
    device_index: int,
    head_dim: int,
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
):
    del device_index  # intentionally participates in cache key
    return build_fa4_fwd_gfx1201_module(
        head_dim=head_dim,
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
    )


@lru_cache(maxsize=16)
def _check_gfx1201_arch(device_index: int) -> None:
    import torch

    arch = torch.cuda.get_device_properties(device_index).gcnArchName
    if not arch.lower().split(":")[0].startswith("gfx1201"):
        raise ValueError(f"fwd_fa4_gfx1201 requires gfx1201, got {arch!r}")


_DUMMY_F32_BY_DEVICE: dict[int, object] = {}


def _get_dummy_f32(device):
    import torch

    idx = device.index if device.index is not None else torch.cuda.current_device()
    with _DUMMY_LOCK:
        t = _DUMMY_F32_BY_DEVICE.get(idx)
        if t is None:
            t = torch.empty(1, dtype=torch.float32, device=device)
            _DUMMY_F32_BY_DEVICE[idx] = t
        return t


def _current_raw_stream(device_index: int) -> int:
    import torch

    getter = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    if getter is not None:
        return getter(device_index)
    return torch.cuda.current_stream(device_index).cuda_stream


def run_fa4_fwd_gfx1201(
    q,
    k,
    v,
    *,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int | None, int | None] = (None, None),
    learnable_sink=None,
    softcap: float = 0.0,
    pack_gqa: bool | None = None,
    return_lse: bool = False,
    block_m: int | None = None,
    block_n: int | None = None,
    waves_per_eu: int | None = None,
    rescale_threshold: float = 8.0,
    ex2_emu_freq: int = 0,
    prefetch_k: bool = True,
    out=None,
):
    """Execute the FA4 gfx1201 forward kernel on BSHD tensors.

    Returns:
        ``(out, lse)`` where ``lse`` is an FP32 tensor of shape
        ``(batch, num_heads_q, seqlen_q)`` when ``return_lse=True``, else ``None``.
    """
    import torch

    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("fa4_amd requires CUDA/HIP tensors")
    if not (q.device == k.device == v.device):
        raise ValueError(f"q/k/v must reside on the same device: {q.device}/{k.device}/{v.device}")

    dev_idx = q.device.index
    _check_gfx1201_arch(dev_idx)

    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError(f"expected 4D BSHD tensors, got {q.dim()}/{k.dim()}/{v.dim()}")
    if k.shape != v.shape:
        raise ValueError(f"k/v shapes must match, got {tuple(k.shape)}/{tuple(v.shape)}")
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(f"q/k/v dtypes must match: {q.dtype}/{k.dtype}/{v.dtype}")

    batch, seqlen_q, num_heads_q, head_dim = q.shape
    batch_k, seqlen_kv, num_heads_kv, head_dim_k = k.shape
    if batch != batch_k or head_dim != head_dim_k:
        raise ValueError(
            f"q/k batch and head_dim must match, got q={tuple(q.shape)}, k={tuple(k.shape)}"
        )
    if num_heads_q % num_heads_kv != 0:
        raise ValueError(
            f"num_heads_q ({num_heads_q}) must be divisible by num_heads_kv ({num_heads_kv})"
        )
    if head_dim not in (64, 128):
        raise ValueError(f"Phase 1 fwd_fa4_gfx1201 supports head_dim in (64, 128), got {head_dim}")
    if batch == 0 or seqlen_q == 0 or seqlen_kv == 0 or num_heads_q == 0:
        raise ValueError("batch, seqlen_q, seqlen_kv, and num_heads must all be non-zero")

    if q.dtype == torch.bfloat16:
        dtype_str = "bf16"
    elif q.dtype == torch.float16:
        dtype_str = "f16"
    else:
        raise ValueError(f"Phase 1 fwd_fa4_gfx1201 supports bf16/f16, got {q.dtype!r}")

    # Ensure innermost head_dim is contiguous (arbitrary B/S/H strides are supported zero-copy!).
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()

    # Validate 32-bit V# buffer descriptor span for per-(batch, kv_head) K/V slices.
    k_span_bytes = ((seqlen_kv - 1) * k.stride(1) + head_dim) * 2
    v_span_bytes = ((seqlen_kv - 1) * v.stride(1) + head_dim) * 2
    if k_span_bytes > _MAX_BUFFER_DESC_BYTES or v_span_bytes > _MAX_BUFFER_DESC_BYTES:
        raise ValueError(
            f"K/V per-(batch, kv_head) slice span ({max(k_span_bytes, v_span_bytes)} bytes) "
            f"exceeds gfx1201 32-bit V# buffer descriptor limit ({_MAX_BUFFER_DESC_BYTES} bytes)"
        )

    sm_scale = (
        float(softmax_scale)
        if softmax_scale is not None
        else 1.0 / host_math.sqrt(head_dim)
    )
    if not host_math.isfinite(sm_scale) or sm_scale <= 0.0:
        raise ValueError(f"softmax_scale must be positive finite, got {sm_scale}")

    softcap_f = float(softcap)
    if not host_math.isfinite(softcap_f) or softcap_f < 0.0:
        raise ValueError(f"softcap must be finite and >= 0, got {softcap_f}")
    has_softcap = softcap_f > 0.0

    rescale_f = float(rescale_threshold)
    if not host_math.isfinite(rescale_f) or rescale_f < 0.0:
        raise ValueError(f"rescale_threshold must be finite and >= 0, got {rescale_f}")
    if int(ex2_emu_freq) < 0:
        raise ValueError(f"ex2_emu_freq must be >= 0, got {ex2_emu_freq}")

    # Normalize & clamp window_size=(left, right) per FlashAttention-4 convention:
    # clamping prevents 32-bit signed int wraparound in kernel masking arithmetic,
    # and window_size=(*, 0) canonicalizes to causal scheduling.
    w_left, w_right = window_size
    if w_left is not None and w_left < 0:
        w_left = None
    if w_right is not None and w_right < 0:
        w_right = None
    if causal:
        w_right = 0 if w_right is None else min(w_right, 0)
    if w_left is not None:
        w_left = min(int(w_left), seqlen_kv)
    if w_right is not None:
        w_right = min(int(w_right), seqlen_q)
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
        sink_f32 = _get_dummy_f32(q.device)

    group_size = num_heads_q // num_heads_kv
    if pack_gqa is None:
        # Pack GQA when group_size > 1 and query sequence is short enough that
        # un-packed tiles would under-utilize K/V reuse.
        use_pack_gqa = group_size > 1 and seqlen_q < 512
    else:
        use_pack_gqa = bool(pack_gqa) and group_size > 1

    # Softcap caps logits to [-softcap, +softcap]; disable lazy rescaling if
    # softcap is active or user requested 0.0.
    eff_rescale = 0.0 if has_softcap else rescale_f

    def_bm, def_bn, def_wpe = pick_fa4_gfx1201_tiles(
        seqlen_q,
        seqlen_kv,
        head_dim,
        eff_causal,
        has_window=has_window_left or has_window_right,
    )
    bm = def_bm if block_m is None else int(block_m)
    bn = def_bn if block_n is None else int(block_n)
    wpe = def_wpe if waves_per_eu is None else int(waves_per_eu)

    if out is None:
        out_t = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    else:
        if out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
            raise ValueError(f"out must match q ({q.shape}, {q.dtype}, {q.device})")
        out_t = (
            out
            if out.stride(-1) == 1
            else torch.empty(q.shape, dtype=q.dtype, device=q.device)
        )

    if return_lse:
        lse_t = torch.empty(
            (batch, num_heads_q, seqlen_q), dtype=torch.float32, device=q.device
        )
    else:
        lse_t = _get_dummy_f32(q.device)

    exe = get_cached_fa4_fwd_gfx1201(
        device_index=dev_idx,
        head_dim=head_dim,
        group_size=group_size,
        causal=eff_causal,
        dtype_str=dtype_str,
        has_window_left=has_window_left,
        has_window_right=has_window_right,
        has_softcap=has_softcap,
        has_sink=has_sink,
        pack_gqa=use_pack_gqa,
        return_lse=return_lse,
        block_m=bm,
        block_n=bn,
        waves_per_eu=wpe,
        rescale_threshold=eff_rescale,
        ex2_emu_freq=int(ex2_emu_freq),
        prefetch_k=bool(prefetch_k),
    )
    exe(
        q,
        k,
        v,
        out_t,
        lse_t,
        sink_f32,
        batch,
        num_heads_q,
        num_heads_kv,
        seqlen_q,
        seqlen_kv,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out_t.stride(0),
        out_t.stride(1),
        out_t.stride(2),
        sm_scale,
        softcap_f if has_softcap else 1.0,
        win_left_i32,
        win_right_i32,
        stream=fx.Stream(_current_raw_stream(dev_idx)),
    )

    if out is not None and out_t is not out:
        out.copy_(out_t)
        out_t = out

    return out_t, (lse_t if return_lse else None)
