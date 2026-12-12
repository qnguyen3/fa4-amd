# SPDX-License-Identifier: MIT
"""Shared FlyDSL compilation, runtime, FlexAttention, and Split-KV helpers."""

from __future__ import annotations

import inspect
import os
import threading
from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly, llvm
from flydsl.compiler.protocol import extract_to_ir_values
from flydsl.expr import ptrtoint
from flydsl.expr.typing import T
from flydsl.utils import env as _fly_env

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
RDNA4_ARCHES = ("gfx1200", "gfx1201")
RDNA35_ARCHES = ("gfx1150", "gfx1151")
RDNA3_ARCHES = ("gfx1100", "gfx1101", "gfx1102", "gfx1103")
SUPPORTED_FA4_ARCHES = RDNA4_ARCHES + RDNA35_ARCHES + RDNA3_ARCHES
RDNA4_LDS_CAPACITY_BYTES = 65536
GFX1201_LDS_CAPACITY_BYTES = RDNA4_LDS_CAPACITY_BYTES
GFX1151_LDS_CAPACITY_BYTES = RDNA4_LDS_CAPACITY_BYTES
# AMDGPU V# buffer descriptors use 32-bit byte offsets/num_records; cap at 2 GiB
# per (batch, kv_head) slice to stay safe against both signed and unsigned wrap.
MAX_BUFFER_DESC_BYTES = (1 << 31) - 1

_COMPILE_LOCK = threading.Lock()
_DUMMY_LOCK = threading.Lock()
_DUMMY_F32_BY_DEVICE: dict[int, object] = {}
_DUMMY_I32_BY_DEVICE: dict[int, object] = {}

# Fused single-launch Split-KV atomic-ticket combine workspace constants.
FUSED_COMBINE_MAX_SPLITS = 32
_SPLIT_KV_MAX_O_ELEMS = 2 * 1024 * 1024   # 8 MiB float32 partial O
_SPLIT_KV_MAX_LSE_ELEMS = 128 * 1024      # 512 KiB float32 partial LSE
_SPLIT_KV_MAX_TILES = 16 * 1024           # 64 KiB int32 atomic counters
_SPLIT_KV_MAX_STREAMS = 32
_SPLIT_KV_GRAPH_CTR_SLOTS = 8
_SPLIT_KV_WS_LOCK = threading.Lock()
_SPLIT_KV_WS: dict[tuple[int, int], tuple[object, object, object]] = {}
_SPLIT_KV_GRAPH_CTR_BANK: dict[int, list[object]] = {}
_SPLIT_KV_GRAPH_CTR_NEXT: dict[int, int] = {}


def buf_base_i64(base):
    """Return i64 base address of a FlyDSL tensor/memref/pointer argument."""
    raw = extract_to_ir_values(base)[0]
    if str(raw.type).startswith(("!fly.ptr", "!llvm.ptr")):
        return fx.Int64(ptrtoint(base))
    if isinstance(raw.type, (ir.IntegerType, ir.IndexType)):
        return fx.Int64(base)
    aligned = fly.extract_aligned_pointer_as_index(ir.Type.parse("!llvm.ptr<1>"), raw)
    return fx.Int64(llvm.PtrToIntOp(T.i64, aligned).result)


def as_global_ptr(tensor, elem_ty):
    """Cast a FlyDSL tensor/pointer to a typed Global address-space pointer."""
    ptr_ty = fx.PointerType.get(
        elem_ty.ir_type,
        address_space=fx.AddressSpace.Global,
    )
    return fx.inttoptr(ptr_ty, buf_base_i64(tensor))


def bounds_checked_buf_ptr(ptr, num_records_bytes):
    """Wrap a Global pointer into an AMDGPU V# buffer descriptor with OOB_SELECT=3.

    Hardware returns zero for out-of-bounds reads and drops out-of-bounds writes
    when byte offset >= ``num_records_bytes`` (including ``num_records_bytes == 0``).
    """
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


def compile_and_run(exe, *args):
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


def run_compiled(exe, *args):
    """Compile on first call and dispatch via cached CompiledFunction thereafter."""
    if _fly_env.compile.compile_only:
        with _COMPILE_LOCK:
            compile_and_run(exe, *args)
        return
    cf = getattr(exe, "_cf", None)
    if cf is not None:
        cf(*args)
        return
    with _COMPILE_LOCK:
        cf = getattr(exe, "_cf", None)
        if cf is None:
            exe._cf = compile_and_run(exe, *args)
            return
    cf(*args)


def normalize_arch(arch: str) -> str:
    """Normalize a ROCm arch string (e.g. ``'gfx1201:xnack-'`` -> ``'gfx1201'``)."""
    return str(arch).strip().lower().split(":", 1)[0]


def is_rdna4_arch(arch: str) -> bool:
    """Return True if ``arch`` is a supported AMD RDNA 4 target (``gfx1200`` or ``gfx1201``)."""
    return normalize_arch(arch) in RDNA4_ARCHES


def is_rdna35_arch(arch: str) -> bool:
    """Return True if ``arch`` is an AMD RDNA 3 / RDNA 3.5 target (e.g. ``gfx1151`` Strix Halo)."""
    return normalize_arch(arch) in (RDNA35_ARCHES + RDNA3_ARCHES)


def is_supported_fa4_arch(arch: str) -> bool:
    """Return True if ``arch`` is a supported RDNA 4 or RDNA 3/3.5 WMMA target."""
    return normalize_arch(arch) in SUPPORTED_FA4_ARCHES


@lru_cache(maxsize=16)
def _device_arch_from_torch(device_index: int) -> str:
    import torch

    return normalize_arch(torch.cuda.get_device_properties(device_index).gcnArchName)


def get_device_arch(device_index: int) -> str:
    """Return the normalized target arch for ``device_index``.

    When ``COMPILE_ONLY=1`` and ``FLYDSL_GPU_ARCH`` is set, returns the overridden
    compile target so cross-compilation (e.g. ``gfx1200`` on a ``gfx1201`` host)
    validates and keys caches against the target arch.
    """
    if _fly_env.compile.compile_only:
        override = os.environ.get("FLYDSL_GPU_ARCH", "").strip()
        if override:
            return normalize_arch(override)
    return _device_arch_from_torch(device_index)


def check_fa4_arch(device_index: int) -> str:
    """Validate that ``device_index`` (or ``COMPILE_ONLY`` target) is a supported RDNA 3/3.5/4 GPU."""
    arch = get_device_arch(device_index)
    if not is_supported_fa4_arch(arch):
        raise ValueError(
            f"fa4_amd requires an AMD RDNA 3/3.5/4 GPU ({'/'.join(SUPPORTED_FA4_ARCHES)}), "
            f"got {arch!r}."
        )
    return arch


def check_rdna4_arch(device_index: int) -> str:
    """Validate that ``device_index`` (or ``COMPILE_ONLY`` target) is RDNA 4 (gfx1200/gfx1201)."""
    arch = get_device_arch(device_index)
    if not is_rdna4_arch(arch):
        raise ValueError(
            f"fa4_amd RDNA 4 kernel requires ({'/'.join(RDNA4_ARCHES)}), "
            f"got {arch!r}."
        )
    return arch


def check_gfx1201_arch(device_index: int) -> None:
    """Backwards-compatible alias for :func:`check_rdna4_arch`."""
    check_rdna4_arch(device_index)


@lru_cache(maxsize=16)
def _device_num_cus_from_torch(device_index: int) -> int:
    import torch

    props = torch.cuda.get_device_properties(device_index)
    # On RDNA 3/3.5 (gfx11xx) and RDNA 4 (gfx12xx), HIP multi_processor_count reports WGPs (2 CUs per WGP).
    arch = normalize_arch(props.gcnArchName)
    if arch.startswith(("gfx11", "gfx12")):
        return int(props.multi_processor_count) * 2
    return int(props.multi_processor_count)


def get_device_num_cus(device_index: int) -> int:
    """Return physical CU count for ``device_index`` (or canonical CU count during cross-compile)."""
    if _fly_env.compile.compile_only:
        target = get_device_arch(device_index)
        try:
            hw_arch = _device_arch_from_torch(device_index)
        except Exception:  # noqa: BLE001
            hw_arch = ""
        if target != hw_arch:
            if target == "gfx1151":
                return 40
            if target == "gfx1150":
                return 16
            return 32 if target == "gfx1200" else 64
    return _device_num_cus_from_torch(device_index)


def get_dummy_f32(device):
    import torch

    idx = device.index if device.index is not None else torch.cuda.current_device()
    with _DUMMY_LOCK:
        t = _DUMMY_F32_BY_DEVICE.get(idx)
        if t is None:
            t = torch.empty(1, dtype=torch.float32, device=device)
            _DUMMY_F32_BY_DEVICE[idx] = t
        return t


def _ensure_graph_counter_bank(device, dev_idx: int) -> list[object]:
    """Ensure the per-device bank of pre-zeroed atomic-ticket counters exists (eager only)."""
    bank = _SPLIT_KV_GRAPH_CTR_BANK.get(dev_idx)
    if bank is not None:
        return bank
    import torch

    if torch.cuda.is_current_stream_capturing():
        return []
    with _SPLIT_KV_WS_LOCK:
        bank = _SPLIT_KV_GRAPH_CTR_BANK.get(dev_idx)
        if bank is None:
            bank = [
                torch.zeros(_SPLIT_KV_MAX_TILES, dtype=torch.int32, device=device)
                for _ in range(_SPLIT_KV_GRAPH_CTR_SLOTS)
            ]
            _SPLIT_KV_GRAPH_CTR_BANK[dev_idx] = bank
            _SPLIT_KV_GRAPH_CTR_NEXT[dev_idx] = 0
        return bank


def get_dummy_i32(device):
    import torch

    idx = device.index if device.index is not None else torch.cuda.current_device()
    with _DUMMY_LOCK:
        t = _DUMMY_I32_BY_DEVICE.get(idx)
        if t is None:
            t = torch.zeros(1, dtype=torch.int32, device=device)
            _DUMMY_I32_BY_DEVICE[idx] = t
    if idx not in _SPLIT_KV_GRAPH_CTR_BANK:
        _ensure_graph_counter_bank(device, idx)
    return t


def current_raw_stream(device_index: int) -> int:
    import torch

    getter = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    if getter is not None:
        return getter(device_index)
    return torch.cuda.current_stream(device_index).cuda_stream


def get_split_kv_workspace(
    device,
    stream_ptr: int,
    *,
    num_splits: int,
    out_shape: tuple[int, ...],
    lse_shape: tuple[int, ...],
    num_tiles: int,
):
    """Return ``(out_partial, lse_partial, split_counter)`` for fused Split-KV combine.

    Returns ``None`` when ``num_splits > FUSED_COMBINE_MAX_SPLITS`` or the partial
    buffers exceed the workspace cap, signalling the caller to fall back to the
    2-kernel ``run_fa4_combine_gfx1201`` path.

    - In eager mode: reuses a pre-allocated, pre-zeroed per-``(device, stream)``
      workspace with zero runtime allocations and zero ``zero_()`` kernel launches
      (the last finishing split resets ``split_counter[block_id] = 0`` in-kernel).
    - During HIP Graph capture: allocates graph-pool-private buffers so concurrent
      graphs and stream replays are 100% isolated and bit-identical to eager mode.
    """
    if num_splits <= 1 or num_splits > FUSED_COMBINE_MAX_SPLITS or num_tiles <= 0:
        return None

    o_single = 1
    for d in out_shape:
        o_single *= int(d)
    lse_single = 1
    for d in lse_shape:
        lse_single *= int(d)
    o_elems = num_splits * o_single
    lse_elems = num_splits * lse_single

    if (
        o_elems > _SPLIT_KV_MAX_O_ELEMS
        or lse_elems > _SPLIT_KV_MAX_LSE_ELEMS
        or num_tiles > _SPLIT_KV_MAX_TILES
    ):
        return None

    import torch

    dev_idx = int(device.index if device.index is not None else torch.cuda.current_device())

    if torch.cuda.is_current_stream_capturing():
        out_partial = torch.empty((num_splits, *out_shape), dtype=torch.float32, device=device)
        lse_partial = torch.empty((num_splits, *lse_shape), dtype=torch.float32, device=device)
        bank = _SPLIT_KV_GRAPH_CTR_BANK.get(dev_idx)
        if bank:
            with _SPLIT_KV_WS_LOCK:
                slot = _SPLIT_KV_GRAPH_CTR_NEXT.get(dev_idx, 0) % len(bank)
                _SPLIT_KV_GRAPH_CTR_NEXT[dev_idx] = slot + 1
                counter = bank[slot]
        else:
            counter = torch.zeros((num_tiles,), dtype=torch.int32, device=device)
        return out_partial, lse_partial, counter

    _ensure_graph_counter_bank(device, dev_idx)
    key = (dev_idx, int(stream_ptr))
    ws = _SPLIT_KV_WS.get(key)
    if ws is None:
        with _SPLIT_KV_WS_LOCK:
            ws = _SPLIT_KV_WS.get(key)
            if ws is None:
                if len(_SPLIT_KV_WS) >= _SPLIT_KV_MAX_STREAMS:
                    return None
                o_buf = torch.empty(_SPLIT_KV_MAX_O_ELEMS, dtype=torch.float32, device=device)
                lse_buf = torch.empty(_SPLIT_KV_MAX_LSE_ELEMS, dtype=torch.float32, device=device)
                ctr_buf = torch.zeros(_SPLIT_KV_MAX_TILES, dtype=torch.int32, device=device)
                ws = (o_buf, lse_buf, ctr_buf)
                _SPLIT_KV_WS[key] = ws

    o_buf, lse_buf, ctr_buf = ws
    return (
        o_buf[:o_elems].view((num_splits, *out_shape)),
        lse_buf[:lse_elems].view((num_splits, *lse_shape)),
        ctr_buf,
    )


def choose_auto_num_splits(
    *,
    batch: int,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    num_heads_grid: int,
    block_m: int,
    block_n: int,
    pack_gqa: bool,
    group_size: int,
    num_cus: int = 64,
) -> int:
    """Choose Split-KV split count when ``num_splits == 0`` (auto heuristic).

    Targets saturating all R9700 CUs (2 WGs/CU for HBM latency hiding on decode)
    while ensuring each split processes at least 4 KV tiles so combine overhead
    does not dominate short contexts.
    """
    eff_sq = max_seqlen_q * group_size if pack_gqa else max_seqlen_q
    num_q_tiles = max(1, (eff_sq + block_m - 1) // block_m)
    base_wgs = max(1, batch * num_q_tiles * num_heads_grid)
    total_kv_tiles = (max_seqlen_kv + block_n - 1) // block_n
    # Require >= 4 KV tiles per split (at least 8 total tiles to justify splitting).
    # On RDNA 4 (num_cus = 64 = 32 WGPs), >= num_cus // 2 base WGs already saturates
    # all 32 WGPs (>95% peak GDDR6 bandwidth), so skip splitting when already saturated.
    min_tiles_per_split = 4
    max_useful_splits = total_kv_tiles // min_tiles_per_split
    if max_useful_splits <= 1 or base_wgs >= max(1, num_cus // 2):
        return 1
    # Target 1 WG/CU (64 WGs on R9700) to saturate GDDR6 bandwidth without excess combine overhead.
    target_wgs = num_cus
    desired = (target_wgs + base_wgs - 1) // base_wgs
    splits = min(desired, max_useful_splits, 64)
    return max(1, int(splits))


def torch_dtype_to_flydsl(dtype):
    """Map a PyTorch dtype to a FlyDSL numeric scalar type for AuxTensorView."""
    import torch

    mapping = {
        torch.float32: fx.Float32,
        torch.bfloat16: fx.BFloat16,
        torch.float16: fx.Float16,
        torch.int32: fx.Int32,
        torch.int64: fx.Int64,
        torch.int8: fx.Int8,
        torch.uint8: fx.Uint8,
        torch.bool: fx.Boolean,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported aux_tensor dtype {dtype!r}")
    return mapping[dtype]


def torch_dtype_tag(dtype) -> str:
    import torch

    mapping = {
        torch.float32: "f32",
        torch.bfloat16: "bf16",
        torch.float16: "f16",
        torch.int32: "i32",
        torch.int64: "i64",
        torch.int8: "i8",
        torch.uint8: "u8",
        torch.bool: "bool",
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported aux_tensor dtype {dtype!r}")
    return mapping[dtype]


def aux_scalar_to_flydsl_type(val):
    if isinstance(val, bool):
        return fx.Boolean, "bool"
    if isinstance(val, int):
        return fx.Int32, "i32"
    if isinstance(val, float):
        return fx.Float32, "f32"
    raise TypeError(f"Unsupported aux_scalar type {type(val).__name__}; expected int/float/bool")


def callable_accepts_n_args(fn, n: int) -> bool:
    """Return True if callable ``fn`` can accept ``n`` positional arguments."""
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return False
    pos_count = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            pos_count += 1
    return pos_count >= n


def ensure_flydsl_unit_stride(t):
    """Return ``(dlpack_tensor, logical_strides)`` compatible with FlyDSL auto-dynamic layout.

    FlyDSL's dynamic-layout memref lowering requires ``t.dim() >= 1`` and at least one
    axis with ``stride == 1``. Because our kernels extract only the raw base pointer via
    ``as_global_ptr`` and apply ``logical_strides`` explicitly:
      - Purely broadcast tensors (all logical strides == 0) are wrapped zero-copy as a
        ``(1, ..., 1)`` unit-stride view preserving ``t.dim()`` and ``t.data_ptr()``.
      - Tensors that already have a unit-stride axis are passed through zero-copy.
      - Non-unit strided tensors (e.g. ``t[::2]``) are materialized via ``.contiguous()``
        and their updated logical strides returned.
    """
    ndim = t.dim()
    if ndim == 0:
        return t.reshape(1), (0,)
    logical_strides = tuple(int(t.stride(d)) if t.shape[d] > 1 else 0 for d in range(ndim))
    if t.numel() == 0:
        tc = t.contiguous()
        return tc, tuple(int(tc.stride(d)) if tc.shape[d] > 1 else 0 for d in range(ndim))
    if all(s == 0 for s in logical_strides):
        ones = (1,) * ndim
        return t.as_strided(ones, ones), logical_strides
    if 1 in t.stride():
        return t, logical_strides
    tc = t.contiguous()
    return tc, tuple(int(tc.stride(d)) if tc.shape[d] > 1 else 0 for d in range(ndim))


def invoke_score_mod(
    score_mod,
    score,
    b_idx,
    h_idx,
    q_idx,
    kv_idx,
    seqlen_info,
    aux_views,
    aux_scalars,
):
    """Invoke a user ``score_mod`` supporting both 7-arg and 8-arg FA4 signatures."""
    if callable_accepts_n_args(score_mod, 8):
        return score_mod(
            score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_views, aux_scalars
        )
    return score_mod(score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_views)


def invoke_mask_mod(
    mask_mod,
    b_idx,
    h_idx,
    q_idx,
    kv_idx,
    seqlen_info,
    aux_views,
    aux_scalars,
):
    """Invoke a user ``mask_mod`` supporting both 6-arg and 7-arg FA4 signatures."""
    if callable_accepts_n_args(mask_mod, 7):
        return mask_mod(
            b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_views, aux_scalars
        )
    return mask_mod(b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_views)


def invoke_score_mod_bwd(
    score_mod_bwd,
    grad,
    score,
    b_idx,
    h_idx,
    q_idx,
    kv_idx,
    seqlen_info,
    aux_views,
    aux_scalars,
):
    """Invoke a user ``score_mod_bwd`` supporting both 8-arg and 9-arg FA4 signatures."""
    if callable_accepts_n_args(score_mod_bwd, 9):
        return score_mod_bwd(
            grad, score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_views, aux_scalars
        )
    return score_mod_bwd(
        grad, score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_views
    )
