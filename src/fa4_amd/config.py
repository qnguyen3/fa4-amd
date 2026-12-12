# SPDX-License-Identifier: MIT
"""Architecture-aware config selection & tuning table for AMD RDNA 4 (gfx1200 / gfx1201).

Provides:
  - :class:`DeviceProfile` & :func:`get_device_profile` for dynamic SKU detection
    (R9700 / RX 9070 XT 64 CU, RX 9070 56 CU, RX 9060 XT / gfx1200 32 CU).
  - :func:`select_fwd_config` & :func:`select_bwd_config` keyed on
    ``(arch, cu_count, dtype, head_dim_qk, head_dim_v, causal, seqlen_bucket, has_gqa)``.
  - Versioned JSON tuning table loader/saver (overridable via ``FA4_AMD_TUNING_FILE``).
  - Re-exports :class:`FwdConfig` and :class:`BwdConfig` from :mod:`fa4_amd.types`.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .kernels._common import (
    RDNA4_LDS_CAPACITY_BYTES,
    get_device_arch,
    get_device_num_cus,
    is_rdna35_arch,
    is_rdna4_arch,
    is_supported_fa4_arch,
    normalize_arch,
)
from .types import BwdConfig, FwdConfig

logger = logging.getLogger(__name__)

TUNING_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class DeviceProfile:
    """Hardware profile of an RDNA 4 GPU SKU used for config heuristics."""

    arch: str
    cu_count: int
    lds_bytes: int = RDNA4_LDS_CAPACITY_BYTES
    l3_mb: int = 64

    @property
    def is_gfx1200(self) -> bool:
        return self.arch == "gfx1200"

    @property
    def is_gfx1201(self) -> bool:
        return self.arch == "gfx1201"


def default_profile_for_arch(arch: str, cu_count: Optional[int] = None) -> DeviceProfile:
    """Return a canonical :class:`DeviceProfile` for a supported RDNA 3.5 / RDNA 4 arch string."""
    norm = normalize_arch(arch)
    if not is_supported_fa4_arch(norm):
        raise ValueError(f"Unsupported arch {arch!r}; expected RDNA 3/3.5/4 (e.g. gfx1151, gfx1200, gfx1201)")
    if norm == "gfx1151":
        cus = 40 if cu_count is None else int(cu_count)
        return DeviceProfile(arch="gfx1151", cu_count=cus, lds_bytes=RDNA4_LDS_CAPACITY_BYTES, l3_mb=32)
    if is_rdna35_arch(norm):
        cus = 16 if cu_count is None else int(cu_count)
        return DeviceProfile(arch=norm, cu_count=cus, lds_bytes=RDNA4_LDS_CAPACITY_BYTES, l3_mb=16)
    if norm == "gfx1200":
        cus = 32 if cu_count is None else int(cu_count)
        return DeviceProfile(arch="gfx1200", cu_count=cus, lds_bytes=RDNA4_LDS_CAPACITY_BYTES, l3_mb=32)
    cus = 64 if cu_count is None else int(cu_count)
    return DeviceProfile(arch="gfx1201", cu_count=cus, lds_bytes=RDNA4_LDS_CAPACITY_BYTES, l3_mb=64)


def get_device_profile(device_index: int) -> DeviceProfile:
    """Inspect ``device_index`` (or ``COMPILE_ONLY`` override) and return its :class:`DeviceProfile`."""
    arch = get_device_arch(device_index)
    if not is_supported_fa4_arch(arch):
        raise ValueError(f"fa4_amd requires RDNA 3/3.5/4 (e.g. gfx1151/gfx1200/gfx1201), got {arch!r}")
    if is_rdna35_arch(arch):
        l3 = 32 if arch == "gfx1151" else 16
        return DeviceProfile(
            arch=arch,
            cu_count=get_device_num_cus(device_index),
            lds_bytes=RDNA4_LDS_CAPACITY_BYTES,
            l3_mb=l3,
        )
    if arch == "gfx1200":
        # If cross-compiling on a gfx1201 host (COMPILE_ONLY=1), use canonical 32 CUs for gfx1200.
        try:
            import torch

            hw_arch = normalize_arch(torch.cuda.get_device_properties(device_index).gcnArchName)
            cus = get_device_num_cus(device_index) if hw_arch == "gfx1200" else 32
        except Exception:  # noqa: BLE001
            cus = 32
        return DeviceProfile(arch="gfx1200", cu_count=cus, lds_bytes=RDNA4_LDS_CAPACITY_BYTES, l3_mb=32)
    return DeviceProfile(
        arch="gfx1201",
        cu_count=get_device_num_cus(device_index),
        lds_bytes=RDNA4_LDS_CAPACITY_BYTES,
        l3_mb=64,
    )


def _pad_hdim(d: int) -> int:
    return ((int(d) + 15) // 16) * 16


def seqlen_bucket(seqlen: int) -> str:
    """Bucket sequence length for config lookup."""
    s = int(seqlen)
    if s <= 16:
        return "decode"
    if s <= 512:
        return "short"
    if s <= 2048:
        return "medium"
    return "long"


def normalize_dtype_key(dtype: Any) -> str:
    """Normalize a PyTorch dtype or string into ``'bf16'``, ``'fp16'``, or ``'fp8'``."""
    s = str(dtype).lower()
    if "float8" in s or "fp8" in s or "e4m3" in s:
        return "fp8"
    if "bfloat16" in s or "bf16" in s:
        return "bf16"
    if "float16" in s or "fp16" in s or "f16" in s:
        return "fp16"
    raise ValueError(f"Unsupported attention dtype {dtype!r}")


def _fwd_table_key(
    dtype: str,
    d_qk_pad: int,
    d_v_pad: int,
    causal: bool,
    q_bucket: str,
    has_gqa: bool,
) -> str:
    return f"{dtype}|dqk{d_qk_pad}|dv{d_v_pad}|c{int(causal)}|{q_bucket}|gqa{int(has_gqa)}"


def _bwd_table_key(
    dtype: str,
    d_qk_pad: int,
    d_v_pad: int,
    causal: bool,
    q_bucket: str,
    has_gqa: bool,
) -> str:
    return f"{dtype}|dqk{d_qk_pad}|dv{d_v_pad}|c{int(causal)}|{q_bucket}|gqa{int(has_gqa)}"


# Versioned default tuning table.
#   - gfx1201: empirically validated on Radeon AI PRO R9700 (64 CUs, 0 VGPR spills).
#   - gfx1200: compile-verified analytical defaults for Navi 44 (32 CUs, 32 MB L3, narrower bus).
DEFAULT_RDNA4_TUNING_TABLE: Dict[str, Any] = {
    "schema_version": TUNING_SCHEMA_VERSION,
    "fwd": {
        "gfx1201": {
            # BF16 / FP16 D=128 LLM & DiT (verified 0 spills on R9700)
            "bf16|dqk128|dv128|c1|medium|gqa0": {"block_m": 256, "block_n": 32, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True},
            "bf16|dqk128|dv128|c1|long|gqa0": {"block_m": 256, "block_n": 32, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True},
            "bf16|dqk128|dv128|c1|medium|gqa1": {"block_m": 256, "block_n": 32, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True, "pack_gqa": True},
            "bf16|dqk128|dv128|c1|long|gqa1": {"block_m": 256, "block_n": 32, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True, "pack_gqa": False},
            "bf16|dqk128|dv128|c0|medium|gqa0": {"block_m": 256, "block_n": 32, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True},
            "bf16|dqk128|dv128|c0|long|gqa0": {"block_m": 256, "block_n": 32, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True},
            "fp16|dqk128|dv128|c1|medium|gqa0": {"block_m": 256, "block_n": 32, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True},
            "fp16|dqk128|dv128|c1|long|gqa0": {"block_m": 256, "block_n": 32, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True},
            "fp16|dqk128|dv128|c1|medium|gqa1": {"block_m": 256, "block_n": 32, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True, "pack_gqa": True},
            "fp16|dqk128|dv128|c1|long|gqa1": {"block_m": 256, "block_n": 32, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True, "pack_gqa": False},
            "fp16|dqk128|dv128|c0|medium|gqa0": {"block_m": 256, "block_n": 32, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True},
            "fp16|dqk128|dv128|c0|long|gqa0": {"block_m": 256, "block_n": 32, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True},
            # BF16 / FP16 D=64 DiT
            "bf16|dqk64|dv64|c0|medium|gqa0": {"block_m": 128, "block_n": 64, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True},
            "bf16|dqk64|dv64|c1|medium|gqa0": {"block_m": 128, "block_n": 64, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True},
            "fp16|dqk64|dv64|c0|medium|gqa0": {"block_m": 128, "block_n": 64, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True},
            "fp16|dqk64|dv64|c1|medium|gqa0": {"block_m": 128, "block_n": 64, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True},
            # FP8 E4M3FN (verified 0 spills on R9700)
            "fp8|dqk64|dv64|c0|medium|gqa0": {"block_m": 128, "block_n": 128, "waves_per_eu": 2, "prefetch_k": True},
            "fp8|dqk64|dv64|c0|long|gqa0": {"block_m": 128, "block_n": 128, "waves_per_eu": 2, "prefetch_k": True},
            "fp8|dqk64|dv64|c1|medium|gqa0": {"block_m": 128, "block_n": 64, "waves_per_eu": 2, "prefetch_k": True},
            "fp8|dqk128|dv128|c1|medium|gqa0": {"block_m": 256, "block_n": 64, "waves_per_eu": 2, "prefetch_k": True},
            "fp8|dqk128|dv128|c1|long|gqa0": {"block_m": 256, "block_n": 64, "waves_per_eu": 2, "prefetch_k": True},
            "fp8|dqk128|dv128|c1|medium|gqa1": {"block_m": 256, "block_n": 64, "waves_per_eu": 2, "prefetch_k": True, "pack_gqa": True},
            "fp8|dqk128|dv128|c1|long|gqa1": {"block_m": 256, "block_n": 64, "waves_per_eu": 2, "prefetch_k": True, "pack_gqa": True},
            "fp8|dqk128|dv128|c0|medium|gqa0": {"block_m": 256, "block_n": 64, "waves_per_eu": 2, "prefetch_k": True},
            "fp8|dqk128|dv128|c0|long|gqa0": {"block_m": 256, "block_n": 64, "waves_per_eu": 2, "prefetch_k": True},
        },
        "gfx1200": {
            # Narrower bus & 32 CUs: favor higher arithmetic intensity per byte (larger BN, pack_gqa).
            "bf16|dqk64|dv64|c0|medium|gqa0": {"block_m": 128, "block_n": 64, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True},
            "bf16|dqk64|dv64|c1|medium|gqa0": {"block_m": 128, "block_n": 64, "waves_per_eu": 2, "rescale_threshold": 8.0, "ex2_emu_freq": 0, "prefetch_k": True},
            "fp8|dqk64|dv64|c0|medium|gqa0": {"block_m": 128, "block_n": 128, "waves_per_eu": 2, "prefetch_k": True},
            "fp8|dqk128|dv128|c1|medium|gqa1": {"block_m": 128, "block_n": 64, "waves_per_eu": 2, "prefetch_k": True, "pack_gqa": True},
            "fp8|dqk128|dv128|c1|long|gqa1": {"block_m": 256, "block_n": 64, "waves_per_eu": 2, "prefetch_k": True},
        },
    },
    "bwd": {
        "gfx1201": {
            "bf16|dqk128|dv128|c1|medium|gqa1": {"mode": "two_role"},
            "bf16|dqk128|dv128|c1|long|gqa1": {"mode": "two_role"},
            "bf16|dqk128|dv128|c1|medium|gqa0": {"mode": "two_role"},
            "bf16|dqk64|dv64|c1|medium|gqa1": {"mode": "two_role"},
        },
        "gfx1200": {
            "bf16|dqk128|dv128|c1|medium|gqa1": {"mode": "two_role"},
            "bf16|dqk64|dv64|c1|medium|gqa1": {"mode": "two_role"},
        },
    },
}


def load_tuning_table(path: str | Path) -> Dict[str, Any]:
    """Load and validate a versioned RDNA 4 tuning table JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != TUNING_SCHEMA_VERSION:
        raise ValueError(
            f"Invalid tuning table {path}: expected schema_version={TUNING_SCHEMA_VERSION}"
        )
    return data


def save_tuning_table(path: str | Path, table: Dict[str, Any]) -> Path:
    """Persist a versioned RDNA 4 tuning table JSON file atomically."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(table)
    payload["schema_version"] = TUNING_SCHEMA_VERSION
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path


@lru_cache(maxsize=4)
def _load_external_table_cached(path_str: str, mtime_ns: int) -> Dict[str, Any]:
    del mtime_ns
    return load_tuning_table(path_str)


def get_active_tuning_table() -> Dict[str, Any]:
    """Return the active tuning table, overlaid with ``FA4_AMD_TUNING_FILE`` if configured."""
    env_path = os.environ.get("FA4_AMD_TUNING_FILE", "").strip()
    if not env_path:
        return DEFAULT_RDNA4_TUNING_TABLE
    p = Path(env_path)
    if not p.is_file():
        return DEFAULT_RDNA4_TUNING_TABLE
    try:
        ext = _load_external_table_cached(str(p.resolve()), p.stat().st_mtime_ns)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Ignoring invalid FA4_AMD_TUNING_FILE %s: %s", p, exc)
        return DEFAULT_RDNA4_TUNING_TABLE

    merged: Dict[str, Any] = {
        "schema_version": TUNING_SCHEMA_VERSION,
        "fwd": {
            arch: dict(entries)
            for arch, entries in DEFAULT_RDNA4_TUNING_TABLE.get("fwd", {}).items()
        },
        "bwd": {
            arch: dict(entries)
            for arch, entries in DEFAULT_RDNA4_TUNING_TABLE.get("bwd", {}).items()
        },
    }
    for section in ("fwd", "bwd"):
        for arch, entries in ext.get(section, {}).items():
            if isinstance(entries, dict):
                merged[section].setdefault(arch, {}).update(entries)
    return merged


def _heuristic_fwd_tiles(
    *,
    arch: str,
    cu_count: int,
    dtype_key: str,
    d_qk_pad: int,
    d_v_pad: int,
    causal: bool,
    seqlen_q: int,
    seqlen_kv: int,
    has_gqa: bool,
    split_kv: bool,
    has_block_sparse: bool,
    sparse_block_size: Optional[Tuple[int, int]],
) -> Tuple[int, int, int, Optional[bool]]:
    """Return ``(block_m, block_n, waves_per_eu, suggested_pack_gqa)``."""
    del cu_count
    is_fp8 = dtype_key == "fp8"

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
        can_bn64 = (d_qk_pad + d_v_pad <= 320) if is_fp8 else (d_qk_pad <= 64)
        bn = 64 if (sp_n % 64 == 0 and can_bn64) else 32
        if sp_n % bn != 0:
            raise ValueError(
                f"block_sparse_tensors block_size[1]={sp_n} must be a multiple of 32"
            )
        wpe = 1 if (d_qk_pad + d_v_pad > 320) else 2
        return bm, bn, wpe, None

    # Default pack_gqa policy:
    #   - gfx1200 / gfx1151 (32–40 CUs, narrower/UMA bus): prefer pack_gqa up to seqlen_q <= 1024 to boost AI/byte.
    #   - gfx1201 (56/64 CUs): pack_gqa for short/decode seqlen_q < 512.
    pack_threshold = 1024 if (arch == "gfx1200" or is_rdna35_arch(arch)) else 512
    suggested_pack = bool(has_gqa and seqlen_q < pack_threshold) if not has_block_sparse else False

    if d_qk_pad + d_v_pad > 320:
        # On RDNA 3.5 (gfx1151), v16 WMMA inputs double fragment register width vs RDNA 4 v8,
        # so Q_IN_LDS=True keeps VGPRs clean at BM=64, BN=32, waves_per_eu=1 (0 spills!).
        return 64, 32, 1, suggested_pack

    if d_qk_pad > 128 or d_v_pad > 128:
        bm = 64 if (split_kv and seqlen_q <= 16) else 128
        return bm, 32, 1, suggested_pack

    if is_fp8:
        if split_kv and seqlen_q <= 16:
            return 64, 64, 2, suggested_pack
        if d_qk_pad <= 64 and d_v_pad <= 64:
            if not causal and not split_kv and seqlen_kv >= 512:
                return 128, 128, 2, suggested_pack
            return 128, 64, 2, suggested_pack
        # FP8 D <= 128:
        if arch == "gfx1200" and seqlen_q < 2048:
            # Keep >= 2x more Q tiles in flight across 32 CUs at medium seqlen.
            return 128, 64, 2, suggested_pack
        if seqlen_q >= 512 and not split_kv:
            bm = 256 if (not causal or seqlen_q >= 1024) else 128
            return bm, 64, 2, suggested_pack
        return 128, 64, 2, suggested_pack

    # BF16 / FP16
    if d_qk_pad <= 64 and d_v_pad <= 64:
        if split_kv and seqlen_q <= 16:
            return 64, 32, 2, suggested_pack
        if arch == "gfx1200":
            # Higher arithmetic intensity per KV byte on Navi 44's narrower bus.
            return (128, 64, 2, suggested_pack) if seqlen_q < 2048 else (256, 64, 2, suggested_pack)
        if causal:
            return (128, 64, 2, suggested_pack) if seqlen_q >= 1024 else (128, 32, 2, suggested_pack)
        return 128, 64, 2, suggested_pack

    # BF16 / FP16 D <= 128
    if split_kv and seqlen_q <= 16:
        return 64, 32, 2, suggested_pack
    if is_rdna35_arch(arch):
        # On Strix Halo (40 CUs, v16 WMMA ABI), BM=128 (8 waves) gives 2x more Q tiles across 40 CUs
        # and keeps VGPR pressure well below the 256-VGPR zero-spill ceiling.
        return 128, 32, 2, suggested_pack
    if arch == "gfx1200":
        # 32 CUs: prefer BM=128 until long sequences so WGs saturate all 32 CUs cleanly.
        if seqlen_q >= 2048 and not split_kv:
            return 256, 32, 2, suggested_pack
        return 128, 32, 2, suggested_pack
    if seqlen_q >= 512 and not split_kv:
        return 256, 32, 2, suggested_pack
    return 128, 32, 2, suggested_pack


def select_fwd_config(
    *,
    arch: str = "gfx1201",
    cu_count: Optional[int] = None,
    dtype: Any = "bf16",
    head_dim_qk: int = 128,
    head_dim_v: Optional[int] = None,
    causal: bool = False,
    seqlen_q: int = 1024,
    seqlen_kv: Optional[int] = None,
    has_gqa: bool = False,
    split_kv: bool = False,
    has_block_sparse: bool = False,
    sparse_block_size: Optional[Tuple[int, int]] = None,
    override: Optional[FwdConfig] = None,
    table: Optional[Dict[str, Any]] = None,
) -> FwdConfig:
    """Select a resolved :class:`FwdConfig` for an RDNA 4 GPU and workload shape.

    Explicit non-``None`` fields in ``override`` always take precedence.
    """
    norm_arch = normalize_arch(arch)
    if not is_supported_fa4_arch(norm_arch):
        raise ValueError(f"select_fwd_config requires RDNA 3/3.5/4 arch, got {arch!r}")
    if norm_arch == "gfx1151":
        default_cu = 40
    elif is_rdna35_arch(norm_arch):
        default_cu = 16
    elif norm_arch == "gfx1200":
        default_cu = 32
    else:
        default_cu = 64
    eff_cu = default_cu if cu_count is None else int(cu_count)
    dtype_key = normalize_dtype_key(dtype)
    d_qk_pad = _pad_hdim(head_dim_qk)
    d_v_pad = _pad_hdim(head_dim_qk if head_dim_v is None else head_dim_v)
    eff_skv = seqlen_q if seqlen_kv is None else int(seqlen_kv)

    bm, bn, wpe, suggested_pack = _heuristic_fwd_tiles(
        arch=norm_arch,
        cu_count=eff_cu,
        dtype_key=dtype_key,
        d_qk_pad=d_qk_pad,
        d_v_pad=d_v_pad,
        causal=bool(causal),
        seqlen_q=int(seqlen_q),
        seqlen_kv=eff_skv,
        has_gqa=bool(has_gqa),
        split_kv=bool(split_kv),
        has_block_sparse=bool(has_block_sparse),
        sparse_block_size=sparse_block_size,
    )
    rescale_threshold = 0.0 if dtype_key == "fp8" else 8.0
    ex2_emu_freq = 0
    prefetch_k = True
    # On RDNA 3.5 (v16 WMMA operands), use Q_IN_LDS when D_qk > 128 (e.g. D=256 on Qwen4-35B-A3B)
    # so Q does not occupy 16 * 8 = 128 VGPRs across the KV loop!
    q_in_lds = (d_qk_pad > 128) if is_rdna35_arch(norm_arch) else (d_qk_pad + d_v_pad > 320)
    lds_vec_width = 8 if dtype_key != "fp8" else 16
    pack_gqa = suggested_pack

    # Consult tuning table for non-split, non-block-sparse workloads.
    if not split_kv and not has_block_sparse:
        active = get_active_tuning_table() if table is None else table
        arch_entries = active.get("fwd", {}).get(norm_arch, {})
        key = _fwd_table_key(
            dtype_key, d_qk_pad, d_v_pad, bool(causal), seqlen_bucket(seqlen_q), bool(has_gqa)
        )
        entry = arch_entries.get(key)
        if isinstance(entry, dict):
            bm = int(entry.get("block_m", bm))
            bn = int(entry.get("block_n", bn))
            wpe = int(entry.get("waves_per_eu", wpe))
            if "rescale_threshold" in entry:
                rescale_threshold = float(entry["rescale_threshold"])
            if "ex2_emu_freq" in entry:
                ex2_emu_freq = int(entry["ex2_emu_freq"])
            if "prefetch_k" in entry:
                prefetch_k = bool(entry["prefetch_k"])
            if "q_in_lds" in entry and entry["q_in_lds"] is not None:
                q_in_lds = bool(entry["q_in_lds"])
            if "pack_gqa" in entry and entry["pack_gqa"] is not None:
                pack_gqa = bool(entry["pack_gqa"])
            if "lds_vec_width" in entry and entry["lds_vec_width"] is not None:
                lds_vec_width = int(entry["lds_vec_width"])

    num_splits: Optional[int] = None
    if override is not None:
        if not isinstance(override, FwdConfig):
            raise TypeError(f"override must be FwdConfig or None, got {type(override).__name__}")
        if override.block_m is not None:
            bm = int(override.block_m)
        if override.block_n is not None:
            bn = int(override.block_n)
        if override.waves_per_eu is not None:
            wpe = int(override.waves_per_eu)
        if override.rescale_threshold is not None:
            rescale_threshold = float(override.rescale_threshold)
        if override.ex2_emu_freq is not None:
            ex2_emu_freq = int(override.ex2_emu_freq)
        if override.prefetch_k is not None:
            prefetch_k = bool(override.prefetch_k)
        if override.q_in_lds is not None:
            q_in_lds = bool(override.q_in_lds)
        if override.num_splits is not None:
            num_splits = int(override.num_splits)
        if override.pack_gqa is not None:
            pack_gqa = bool(override.pack_gqa)
        if override.lds_vec_width is not None:
            lds_vec_width = int(override.lds_vec_width)

    return FwdConfig(
        block_m=bm,
        block_n=bn,
        waves_per_eu=wpe,
        rescale_threshold=rescale_threshold,
        ex2_emu_freq=ex2_emu_freq,
        prefetch_k=prefetch_k,
        q_in_lds=q_in_lds,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        lds_vec_width=lds_vec_width,
    )


def select_bwd_config(
    *,
    arch: str = "gfx1201",
    cu_count: Optional[int] = None,
    dtype: Any = "bf16",
    head_dim_qk: int = 128,
    head_dim_v: Optional[int] = None,
    causal: bool = False,
    seqlen_q: int = 1024,
    seqlen_kv: Optional[int] = None,
    has_gqa: bool = False,
    deterministic: bool = False,
    override: Optional[BwdConfig] = None,
    table: Optional[Dict[str, Any]] = None,
) -> BwdConfig:
    """Select a resolved :class:`BwdConfig` for an RDNA 4 GPU and workload shape."""
    del cu_count, seqlen_kv
    norm_arch = normalize_arch(arch)
    if not is_supported_fa4_arch(norm_arch):
        raise ValueError(f"select_bwd_config requires RDNA 3/3.5/4 arch, got {arch!r}")
    dtype_key = normalize_dtype_key(dtype)
    d_qk_pad = _pad_hdim(head_dim_qk)
    d_v_pad = _pad_hdim(head_dim_qk if head_dim_v is None else head_dim_v)

    mode = "two_role"
    block_m: Optional[int] = None
    block_n: Optional[int] = None
    # Leave waves_per_eu unset by default so Role-1 (dkv) and Role-2 (dq) keep
    # their distinct per-role defaults (e.g. dkv=2, dq=4/8) unless overridden.
    waves_per_eu: Optional[int] = None

    active = get_active_tuning_table() if table is None else table
    arch_entries = active.get("bwd", {}).get(norm_arch, {})
    key = _bwd_table_key(
        dtype_key, d_qk_pad, d_v_pad, bool(causal), seqlen_bucket(seqlen_q), bool(has_gqa)
    )
    entry = arch_entries.get(key)
    if isinstance(entry, dict):
        if "mode" in entry and entry["mode"] in ("auto", "two_role", "fused"):
            mode = str(entry["mode"])
        if entry.get("block_m") is not None:
            block_m = int(entry["block_m"])
        if entry.get("block_n") is not None:
            block_n = int(entry["block_n"])
        if entry.get("waves_per_eu") is not None:
            waves_per_eu = int(entry["waves_per_eu"])

    if deterministic or d_qk_pad > 128 or d_v_pad > 128:
        mode = "two_role"

    if override is not None:
        if not isinstance(override, BwdConfig):
            raise TypeError(f"override must be BwdConfig or None, got {type(override).__name__}")
        if override.mode != "auto":
            mode = override.mode
        if override.block_m is not None:
            block_m = int(override.block_m)
        if override.block_n is not None:
            block_n = int(override.block_n)
        if override.waves_per_eu is not None:
            waves_per_eu = int(override.waves_per_eu)

    return BwdConfig(
        mode=mode,
        block_m=block_m,
        block_n=block_n,
        waves_per_eu=waves_per_eu,
    )


def config_to_dict(cfg: FwdConfig | BwdConfig) -> Dict[str, Any]:
    """Serialize a :class:`FwdConfig` or :class:`BwdConfig`, omitting ``None`` fields."""
    return {k: v for k, v in asdict(cfg).items() if v is not None}


__all__ = [
    "BwdConfig",
    "DEFAULT_RDNA4_TUNING_TABLE",
    "DeviceProfile",
    "FwdConfig",
    "TUNING_SCHEMA_VERSION",
    "config_to_dict",
    "default_profile_for_arch",
    "get_active_tuning_table",
    "get_device_profile",
    "load_tuning_table",
    "normalize_dtype_key",
    "save_tuning_table",
    "select_bwd_config",
    "select_fwd_config",
    "seqlen_bucket",
]
