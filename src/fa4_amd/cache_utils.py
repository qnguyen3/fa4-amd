# SPDX-License-Identifier: MIT
"""Persistent disk kernel cache, AMDGPU metadata inspector, and AOT precompile CLI.

Why this exists alongside FlyDSL's own ``~/.flydsl/cache``:
  FlyDSL's built-in ``.pkl`` cache still runs AST rewriting and full Python -> MLIR
  tracing (~70-350 ms per kernel) before checking disk on every process restart.
  Here we export compiled kernels via ``CompiledFunction.export_to_c`` into standalone
  ELF ``.o`` artifacts (embedding the AMDGPU HSACO) under ``~/.cache/fa4_amd/``
  (overridable via ``FA4_AMD_CACHE_DIR``) and reload them directly via
  ``flyc.load_module`` (~3-10 ms), bypassing Python kernel building, AST rewriting,
  MLIR tracing, and LLVM compilation completely.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import struct
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from functools import lru_cache, wraps
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.utils import env as _fly_env

from .kernels._common import (
    _COMPILE_LOCK,
    get_device_arch,
    is_rdna35_arch,
    is_rdna4_arch,
    is_supported_fa4_arch,
    normalize_arch,
)

logger = logging.getLogger(__name__)

CACHE_SCHEMA_VERSION = 1
_COMMON_FILE = str(Path(__file__).resolve().parent / "kernels" / "_common.py")
_CACHE_ENV_VARS = (
    "FLYDSL_COMPILE_OPT_LEVEL",
    "FLYDSL_COMPILE_BACKEND",
    "FLYDSL_COMPILE_LLVM_DIR",
    "FLYDSL_COMPILE_ROCM_PATH",
    "FLYDSL_DEBUG_ENABLE_DEBUG_INFO",
)

_STATS_LOCK = threading.Lock()
_CACHE_STATS: Dict[str, int] = {
    "mem_hits": 0,
    "disk_hits": 0,
    "misses": 0,
    "disk_writes": 0,
    "fallbacks": 0,
}
_LAST_KERNEL_STATS: Dict[str, List[Dict[str, Any]]] = {}
_LAUNCHER_REGISTRY_LOCK = threading.Lock()
_LAUNCHER_REGISTRY: Dict[Tuple[Any, ...], "PersistentKernelLauncher"] = {}
_LRU_CLEAR_HOOKS: List[Callable[[], None]] = []


def register_lru_cache(maxsize: int = 256):
    """Wrap a ``get_cached_*`` function with ``lru_cache`` keyed by active target arch."""

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @lru_cache(maxsize=maxsize)
        def _cached(_target_arch: str, *args: Any, **kwargs: Any) -> Any:
            del _target_arch
            return fn(*args, **kwargs)

        @wraps(fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            dev_idx = args[0] if args else kwargs.get("device_index", 0)
            arch = get_device_arch(dev_idx)
            return _cached(arch, *args, **kwargs)

        _wrapper.cache_clear = _cached.cache_clear
        _wrapper.cache_info = _cached.cache_info
        _LRU_CLEAR_HOOKS.append(_cached.cache_clear)
        return _wrapper

    return _decorator


def get_cache_dir() -> Path:
    """Return the persistent disk cache root (``FA4_AMD_CACHE_DIR`` or ``~/.cache/fa4_amd``)."""
    raw = os.environ.get("FA4_AMD_CACHE_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cache" / "fa4_amd"


def is_disk_cache_enabled() -> bool:
    """Return True unless ``FA4_AMD_DISABLE_CACHE`` is truthy or debug dumping is active."""
    raw = os.environ.get("FA4_AMD_DISABLE_CACHE", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return False
    if _fly_env.debug.dump_ir or _fly_env.debug.dump_asm:
        return False
    return True


def _rocm_version_tag() -> str:
    try:
        import torch

        hip = getattr(torch.version, "hip", None)
        if hip:
            return str(hip)
    except Exception:  # noqa: BLE001
        pass
    return "unknown"


@lru_cache(maxsize=1)
def _flydsl_version_tag() -> str:
    ver = getattr(flydsl, "__version__", "unknown")
    # Include the native digest table if present (instant import, no subprocess or bitcode hashing).
    try:
        from flydsl._mlir._mlir_libs._native_digest import NATIVE_SHA256

        h = hashlib.sha256()
        for k, v in sorted(NATIVE_SHA256.items()):
            h.update(f"{k}:{v}\n".encode("utf-8"))
        return f"{ver}:{h.hexdigest()[:16]}"
    except Exception:  # noqa: BLE001
        return str(ver)


@lru_cache(maxsize=64)
def _file_sha256_cached(path_str: str, mtime_ns: int, size: int) -> str:
    del mtime_ns, size
    h = hashlib.sha256()
    with open(path_str, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def source_files_sha256(paths: Sequence[str | Path]) -> str:
    """Compute a combined SHA-256 digest over ``paths`` (memoized by mtime+size)."""
    h = hashlib.sha256()
    for p in sorted({str(Path(x).resolve()) for x in paths}):
        st = os.stat(p)
        digest = _file_sha256_cached(p, st.st_mtime_ns, st.st_size)
        h.update(f"{Path(p).name}:{digest}\n".encode("utf-8"))
    return h.hexdigest()


def _tensor_abi_sig(args: Tuple[Any, ...]) -> Tuple[Any, ...]:
    """Compute FlyDSL C-ABI layout signature for runtime ``torch.Tensor`` arguments.

    FlyDSL marks all shapes dynamic and marks the first axis with ``stride == 1``
    as static; all other stride axes are dynamic. Including ``(dtype, ndim, unit_axis)``
    guarantees different batch/seqlen/head sizes reuse the same cached ``.o`` while
    never colliding across distinct tensor ranks, dtypes, or degenerate unit-stride layouts.
    """
    import torch

    sig: List[Any] = []
    for a in args:
        if isinstance(a, torch.Tensor):
            strides = a.stride()
            unit_axis = strides.index(1) if 1 in strides else -1
            sig.append((str(a.dtype), a.ndim, unit_axis))
    return tuple(sig)


def _canonicalize_spec(obj: Any) -> Any:
    """Convert a specialization key into a JSON-serializable structure."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (tuple, list)):
        return [_canonicalize_spec(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _canonicalize_spec(v) for k, v in sorted(obj.items())}
    return repr(obj)


def compute_cache_key(
    *,
    kernel_family: str,
    arch: str,
    source_files: Sequence[str | Path],
    spec_key: Tuple[Any, ...],
    abi_sig: Tuple[Any, ...],
) -> str:
    """Compute a deterministic SHA-256 cache key for a compiled kernel specialization."""
    env_tuple = [(k, os.environ.get(k, "")) for k in _CACHE_ENV_VARS]
    payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "family": kernel_family,
        "arch": normalize_arch(arch),
        "rocm": _rocm_version_tag(),
        "flydsl": _flydsl_version_tag(),
        "src_sha256": source_files_sha256(source_files),
        "env": env_tuple,
        "spec": _canonicalize_spec(spec_key),
        "abi": _canonicalize_spec(abi_sig),
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@contextmanager
def _file_lock(lock_path: Path, *, exclusive: bool, timeout: float = 60.0):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
    op = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                fcntl.flock(fd, op | fcntl.LOCK_NB)
                break
            except (OSError, BlockingIOError):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out acquiring lock {lock_path}") from None
                time.sleep(0.02)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Pure-Python AMDGPU MessagePack metadata parser (for zero-spill verification)
# ---------------------------------------------------------------------------


def _mp_decode(buf: bytes, pos: int) -> Tuple[Any, int]:
    """Decode one MessagePack value starting at ``buf[pos]``."""
    b = buf[pos]
    pos += 1
    if b <= 0x7F:
        return b, pos
    if b >= 0xE0:
        return b - 256, pos
    if 0x80 <= b <= 0x8F:
        return _mp_decode_map(buf, pos, b & 0x0F)
    if 0x90 <= b <= 0x9F:
        return _mp_decode_array(buf, pos, b & 0x0F)
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        return buf[pos : pos + n].decode("utf-8", errors="replace"), pos + n
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b == 0xC4:
        n = buf[pos]
        return buf[pos + 1 : pos + 1 + n], pos + 1 + n
    if b == 0xC5:
        (n,) = struct.unpack_from(">H", buf, pos)
        return buf[pos + 2 : pos + 2 + n], pos + 2 + n
    if b == 0xC6:
        (n,) = struct.unpack_from(">I", buf, pos)
        return buf[pos + 4 : pos + 4 + n], pos + 4 + n
    if b == 0xCA:
        (v,) = struct.unpack_from(">f", buf, pos)
        return v, pos + 4
    if b == 0xCB:
        (v,) = struct.unpack_from(">d", buf, pos)
        return v, pos + 8
    if b == 0xCC:
        return buf[pos], pos + 1
    if b == 0xCD:
        (v,) = struct.unpack_from(">H", buf, pos)
        return v, pos + 2
    if b == 0xCE:
        (v,) = struct.unpack_from(">I", buf, pos)
        return v, pos + 4
    if b == 0xCF:
        (v,) = struct.unpack_from(">Q", buf, pos)
        return v, pos + 8
    if b == 0xD0:
        (v,) = struct.unpack_from(">b", buf, pos)
        return v, pos + 1
    if b == 0xD1:
        (v,) = struct.unpack_from(">h", buf, pos)
        return v, pos + 2
    if b == 0xD2:
        (v,) = struct.unpack_from(">i", buf, pos)
        return v, pos + 4
    if b == 0xD3:
        (v,) = struct.unpack_from(">q", buf, pos)
        return v, pos + 8
    if b == 0xD9:
        n = buf[pos]
        return buf[pos + 1 : pos + 1 + n].decode("utf-8", errors="replace"), pos + 1 + n
    if b == 0xDA:
        (n,) = struct.unpack_from(">H", buf, pos)
        return buf[pos + 2 : pos + 2 + n].decode("utf-8", errors="replace"), pos + 2 + n
    if b == 0xDB:
        (n,) = struct.unpack_from(">I", buf, pos)
        return buf[pos + 4 : pos + 4 + n].decode("utf-8", errors="replace"), pos + 4 + n
    if b == 0xDC:
        (n,) = struct.unpack_from(">H", buf, pos)
        return _mp_decode_array(buf, pos + 2, n)
    if b == 0xDD:
        (n,) = struct.unpack_from(">I", buf, pos)
        return _mp_decode_array(buf, pos + 4, n)
    if b == 0xDE:
        (n,) = struct.unpack_from(">H", buf, pos)
        return _mp_decode_map(buf, pos + 2, n)
    if b == 0xDF:
        (n,) = struct.unpack_from(">I", buf, pos)
        return _mp_decode_map(buf, pos + 4, n)
    raise ValueError(f"Unsupported msgpack tag 0x{b:02x} at offset {pos - 1}")


def _mp_decode_array(buf: bytes, pos: int, count: int) -> Tuple[List[Any], int]:
    out: List[Any] = []
    for _ in range(count):
        val, pos = _mp_decode(buf, pos)
        out.append(val)
    return out, pos


def _mp_decode_map(buf: bytes, pos: int, count: int) -> Tuple[Dict[Any, Any], int]:
    out: Dict[Any, Any] = {}
    for _ in range(count):
        k, pos = _mp_decode(buf, pos)
        v, pos = _mp_decode(buf, pos)
        out[k] = v
    return out, pos


def parse_amdgpu_kernel_stats(blob: bytes) -> List[Dict[str, Any]]:
    """Extract per-kernel AMDGPU hardware stats from a compiled ``.o`` or ``.hsaco`` blob.

    Returns a list of dicts with ``name``, ``vgpr_count``, ``sgpr_count``,
    ``vgpr_spill_count``, ``sgpr_spill_count``, ``scratch_bytes``, ``lds_bytes``,
    and ``wavefront_size``.
    """
    marker = b"\xaeamdhsa.kernels"
    results: List[Dict[str, Any]] = []
    search_pos = 0
    while True:
        idx = blob.find(marker, search_pos)
        if idx < 0:
            break
        search_pos = idx + len(marker)
        try:
            kernels, _ = _mp_decode(blob, search_pos)
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(kernels, list):
            continue
        for k in kernels:
            if not isinstance(k, dict):
                continue
            results.append(
                {
                    "name": str(k.get(".name", "")),
                    "vgpr_count": int(k.get(".vgpr_count", 0)),
                    "sgpr_count": int(k.get(".sgpr_count", 0)),
                    "vgpr_spill_count": int(k.get(".vgpr_spill_count", 0)),
                    "sgpr_spill_count": int(k.get(".sgpr_spill_count", 0)),
                    "scratch_bytes": int(k.get(".private_segment_fixed_size", 0)),
                    "lds_bytes": int(k.get(".group_segment_fixed_size", 0)),
                    "wavefront_size": int(k.get(".wavefront_size", 32)),
                }
            )
    return results


def inspect_compiled_function_stats(cf: Any) -> List[Dict[str, Any]]:
    """Inspect AMDGPU register/spill/LDS stats from a FlyDSL :class:`CompiledFunction`."""
    try:
        with tempfile.TemporaryDirectory(prefix="fa4-amd-inspect-") as tmp:
            cf.export_to_c(tmp, "fa4_inspect", "fa4_inspect")
            blob = (Path(tmp) / "fa4_inspect.o").read_bytes()
        return parse_amdgpu_kernel_stats(blob)
    except Exception:  # noqa: BLE001
        return []


def get_last_kernel_stats(kernel_family: Optional[str] = None) -> Dict[str, List[Dict[str, Any]]] | List[Dict[str, Any]]:
    """Return the most recently observed AMDGPU kernel stats (by family or all)."""
    with _STATS_LOCK:
        if kernel_family is not None:
            return list(_LAST_KERNEL_STATS.get(kernel_family, ()))
        return {k: list(v) for k, v in _LAST_KERNEL_STATS.items()}


def reset_last_kernel_stats() -> None:
    """Clear recorded per-family kernel stats (useful before inspecting a candidate)."""
    with _STATS_LOCK:
        _LAST_KERNEL_STATS.clear()


# ---------------------------------------------------------------------------
# Persistent AOT kernel launcher
# ---------------------------------------------------------------------------


def _record_stats(family: str, stats: List[Dict[str, Any]]) -> None:
    if not stats:
        return
    with _STATS_LOCK:
        _LAST_KERNEL_STATS[family] = stats


class PersistentKernelLauncher:
    """Lazy launcher that loads AOT ``.o`` kernels from disk before ever tracing MLIR."""

    def __init__(
        self,
        *,
        kernel_family: str,
        arch: str,
        source_files: Tuple[str, ...],
        spec_key: Tuple[Any, ...],
        builder_fn: Callable[[], Callable[..., Any]],
        disk_cacheable: bool = True,
    ):
        self.kernel_family = kernel_family
        self.arch = normalize_arch(arch)
        self.source_files = source_files
        self.spec_key = spec_key
        self._builder_fn = builder_fn
        self._disk_cacheable = bool(disk_cacheable)
        self._lock = threading.Lock()
        self._mem_cf: Dict[Tuple[Any, ...], Any] = {}
        self._mem_stats: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
        self._built_launcher: Optional[Callable[..., Any]] = None
        self._built_jit_fn: Optional[Any] = None

    def _ensure_built(self) -> Tuple[Callable[..., Any], Optional[Any]]:
        if self._built_launcher is None:
            launcher = self._builder_fn()
            self._built_launcher = launcher
            self._built_jit_fn = getattr(launcher, "_jit_fn", None)
        return self._built_launcher, self._built_jit_fn

    def _artifact_paths(self, key_hash: str) -> Tuple[Path, Path, Path]:
        arch_dir = get_cache_dir() / self.arch
        stem = f"{self.kernel_family}_{key_hash[:32]}"
        return (
            arch_dir / f"{stem}.o",
            arch_dir / f"{stem}.meta.json",
            arch_dir / f"{stem}.lock",
        )

    def _try_load_from_disk(self, obj_path: Path, meta_path: Path, lock_path: Path) -> Optional[Any]:
        if not obj_path.is_file():
            return None
        try:
            with _file_lock(lock_path, exclusive=False):
                if not obj_path.is_file():
                    return None
                cf = flyc.load_module(obj_path)
            stats: List[Dict[str, Any]] = []
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    stats = meta.get("kernels", [])
                except Exception:  # noqa: BLE001
                    stats = []
            if not stats:
                stats = parse_amdgpu_kernel_stats(obj_path.read_bytes())
            _record_stats(self.kernel_family, stats)
            return cf
        except Exception as exc:  # noqa: BLE001
            logger.debug("fa4_amd disk cache load failed for %s: %s", obj_path, exc)
            return None

    def _save_to_disk(
        self,
        cf: Any,
        *,
        key_hash: str,
        obj_path: Path,
        meta_path: Path,
        lock_path: Path,
        overwrite: bool = False,
    ) -> List[Dict[str, Any]]:
        stats: List[Dict[str, Any]] = []
        try:
            obj_path.parent.mkdir(parents=True, exist_ok=True)
            with _file_lock(lock_path, exclusive=True):
                if obj_path.is_file() and not overwrite:
                    stats = parse_amdgpu_kernel_stats(obj_path.read_bytes())
                    return stats
                with tempfile.TemporaryDirectory(prefix="fa4-amd-export-") as tmp:
                    # Keep C export symbol short, valid identifier, and unique per artifact.
                    sym = f"fa4_{key_hash[:24]}"
                    cf.export_to_c(tmp, sym, sym)
                    exported_obj = Path(tmp) / f"{sym}.o"
                    blob = exported_obj.read_bytes()
                    stats = parse_amdgpu_kernel_stats(blob)
                    tmp_obj = obj_path.with_name(f".{obj_path.name}.{uuid.uuid4().hex}.tmp")
                    try:
                        tmp_obj.write_bytes(blob)
                        os.replace(tmp_obj, obj_path)
                    except BaseException:
                        tmp_obj.unlink(missing_ok=True)
                        raise
                    meta = {
                        "schema_version": CACHE_SCHEMA_VERSION,
                        "kernel_family": self.kernel_family,
                        "arch": self.arch,
                        "key": key_hash,
                        "rocm": _rocm_version_tag(),
                        "flydsl": getattr(flydsl, "__version__", "unknown"),
                        "kernels": stats,
                    }
                    tmp_meta = meta_path.with_name(f".{meta_path.name}.{uuid.uuid4().hex}.tmp")
                    try:
                        tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
                        os.replace(tmp_meta, meta_path)
                    except BaseException:
                        tmp_meta.unlink(missing_ok=True)
                        raise
            with _STATS_LOCK:
                _CACHE_STATS["disk_writes"] += 1
        except Exception as exc:  # noqa: BLE001
            logger.debug("fa4_amd disk cache save skipped for %s: %s", obj_path, exc)
        return stats

    def __call__(self, *args, stream=None, compile_only: bool = False):
        if stream is None:
            stream_obj = fx.Stream(None)
        elif isinstance(stream, int):
            stream_obj = fx.Stream(stream)
        else:
            stream_obj = stream

        full_args = (*args, stream_obj)

        # COMPILE_ONLY mode: compile without launching (used for gfx1200 cross-compile checks).
        if _fly_env.compile.compile_only or compile_only:
            abi_sig = _tensor_abi_sig(args)
            use_disk = self._disk_cacheable and is_disk_cache_enabled() and sys.platform.startswith("linux")
            with _COMPILE_LOCK:
                launcher, jit_fn = self._ensure_built()
                if jit_fn is not None:
                    try:
                        cf = flyc.compile(jit_fn, *full_args, compile_only=True)
                    except Exception:
                        _cleanup_mlir_context()
                        raise
                    if cf is not None:
                        if use_disk:
                            key_hash = compute_cache_key(
                                kernel_family=self.kernel_family,
                                arch=self.arch,
                                source_files=self.source_files,
                                spec_key=self.spec_key,
                                abi_sig=abi_sig,
                            )
                            obj_path, meta_path, lock_path = self._artifact_paths(key_hash)
                            stats = self._save_to_disk(
                                cf,
                                key_hash=key_hash,
                                obj_path=obj_path,
                                meta_path=meta_path,
                                lock_path=lock_path,
                            )
                        else:
                            stats = inspect_compiled_function_stats(cf)
                        _record_stats(self.kernel_family, stats)
                    return cf
                launcher(*args, stream=stream_obj)
                return None

        abi_sig = _tensor_abi_sig(args)
        cf = self._mem_cf.get(abi_sig)
        if cf is not None:
            with _STATS_LOCK:
                _CACHE_STATS["mem_hits"] += 1
            mem_st = self._mem_stats.get(abi_sig)
            if mem_st:
                _record_stats(self.kernel_family, mem_st)
            cf(*full_args)
            return cf

        with self._lock:
            cf = self._mem_cf.get(abi_sig)
            if cf is not None:
                with _STATS_LOCK:
                    _CACHE_STATS["mem_hits"] += 1
                mem_st = self._mem_stats.get(abi_sig)
                if mem_st:
                    _record_stats(self.kernel_family, mem_st)
                cf(*full_args)
                return cf

            use_disk = self._disk_cacheable and is_disk_cache_enabled() and sys.platform.startswith("linux")
            key_hash = ""
            obj_path = meta_path = lock_path = None
            overwrite_corrupt = False
            if use_disk:
                key_hash = compute_cache_key(
                    kernel_family=self.kernel_family,
                    arch=self.arch,
                    source_files=self.source_files,
                    spec_key=self.spec_key,
                    abi_sig=abi_sig,
                )
                obj_path, meta_path, lock_path = self._artifact_paths(key_hash)
                had_file = obj_path.is_file()
                loaded = self._try_load_from_disk(obj_path, meta_path, lock_path)
                if loaded is not None:
                    self._mem_cf[abi_sig] = loaded
                    with _STATS_LOCK:
                        _CACHE_STATS["disk_hits"] += 1
                        loaded_st = list(_LAST_KERNEL_STATS.get(self.kernel_family, ()))
                    if loaded_st:
                        self._mem_stats[abi_sig] = loaded_st
                    loaded(*full_args)
                    return loaded
                overwrite_corrupt = had_file

            # Disk miss (or disk cache disabled): build & JIT compile via FlyDSL.
            with _STATS_LOCK:
                _CACHE_STATS["misses"] += 1
            with _COMPILE_LOCK:
                launcher, jit_fn = self._ensure_built()
                if jit_fn is None:
                    with _STATS_LOCK:
                        _CACHE_STATS["fallbacks"] += 1
                    launcher(*args, stream=stream_obj)
                    return None
                try:
                    # flyc.compile compiles AND executes once on live device args.
                    cf = flyc.compile(jit_fn, *full_args)
                except Exception:
                    _cleanup_mlir_context()
                    raise

            self._mem_cf[abi_sig] = cf
            if cf is not None:
                if use_disk and obj_path is not None and meta_path is not None and lock_path is not None:
                    stats = self._save_to_disk(
                        cf,
                        key_hash=key_hash,
                        obj_path=obj_path,
                        meta_path=meta_path,
                        lock_path=lock_path,
                        overwrite=overwrite_corrupt,
                    )
                else:
                    stats = inspect_compiled_function_stats(cf)
                if stats:
                    self._mem_stats[abi_sig] = stats
                _record_stats(self.kernel_family, stats)
            return cf


def _cleanup_mlir_context() -> None:
    try:
        while ir.Context.current is not None:
            ir.Context.current.__exit__(None, None, None)
    except Exception:  # noqa: BLE001
        pass


def get_persistent_launcher(
    *,
    kernel_family: str,
    device_index: int,
    source_files: Sequence[str | Path],
    spec_key: Tuple[Any, ...],
    builder_fn: Callable[[], Callable[..., Any]],
    disk_cacheable: bool = True,
) -> PersistentKernelLauncher:
    """Return (or create) a memoized :class:`PersistentKernelLauncher` for a specialization."""
    arch = get_device_arch(device_index)
    src_tuple = tuple(sorted({str(Path(x).resolve()) for x in (*source_files, _COMMON_FILE)}))
    reg_key = (kernel_family, device_index, arch, spec_key)
    launcher = _LAUNCHER_REGISTRY.get(reg_key)
    if launcher is not None:
        return launcher
    with _LAUNCHER_REGISTRY_LOCK:
        launcher = _LAUNCHER_REGISTRY.get(reg_key)
        if launcher is None:
            launcher = PersistentKernelLauncher(
                kernel_family=kernel_family,
                arch=arch,
                source_files=src_tuple,
                spec_key=spec_key,
                builder_fn=builder_fn,
                disk_cacheable=disk_cacheable,
            )
            _LAUNCHER_REGISTRY[reg_key] = launcher
        return launcher


def clear_memory_cache() -> None:
    """Drop in-process cached launchers (next call will reload from disk or recompile)."""
    with _LAUNCHER_REGISTRY_LOCK:
        _LAUNCHER_REGISTRY.clear()
        hooks = list(_LRU_CLEAR_HOOKS)
    for hook in hooks:
        hook()


def clear_disk_cache(arch: Optional[str] = None) -> int:
    """Remove cached ``.o``/``.meta.json``/``.lock`` files on disk; return count of ``.o`` removed."""
    root = get_cache_dir()
    if not root.exists():
        return 0
    targets = [root / normalize_arch(arch)] if arch is not None else [p for p in root.iterdir() if p.is_dir()]
    removed = 0
    for d in targets:
        if not d.is_dir():
            continue
        for f in d.iterdir():
            if f.suffix == ".o":
                removed += 1
            if f.suffix in (".o", ".json", ".lock", ".tmp"):
                try:
                    f.unlink()
                except OSError:
                    pass
    return removed


def cache_stats() -> Dict[str, Any]:
    """Return in-process hit/miss counters plus on-disk cache size statistics."""
    root = get_cache_dir()
    disk_entries = 0
    disk_bytes = 0
    if root.exists():
        for obj in root.rglob("*.o"):
            disk_entries += 1
            try:
                disk_bytes += obj.stat().st_size
            except OSError:
                pass
    with _STATS_LOCK:
        snap = dict(_CACHE_STATS)
    snap["in_memory_launchers"] = len(_LAUNCHER_REGISTRY)
    snap["disk_entries"] = disk_entries
    snap["disk_bytes"] = disk_bytes
    snap["cache_dir"] = str(root)
    snap["enabled"] = is_disk_cache_enabled()
    return snap


def reset_cache_stats() -> None:
    """Reset in-process hit/miss counters (useful for tests/benchmarks)."""
    with _STATS_LOCK:
        for k in _CACHE_STATS:
            _CACHE_STATS[k] = 0


# ---------------------------------------------------------------------------
# AOT Precompilation CLI (`fa4-amd-precompile`)
# ---------------------------------------------------------------------------

DEFAULT_PRECOMPILE_PROFILES: Dict[str, List[Dict[str, Any]]] = {
    "llm": [
        {"dtype": "bf16", "head_dim": 128, "group_size": 1, "causal": True, "seqlen_q": 2048, "seqlen_kv": 2048},
        {"dtype": "bf16", "head_dim": 128, "group_size": 4, "causal": True, "seqlen_q": 2048, "seqlen_kv": 2048},
        {"dtype": "bf16", "head_dim": 128, "group_size": 4, "causal": True, "seqlen_q": 1, "seqlen_kv": 8192, "num_splits": 0},
        {"dtype": "fp16", "head_dim": 128, "group_size": 1, "causal": True, "seqlen_q": 2048, "seqlen_kv": 2048},
        {"dtype": "fp8", "head_dim": 128, "group_size": 4, "causal": True, "seqlen_q": 2048, "seqlen_kv": 2048},
    ],
    "dit": [
        {"dtype": "bf16", "head_dim": 128, "group_size": 1, "causal": False, "seqlen_q": 2048, "seqlen_kv": 2048},
        {"dtype": "bf16", "head_dim": 64, "group_size": 1, "causal": False, "seqlen_q": 2048, "seqlen_kv": 2048},
        {"dtype": "fp8", "head_dim": 128, "group_size": 1, "causal": False, "seqlen_q": 2048, "seqlen_kv": 2048},
        {"dtype": "fp8", "head_dim": 64, "group_size": 1, "causal": False, "seqlen_q": 2048, "seqlen_kv": 2048},
    ],
    "training": [
        {"dtype": "bf16", "head_dim": 128, "group_size": 4, "causal": True, "seqlen_q": 1024, "seqlen_kv": 1024, "backward": True},
        {"dtype": "bf16", "head_dim": 128, "group_size": 1, "causal": True, "seqlen_q": 1024, "seqlen_kv": 1024, "backward": True},
        {"dtype": "bf16", "head_dim": 64, "group_size": 1, "causal": False, "seqlen_q": 1024, "seqlen_kv": 1024, "backward": True},
    ],
}


def _spec_label(spec: Dict[str, Any]) -> str:
    """Short human-readable tag for one precompile spec (used in progress and skip lines)."""
    tag = "fwd+bwd" if bool(spec.get("backward", False)) else "fwd"
    return (
        f"{tag:<7} {spec.get('dtype', 'bf16'):<4} D={int(spec.get('head_dim', 128))} "
        f"g={int(spec.get('group_size', 1))} causal={int(bool(spec.get('causal', False)))} "
        f"Sq={int(spec.get('seqlen_q', 1024))} Skv={int(spec.get('seqlen_kv', spec.get('seqlen_q', 1024)))} "
        f"splits={int(spec.get('num_splits', 1))}"
    )


def filter_precompile_specs(
    specs: Iterable[Dict[str, Any]], arch: str
) -> Tuple[List[Dict[str, Any]], List[Tuple[Dict[str, Any], str]]]:
    """Split precompile specs into ``(kept, skipped)`` for the target ``arch``. Pure: no device needed.

    On RDNA 3 / 3.5 (``gfx1150``, ``gfx1151``, ``gfx110x``) there is no FP8 WMMA and the backward pass is not
    verified, so ``dtype == 'fp8'`` and ``backward=True`` specs are skipped with a reason. Every other arch
    (RDNA 4) keeps all specs unchanged.
    """
    rdna35 = is_rdna35_arch(arch)
    kept: List[Dict[str, Any]] = []
    skipped: List[Tuple[Dict[str, Any], str]] = []
    for spec in specs:
        if rdna35 and spec.get("dtype", "bf16") == "fp8":
            skipped.append((spec, f"fp8 has no WMMA path on {normalize_arch(arch)} (RDNA 3/3.5)"))
        elif rdna35 and bool(spec.get("backward", False)):
            skipped.append((spec, f"backward pass is not verified on {normalize_arch(arch)} (RDNA 3/3.5)"))
        else:
            kept.append(spec)
    return kept, skipped


def _precompile_target_arch(device: str) -> str:
    """Arch that the precompiled kernels are built for: FLYDSL_GPU_ARCH under COMPILE_ONLY, else the device arch.

    The compile-only override is resolved before torch is touched, so a GPU-less host (COMPILE_ONLY=1 with
    FLYDSL_GPU_ARCH set) can run the spec filter and return normally.
    """
    if _fly_env.compile.compile_only:
        override = os.environ.get("FLYDSL_GPU_ARCH", "").strip()
        if override:
            return normalize_arch(override)
    import torch

    dev = torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return get_device_arch(idx)


def precompile_shapes(
    shapes: Iterable[Dict[str, Any]],
    *,
    device: str = "cuda",
    verbose: bool = True,
) -> Dict[str, Any]:
    """AOT-compile and cache a list of attention shapes into ``get_cache_dir()``.

    Specs the target arch cannot build (see ``filter_precompile_specs``) are skipped with one printed line
    each and counted in ``skipped_shapes``; the call still returns normally.
    """
    import torch

    from .interface import flash_attn_bwd, flash_attn_func
    from .types import TensorwiseScales

    compiled = 0
    t_start = time.perf_counter()
    kept, skipped = filter_precompile_specs(list(shapes), _precompile_target_arch(device))
    for spec, reason in skipped:
        print(f"[fa4-amd-precompile] skip {_spec_label(spec)}: {reason}")
    for spec in kept:
        dtype_name = spec.get("dtype", "bf16")
        d = int(spec.get("head_dim", 128))
        d_v = int(spec.get("head_dim_v", d))
        g = int(spec.get("group_size", 1))
        causal = bool(spec.get("causal", False))
        sq = int(spec.get("seqlen_q", 1024))
        skv = int(spec.get("seqlen_kv", sq))
        num_splits = int(spec.get("num_splits", 1))
        do_bwd = bool(spec.get("backward", False))
        hkv = max(1, 8 // g) if g <= 8 else 1
        hq = hkv * g

        t0 = time.perf_counter()
        if dtype_name == "fp8":
            q = torch.zeros(1, sq, hq, d, device=device, dtype=torch.float8_e4m3fn)
            k = torch.zeros(1, skv, hkv, d, device=device, dtype=torch.float8_e4m3fn)
            v = torch.zeros(1, skv, hkv, d_v, device=device, dtype=torch.float8_e4m3fn)
            sc = TensorwiseScales(
                torch.ones(1, hkv, device=device, dtype=torch.float32),
                torch.ones(1, hkv, device=device, dtype=torch.float32),
                torch.ones(1, hkv, device=device, dtype=torch.float32),
            )
            flash_attn_func(q, k, v, scales=sc, causal=causal, num_splits=num_splits)
        else:
            dt = torch.bfloat16 if dtype_name == "bf16" else torch.float16
            q = torch.zeros(1, sq, hq, d, device=device, dtype=dt)
            k = torch.zeros(1, skv, hkv, d, device=device, dtype=dt)
            v = torch.zeros(1, skv, hkv, d_v, device=device, dtype=dt)
            out, lse = flash_attn_func(
                q, k, v, causal=causal, num_splits=num_splits, return_lse=do_bwd
            )
            if do_bwd and lse is not None:
                dout = torch.zeros_like(out)
                flash_attn_bwd(q, k, v, out, dout, lse, causal=causal, deterministic=True)
        compiled += 1
        if verbose:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            tag = "fwd+bwd" if do_bwd else "fwd"
            print(
                f"[fa4-amd-precompile] {tag:<7} {dtype_name:<4} D={d} g={g} "
                f"causal={int(causal)} Sq={sq} Skv={skv} splits={num_splits} ({dt_ms:.0f} ms)"
            )
    if torch.cuda.is_available() and not _fly_env.compile.compile_only:
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t_start
    return {
        "compiled_shapes": compiled,
        "skipped_shapes": len(skipped),
        "elapsed_s": elapsed_s,
        **cache_stats(),
    }


def precompile_cli(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for ``fa4-amd-precompile``."""
    parser = argparse.ArgumentParser(
        prog="fa4-amd-precompile",
        description="Precompile common FlashAttention-4 RDNA 4 kernels into the persistent disk cache.",
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=["llm", "dit"],
        choices=sorted(DEFAULT_PRECOMPILE_PROFILES.keys()),
        help="Workload profiles to precompile (default: llm dit).",
    )
    parser.add_argument(
        "--cache-dir",
        default="",
        help="Override persistent cache directory (sets FA4_AMD_CACHE_DIR).",
    )
    parser.add_argument(
        "--arch",
        default="",
        help="Optional target arch for cross-compile check (e.g. gfx1200; enables COMPILE_ONLY=1).",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing cache directory before precompiling.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-shape progress lines.")
    args = parser.parse_args(argv)

    prev_env = {k: os.environ.get(k) for k in ("FA4_AMD_CACHE_DIR", "FLYDSL_GPU_ARCH", "COMPILE_ONLY")}
    try:
        if args.cache_dir:
            os.environ["FA4_AMD_CACHE_DIR"] = args.cache_dir
        if args.arch:
            norm = normalize_arch(args.arch)
            if not is_supported_fa4_arch(norm):
                parser.error(f"--arch must be a supported RDNA 3/3.5/4 target, got {args.arch!r}")
            os.environ["FLYDSL_GPU_ARCH"] = norm
            os.environ["COMPILE_ONLY"] = "1"
        if args.clear:
            clear_memory_cache()
            removed = clear_disk_cache(args.arch or None)
            if not args.quiet:
                print(f"[fa4-amd-precompile] Cleared {removed} cached kernel objects")

        shapes: List[Dict[str, Any]] = []
        for p in args.profiles:
            shapes.extend(DEFAULT_PRECOMPILE_PROFILES[p])

        summary = precompile_shapes(shapes, verbose=not args.quiet)
        if summary["skipped_shapes"] and not args.quiet:
            print(f"[fa4-amd-precompile] skipped {summary['skipped_shapes']} shape(s) unsupported on this arch")
        if not args.quiet:
            print(
                f"[fa4-amd-precompile] Done: {summary['compiled_shapes']} shapes in "
                f"{summary['elapsed_s']:.2f}s | cache={summary['cache_dir']} "
                f"({summary['disk_entries']} objects, {summary['disk_bytes'] / (1024 * 1024):.2f} MiB)"
            )
        return 0
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


__all__ = [
    "CACHE_SCHEMA_VERSION",
    "DEFAULT_PRECOMPILE_PROFILES",
    "PersistentKernelLauncher",
    "cache_stats",
    "clear_disk_cache",
    "clear_memory_cache",
    "compute_cache_key",
    "get_cache_dir",
    "get_last_kernel_stats",
    "get_persistent_launcher",
    "inspect_compiled_function_stats",
    "is_disk_cache_enabled",
    "parse_amdgpu_kernel_stats",
    "precompile_cli",
    "filter_precompile_specs",
    "precompile_shapes",
    "reset_cache_stats",
    "reset_last_kernel_stats",
    "source_files_sha256",
]
