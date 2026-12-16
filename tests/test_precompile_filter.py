# SPDX-License-Identifier: MIT
"""Hermetic, CPU-only tests for ``filter_precompile_specs`` (the gfx1151 precompile fix).

No GPU, no torch and no flydsl device stack is needed. If the real ``fa4_amd.cache_utils`` import fails (no torch,
no flydsl, or a device is required at import), the flydsl and package modules are stubbed and only the pure
filter is exercised. The test never calls ``precompile_shapes`` (that needs a device).
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
_FLYDSL_MODULES = (
    "flydsl",
    "flydsl.compiler",
    "flydsl.compiler.protocol",
    "flydsl.expr",
    "flydsl.expr.typing",
    "flydsl._mlir",
    "flydsl._mlir.dialects",
    "flydsl._mlir.dialects.fly",
    "flydsl._mlir.dialects.llvm",
    "flydsl.utils",
)


def _load_cache_utils():
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    try:
        return importlib.import_module("fa4_amd.cache_utils")
    except Exception:
        pass
    # Real stack unavailable: drop partial imports, then stub flydsl and skip the torch-importing package __init__.
    for name in list(sys.modules):
        if name == "fa4_amd" or name.startswith("fa4_amd.") or name == "flydsl" or name.startswith("flydsl."):
            del sys.modules[name]
    pkg = types.ModuleType("fa4_amd")
    pkg.__path__ = [str(SRC / "fa4_amd")]
    sys.modules["fa4_amd"] = pkg
    for name in _FLYDSL_MODULES:
        sys.modules[name] = MagicMock(name=name)
    try:
        return importlib.import_module("fa4_amd.cache_utils")
    except Exception as exc:  # pragma: no cover - environment without even the stubbed import path
        pytest.skip(f"fa4_amd.cache_utils not importable without a device stack: {exc}")


cu = _load_cache_utils()
PROFILES = cu.DEFAULT_PRECOMPILE_PROFILES

# (arch, profile) -> (kept, skipped) counts. RDNA 3.5 drops fp8 and backward specs; RDNA 4 keeps everything.
EXPECTED = {
    ("gfx1151", "llm"): (4, 1),
    ("gfx1151", "dit"): (2, 2),
    ("gfx1151", "training"): (0, 3),
    ("gfx1200", "llm"): (5, 0),
    ("gfx1200", "dit"): (4, 0),
    ("gfx1200", "training"): (3, 0),
    ("gfx1201", "llm"): (5, 0),
    ("gfx1201", "dit"): (4, 0),
    ("gfx1201", "training"): (3, 0),
}
# The RDNA 3 / 3.5 family (is_rdna35_arch) follows the same rule as gfx1151.
for _arch in ("gfx1150", "gfx1100", "gfx1101", "gfx1102", "gfx1103"):
    EXPECTED[(_arch, "llm")] = (4, 1)
    EXPECTED[(_arch, "dit")] = (2, 2)
    EXPECTED[(_arch, "training")] = (0, 3)


@pytest.mark.parametrize("arch,profile", sorted(EXPECTED))
def test_counts_per_arch_and_profile(arch, profile):
    specs = PROFILES[profile]
    kept, skipped = cu.filter_precompile_specs(specs, arch)
    assert (len(kept), len(skipped)) == EXPECTED[(arch, profile)]
    assert len(kept) + len(skipped) == len(specs)


@pytest.mark.parametrize("arch", ["gfx1151", "gfx1150", "gfx1100", "gfx1103", "gfx1200", "gfx1201"])
def test_kept_and_skipped_partition_preserves_order(arch):
    specs = PROFILES["llm"] + PROFILES["dit"] + PROFILES["training"]
    kept, skipped = cu.filter_precompile_specs(specs, arch)
    assert len(kept) + len(skipped) == len(specs)
    assert [s for s in specs if any(s is k for k in kept)] == kept  # kept keeps input order


def test_rdna35_skips_fp8_and_backward_with_reasons():
    _, skipped = cu.filter_precompile_specs(PROFILES["llm"] + PROFILES["dit"] + PROFILES["training"], "gfx1151")
    assert skipped, "gfx1151 must skip the FP8 and backward specs"
    for spec, reason in skipped:
        is_fp8 = spec["dtype"] == "fp8"
        is_bwd = bool(spec.get("backward", False))
        assert is_fp8 or is_bwd
        assert ("fp8" in reason) if is_fp8 else ("backward" in reason)
        assert "gfx1151" in reason


def test_rdna35_kept_specs_are_bf16_fp16_forward_only():
    for profile in PROFILES:
        kept, _ = cu.filter_precompile_specs(PROFILES[profile], "gfx1151")
        for spec in kept:
            assert spec["dtype"] in ("bf16", "fp16")
            assert not spec.get("backward", False)


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
def test_rdna4_keeps_every_spec_unchanged(arch):
    for profile, specs in PROFILES.items():
        kept, skipped = cu.filter_precompile_specs(specs, arch)
        assert skipped == []
        assert kept == list(specs)


def test_feature_suffix_and_case_are_normalized():
    kept, skipped = cu.filter_precompile_specs(PROFILES["llm"], "gfx1151:xnack-")
    assert len(kept) == 4 and len(skipped) == 1
    kept, skipped = cu.filter_precompile_specs(PROFILES["llm"], "GFX1151")
    assert len(kept) == 4 and len(skipped) == 1


def test_filter_accepts_any_iterable_and_does_not_mutate_input():
    specs = [dict(s) for s in PROFILES["dit"]]
    snapshot = [dict(s) for s in specs]
    kept, skipped = cu.filter_precompile_specs(iter(specs), "gfx1151")
    assert specs == snapshot
    assert len(kept) == 2 and len(skipped) == 2


@pytest.mark.parametrize("arch", ["gfx1150", "gfx1100", "gfx1101", "gfx1102", "gfx1103"])
def test_rdna3_family_skips_fp8_and_backward(arch):
    kept, skipped = cu.filter_precompile_specs(PROFILES["llm"] + PROFILES["training"], arch)
    assert all(s["dtype"] != "fp8" and not s.get("backward", False) for s in kept)
    assert len(skipped) == 1 + 3  # one fp8 llm spec, three backward training specs


def test_target_arch_compile_only_override_skips_torch(monkeypatch):
    """COMPILE_ONLY=1 with FLYDSL_GPU_ARCH set resolves the arch without any torch.cuda call (review finding 5)."""
    monkeypatch.setenv("COMPILE_ONLY", "1")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1151")
    if "torch" in sys.modules:
        import torch

        def _boom(*a, **k):
            raise AssertionError("torch.cuda must not be touched under the compile-only override")

        monkeypatch.setattr(torch.cuda, "current_device", _boom)
    assert cu._precompile_target_arch("cuda") == "gfx1151"
    assert cu._precompile_target_arch("cuda:0") == "gfx1151"


@pytest.mark.parametrize("override,expected", [
    ("gfx1150", "gfx1150"), ("gfx1100", "gfx1100"), ("gfx1103", "gfx1103"),
    ("GFX1151:xnack-", "gfx1151"), ("gfx1201", "gfx1201"),
])
def test_target_arch_override_is_normalized(monkeypatch, override, expected):
    monkeypatch.setenv("COMPILE_ONLY", "1")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", override)
    assert cu._precompile_target_arch("cuda") == expected


def test_all_skipped_returns_normally_without_gpu(monkeypatch):
    """A GPU-less host with COMPILE_ONLY and an RDNA 3.5 target: every training spec is skipped and the call
    returns. Needs torch and the package imports; skipped where those cannot be imported."""
    pytest.importorskip("torch")
    try:
        importlib.import_module("fa4_amd.interface")
    except Exception as exc:  # device or flydsl stack unavailable at import
        pytest.skip(f"package imports need a device stack: {exc}")
    import torch

    monkeypatch.setenv("COMPILE_ONLY", "1")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1151")

    def _no_device(*a, **k):
        raise AssertionError("no device is available; the all-skipped path must not allocate on one")

    monkeypatch.setattr(torch.cuda, "current_device", _no_device)
    summary = cu.precompile_shapes(PROFILES["training"], device="cuda", verbose=False)
    assert summary["compiled_shapes"] == 0
    assert summary["skipped_shapes"] == 3
