"""Flash Attention 4 forward kernel for RDNA 4 (gfx1201 / Radeon AI PRO R9700).

Placeholder module for our custom FlyDSL implementation.
Reference sources:
  - ``ref/flash-attention/flash_attn/cute/`` (FA4 algorithmic structure)
  - ``src/fa4_amd/kernels/fwd_baseline_gfx1201.py`` (aiter gfx1201 WMMA baseline)
"""

from __future__ import annotations


def get_fa4_fwd_lds_bytes(head_dim: int, block_n: int) -> int:
    """Return static LDS allocation in bytes for the FA4 gfx1201 forward kernel."""
    raise NotImplementedError("TODO: implement LDS sizing for fwd_fa4_gfx1201")


def build_fa4_fwd_gfx1201_module(
    num_heads: int,
    head_dim: int,
    causal: bool = False,
    dtype_str: str = "bf16",
    sm_scale: float | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
    waves_per_eu: int = 2,
    return_lse: bool = False,
):
    """Build and return the FlyDSL launcher for the FA4 gfx1201 forward kernel."""
    raise NotImplementedError("TODO: implement FlyDSL FA4 forward kernel for gfx1201")
