# SPDX-License-Identifier: MIT
"""RDNA 4 (gfx1200 / gfx1201) Flash Attention 4 BF16/FP16 forward kernel entrypoints."""

from .fwd_fa4_gfx1201 import (
    build_fa4_fwd_gfx1201_module as build_fa4_fwd_rdna4_module,
    get_cached_fa4_fwd_gfx1201 as get_cached_fa4_fwd_rdna4,
    get_fa4_fwd_lds_bytes,
    pick_fa4_gfx1201_tiles as pick_fa4_rdna4_tiles,
    run_fa4_fwd_gfx1201 as run_fa4_fwd_rdna4,
)

__all__ = [
    "build_fa4_fwd_rdna4_module",
    "get_cached_fa4_fwd_rdna4",
    "get_fa4_fwd_lds_bytes",
    "pick_fa4_rdna4_tiles",
    "run_fa4_fwd_rdna4",
]
