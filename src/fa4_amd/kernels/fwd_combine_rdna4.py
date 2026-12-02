# SPDX-License-Identifier: MIT
"""RDNA 4 (gfx1200 / gfx1201) Split-KV LSE combine kernel entrypoints."""

from .fwd_combine_gfx1201 import (
    build_fa4_combine_gfx1201_module as build_fa4_combine_rdna4_module,
    get_cached_fa4_combine_gfx1201 as get_cached_fa4_combine_rdna4,
    run_fa4_combine_gfx1201 as run_fa4_combine_rdna4,
)

__all__ = [
    "build_fa4_combine_rdna4_module",
    "get_cached_fa4_combine_rdna4",
    "run_fa4_combine_rdna4",
]
