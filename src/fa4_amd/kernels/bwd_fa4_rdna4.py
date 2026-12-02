# SPDX-License-Identifier: MIT
"""RDNA 4 (gfx1200 / gfx1201) Flash Attention 4 backward kernel entrypoints."""

from .bwd_fa4_gfx1201 import (
    build_bwd_dkv_gfx1201_module as build_bwd_dkv_rdna4_module,
    build_bwd_dq_gfx1201_module as build_bwd_dq_rdna4_module,
    get_cached_bwd_dkv_gfx1201 as get_cached_bwd_dkv_rdna4,
    get_cached_bwd_dq_gfx1201 as get_cached_bwd_dq_rdna4,
    get_cached_bwd_fused_gfx1201 as get_cached_bwd_fused_rdna4,
    pick_bwd_dkv_tiles,
    pick_bwd_dq_tiles,
    pick_bwd_fused_tiles,
    run_fa4_bwd_gfx1201 as run_fa4_bwd_rdna4,
)

__all__ = [
    "build_bwd_dkv_rdna4_module",
    "build_bwd_dq_rdna4_module",
    "get_cached_bwd_dkv_rdna4",
    "get_cached_bwd_dq_rdna4",
    "get_cached_bwd_fused_rdna4",
    "pick_bwd_dkv_tiles",
    "pick_bwd_dq_tiles",
    "pick_bwd_fused_tiles",
    "run_fa4_bwd_rdna4",
]
