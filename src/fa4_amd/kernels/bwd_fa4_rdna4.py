# SPDX-License-Identifier: MIT
"""RDNA 4 (gfx1200 / gfx1201) Flash Attention 4 backward kernel entrypoints."""

from .bwd_fa4_gfx1201 import (
    build_bwd_dkv_gfx1201_module as build_bwd_dkv_rdna4_module,
    build_bwd_dq_gfx1201_module as build_bwd_dq_rdna4_module,
    pick_bwd_dkv_tiles,
    pick_bwd_dq_tiles,
    run_fa4_bwd_gfx1201 as run_fa4_bwd_rdna4,
)

__all__ = [
    "build_bwd_dkv_rdna4_module",
    "build_bwd_dq_rdna4_module",
    "pick_bwd_dkv_tiles",
    "pick_bwd_dq_tiles",
    "run_fa4_bwd_rdna4",
]
