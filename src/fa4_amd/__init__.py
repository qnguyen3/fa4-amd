# SPDX-License-Identifier: MIT
"""Flash Attention 4 implementation for AMD RDNA 4 GPUs (gfx1200 / gfx1201)."""

from . import ops as _ops  # noqa: F401
from .cache_utils import (
    cache_stats,
    clear_disk_cache,
    clear_memory_cache,
    get_cache_dir,
    filter_precompile_specs,
    precompile_shapes,
)
from .config import (
    DeviceProfile,
    get_device_profile,
    select_bwd_config,
    select_fwd_config,
)
from .interface import (
    BlockSparseTensorsTorch,
    BwdConfig,
    FlashAttnFunc,
    FlashAttnVarlenFunc,
    FwdConfig,
    SeqlenInfoQK,
    TensorwiseScales,
    create_block_sparse_tensors,
    flash_attn_bwd,
    flash_attn_combine,
    flash_attn_func,
    flash_attn_varlen_func,
)
from .kernels._common import is_rdna4_arch, is_rdna35_arch, is_supported_fa4_arch

__all__ = [
    "BlockSparseTensorsTorch",
    "BwdConfig",
    "DeviceProfile",
    "FlashAttnFunc",
    "FlashAttnVarlenFunc",
    "FwdConfig",
    "SeqlenInfoQK",
    "TensorwiseScales",
    "cache_stats",
    "clear_disk_cache",
    "clear_memory_cache",
    "create_block_sparse_tensors",
    "flash_attn_bwd",
    "flash_attn_combine",
    "flash_attn_func",
    "flash_attn_varlen_func",
    "get_cache_dir",
    "get_device_profile",
    "is_rdna35_arch",
    "is_rdna4_arch",
    "is_supported_fa4_arch",
    "filter_precompile_specs",
    "precompile_shapes",
    "select_bwd_config",
    "select_fwd_config",
]
