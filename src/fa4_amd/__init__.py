"""Flash Attention 4 implementation for AMD RDNA 4 GPUs (gfx1201+)."""

from .interface import FwdConfig, flash_attn_func

__all__ = [
    "FwdConfig",
    "flash_attn_func",
]
