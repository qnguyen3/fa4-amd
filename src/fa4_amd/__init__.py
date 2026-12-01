"""Flash Attention 4 implementation for AMD RDNA 4 GPUs (gfx1201+)."""

from .interface import flash_attn_func

__all__ = [
    "flash_attn_func",
]
