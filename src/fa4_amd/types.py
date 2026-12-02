# SPDX-License-Identifier: MIT
"""Shared public types and FlexAttention/block-sparsity helpers for ``fa4_amd``.

Matches ``flash_attn.cute`` public types (``TensorwiseScales``,
``BlockSparseTensorsTorch``, ``SeqlenInfoQK``) while providing FlyDSL-native
helpers for ``score_mod`` / ``mask_mod`` kernel tracing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Optional, Tuple

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class FwdConfig:
    """Optional tuning overrides for ``fa4_amd`` forward attention kernels."""

    block_m: Optional[int] = None
    block_n: Optional[int] = None
    waves_per_eu: Optional[int] = None
    rescale_threshold: Optional[float] = None
    ex2_emu_freq: Optional[int] = None
    prefetch_k: Optional[bool] = None
    q_in_lds: Optional[bool] = None
    num_splits: Optional[int] = None
    pack_gqa: Optional[bool] = None
    lds_vec_width: Optional[int] = None


@dataclass(frozen=True)
class BwdConfig:
    """Optional tuning overrides for ``fa4_amd`` backward attention kernels."""

    mode: str = "auto"  # "auto" | "two_role" | "fused"
    block_m: Optional[int] = None
    block_n: Optional[int] = None
    waves_per_eu: Optional[int] = None


class TensorwiseScales(NamedTuple):
    """FP8 dequantization scales: FP32 per ``(batch, kv_head)`` (or scalar) for Q, K, V.

    Matches ``flash_attn.cute.interface.TensorwiseScales``. Any omitted/``None``
    member defaults to ``1.0``.
    """

    q: Optional[Any] = None
    k: Optional[Any] = None
    v: Optional[Any] = None


class BlockSparseTensorsTorch(NamedTuple):
    """CSR-style block-sparse KV index lists matching ``flash_attn.cute.BlockSparseTensorsTorch``.

    Shapes (dense mode):
      - ``mask_block_cnt``: ``(B, H, num_m_blocks)`` int32
      - ``mask_block_idx``: ``(B, H, num_m_blocks, max_mask_blocks)`` int32
      - ``full_block_cnt``: optional ``(B, H, num_m_blocks)`` int32
      - ``full_block_idx``: optional ``(B, H, num_m_blocks, max_full_blocks)`` int32
      - ``block_size``: optional ``(q_block_size, kv_block_size)`` tuple.

    Leading ``B`` and ``H`` dimensions may be 1 (broadcast) or ``H`` may match
    either ``num_heads_q`` or ``num_heads_kv``.
    """

    mask_block_cnt: Any
    mask_block_idx: Any
    full_block_cnt: Optional[Any] = None
    full_block_idx: Optional[Any] = None
    cu_total_m_blocks: Optional[Any] = None
    cu_block_idx_offsets: Optional[Any] = None
    block_size: Optional[Tuple[int, int]] = None
    dq_write_order: Optional[Any] = None
    dq_write_order_full: Optional[Any] = None
    spt: Optional[bool] = None


@dataclass(frozen=True)
class SeqlenInfoQK:
    """Sequence-length and varlen offset metadata exposed to ``score_mod`` / ``mask_mod``."""

    seqlen_q: Any
    seqlen_k: Any
    offset_q: Any = 0
    offset_k: Any = 0


class AuxTensorView:
    """FlyDSL device-side strided view over an auxiliary tensor for ``score_mod``/``mask_mod``.

    Supports 1D–4D indexing ``aux[i0]``, ``aux[i0, i1]``, ``aux[i0, i1, i2]``, etc.
    inside ``@flyc.kernel`` functions, returning a typed FlyDSL scalar value.
    """

    def __init__(self, ptr, strides: tuple, elem_dtype, ndim: int):
        self._ptr = ptr
        self._strides = strides
        self._elem_dtype = elem_dtype
        self._ndim = ndim

    @property
    def ndim(self) -> int:
        return self._ndim

    @property
    def element_type(self):
        return self._elem_dtype

    def __getitem__(self, indices):
        import flydsl.expr as fx

        if not isinstance(indices, tuple):
            indices = (indices,)
        if len(indices) != self._ndim:
            raise IndexError(
                f"AuxTensorView with ndim={self._ndim} indexed with {len(indices)} indices"
            )
        off = fx.Int64(0)
        for idx, stride in zip(indices, self._strides):
            off = off + fx.Int64(idx) * fx.Int64(stride)
        return self._elem_dtype(fx.ptr_load(fx.add_offset(self._ptr, off)))


def create_block_sparse_tensors(
    mask_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    batch_size: int,
    num_heads: int,
    seqlen_q: int,
    seqlen_kv: int,
    *,
    block_size: Tuple[int, int] = (128, 32),
    device: Any = "cuda",
) -> BlockSparseTensorsTorch:
    """Build ``BlockSparseTensorsTorch`` from a vectorized PyTorch boolean ``mask_fn``.

    ``mask_fn(b, h, q_idx, kv_idx)`` takes broadcastable int64 index tensors and
    returns a boolean tensor where ``True`` means the query attends to the key.

    A ``(q_block, kv_block)`` is classified as:
      - ``full`` if every in-bounds ``(q, kv)`` pair in the block is ``True``
      - ``mask`` (partial) if at least one pair is ``True`` and at least one is ``False``
      - skipped otherwise (all ``False``).
    """
    import torch

    bm, bn = int(block_size[0]), int(block_size[1])
    if bm <= 0 or bn <= 0:
        raise ValueError(f"block_size entries must be positive, got {block_size}")
    if batch_size < 0 or num_heads < 0 or seqlen_q < 0 or seqlen_kv < 0:
        raise ValueError(
            f"batch_size, num_heads, seqlen_q, seqlen_kv must be >= 0, "
            f"got ({batch_size}, {num_heads}, {seqlen_q}, {seqlen_kv})"
        )
    num_m = (seqlen_q + bm - 1) // bm
    num_n = (seqlen_kv + bn - 1) // bn

    b_idx = torch.arange(batch_size, device=device, dtype=torch.int64)[:, None, None, None]
    h_idx = torch.arange(num_heads, device=device, dtype=torch.int64)[None, :, None, None]
    q_idx = torch.arange(seqlen_q, device=device, dtype=torch.int64)[None, None, :, None]
    k_idx = torch.arange(seqlen_kv, device=device, dtype=torch.int64)[None, None, None, :]

    dense = mask_fn(b_idx, h_idx, q_idx, k_idx).to(torch.bool)
    dense = dense.expand(batch_size, num_heads, seqlen_q, seqlen_kv)

    # Pad to block multiples; padded entries count as True for all() check and False for any() check.
    pad_q = num_m * bm - seqlen_q
    pad_k = num_n * bn - seqlen_kv
    if pad_q > 0 or pad_k > 0:
        dense_any = torch.nn.functional.pad(dense, (0, pad_k, 0, pad_q), value=False)
        dense_all = torch.nn.functional.pad(dense, (0, pad_k, 0, pad_q), value=True)
    else:
        dense_any = dense
        dense_all = dense

    # Reshape into [B, H, num_m, bm, num_n, bn]
    blk_any = dense_any.view(batch_size, num_heads, num_m, bm, num_n, bn).any(dim=(3, 5))
    blk_all = dense_all.view(batch_size, num_heads, num_m, bm, num_n, bn).all(dim=(3, 5))
    # Tail blocks that extend beyond seqlen_kv or seqlen_q still have valid tokens;
    # blk_any & blk_all is True iff every in-bounds pair is True.
    is_full = blk_any & blk_all
    is_partial = blk_any & (~is_full)

    def _pack_csr(flag: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cnt = flag.sum(dim=-1, dtype=torch.int32)  # [B, H, num_m]
        max_cnt = max(int(cnt.max().item()), 1) if cnt.numel() > 0 else 1
        idx = torch.zeros((batch_size, num_heads, num_m, max_cnt), dtype=torch.int32, device=device)
        # Pack True column positions left into [B, H, num_m, max_cnt].
        pos = torch.cumsum(flag.to(torch.int64), dim=-1) - 1
        n_arange = (
            torch.arange(num_n, dtype=torch.int32, device=device)
            .view(1, 1, 1, num_n)
            .expand(batch_size, num_heads, num_m, num_n)
        )
        b_grid, h_grid, m_grid, _ = torch.where(flag)
        if b_grid.numel() > 0:
            p_grid = pos[flag]
            idx[b_grid, h_grid, m_grid, p_grid] = n_arange[flag]
        return cnt.contiguous(), idx.contiguous()

    mask_cnt, mask_idx = _pack_csr(is_partial)
    full_cnt, full_idx = _pack_csr(is_full)
    return BlockSparseTensorsTorch(
        mask_block_cnt=mask_cnt,
        mask_block_idx=mask_idx,
        full_block_cnt=full_cnt,
        full_block_idx=full_idx,
        block_size=(bm, bn),
    )
