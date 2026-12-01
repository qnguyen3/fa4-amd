"""Forward-pass benchmark harness for RDNA 4 (gfx1201 / Radeon AI PRO R9700).

Planned comparison targets:
  1. ``fa4_gfx1201``      : ``fa4_amd.flash_attn_func`` (``fwd_fa4_gfx1201.py``)
  2. ``baseline_gfx1201`` : copied aiter FlyDSL baseline (``fwd_baseline_gfx1201.py``)
  3. ``aiter_triton``     : ``aiter.ops.triton.attention.mha_v3.flash_attn_func`` (if installed)
  4. ``torch_sdpa``       : PyTorch SDPA with ``SDPBackend.FLASH_ATTENTION`` (AOTriton on ROCm)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class BenchShape:
    label: str
    batch: int
    seqlen_q: int
    seqlen_kv: int
    num_heads: int
    num_heads_kv: int
    head_dim: int


DEFAULT_SHAPES: tuple[BenchShape, ...] = (
    BenchShape("llm-2k-d128", batch=2, seqlen_q=2048, seqlen_kv=2048, num_heads=32, num_heads_kv=32, head_dim=128),
    BenchShape("llm-4k-d128", batch=1, seqlen_q=4096, seqlen_kv=4096, num_heads=32, num_heads_kv=32, head_dim=128),
    BenchShape("llm-8k-d128", batch=1, seqlen_q=8192, seqlen_kv=8192, num_heads=16, num_heads_kv=16, head_dim=128),
    BenchShape("dit-2k-d64", batch=1, seqlen_q=2048, seqlen_kv=2048, num_heads=38, num_heads_kv=38, head_dim=64),
)


def attention_flops(shape: BenchShape, *, causal: bool) -> float:
    """Compute nominal forward attention FLOPs (2 * B * H * Sq * Skv * 2 * D)."""
    flops = 4.0 * shape.batch * shape.num_heads * shape.seqlen_q * shape.seqlen_kv * shape.head_dim
    return flops * 0.5 if causal else flops


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark FA4 forward kernels on gfx1201.")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # TODO: wire up timing loop (CUDA/HIP events), correctness check vs FP32 SDPA MATH,
    # and runners for:
    #   - fa4_amd.flash_attn_func
    #   - fa4_amd.kernels.fwd_baseline_gfx1201
    #   - aiter.ops.triton.attention.mha_v3.flash_attn_func
    #   - torch.nn.functional.scaled_dot_product_attention (SDPBackend.FLASH_ATTENTION / AOTriton)
    raise NotImplementedError(
        f"Benchmark placeholder (dtype={args.dtype}, causal={args.causal}, "
        f"warmup={args.warmup}, iters={args.iters}, shapes={len(DEFAULT_SHAPES)})."
    )


if __name__ == "__main__":
    main()
