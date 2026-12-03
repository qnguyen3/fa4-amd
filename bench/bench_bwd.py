"""Backward-pass benchmark harness for RDNA 4 (gfx1201 / Radeon AI PRO R9700).

Compares:
  1. ``torch_sdpa``       : PyTorch SDPA ``SDPBackend.FLASH_ATTENTION`` backward (AOTriton on ROCm)
  2. ``fa4_two_role``     : ``fa4_amd.flash_attn_bwd`` Milestone 3A (deterministic two-role, 0 atomics)
  3. ``fa4_fused``        : ``fa4_amd.flash_attn_bwd`` Milestone 3B (fused 5-GEMM + atomic dQ + postprocess)
  4. ``fa4_auto``         : ``fa4_amd.flash_attn_bwd`` default dispatch (``deterministic=False``)

Nominal FlashAttention backward FLOPs = ``10 * B * H_q * Sq * Skv * D`` (halved when ``causal=True``),
matching upstream FlashAttention's 2.5x-forward (5-GEMM) accounting.
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


@dataclass(frozen=True)
class BwdBenchShape:
    label: str
    batch: int
    seqlen_q: int
    seqlen_kv: int
    num_heads: int
    num_heads_kv: int
    head_dim: int
    causal: bool


DEFAULT_SHAPES: tuple[BwdBenchShape, ...] = (
    BwdBenchShape("gqa4-2k-d128-c", batch=2, seqlen_q=2048, seqlen_kv=2048, num_heads=32, num_heads_kv=8, head_dim=128, causal=True),
    BwdBenchShape("gqa4-4k-d128-c", batch=1, seqlen_q=4096, seqlen_kv=4096, num_heads=32, num_heads_kv=8, head_dim=128, causal=True),
    BwdBenchShape("mha-2k-d128-c", batch=2, seqlen_q=2048, seqlen_kv=2048, num_heads=32, num_heads_kv=32, head_dim=128, causal=True),
    BwdBenchShape("mha-4k-d128-c", batch=1, seqlen_q=4096, seqlen_kv=4096, num_heads=32, num_heads_kv=32, head_dim=128, causal=True),
    BwdBenchShape("mha-2k-d128-nc", batch=2, seqlen_q=2048, seqlen_kv=2048, num_heads=32, num_heads_kv=32, head_dim=128, causal=False),
    BwdBenchShape("gqa4-2k-d64-c", batch=2, seqlen_q=2048, seqlen_kv=2048, num_heads=32, num_heads_kv=8, head_dim=64, causal=True),
    BwdBenchShape("mha-2k-d64-nc", batch=2, seqlen_q=2048, seqlen_kv=2048, num_heads=32, num_heads_kv=32, head_dim=64, causal=False),
)

_L3_FLUSH_BYTES = 128 * 1024 * 1024
_R9700_THEORETICAL_PEAK_TFLOPS = 64 * 1024 * 2.35e-3


def bwd_attention_flops(shape: BwdBenchShape) -> float:
    flops = (
        10.0
        * shape.batch
        * shape.num_heads
        * shape.seqlen_q
        * shape.seqlen_kv
        * shape.head_dim
    )
    return flops * 0.5 if shape.causal else flops


def _time_interleaved(
    fns: dict[str, Callable[[], None]],
    *,
    warmup: int,
    iters: int,
    flush_buf: torch.Tensor | None,
) -> dict[str, tuple[float, float]]:
    names = list(fns.keys())
    for _ in range(warmup):
        for name in names:
            fns[name]()
    torch.cuda.synchronize()

    times: dict[str, list[float]] = {name: [] for name in names}
    for it in range(iters):
        shift = it % len(names)
        order = names[shift:] + names[:shift]
        for name in order:
            if flush_buf is not None:
                # Read-evict 64 MB L3 cleanly (zero_() leaves dirty lines that
                # write back during the timed kernel).
                _ = flush_buf.sum()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fns[name]()
            e.record()
            e.synchronize()
            times[name].append(s.elapsed_time(e))

    return {n: (statistics.median(ts), min(ts)) for n, ts in times.items()}


def _build_runners(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    *,
    causal: bool,
    requested: set[str],
) -> dict[str, Callable[[], None]]:
    from fa4_amd import BwdConfig, flash_attn_bwd, flash_attn_func

    runners: dict[str, Callable[[], None]] = {}
    with torch.no_grad():
        out_fa4, lse_fa4 = flash_attn_func(q, k, v, causal=causal, return_lse=True)

    dq_buf = torch.empty_like(q)
    dk_buf = torch.empty_like(k)
    dv_buf = torch.empty_like(v)

    if "fa4_two_role" in requested:
        runners["fa4_two_role"] = lambda: flash_attn_bwd(
            q,
            k,
            v,
            out_fa4,
            dout,
            lse_fa4,
            causal=causal,
            deterministic=True,
            dq=dq_buf,
            dk=dk_buf,
            dv=dv_buf,
        )

    if "fa4_fused" in requested:
        runners["fa4_fused"] = lambda: flash_attn_bwd(
            q,
            k,
            v,
            out_fa4,
            dout,
            lse_fa4,
            causal=causal,
            deterministic=False,
            dq=dq_buf,
            dk=dk_buf,
            dv=dv_buf,
            bwd_config=BwdConfig(mode="fused"),
        )

    if "fa4_auto" in requested:
        runners["fa4_auto"] = lambda: flash_attn_bwd(
            q,
            k,
            v,
            out_fa4,
            dout,
            lse_fa4,
            causal=causal,
            deterministic=False,
            dq=dq_buf,
            dk=dk_buf,
            dv=dv_buf,
            bwd_config=BwdConfig(mode="auto"),
        )

    if "torch_sdpa" in requested:
        qb = q.transpose(1, 2).contiguous().detach().requires_grad_(True)
        kb = k.transpose(1, 2).contiguous().detach().requires_grad_(True)
        vb = v.transpose(1, 2).contiguous().detach().requires_grad_(True)
        dob = dout.transpose(1, 2).contiguous()
        enable_gqa = qb.shape[1] != kb.shape[1]
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            out_sdpa = F.scaled_dot_product_attention(
                qb, kb, vb, is_causal=causal, enable_gqa=enable_gqa
            )

        def _sdpa_bwd():
            torch.autograd.grad(
                out_sdpa, (qb, kb, vb), dob, retain_graph=True, allow_unused=False
            )

        runners["torch_sdpa"] = _sdpa_bwd

    return runners


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FA4 backward kernels on gfx1201")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument(
        "--backends",
        default="torch_sdpa,fa4_two_role,fa4_fused,fa4_auto",
        help="Comma-separated backends to benchmark",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--no-flush", action="store_true")
    parser.add_argument("--json", dest="json_out", default=None)
    args = parser.parse_args()

    arch = torch.cuda.get_device_properties(0).gcnArchName
    if not arch.lower().split(":")[0].startswith("gfx1201"):
        raise RuntimeError(f"Expected gfx1201, got {arch!r} (set HIP_VISIBLE_DEVICES=0)")

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    requested = {b.strip() for b in args.backends.split(",") if b.strip()}
    flush_buf = (
        None
        if args.no_flush
        else torch.ones(_L3_FLUSH_BYTES // 4, dtype=torch.int32, device="cuda")
    )

    print(
        f"Device: {torch.cuda.get_device_name(0)} ({arch}) | dtype={args.dtype} | "
        f"peak={_R9700_THEORETICAL_PEAK_TFLOPS:.1f} TFLOP/s"
    )
    header = (
        f"{'shape':<18} {'backend':<14} {'med_ms':>9} {'min_ms':>9} "
        f"{'TFLOP/s':>9} {'%peak':>7} {'vs_sdpa':>8}"
    )
    print(header)
    print("-" * len(header))

    records = []
    for shape in DEFAULT_SHAPES:
        torch.manual_seed(0)
        q = torch.randn(
            shape.batch, shape.seqlen_q, shape.num_heads, shape.head_dim,
            device="cuda", dtype=dtype,
        )
        k = torch.randn(
            shape.batch, shape.seqlen_kv, shape.num_heads_kv, shape.head_dim,
            device="cuda", dtype=dtype,
        )
        v = torch.randn(
            shape.batch, shape.seqlen_kv, shape.num_heads_kv, shape.head_dim,
            device="cuda", dtype=dtype,
        )
        dout = torch.randn_like(q)

        runners = _build_runners(q, k, v, dout, causal=shape.causal, requested=requested)
        results = _time_interleaved(
            runners, warmup=args.warmup, iters=args.iters, flush_buf=flush_buf
        )
        flops = bwd_attention_flops(shape)
        sdpa_ms = results["torch_sdpa"][0] if "torch_sdpa" in results else None

        for name, (med_ms, min_ms) in results.items():
            tflops = flops / (med_ms * 1e-3) / 1e12
            pct = 100.0 * tflops / _R9700_THEORETICAL_PEAK_TFLOPS
            speedup_str = f"{sdpa_ms / med_ms:7.2f}x" if sdpa_ms is not None else "     n/a"
            print(
                f"{shape.label:<18} {name:<14} {med_ms:9.3f} {min_ms:9.3f} "
                f"{tflops:9.2f} {pct:6.1f}% {speedup_str:>8}"
            )
            records.append(
                {
                    "shape": asdict(shape),
                    "backend": name,
                    "median_ms": med_ms,
                    "min_ms": min_ms,
                    "tflops": tflops,
                    "pct_peak": pct,
                }
            )
        print()

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)


if __name__ == "__main__":
    main()
