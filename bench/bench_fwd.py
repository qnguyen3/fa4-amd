"""Forward-pass benchmark harness for RDNA 4 (gfx1201 / Radeon AI PRO R9700).

Compares:
  1. ``baseline_gfx1201`` : vendored aiter FlyDSL baseline (``fwd_baseline_gfx1201.py``)
  2. ``torch_sdpa``       : PyTorch SDPA ``SDPBackend.FLASH_ATTENTION`` (AOTriton on ROCm)
  3. ``aiter_triton``     : ``aiter.ops.triton.attention.mha_v3.flash_attn_func`` (if installed)
  4. ``fa4_gfx1201``      : ``fa4_amd.flash_attn_func`` (once Phase 1 lands)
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
    BenchShape("dit-1.5k-d128", batch=1, seqlen_q=1536, seqlen_kv=1536, num_heads=24, num_heads_kv=24, head_dim=128),
    BenchShape("dit-4k-d128", batch=1, seqlen_q=4096, seqlen_kv=4096, num_heads=24, num_heads_kv=24, head_dim=128),
    BenchShape("dit-2k-d64", batch=1, seqlen_q=2048, seqlen_kv=2048, num_heads=38, num_heads_kv=38, head_dim=64),
)

GQA_SHAPES: tuple[BenchShape, ...] = (
    BenchShape("gqa4-2k-d128", batch=2, seqlen_q=2048, seqlen_kv=2048, num_heads=32, num_heads_kv=8, head_dim=128),
    BenchShape("gqa4-4k-d128", batch=1, seqlen_q=4096, seqlen_kv=4096, num_heads=32, num_heads_kv=8, head_dim=128),
    BenchShape("gqa4-8k-d128", batch=1, seqlen_q=8192, seqlen_kv=8192, num_heads=32, num_heads_kv=8, head_dim=128),
)

# Flush buffer larger than R9700's 64 MB L3 Infinity Cache.
_L3_FLUSH_BYTES = 128 * 1024 * 1024
# RDNA 4 gfx1201 (R9700): 64 CUs (= 32 WGPs), 2 WMMA units/CU, 512 BF16/FP16 FLOPs/cycle/WMMA
# at 2350 MHz base clock reported by rocminfo => 64 * 1024 * 2.35e9 = 154.01 TFLOP/s.
_R9700_THEORETICAL_PEAK_TFLOPS = 64 * 1024 * 2.35e-3


def attention_flops(shape: BenchShape, *, causal: bool) -> float:
    """Compute nominal forward attention FLOPs (4 * B * H * Sq * Skv * D; halved if causal)."""
    flops = (
        4.0
        * shape.batch
        * shape.num_heads
        * shape.seqlen_q
        * shape.seqlen_kv
        * shape.head_dim
    )
    return flops * 0.5 if causal else flops


def _dtype_from_str(dtype_str: str) -> torch.dtype:
    return torch.bfloat16 if dtype_str == "bf16" else torch.float16


def _sdpa_fp32_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    qb = q.transpose(1, 2).float()
    kb = k.transpose(1, 2).float()
    vb = v.transpose(1, 2).float()
    enable_gqa = qb.shape[1] != kb.shape[1]
    with sdpa_kernel([SDPBackend.MATH]):
        out = F.scaled_dot_product_attention(qb, kb, vb, is_causal=causal, enable_gqa=enable_gqa)
    return out.transpose(1, 2).contiguous()


def _time_backends_interleaved(
    fns: dict[str, Callable[[], torch.Tensor]],
    *,
    warmup: int,
    iters: int,
    flush_buf: torch.Tensor | None,
) -> dict[str, tuple[float, float]]:
    """Interleave GPU-event timing across backends to eliminate thermal clock drift bias."""
    names = list(fns.keys())
    for _ in range(warmup):
        for name in names:
            fns[name]()
    torch.cuda.synchronize()

    times_by_name: dict[str, list[float]] = {name: [] for name in names}
    for it in range(iters):
        # Rotate order each iteration so no backend consistently runs first/last.
        shift = it % len(names)
        order = names[shift:] + names[:shift]
        for name in order:
            if flush_buf is not None:
                # Read-evict 64 MB L3 cleanly (zero_() leaves dirty lines that
                # write back during the timed kernel and skew latency by ~10-15%).
                _ = flush_buf.sum()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fns[name]()
            end.record()
            end.synchronize()
            times_by_name[name].append(start.elapsed_time(end))

    return {
        name: (statistics.median(ts), min(ts))
        for name, ts in times_by_name.items()
    }


def _try_import_aiter_triton():
    try:
        from aiter.ops.triton.attention.mha_v3 import flash_attn_func as triton_fn

        return triton_fn
    except Exception:
        return None


def _build_runners(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    requested: set[str],
) -> dict[str, tuple[Callable[[], torch.Tensor], str]]:
    """Return mapping of backend_name -> (callable, output_layout)."""
    from fa4_amd.kernels.fwd_baseline_gfx1201 import run_baseline_fwd_gfx1201

    runners: dict[str, tuple[Callable[[], torch.Tensor], str]] = {}

    if "baseline_gfx1201" in requested and q.shape[2] == k.shape[2]:
        runners["baseline_gfx1201"] = (
            lambda: run_baseline_fwd_gfx1201(q, k, v, causal=causal),
            "bshd",
        )

    if "torch_sdpa" in requested:
        qb = q.transpose(1, 2).contiguous()
        kb = k.transpose(1, 2).contiguous()
        vb = v.transpose(1, 2).contiguous()
        enable_gqa = qb.shape[1] != kb.shape[1]

        def _run_sdpa() -> torch.Tensor:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                return F.scaled_dot_product_attention(
                    qb, kb, vb, is_causal=causal, enable_gqa=enable_gqa
                )

        runners["torch_sdpa"] = (_run_sdpa, "bhsd")

    if "aiter_triton" in requested:
        triton_fn = _try_import_aiter_triton()
        if triton_fn is not None:
            runners["aiter_triton"] = (
                lambda: triton_fn(q, k, v, causal=causal),
                "bshd",
            )

    if "fa4_gfx1201" in requested:
        from fa4_amd import flash_attn_func

        def _run_fa4() -> torch.Tensor:
            out, _ = flash_attn_func(q, k, v, causal=causal)
            return out

        runners["fa4_gfx1201"] = (_run_fa4, "bshd")

    return runners


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark FA4 forward kernels on gfx1201.")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--causal", action="store_true", help="Benchmark causal=True only.")
    parser.add_argument("--both-causal", action="store_true", help="Benchmark both causal=False and causal=True.")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--no-flush", action="store_true", help="Skip L3 cache flush between iterations.")
    parser.add_argument("--check", action="store_true", help="Verify max abs error vs FP32 SDPA MATH.")
    parser.add_argument("--include-gqa", action="store_true", help="Also benchmark 4x GQA LLM shapes.")
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=None,
        help=f"Subset of shape labels: {[s.label for s in DEFAULT_SHAPES + GQA_SHAPES]}",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["baseline_gfx1201", "torch_sdpa", "aiter_triton", "fa4_gfx1201"],
        help="Backends to run.",
    )
    parser.add_argument(
        "--profile-only",
        action="store_true",
        help="Run a single backend/shape cleanly for rocprofv3 tracing without flush or reference.",
    )
    parser.add_argument("--json", type=str, default=None, help="Optional path to save JSON results.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm/CUDA GPU is required to run bench_fwd.py")

    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    arch_short = props.gcnArchName.lower().split(":")[0]
    if not arch_short.startswith("gfx1201"):
        raise RuntimeError(
            f"bench_fwd.py expects gfx1201 (set HIP_VISIBLE_DEVICES=0), got {props.gcnArchName!r}"
        )
    # On RDNA 4 (gfx1201), HIP multi_processor_count reports WGPs (2 CUs per WGP).
    wgps = props.multi_processor_count
    cus = wgps * 2
    print(
        f"GPU: {props.name} | arch: {props.gcnArchName} | WGPs: {wgps} ({cus} CUs) "
        f"| peak(2.35GHz): {_R9700_THEORETICAL_PEAK_TFLOPS:.1f} TFLOP/s"
    )

    dtype = _dtype_from_str(args.dtype)
    all_shapes = DEFAULT_SHAPES + (GQA_SHAPES if args.include_gqa or args.shapes else ())
    shapes = (
        [s for s in all_shapes if s.label in set(args.shapes)]
        if args.shapes
        else list(all_shapes)
    )
    if not shapes:
        raise ValueError(f"No matching shapes for {args.shapes}")

    causal_modes = [False, True] if args.both_causal else [args.causal]
    requested = set(args.backends)

    if args.profile_only:
        shape = shapes[0]
        causal = causal_modes[0]
        torch.manual_seed(0)
        q = torch.randn(shape.batch, shape.seqlen_q, shape.num_heads, shape.head_dim, device=device, dtype=dtype)
        k = torch.randn(shape.batch, shape.seqlen_kv, shape.num_heads_kv, shape.head_dim, device=device, dtype=dtype)
        v = torch.randn(shape.batch, shape.seqlen_kv, shape.num_heads_kv, shape.head_dim, device=device, dtype=dtype)
        runners = _build_runners(q, k, v, causal=causal, requested=requested)
        name, (fn, _) = next(iter(runners.items()))
        print(f"[profile-only] backend={name} shape={shape.label} dtype={args.dtype} causal={causal} iters={args.warmup + args.iters}")
        for _ in range(args.warmup + args.iters):
            fn()
        torch.cuda.synchronize()
        return

    flush_buf = (
        None
        if args.no_flush
        else torch.ones(_L3_FLUSH_BYTES // 4, dtype=torch.int32, device=device)
    )

    header = (
        f"{'Shape':<14} {'Causal':<6} {'Backend':<18} {'Med (ms)':>9} {'Min (ms)':>9} "
        f"{'TFLOP/s':>9} {'%Peak':>7} {'vs Base':>8} {'vs SDPA':>8} {'MaxErr':>10}"
    )
    print("\n" + header)
    print("-" * len(header))

    records: list[dict] = []

    for causal in causal_modes:
        for shape in shapes:
            torch.manual_seed(0)
            q = torch.randn(shape.batch, shape.seqlen_q, shape.num_heads, shape.head_dim, device=device, dtype=dtype)
            k = torch.randn(shape.batch, shape.seqlen_kv, shape.num_heads_kv, shape.head_dim, device=device, dtype=dtype)
            v = torch.randn(shape.batch, shape.seqlen_kv, shape.num_heads_kv, shape.head_dim, device=device, dtype=dtype)

            ref_fp32 = _sdpa_fp32_ref(q, k, v, causal) if args.check else None
            runners = _build_runners(q, k, v, causal=causal, requested=requested)
            flops = attention_flops(shape, causal=causal)

            valid_fns: dict[str, Callable[[], torch.Tensor]] = {}
            max_errs: dict[str, float | None] = {}
            for name, (fn, layout) in runners.items():
                try:
                    out = fn()
                    torch.cuda.synchronize()
                except NotImplementedError:
                    continue
                except Exception as exc:
                    print(f"{shape.label:<14} {str(causal):<6} {name:<18} {'ERROR':>9}  ({exc})")
                    continue

                max_err = None
                if ref_fp32 is not None:
                    out_bshd = out.transpose(1, 2).contiguous() if layout == "bhsd" else out
                    max_err = (out_bshd.float() - ref_fp32).abs().max().item()
                valid_fns[name] = fn
                max_errs[name] = max_err

            timings = (
                _time_backends_interleaved(
                    valid_fns, warmup=args.warmup, iters=args.iters, flush_buf=flush_buf
                )
                if valid_fns
                else {}
            )

            shape_results: dict[str, dict] = {}
            for name, (med_ms, min_ms) in timings.items():
                tflops = flops / (med_ms * 1e-3) / 1e12
                pct_peak = 100.0 * tflops / _R9700_THEORETICAL_PEAK_TFLOPS
                shape_results[name] = {
                    "shape": asdict(shape),
                    "dtype": args.dtype,
                    "causal": causal,
                    "backend": name,
                    "median_ms": med_ms,
                    "min_ms": min_ms,
                    "tflops": tflops,
                    "pct_peak": pct_peak,
                    "max_err": max_errs[name],
                }

            base_ms = shape_results.get("baseline_gfx1201", {}).get("median_ms")
            sdpa_ms = shape_results.get("torch_sdpa", {}).get("median_ms")
            for name, r in shape_results.items():
                vs_base_str = (
                    f"{base_ms / r['median_ms']:.2f}x" if base_ms is not None else "n/a"
                )
                vs_sdpa_str = (
                    f"{sdpa_ms / r['median_ms']:.2f}x" if sdpa_ms is not None else "n/a"
                )
                err_str = f"{r['max_err']:.5f}" if r["max_err"] is not None else "-"
                print(
                    f"{shape.label:<14} {str(causal):<6} {name:<18} "
                    f"{r['median_ms']:9.3f} {r['min_ms']:9.3f} {r['tflops']:9.2f} "
                    f"{r['pct_peak']:6.1f}% {vs_base_str:>8} {vs_sdpa_str:>8} {err_str:>10}"
                )
                records.append(r)

            del q, k, v, ref_fp32
            torch.cuda.empty_cache()

    if args.json:
        with open(args.json, "w") as f:
            json.dump(
                {
                    "gpu": props.name,
                    "arch": props.gcnArchName,
                    "wgps": wgps,
                    "cus": cus,
                    "theoretical_peak_tflops_base": _R9700_THEORETICAL_PEAK_TFLOPS,
                    "results": records,
                },
                f,
                indent=2,
            )
        print(f"\nSaved JSON benchmark results to {args.json}")


if __name__ == "__main__":
    main()
