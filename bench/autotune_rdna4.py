#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline RDNA 4 autotuner CLI for ``fa4-amd``.

Sweeps candidate forward (BF16/FP16/FP8) and backward configs across standard
LLM + DiT + GQA shapes on the local RDNA 4 GPU (``gfx1201`` or ``gfx1200``),
verifies every winning config passes both numerical tolerance and zero-spill
checks, and emits a versioned JSON lookup table loadable via
``FA4_AMD_TUNING_FILE``.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Tuple

import torch

from fa4_amd.autotune import (
    autotune_bwd_shape,
    autotune_fwd_shape,
    build_tuning_table_from_results,
)
from fa4_amd.config import BwdConfig, FwdConfig, get_device_profile, save_tuning_table

FWD_SWEEP_SHAPES: Tuple[Dict[str, Any], ...] = (
    # LLM causal D=128 BF16 & FP16 (MHA + GQA)
    {"label": "llm-2k-d128-bf16", "dtype": "bf16", "batch": 2, "seqlen_q": 2048, "seqlen_kv": 2048, "num_heads": 32, "num_heads_kv": 32, "head_dim_qk": 128, "causal": True},
    {"label": "llm-4k-d128-bf16", "dtype": "bf16", "batch": 1, "seqlen_q": 4096, "seqlen_kv": 4096, "num_heads": 32, "num_heads_kv": 32, "head_dim_qk": 128, "causal": True},
    {"label": "gqa4-4k-d128-bf16", "dtype": "bf16", "batch": 1, "seqlen_q": 4096, "seqlen_kv": 4096, "num_heads": 32, "num_heads_kv": 8, "head_dim_qk": 128, "causal": True},
    {"label": "llm-4k-d128-fp16", "dtype": "fp16", "batch": 1, "seqlen_q": 4096, "seqlen_kv": 4096, "num_heads": 32, "num_heads_kv": 32, "head_dim_qk": 128, "causal": True},
    # DiT non-causal D=128 & D=64
    {"label": "dit-4k-d128-bf16", "dtype": "bf16", "batch": 1, "seqlen_q": 4096, "seqlen_kv": 4096, "num_heads": 24, "num_heads_kv": 24, "head_dim_qk": 128, "causal": False},
    {"label": "dit-2k-d64-bf16", "dtype": "bf16", "batch": 1, "seqlen_q": 2048, "seqlen_kv": 2048, "num_heads": 38, "num_heads_kv": 38, "head_dim_qk": 64, "causal": False},
    # Native FP8 E4M3FN
    {"label": "llm-4k-d128-fp8", "dtype": "fp8", "batch": 1, "seqlen_q": 4096, "seqlen_kv": 4096, "num_heads": 32, "num_heads_kv": 32, "head_dim_qk": 128, "causal": True},
    {"label": "gqa4-4k-d128-fp8", "dtype": "fp8", "batch": 1, "seqlen_q": 4096, "seqlen_kv": 4096, "num_heads": 32, "num_heads_kv": 8, "head_dim_qk": 128, "causal": True},
    {"label": "dit-4k-d128-fp8", "dtype": "fp8", "batch": 1, "seqlen_q": 4096, "seqlen_kv": 4096, "num_heads": 24, "num_heads_kv": 24, "head_dim_qk": 128, "causal": False},
    {"label": "dit-2k-d64-fp8", "dtype": "fp8", "batch": 1, "seqlen_q": 2048, "seqlen_kv": 2048, "num_heads": 38, "num_heads_kv": 38, "head_dim_qk": 64, "causal": False},
)

BWD_SWEEP_SHAPES: Tuple[Dict[str, Any], ...] = (
    {"label": "bwd-gqa4-2k-d128-c", "dtype": "bf16", "batch": 2, "seqlen_q": 2048, "seqlen_kv": 2048, "num_heads": 32, "num_heads_kv": 8, "head_dim_qk": 128, "causal": True},
    {"label": "bwd-mha-2k-d128-c", "dtype": "bf16", "batch": 2, "seqlen_q": 2048, "seqlen_kv": 2048, "num_heads": 32, "num_heads_kv": 32, "head_dim_qk": 128, "causal": True},
    {"label": "bwd-gqa4-2k-d64-c", "dtype": "bf16", "batch": 2, "seqlen_q": 2048, "seqlen_kv": 2048, "num_heads": 32, "num_heads_kv": 8, "head_dim_qk": 64, "causal": True},
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Autotune fa4-amd kernels on AMD RDNA 4 GPUs.")
    parser.add_argument("--modes", nargs="+", default=["fwd", "bwd"], choices=["fwd", "bwd"])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--no-verify", action="store_true", help="Skip FP32 reference accuracy check.")
    parser.add_argument("--no-flush", action="store_true", help="Skip 128 MB L3 flush between iters.")
    parser.add_argument("--out", default="", help="Optional output JSON path for versioned tuning table.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA/HIP device is required for autotuning.")

    profile = get_device_profile(0)
    print(
        f"Autotuning fa4-amd on {torch.cuda.get_device_name(0)} "
        f"(arch={profile.arch}, CUs={profile.cu_count}, L3={profile.l3_mb} MB)"
    )

    fwd_winners: List[Tuple[Dict[str, Any], FwdConfig]] = []
    bwd_winners: List[Tuple[Dict[str, Any], BwdConfig]] = []

    if "fwd" in args.modes:
        print("\n=== Forward Autotune Sweep ===")
        print(f"{'Shape':<20} {'Winner':<36} {'Med ms':>8} {'TFLOP/s':>8} {'VGPR':>5} {'Spill':>5} {'LDS B':>6}")
        print("-" * 96)
        for sh in FWD_SWEEP_SHAPES:
            best, all_res = autotune_fwd_shape(
                batch=sh["batch"],
                seqlen_q=sh["seqlen_q"],
                seqlen_kv=sh["seqlen_kv"],
                num_heads=sh["num_heads"],
                num_heads_kv=sh["num_heads_kv"],
                head_dim_qk=sh["head_dim_qk"],
                dtype=sh["dtype"],
                causal=sh["causal"],
                warmup=args.warmup,
                iters=args.iters,
                verify=not args.no_verify,
                flush_l3=not args.no_flush,
            )
            if best is None:
                reasons = "; ".join(f"{r.reason}" for r in all_res[:3])
                print(f"{sh['label']:<20} {'NO VALID CONFIG':<36} ({reasons})")
                continue
            cfg = best.config
            assert isinstance(cfg, FwdConfig)
            fwd_winners.append((sh, cfg))
            tag = f"BM={cfg.block_m} BN={cfg.block_n} WPE={cfg.waves_per_eu}"
            print(
                f"{sh['label']:<20} {tag:<36} {best.median_ms:>8.3f} {best.tflops:>8.2f} "
                f"{best.vgpr_count:>5d} {best.vgpr_spill_count:>5d} {best.lds_bytes:>6d}"
            )

    if "bwd" in args.modes:
        print("\n=== Backward Autotune Sweep ===")
        print(f"{'Shape':<20} {'Winner':<36} {'Med ms':>8} {'TFLOP/s':>8} {'VGPR':>5} {'Spill':>5} {'LDS B':>6}")
        print("-" * 96)
        for sh in BWD_SWEEP_SHAPES:
            best, all_res = autotune_bwd_shape(
                batch=sh["batch"],
                seqlen_q=sh["seqlen_q"],
                seqlen_kv=sh["seqlen_kv"],
                num_heads=sh["num_heads"],
                num_heads_kv=sh["num_heads_kv"],
                head_dim_qk=sh["head_dim_qk"],
                dtype=sh["dtype"],
                causal=sh["causal"],
                warmup=args.warmup,
                iters=args.iters,
                verify=not args.no_verify,
                flush_l3=not args.no_flush,
            )
            if best is None:
                reasons = "; ".join(f"{r.reason}" for r in all_res[:3])
                print(f"{sh['label']:<20} {'NO VALID CONFIG':<36} ({reasons})")
                continue
            cfg = best.config
            assert isinstance(cfg, BwdConfig)
            bwd_winners.append((sh, cfg))
            tag = f"mode={cfg.mode} WPE={cfg.waves_per_eu}"
            print(
                f"{sh['label']:<20} {tag:<36} {best.median_ms:>8.3f} {best.tflops:>8.2f} "
                f"{best.vgpr_count:>5d} {best.vgpr_spill_count:>5d} {best.lds_bytes:>6d}"
            )

    if args.out:
        table = build_tuning_table_from_results(
            arch=profile.arch,
            fwd_winners=fwd_winners,
            bwd_winners=bwd_winners,
        )
        out_path = save_tuning_table(args.out, table)
        print(f"\nSaved versioned tuning table to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
