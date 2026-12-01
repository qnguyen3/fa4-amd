"""Phase 2 benchmark suite for ``fa4_amd`` on AMD RDNA 4 (gfx1201 / Radeon AI PRO R9700).

Benchmarks all Phase 2 performance exit criteria:
  1. Native FP8 E4M3FN vs BF16 forward attention on long-sequence prefill & DiT shapes
     (target: >= 1.5x throughput over Phase 1 BF16, cosine >= 0.999 vs FP32 ref)
  2. Split-KV decode (``num_splits=0`` auto & fixed vs ``num_splits=1``) on
     ``B=1..4, S_q=1, S_kv=8192..32768`` (target: >= 2.0x speedup)
  3. Block-sparse FlexAttention vs dense on long-context document / causal masks
  4. Large & asymmetric head dimensions (``D=256``, MLA ``192/128``)
"""

from __future__ import annotations

import argparse
import json
import math
import statistics

import torch
import torch.nn.functional as F

from fa4_amd import (
    FwdConfig,
    TensorwiseScales,
    create_block_sparse_tensors,
    flash_attn_func,
)

_L3_FLUSH_BYTES = 128 * 1024 * 1024
_R9700_BF16_PEAK_TFLOPS = 64 * 1024 * 2.35e-3  # 154.0 TFLOP/s
_R9700_FP8_PEAK_TFLOPS = _R9700_BF16_PEAK_TFLOPS * 2.0  # 308.0 TFLOP/s


def _time_interleaved(fns: dict, *, warmup: int, iters: int, flush_buf: torch.Tensor | None):
    names = list(fns.keys())
    for _ in range(warmup):
        for n in names:
            fns[n]()
    torch.cuda.synchronize()
    times = {n: [] for n in names}
    for it in range(iters):
        shift = it % len(names)
        order = names[shift:] + names[:shift]
        for n in order:
            if flush_buf is not None:
                # Read-evict 128 MB to flush the 64 MB write-back L3 cleanly without
                # leaving dirty lines that charge artificial writeback to the kernel.
                _ = flush_buf.sum()
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            fns[n]()
            e.record()
            e.synchronize()
            times[n].append(s.elapsed_time(e))
    return {n: (statistics.median(ts), min(ts)) for n, ts in times.items()}


def _quant_fp8(x: torch.Tensor, hkv: int):
    b, s, h, d = x.shape
    g = h // hkv
    xg = x.float().view(b, s, hkv, g, d)
    amax = xg.abs().amax(dim=(1, 3, 4)).clamp(min=1e-6)
    sc = (amax / 448.0).float()
    x8 = (xg / sc[:, None, :, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(b, s, h, d)
    return x8, sc


def bench_fp8_vs_bf16(device, flush_buf, warmup: int, iters: int, check: bool):
    shapes = [
        ("llm-2k-d128", 2, 2048, 32, 32, 128, True),
        ("llm-4k-d128", 1, 4096, 32, 32, 128, True),
        ("llm-8k-d128", 1, 8192, 16, 16, 128, True),
        ("dit-1.5k-d128", 1, 1536, 24, 24, 128, False),
        ("dit-4k-d128", 1, 4096, 24, 24, 128, False),
        ("dit-2k-d64", 1, 2048, 38, 38, 64, False),
        ("gqa4-4k-d128", 1, 4096, 32, 8, 128, True),
    ]
    print("\n=== 1. Native FP8 E4M3FN vs BF16 (R9700 gfx1201) ===")
    hdr = (
        f"{'Shape':<15} {'Causal':<6} {'BF16 ms':>8} {'BF16 TF':>8} "
        f"{'FP8 ms':>8} {'FP8 TF':>8} {'%FP8Pk':>7} {'Speedup':>8} {'CosSim':>9} {'MinRowCos':>10}"
    )
    print(hdr)
    print("-" * len(hdr))
    out_rows = []
    for label, b, s, hq, hkv, d, causal in shapes:
        torch.manual_seed(0)
        q_bf = torch.randn(b, s, hq, d, device=device, dtype=torch.bfloat16)
        k_bf = torch.randn(b, s, hkv, d, device=device, dtype=torch.bfloat16)
        v_bf = torch.randn(b, s, hkv, d, device=device, dtype=torch.bfloat16)
        q8, qs = _quant_fp8(q_bf, hkv)
        k8, ks = _quant_fp8(k_bf, hkv)
        v8, vs = _quant_fp8(v_bf, hkv)
        sc = TensorwiseScales(qs, ks, vs)

        fns = {
            "bf16": lambda: flash_attn_func(q_bf, k_bf, v_bf, causal=causal)[0],
            "fp8": lambda: flash_attn_func(q8, k8, v8, scales=sc, causal=causal)[0],
        }
        timings = _time_interleaved(fns, warmup=warmup, iters=iters, flush_buf=flush_buf)
        bf_ms, _ = timings["bf16"]
        fp8_ms, _ = timings["fp8"]
        flops = 4.0 * b * hq * s * s * d * (0.5 if causal else 1.0)
        bf_tf = flops / (bf_ms * 1e-3) / 1e12
        fp8_tf = flops / (fp8_ms * 1e-3) / 1e12
        speedup = bf_ms / fp8_ms
        pct_pk = 100.0 * fp8_tf / _R9700_FP8_PEAK_TFLOPS

        cos_str = "-"
        min_cos_str = "-"
        cos_sim = None
        min_cos = None
        if check:
            # Verify FP8 output against FP32 SDPA reference on the quantized FP8 inputs.
            from torch.nn.attention import SDPBackend, sdpa_kernel

            o_fp8 = fns["fp8"]()
            g = hq // hkv
            qd = (q8.float() * qs.repeat_interleave(g, dim=1)[:, None, :, None]).transpose(1, 2)
            kd = (k8.float() * ks[:, None, :, None]).transpose(1, 2)
            vd = (v8.float() * vs[:, None, :, None]).transpose(1, 2)
            with sdpa_kernel([SDPBackend.MATH]):
                ref_f32 = F.scaled_dot_product_attention(
                    qd, kd, vd, is_causal=causal, enable_gqa=(g > 1)
                ).transpose(1, 2)
            o_f32 = o_fp8.float()
            cos_sim = F.cosine_similarity(
                o_f32.reshape(1, -1), ref_f32.reshape(1, -1), dim=1
            ).item()
            min_cos = F.cosine_similarity(
                o_f32.reshape(-1, d), ref_f32.reshape(-1, d), dim=1
            ).min().item()
            cos_str = f"{cos_sim:.6f}"
            min_cos_str = f"{min_cos:.6f}"
            del qd, kd, vd, ref_f32, o_f32

        print(
            f"{label:<15} {str(causal):<6} {bf_ms:8.3f} {bf_tf:8.2f} "
            f"{fp8_ms:8.3f} {fp8_tf:8.2f} {pct_pk:6.1f}% {speedup:7.2f}x {cos_str:>9} {min_cos_str:>10}"
        )
        out_rows.append(
            dict(
                label=label, causal=causal, bf16_ms=bf_ms, bf16_tflops=bf_tf,
                fp8_ms=fp8_ms, fp8_tflops=fp8_tf, speedup=speedup,
                cos_sim=cos_sim, min_cos=min_cos,
            )
        )
        del q_bf, k_bf, v_bf, q8, k8, v8
        torch.cuda.empty_cache()
    return out_rows


def bench_splitkv_decode(device, flush_buf, warmup: int, iters: int):
    shapes = [
        ("dec-b1-h8-8k", 1, 1, 8192, 32, 8, 128),
        ("dec-b1-h8-16k", 1, 1, 16384, 32, 8, 128),
        ("dec-b1-h8-32k", 1, 1, 32768, 32, 8, 128),
        ("dec-b1-h4-16k", 1, 1, 16384, 32, 4, 128),
        ("dec-b2-h4-16k", 2, 1, 16384, 32, 4, 128),
        ("dec-b4-h2-16k", 4, 1, 16384, 16, 2, 128),
        ("dec-b4-h4-16k", 4, 1, 16384, 32, 4, 128),
    ]
    print("\n=== 2. Split-KV Decode Speedup (BF16 GQA4, S_q=1) ===")
    hdr = (
        f"{'Shape':<14} {'S=1 ms':>9} {'Auto ms':>9} {'Speedup':>9} "
        f"{'Auto GB/s':>10} {'MaxDiff':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    out_rows = []
    for label, b, sq, sk, hq, hkv, d in shapes:
        torch.manual_seed(0)
        q = torch.randn(b, sq, hq, d, device=device, dtype=torch.bfloat16)
        k = torch.randn(b, sk, hkv, d, device=device, dtype=torch.bfloat16)
        v = torch.randn(b, sk, hkv, d, device=device, dtype=torch.bfloat16)

        o1 = flash_attn_func(q, k, v, causal=True, num_splits=1)[0]
        oa = flash_attn_func(q, k, v, causal=True, num_splits=0)[0]
        diff = (o1.float() - oa.float()).abs().max().item()

        fns = {
            "s1": lambda: flash_attn_func(q, k, v, causal=True, num_splits=1)[0],
            "auto": lambda: flash_attn_func(q, k, v, causal=True, num_splits=0)[0],
        }
        timings = _time_interleaved(fns, warmup=warmup, iters=iters, flush_buf=flush_buf)
        s1_ms, _ = timings["s1"]
        au_ms, _ = timings["auto"]
        sp = s1_ms / au_ms
        # Total bytes read (K + V + Q) + written (O)
        total_bytes = (2 * b * sk * hkv * d + 2 * b * sq * hq * d) * 2
        gbps = total_bytes / (au_ms * 1e-3) / 1e9
        print(f"{label:<14} {s1_ms:9.3f} {au_ms:9.3f} {sp:8.2f}x {gbps:10.1f} {diff:9.5f}")
        out_rows.append(
            dict(label=label, s1_ms=s1_ms, auto_ms=au_ms, speedup=sp, gbps=gbps, max_diff=diff)
        )
        del q, k, v
        torch.cuda.empty_cache()
    return out_rows


def bench_block_sparse_and_hdim(device, flush_buf, warmup: int, iters: int):
    print("\n=== 3. Block-Sparse Document Attention (S=4096, 8 docs of 512) & D=256 / MLA 192/128 ===")
    torch.manual_seed(0)
    b, s, hq, hkv, d = 1, 4096, 16, 4, 128
    q = torch.randn(b, s, hq, d, device=device, dtype=torch.bfloat16)
    k = torch.randn(b, s, hkv, d, device=device, dtype=torch.bfloat16)
    v = torch.randn(b, s, hkv, d, device=device, dtype=torch.bfloat16)
    doc_id = (torch.arange(s, device=device) // 512).to(torch.int32).unsqueeze(0)

    def doc_mask(bi, hi, qi, ki, seqlen_info, aux_tensors):
        return (aux_tensors[0][bi, qi] == aux_tensors[0][bi, ki]) & (qi >= ki)

    bs = create_block_sparse_tensors(
        lambda bi, hi, qi, ki: (doc_id[bi, qi] == doc_id[bi, ki]) & (qi >= ki),
        b, 1, s, s, block_size=(128, 32), device=device,
    )
    fns = {
        "dense_mask_mod": lambda: flash_attn_func(q, k, v, mask_mod=doc_mask, aux_tensors=[doc_id])[0],
        "block_sparse": lambda: flash_attn_func(
            q, k, v, mask_mod=doc_mask, aux_tensors=[doc_id], block_sparse_tensors=bs
        )[0],
    }
    t_bs = _time_interleaved(fns, warmup=warmup, iters=iters, flush_buf=flush_buf)
    d_ms, _ = t_bs["dense_mask_mod"]
    s_ms, _ = t_bs["block_sparse"]
    print(f"Doc-8x512 (S=4096): dense_mask_mod={d_ms:.3f} ms vs block_sparse={s_ms:.3f} ms ({d_ms/s_ms:.2f}x speedup)")

    # D=256 & MLA (192, 128)
    for label, dqk, dv in [("d256-2k", 256, 256), ("mla-192x128-2k", 192, 128)]:
        q2 = torch.randn(1, 2048, 16, dqk, device=device, dtype=torch.bfloat16)
        k2 = torch.randn(1, 2048, 4, dqk, device=device, dtype=torch.bfloat16)
        v2 = torch.randn(1, 2048, 4, dv, device=device, dtype=torch.bfloat16)
        t_hd = _time_interleaved(
            {"bf16": lambda: flash_attn_func(q2, k2, v2, causal=True)[0]},
            warmup=warmup, iters=iters, flush_buf=flush_buf,
        )
        ms = t_hd["bf16"][0]
        flops = 2.0 * 1 * 16 * 2048 * 2048 * (dqk + dv) * 0.5
        tf = flops / (ms * 1e-3) / 1e12
        print(f"{label:<18}: {ms:.3f} ms -> {tf:.2f} TFLOP/s (BF16 causal)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--no-flush", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    assert props.gcnArchName.lower().startswith("gfx1201"), f"need gfx1201, got {props.gcnArchName}"
    print(f"GPU: {props.name} ({props.gcnArchName}) | BF16 peak: {_R9700_BF16_PEAK_TFLOPS:.1f} TF | FP8 peak: {_R9700_FP8_PEAK_TFLOPS:.1f} TF")

    flush_buf = None if args.no_flush else torch.ones(_L3_FLUSH_BYTES // 4, dtype=torch.int32, device=device)
    fp8_res = bench_fp8_vs_bf16(device, flush_buf, args.warmup, args.iters, args.check)
    dec_res = bench_splitkv_decode(device, flush_buf, args.warmup, args.iters)
    bench_block_sparse_and_hdim(device, flush_buf, args.warmup, args.iters)

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"fp8_vs_bf16": fp8_res, "splitkv_decode": dec_res}, f, indent=2)
        print(f"\nSaved JSON to {args.json}")


if __name__ == "__main__":
    main()
