# SPDX-License-Identifier: MIT
"""Offline & on-demand autotuner for AMD RDNA 4 Flash Attention 4 kernels.

Evaluates LDS-valid candidate :class:`FwdConfig` / :class:`BwdConfig` tuples on
the local RDNA 4 GPU with interleaved L3-flushed event timing, enforcing BOTH:
  1. Numerical correctness against FP32 SDPA reference (exact FA4 tolerance for
     BF16/FP16; cosine similarity >= 0.999 for FP8 E4M3FN).
  2. Zero VGPR/SGPR spills (verified directly from AMDGPU HSACO metadata).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .cache_utils import get_last_kernel_stats, reset_last_kernel_stats
from .config import (
    BwdConfig,
    FwdConfig,
    TUNING_SCHEMA_VERSION,
    _bwd_table_key,
    _fwd_table_key,
    _pad_hdim,
    config_to_dict,
    get_device_profile,
    normalize_dtype_key,
    seqlen_bucket,
)
from .interface import flash_attn_bwd, flash_attn_func
from .kernels._common import RDNA4_LDS_CAPACITY_BYTES, is_rdna4_arch, normalize_arch
from .kernels.fwd_fa4_fp8_gfx1201 import get_fa4_fp8_fwd_lds_bytes
from .kernels.fwd_fa4_gfx1201 import get_fa4_fwd_lds_bytes
from .types import TensorwiseScales

_L3_FLUSH_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class AutotuneCandidateResult:
    """Telemetry for a single evaluated autotuner candidate."""

    config: FwdConfig | BwdConfig
    valid: bool
    reason: str
    median_ms: float = float("inf")
    min_ms: float = float("inf")
    tflops: float = 0.0
    max_err: Optional[float] = None
    cos_sim: Optional[float] = None
    vgpr_count: int = 0
    vgpr_spill_count: int = 0
    scratch_bytes: int = 0
    lds_bytes: int = 0


def candidate_fwd_configs(
    *,
    dtype: Any,
    head_dim_qk: int,
    head_dim_v: Optional[int] = None,
    causal: bool = False,
    seqlen_q: int = 1024,
    has_gqa: bool = False,
    include_ex2_emu: bool = False,
) -> List[FwdConfig]:
    """Generate LDS-safe candidate :class:`FwdConfig` values for a forward shape."""
    dtype_key = normalize_dtype_key(dtype)
    d_v = head_dim_qk if head_dim_v is None else head_dim_v
    d_qk_pad = _pad_hdim(head_dim_qk)
    d_v_pad = _pad_hdim(d_v)
    is_fp8 = dtype_key == "fp8"

    if d_qk_pad + d_v_pad > 320:
        bms = (64,)
        bns = (32,)
        wpes = (1, 2)
        q_lds_opts = (True,)
    elif d_qk_pad > 128 or d_v_pad > 128:
        bms = (64, 128)
        bns = (32,)
        wpes = (1, 2)
        q_lds_opts = (False,)
    elif is_fp8:
        bms = (128, 256) if seqlen_q >= 256 else (64, 128)
        bns = (64, 128) if (d_qk_pad <= 64 and d_v_pad <= 64) else (32, 64)
        wpes = (1, 2)
        q_lds_opts = (False,)
    else:
        bms = (128, 256) if seqlen_q >= 256 else (64, 128)
        bns = (32, 64) if (d_qk_pad <= 64 and d_v_pad <= 64) else (32, 64)
        wpes = (1, 2)
        q_lds_opts = (False,)

    ex2_opts = (0, 2, 4) if (include_ex2_emu and not is_fp8) else (0,)
    rescale_opts = (0.0,) if is_fp8 else (8.0,)
    pack_opts = (False, True) if (has_gqa and seqlen_q <= 1024) else (None,)

    candidates: List[FwdConfig] = []
    for bm in bms:
        for bn in bns:
            for q_lds in q_lds_opts:
                lds_bytes = (
                    get_fa4_fp8_fwd_lds_bytes(head_dim_qk, bn, d_v, block_m=bm, q_in_lds=q_lds)
                    if is_fp8
                    else get_fa4_fwd_lds_bytes(head_dim_qk, bn, d_v, block_m=bm, q_in_lds=q_lds)
                )
                if lds_bytes > RDNA4_LDS_CAPACITY_BYTES:
                    continue
                # Skip BM=256 + BN=64 on BF16/FP16 D=128 if LDS/reg pressure is known heavy
                if not is_fp8 and d_qk_pad > 64 and bm == 256 and bn > 32:
                    continue
                for wpe in wpes:
                    for rt in rescale_opts:
                        for ex2 in ex2_opts:
                            for pg in pack_opts:
                                candidates.append(
                                    FwdConfig(
                                        block_m=bm,
                                        block_n=bn,
                                        waves_per_eu=wpe,
                                        rescale_threshold=rt,
                                        ex2_emu_freq=ex2,
                                        prefetch_k=not q_lds,
                                        q_in_lds=q_lds,
                                        pack_gqa=pg,
                                    )
                                )
    del causal
    return candidates


def candidate_bwd_configs(
    *,
    head_dim_qk: int,
    head_dim_v: Optional[int] = None,
    deterministic: bool = False,
) -> List[BwdConfig]:
    """Generate valid candidate :class:`BwdConfig` values for a backward shape."""
    d_v = head_dim_qk if head_dim_v is None else head_dim_v
    d_qk_pad = _pad_hdim(head_dim_qk)
    d_v_pad = _pad_hdim(d_v)
    modes: Tuple[str, ...] = (
        ("two_role",) if (deterministic or d_qk_pad > 128 or d_v_pad > 128) else ("two_role", "fused")
    )
    out: List[BwdConfig] = []
    for m in modes:
        if m == "two_role":
            wpes: Tuple[Optional[int], ...] = (
                (None, 1, 2) if (d_qk_pad <= 128 and d_v_pad <= 128) else (None, 1)
            )
        else:
            wpes = (1, 2)
        for w in wpes:
            out.append(BwdConfig(mode=m, waves_per_eu=w))
    return out


def _quant_fp8(x: torch.Tensor, hkv: int) -> Tuple[torch.Tensor, torch.Tensor]:
    b, s, h, d = x.shape
    g = h // hkv
    xg = x.float().view(b, s, hkv, g, d)
    amax = xg.abs().amax(dim=(1, 3, 4)).clamp(min=1e-6)
    sc = (amax / 448.0).float()
    x8 = (xg / sc[:, None, :, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(b, s, h, d)
    return x8, sc


def _sdpa_fp32_fwd_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    scales: Optional[TensorwiseScales] = None,
) -> torch.Tensor:
    qf = q.float()
    kf = k.float()
    vf = v.float()
    if scales is not None:
        g = q.shape[2] // k.shape[2]
        if scales.q is not None:
            qf = qf * scales.q.repeat_interleave(g, dim=1)[:, None, :, None]
        if scales.k is not None:
            kf = kf * scales.k[:, None, :, None]
        if scales.v is not None:
            vf = vf * scales.v[:, None, :, None]
    qb = qf.transpose(1, 2)
    kb = kf.transpose(1, 2)
    vb = vf.transpose(1, 2)
    enable_gqa = qb.shape[1] != kb.shape[1]
    with sdpa_kernel([SDPBackend.MATH]):
        out = F.scaled_dot_product_attention(qb, kb, vb, is_causal=causal, enable_gqa=enable_gqa)
    return out.transpose(1, 2).contiguous()


def _check_zero_spills(families: Sequence[str]) -> Tuple[bool, int, int, int, int, str]:
    """Return ``(zero_spill, max_vgpr, total_vgpr_spills, max_scratch, max_lds, fail_reason)``."""
    max_vgpr = 0
    total_spills = 0
    max_scratch = 0
    max_lds = 0
    found_any = False
    for fam in families:
        stats_list = get_last_kernel_stats(fam)
        if not isinstance(stats_list, list):
            continue
        for st in stats_list:
            found_any = True
            max_vgpr = max(max_vgpr, int(st.get("vgpr_count", 0)))
            total_spills += int(st.get("vgpr_spill_count", 0))
            max_scratch = max(max_scratch, int(st.get("scratch_bytes", 0)))
            max_lds = max(max_lds, int(st.get("lds_bytes", 0)))
    if not found_any:
        return False, max_vgpr, total_spills, max_scratch, max_lds, "missing_kernel_stats"
    zero_spill = total_spills == 0 and max_scratch == 0
    reason = "ok" if zero_spill else f"vgpr_spill(spills={total_spills}, scratch={max_scratch}B)"
    return zero_spill, max_vgpr, total_spills, max_scratch, max_lds, reason


def _time_fn(
    fn: Callable[[], Any],
    *,
    warmup: int,
    iters: int,
    flush_buf: Optional[torch.Tensor],
) -> Tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: List[float] = []
    for _ in range(iters):
        if flush_buf is not None:
            _ = flush_buf.sum()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times), min(times)


def autotune_fwd_shape(
    *,
    batch: int,
    seqlen_q: int,
    seqlen_kv: int,
    num_heads: int,
    num_heads_kv: int,
    head_dim_qk: int,
    head_dim_v: Optional[int] = None,
    dtype: Any = "bf16",
    causal: bool = False,
    candidates: Optional[Sequence[FwdConfig]] = None,
    warmup: int = 3,
    iters: int = 10,
    verify: bool = True,
    require_zero_spill: bool = True,
    flush_l3: bool = True,
    device: str = "cuda",
) -> Tuple[Optional[AutotuneCandidateResult], List[AutotuneCandidateResult]]:
    """Sweep candidate forward configs on ``device`` and return ``(best, all_results)``."""
    d_v = head_dim_qk if head_dim_v is None else head_dim_v
    dtype_key = normalize_dtype_key(dtype)
    is_fp8 = dtype_key == "fp8"
    has_gqa = num_heads != num_heads_kv

    cands = (
        list(candidates)
        if candidates is not None
        else candidate_fwd_configs(
            dtype=dtype_key,
            head_dim_qk=head_dim_qk,
            head_dim_v=d_v,
            causal=causal,
            seqlen_q=seqlen_q,
            has_gqa=has_gqa,
        )
    )

    torch.manual_seed(0)
    if is_fp8:
        q_bf = torch.randn(batch, seqlen_q, num_heads, head_dim_qk, device=device, dtype=torch.bfloat16)
        k_bf = torch.randn(batch, seqlen_kv, num_heads_kv, head_dim_qk, device=device, dtype=torch.bfloat16)
        v_bf = torch.randn(batch, seqlen_kv, num_heads_kv, d_v, device=device, dtype=torch.bfloat16)
        q, qs = _quant_fp8(q_bf, num_heads_kv)
        k, ks = _quant_fp8(k_bf, num_heads_kv)
        v, vs = _quant_fp8(v_bf, num_heads_kv)
        scales: Optional[TensorwiseScales] = TensorwiseScales(qs, ks, vs)
    else:
        td = torch.bfloat16 if dtype_key == "bf16" else torch.float16
        q = torch.randn(batch, seqlen_q, num_heads, head_dim_qk, device=device, dtype=td)
        k = torch.randn(batch, seqlen_kv, num_heads_kv, head_dim_qk, device=device, dtype=td)
        v = torch.randn(batch, seqlen_kv, num_heads_kv, d_v, device=device, dtype=td)
        scales = None

    ref = _sdpa_fp32_fwd_ref(q, k, v, causal=causal, scales=scales) if verify else None
    ref_dt = ref.to(q.dtype).float() if (ref is not None and not is_fp8) else None
    flush_buf = (
        torch.empty(_L3_FLUSH_BYTES // 4, dtype=torch.float32, device=device) if flush_l3 else None
    )
    flops = 2.0 * batch * num_heads * seqlen_q * seqlen_kv * (head_dim_qk + d_v)
    if causal:
        flops *= 0.5

    family = "fa4_fp8_fwd" if is_fp8 else "fa4_fwd"
    results: List[AutotuneCandidateResult] = []
    for cfg in cands:
        reset_last_kernel_stats()
        try:
            with torch.no_grad():
                out, _ = flash_attn_func(q, k, v, scales=scales, causal=causal, config=cfg)
            torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001
            results.append(AutotuneCandidateResult(config=cfg, valid=False, reason=f"runtime_error: {exc}"))
            continue

        zero_spill, vgprs, spills, scratch, lds, spill_reason = _check_zero_spills((family,))
        if require_zero_spill and not zero_spill:
            results.append(
                AutotuneCandidateResult(
                    config=cfg,
                    valid=False,
                    reason=spill_reason,
                    vgpr_count=vgprs,
                    vgpr_spill_count=spills,
                    scratch_bytes=scratch,
                    lds_bytes=lds,
                )
            )
            continue

        max_err: Optional[float] = None
        cos_sim: Optional[float] = None
        if verify and ref is not None:
            if not torch.isfinite(out).all():
                results.append(AutotuneCandidateResult(config=cfg, valid=False, reason="non_finite_output"))
                continue
            out_f = out.float()
            max_err = float((out_f - ref).abs().max().item())
            if is_fp8:
                cos_sim = float(F.cosine_similarity(out_f.flatten(), ref.flatten(), dim=0).item())
                if cos_sim < 0.999:
                    results.append(
                        AutotuneCandidateResult(
                            config=cfg,
                            valid=False,
                            reason=f"fp8_cosine_low({cos_sim:.6f} < 0.999)",
                            max_err=max_err,
                            cos_sim=cos_sim,
                            vgpr_count=vgprs,
                            vgpr_spill_count=spills,
                            scratch_bytes=scratch,
                            lds_bytes=lds,
                        )
                    )
                    continue
            else:
                ref_err = (
                    float((ref_dt.to(q.dtype).float() - ref).abs().max().item())
                    if ref_dt is not None
                    else 0.0
                )
                tol = max(2.0 * ref_err + 1e-3, 2e-2 if dtype_key == "bf16" else 5e-3)
                if max_err > tol:
                    results.append(
                        AutotuneCandidateResult(
                            config=cfg,
                            valid=False,
                            reason=f"max_err_exceeded({max_err:.5f} > {tol:.5f})",
                            max_err=max_err,
                            vgpr_count=vgprs,
                            vgpr_spill_count=spills,
                            scratch_bytes=scratch,
                            lds_bytes=lds,
                        )
                    )
                    continue

        def _run_one(c=cfg):
            with torch.no_grad():
                flash_attn_func(q, k, v, scales=scales, causal=causal, config=c)

        med_ms, min_ms = _time_fn(_run_one, warmup=warmup, iters=iters, flush_buf=flush_buf)
        tflops = flops / (med_ms * 1e-3) / 1e12 if med_ms > 0 else 0.0
        results.append(
            AutotuneCandidateResult(
                config=cfg,
                valid=True,
                reason="ok",
                median_ms=med_ms,
                min_ms=min_ms,
                tflops=tflops,
                max_err=max_err,
                cos_sim=cos_sim,
                vgpr_count=vgprs,
                vgpr_spill_count=spills,
                scratch_bytes=scratch,
                lds_bytes=lds,
            )
        )

    valid_results = [r for r in results if r.valid]
    best = min(valid_results, key=lambda r: r.median_ms) if valid_results else None
    return best, results


def autotune_bwd_shape(
    *,
    batch: int,
    seqlen_q: int,
    seqlen_kv: int,
    num_heads: int,
    num_heads_kv: int,
    head_dim_qk: int,
    head_dim_v: Optional[int] = None,
    dtype: Any = "bf16",
    causal: bool = False,
    deterministic: bool = False,
    candidates: Optional[Sequence[BwdConfig]] = None,
    warmup: int = 2,
    iters: int = 8,
    verify: bool = True,
    require_zero_spill: bool = True,
    flush_l3: bool = True,
    device: str = "cuda",
) -> Tuple[Optional[AutotuneCandidateResult], List[AutotuneCandidateResult]]:
    """Sweep candidate backward configs on ``device`` and return ``(best, all_results)``."""
    d_v = head_dim_qk if head_dim_v is None else head_dim_v
    dtype_key = normalize_dtype_key(dtype)
    if dtype_key == "fp8":
        raise ValueError("Backward autotuning only supports bf16/fp16")
    td = torch.bfloat16 if dtype_key == "bf16" else torch.float16

    cands = (
        list(candidates)
        if candidates is not None
        else candidate_bwd_configs(
            head_dim_qk=head_dim_qk,
            head_dim_v=d_v,
            deterministic=deterministic,
        )
    )

    torch.manual_seed(0)
    q = torch.randn(batch, seqlen_q, num_heads, head_dim_qk, device=device, dtype=td)
    k = torch.randn(batch, seqlen_kv, num_heads_kv, head_dim_qk, device=device, dtype=td)
    v = torch.randn(batch, seqlen_kv, num_heads_kv, d_v, device=device, dtype=td)
    dout = torch.randn(batch, seqlen_q, num_heads, d_v, device=device, dtype=td)
    with torch.no_grad():
        out, lse = flash_attn_func(q, k, v, causal=causal, return_lse=True)

    ref_dq = ref_dk = ref_dv = None
    if verify:
        qf = q.float().detach().requires_grad_(True)
        kf = k.float().detach().requires_grad_(True)
        vf = v.float().detach().requires_grad_(True)
        enable_gqa = num_heads != num_heads_kv
        with sdpa_kernel([SDPBackend.MATH]):
            of = F.scaled_dot_product_attention(
                qf.transpose(1, 2),
                kf.transpose(1, 2),
                vf.transpose(1, 2),
                is_causal=causal,
                enable_gqa=enable_gqa,
            ).transpose(1, 2)
        ref_dq, ref_dk, ref_dv = torch.autograd.grad(of, (qf, kf, vf), dout.float())

    flush_buf = (
        torch.empty(_L3_FLUSH_BYTES // 4, dtype=torch.float32, device=device) if flush_l3 else None
    )
    flops = 5.0 * batch * num_heads * seqlen_q * seqlen_kv * (head_dim_qk + d_v)
    if causal:
        flops *= 0.5

    results: List[AutotuneCandidateResult] = []
    for cfg in cands:
        reset_last_kernel_stats()
        try:
            dq, dk, dv = flash_attn_bwd(
                q, k, v, out, dout, lse, causal=causal, deterministic=deterministic, bwd_config=cfg
            )
            torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001
            results.append(AutotuneCandidateResult(config=cfg, valid=False, reason=f"runtime_error: {exc}"))
            continue

        fams = (
            "fa4_bwd_preprocess",
            "fa4_bwd_dkv",
            "fa4_bwd_dq",
            "fa4_bwd_fused",
            "fa4_bwd_postprocess",
        )
        zero_spill, vgprs, spills, scratch, lds, spill_reason = _check_zero_spills(fams)
        if require_zero_spill and not zero_spill:
            results.append(
                AutotuneCandidateResult(
                    config=cfg,
                    valid=False,
                    reason=spill_reason,
                    vgpr_count=vgprs,
                    vgpr_spill_count=spills,
                    scratch_bytes=scratch,
                    lds_bytes=lds,
                )
            )
            continue

        max_err: Optional[float] = None
        if verify and ref_dq is not None:
            if not (torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()):
                results.append(AutotuneCandidateResult(config=cfg, valid=False, reason="non_finite_grad"))
                continue
            eq = float((dq.float() - ref_dq).abs().max().item())
            ek = float((dk.float() - ref_dk).abs().max().item())
            ev = float((dv.float() - ref_dv).abs().max().item())
            max_err = max(eq, ek, ev)
            tol = 0.15 if dtype_key == "bf16" else 0.05
            if max_err > tol:
                results.append(
                    AutotuneCandidateResult(
                        config=cfg,
                        valid=False,
                        reason=f"grad_err_exceeded({max_err:.5f} > {tol:.5f})",
                        max_err=max_err,
                        vgpr_count=vgprs,
                        vgpr_spill_count=spills,
                        scratch_bytes=scratch,
                        lds_bytes=lds,
                    )
                )
                continue

        dq_b, dk_b, dv_b = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

        def _run_one(c=cfg):
            flash_attn_bwd(
                q,
                k,
                v,
                out,
                dout,
                lse,
                causal=causal,
                deterministic=deterministic,
                dq=dq_b,
                dk=dk_b,
                dv=dv_b,
                bwd_config=c,
            )

        med_ms, min_ms = _time_fn(_run_one, warmup=warmup, iters=iters, flush_buf=flush_buf)
        tflops = flops / (med_ms * 1e-3) / 1e12 if med_ms > 0 else 0.0
        results.append(
            AutotuneCandidateResult(
                config=cfg,
                valid=True,
                reason="ok",
                median_ms=med_ms,
                min_ms=min_ms,
                tflops=tflops,
                max_err=max_err,
                vgpr_count=vgprs,
                vgpr_spill_count=spills,
                scratch_bytes=scratch,
                lds_bytes=lds,
            )
        )

    valid_results = [r for r in results if r.valid]
    best = min(valid_results, key=lambda r: r.median_ms) if valid_results else None
    return best, results


def build_tuning_table_from_results(
    *,
    arch: Optional[str] = None,
    fwd_winners: Optional[Sequence[Tuple[Dict[str, Any], FwdConfig]]] = None,
    bwd_winners: Optional[Sequence[Tuple[Dict[str, Any], BwdConfig]]] = None,
    device_index: int = 0,
) -> Dict[str, Any]:
    """Assemble a versioned tuning table JSON dict from autotuned winners."""
    eff_arch = get_device_profile(device_index).arch if arch is None else normalize_arch(arch)
    if not is_rdna4_arch(eff_arch):
        raise ValueError(f"Unsupported non-RDNA 4 arch {arch!r}; expected gfx1200 or gfx1201")
    table: Dict[str, Any] = {
        "schema_version": TUNING_SCHEMA_VERSION,
        "fwd": {eff_arch: {}},
        "bwd": {eff_arch: {}},
    }
    for shape, cfg in fwd_winners or ():
        key = _fwd_table_key(
            normalize_dtype_key(shape["dtype"]),
            _pad_hdim(shape["head_dim_qk"]),
            _pad_hdim(shape.get("head_dim_v", shape["head_dim_qk"])),
            bool(shape["causal"]),
            seqlen_bucket(shape["seqlen_q"]),
            bool(shape["num_heads"] != shape["num_heads_kv"]),
        )
        table["fwd"][eff_arch][key] = config_to_dict(cfg)
    for shape, cfg in bwd_winners or ():
        key = _bwd_table_key(
            normalize_dtype_key(shape["dtype"]),
            _pad_hdim(shape["head_dim_qk"]),
            _pad_hdim(shape.get("head_dim_v", shape["head_dim_qk"])),
            bool(shape["causal"]),
            seqlen_bucket(shape["seqlen_q"]),
            bool(shape["num_heads"] != shape["num_heads_kv"]),
        )
        table["bwd"][eff_arch][key] = config_to_dict(cfg)
    return table


__all__ = [
    "AutotuneCandidateResult",
    "autotune_bwd_shape",
    "autotune_fwd_shape",
    "build_tuning_table_from_results",
    "candidate_bwd_configs",
    "candidate_fwd_configs",
]
