# SPDX-License-Identifier: MIT
"""Phase 4 tests: RDNA 4 generalization, config/autotune, persistent cache,
``torch.compile(fullgraph=True)``, HIP Graph capture/replay, memory-safety
canary guards, ``gfx1200`` cross-compile zero-spill check, and randomized soak.
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

from fa4_amd import (  # noqa: E402
    BwdConfig,
    FwdConfig,
    TensorwiseScales,
    cache_stats,
    clear_disk_cache,
    flash_attn_bwd,
    flash_attn_func,
    flash_attn_varlen_func,
    get_device_profile,
    is_rdna4_arch,
    select_bwd_config,
    select_fwd_config,
)
from fa4_amd.autotune import autotune_fwd_shape  # noqa: E402
from fa4_amd.cache_utils import parse_amdgpu_kernel_stats, precompile_cli  # noqa: E402
from fa4_amd.config import (  # noqa: E402
    DEFAULT_RDNA4_TUNING_TABLE,
    default_profile_for_arch,
    load_tuning_table,
    save_tuning_table,
)
from fa4_amd.kernels._common import choose_auto_num_splits  # noqa: E402


def _require_rdna4() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("ROCm/CUDA GPU required")
    arch = torch.cuda.get_device_properties(0).gcnArchName.lower().split(":")[0]
    if not is_rdna4_arch(arch):
        pytest.skip(f"RDNA 4 GPU (gfx1200/gfx1201) required, got {arch!r}")
    return torch.device("cuda", 0)


# ==============================================================================
# 1. RDNA 4 Arch Guards & Multi-SKU Config Heuristics (Pure Unit Tests)
# ==============================================================================


@pytest.mark.phase4
def test_phase4_rdna4_arch_guard():
    assert is_rdna4_arch("gfx1200")
    assert is_rdna4_arch("gfx1201")
    assert is_rdna4_arch("gfx1201:xnack-")
    assert is_rdna4_arch("GFX1200:sramecc-")
    assert not is_rdna4_arch("gfx1103")
    assert not is_rdna4_arch("gfx1100")
    assert not is_rdna4_arch("gfx942")
    assert not is_rdna4_arch("gfx950")

    p1201 = default_profile_for_arch("gfx1201")
    assert p1201.arch == "gfx1201" and p1201.cu_count == 64 and p1201.l3_mb == 64
    p9070 = default_profile_for_arch("gfx1201", cu_count=56)
    assert p9070.cu_count == 56
    p1200 = default_profile_for_arch("gfx1200")
    assert p1200.arch == "gfx1200" and p1200.cu_count == 32 and p1200.l3_mb == 32

    with pytest.raises(ValueError, match="non-RDNA 4"):
        default_profile_for_arch("gfx1103")


@pytest.mark.phase4
def test_phase4_sku_config_heuristics_and_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Split-KV auto heuristic scales dynamically with CU count (32 vs 56 vs 64).
    s32 = choose_auto_num_splits(
        batch=1, max_seqlen_q=1, max_seqlen_kv=8192, num_heads_grid=8,
        block_m=64, block_n=32, pack_gqa=True, group_size=4, num_cus=32,
    )
    s56 = choose_auto_num_splits(
        batch=1, max_seqlen_q=1, max_seqlen_kv=8192, num_heads_grid=8,
        block_m=64, block_n=32, pack_gqa=True, group_size=4, num_cus=56,
    )
    s64 = choose_auto_num_splits(
        batch=1, max_seqlen_q=1, max_seqlen_kv=8192, num_heads_grid=8,
        block_m=64, block_n=32, pack_gqa=True, group_size=4, num_cus=64,
    )
    assert s32 == 4 and s56 == 7 and s64 == 8

    # gfx1200 uses BM=128 (32 CUs) where gfx1201 uses BM=256 (64 CUs), and gfx1200
    # prefers pack_gqa=True on non-causal medium seqlen (768) where gfx1201 uses False.
    c1200 = select_fwd_config(
        arch="gfx1200", cu_count=32, dtype="bf16", head_dim_qk=128,
        causal=True, seqlen_q=768, seqlen_kv=768, has_gqa=True,
    )
    c1201 = select_fwd_config(
        arch="gfx1201", cu_count=64, dtype="bf16", head_dim_qk=128,
        causal=True, seqlen_q=768, seqlen_kv=768, has_gqa=True,
    )
    assert c1200.block_m == 128 and c1201.block_m == 256
    assert c1200.pack_gqa is True and c1201.pack_gqa is True
    c1200_nc = select_fwd_config(
        arch="gfx1200", cu_count=32, dtype="bf16", head_dim_qk=128,
        causal=False, seqlen_q=768, seqlen_kv=768, has_gqa=True,
    )
    c1201_nc = select_fwd_config(
        arch="gfx1201", cu_count=64, dtype="bf16", head_dim_qk=128,
        causal=False, seqlen_q=768, seqlen_kv=768, has_gqa=True,
    )
    assert c1200_nc.pack_gqa is True and c1201_nc.pack_gqa is False

    # Explicit user overrides always take precedence.
    ov = FwdConfig(block_m=128, block_n=32, waves_per_eu=1, rescale_threshold=4.0, pack_gqa=False)
    resolved = select_fwd_config(
        arch="gfx1200", cu_count=32, dtype="bf16", head_dim_qk=128,
        causal=True, seqlen_q=2048, has_gqa=True, override=ov,
    )
    assert resolved.block_m == 128
    assert resolved.block_n == 32
    assert resolved.waves_per_eu == 1
    assert resolved.rescale_threshold == 4.0
    assert resolved.pack_gqa is False

    # Backward config respects deterministic=True and explicit overrides.
    bwd_det = select_bwd_config(
        arch="gfx1200", dtype="bf16", head_dim_qk=128, causal=True, deterministic=True,
    )
    assert bwd_det.mode == "two_role"
    bwd_ov = select_bwd_config(
        arch="gfx1201", dtype="bf16", head_dim_qk=128, causal=True,
        override=BwdConfig(mode="fused", waves_per_eu=1),
    )
    assert bwd_ov.mode == "fused" and bwd_ov.waves_per_eu == 1

    # Tuning table JSON round-trip & FA4_AMD_TUNING_FILE override.
    custom_table = {
        "schema_version": DEFAULT_RDNA4_TUNING_TABLE["schema_version"],
        "fwd": {
            "gfx1201": {
                "bf16|dqk128|dv128|c1|long|gqa0": {
                    "block_m": 128,
                    "block_n": 32,
                    "waves_per_eu": 1,
                }
            }
        },
        "bwd": {},
    }
    tpath = tmp_path / "tuning.json"
    save_tuning_table(tpath, custom_table)
    loaded = load_tuning_table(tpath)
    assert loaded["fwd"]["gfx1201"]["bf16|dqk128|dv128|c1|long|gqa0"]["waves_per_eu"] == 1
    monkeypatch.setenv("FA4_AMD_TUNING_FILE", str(tpath))
    sel = select_fwd_config(
        arch="gfx1201", dtype="bf16", head_dim_qk=128, causal=True, seqlen_q=4096, has_gqa=False,
    )
    assert sel.block_m == 128 and sel.waves_per_eu == 1


# ==============================================================================
# 2. gfx1200 Cross-Compilation & Zero-Spill HSACO Verification (COMPILE_ONLY=1)
# ==============================================================================


@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_gfx1200_compile_only_zero_spills(tmp_path: Path):
    _require_rdna4()
    env = {
        **os.environ,
        "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES", "0"),
        "FLYDSL_GPU_ARCH": "gfx1200",
        "COMPILE_ONLY": "1",
        "FA4_AMD_CACHE_DIR": str(tmp_path),
    }
    script = """
import torch
from fa4_amd import BwdConfig, TensorwiseScales, flash_attn_bwd, flash_attn_combine, flash_attn_func

q = torch.zeros(1, 256, 8, 128, device="cuda", dtype=torch.bfloat16)
k = torch.zeros(1, 256, 2, 128, device="cuda", dtype=torch.bfloat16)
v = torch.zeros(1, 256, 2, 128, device="cuda", dtype=torch.bfloat16)
o, lse = flash_attn_func(q, k, v, causal=True, return_lse=True)

q8 = q.to(torch.float8_e4m3fn)
k8 = k.to(torch.float8_e4m3fn)
v8 = v.to(torch.float8_e4m3fn)
sc = TensorwiseScales(
    torch.ones(1, 2, device="cuda"),
    torch.ones(1, 2, device="cuda"),
    torch.ones(1, 2, device="cuda"),
)
flash_attn_func(q8, k8, v8, scales=sc, causal=True)

op = torch.zeros(2, 1, 64, 8, 128, device="cuda", dtype=torch.float32)
lp = torch.zeros(2, 1, 8, 64, device="cuda", dtype=torch.float32)
flash_attn_combine(op, lp)

# Also verify fused single-launch Split-KV decode kernels (BF16 + FP8) have 0 spills on gfx1200.
qd = torch.zeros(1, 1, 8, 128, device="cuda", dtype=torch.bfloat16)
kd = torch.zeros(1, 2048, 2, 128, device="cuda", dtype=torch.bfloat16)
vd = torch.zeros(1, 2048, 2, 128, device="cuda", dtype=torch.bfloat16)
flash_attn_func(qd, kd, vd, causal=True, num_splits=0, return_lse=True)
flash_attn_func(qd.to(torch.float8_e4m3fn), kd.to(torch.float8_e4m3fn), vd.to(torch.float8_e4m3fn), scales=sc, causal=True, num_splits=0, return_lse=True)

dout = torch.zeros_like(o)
flash_attn_bwd(q, k, v, o, dout, lse, causal=True, deterministic=True)

# Also verify opt-in fused backward at D=64 (zero-spill regime).
q64 = torch.zeros(1, 256, 8, 64, device="cuda", dtype=torch.bfloat16)
k64 = torch.zeros(1, 256, 2, 64, device="cuda", dtype=torch.bfloat16)
v64 = torch.zeros(1, 256, 2, 64, device="cuda", dtype=torch.bfloat16)
o64, lse64 = flash_attn_func(q64, k64, v64, causal=True, return_lse=True)
flash_attn_bwd(q64, k64, v64, o64, torch.zeros_like(o64), lse64, causal=True, bwd_config=BwdConfig(mode="fused"))
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, f"gfx1200 compile_only failed:\n{res.stderr}\n{res.stdout}"

    gfx1200_dir = tmp_path / "gfx1200"
    objs = sorted(gfx1200_dir.glob("*.o"))
    assert len(objs) >= 7, f"Expected >=7 gfx1200 HSACO objects (fwd, fp8, combine, bwd), got {len(objs)}"
    for obj in objs:
        kstats = parse_amdgpu_kernel_stats(obj.read_bytes())
        assert kstats, f"No AMDGPU metadata parsed from {obj.name}"
        for st in kstats:
            assert st["vgpr_spill_count"] == 0, f"VGPR spill in {obj.name}: {st}"
            if not obj.name.startswith("fa4_bwd_fused_"):
                assert st["scratch_bytes"] == 0, f"Scratch spill in {obj.name}: {st}"
            assert st["lds_bytes"] <= 65536, f"LDS > 64KB in {obj.name}: {st}"
            assert st["wavefront_size"] == 32, f"Expected wave32 in {obj.name}: {st}"


# ==============================================================================
# 3. Persistent Disk Cache (< 50 ms Warm Load) & Precompile CLI
# ==============================================================================


@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_persistent_disk_cache_warm_under_50ms(tmp_path: Path):
    _require_rdna4()
    env = {
        **os.environ,
        "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES", "0"),
        "FA4_AMD_CACHE_DIR": str(tmp_path),
    }
    cold_code = """
import json, time, torch
from fa4_amd import flash_attn_func
from fa4_amd.kernels import fwd_fa4_gfx1201
from fa4_amd.cache_utils import cache_stats
torch.manual_seed(7)
q = torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
t0 = time.perf_counter()
out, _ = flash_attn_func(q, k, v, causal=True)
torch.cuda.synchronize()
t1 = time.perf_counter()
print(json.dumps({"ms": (t1 - t0) * 1e3, "stats": cache_stats(), "sum": float(out.float().sum())}))
"""
    # Warm process uses a DIFFERENT batch and seqlen (B=2, S=768) to verify dynamic shape reuse!
    warm_code = """
import json, time, torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from fa4_amd import flash_attn_func
from fa4_amd.kernels import fwd_fa4_gfx1201
from fa4_amd.cache_utils import cache_stats
torch.manual_seed(11)
q = torch.randn(2, 768, 8, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(2, 768, 8, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn(2, 768, 8, 128, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
t0 = time.perf_counter()
out, _ = flash_attn_func(q, k, v, causal=True)
torch.cuda.synchronize()
t1 = time.perf_counter()
with sdpa_kernel([SDPBackend.MATH]):
    ref = F.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float(), is_causal=True
    ).transpose(1, 2)
max_err = float((out.float() - ref).abs().max())
print(json.dumps({"ms": (t1 - t0) * 1e3, "stats": cache_stats(), "max_err": max_err}))
"""
    import json

    r1 = subprocess.run([sys.executable, "-c", cold_code], env=env, capture_output=True, text=True, check=True)
    d1 = json.loads(r1.stdout.strip().splitlines()[-1])
    assert d1["stats"]["misses"] == 1
    assert d1["stats"]["disk_writes"] == 1

    r2 = subprocess.run([sys.executable, "-c", warm_code], env=env, capture_output=True, text=True, check=True)
    d2 = json.loads(r2.stdout.strip().splitlines()[-1])
    assert d2["stats"]["disk_hits"] == 1
    assert d2["stats"]["misses"] == 0
    assert d2["ms"] < 50.0, f"Warm disk-cache startup took {d2['ms']:.2f} ms (budget < 50 ms)"
    assert d2["max_err"] < 2e-2, f"Warm cached kernel accuracy regression: {d2['max_err']}"


@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_precompile_cli_and_clear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _require_rdna4()
    monkeypatch.setenv("FA4_AMD_CACHE_DIR", str(tmp_path))
    rc = precompile_cli(["--profiles", "dit", "--cache-dir", str(tmp_path), "--quiet"])
    assert rc == 0
    st = cache_stats()
    assert st["disk_entries"] >= 2
    removed = clear_disk_cache()
    assert removed == st["disk_entries"]
    assert cache_stats()["disk_entries"] == 0


# ==============================================================================
# 4. torch.compile(fullgraph=True) & torch.library.custom_op
# ==============================================================================


@pytest.mark.phase4
@pytest.mark.fa4
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_phase4_torch_compile_fwd_and_bwd(dtype: torch.dtype):
    device = _require_rdna4()
    torch.manual_seed(42)
    q = torch.randn(2, 192, 8, 128, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(2, 192, 2, 128, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(2, 192, 2, 128, device=device, dtype=dtype, requires_grad=True)
    sink = torch.randn(8, device=device, dtype=torch.float32, requires_grad=True)

    @torch.compile(fullgraph=True)
    def compiled_attn(qi, ki, vi, si):
        out, lse = flash_attn_func(
            qi, ki, vi, causal=True, window_size=(96, 0), softcap=30.0,
            learnable_sink=si, return_lse=True,
        )
        return out, lse

    out_c, lse_c = compiled_attn(q, k, v, sink)
    loss_c = out_c.float().sum() + 0.1 * lse_c.sum()
    loss_c.backward()
    grads_c = (q.grad.clone(), k.grad.clone(), v.grad.clone(), sink.grad.clone())

    q.grad = k.grad = v.grad = sink.grad = None
    out_e, lse_e = flash_attn_func(
        q, k, v, causal=True, window_size=(96, 0), softcap=30.0,
        learnable_sink=sink, return_lse=True,
    )
    loss_e = out_e.float().sum() + 0.1 * lse_e.sum()
    loss_e.backward()

    assert torch.equal(out_c, out_e)
    assert torch.equal(lse_c, lse_e)
    for gc, ge in zip(grads_c, (q.grad, k.grad, v.grad, sink.grad)):
        assert torch.allclose(gc.float(), ge.float(), atol=1e-4, rtol=1e-4)


@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_torch_compile_fp8_and_splitkv():
    device = _require_rdna4()
    torch.manual_seed(13)

    # Split-KV decode under torch.compile(fullgraph=True)
    qd = torch.randn(1, 1, 32, 128, device=device, dtype=torch.bfloat16)
    kd = torch.randn(1, 2048, 8, 128, device=device, dtype=torch.bfloat16)
    vd = torch.randn(1, 2048, 8, 128, device=device, dtype=torch.bfloat16)

    @torch.compile(fullgraph=True)
    def decode_compiled(qi, ki, vi):
        return flash_attn_func(qi, ki, vi, causal=True, num_splits=0)[0]

    od_c = decode_compiled(qd, kd, vd)
    od_e = flash_attn_func(qd, kd, vd, causal=True, num_splits=0)[0]
    assert torch.equal(od_c, od_e)

    # FP8 E4M3FN under torch.compile(fullgraph=True)
    q8 = torch.randn(1, 256, 8, 128, device=device, dtype=torch.bfloat16).clamp(-4, 4).to(torch.float8_e4m3fn)
    k8 = torch.randn(1, 256, 2, 128, device=device, dtype=torch.bfloat16).clamp(-4, 4).to(torch.float8_e4m3fn)
    v8 = torch.randn(1, 256, 2, 128, device=device, dtype=torch.bfloat16).clamp(-4, 4).to(torch.float8_e4m3fn)
    qs = torch.full((1, 2), 0.25, device=device, dtype=torch.float32)
    ks = torch.full((1, 2), 0.5, device=device, dtype=torch.float32)
    vs = torch.full((1, 2), 0.5, device=device, dtype=torch.float32)

    @torch.compile(fullgraph=True)
    def fp8_compiled(qi, ki, vi, sq, sk, sv):
        return flash_attn_func(qi, ki, vi, scales=TensorwiseScales(sq, sk, sv), causal=True)[0]

    o8_c = fp8_compiled(q8, k8, v8, qs, ks, vs)
    o8_e = flash_attn_func(q8, k8, v8, scales=TensorwiseScales(qs, ks, vs), causal=True)[0]
    assert o8_c.dtype == torch.bfloat16
    assert torch.equal(o8_c, o8_e)


@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_torch_compile_varlen_fwd_and_bwd():
    device = _require_rdna4()
    torch.manual_seed(17)
    cu = torch.tensor([0, 64, 192, 240], dtype=torch.int32, device=device)
    q = torch.randn(240, 8, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(240, 2, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(240, 2, 64, device=device, dtype=torch.bfloat16, requires_grad=True)

    @torch.compile(fullgraph=True)
    def varlen_compiled(qi, ki, vi, cui):
        return flash_attn_varlen_func(
            qi, ki, vi, cu_seqlens_q=cui, cu_seqlens_k=cui,
            max_seqlen_q=128, max_seqlen_k=128, causal=True,
        )[0]

    out_c = varlen_compiled(q, k, v, cu)
    out_c.float().sum().backward()
    gc = (q.grad.clone(), k.grad.clone(), v.grad.clone())

    q.grad = k.grad = v.grad = None
    out_e = flash_attn_varlen_func(
        q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
        max_seqlen_q=128, max_seqlen_k=128, causal=True,
    )[0]
    out_e.float().sum().backward()

    assert torch.equal(out_c, out_e)
    for g1, g2 in zip(gc, (q.grad, k.grad, v.grad)):
        assert torch.allclose(g1.float(), g2.float(), atol=1e-4, rtol=1e-4)


# ==============================================================================
# 5. HIP Graph (torch.cuda.CUDAGraph) Capture & Multi-Input Replay
# ==============================================================================


@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_hip_graph_prefill_decode_fp8_bwd():
    device = _require_rdna4()
    torch.manual_seed(99)

    # A) Prefill BF16 causal + Split-KV decode + FP8 prefill in HIP Graphs
    qp = torch.randn(2, 256, 8, 128, device=device, dtype=torch.bfloat16)
    kp = torch.randn(2, 256, 2, 128, device=device, dtype=torch.bfloat16)
    vp = torch.randn(2, 256, 2, 128, device=device, dtype=torch.bfloat16)

    qd = torch.randn(1, 1, 32, 128, device=device, dtype=torch.bfloat16)
    kd = torch.randn(1, 2048, 8, 128, device=device, dtype=torch.bfloat16)
    vd = torch.randn(1, 2048, 8, 128, device=device, dtype=torch.bfloat16)

    q8 = qp.clamp(-4, 4).to(torch.float8_e4m3fn)
    k8 = kp.clamp(-4, 4).to(torch.float8_e4m3fn)
    v8 = vp.clamp(-4, 4).to(torch.float8_e4m3fn)
    sc = TensorwiseScales(
        torch.ones(2, 2, device=device), torch.ones(2, 2, device=device), torch.ones(2, 2, device=device)
    )

    # Warmup on a side stream before capture (standard CUDAGraph protocol).
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            _ = flash_attn_func(qp, kp, vp, causal=True)[0]
            _ = flash_attn_func(qd, kd, vd, causal=True, num_splits=0)[0]
            _ = flash_attn_func(q8, k8, v8, scales=sc, causal=True)[0]
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        op_g = flash_attn_func(qp, kp, vp, causal=True)[0]
        od_g = flash_attn_func(qd, kd, vd, causal=True, num_splits=0)[0]
        o8_g = flash_attn_func(q8, k8, v8, scales=sc, causal=True)[0]

    # Replay twice with freshly mutated inputs to verify zero stale pointer bugs.
    for _ in range(2):
        qp.normal_()
        kp.normal_()
        vp.normal_()
        qd.normal_()
        kd.normal_()
        vd.normal_()
        q8.copy_(qp.clamp(-4, 4).to(torch.float8_e4m3fn))
        k8.copy_(kp.clamp(-4, 4).to(torch.float8_e4m3fn))
        v8.copy_(vp.clamp(-4, 4).to(torch.float8_e4m3fn))
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(op_g, flash_attn_func(qp, kp, vp, causal=True)[0])
        assert torch.equal(od_g, flash_attn_func(qd, kd, vd, causal=True, num_splits=0)[0])
        assert torch.equal(o8_g, flash_attn_func(q8, k8, v8, scales=sc, causal=True)[0])

    # B) Forward + Backward training inside HIP Graph
    qt = torch.randn(1, 128, 8, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    kt = torch.randn(1, 128, 2, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    vt = torch.randn(1, 128, 2, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    dout = torch.randn(1, 128, 8, 64, device=device, dtype=torch.bfloat16)

    sb = torch.cuda.Stream()
    sb.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(sb):
        for _ in range(2):
            qt.grad = kt.grad = vt.grad = None
            out_w, _ = flash_attn_func(qt, kt, vt, causal=True, deterministic=True)
            out_w.backward(dout)
            del out_w
    torch.cuda.current_stream().wait_stream(sb)

    qt.grad = torch.zeros_like(qt)
    kt.grad = torch.zeros_like(kt)
    vt.grad = torch.zeros_like(vt)

    gb = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gb, stream=sb):
        qt.grad.zero_()
        kt.grad.zero_()
        vt.grad.zero_()
        out_gb, _ = flash_attn_func(qt, kt, vt, causal=True, deterministic=True)
        out_gb.backward(dout)

    with torch.no_grad():
        qt.normal_()
        kt.normal_()
        vt.normal_()
        dout.normal_()
    gb.replay()
    torch.cuda.synchronize()
    dq_g, dk_g, dv_g = qt.grad.clone(), kt.grad.clone(), vt.grad.clone()

    qt.grad = kt.grad = vt.grad = None
    out_ref, _ = flash_attn_func(qt, kt, vt, causal=True, deterministic=True)
    out_ref.backward(dout)
    assert torch.equal(out_gb, out_ref)
    assert torch.equal(dq_g, qt.grad)
    assert torch.equal(dk_g, kt.grad)
    assert torch.equal(dv_g, vt.grad)


# ==============================================================================
# 6. Memory-Safety & OOB Canary Guard Tests
# ==============================================================================


def _canary_wrap(shape, *, dtype, device, pad: int = 256, sentinel: float = 123.5):
    """Allocate a flat buffer filled with sentinel and return ``(backing, view, lo, hi)``."""
    numel = 1
    for d in shape:
        numel *= d
    backing = torch.full((numel + 2 * pad,), sentinel, dtype=dtype, device=device)
    view = backing[pad : pad + numel].view(shape)
    return backing, view, pad, pad + numel


def _assert_canaries_intact(backing: torch.Tensor, lo: int, hi: int, sentinel: float, name: str):
    head = backing[:lo]
    tail = backing[hi:]
    expected = torch.tensor(sentinel, dtype=backing.dtype, device=backing.device)
    assert torch.equal(head, expected.expand_as(head)), f"OOB write before {name}!"
    assert torch.equal(tail, expected.expand_as(tail)), f"OOB write after {name}!"


@pytest.mark.phase4
@pytest.mark.fa4
@pytest.mark.parametrize(
    "b,sq,sk,hq,hkv,dqk,dv,causal",
    [
        (2, 37, 113, 8, 2, 72, 72, True),
        (1, 151, 97, 8, 8, 192, 128, False),
        (1, 73, 139, 4, 2, 256, 256, True),
        (1, 1, 509, 16, 4, 128, 128, True),
    ],
)
def test_phase4_memory_safety_canary_guards(b, sq, sk, hq, hkv, dqk, dv, causal):
    device = _require_rdna4()
    torch.manual_seed(b + sq + sk + dqk)
    dtype = torch.bfloat16
    sentinel = 42.25

    qb, q, qlo, qhi = _canary_wrap((b, sq, hq, dqk), dtype=dtype, device=device, sentinel=sentinel)
    kb, k, klo, khi = _canary_wrap((b, sk, hkv, dqk), dtype=dtype, device=device, sentinel=sentinel)
    vb, v, vlo, vhi = _canary_wrap((b, sk, hkv, dv), dtype=dtype, device=device, sentinel=sentinel)
    q.normal_()
    k.normal_()
    v.normal_()

    # Forward + Split-KV (for decode sq==1) with canary-wrapped inputs
    splits = 4 if sq == 1 else 1
    out, lse = flash_attn_func(q, k, v, causal=causal, num_splits=splits, return_lse=True)
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all() or causal
    _assert_canaries_intact(qb, qlo, qhi, sentinel, "Q")
    _assert_canaries_intact(kb, klo, khi, sentinel, "K")
    _assert_canaries_intact(vb, vlo, vhi, sentinel, "V")

    # Backward with canary-wrapped preallocated dQ / dK / dV output buffers
    dout_b, dout, dlo, dhi = _canary_wrap((b, sq, hq, dv), dtype=dtype, device=device, sentinel=sentinel)
    dout.normal_()
    dqb, dq, dqlo, dqhi = _canary_wrap((b, sq, hq, dqk), dtype=dtype, device=device, sentinel=sentinel)
    dkb, dk, dklo, dkhi = _canary_wrap((b, sk, hkv, dqk), dtype=dtype, device=device, sentinel=sentinel)
    dvb, dv_t, dvlo, dvhi = _canary_wrap((b, sk, hkv, dv), dtype=dtype, device=device, sentinel=sentinel)

    flash_attn_bwd(
        q, k, v, out, dout, lse, causal=causal, deterministic=True,
        dq=dq, dk=dk, dv=dv_t,
    )
    torch.cuda.synchronize()
    for name, buf, lo, hi in (
        ("Q", qb, qlo, qhi),
        ("K", kb, klo, khi),
        ("V", vb, vlo, vhi),
        ("dO", dout_b, dlo, dhi),
        ("dQ", dqb, dqlo, dqhi),
        ("dK", dkb, dklo, dkhi),
        ("dV", dvb, dvlo, dvhi),
    ):
        _assert_canaries_intact(buf, lo, hi, sentinel, name)


# ==============================================================================
# 7. Autotuner Smoke Test
# ==============================================================================


@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_autotuner_smoke():
    _require_rdna4()
    prof = get_device_profile(0)
    assert is_rdna4_arch(prof.arch) and prof.cu_count > 0

    cands = [
        FwdConfig(block_m=128, block_n=32, waves_per_eu=2),
        FwdConfig(block_m=256, block_n=32, waves_per_eu=2),
    ]
    best, all_res = autotune_fwd_shape(
        batch=1,
        seqlen_q=512,
        seqlen_kv=512,
        num_heads=8,
        num_heads_kv=2,
        head_dim_qk=128,
        dtype="bf16",
        causal=True,
        candidates=cands,
        warmup=1,
        iters=3,
        verify=True,
        require_zero_spill=True,
        flush_l3=False,
    )
    assert best is not None
    assert best.valid and best.vgpr_spill_count == 0 and best.scratch_bytes == 0
    assert len(all_res) == 2


# ==============================================================================
# 7b. Phase 4 Review Regression Tests
# ==============================================================================


@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_torch_compile_noncontiguous_transposed_and_opcheck():
    """Verify non-contiguous transposed inputs work under torch.compile(fullgraph=True) + opcheck."""
    device = _require_rdna4()
    torch.manual_seed(123)

    q_base = torch.randn(2, 8, 128, 64, device=device, dtype=torch.bfloat16)
    k_base = torch.randn(2, 2, 128, 64, device=device, dtype=torch.bfloat16)
    v_base = torch.randn(2, 2, 128, 64, device=device, dtype=torch.bfloat16)

    qt = q_base.transpose(1, 2).detach().requires_grad_(True)
    kt = k_base.transpose(1, 2).detach().requires_grad_(True)
    vt = v_base.transpose(1, 2).detach().requires_grad_(True)

    @torch.compile(fullgraph=True)
    def compiled_transposed(qi, ki, vi):
        return flash_attn_func(qi, ki, vi, causal=True)[0]

    out_c = compiled_transposed(qt, kt, vt)
    out_c.float().sum().backward()
    grads_c = (qt.grad.clone(), kt.grad.clone(), vt.grad.clone())

    qt.grad = kt.grad = vt.grad = None
    out_e = flash_attn_func(qt, kt, vt, causal=True)[0]
    out_e.float().sum().backward()

    assert torch.equal(out_c, out_e)
    for gc, ge in zip(grads_c, (qt.grad, kt.grad, vt.grad)):
        assert gc.shape == ge.shape
        assert torch.allclose(gc.float(), ge.float(), atol=1e-4, rtol=1e-4)

    # Verify opcheck on dense transposed and varlen packed ops.
    torch.library.opcheck(
        torch.ops.fa4_amd.flash_attn_fwd,
        (
            q_base.transpose(1, 2).detach().requires_grad_(True),
            k_base.transpose(1, 2).detach().requires_grad_(True),
            v_base.transpose(1, 2).detach().requires_grad_(True),
        ),
        {"causal": True, "need_lse": True, "return_lse": True},
    )

    cu = torch.tensor([0, 64, 160], dtype=torch.int32, device=device)
    qv = torch.randn(160, 8, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    kv = torch.randn(160, 2, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    vv = torch.randn(160, 2, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    torch.library.opcheck(
        torch.ops.fa4_amd.flash_attn_varlen_fwd,
        (qv, kv, vv),
        {
            "cu_seqlens_q": cu,
            "cu_seqlens_k": cu,
            "max_seqlen_q": 96,
            "max_seqlen_k": 96,
            "causal": True,
            "need_lse": True,
            "return_lse": True,
        },
    )

    # Also verify 4D padded seqused_q/k with transposed inputs under torch.compile(fullgraph=True).
    su = torch.tensor([64, 96], dtype=torch.int32, device=device)
    qt4 = q_base.transpose(1, 2).detach().requires_grad_(True)
    kt4 = k_base.transpose(1, 2).detach().requires_grad_(True)
    vt4 = v_base.transpose(1, 2).detach().requires_grad_(True)

    @torch.compile(fullgraph=True)
    def compiled_su(qi, ki, vi, sui):
        return flash_attn_varlen_func(
            qi, ki, vi, seqused_q=sui, seqused_k=sui,
            max_seqlen_q=96, max_seqlen_k=96, causal=True,
        )[0]

    o4 = compiled_su(qt4, kt4, vt4, su)
    o4.float().sum().backward()
    assert qt4.grad is not None and (qt4.grad[0, 64:] == 0).all()


@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_bwd_config_preserves_per_role_wpe():
    """Verify select_bwd_config leaves waves_per_eu unset by default so Role-2 keeps dq_wpe=8/4."""
    from fa4_amd.cache_utils import get_last_kernel_stats, reset_last_kernel_stats

    device = _require_rdna4()
    cfg = select_bwd_config(
        arch="gfx1201", dtype="bf16", head_dim_qk=128, causal=True, seqlen_q=1024, has_gqa=True
    )
    assert cfg.mode == "two_role" and cfg.waves_per_eu is None

    q = torch.randn(1, 128, 8, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 128, 2, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 128, 2, 128, device=device, dtype=torch.bfloat16)
    out, lse = flash_attn_func(q, k, v, causal=True, return_lse=True)
    dout = torch.randn_like(out)

    reset_last_kernel_stats()
    flash_attn_bwd(q, k, v, out, dout, lse, causal=True)
    dq_st = get_last_kernel_stats("fa4_bwd_dq")
    dkv_st = get_last_kernel_stats("fa4_bwd_dkv")
    assert dq_st and "_wpe8_" in dq_st[0]["name"], dq_st
    assert dkv_st and "_wpe2_" in dkv_st[0]["name"], dkv_st


@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_cache_disable_still_records_stats_and_enforces_spills(monkeypatch: pytest.MonkeyPatch):
    """Verify FA4_AMD_DISABLE_CACHE=1 still collects AMDGPU stats for zero-spill verification."""
    from fa4_amd.cache_utils import clear_memory_cache

    _require_rdna4()
    clear_memory_cache()
    monkeypatch.setenv("FA4_AMD_DISABLE_CACHE", "1")
    try:
        best, _ = autotune_fwd_shape(
            batch=1,
            seqlen_q=256,
            seqlen_kv=256,
            num_heads=4,
            num_heads_kv=2,
            head_dim_qk=64,
            dtype="bf16",
            causal=True,
            candidates=[FwdConfig(block_m=128, block_n=32, waves_per_eu=2)],
            warmup=1,
            iters=2,
            verify=True,
            require_zero_spill=True,
            flush_l3=False,
        )
        assert best is not None and best.vgpr_count > 0 and best.lds_bytes > 0
        assert best.vgpr_spill_count == 0 and best.scratch_bytes == 0
    finally:
        clear_memory_cache()


@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_corrupt_disk_cache_recovery_and_arch_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify corrupt .o recovery, in-process arch isolation, and precompile_cli env restoration."""
    from fa4_amd.cache_utils import clear_memory_cache

    device = _require_rdna4()
    monkeypatch.setenv("FA4_AMD_CACHE_DIR", str(tmp_path))
    clear_memory_cache()
    try:
        q = torch.randn(1, 128, 4, 64, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 128, 2, 64, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 128, 2, 64, device=device, dtype=torch.bfloat16)
        out_ref, _ = flash_attn_func(q, k, v, causal=True)
        arch = get_device_profile(0).arch
        objs = list((tmp_path / arch).glob("fa4_fwd_*.o"))
        assert len(objs) == 1

        # Corrupt disk object and verify next cold load recompiles and replaces it.
        objs[0].write_bytes(b"CORRUPTED_ELF")
        clear_memory_cache()
        out_rec, _ = flash_attn_func(q, k, v, causal=True)
        assert torch.equal(out_rec, out_ref)
        assert objs[0].read_bytes()[:4] == b"\x7fELF"

        # Toggle COMPILE_ONLY + FLYDSL_GPU_ARCH=gfx1200 in-process without cache_clear().
        monkeypatch.setenv("COMPILE_ONLY", "1")
        monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1200")
        flash_attn_func(q, k, v, causal=True)
        assert len(list((tmp_path / "gfx1200").glob("fa4_fwd_*.o"))) == 1
    finally:
        clear_memory_cache()

    # precompile_cli(--arch gfx1200) must not leak COMPILE_ONLY / FLYDSL_GPU_ARCH into process env.
    monkeypatch.delenv("COMPILE_ONLY", raising=False)
    monkeypatch.delenv("FLYDSL_GPU_ARCH", raising=False)
    rc = precompile_cli(
        ["--profiles", "dit", "--arch", "gfx1200", "--cache-dir", str(tmp_path), "--clear", "--quiet"]
    )
    assert rc == 0
    assert "COMPILE_ONLY" not in os.environ
    assert "FLYDSL_GPU_ARCH" not in os.environ


@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_auto_split_partial_override():
    """Verify num_splits=0 with partial FwdConfig(block_m=128) re-selects non-split defaults cleanly."""
    device = _require_rdna4()
    torch.manual_seed(77)
    q = torch.randn(4, 256, 16, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(4, 256, 4, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn(4, 256, 4, 128, device=device, dtype=torch.bfloat16)
    out, _ = flash_attn_func(q, k, v, causal=True, num_splits=0, config=FwdConfig(block_m=128))
    out_ref, _ = flash_attn_func(q, k, v, causal=True, num_splits=1, config=FwdConfig(block_m=128))
    assert torch.equal(out, out_ref)


@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_bwd_varlen_trailing_empty_q_no_oob_lse():
    """Regression: D=64 PREFETCH_LSE_D must not read past LSE/D_BUF on trailing seq_len_q==0."""
    device = _require_rdna4()
    torch.manual_seed(123)
    # Batch 0: sq=32, sk=32; Batch 1 (trailing): sq=0, sk=32 (so q_seq_start == total_q == 32).
    cu_q = torch.tensor([0, 32, 32], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, 32, 64], dtype=torch.int32, device=device)
    q = torch.randn(32, 8, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(64, 8, 64, device=device, dtype=torch.bfloat16)
    v = torch.randn(64, 8, 64, device=device, dtype=torch.bfloat16)
    dout = torch.randn_like(q)

    out, lse = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=32,
        max_seqlen_k=32,
        causal=True,
        return_lse=True,
    )
    # Place NaN/Inf canary immediately after lse storage to catch any +1 OOB load.
    lse_backing = torch.full((lse.numel() + 64,), float("nan"), dtype=torch.float32, device=device)
    lse_backing[: lse.numel()].copy_(lse.reshape(-1))
    lse_canary = lse_backing[: lse.numel()].view_as(lse)

    dq, dk, dv = flash_attn_bwd(
        q,
        k,
        v,
        out,
        dout,
        lse_canary,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=32,
        max_seqlen_k=32,
        causal=True,
    )
    assert torch.isfinite(dq).all()
    assert torch.isfinite(dk).all()
    assert torch.isfinite(dv).all()
    # Batch 1 has 0 queries so its dK/dV slice must be exact 0.
    assert torch.all(dk[32:] == 0)
    assert torch.all(dv[32:] == 0)


@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_autograd_partial_grad_skips_unused_inputs(monkeypatch):
    """Regression: ops.py backward respects ctx.needs_input_grad and skips unused gradient roles."""
    device = _require_rdna4()
    torch.manual_seed(124)
    from fa4_amd.kernels import bwd_fa4_gfx1201

    seen_flags: list[tuple[bool, bool, bool]] = []
    orig_bwd = bwd_fa4_gfx1201.run_fa4_bwd_gfx1201

    def _spy(*args, **kwargs):
        seen_flags.append(
            (
                bool(kwargs.get("compute_dq", True)),
                bool(kwargs.get("compute_dk", True)),
                bool(kwargs.get("compute_dv", True)),
            )
        )
        return orig_bwd(*args, **kwargs)

    monkeypatch.setattr(bwd_fa4_gfx1201, "run_fa4_bwd_gfx1201", _spy)

    # Dense: only q requires grad (frozen K/V, e.g. cross-attention / KV-cache training).
    q = torch.randn(1, 64, 4, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 64, 2, 64, device=device, dtype=torch.bfloat16, requires_grad=False)
    v = torch.randn(1, 64, 2, 64, device=device, dtype=torch.bfloat16, requires_grad=False)
    out, _ = flash_attn_func(q, k, v, causal=True)
    (dq,) = torch.autograd.grad(out, (q,), torch.randn_like(out))
    assert dq.shape == q.shape and torch.isfinite(dq).all()
    assert seen_flags[-1] == (True, False, False), f"Expected (True, False, False), got {seen_flags[-1]}"

    # Varlen: only (k, v) require grad while q is frozen.
    qv = torch.randn(64, 4, 64, device=device, dtype=torch.bfloat16, requires_grad=False)
    kv = torch.randn(64, 2, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    vv = torch.randn(64, 2, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    cu = torch.tensor([0, 32, 64], dtype=torch.int32, device=device)
    outv, _ = flash_attn_varlen_func(
        qv, kv, vv, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=32, max_seqlen_k=32, causal=True
    )
    dkv, dvv = torch.autograd.grad(outv, (kv, vv), torch.randn_like(outv))
    assert dkv.shape == kv.shape and dvv.shape == vv.shape
    assert seen_flags[-1] == (False, True, True), f"Expected (False, True, True), got {seen_flags[-1]}"


@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_num_splits_auto_refreshes_pack_gqa(monkeypatch):
    """Regression: num_splits=0 resolving to 1 must refresh use_pack_gqa from non-split config."""
    device = _require_rdna4()
    torch.manual_seed(125)
    from fa4_amd import config as cfg_mod
    from fa4_amd.kernels import fwd_fa4_gfx1201

    orig_select = cfg_mod.select_fwd_config
    captured_pack_gqa: list[bool] = []
    orig_get = fwd_fa4_gfx1201.get_cached_fa4_fwd_gfx1201

    def _fake_select(*args, **kwargs):
        res = orig_select(*args, **kwargs)
        # Return pack_gqa=True on split_kv=True probe, pack_gqa=False on split_kv=False re-select.
        return FwdConfig(
            block_m=res.block_m,
            block_n=res.block_n,
            waves_per_eu=res.waves_per_eu,
            rescale_threshold=res.rescale_threshold,
            ex2_emu_freq=res.ex2_emu_freq,
            prefetch_k=res.prefetch_k,
            q_in_lds=res.q_in_lds,
            pack_gqa=bool(kwargs.get("split_kv", False)),
            lds_vec_width=res.lds_vec_width,
        )

    def _spy_get(*args, **kwargs):
        captured_pack_gqa.append(bool(kwargs.get("pack_gqa", False)))
        return orig_get(*args, **kwargs)

    monkeypatch.setattr(cfg_mod, "select_fwd_config", _fake_select)
    monkeypatch.setattr(fwd_fa4_gfx1201, "get_cached_fa4_fwd_gfx1201", _spy_get)

    # Large prefill where choose_auto_num_splits returns 1.
    q = torch.randn(4, 256, 16, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(4, 256, 4, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn(4, 256, 4, 128, device=device, dtype=torch.bfloat16)
    out, _ = flash_attn_func(q, k, v, causal=True, num_splits=0)
    assert torch.isfinite(out).all()
    assert captured_pack_gqa and captured_pack_gqa[-1] is False


@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_fused_splitkv_combine_stress_edge_cases_and_hip_graph():
    """Verify fused single-launch atomic-ticket Split-KV combine (BF16, FP16, FP8):
    - Multi-iteration counter self-reset & L2 coherency across 50 consecutive calls
    - All-masked empty rows/splits (fast-math immune bitwise -inf filtering)
    - learnable_sink, varlen with empty sequence, and num_splits > 32 fallback
    - HIP Graph capture & multi-input replay bit-exact parity for BF16 & FP8 decode
    """
    device = _require_rdna4()
    torch.manual_seed(2026)

    def _ref_attn(q, k, v, *, causal=True, sink=None):
        b, sq, hq, d = q.shape
        _, sk, hkv, _ = k.shape
        g = hq // hkv
        qf = q.float().transpose(1, 2)
        kf = k.float().transpose(1, 2).repeat_interleave(g, dim=1)
        vf = v.float().transpose(1, 2).repeat_interleave(g, dim=1)
        scores = torch.matmul(qf, kf.transpose(-2, -1)) / (d ** 0.5)
        if causal:
            qi = torch.arange(sq, device=device)[:, None]
            ki = torch.arange(sk, device=device)[None, :]
            scores = scores.masked_fill(ki > qi + (sk - sq), float("-inf"))
        if sink is not None:
            sink_col = sink.float().view(1, hq, 1, 1).expand(b, hq, sq, 1)
            lse = torch.logsumexp(torch.cat([scores, sink_col], dim=-1), dim=-1)
            probs = torch.exp(scores - lse.unsqueeze(-1))
        else:
            lse = torch.logsumexp(scores, dim=-1)
            probs = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
        out = torch.matmul(probs, vf).transpose(1, 2)
        return out, lse

    # 1) 50-iter BF16 varying-input stress test (counter self-reset & L2 coherency)
    q = torch.randn(1, 1, 32, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 2048, 8, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 2048, 8, 128, device=device, dtype=torch.bfloat16)
    sink = torch.randn(32, device=device, dtype=torch.float32) * 0.5
    for it in range(50):
        q.normal_()
        o, lse = flash_attn_func(q, k, v, causal=True, learnable_sink=sink, num_splits=8, return_lse=True)
        if it in (0, 24, 49):
            o_ref, lse_ref = _ref_attn(q, k, v, causal=True, sink=sink)
            assert (o.float() - o_ref).abs().max().item() < 2e-2
            assert (lse - lse_ref).abs().max().item() < 2e-2

    # 2) All-masked empty rows & empty splits + >32 split fallback
    qe = torch.randn(1, 4, 8, 128, device=device, dtype=torch.bfloat16)
    ke = torch.randn(1, 2, 2, 128, device=device, dtype=torch.bfloat16)
    ve = torch.randn(1, 2, 2, 128, device=device, dtype=torch.bfloat16)
    oe, lsee = flash_attn_func(qe, ke, ve, causal=True, num_splits=4, return_lse=True)
    assert (oe[:, :2] == 0).all() and torch.isneginf(lsee[:, :, :2]).all()
    assert torch.isfinite(oe[:, 2:]).all() and torch.isfinite(lsee[:, :, 2:]).all()

    o36, lse36 = flash_attn_func(q, k, v, causal=True, num_splits=36, return_lse=True)
    o_ref_nosink, lse_ref_nosink = _ref_attn(q, k, v, causal=True)
    assert (o36.float() - o_ref_nosink).abs().max().item() < 2e-2
    assert (lse36 - lse_ref_nosink).abs().max().item() < 2e-2

    # 3) Varlen Split-KV with a zero-length sequence (tests ragged early-exit + atomic counter)
    cu_q = torch.tensor([0, 1, 1, 2], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, 512, 512, 1536], dtype=torch.int32, device=device)
    qv = torch.randn(2, 16, 128, device=device, dtype=torch.bfloat16)
    kv = torch.randn(1536, 4, 128, device=device, dtype=torch.bfloat16)
    vv = torch.randn(1536, 4, 128, device=device, dtype=torch.bfloat16)
    ov_s1, lsev_s1 = flash_attn_varlen_func(
        qv, kv, vv, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
        max_seqlen_q=1, max_seqlen_k=1024, causal=True, num_splits=1, return_lse=True,
    )
    ov_sp, lsev_sp = flash_attn_varlen_func(
        qv, kv, vv, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
        max_seqlen_q=1, max_seqlen_k=1024, causal=True, num_splits=8, return_lse=True,
    )
    assert (ov_sp.float() - ov_s1.float()).abs().max().item() < 1e-2
    assert (lsev_sp - lsev_s1).abs().max().item() < 1e-2

    # 4) HIP Graph capture & multi-input replay for both BF16 & FP8 decode
    q8 = q.float().clamp(-3, 3).to(torch.float8_e4m3fn)
    k8 = k.float().clamp(-3, 3).to(torch.float8_e4m3fn)
    v8 = v.float().clamp(-3, 3).to(torch.float8_e4m3fn)
    sc = TensorwiseScales(
        torch.ones(1, 8, device=device), torch.ones(1, 8, device=device), torch.ones(1, 8, device=device)
    )
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            _ = flash_attn_func(q, k, v, causal=True, num_splits=0)[0]
            _ = flash_attn_func(q8, k8, v8, scales=sc, causal=True, num_splits=0)[0]
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ob_g = flash_attn_func(q, k, v, causal=True, num_splits=0)[0]
        o8_g = flash_attn_func(q8, k8, v8, scales=sc, causal=True, num_splits=0)[0]

    for _ in range(3):
        q.normal_()
        k.normal_()
        v.normal_()
        q8.copy_(q.float().clamp(-3, 3).to(torch.float8_e4m3fn))
        k8.copy_(k.float().clamp(-3, 3).to(torch.float8_e4m3fn))
        v8.copy_(v.float().clamp(-3, 3).to(torch.float8_e4m3fn))
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(ob_g, flash_attn_func(q, k, v, causal=True, num_splits=0)[0])
        assert torch.equal(o8_g, flash_attn_func(q8, k8, v8, scales=sc, causal=True, num_splits=0)[0])


# ==============================================================================
# 8. Exhaustive Randomized Soak / Fuzz Suite (@pytest.mark.slow)
# ==============================================================================


@pytest.mark.slow
@pytest.mark.phase4
@pytest.mark.fa4
def test_phase4_randomized_soak_fuzz():
    device = _require_rdna4()
    rng = random.Random(20261202)
    torch.manual_seed(20261202)

    for trial in range(12):
        dtype = rng.choice([torch.bfloat16, torch.float16])
        b = rng.choice([1, 2])
        hkv = rng.choice([2, 4])
        g = rng.choice([1, 2, 4])
        hq = hkv * g
        d = rng.choice([64, 80, 96, 128])
        sq = rng.randint(17, 320)
        sk = rng.randint(17, 320)
        causal = rng.choice([False, True])
        splits = rng.choice([1, 2]) if (sq <= 32 and sk >= 64) else 1

        q = torch.randn(b, sq, hq, d, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(b, sk, hkv, d, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn(b, sk, hkv, d, device=device, dtype=dtype, requires_grad=True)
        dout = torch.randn(b, sq, hq, d, device=device, dtype=dtype)

        out, _ = flash_attn_func(q, k, v, causal=causal, num_splits=splits)
        out.backward(dout)

        # Compare against FP32 SDPA MATH (for sq==sk or non-causal; bottom-right causal mask otherwise)
        qr = q.detach().float().requires_grad_(True)
        kr = k.detach().float().requires_grad_(True)
        vr = v.detach().float().requires_grad_(True)
        if causal and sq != sk:
            qi = torch.arange(sq, device=device)[:, None]
            ki = torch.arange(sk, device=device)[None, :]
            mask = ki <= (qi + (sk - sq))
            with sdpa_kernel([SDPBackend.MATH]):
                ref = F.scaled_dot_product_attention(
                    qr.transpose(1, 2), kr.transpose(1, 2), vr.transpose(1, 2),
                    attn_mask=mask, enable_gqa=(g > 1),
                ).transpose(1, 2)
        else:
            with sdpa_kernel([SDPBackend.MATH]):
                ref = F.scaled_dot_product_attention(
                    qr.transpose(1, 2), kr.transpose(1, 2), vr.transpose(1, 2),
                    is_causal=causal, enable_gqa=(g > 1),
                ).transpose(1, 2)
        # Rows completely masked out by bottom-right causal (when sq > sk) produce NaN in SDPA; zero them.
        if causal and sq > sk:
            ref = torch.nan_to_num(ref, nan=0.0)
        ref.backward(dout.detach().float())

        tol_fwd = 3e-2 if dtype == torch.bfloat16 else 8e-3
        tol_bwd = 0.25 if dtype == torch.bfloat16 else 0.08
        assert (out.float() - ref.detach()).abs().max().item() <= tol_fwd, f"trial {trial} fwd mismatch"
        assert (q.grad.float() - qr.grad).abs().max().item() <= tol_bwd, f"trial {trial} dQ mismatch"
        assert (k.grad.float() - kr.grad).abs().max().item() <= tol_bwd, f"trial {trial} dK mismatch"
        assert (v.grad.float() - vr.grad).abs().max().item() <= tol_bwd, f"trial {trial} dV mismatch"
