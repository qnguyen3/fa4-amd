# fa4-amd

**FlashAttention-4 for AMD RDNA 4 GPUs (`gfx1201` & `gfx1200`) built with FlyDSL.**

`fa4-amd` is a drop-in, `flash_attn.cute`-compatible FlashAttention-4 implementation targeting AMD RDNA 4 wave32 WMMA hardware (`16×16×16` BF16 / FP16 / FP8 E4M3FN, 64 KB LDS/WG, `V#` OOB-safe buffer descriptors). It covers full LLM inference, DiT diffusion, and training forward + backward passes, with persistent disk AOT caching (`< 10 ms` warm startup), `torch.compile(fullgraph=True)` custom ops, HIP Graph capture/replay, and multi-SKU RDNA 4 autotuning.

---

## Hardware Support Matrix

| Architecture | Representative GPUs | CUs / L3 | Status |
| :--- | :--- | :--- | :--- |
| `gfx1201` (Full Die) | **Radeon AI PRO R9700 (32 GB)**, RX 9070 XT (16 GB) | 64 CUs · 64 MB L3 | **Hardware-verified & autotuned** |
| `gfx1201` (Cut Die) | Radeon RX 9070 (16 GB) | 56 CUs · 64 MB L3 | Dynamic CU-count scaling (`get_device_num_cus`) |
| `gfx1200` (Navi 44) | Radeon RX 9060 XT (16 GB / 8 GB) | 32 CUs · 32 MB L3 | **Compile-verified (zero VGPR spills)** & heuristic-tuned |

> **Dual-GPU workstations (dGPU + iGPU):** If your host also exposes an integrated GPU (e.g. `gfx1103` Radeon 780M), pin `HIP_VISIBLE_DEVICES=0` so PyTorch and FlyDSL target the discrete RDNA 4 GPU. `fa4-amd` fails fast with a clear error if dispatched to a non-RDNA 4 device.

---

## Features

- **API parity with `flash_attn.cute`**: `flash_attn_func`, `flash_attn_varlen_func`, `flash_attn_bwd`, `flash_attn_combine`, `FwdConfig`, `BwdConfig`, `TensorwiseScales`, `BlockSparseTensorsTorch`, `create_block_sparse_tensors`.
- **Precision & Head Dimensions**: BF16, FP16, and native **OCP FP8 E4M3FN** forward (`2×` WMMA peak); symmetric and asymmetric head dims (`64, 72, 80, 96, 128, 192/128 MLA, 256`, multiples of 8 up to 256).
- **Attention Variants**: MHA / GQA / MQA (with `pack_gqa`), bottom-right causal cross-attention, sliding window `(left, right)`, `softcap`, `learnable_sink`, `return_lse`, packed ragged varlen (`cu_seqlens_q/k`, `seqused_q/k`), and Split-KV decode (`num_splits=0` auto or explicit).
- **FlexAttention Hooks & Block Sparsity**: Python-traced FlyDSL `score_mod`, `score_mod_bwd`, `mask_mod` (with `aux_tensors` / `aux_scalars`), and CSR `block_sparse_tensors`.
- **Full Training Backward Pass**: 3-stage FlyDSL backward (`preprocess` + deterministic zero-atomic two-role `dK/dV` & `dQ` + optional fused atomic 5-GEMM + `postprocess`) wired into PyTorch autograd.
- **Zero Cold-Start Overhead**: Persistent disk AOT ELF/HSACO cache (`~/.cache/fa4_amd/`, overridable via `FA4_AMD_CACHE_DIR`) reloading compiled kernels in **~6 ms** across process restarts, plus `fa4-amd-precompile` CLI.
- **`torch.compile` & HIP Graphs**: Registered `torch.ops.fa4_amd.flash_attn_fwd` / `flash_attn_bwd` / `flash_attn_varlen_fwd` / `flash_attn_varlen_bwd` with `register_fake` and `register_autograd` for zero-graph-break `torch.compile(fullgraph=True)` and `torch.cuda.CUDAGraph` capture/replay.

---

## Installation

Prerequisites:
- Linux x86-64 with an AMD RDNA 4 GPU (`gfx1201` / `gfx1200`) and ROCm runtime (tested on ROCm 10.2 / HIP 7.17).
- Python `>= 3.10` (tested on Python 3.12) with ROCm-enabled PyTorch and FlyDSL installed.

```bash
# Install in editable mode (into your ROCm PyTorch + FlyDSL environment)
pip install --no-build-isolation -e ".[dev]"

# Optional: precompile common LLM & DiT shapes into ~/.cache/fa4_amd
HIP_VISIBLE_DEVICES=0 fa4-amd-precompile --profiles llm dit training
```

---

## Drop-In Usage (`flash_attn.cute` Adapter)

Swap a single import line to migrate existing `flash_attn.cute` inference or training code:

```python
# Before (NVIDIA Blackwell / Hopper CuTe-DSL):
# from flash_attn.cute import flash_attn_func, flash_attn_varlen_func

# After (AMD RDNA 4 FlyDSL):
from fa4_amd import FwdConfig, TensorwiseScales, flash_attn_func, flash_attn_varlen_func
```

### Inference & Training (`torch.compile` + Autograd)

```python
import torch
from fa4_amd import flash_attn_func

# BSHD layout: [batch, seqlen, num_heads, head_dim]
q = torch.randn(2, 2048, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(2, 2048, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(2, 2048, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)

@torch.compile(fullgraph=True)
def attn_block(q, k, v):
    out, _ = flash_attn_func(q, k, v, causal=True)
    return out

out = attn_block(q, k, v)
out.sum().backward()
```

### Split-KV Decode (Auto CU-Aware Splitting) & FP8 E4M3FN

```python
# Auto Split-KV decode (num_splits=0 dynamically targets device CU count)
out_dec, _ = flash_attn_func(q_dec, k_cache, v_cache, causal=True, num_splits=0)

# Native FP8 E4M3FN forward with per-(batch, kv_head) FP32 descales
out_fp8, _ = flash_attn_func(
    q_fp8, k_fp8, v_fp8,
    scales=TensorwiseScales(q_scale, k_scale, v_scale),
    causal=True,
)
```

---

## R9700 (`gfx1201`) Roofline & Comparison Benchmarks

Measured on **AMD Radeon AI PRO R9700** (`gfx1201`, 64 CUs / 32 WGPs, 32 GB GDDR6 @ 640 GB/s, 64 MB L3, 2.35 GHz base clock → **154.0 TFLOP/s BF16/FP16 peak**, **308.0 TFLOP/s FP8 peak**) with interleaved GPU-event timing and 128 MB L3 cache flushes between iterations.

### 1. Forward BF16 Prefill & DiT (`fa4-amd` vs `aiter` FlyDSL Baseline vs PyTorch SDPA AOTriton)

| Workload | Shape (`B, S, Hq/Hkv, D`) | Causal | `fa4-amd` (ms / TF) | `%Peak` | vs `aiter` Base | vs PyTorch SDPA |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `llm-2k-d128` | `2, 2048, 32/32, 128` | Yes | 0.730 ms · **94.1 TF** | 61.1% | **1.08×** | **1.27×** |
| `llm-4k-d128` | `1, 4096, 32/32, 128` | Yes | 1.557 ms · **88.3 TF** | 57.3% | **1.08×** | **1.27×** |
| `llm-8k-d128` | `1, 8192, 16/16, 128` | Yes | 3.029 ms · **90.7 TF** | 58.9% | **1.09×** | **1.23×** |
| `gqa4-4k-d128` | `1, 4096, 32/8, 128` | Yes | 1.541 ms · **89.2 TF** | 57.9% | — | **1.22×** |
| `gqa4-8k-d128` | `1, 8192, 32/8, 128` | Yes | 5.931 ms · **92.7 TF** | 60.2% | — | **1.24×** |
| `llm-2k-d128` | `2, 2048, 32/32, 128` | No | 1.359 ms · **101.2 TF** | 65.7% | **1.06×** | **1.12×** |
| `dit-4k-d128` | `1, 4096, 24/24, 128` | No | 2.851 ms · **72.3 TF** | 47.0% | **1.07×** | **1.15×** |
| `dit-2k-d64` | `1, 2048, 38/38, 64` | No | 0.437 ms · **93.4 TF** | 60.6% | **1.02×** | **1.24×** |

### 2. Native FP8 E4M3FN vs BF16 Forward (Cosine Similarity `>= 0.999` vs FP32)

| Workload | Causal | BF16 (`fa4-amd`) | FP8 (`fa4-amd`) | `%FP8 Peak` | Speedup vs BF16 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `llm-2k-d128` | Yes | 0.639 ms · 107.5 TF | 0.385 ms · **178.4 TF** | 57.9% | **1.66×** |
| `llm-4k-d128` | Yes | 1.314 ms · 104.6 TF | 0.778 ms · **176.6 TF** | 57.3% | **1.69×** |
| `llm-8k-d128` | Yes | 2.879 ms · 95.5 TF | 1.658 ms · **165.8 TF** | 53.8% | **1.74×** |
| `dit-4k-d128` | No | 2.116 ms · 97.4 TF | 1.231 ms · **167.4 TF** | 54.4% | **1.72×** |
| `dit-2k-d64` | No | 0.434 ms · 94.1 TF | 0.267 ms · **152.9 TF** | 49.6% | **1.63×** |
| `gqa4-4k-d128` | Yes | 1.410 ms · 97.5 TF | 0.854 ms · **161.0 TF** | 52.3% | **1.65×** |

### 3. Split-KV LLM Decode (`S_q = 1`, BF16 GQA4) & Extended Modes

| Scenario | Unsplit / Dense | `fa4-amd` Optimized | Speedup | Effective BW / TFLOP/s |
| :--- | :---: | :---: | :---: | :---: |
| Decode `B=1, Hkv=8, Skv=8K` | 0.198 ms | **0.076 ms** | **2.60×** | 440.3 GB/s |
| Decode `B=1, Hkv=8, Skv=16K` | 0.347 ms | **0.128 ms** | **2.72×** | 525.6 GB/s |
| Decode `B=1, Hkv=8, Skv=32K` | 0.684 ms | **0.232 ms** | **2.94×** | **577.8 GB/s** (90.3% peak) |
| Decode `B=1, Hkv=4, Skv=16K` | 0.382 ms | **0.079 ms** | **4.82×** | 424.5 GB/s |
| Block-Sparse Doc (`8×512` @ 4K) | 2.391 ms | **0.270 ms** | **8.84×** | — |
| Asymmetric MLA `192×128` (2K causal) | — | **0.222 ms** | — | **96.9 TF** |

### 4. Training Backward Pass (BF16, `fa4-amd` vs PyTorch SDPA AOTriton)

| Workload | Shape (`B, S, Hq/Hkv, D`) | Causal | PyTorch SDPA | `fa4-amd` (`fa4_auto`) | `%Peak` | Speedup vs SDPA |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `gqa4-2k-d128-c` | `2, 2048, 32/8, 128` | Yes | 3.969 ms · 43.3 TF | 2.343 ms · **73.3 TF** | 47.6% | **1.69×** |
| `gqa4-4k-d128-c` | `1, 4096, 32/8, 128` | Yes | 7.345 ms · 46.8 TF | 4.329 ms · **79.4 TF** | 51.5% | **1.70×** |
| `mha-2k-d128-c` | `2, 2048, 32/32, 128` | Yes | 3.727 ms · 46.1 TF | 2.363 ms · **72.7 TF** | 47.2% | **1.58×** |
| `mha-4k-d128-c` | `1, 4096, 32/32, 128` | Yes | 6.710 ms · 51.2 TF | 4.262 ms · **80.6 TF** | 52.3% | **1.57×** |
| `mha-2k-d128-nc` | `2, 2048, 32/32, 128` | No | 6.306 ms · 54.5 TF | 4.375 ms · **78.5 TF** | 51.0% | **1.44×** |
| `gqa4-2k-d64-c` | `2, 2048, 32/8, 64` | Yes | 1.872 ms · 45.9 TF | 1.218 ms · **70.5 TF** | 45.8% | **1.54×** |

---

## Persistent Disk Cache, Autotuning & Environment Variables

| Env Variable | Default | Purpose |
| :--- | :--- | :--- |
| `FA4_AMD_CACHE_DIR` | `~/.cache/fa4_amd` | Directory for AOT ELF/HSACO kernel cache (`.o` + `.meta.json`). |
| `FA4_AMD_DISABLE_CACHE` | `0` | Set `1` to bypass persistent disk cache reads/writes. |
| `FA4_AMD_TUNING_FILE` | *(unset)* | Path to a versioned JSON tuning table emitted by `bench/autotune_rdna4.py`. |
| `FLYDSL_GPU_ARCH` + `COMPILE_ONLY=1` | *(auto)* | Cross-compile & verify HSACO for another RDNA 4 arch (e.g. `gfx1200`). |

### Running Tests, Benchmarks & Autotuner

```bash
# Fast PR smoke suite (< 60s on warm cache)
HIP_VISIBLE_DEVICES=0 pytest -m "not slow"

# Full exhaustive suite (including randomized soak/fuzz, canary OOB guards, gfx1200 compile check)
HIP_VISIBLE_DEVICES=0 pytest

# Reproduce R9700 benchmarks
HIP_VISIBLE_DEVICES=0 python bench/bench_fwd.py --dtype bf16 --causal --include-gqa
HIP_VISIBLE_DEVICES=0 python bench/bench_phase2.py
HIP_VISIBLE_DEVICES=0 python bench/bench_bwd.py --dtype bf16

# Run RDNA 4 offline autotuner (validates numerical accuracy + zero VGPR spills)
HIP_VISIBLE_DEVICES=0 python bench/autotune_rdna4.py --out tuning_rdna4.json
```

---

## License

- `fa4-amd` is licensed under the **MIT License** (see [LICENSE](LICENSE)).
- The standalone reference baseline kernel [`src/fa4_amd/kernels/fwd_baseline_gfx1201.py`](src/fa4_amd/kernels/fwd_baseline_gfx1201.py) preserves its upstream **Apache-2.0** license header from `aiter` / FlyDSL.
