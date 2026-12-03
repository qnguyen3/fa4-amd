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
- **Attention Variants**: MHA / GQA / MQA (with `pack_gqa`), bottom-right causal cross-attention, sliding window `(left, right)`, `softcap`, `learnable_sink`, `return_lse`, packed ragged varlen (`cu_seqlens_q/k`, `seqused_q/k`), and single-launch atomic-ticket fused Split-KV decode (`num_splits=0` auto or explicit, BF16/FP16 & FP8).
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
| `llm-2k-d128` | `2, 2048, 32/32, 128` | Yes | 0.662 ms · **103.7 TF** | 67.4% | **1.14×** | **1.29×** |
| `llm-4k-d128` | `1, 4096, 32/32, 128` | Yes | 1.377 ms · **99.8 TF** | 64.8% | **1.14×** | **1.28×** |
| `llm-8k-d128` | `1, 8192, 16/16, 128` | Yes | 2.747 ms · **100.1 TF** | 65.0% | **1.15×** | **1.29×** |
| `gqa4-2k-d128` | `2, 2048, 32/8, 128` | Yes | 0.604 ms · **113.9 TF** | 73.9% | — | **1.29×** |
| `gqa4-4k-d128` | `1, 4096, 32/8, 128` | Yes | 1.356 ms · **101.3 TF** | 65.8% | — | **1.28×** |
| `gqa4-8k-d128` | `1, 8192, 32/8, 128` | Yes | 5.528 ms · **99.4 TF** | 64.6% | — | **1.29×** |
| `llm-2k-d128` | `2, 2048, 32/32, 128` | No | 1.324 ms · **103.8 TF** | 67.4% | **1.12×** | **1.19×** |
| `dit-4k-d128` | `1, 4096, 24/24, 128` | No | 2.016 ms · **102.3 TF** | 66.4% | **1.12×** | **1.20×** |
| `dit-2k-d64` | `1, 2048, 38/38, 64` | No | 0.388 ms · **105.2 TF** | 68.3% | **1.04×** | **1.25×** |
| `dit-2k-d64` | `1, 2048, 38/38, 64` | Yes | 0.214 ms · **95.3 TF** | 61.9% | **1.04×** | **1.26×** |

### 2. Native FP8 E4M3FN vs BF16 Forward (Cosine Similarity `>= 0.9997` vs FP32)

| Workload | Causal | BF16 (`fa4-amd`) | FP8 (`fa4-amd`) | `%FP8 Peak` | Speedup vs BF16 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `llm-2k-d128` | Yes | 0.619 ms · 111.0 TF | 0.387 ms · **177.8 TF** | 57.7% | **1.60×** |
| `llm-4k-d128` | Yes | 1.187 ms · 115.8 TF | 0.741 ms · **185.4 TF** | 60.2% | **1.60×** |
| `llm-8k-d128` | Yes | 2.795 ms · 98.3 TF | 1.675 ms · **164.1 TF** | 53.3% | **1.67×** |
| `dit-4k-d128` | No | 2.028 ms · 101.7 TF | 1.245 ms · **165.6 TF** | 53.8% | **1.63×** |
| `dit-2k-d64` | No | 0.409 ms · 99.7 TF | 0.258 ms · **157.8 TF** | 51.2% | **1.58×** |
| `gqa4-4k-d128` | Yes | 1.169 ms · 117.6 TF | 0.748 ms · **183.8 TF** | 59.7% | **1.56×** |

### 3. Single-Launch Fused Split-KV LLM Decode (`S_q = 1`, GQA4) & Extended Modes

| Scenario | Unsplit / Dense | `fa4-amd` Optimized | Speedup | Effective BW / TFLOP/s |
| :--- | :---: | :---: | :---: | :---: |
| BF16 Decode `B=1, Hkv=8, Skv=8K` | 0.159 ms | **0.082 ms** | **1.93×** | 407.7 GB/s |
| BF16 Decode `B=1, Hkv=8, Skv=16K` | 0.298 ms | **0.126 ms** | **2.35×** | 530.9 GB/s |
| BF16 Decode `B=1, Hkv=8, Skv=32K` | 0.583 ms | **0.230 ms** | **2.53×** | **582.5 GB/s** (91.0% peak) |
| BF16 Decode `B=1, Hkv=4, Skv=16K` | 0.301 ms | **0.077 ms** | **3.90×** | 434.7 GB/s |
| BF16 Decode `B=4, Hkv=4, Skv=16K` | 0.304 ms | **0.231 ms** | **1.32×** | **581.7 GB/s** (90.9% peak) |
| FP8 Decode `B=1, Hkv=8, Skv=16K` | — | **0.075 ms** | — | 450.0 GB/s (1.70× vs BF16) |
| FP8 Decode `B=1, Hkv=8, Skv=32K` | — | **0.127 ms** | — | **528.6 GB/s** (1.81× vs BF16) |
| Block-Sparse Doc (`8×512` @ 4K) | 2.444 ms | **0.293 ms** | **8.35×** | — |
| Asymmetric MLA `192×128` (2K causal) | — | **0.202 ms** | — | **106.6 TF** |
| Large Head Dim `D=256` (2K causal) | — | **0.623 ms** | — | **55.2 TF** |

### 4. Training Backward Pass (BF16, `fa4-amd` vs PyTorch SDPA AOTriton)

| Workload | Shape (`B, S, Hq/Hkv, D`) | Causal | PyTorch SDPA | `fa4-amd` (`fa4_auto`) | `%Peak` | Speedup vs SDPA |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `gqa4-2k-d128-c` | `2, 2048, 32/8, 128` | Yes | 3.812 ms · 45.1 TF | 2.247 ms · **76.5 TF** | 49.6% | **1.70×** |
| `gqa4-4k-d128-c` | `1, 4096, 32/8, 128` | Yes | 7.123 ms · 48.2 TF | 4.228 ms · **81.3 TF** | 52.8% | **1.68×** |
| `mha-2k-d128-c` | `2, 2048, 32/32, 128` | Yes | 3.534 ms · 48.6 TF | 2.235 ms · **76.9 TF** | 49.9% | **1.58×** |
| `mha-4k-d128-c` | `1, 4096, 32/32, 128` | Yes | 6.504 ms · 52.8 TF | 4.162 ms · **82.6 TF** | 53.6% | **1.56×** |
| `mha-2k-d128-nc` | `2, 2048, 32/32, 128` | No | 6.102 ms · 56.3 TF | 4.325 ms · **79.5 TF** | 51.6% | **1.41×** |
| `gqa4-2k-d64-c` | `2, 2048, 32/8, 64` | Yes | 1.686 ms · 51.0 TF | 1.148 ms · **74.8 TF** | 48.6% | **1.47×** |

### 5. End-to-End FP8 LLM Prefill & Decode (Stock vs PyTorch SDPA vs FlashAttention-2 vs `fa4-amd`)

![End-to-end LLM speedup vs. stock attention on R9700](bench/llm_e2e/fa4_llm_speedup.png)

Llama-3.2-1B architecture (16 layers, `Hq/Hkv = 32/8`, `D = 64`, random weights), every linear layer FP8 E4M3 W8A8 via `torch._scaled_mm` (identical across backends), batch 1. Only the attention backend changes:

- **Stock**: HF-style eager attention (`repeat_kv` + matmul + mask + FP32 softmax + matmul), BF16; query-chunked in prefill so the `S × S` score matrix fits in 32 GB (unchunked eager runs out of memory at `≥ 32K`).
- **PyTorch SDPA**: `F.scaled_dot_product_attention(enable_gqa=True)`, BF16.
- **FlashAttention-2**: Dao-AILab `flash_attn` ROCm Triton backend (`flash_attn_func` / `flash_attn_with_kvcache`), BF16.
- **`fa4-amd`**: native FP8 E4M3 attention + FP8 KV cache, single-launch fused Split-KV decode (`num_splits=0`).

Prefill = full-context forward; decode = one token at the given context (HIP Graph replay, median of 30 iterations). Tokens/s, with speedup vs stock in parentheses:

| Context | Phase | Stock | PyTorch SDPA | FlashAttention-2 | **`fa4-amd`** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 8K | Prefill | 3,440 (1.00×) | 28,805 (8.37×) | 26,440 (7.69×) | **30,143 (8.76×)** |
| 32K | Prefill | 908 (1.00×) | 17,654 (19.44×) | 14,621 (16.10×) | **21,769 (23.97×)** |
| 64K | Prefill | 439 (1.00×) | 11,400 (25.98×) | 8,916 (20.32×) | **15,550 (35.44×)** |
| 128K | Prefill | 186 (1.00×) | 6,633 (35.63×) | 4,994 (26.83×) | **9,545 (51.27×)** |
| 8K | Decode | 62.8 (1.00×) | 91.7 (1.46×) | 114.4 (1.82×) | **109.0 (1.74×)** |
| 32K | Decode | 26.7 (1.00×) | 44.9 (1.68×) | 89.9 (3.36×) | **100.9 (3.77×)** |
| 64K | Decode | 10.4 (1.00×) | 26.7 (2.56×) | 65.8 (6.31×) | **92.5 (8.87×)** |
| 128K | Decode | 5.4 (1.00×) | 14.7 (2.75×) | 43.0 (8.04×) | **78.6 (14.69×)** |

Notes: Stock, SDPA, and FlashAttention-2 have no FP8 attention path on RDNA 4, so the comparison is each backend's best available path in an FP8 model (part of the `fa4-amd` gain is FP8 vs BF16 attention). At 8K decode the shared non-attention per-token cost (~9 ms of unfused small kernels) dominates, and `fa4-amd`'s extra Q-quantization kernels leave it ~5% behind FlashAttention-2. Last-token logits agree across backends (cosine ≈ 0.993 vs SDPA, identical top-1 on a 2K-token check).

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
