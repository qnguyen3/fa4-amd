# fa4-amd

**FlashAttention-4 for AMD RDNA 4 GPUs (`gfx1201` & `gfx1200`) and the RDNA 3.5 Strix Halo APU (`gfx1151`), built with FlyDSL.**

`fa4-amd` is a drop-in, `flash_attn.cute`-compatible FlashAttention-4 implementation targeting AMD RDNA 4 wave32 WMMA hardware (`16×16×16` BF16 / FP16 / FP8 E4M3FN, 64 KB LDS/WG, `V#` OOB-safe buffer descriptors). It covers full LLM inference, DiT diffusion, and training forward + backward passes, with persistent disk AOT caching (`< 10 ms` warm startup), `torch.compile(fullgraph=True)` custom ops, HIP Graph capture/replay, and multi-SKU RDNA 4 autotuning.

On **Strix Halo** (AMD Ryzen AI Max+ 395, Radeon 8060S, `gfx1151`), a dedicated RDNA 3.5 kernel (`src/fa4_amd/kernels/fwd_fa4_gfx1151.py`) runs the **BF16 / FP16 forward pass**, including prefill, GQA, and split-KV decode. It is selected automatically. See [Strix Halo (`gfx1151`) Support & Benchmarks](#strix-halo-gfx1151-support--benchmarks) for what is covered and measured.

---

## Hardware Support Matrix

| Architecture | Representative GPUs | CUs / L3 | Status |
| :--- | :--- | :--- | :--- |
| `gfx1201` (Full Die) | **Radeon AI PRO R9700 (32 GB)**, RX 9070 XT (16 GB) | 64 CUs · 64 MB L3 | **Hardware-verified & autotuned** |
| `gfx1201` (Cut Die) | Radeon RX 9070 (16 GB) | 56 CUs · 64 MB L3 | Dynamic CU-count scaling (`get_device_num_cus`) |
| `gfx1200` (Navi 44) | Radeon RX 9060 XT (16 GB / 8 GB) | 32 CUs · 32 MB L3 | **Compile-verified (zero VGPR spills)** & heuristic-tuned |
| `gfx1151` (Strix Halo, RDNA 3.5 APU) | Ryzen AI Max+ 395 · **Radeon 8060S** (up to 128 GB unified LPDDR5X) | 40 CUs · 32 MB MALL | **Hardware-verified, BF16/FP16 forward only** (265/265 forward tests, zero VGPR spills incl. `D=256`). No FP8: RDNA 3.5 has no FP8 WMMA. Backward not yet verified. |
| `gfx1150`, `gfx1100`–`gfx1103` (RDNA 3 / 3.5) | Strix Point, RX 7000 series, Radeon 780M | — | Accepted by dispatch (uses the `gfx1151` kernel path); **untested** |

> **Dual-GPU workstations (dGPU + iGPU):** If your host also exposes an integrated GPU (e.g. `gfx1103` Radeon 780M), pin `HIP_VISIBLE_DEVICES=0` so PyTorch and FlyDSL target the discrete RDNA 4 GPU. RDNA 3 iGPUs are now accepted by dispatch (untested), so `fa4-amd` no longer refuses them; pin the device explicitly. `fa4-amd` fails fast with a clear error on any GPU outside the supported list (e.g. CDNA, RDNA 2).
>
> **Strix Halo:** the Radeon 8060S is the only GPU on the host, so no pinning is needed (`HIP_VISIBLE_DEVICES=0` is harmless).

---

## Features

- **API parity with `flash_attn.cute`**: `flash_attn_func`, `flash_attn_varlen_func`, `flash_attn_bwd`, `flash_attn_combine`, `FwdConfig`, `BwdConfig`, `TensorwiseScales`, `BlockSparseTensorsTorch`, `create_block_sparse_tensors`.
- **Precision & Head Dimensions**: BF16, FP16, and native **OCP FP8 E4M3FN** forward (`2×` WMMA peak); symmetric and asymmetric head dims (`64, 72, 80, 96, 128, 192/128 MLA, 256`, multiples of 8 up to 256).
- **Attention Variants**: MHA / GQA / MQA (with `pack_gqa`), bottom-right causal cross-attention, sliding window `(left, right)`, `softcap`, `learnable_sink`, `return_lse`, packed ragged varlen (`cu_seqlens_q/k`, `seqused_q/k`), and single-launch atomic-ticket fused Split-KV decode (`num_splits=0` auto or explicit, BF16/FP16 & FP8).
- **FlexAttention Hooks & Block Sparsity**: Python-traced FlyDSL `score_mod`, `score_mod_bwd`, `mask_mod` (with `aux_tensors` / `aux_scalars`), and CSR `block_sparse_tensors`.
- **Full Training Backward Pass**: 3-stage FlyDSL backward (`preprocess` + deterministic zero-atomic two-role `dK/dV` & `dQ` + optional fused atomic 5-GEMM + `postprocess`) wired into PyTorch autograd.
- **Zero Cold-Start Overhead**: Persistent disk AOT ELF/HSACO cache (`~/.cache/fa4_amd/`, overridable via `FA4_AMD_CACHE_DIR`) reloading compiled kernels in **~6 ms** across process restarts, plus `fa4-amd-precompile` CLI.
- **`torch.compile` & HIP Graphs**: Registered `torch.ops.fa4_amd.flash_attn_fwd` / `flash_attn_bwd` / `flash_attn_varlen_fwd` / `flash_attn_varlen_bwd` with `register_fake` and `register_autograd` for zero-graph-break `torch.compile(fullgraph=True)` and `torch.cuda.CUDAGraph` capture/replay.
- **Strix Halo (`gfx1151`) forward kernel**: RDNA 3.5 `v16` WMMA fragment packing, `Q_IN_LDS` for `D_qk > 128`, so `D=256` (e.g. Qwen4-35B-A3B) runs at `BM=64, BN=32` with zero spills, and a GFX11 `vscnt` release fence before the LDS barrier in the fused split-KV combine. `BM=128` (8 waves) tiles for `D ≤ 128`, `pack_gqa` up to `seqlen_q ≤ 1024`, and the CU count is read from the device (40 on the Radeon 8060S).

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

### Strix Halo (`gfx1151`) Setup

The package and install command are the same; Strix Halo needs a ROCm / PyTorch build that includes `gfx1151`, plus a few host settings.

**Tested stack:** PyTorch `2.16.0a0+rocm10.3.0` nightly (HIP `7.18`), FlyDSL `0.5.5`, Python `3.12`, Ubuntu 24.04, ROCm `10.1` host runtime. Use a PyTorch wheel or container built for `gfx1151` (e.g. a TheRock nightly). Stock `gfx110x`/`gfx120x` wheels do not include `gfx1151` code objects.

1. **Give the GPU enough unified memory.** Strix Halo has no dedicated VRAM; PyTorch allocates from GTT. The tested host boots with these kernel parameters, sized for a 128 GB machine:
   ```text
   amdgpu.gttsize=131072 ttm.pages_limit=31457280 amdgpu.cwsr_enable=0
   ```
   `gttsize` is in MiB (128 GiB). `ttm.pages_limit` is in 4 KiB pages (120 GiB). Scale both to your RAM. `amdgpu.cwsr_enable=0` is what the tested host uses; it is not known to be required by `fa4-amd`.

2. **Container access (optional).** If you run PyTorch in a container, pass the GPU devices and the render group:
   ```bash
   docker run --rm -it \
     --device=/dev/kfd --device=/dev/dri \
     --group-add "$(stat -c '%g' /dev/kfd)" --ipc=host \
     -v "$PWD:/workspace/fa4-amd" -w /workspace/fa4-amd \
     <your-gfx1151-pytorch-image> bash
   ```

3. **Install** inside that environment exactly as above (`pip install --no-build-isolation -e ".[dev]"`). Check the arch is detected:
   ```bash
   python -c "import torch, fa4_amd; print(torch.cuda.get_device_properties(0).gcnArchName, fa4_amd.is_supported_fa4_arch('gfx1151'))"
   # -> gfx1151 True   (the arch name may carry a feature suffix such as :xnack-)
   ```

4. **Precompile.** The CLI works on `gfx1151`. It builds the `llm` and `dit` profiles in BF16/FP16 forward form and skips the specs Strix Halo cannot run: FP8 specs (no FP8 WMMA on RDNA 3.5) and `backward=True` specs (the backward pass is not verified there). Each skipped spec prints one `skip` line with its reason. The run still exits 0, and the summary reports the count as `skipped_shapes`:
   ```bash
   HIP_VISIBLE_DEVICES=0 fa4-amd-precompile --profiles llm dit
   # the training profile is all backward, so on gfx1151 it compiles nothing
   ```
   The `training` profile builds nothing on `gfx1151`, since every entry is a backward pass. Use the Python API for a custom list of BF16/FP16 forward shapes:
   ```python
   from fa4_amd import precompile_shapes
   precompile_shapes([
       {"dtype": "bf16", "head_dim": 128, "group_size": 4, "causal": True, "seqlen_q": 2048, "seqlen_kv": 2048},
       {"dtype": "bf16", "head_dim": 128, "group_size": 4, "causal": True, "seqlen_q": 1, "seqlen_kv": 8192, "num_splits": 0},
       {"dtype": "bf16", "head_dim": 256, "group_size": 8, "causal": True, "seqlen_q": 2048, "seqlen_kv": 2048},
   ])
   ```
   To cross-compile for `gfx1151` from another machine, run the same CLI with `--arch gfx1151` (it sets `FLYDSL_GPU_ARCH` and `COMPILE_ONLY=1`), or run the Python script above with those two variables set. The same skip rule applies.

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

### On Strix Halo (`gfx1151`)

The import and API are the same; the `gfx1151` kernel is picked automatically from the device arch. Keep to BF16/FP16 inference:

```python
import torch
from fa4_amd import flash_attn_func

# Qwen4-style GQA, D=256 (Q_IN_LDS is enabled automatically for D_qk > 128)
q = torch.randn(1, 4096, 16, 256, device="cuda", dtype=torch.bfloat16)
k = torch.randn(1, 4096, 2, 256, device="cuda", dtype=torch.bfloat16)
v = torch.randn(1, 4096, 2, 256, device="cuda", dtype=torch.bfloat16)
out, _ = flash_attn_func(q, k, v, causal=True)

# Split-KV decode works the same way
out_dec, _ = flash_attn_func(q[:, -1:], k, v, causal=True, num_splits=0)
```

- Passing FP8 tensors with `scales=` raises `NotImplementedError` on `gfx1151`.
- `flash_attn_bwd` and autograd still dispatch to the RDNA 4 backward kernels and are **not verified** on `gfx1151`. Use `fa4-amd` for inference there.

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

## Strix Halo (`gfx1151`) Support & Benchmarks

Hardware: **AMD Ryzen AI Max+ 395** with integrated **Radeon 8060S** (`gfx1151`, RDNA 3.5, 40 CUs / 20 WGPs, 32 MB MALL, 256-bit LPDDR5X-8000 unified memory). Ceilings:
- **~59 TFLOP/s BF16/FP16** WMMA peak at 2.9 GHz, ~44 TFLOP/s sustained at the 85 W power limit.
- **256 GB/s** spec memory bandwidth, ~228 GB/s measured.

### What is covered on `gfx1151`

| Area | Status |
| :--- | :--- |
| BF16 / FP16 forward: MHA, GQA/MQA, `pack_gqa`, causal & cross-attention, custom `softmax_scale` | ✅ verified |
| Sliding window, `softcap`, `learnable_sink`, `return_lse`, non-contiguous / transposed views | ✅ verified |
| Packed varlen (`cu_seqlens`, `seqused`), FlexAttention `score_mod` / `mask_mod`, CSR block sparsity | ✅ verified |
| Single-launch split-KV decode + standalone `flash_attn_combine` | ✅ verified |
| Large & asymmetric head dims, incl. `D=256` with zero VGPR spills (`Q_IN_LDS`) | ✅ verified |
| Adversarial / regression cases, thread-safe dispatch, in-process kernel cache reuse | ✅ verified |
| HIP Graph capture/replay of the decode step | ✅ verified in `bench/bench_gfx1151.py`: all 18 end-to-end cells decode with `hip_graph`, and replayed logits match eager exactly (cosine 1.000000, max diff 0) |
| AOT precompile (`fa4-amd-precompile --profiles llm dit`) | ✅ verified: compiles the forward BF16/FP16 shapes and skips the FP8 and backward specs with a message (`tests/test_precompile_filter.py`) |
| `torch.compile(fullgraph=True)`, persistent disk cache reuse across restarts | ⚠️ not verified (`tests/test_phase4.py` requires RDNA 4 and skips on `gfx1151`) |
| FP8 E4M3FN forward | ❌ not supported (no FP8 WMMA on RDNA 3.5; raises `NotImplementedError`) |
| Backward pass / training | ⚠️ not verified (dispatches to the RDNA 4 kernels) |
| Autotuner (`bench/autotune_rdna4.py`) | ⚠️ RDNA 4 only; `gfx1151` uses the built-in heuristic tiles |

**Tests:** `tests/test_fwd.py` + `tests/test_fwd_phase2.py` give **265 / 265 passing** (all non-FP8 forward tests) on the Radeon 8060S.

### Benchmarks on `gfx1151`

Measured with `bench/bench_gfx1151.py` (see [Reproducing](#reproducing-the-strix-halo-benchmarks)) on a Ryzen AI Max+ 395 / Radeon 8060S, 128 GB, inside `strix-halo/torch-base` (PyTorch 2.16.0a0+rocm10.3.0, HIP 7.18). Every number is a median over GPU-event timings with a 128 MB buffer zeroed between iterations (larger than the 32 MB MALL), so the KV cache is not served from cache. The baseline is PyTorch `scaled_dot_product_attention` on the same GPU; its backend was probed as `FLASH_ATTENTION` (AOTriton) in every attention cell.

#### End-to-end LLM: read (prefill) and write (decode) tokens/s

A Llama-architecture decoder at the real Llama-3.2-1B and Llama-3.1-8B shapes (random BF16 weights, batch 1). Only the attention backend changes between columns. **Read** is one full prefill of the whole context. **Write** is one decode step with that many tokens already in the KV cache, replayed through a HIP Graph.

PyTorch SDPA has two ways to run grouped-query attention, and neither is faster everywhere on this ROCm build. Native `enable_gqa=True` is faster for decode. Expanding K/V to all query heads first is much faster for long prefill: at 8B 64K, native GQA reads at only 111 tok/s against 823 tok/s expanded. Each SDPA cell below shows the **faster** of the two, so the speedups are against SDPA's best.

| Model | Context | Read tok/s, `fa4-amd` | Read tok/s, best SDPA | Read speedup | Write tok/s, `fa4-amd` | Write tok/s, best SDPA | Write speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-3.2-1B | 2K | **10,101** | 9,838 (native) | 1.03× | **60.3** | 56.3 (native) | 1.07× |
| Llama-3.2-1B | 8K | **9,406** | 8,537 (native) | 1.10× | **57.2** | 46.2 (native) | 1.24× |
| Llama-3.2-1B | 32K | **6,462** | 5,351 (expanded) | 1.21× | **48.1** | 26.8 (native) | 1.79× |
| Llama-3.2-1B | 64K | **4,502** | 3,523 (expanded) | 1.28× | **39.8** | 17.5 (native) | 2.28× |
| Llama-3.2-1B | 128K | **2,801** | 1,996 (expanded) | 1.40× | **29.2** | 10.5 (native) | 2.78× |
| Llama-3.1-8B | 2K | **1,803** | 1,700 (native) | 1.06× | **13.5** | 13.0 (native) | 1.04× |
| Llama-3.1-8B | 8K | **1,721** | 1,590 (expanded) | 1.08× | **12.9** | 11.7 (native) | 1.11× |
| Llama-3.1-8B | 32K | **1,306** | 1,143 (expanded) | 1.14× | **11.0** | 8.1 (native) | 1.37× |
| Llama-3.1-8B | 64K | **986** | 823 (expanded) | 1.20× | **9.2** | 5.8 (native) | 1.60× |

The gain grows with context because attention's share of the step grows. At 2K the 8B model is bound by its weight-streaming matmuls (~16 GB per token at ~228 GB/s), and attention is a small part of the step. The `fa4-amd` numbers are stable: two separate full runs agree within 1.6%. The expanded-SDPA numbers come from the earlier of those two runs, on the same machine and software.

**Accuracy.** For each cell, the first decode step's logits match between SDPA and `fa4-amd` on the top-1 token in 18 of 18 cells (cosine ≥ 0.9986). The last-token prefill logits match on top-1 in 8 of 9 model/context pairs. The exception is 8B at 64K: the two backends rank the same two tokens in opposite order, and the gap is 0.031 logits, a near-tie in BF16. The next decode step there agrees with a top-2 gap of 0.91.

#### Attention-only prefill (BF16 forward)

Native-GQA SDPA was as fast as or faster than expanded K/V on every attention-only prefill shape, so SDPA here runs native (`enable_gqa=True`) for grouped cases.

| Shape (`B=1`) | `fa4-amd` ms | TFLOP/s | % of 59.4 TF peak | SDPA ms | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MHA 32 heads, D=128, 2K causal | 1.28 | 26.9 | 45% | 1.83 | 1.43× |
| MHA 32 heads, D=128, 4K causal | 5.22 | 26.3 | 44% | 5.88 | 1.13× |
| MHA 32 heads, D=128, 8K causal | 22.81 | 24.1 | 41% | 21.33 | 0.94× |
| GQA 32/8, D=128, 2K causal | 1.16 | 29.5 | 50% | 1.72 | 1.48× |
| GQA 32/8, D=128, 4K causal | 3.89 | 35.3 | 59% | 5.67 | 1.46× |
| GQA 32/8, D=128, 8K causal | 14.72 | **37.3** | **63%** | 20.86 | 1.42× |
| MHA 32 heads, D=128, 2K non-causal | 2.83 | 24.3 | 41% | 2.53 | 0.90× |
| DiT 24 heads, D=128, 4K | 6.12 | 33.7 | 57% | 7.16 | 1.17× |
| DiT 38 heads, D=64, 2K | 1.18 | 34.6 | 58% | 1.55 | 1.32× |
| Qwen-style GQA 16/2, D=256, 2K causal | 1.69 | 20.3 | 34% | 2.74 | 1.62× |
| Qwen-style GQA 16/2, D=256, 8K causal | 22.26 | 24.7 | 42% | 38.25 | 1.72× |

`fa4-amd` is fastest on GQA and on `D=256`. For full-MHA causal at 8K and non-causal 2K, SDPA's AOTriton kernel is faster (0.94× and 0.90×). The best case, GQA at 8K, reaches 37.3 TFLOP/s, about 85% of the ~44 TFLOP/s the chip sustains at its power limit. The output error against an FP32 reference matches SDPA's in every cell (cosine 0.999997 or better).

#### Split-KV decode (`S_q = 1`, BF16)

GB/s counts each unique K/V byte once, against ~228 GB/s measured and 256 GB/s spec. `num_splits=0` is the automatic, CU-aware split count.

| Shape | KV length | `fa4-amd` ms | GB/s | % of 228 GB/s | vs `num_splits=1` | vs SDPA (native GQA) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| B=1, Hq/Hkv 32/8, D=128 | 8K | 0.316 | 106 | 47% | 0.97× | 1.42× |
| B=1, Hq/Hkv 32/8, D=128 | 16K | 0.454 | 148 | 65% | 1.16× | 1.83× |
| B=1, Hq/Hkv 32/8, D=128 | 32K | 0.726 | 185 | 81% | 1.35× | 2.19× |
| B=1, Hq/Hkv 32/8, D=128 | 64K | 1.271 | **211** | **93%** | 1.62× | 2.45× |
| B=4, Hq/Hkv 16/4, D=128 | 16K | 0.779 | 172 | 76% | 0.94× | 1.45× |
| B=1, Hq/Hkv 16/2, D=256 | 32K | 0.478 | 140 | 62% | 9.88× | 6.58× |

The decode kernel reaches 93% of measured memory bandwidth at 64K. Splitting matters most when there are few KV heads: with 2 KV heads at `D=256`, a single split leaves most of the 40 CUs idle, and the auto split is 9.9× faster. At 8K, and at B=4 16K, the split adds a little overhead (0.97× and 0.94×). Accuracy against FP32 matches SDPA in every cell.

#### Reproducing the Strix Halo benchmarks

```bash
# Inside the container from "Strix Halo (gfx1151) Setup", from the repo root:
python3 bench/bench_gfx1151.py --selftest                       # offline check of the report writer (no GPU)
python3 bench/bench_gfx1151.py --quick --out bench/results/smoke      # ~1 minute smoke run
python3 bench/bench_gfx1151.py --sections 1,2 --out bench/results/attn   # attention tables (~1 minute)
python3 bench/bench_gfx1151.py --sections 3 --iters 10 --decode-iters 30 --out bench/results/e2e   # end to end (~5 h)
```

Each run writes `PREFIX.json` (raw data, environment, the SDPA backend and GQA mode of every cell) and `PREFIX.md` (these tables). An OOM or failing cell is recorded with its error and the run continues. Most of the ~5 hours of the end-to-end run is the native-GQA SDPA baseline at long context: 8B 64K takes ~10 minutes per prefill. `fa4-amd` alone finishes much sooner. The 1B model at 128K peaks at ~12 GiB of GPU memory and the 8B model at 64K at ~23 GiB.
---

## Persistent Disk Cache, Autotuning & Environment Variables

| Env Variable | Default | Purpose |
| :--- | :--- | :--- |
| `FA4_AMD_CACHE_DIR` | `~/.cache/fa4_amd` | Directory for AOT ELF/HSACO kernel cache (`.o` + `.meta.json`). |
| `FA4_AMD_DISABLE_CACHE` | `0` | Set `1` to bypass persistent disk cache reads/writes. |
| `FA4_AMD_TUNING_FILE` | *(unset)* | Path to a versioned JSON tuning table emitted by `bench/autotune_rdna4.py`. |
| `FLYDSL_GPU_ARCH` + `COMPILE_ONLY=1` | *(auto)* | Cross-compile & verify HSACO for another supported arch (e.g. `gfx1200`, `gfx1151`). |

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

# Strix Halo (gfx1151): the forward suites (265 tests; FP8 cases are not applicable)
pytest tests/test_fwd.py tests/test_fwd_phase2.py -q
```

On `gfx1151`, run only the forward suites. `tests/test_bwd.py` covers the backward pass, which is not verified there. `tests/test_phase4.py` (`torch.compile`, HIP Graphs, persistent cache, autotune) skips itself on non-RDNA 4 GPUs.

---

## License

- `fa4-amd` is licensed under the **MIT License** (see [LICENSE](LICENSE)).
- The standalone reference baseline kernel [`src/fa4_amd/kernels/fwd_baseline_gfx1201.py`](src/fa4_amd/kernels/fwd_baseline_gfx1201.py) preserves its upstream **Apache-2.0** license header from `aiter` / FlyDSL.
