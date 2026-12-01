# Upstream Reference Clones (Read-Only)

These directories are gitignored local clones used purely as read-only references:

- `flash-attention/` (`https://github.com/Dao-AILab/flash-attention.git`)
  - Pinned commit: `a135446e42dc6af8c8e9047d55ec7632dc09dfe9`
  - Key paths: `flash_attn/cute/` (FA4 CuTe-DSL kernels & interface), `tests/cute/`
- `aiter/` (`https://github.com/ROCm/aiter.git`)
  - Pinned commit: `ab549a2bab0dd8c9dfa61b926956b3bdc1599c4b`
  - Key paths:
    - `aiter/ops/flydsl/kernels/fmha_gfx1201/flash_attn_func.py`
    - `aiter/ops/flydsl/kernels/fmha_gfx1201/flash_attn_func_common.py`
    - `aiter/ops/flydsl/fmha_kernels.py`
    - `op_tests/op_benchmarks/flydsl/bench_fmha_gfx1201.py`

## Re-populating from scratch

```bash
git clone --depth 1 https://github.com/Dao-AILab/flash-attention.git ref/flash-attention
git clone --depth 1 https://github.com/ROCm/aiter.git ref/aiter
```
