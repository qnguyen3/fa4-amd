"""Phase 2 correctness tests for ``fa4_amd`` on AMD RDNA 4 (gfx1201).

Covers:
  1. ``flash_attn_varlen_func`` (packed THD, padded + seqused, zero-length seqs, GQA, sink)
  2. FlexAttention hooks (``score_mod``, ``mask_mod``, ``aux_tensors``, ``aux_scalars``,
     ``block_sparse_tensors`` with full + mask blocks)
  3. Split-KV decode (``num_splits > 1``, auto ``num_splits = 0``, ``flash_attn_combine``,
     NaN-poisoned empty-split + learnable_sink regression)
  4. Native ``gfx1201`` FP8 E4M3FN forward + ``TensorwiseScales`` (cosine >= 0.999 vs FP32)
  5. Large (``D=256``) and asymmetric (``D_qk != D_v``, e.g. MLA ``192/128``, plus
     ``64, 72, 80, 96, 128, 192, 256``) head dimensions
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

try:
    from tests.test_fwd import (  # noqa: E402
        _get_active_fa4_fwd_cache,
        _require_fa4_gpu,
        _require_gfx1201,
        assert_close_fa4,
        assert_lse_close,
        eager_attention_reference,
    )
except ImportError:
    from test_fwd import (  # type: ignore[no-redef]  # noqa: E402
        _get_active_fa4_fwd_cache,
        _require_fa4_gpu,
        _require_gfx1201,
        assert_close_fa4,
        assert_lse_close,
        eager_attention_reference,
    )


def _eager_asym_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
    window_size: tuple[int | None, int | None] = (None, None),
    softcap: float = 0.0,
    learnable_sink: torch.Tensor | None = None,
    compute_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference supporting asymmetric ``D_qk != D_v``."""
    b, sq, hq, d_qk = q.shape
    _, sk, hkv, _ = k.shape
    group = hq // hkv
    scale = (1.0 / math.sqrt(d_qk)) if softmax_scale is None else float(softmax_scale)

    qf = q.to(compute_dtype).transpose(1, 2)
    kf = k.to(compute_dtype).transpose(1, 2)
    vf = v.to(compute_dtype).transpose(1, 2)
    if group > 1:
        kf = kf.repeat_interleave(group, dim=1)
        vf = vf.repeat_interleave(group, dim=1)

    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)

    w_left, w_right = window_size
    if w_left is not None and w_left < 0:
        w_left = None
    if w_right is not None and w_right < 0:
        w_right = None
    if causal:
        w_right = 0 if w_right is None else min(w_right, 0)

    if w_left is not None or w_right is not None:
        qi = torch.arange(sq, device=q.device)[:, None]
        ki = torch.arange(sk, device=q.device)[None, :]
        diag = qi + (sk - sq)
        mask = torch.zeros((sq, sk), dtype=torch.bool, device=q.device)
        if w_right is not None:
            mask |= ki > (diag + w_right)
        if w_left is not None:
            mask |= ki < (diag - w_left)
        scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))

    scores_f32 = scores.float()
    if learnable_sink is not None:
        sink = learnable_sink.float().view(1, hq, 1, 1).expand(b, hq, sq, 1)
        scores_aug = torch.cat([scores_f32, sink], dim=-1)
        lse = torch.logsumexp(scores_aug, dim=-1)
        probs = torch.nan_to_num(torch.softmax(scores_aug, dim=-1)[..., :-1], nan=0.0)
    else:
        lse = torch.logsumexp(scores_f32, dim=-1)
        probs = torch.nan_to_num(torch.softmax(scores_f32, dim=-1), nan=0.0)

    out = torch.matmul(probs.to(compute_dtype), vf).transpose(1, 2).contiguous()
    return out, lse


def _quant_fp8_per_bh(x: torch.Tensor, num_heads_kv: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 4D BSHD tensor to OCP FP8 E4M3FN with per-(batch, kv_head) FP32 descales."""
    b, s, h, d = x.shape
    g = h // num_heads_kv
    xg = x.float().view(b, s, num_heads_kv, g, d)
    amax = xg.abs().amax(dim=(1, 3, 4)).clamp(min=1e-6)
    descale = (amax / 448.0).float()
    x_q = (
        (xg / descale[:, None, :, None, None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(b, s, h, d)
    )
    return x_q, descale


def _dequant_fp8(x8: torch.Tensor, descale: torch.Tensor | None, num_heads_kv: int) -> torch.Tensor:
    xf = x8.float()
    if descale is None:
        return xf
    if descale.dim() == 0 or descale.numel() == 1:
        return xf * descale.float()
    g = x8.shape[2] // num_heads_kv
    s = descale.float()
    if s.shape[0] == 1 and x8.shape[0] > 1:
        s = s.expand(x8.shape[0], s.shape[1])
    if s.shape[1] == 1 and num_heads_kv > 1:
        s = s.expand(s.shape[0], num_heads_kv)
    s_exp = s.repeat_interleave(g, dim=1)
    return xf * s_exp[:, None, :, None]


def _assert_fp8_close(
    out: torch.Tensor,
    ref_fp32: torch.Tensor,
    *,
    min_cosine: float = 0.999,
) -> None:
    assert out.shape == ref_fp32.shape
    assert torch.isfinite(out).all(), "FP8 output contains NaN or Inf"
    out_rows = out.float().reshape(-1, out.shape[-1])
    ref_rows = ref_fp32.float().reshape(-1, ref_fp32.shape[-1])
    empty = ref_rows.norm(dim=1) <= 1e-6
    if empty.any():
        assert out_rows[empty].abs().max().item() == 0.0
    non_empty = ~empty
    if non_empty.any():
        cos = F.cosine_similarity(out_rows[non_empty], ref_rows[non_empty], dim=1)
        min_cos = cos.min().item()
        assert min_cos >= min_cosine, f"FP8 worst-row cosine {min_cos:.6f} < {min_cosine}"


# ===========================================================================
# 1. Variable-Length / Packed Sequences (flash_attn_varlen_func)
# ===========================================================================


@pytest.mark.fa4
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("pack_gqa", [False, True])
def test_phase2_varlen_thd_ragged_and_zero_len(
    dtype: torch.dtype,
    causal: bool,
    head_dim: int,
    pack_gqa: bool,
) -> None:
    """Validate packed THD varlen with ragged batches, zero-len Q/K, GQA, and sink."""
    from fa4_amd import flash_attn_varlen_func

    device = _require_fa4_gpu()
    torch.manual_seed(101)
    qlens = [137, 0, 1, 259, 64, 19]
    klens = [191, 45, 73, 128, 0, 19]
    cu_q = torch.tensor([0] + [sum(qlens[: i + 1]) for i in range(len(qlens))], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0] + [sum(klens[: i + 1]) for i in range(len(klens))], dtype=torch.int32, device=device)

    hq, hkv = 8, 2
    q = torch.randn(sum(qlens), hq, head_dim, device=device, dtype=dtype)
    k = torch.randn(sum(klens), hkv, head_dim, device=device, dtype=dtype)
    v = torch.randn(sum(klens), hkv, head_dim, device=device, dtype=dtype)
    sink = torch.linspace(-1.5, 2.5, hq, device=device, dtype=torch.float32)

    out, lse = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max(qlens),
        max_seqlen_k=max(klens),
        causal=causal,
        learnable_sink=sink,
        pack_gqa=pack_gqa,
        return_lse=True,
    )
    assert out.shape == q.shape
    assert lse is not None and lse.shape == (hq, sum(qlens))

    for b, (sq, sk) in enumerate(zip(qlens, klens)):
        if sq == 0:
            continue
        qs, qe = cu_q[b].item(), cu_q[b + 1].item()
        ks, ke = cu_k[b].item(), cu_k[b + 1].item()
        if sk == 0:
            assert (out[qs:qe] == 0).all()
            torch.testing.assert_close(
                lse[:, qs:qe], sink[:, None].expand(hq, sq), atol=1e-3, rtol=0
            )
            continue
        ref_fp32, lse_ref = eager_attention_reference(
            q[qs:qe][None], k[ks:ke][None], v[ks:ke][None], causal=causal, learnable_sink=sink
        )
        ref_lp, _ = eager_attention_reference(
            q[qs:qe][None],
            k[ks:ke][None],
            v[ks:ke][None],
            causal=causal,
            learnable_sink=sink,
            compute_dtype=dtype,
        )
        assert_close_fa4(out[qs:qe][None], ref_fp32, ref_lp, dtype=dtype)
        assert_lse_close(lse[:, qs:qe][None], lse_ref, dtype=dtype)


@pytest.mark.fa4
def test_phase2_varlen_seqused_nan_isolation_and_empty_total() -> None:
    """Verify seqused_q/k NaN tail isolation, mixed 3D Q + 4D KV, and total_q == 0."""
    from fa4_amd import flash_attn_varlen_func

    device = _require_fa4_gpu()
    torch.manual_seed(102)
    dtype = torch.bfloat16
    b, sq_max, sk_max, hq, hkv, d = 3, 64, 256, 8, 2, 128

    # 4D padded K/V with NaN beyond seqused_k[b]; batch 1 has seqused_k == 0.
    k = torch.full((b, sk_max, hkv, d), float("nan"), device=device, dtype=dtype)
    v = torch.full((b, sk_max, hkv, d), float("nan"), device=device, dtype=dtype)
    su_k = torch.tensor([143, 0, 211], dtype=torch.int32, device=device)
    for bi in range(b):
        sk = su_k[bi].item()
        if sk > 0:
            k[bi, :sk] = torch.randn(sk, hkv, d, device=device, dtype=dtype)
            v[bi, :sk] = torch.randn(sk, hkv, d, device=device, dtype=dtype)

    # Packed 3D Q (cu_seqlens_q) paired with 4D padded KV + seqused_k + Split-KV.
    qlens = [17, 5, 33]
    cu_q = torch.tensor([0, 17, 22, 55], dtype=torch.int32, device=device)
    q = torch.randn(sum(qlens), hq, d, device=device, dtype=dtype)

    out, lse = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_q,
        seqused_k=su_k,
        max_seqlen_q=max(qlens),
        causal=True,
        num_splits=3,
        return_lse=True,
    )
    assert lse is not None
    for bi, sq in enumerate(qlens):
        qs, qe = cu_q[bi].item(), cu_q[bi + 1].item()
        sk = su_k[bi].item()
        if sk == 0:
            assert (out[qs:qe] == 0).all()
            assert torch.isneginf(lse[:, qs:qe]).all()
        else:
            ref, lref = eager_attention_reference(
                q[qs:qe][None], k[bi : bi + 1, :sk], v[bi : bi + 1, :sk], causal=True
            )
            rlp, _ = eager_attention_reference(
                q[qs:qe][None],
                k[bi : bi + 1, :sk],
                v[bi : bi + 1, :sk],
                causal=True,
                compute_dtype=dtype,
            )
            assert_close_fa4(out[qs:qe][None], ref, rlp, dtype=dtype)
            assert_lse_close(lse[:, qs:qe][None], lref, dtype=dtype)

    # All-empty packed batch (total_q == 0) must return empty tensors without crashing.
    q0 = torch.empty((0, hq, d), device=device, dtype=dtype)
    k0 = torch.empty((0, hkv, d), device=device, dtype=dtype)
    v0 = torch.empty((0, hkv, d), device=device, dtype=dtype)
    cu0 = torch.zeros(3, dtype=torch.int32, device=device)
    out0, lse0 = flash_attn_varlen_func(q0, k0, v0, cu_seqlens_q=cu0, cu_seqlens_k=cu0, return_lse=True)
    assert out0.shape == (0, hq, d)
    assert lse0 is not None and lse0.shape == (hq, 0)


# ===========================================================================
# 2. FlexAttention Hooks (score_mod, mask_mod, aux_tensors/scalars, block_sparse)
# ===========================================================================


@pytest.mark.fa4
def test_phase2_flex_score_mod_alibi_relbias_softcap() -> None:
    """Validate canonical FA4 score_mods: ALiBi, relative bias table, softcap with aux_scalars."""
    import flydsl.expr as fx

    from fa4_amd import flash_attn_func

    device = _require_fa4_gpu()
    fwd_cache = _get_active_fa4_fwd_cache()
    torch.manual_seed(201)
    dtype = torch.bfloat16
    b, sq, sk, hq, hkv, d = 2, 193, 211, 8, 2, 128
    q = torch.randn(b, sq, hq, d, device=device, dtype=dtype)
    k = torch.randn(b, sk, hkv, d, device=device, dtype=dtype)
    v = torch.randn(b, sk, hkv, d, device=device, dtype=dtype)

    # (A) ALiBi via per-head slope aux_tensor
    slopes = torch.pow(2.0, -torch.arange(1, hq + 1, device=device, dtype=torch.float32) * 0.5)

    def score_mod_alibi(score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        slope = aux_tensors[0][h_idx]
        diff = q_idx - kv_idx
        abs_diff = (diff >= fx.Int32(0)).select(diff, fx.Int32(0) - diff).to(fx.Float32)
        return score - slope * abs_diff

    out_a, lse_a = flash_attn_func(
        q, k, v, causal=True, score_mod=score_mod_alibi, aux_tensors=[slopes], return_lse=True
    )
    qf = q.float().transpose(1, 2)
    kf = k.float().transpose(1, 2).repeat_interleave(hq // hkv, dim=1)
    vf = v.float().transpose(1, 2).repeat_interleave(hq // hkv, dim=1)
    qi = torch.arange(sq, device=device).view(1, 1, sq, 1)
    ki = torch.arange(sk, device=device).view(1, 1, 1, sk)
    s_alibi = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(d)
    s_alibi = s_alibi - slopes.view(1, hq, 1, 1) * (qi - ki).abs().float()
    s_alibi = s_alibi.masked_fill(ki > qi + (sk - sq), float("-inf"))
    ref_a = torch.matmul(torch.softmax(s_alibi, dim=-1), vf).transpose(1, 2).contiguous()
    ref_a_lp = ref_a.to(dtype)
    assert_close_fa4(out_a, ref_a, ref_a_lp, dtype=dtype, min_atol=1.5e-2)
    assert lse_a is not None
    assert_lse_close(lse_a, torch.logsumexp(s_alibi, dim=-1), dtype=dtype)

    # (B) Softcap-as-score_mod with runtime aux_scalars (must NOT recompile when scalar changes!)
    def score_mod_softcap(score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
        cap = aux_scalars[0]
        x = (score / cap) * fx.Float32(2.0 * 1.4426950408889634)
        abs_x = fx.absf(x)
        t = fx.exp2(fx.Float32(0.0) - abs_x)
        abs_th = (fx.Float32(1.0) - t) / (fx.Float32(1.0) + t)
        th = (x >= fx.Float32(0.0)).select(abs_th, fx.Float32(0.0) - abs_th)
        return th * cap

    fwd_cache.cache_clear()
    for cap_val in (25.0, 50.0):
        out_sc, lse_sc = flash_attn_func(
            q * 2.0,
            k * 2.0,
            v,
            score_mod=score_mod_softcap,
            aux_scalars=(cap_val,),
            return_lse=True,
        )
        ref_sc, lse_ref_sc = eager_attention_reference(q * 2.0, k * 2.0, v, softcap=cap_val)
        ref_sc_lp, _ = eager_attention_reference(
            q * 2.0, k * 2.0, v, softcap=cap_val, compute_dtype=dtype
        )
        assert_close_fa4(out_sc, ref_sc, ref_sc_lp, dtype=dtype)
        assert lse_sc is not None
        assert_lse_close(lse_sc, lse_ref_sc, dtype=dtype)
    ci = fwd_cache.cache_info()
    assert ci.misses == 1 and ci.hits == 1, f"expected 1 miss/1 hit across aux_scalars, got {ci}"

    # (C) Relative position bias table + batch bias via 2 aux_tensors
    rel_table = torch.randn(sq + sk, device=device, dtype=torch.float32) * 0.25
    batch_bias = torch.tensor([0.3, -0.4], device=device, dtype=torch.float32)

    def score_mod_rel_and_batch(score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        rel_idx = q_idx - kv_idx + seqlen_info.seqlen_k
        return score + aux_tensors[0][rel_idx] + aux_tensors[1][b_idx]

    out_rb, lse_rb = flash_attn_func(
        q, k, v, score_mod=score_mod_rel_and_batch, aux_tensors=[rel_table, batch_bias], return_lse=True
    )
    s_rb = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(d)
    s_rb = s_rb + rel_table[(qi - ki + sk).long()] + batch_bias.view(b, 1, 1, 1)
    ref_rb = torch.matmul(torch.softmax(s_rb, dim=-1), vf).transpose(1, 2).contiguous()
    assert_close_fa4(out_rb, ref_rb, ref_rb.to(dtype), dtype=dtype, min_atol=1.5e-2)
    assert lse_rb is not None
    assert_lse_close(lse_rb, torch.logsumexp(s_rb, dim=-1), dtype=dtype)


@pytest.mark.fa4
@pytest.mark.parametrize("sparse_block_size", [(128, 32), (128, 128)])
def test_phase2_flex_mask_mod_doc_prefix_and_block_sparse(
    sparse_block_size: tuple[int, int],
) -> None:
    """Validate document masking, prefix-LM, and CSR block_sparse_tensors (full + mask blocks)."""
    import flydsl.expr as fx

    from fa4_amd import create_block_sparse_tensors, flash_attn_func

    device = _require_fa4_gpu()
    torch.manual_seed(202)
    dtype = torch.bfloat16
    b, s, hq, hkv, d = 2, 317, 8, 2, 128
    q = torch.randn(b, s, hq, d, device=device, dtype=dtype)
    k = torch.randn(b, s, hkv, d, device=device, dtype=dtype)
    v = torch.randn(b, s, hkv, d, device=device, dtype=dtype)

    # (A) Document causal masking with doc_id [B, S] aux_tensor + block sparsity
    doc_id = torch.zeros((b, s), dtype=torch.int32, device=device)
    doc_id[0, 90:210] = 1
    doc_id[0, 210:] = 2
    doc_id[1, 140:] = 1

    def doc_causal_mask_mod(b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        q_doc = aux_tensors[0][b_idx, q_idx]
        k_doc = aux_tensors[0][b_idx, kv_idx]
        return (q_doc == k_doc) & (q_idx >= kv_idx)

    bs_doc = create_block_sparse_tensors(
        lambda bi, hi, qi, ki: (doc_id[bi, qi] == doc_id[bi, ki]) & (qi >= ki),
        b,
        1,
        s,
        s,
        block_size=sparse_block_size,
        device=device,
    )
    out_d, lse_d = flash_attn_func(
        q,
        k,
        v,
        mask_mod=doc_causal_mask_mod,
        aux_tensors=[doc_id],
        block_sparse_tensors=bs_doc,
        return_lse=True,
    )
    qf = q.float().transpose(1, 2)
    kf = k.float().transpose(1, 2).repeat_interleave(hq // hkv, dim=1)
    vf = v.float().transpose(1, 2).repeat_interleave(hq // hkv, dim=1)
    qi = torch.arange(s, device=device).view(1, 1, s, 1)
    ki = torch.arange(s, device=device).view(1, 1, 1, s)
    keep_doc = (doc_id[:, None, :, None] == doc_id[:, None, None, :]) & (qi >= ki)
    s_doc = (torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(d)).masked_fill(~keep_doc, float("-inf"))
    ref_d = torch.matmul(torch.softmax(s_doc, dim=-1), vf).transpose(1, 2).contiguous()
    assert_close_fa4(out_d, ref_d, ref_d.to(dtype), dtype=dtype, min_atol=1.5e-2)
    assert lse_d is not None
    assert_lse_close(lse_d, torch.logsumexp(s_doc, dim=-1), dtype=dtype)

    # (B) Prefix-LM with runtime aux_scalar prefix_len + block sparsity + Split-KV!
    prefix_len = 80

    def prefix_lm_mask(b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
        pref = aux_scalars[0]
        return ((q_idx < pref) & (kv_idx < pref)) | (q_idx >= kv_idx)

    bs_pref = create_block_sparse_tensors(
        lambda bi, hi, qi, ki: ((qi < prefix_len) & (ki < prefix_len)) | (qi >= ki),
        1,
        1,
        s,
        s,
        block_size=sparse_block_size,
        device=device,
    )
    out_p, lse_p = flash_attn_func(
        q,
        k,
        v,
        mask_mod=prefix_lm_mask,
        aux_scalars=(prefix_len,),
        block_sparse_tensors=bs_pref,
        num_splits=2,
        return_lse=True,
    )
    keep_p = ((qi < prefix_len) & (ki < prefix_len)) | (qi >= ki)
    s_p = (torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(d)).masked_fill(~keep_p, float("-inf"))
    ref_p = torch.matmul(torch.softmax(s_p, dim=-1), vf).transpose(1, 2).contiguous()
    assert_close_fa4(out_p, ref_p, ref_p.to(dtype), dtype=dtype, min_atol=1.5e-2)
    assert lse_p is not None
    assert_lse_close(lse_p, torch.logsumexp(s_p, dim=-1), dtype=dtype)


# ===========================================================================
# 3. Split-KV Decode (num_splits) & LSE Combine Kernel
# ===========================================================================


@pytest.mark.fa4
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_splits", [2, 4, 16, 0])
@pytest.mark.parametrize("pack_gqa", [False, True])
def test_phase2_splitkv_decode_matches_nosplit(
    dtype: torch.dtype,
    num_splits: int,
    pack_gqa: bool,
) -> None:
    """Verify Split-KV decode (fixed and auto num_splits=0) matches num_splits=1 and FP32 ref."""
    from fa4_amd import flash_attn_func

    device = _require_fa4_gpu()
    torch.manual_seed(301)
    q = torch.randn(2, 1, 16, 128, device=device, dtype=dtype)
    k = torch.randn(2, 2049, 4, 128, device=device, dtype=dtype)
    v = torch.randn(2, 2049, 4, 128, device=device, dtype=dtype)
    sink = torch.linspace(-2.0, 2.0, 16, device=device, dtype=torch.float32)

    out1, lse1 = flash_attn_func(
        q, k, v, causal=True, learnable_sink=sink, pack_gqa=pack_gqa, num_splits=1, return_lse=True
    )
    out_s, lse_s = flash_attn_func(
        q, k, v, causal=True, learnable_sink=sink, pack_gqa=pack_gqa, num_splits=num_splits, return_lse=True
    )
    ref_fp32, lse_ref = eager_attention_reference(q, k, v, causal=True, learnable_sink=sink)
    ref_lp, _ = eager_attention_reference(
        q, k, v, causal=True, learnable_sink=sink, compute_dtype=dtype
    )

    assert_close_fa4(out_s, ref_fp32, ref_lp, dtype=dtype)
    assert lse_s is not None and lse1 is not None
    assert_lse_close(lse_s, lse_ref, dtype=dtype)
    assert (out_s.float() - out1.float()).abs().max().item() <= (1e-2 if dtype == torch.bfloat16 else 2e-3)
    assert (lse_s - lse1).abs().max().item() <= 1e-3


@pytest.mark.fa4
def test_phase2_splitkv_poisoned_empty_sink_and_cache_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    """FA4 regression (test_splitkv_sink_empty.py): NaN-poisoned O_partial + sink + empty rows."""
    from fa4_amd import flash_attn_func, flash_attn_varlen_func

    device = _require_fa4_gpu()
    fwd_cache = _get_active_fa4_fwd_cache()
    dtype = torch.bfloat16
    b, sq, sk, hq, hkv, d, num_splits = 2, 300, 128, 8, 2, 128, 5
    q = torch.full((b, sq, hq, d), 0.25, device=device, dtype=dtype)
    k = torch.full((b, sk, hkv, d), -0.25, device=device, dtype=dtype)
    v = torch.ones((b, sk, hkv, d), device=device, dtype=dtype)
    sink = torch.linspace(-2.0, 2.0, hq, device=device, dtype=torch.float32)

    orig_empty = torch.empty
    poisoned = False

    def _poison_empty(*shape, **kwargs):
        nonlocal poisoned
        t = orig_empty(*shape, **kwargs)
        dims = shape[0] if (len(shape) == 1 and isinstance(shape[0], (tuple, list))) else shape
        if dims and dims[0] == num_splits and kwargs.get("dtype") == torch.float32 and len(dims) >= 4:
            poisoned = True
            t.fill_(float("nan"))
        return t

    with monkeypatch.context() as m:
        m.setattr(torch, "empty", _poison_empty)
        out, lse = flash_attn_func(
            q, k, v, causal=True, learnable_sink=sink, num_splits=num_splits, return_lse=True
        )
    assert poisoned, "expected Split-KV partial allocation to be poisoned"
    ref, lse_ref = eager_attention_reference(q, k, v, causal=True, learnable_sink=sink)
    ref_lp, _ = eager_attention_reference(q, k, v, causal=True, learnable_sink=sink, compute_dtype=dtype)
    assert_close_fa4(out, ref, ref_lp, dtype=dtype)
    assert lse is not None
    assert_lse_close(lse, lse_ref, dtype=dtype)
    # First (sq - sk) rows are completely masked -> out == 0, lse == sink!
    assert (out[:, : sq - sk] == 0).all()
    torch.testing.assert_close(
        lse[:, :, : sq - sk], sink[None, :, None].expand(b, hq, sq - sk), atol=1e-4, rtol=0
    )

    # Also test varlen decode with seqused_k=[sk, 0, sk] and poisoned partials!
    qv = torch.full((3, hq, d), 0.25, device=device, dtype=dtype)
    kv = torch.full((3, sk, hkv, d), -0.25, device=device, dtype=dtype)
    vv = torch.ones((3, sk, hkv, d), device=device, dtype=dtype)
    cu_q = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    su_k = torch.tensor([sk, 0, sk], dtype=torch.int32, device=device)
    with monkeypatch.context() as m:
        m.setattr(torch, "empty", _poison_empty)
        out_v, lse_v = flash_attn_varlen_func(
            qv, kv, vv, cu_seqlens_q=cu_q, seqused_k=su_k, max_seqlen_q=1,
            causal=True, learnable_sink=sink, num_splits=num_splits, return_lse=True,
        )
    assert (out_v[1] == 0).all()
    assert lse_v is not None
    torch.testing.assert_close(lse_v[:, 1], sink, atol=1e-4, rtol=0)

    # Changing runtime num_splits (2, 4, 8) must reuse 1 compiled HSACO!
    fwd_cache.cache_clear()
    for ns in (2, 4, 8):
        flash_attn_func(q[:, :1], k, v, causal=True, num_splits=ns, return_lse=True)
    ci = fwd_cache.cache_info()
    assert ci.misses == 1 and ci.hits == 2, f"expected dynamic num_splits reuse, got {ci}"


@pytest.mark.fa4
def test_phase2_standalone_flash_attn_combine() -> None:
    """Validate standalone flash_attn_combine for dense and varlen layouts."""
    from fa4_amd import flash_attn_combine

    device = _require_fa4_gpu()
    torch.manual_seed(302)
    s_cnt, b, sq, h, d = 6, 2, 13, 8, 128
    op = torch.randn(s_cnt, b, sq, h, d, device=device, dtype=torch.float32)
    lp = torch.randn(s_cnt, b, sq, h, device=device, dtype=torch.float32)
    lp[3] = float("-inf")
    op[3] = float("nan")

    out, lse = flash_attn_combine(op, lp, out_dtype=torch.float16, return_lse=True)
    lp_f64 = lp.double()
    lmax = lp_f64.max(dim=0).values
    w = torch.where(lp_f64 > float("-inf"), torch.exp(lp_f64 - lmax), torch.zeros_like(lp_f64))
    op_clean = torch.where((lp_f64 > float("-inf")).unsqueeze(-1), op.double(), 0.0)
    ref_o = (w.unsqueeze(-1) * op_clean).sum(dim=0) / w.sum(dim=0).unsqueeze(-1)
    ref_lse = lmax + torch.log(w.sum(dim=0))
    assert (out.float() - ref_o.float()).abs().max().item() < 3e-3
    assert lse is not None
    assert (lse - ref_lse.float()).abs().max().item() < 1e-4


# ===========================================================================
# 4. Native gfx1201 FP8 E4M3FN Forward Kernel & TensorwiseScales
# ===========================================================================


@pytest.mark.fa4
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("head_dim_qk,head_dim_v", [(64, 64), (128, 128), (192, 128), (256, 256)])
@pytest.mark.parametrize("num_heads,num_heads_kv", [(8, 8), (8, 2)])
def test_phase2_fp8_e4m3fn_accuracy(
    causal: bool,
    head_dim_qk: int,
    head_dim_v: int,
    num_heads: int,
    num_heads_kv: int,
) -> None:
    """Validate native gfx1201 FP8 E4M3FN kernel (cosine >= 0.999 vs FP32 ref) across shapes."""
    from fa4_amd import TensorwiseScales, flash_attn_func

    device = _require_gfx1201()
    torch.manual_seed(401)
    b, sq, sk = 2, 193, 257
    qf = torch.randn(b, sq, num_heads, head_dim_qk, device=device) * 0.8
    kf = torch.randn(b, sk, num_heads_kv, head_dim_qk, device=device) * 0.8
    vf = torch.randn(b, sk, num_heads_kv, head_dim_v, device=device) * 1.2
    q8, qs = _quant_fp8_per_bh(qf, num_heads_kv)
    k8, ks = _quant_fp8_per_bh(kf, num_heads_kv)
    v8, vs = _quant_fp8_per_bh(vf, num_heads_kv)

    out, lse = flash_attn_func(
        q8, k8, v8, scales=TensorwiseScales(qs, ks, vs), causal=causal, return_lse=True
    )
    assert out.dtype == torch.bfloat16
    assert out.shape == (b, sq, num_heads, head_dim_v)
    assert lse is not None and lse.shape == (b, num_heads, sq)

    q_dq = _dequant_fp8(q8, qs, num_heads_kv)
    k_dq = _dequant_fp8(k8, ks, num_heads_kv)
    v_dq = _dequant_fp8(v8, vs, num_heads_kv)
    ref_fp32, lse_ref = _eager_asym_reference(q_dq, k_dq, v_dq, causal=causal)
    _assert_fp8_close(out, ref_fp32, min_cosine=0.999)
    assert (lse - lse_ref).abs().max().item() < 0.05


@pytest.mark.fa4
def test_phase2_fp8_extended_features_and_scales_api() -> None:
    """Validate FP8 with window, softcap, sink, empty rows, varlen, Split-KV, zero scale, and API guards."""
    from fa4_amd import TensorwiseScales, flash_attn_func, flash_attn_varlen_func

    device = _require_gfx1201()
    torch.manual_seed(402)
    b, sq, sk, hq, hkv, d = 2, 200, 120, 8, 2, 128
    q8, qs = _quant_fp8_per_bh(torch.randn(b, sq, hq, d, device=device), hkv)
    k8, ks = _quant_fp8_per_bh(torch.randn(b, sk, hkv, d, device=device), hkv)
    v8, vs = _quant_fp8_per_bh(torch.randn(b, sk, hkv, d, device=device), hkv)
    sink = torch.linspace(-1.0, 2.0, hq, device=device, dtype=torch.float32)

    # (A) Causal Sq > Sk (empty leading rows) + window + softcap + sink + Split-KV
    out, lse = flash_attn_func(
        q8,
        k8,
        v8,
        scales=TensorwiseScales(q=qs, k=ks, v=vs),
        causal=True,
        window_size=(64, 0),
        softcap=30.0,
        learnable_sink=sink,
        num_splits=3,
        return_lse=True,
    )
    ref, lse_ref = _eager_asym_reference(
        _dequant_fp8(q8, qs, hkv),
        _dequant_fp8(k8, ks, hkv),
        _dequant_fp8(v8, vs, hkv),
        causal=True,
        window_size=(64, 0),
        softcap=30.0,
        learnable_sink=sink,
    )
    _assert_fp8_close(out, ref, min_cosine=0.999)
    assert lse is not None
    assert (lse[:, :, : sq - sk] - sink[None, :, None]).abs().max().item() < 1e-3
    assert (lse - lse_ref).abs().max().item() < 0.05

    # (B) scales=None (unit descales) + zero q_scale guard
    out_u, _ = flash_attn_func(q8[:, :64], k8[:, :64], v8[:, :64], causal=True)
    ref_u, _ = _eager_asym_reference(q8[:, :64].float(), k8[:, :64].float(), v8[:, :64].float(), causal=True)
    _assert_fp8_close(out_u, ref_u, min_cosine=0.999)

    zero_s = torch.zeros(b, hkv, device=device, dtype=torch.float32)
    out_z, _ = flash_attn_func(
        q8[:, :64], k8[:, :64], v8[:, :64], scales=TensorwiseScales(zero_s, ks, vs), causal=True
    )
    ref_z, _ = _eager_asym_reference(
        torch.zeros_like(q8[:, :64].float()),
        _dequant_fp8(k8[:, :64], ks, hkv),
        _dequant_fp8(v8[:, :64], vs, hkv),
        causal=True,
    )
    _assert_fp8_close(out_z, ref_z, min_cosine=0.999)

    # (C) FP8 varlen THD with zero-length sequence
    qlens = [97, 0, 65]
    klens = [131, 32, 0]
    cu_q = torch.tensor([0, 97, 97, 162], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, 131, 163, 163], dtype=torch.int32, device=device)
    qt = (torch.randn(sum(qlens), hq, d, device=device) * 0.5).to(torch.float8_e4m3fn)
    kt = (torch.randn(sum(klens), hkv, d, device=device) * 0.5).to(torch.float8_e4m3fn)
    vt = (torch.randn(sum(klens), hkv, d, device=device) * 0.5).to(torch.float8_e4m3fn)
    out_vl, lse_vl = flash_attn_varlen_func(
        qt, kt, vt, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, causal=True, return_lse=True
    )
    assert lse_vl is not None
    assert (out_vl[97:162] == 0).all() and torch.isneginf(lse_vl[:, 97:162]).all()
    ref_vl0, _ = _eager_asym_reference(
        qt[:97][None].float(), kt[:131][None].float(), vt[:131][None].float(), causal=True
    )
    _assert_fp8_close(out_vl[:97][None], ref_vl0, min_cosine=0.999)

    # (D) FA4 TensorwiseScales API validation guards (matching test_scales_api.py)
    q_bf = torch.zeros(2, 64, 4, 64, dtype=torch.bfloat16, device=device)
    k_bf = torch.zeros(2, 64, 2, 64, dtype=torch.bfloat16, device=device)
    with pytest.raises(AssertionError, match="only supported for FP8"):
        flash_attn_func(q_bf, k_bf, k_bf, scales=TensorwiseScales(q=torch.ones(2, 2, device=device)))
    with pytest.raises(AssertionError, match="shape"):
        flash_attn_func(q8, k8, v8, scales=TensorwiseScales(k=torch.ones(2, 4, device=device)))
    with pytest.raises(AssertionError, match="k is v"):
        flash_attn_func(q8, k8, k8, scales=TensorwiseScales(v=vs))


# ===========================================================================
# 5. Large & Asymmetric Head Dimensions (D=256, MLA 192/128, D in {64..256})
# ===========================================================================


@pytest.mark.fa4
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "head_dim_qk,head_dim_v",
    [(72, 72), (80, 80), (96, 96), (192, 128), (128, 192), (256, 128), (256, 256)],
)
def test_phase2_large_and_asymmetric_head_dims(
    dtype: torch.dtype,
    causal: bool,
    head_dim_qk: int,
    head_dim_v: int,
) -> None:
    """Validate D=256, MLA asymmetric (192, 128), and non-pow2 head dims (72, 80, 96)."""
    from fa4_amd import flash_attn_func

    device = _require_fa4_gpu()
    torch.manual_seed(501)
    q = torch.randn(2, 193, 8, head_dim_qk, device=device, dtype=dtype)
    k = torch.randn(2, 257, 2, head_dim_qk, device=device, dtype=dtype)
    v = torch.randn(2, 257, 2, head_dim_v, device=device, dtype=dtype)

    out, lse = flash_attn_func(q, k, v, causal=causal, return_lse=True)
    ref_fp32, lse_ref = _eager_asym_reference(q, k, v, causal=causal, compute_dtype=torch.float32)
    ref_lp, _ = _eager_asym_reference(q, k, v, causal=causal, compute_dtype=dtype)

    assert_close_fa4(out, ref_fp32, ref_lp, dtype=dtype)
    assert lse is not None
    assert_lse_close(lse, lse_ref, dtype=dtype)


@pytest.mark.fa4
def test_phase2_adversarial_edge_cases() -> None:
    """Stress subtle Phase 2 edge cases: per-Q-head sparsity, all-empty sparse row, -inf score_mod,
    varlen global-offset mask_mod, padded seqused_q+seqused_k, FP8 flex/non-contig/D=80, and D=256 varlen+splitkv."""
    import flydsl.expr as fx

    from fa4_amd import (
        BlockSparseTensorsTorch,
        TensorwiseScales,
        create_block_sparse_tensors,
        flash_attn_func,
        flash_attn_varlen_func,
        is_rdna4_arch,
    )

    device = _require_fa4_gpu()
    arch = torch.cuda.get_device_properties(0).gcnArchName.lower().split(":")[0]
    torch.manual_seed(601)
    dtype = torch.bfloat16

    # (1) Per-Q-head GQA block sparsity (head 0 causal, head 1 anti-causal, head 2..3 empty Q-block 0!)
    b, s, hq, hkv, d = 1, 256, 4, 2, 128
    q = torch.randn(b, s, hq, d, device=device, dtype=dtype)
    k = torch.randn(b, s, hkv, d, device=device, dtype=dtype)
    v = torch.randn(b, s, hkv, d, device=device, dtype=dtype)
    sink = torch.tensor([0.5, -0.5, 1.2, -1.2], device=device, dtype=torch.float32)

    def per_head_mask_fn(bi, hi, qi, ki):
        m0 = qi >= ki
        m1 = qi <= ki
        m2 = qi >= 128  # Q block 0 (0..127) has ZERO active KV blocks!
        return torch.where(hi == 0, m0, torch.where(hi == 1, m1, m2))

    def per_head_mask_mod(b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        is_h0 = h_idx == fx.Int32(0)
        is_h1 = h_idx == fx.Int32(1)
        return is_h0.select(
            q_idx >= kv_idx,
            is_h1.select(q_idx <= kv_idx, q_idx >= fx.Int32(128)),
        )

    bs_ph = create_block_sparse_tensors(
        per_head_mask_fn, b, hq, s, s, block_size=(128, 32), device=device
    )
    out_ph, lse_ph = flash_attn_func(
        q, k, v, mask_mod=per_head_mask_mod, block_sparse_tensors=bs_ph,
        learnable_sink=sink, pack_gqa=True, return_lse=True,
    )
    qf = q.float().transpose(1, 2)
    kf = k.float().transpose(1, 2).repeat_interleave(2, dim=1)
    vf = v.float().transpose(1, 2).repeat_interleave(2, dim=1)
    bi = torch.arange(b, device=device).view(b, 1, 1, 1)
    hi = torch.arange(hq, device=device).view(1, hq, 1, 1)
    qi = torch.arange(s, device=device).view(1, 1, s, 1)
    ki = torch.arange(s, device=device).view(1, 1, 1, s)
    keep_ph = per_head_mask_fn(bi, hi, qi, ki)
    s_ph = (torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(d)).masked_fill(~keep_ph, float("-inf"))
    s_ph_aug = torch.cat([s_ph, sink.view(1, hq, 1, 1).expand(b, hq, s, 1)], dim=-1)
    ref_ph = torch.matmul(torch.softmax(s_ph_aug, dim=-1)[..., :-1], vf).transpose(1, 2).contiguous()
    assert_close_fa4(out_ph, ref_ph, ref_ph.to(dtype), dtype=dtype, min_atol=1.5e-2)
    assert lse_ph is not None
    assert_lse_close(lse_ph, torch.logsumexp(s_ph_aug, dim=-1), dtype=dtype)
    assert (out_ph[0, :128, 2:] == 0).all()

    # (2) score_mod returning IEEE -inf directly (causal-as-score_mod)
    def causal_score_mod(score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        return (q_idx >= kv_idx).select(score, fx.Float32(float("-inf")))

    out_cm, lse_cm = flash_attn_func(q, k, v, score_mod=causal_score_mod, return_lse=True)
    ref_cm, lse_ref_cm = eager_attention_reference(q, k, v, causal=True)
    ref_cm_lp, _ = eager_attention_reference(q, k, v, causal=True, compute_dtype=dtype)
    assert_close_fa4(out_cm, ref_cm, ref_cm_lp, dtype=dtype)
    assert lse_cm is not None
    assert_lse_close(lse_cm, lse_ref_cm, dtype=dtype)

    # (3) 4D padded Q/K/V with BOTH seqused_q and seqused_k + varlen global-offset mask_mod
    q4 = torch.randn(2, 128, 4, 64, device=device, dtype=dtype)
    k4 = torch.randn(2, 128, 2, 64, device=device, dtype=dtype)
    v4 = torch.randn(2, 128, 2, 64, device=device, dtype=dtype)
    su_q = torch.tensor([73, 19], dtype=torch.int32, device=device)
    su_k = torch.tensor([95, 51], dtype=torch.int32, device=device)
    out4, lse4 = flash_attn_varlen_func(
        q4, k4, v4, seqused_q=su_q, seqused_k=su_k, causal=True, return_lse=True
    )
    assert lse4 is not None
    for bi_i in range(2):
        sq_i, sk_i = su_q[bi_i].item(), su_k[bi_i].item()
        r_i, lr_i = eager_attention_reference(
            q4[bi_i : bi_i + 1, :sq_i], k4[bi_i : bi_i + 1, :sk_i], v4[bi_i : bi_i + 1, :sk_i], causal=True
        )
        rlp_i, _ = eager_attention_reference(
            q4[bi_i : bi_i + 1, :sq_i], k4[bi_i : bi_i + 1, :sk_i], v4[bi_i : bi_i + 1, :sk_i],
            causal=True, compute_dtype=dtype,
        )
        assert_close_fa4(out4[bi_i : bi_i + 1, :sq_i], r_i, rlp_i, dtype=dtype)
        assert_lse_close(lse4[bi_i : bi_i + 1, :, :sq_i], lr_i, dtype=dtype)

    # (4) Varlen global-offset packed doc mask (using seqlen_info.offset_q / offset_k)
    cu = torch.tensor([0, 70, 150], dtype=torch.int32, device=device)
    qt = torch.randn(150, 4, 64, device=device, dtype=dtype)
    kt = torch.randn(150, 4, 64, device=device, dtype=dtype)
    vt = torch.randn(150, 4, 64, device=device, dtype=dtype)
    global_doc = torch.zeros(150, dtype=torch.int32, device=device)
    global_doc[35:70] = 1
    global_doc[110:150] = 2

    def global_doc_mask(b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        gq = q_idx + seqlen_info.offset_q
        gk = kv_idx + seqlen_info.offset_k
        return (aux_tensors[0][gq] == aux_tensors[0][gk]) & (q_idx >= kv_idx)

    out_gd, _ = flash_attn_varlen_func(
        qt, kt, vt, cu_seqlens_q=cu, cu_seqlens_k=cu,
        mask_mod=global_doc_mask, aux_tensors=[global_doc],
    )
    for bi_i in range(2):
        s0, s1 = cu[bi_i].item(), cu[bi_i + 1].item()
        L = s1 - s0
        qf_i = qt[s0:s1].float().transpose(0, 1)
        kf_i = kt[s0:s1].float().transpose(0, 1)
        vf_i = vt[s0:s1].float().transpose(0, 1)
        gd_i = global_doc[s0:s1]
        kp_i = (gd_i[:, None] == gd_i[None, :]) & (
            torch.arange(L, device=device)[:, None] >= torch.arange(L, device=device)[None, :]
        )
        sc_i = (torch.matmul(qf_i, kf_i.transpose(-2, -1)) / math.sqrt(64)).masked_fill(~kp_i, float("-inf"))
        rf_i = torch.matmul(torch.softmax(sc_i, dim=-1), vf_i).transpose(0, 1)
        assert_close_fa4(out_gd[s0:s1][None], rf_i[None], rf_i[None].to(dtype), dtype=dtype, min_atol=1.5e-2)

    # (5) FP8 with D=80, non-contiguous BSHD view, score_mod + mask_mod + block_sparse
    if is_rdna4_arch(arch):
        qkv8 = (torch.randn(1, 256, 3, 4, 80, device=device) * 0.5).to(torch.float8_e4m3fn)
        q8v, k8v, v8v = qkv8[:, :, 0], qkv8[:, :, 1], qkv8[:, :, 2]
        assert not q8v.is_contiguous()
        bs_fp8 = create_block_sparse_tensors(
            lambda bi, hi, qi, ki: qi >= ki, 1, 1, 256, 256, block_size=(128, 64), device=device
        )

        def fp8_causal_mask(b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
            return q_idx >= kv_idx

        out_f8_sp, _ = flash_attn_func(
            q8v, k8v, v8v, mask_mod=fp8_causal_mask, block_sparse_tensors=bs_fp8
        )
        ref_f8_sp, _ = _eager_asym_reference(q8v.float(), k8v.float(), v8v.float(), causal=True)
        _assert_fp8_close(out_f8_sp, ref_f8_sp, min_cosine=0.999)

    # (6) D=256 varlen + Split-KV
    cu256 = torch.tensor([0, 97, 230], dtype=torch.int32, device=device)
    q256 = torch.randn(230, 4, 256, device=device, dtype=dtype)
    k256 = torch.randn(230, 2, 256, device=device, dtype=dtype)
    v256 = torch.randn(230, 2, 256, device=device, dtype=dtype)
    out256, lse256 = flash_attn_varlen_func(
        q256, k256, v256, cu_seqlens_q=cu256, cu_seqlens_k=cu256,
        causal=True, num_splits=3, return_lse=True,
    )
    assert lse256 is not None
    for bi_i in range(2):
        s0, s1 = cu256[bi_i].item(), cu256[bi_i + 1].item()
        r256, lr256 = _eager_asym_reference(
            q256[s0:s1][None], k256[s0:s1][None], v256[s0:s1][None], causal=True
        )
        r256_lp, _ = _eager_asym_reference(
            q256[s0:s1][None], k256[s0:s1][None], v256[s0:s1][None], causal=True, compute_dtype=dtype
        )
        assert_close_fa4(out256[s0:s1][None], r256, r256_lp, dtype=dtype)
        assert_lse_close(lse256[:, s0:s1][None], lr256, dtype=dtype)


@pytest.mark.fa4
def test_phase2_review_score_mod_softcap_and_4d_max_seqlen_lse() -> None:
    """Regression: score_mod + softcap single-scaling & -inf preservation, plus 4D max_seqlen_q < Sq LSE."""
    import flydsl.expr as fx

    from fa4_amd import flash_attn_func, flash_attn_varlen_func, is_rdna4_arch

    device = _require_fa4_gpu()
    arch = torch.cuda.get_device_properties(0).gcnArchName.lower().split(":")[0]
    torch.manual_seed(701)

    # (1) BF16 & FP8 score_mod (including -inf causal mask) combined with softcap > 0
    q = torch.randn(1, 64, 4, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 64, 4, 64, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 64, 4, 64, device=device, dtype=torch.bfloat16)

    def bias_and_causal_sm(score, b, h, qi, ki, si, aux):
        return (qi >= ki).select(score + fx.Float32(0.5), fx.Float32(float("-inf")))

    out_bf, lse_bf = flash_attn_func(q, k, v, softcap=10.0, score_mod=bias_and_causal_sm, return_lse=True)
    qf, kf, vf = q.float().transpose(1, 2), k.float().transpose(1, 2), v.float().transpose(1, 2)
    qi = torch.arange(64, device=device)[:, None]
    ki = torch.arange(64, device=device)[None, :]
    s_ref = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(64) + 0.5
    s_ref = 10.0 * torch.tanh(s_ref / 10.0)
    s_ref = s_ref.masked_fill((qi < ki)[None, None], float("-inf"))
    ref_bf = torch.matmul(torch.softmax(s_ref, dim=-1), vf).transpose(1, 2).contiguous()
    assert_close_fa4(out_bf, ref_bf, ref_bf.to(torch.bfloat16), dtype=torch.bfloat16, min_atol=1.5e-2)
    assert lse_bf is not None
    assert_lse_close(lse_bf, torch.logsumexp(s_ref, dim=-1), dtype=torch.bfloat16)

    if is_rdna4_arch(arch):
        q8 = (q.float() * 0.5).to(torch.float8_e4m3fn)
        k8 = (k.float() * 0.5).to(torch.float8_e4m3fn)
        v8 = (v.float() * 0.5).to(torch.float8_e4m3fn)
        out_fp8, _ = flash_attn_func(q8, k8, v8, softcap=10.0, score_mod=bias_and_causal_sm, return_lse=True)
        s_ref8 = torch.matmul(q8.float().transpose(1, 2), k8.float().transpose(1, 2).transpose(-2, -1)) / math.sqrt(64) + 0.5
        s_ref8 = (10.0 * torch.tanh(s_ref8 / 10.0)).masked_fill((qi < ki)[None, None], float("-inf"))
        ref_fp8 = torch.matmul(torch.softmax(s_ref8, dim=-1), v8.float().transpose(1, 2)).transpose(1, 2).contiguous()
        _assert_fp8_close(out_fp8, ref_fp8, min_cosine=0.999)

    # (2) 4D padded seqused_q + explicit max_seqlen_q < q.shape[1] (unsplit & Split-KV, BF16 & FP8)
    q4 = torch.randn(2, 64, 4, 64, device=device, dtype=torch.bfloat16)
    k4 = torch.randn(2, 128, 4, 64, device=device, dtype=torch.bfloat16)
    v4 = torch.randn(2, 128, 4, 64, device=device, dtype=torch.bfloat16)
    su_q = torch.tensor([20, 30], dtype=torch.int32, device=device)

    for ns in (1, 2):
        o4, l4 = flash_attn_varlen_func(
            q4, k4, v4, seqused_q=su_q, max_seqlen_q=30, num_splits=ns, return_lse=True
        )
        assert l4 is not None and l4.shape == (2, 4, 64)
        for bi, sq_i in enumerate((20, 30)):
            r_i, lr_i = eager_attention_reference(q4[bi : bi + 1, :sq_i], k4[bi : bi + 1], v4[bi : bi + 1])
            rlp_i, _ = eager_attention_reference(
                q4[bi : bi + 1, :sq_i], k4[bi : bi + 1], v4[bi : bi + 1], compute_dtype=torch.bfloat16
            )
            assert_close_fa4(o4[bi : bi + 1, :sq_i], r_i, rlp_i, dtype=torch.bfloat16)
            assert_lse_close(l4[bi : bi + 1, :, :sq_i], lr_i, dtype=torch.bfloat16)

    if is_rdna4_arch(arch):
        q4_8 = (q4.float() * 0.5).to(torch.float8_e4m3fn)
        k4_8 = (k4.float() * 0.5).to(torch.float8_e4m3fn)
        v4_8 = (v4.float() * 0.5).to(torch.float8_e4m3fn)
        o4_8, l4_8 = flash_attn_varlen_func(
            q4_8, k4_8, v4_8, seqused_q=su_q, max_seqlen_q=30, num_splits=2, return_lse=True
        )
        assert l4_8 is not None and l4_8.shape == (2, 4, 64)
        for bi, sq_i in enumerate((20, 30)):
            r_i, lr_i = _eager_asym_reference(
                q4_8[bi : bi + 1, :sq_i].float(), k4_8[bi : bi + 1].float(), v4_8[bi : bi + 1].float()
            )
            _assert_fp8_close(o4_8[bi : bi + 1, :sq_i], r_i, min_cosine=0.999)
            assert (l4_8[bi : bi + 1, :, :sq_i] - lr_i).abs().max().item() < 0.05


@pytest.mark.fa4
def test_phase2_review_block_sparse_and_aux_regressions() -> None:
    """Regression: block_sparse bounds/head validation, pack_gqa sp_bm < bm, 7-arg+aux_scalars, broadcast aux."""
    import flydsl.expr as fx

    from fa4_amd import (
        BlockSparseTensorsTorch,
        FwdConfig,
        create_block_sparse_tensors,
        flash_attn_func,
        is_rdna4_arch,
    )

    device = _require_fa4_gpu()
    arch = torch.cuda.get_device_properties(0).gcnArchName.lower().split(":")[0]
    torch.manual_seed(702)
    dtype = torch.bfloat16

    # (1) block_size=None with non-128/64 sp_num_m must raise ValueError (not GPU memory fault!)
    q512 = torch.randn(1, 512, 4, 64, device=device, dtype=dtype)
    k512 = torch.randn(1, 512, 4, 64, device=device, dtype=dtype)
    v512 = torch.randn(1, 512, 4, 64, device=device, dtype=dtype)
    bs256 = create_block_sparse_tensors(
        lambda bi, hi, qi, ki: qi >= ki, 1, 1, 512, 512, block_size=(256, 32), device=device
    )
    with pytest.raises(ValueError, match="Cannot infer block_sparse_tensors.block_size"):
        flash_attn_func(q512, k512, v512, block_sparse_tensors=bs256._replace(block_size=None))

    # (2) Flattened varlen cu_total_m_blocks / cu_block_idx_offsets must raise NotImplementedError
    with pytest.raises(NotImplementedError, match="cu_total_m_blocks"):
        flash_attn_func(
            q512,
            k512,
            v512,
            block_sparse_tensors=bs256._replace(
                cu_total_m_blocks=torch.tensor([0, 2], dtype=torch.int32, device=device)
            ),
        )

    # (3) Mismatched head dims: mc(H=1) + fc(H=H_q) must index fc by q_head_block accurately
    q = torch.randn(1, 128, 4, 64, device=device, dtype=dtype)
    k = torch.randn(1, 128, 2, 64, device=device, dtype=dtype)
    v = torch.randn(1, 128, 2, 64, device=device, dtype=dtype)
    bs_mix = BlockSparseTensorsTorch(
        mask_block_cnt=torch.zeros((1, 1, 1), dtype=torch.int32, device=device).expand(1, 1, 1),
        mask_block_idx=torch.zeros((1, 1, 1, 1), dtype=torch.int32, device=device),
        full_block_cnt=torch.tensor([[[4], [1], [2], [3]]], dtype=torch.int32, device=device),
        full_block_idx=torch.tensor(
            [[[[0, 1, 2, 3]], [[0, 0, 0, 0]], [[0, 1, 0, 0]], [[0, 1, 2, 0]]]],
            dtype=torch.int32,
            device=device,
        ),
        block_size=(128, 32),
    )
    out_mix, _ = flash_attn_func(q, k, v, block_sparse_tensors=bs_mix)
    for h_i, n_blks in enumerate((4, 1, 2, 3)):
        kvh = h_i // 2
        ref_h, _ = eager_attention_reference(
            q[:, :, h_i : h_i + 1], k[:, : n_blks * 32, kvh : kvh + 1], v[:, : n_blks * 32, kvh : kvh + 1]
        )
        ref_h_lp, _ = eager_attention_reference(
            q[:, :, h_i : h_i + 1],
            k[:, : n_blks * 32, kvh : kvh + 1],
            v[:, : n_blks * 32, kvh : kvh + 1],
            compute_dtype=dtype,
        )
        assert_close_fa4(out_mix[:, :, h_i : h_i + 1], ref_h, ref_h_lp, dtype=dtype)

    # Incompatible H_q (4) + H_kv (2) across mc and fc must raise ValueError
    bs_bad_h = bs_mix._replace(
        mask_block_cnt=torch.zeros((1, 2, 1), dtype=torch.int32, device=device),
        mask_block_idx=torch.zeros((1, 2, 1, 1), dtype=torch.int32, device=device),
    )
    with pytest.raises(ValueError, match="cannot mix H_q"):
        flash_attn_func(q, k, v, block_sparse_tensors=bs_bad_h)

    # (4) pack_gqa=True + block_sparse with sp_bm=64 < block_m=128 (group_size=4 -> 32 tok/tile)
    qg = torch.randn(1, 128, 8, 64, device=device, dtype=dtype)
    kg = torch.randn(1, 128, 2, 64, device=device, dtype=dtype)
    vg = torch.randn(1, 128, 2, 64, device=device, dtype=dtype)
    bs64 = create_block_sparse_tensors(
        lambda bi, hi, qi, ki: qi >= ki, 1, 1, 128, 128, block_size=(64, 32), device=device
    )

    def mm_causal(b, h, qi, ki, si, aux):
        return qi >= ki

    out_pg, _ = flash_attn_func(
        qg, kg, vg, mask_mod=mm_causal, block_sparse_tensors=bs64,
        pack_gqa=True, config=FwdConfig(block_m=128),
    )
    ref_pg, _ = eager_attention_reference(qg, kg, vg, causal=True)
    ref_pg_lp, _ = eager_attention_reference(qg, kg, vg, causal=True, compute_dtype=dtype)
    assert_close_fa4(out_pg, ref_pg, ref_pg_lp, dtype=dtype)

    if is_rdna4_arch(arch):
        out_pg8, _ = flash_attn_func(
            (qg.float() * 0.5).to(torch.float8_e4m3fn),
            (kg.float() * 0.5).to(torch.float8_e4m3fn),
            (vg.float() * 0.5).to(torch.float8_e4m3fn),
            mask_mod=mm_causal,
            block_sparse_tensors=bs64,
            pack_gqa=True,
            config=FwdConfig(block_m=128),
        )
        ref_pg8, _ = _eager_asym_reference(
            (qg.float() * 0.5).to(torch.float8_e4m3fn).float(),
            (kg.float() * 0.5).to(torch.float8_e4m3fn).float(),
            (vg.float() * 0.5).to(torch.float8_e4m3fn).float(),
            causal=True,
        )
        _assert_fp8_close(out_pg8, ref_pg8, min_cosine=0.999)

    # (5) 7-arg score_mod + 7-arg mask_mod with aux_scalars + broadcast/strided/bool aux_tensors
    aux_bcast = torch.tensor([0.2], device=device, dtype=torch.float32).expand(4)
    aux_strided = torch.linspace(-0.3, 0.3, 8, device=device, dtype=torch.float32)[::2]
    aux_bool = (
        torch.arange(128, device=device)[:, None] >= torch.arange(128, device=device)[None, :]
    ).contiguous()

    def sm7(score, b, h, qi, ki, si, aux):
        return score + aux[0][h] + aux[1][h]

    def mm7(b, h, qi, ki, si, aux, scalars):
        return aux[2][qi, ki] & (ki < scalars[0])

    out_combo, _ = flash_attn_func(
        q, k, v, score_mod=sm7, mask_mod=mm7,
        aux_tensors=[aux_bcast, aux_strided, aux_bool], aux_scalars=(96,),
    )
    qf = q.float().transpose(1, 2)
    kf = k.float().transpose(1, 2).repeat_interleave(2, dim=1)
    vf = v.float().transpose(1, 2).repeat_interleave(2, dim=1)
    sc_c = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(64) + (aux_bcast + aux_strided).view(1, 4, 1, 1)
    kp_c = aux_bool & (torch.arange(128, device=device)[None, :] < 96)
    sc_c = sc_c.masked_fill(~kp_c[None, None], float("-inf"))
    ref_c = torch.matmul(torch.softmax(sc_c, dim=-1), vf).transpose(1, 2).contiguous()
    assert_close_fa4(out_combo, ref_c, ref_c.to(dtype), dtype=dtype, min_atol=1.5e-2)

    # (6) create_block_sparse_tensors with zero sequence length must not crash
    bs_empty = create_block_sparse_tensors(lambda bi, hi, qi, ki: qi >= ki, 1, 1, 0, 0, device=device)
    assert bs_empty.mask_block_cnt.shape == (1, 1, 0)


@pytest.mark.fa4
def test_phase2_review_fp8_scales_combine_cache_and_validation() -> None:
    """Regression: FP8 0D/broadcast/rank-switch scales, combine 5D->4D cache, validation & autograd guards."""
    from fa4_amd import (
        TensorwiseScales,
        flash_attn_combine,
        flash_attn_func,
        flash_attn_varlen_func,
    )
    from fa4_amd.kernels.fwd_fa4_fp8_gfx1201 import run_fa4_fp8_fwd_gfx1201
    from fa4_amd.kernels.fwd_fa4_gfx1201 import run_fa4_fwd_gfx1201

    device = _require_gfx1201()
    torch.manual_seed(703)

    # (1) FP8 TensorwiseScales: 2D -> 1D (1,) -> 0D scalar -> .expand(B, Hkv) -> strided [::2, ::2]
    b, s, hq, hkv, d = 2, 64, 4, 2, 64
    q8 = (torch.randn(b, s, hq, d, device=device) * 0.5).to(torch.float8_e4m3fn)
    k8 = (torch.randn(b, s, hkv, d, device=device) * 0.5).to(torch.float8_e4m3fn)
    v8 = (torch.randn(b, s, hkv, d, device=device) * 0.5).to(torch.float8_e4m3fn)

    s2d = torch.tensor([[0.04, 0.05], [0.06, 0.07]], device=device, dtype=torch.float32)
    s1d = torch.tensor([0.05], device=device, dtype=torch.float32)
    s0d = torch.tensor(0.05, device=device, dtype=torch.float32)
    sexp = s0d.expand(b, hkv)
    sstr = torch.tensor(
        [[0.04, 0.0, 0.05, 0.0], [0.0, 0.0, 0.0, 0.0], [0.06, 0.0, 0.07, 0.0]],
        device=device,
        dtype=torch.float32,
    )[::2, ::2]

    for sc_t in (s2d, s1d, s0d, sexp, sstr):
        out8, _ = flash_attn_func(q8, k8, v8, scales=TensorwiseScales(sc_t, sc_t, sc_t), causal=True)
        ref8, _ = _eager_asym_reference(
            _dequant_fp8(q8, sc_t, hkv),
            _dequant_fp8(k8, sc_t, hkv),
            _dequant_fp8(v8, sc_t, hkv),
            causal=True,
        )
        _assert_fp8_close(out8, ref8, min_cosine=0.999)

    # Misaligned FP8 slice (data_ptr % 4 == 1) must match contiguous copy bit-for-bit
    n = b * s * hq * d
    raw_q = (torch.randn(n + 16, device=device) * 0.5).to(torch.float8_e4m3fn)
    q8_unaligned = raw_q[1 : 1 + n].view(b, s, hq, d)
    assert q8_unaligned.data_ptr() % 4 == 1
    out_ua, _ = flash_attn_func(q8_unaligned, k8, v8, causal=True)
    out_al, _ = flash_attn_func(q8_unaligned.clone(), k8, v8, causal=True)
    assert torch.equal(out_ua, out_al)
    ref_ua, _ = _eager_asym_reference(q8_unaligned.float(), k8.float(), v8.float(), causal=True)
    assert F.cosine_similarity(out_ua.float().reshape(1, -1), ref_ua.reshape(1, -1)).item() >= 0.9995

    # (2) flash_attn_combine: 5D dense -> 4D varlen cache separation, strided lse_partial, validation, autograd
    op5 = torch.randn(3, 1, 6, 4, 64, device=device, dtype=torch.float32)
    lp5 = torch.randn(3, 1, 6, 4, device=device, dtype=torch.float32)
    o5, _ = flash_attn_combine(op5, lp5, out_dtype=torch.float32)
    assert o5.shape == (1, 6, 4, 64)

    op4 = torch.randn(3, 6, 4, 64, device=device, dtype=torch.float32)
    lp4_strided = torch.randn(3, 6, 8, device=device, dtype=torch.float32)[:, :, ::2]
    assert 1 not in lp4_strided.stride()
    o4, l4 = flash_attn_combine(op4, lp4_strided, out_dtype=torch.float32, return_lse=True)
    w4 = torch.softmax(lp4_strided, dim=0)
    ref4 = (w4.unsqueeze(-1) * op4).sum(dim=0)
    assert (o4 - ref4).abs().max().item() < 1e-4
    assert l4 is not None and l4.shape == (6, 4)

    # Wrong out shape must raise ValueError (not GPU buffer overflow!)
    with pytest.raises(ValueError, match="out shape"):
        flash_attn_combine(op5, lp5, out=torch.empty(1, 6, 4, 32, device=device, dtype=torch.float32))
    # Explicit lse_layout mismatch must raise ValueError
    with pytest.raises(ValueError, match="does not match"):
        from fa4_amd.kernels.fwd_combine_gfx1201 import run_fa4_combine_gfx1201

        run_fa4_combine_gfx1201(op5, lp5, lse_layout="bhq")
    # Autograd guard on flash_attn_combine
    op_grad = op5.clone().requires_grad_(True)
    with pytest.raises(NotImplementedError, match="Autograd"):
        flash_attn_combine(op_grad, lp5)
    with torch.no_grad():
        flash_attn_combine(op_grad, lp5)

    # (3) Varlen & early-return validation guards (BF16 & FP8)
    q_bf = torch.randn(2, 32, 4, 64, device=device, dtype=torch.bfloat16)
    k_bf = torch.randn(2, 32, 2, 64, device=device, dtype=torch.bfloat16)
    v_bf = torch.randn(2, 32, 2, 64, device=device, dtype=torch.bfloat16)
    empty_cu = torch.empty((0,), dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="length >= 1"):
        flash_attn_varlen_func(
            torch.empty((0, 4, 64), device=device, dtype=torch.bfloat16),
            torch.empty((0, 2, 64), device=device, dtype=torch.bfloat16),
            torch.empty((0, 2, 64), device=device, dtype=torch.bfloat16),
            cu_seqlens_q=empty_cu,
            cu_seqlens_k=empty_cu,
        )
    with pytest.raises(ValueError, match="exceeds 4D q.shape"):
        flash_attn_varlen_func(q_bf, k_bf, v_bf, max_seqlen_q=64)
    with pytest.raises(ValueError, match="exceeds 4D k.shape"):
        flash_attn_varlen_func(q8, k8, v8, max_seqlen_k=128)

    # Wrong out shape must still raise ValueError even when total_q == 0
    cu0 = torch.zeros(2, dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="out must match"):
        run_fa4_fwd_gfx1201(
            torch.empty((0, 4, 64), device=device, dtype=torch.bfloat16),
            torch.empty((0, 2, 64), device=device, dtype=torch.bfloat16),
            torch.empty((0, 2, 64), device=device, dtype=torch.bfloat16),
            cu_seqlens_q=cu0,
            cu_seqlens_k=cu0,
            out=torch.empty((0, 4, 32), device=device, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="out must match"):
        run_fa4_fp8_fwd_gfx1201(
            torch.empty((0, 4, 64), device=device, dtype=torch.float8_e4m3fn),
            torch.empty((0, 2, 64), device=device, dtype=torch.float8_e4m3fn),
            torch.empty((0, 2, 64), device=device, dtype=torch.float8_e4m3fn),
            cu_seqlens_q=cu0,
            cu_seqlens_k=cu0,
            out=torch.empty((0, 4, 32), device=device, dtype=torch.bfloat16),
        )

    # (4) total_k == 0 (NULL data_ptr) + sink + Split-KV (BF16 & FP8)
    cu_q1 = torch.tensor([0, 16], dtype=torch.int32, device=device)
    cu_k0 = torch.tensor([0, 0], dtype=torch.int32, device=device)
    sink = torch.tensor([1.0, 2.0, -1.0, 0.5], device=device)
    for dt in (torch.bfloat16, torch.float8_e4m3fn):
        qt = torch.randn(16, 4, 64, device=device).to(dt)
        kt = torch.empty((0, 2, 64), device=device, dtype=dt)
        vt = torch.empty((0, 2, 64), device=device, dtype=dt)
        o0, l0 = flash_attn_varlen_func(
            qt, kt, vt, cu_seqlens_q=cu_q1, cu_seqlens_k=cu_k0,
            learnable_sink=sink, num_splits=2, return_lse=True,
        )
        assert (o0 == 0).all()
        assert l0 is not None and (l0 - sink[:, None]).abs().max().item() < 1e-4


