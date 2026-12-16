#!/usr/bin/env python3
"""Strix Halo (gfx1151) benchmark harness for fa4-amd: forward prefill, split-KV decode and end-to-end LLM.

Sections (``--sections``, default ``1,2,3``; names also accepted):
  1 / attn_prefill  BF16 forward prefill, fa4-amd vs PyTorch SDPA, plus fp32-reference correctness.
  2 / attn_decode   Split-KV decode (S_q = 1): fa4-amd auto splits (num_splits=0) and num_splits=1, vs SDPA.
                    Accuracy against the fp32 reference is recorded for all three.
  3 / e2e           Random-weight Llama-architecture decoder (Llama-3.2-1B and Llama-3.1-8B shapes). Only the
                    attention backend changes: SDPA vs fa4-amd. Prefill tok/s and decode tok/s per context, plus
                    first-decode-step logits (SDPA vs fa4, graph replay vs eager) computed outside timing.

SDPA GQA: where the installed torch accepts ``enable_gqa=True`` and matches the expanded result, SDPA uses native
GQA in every section. Otherwise K/V are expanded and the reason is recorded. Each cell records its mode.

Timing: GPU events around each call, median of ``--iters`` (decode e2e: ``--decode-iters``, default 30), a
128 MB buffer zeroed between timed iterations (larger than the 32 MB MALL), fixed seeds. Every cell is wrapped:
an OOM or unsupported cell is recorded with its error, partial results are kept, and the run continues.

Output: ``--out PREFIX`` writes ``PREFIX.json`` (raw data, environment, and the mode each cell ran in) and
``PREFIX.md`` (markdown tables). A trailing ``.json`` on ``--out`` is stripped.

Usage:
  python3 bench/bench_gfx1151.py --help
  python3 bench/bench_gfx1151.py --selftest                                  # offline, no GPU, no torch
  python3 bench/bench_gfx1151.py --quick --out /workspace/out/fa4_smoke       # smoke run
  python3 bench/bench_gfx1151.py --sections 1,2 --out /workspace/out/attn     # attention only
  python3 bench/bench_gfx1151.py --out /workspace/out/gfx1151_full            # everything (see README, Reproducing)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(HERE, "..", "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, os.path.normpath(_SRC))

PEAK_BF16_TFLOPS = 59.4  # gfx1151 BF16 peak used for % of peak (task spec)
BW_MEASURED_GBS = 228.0  # measured sustained LPDDR5X bandwidth (task spec)
BW_SPEC_GBS = 256.0  # spec bandwidth (task spec)
FLUSH_BYTES = 128 * 1024 * 1024  # > 32 MB MALL
SECTION_NAMES = {"1": "attn_prefill", "2": "attn_decode", "3": "e2e"}
SECTION_ALIASES = {"attn_prefill": "1", "attn_decode": "2", "e2e": "3"}

# SDPA GQA mode for this run. Filled by probe_sdpa_gqa() in main(); the default is the expanded fallback.
GQA: Dict[str, Any] = {"mode": "repeat_interleave", "reason": "not probed (offline)"}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Strix Halo (gfx1151) benchmark for fa4-amd: prefill, split-KV decode, end-to-end tok/s.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Sections: 1 attn_prefill, 2 attn_decode, 3 e2e. --quick runs a small subset for a smoke test.",
    )
    ap.add_argument("--sections", default="1,2,3", help="comma list of 1,2,3 or names (default: 1,2,3)")
    ap.add_argument("--selftest", action="store_true",
                    help="offline check of the report writer on saved and synthetic results (no GPU, no torch); exits")
    ap.add_argument("--quick", action="store_true", help="small subset: one or two cells per section, 1B e2e only")
    ap.add_argument("--iters", type=int, default=30, help="timed iterations for prefill and attention (default 30)")
    ap.add_argument("--decode-iters", type=int, default=30,
                    help="timed iterations for e2e decode tok/s (default 30, the spec's median of 30)")
    ap.add_argument("--warmup", type=int, default=5, help="untimed warm-up iterations per cell (default 5)")
    ap.add_argument("--out", required=False, default=None,
                    help="output prefix: writes PREFIX.json and PREFIX.md (a trailing .json is stripped)")
    return ap


if __name__ == "__main__" and any(a in ("-h", "--help") for a in sys.argv[1:]):
    # --help works without torch or a GPU (offline check).
    build_parser().print_help()
    sys.exit(0)


def put_once(row: Dict[str, Any], key: str, value: Any) -> None:
    """Write a result key exactly once. A second write would silently replace earlier data (an earlier
    version stored the SDPA probe and the SDPA timing both under row["sdpa"]). Fail loudly instead."""
    if key in row:
        raise KeyError(f"result key {key!r} is already set; each cell key must be written once")
    row[key] = value


# ---------------------------------------------------------------------------
# report writer (no torch needed; also used by --selftest)
# ---------------------------------------------------------------------------


def _g(d: Any, *path: str) -> Any:
    """Nested get that returns None for any missing key or non-dict on the way (partial rows)."""
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return None
        cur = cur[p]
    return cur


def _fmt(v: Any, spec: str) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "n/a"
    try:
        return spec.format(v)
    except (TypeError, ValueError):
        return str(v)


def _acc(a: Any) -> str:
    err, cos = _g({"a": a}, "a", "max_abs_err"), _g({"a": a}, "a", "cosine")
    if err is None and cos is None:
        return "n/a"
    return f"{_fmt(err, '{:.2e}')} / {_fmt(cos, '{:.6f}')}"


def _gap(c: Any) -> str:
    """This backend's top-1 vs top-2 gap; when the top-1s differ, the other side's diff between the two candidates."""
    if not isinstance(c, dict) or c.get("self_top2_gap") is None:
        return "n/a"
    text = _fmt(c.get("self_top2_gap"), "{:.4f}")
    if c.get("candidate_ids"):
        a, b = c["candidate_ids"]
        text += (f" (top-1 differ: {a} vs {b}; other side diff {_fmt(c.get('other_logit_diff_between_top1s'), '{:.4f}')})")
    return text


def _cmp(c: Any) -> str:
    if not isinstance(c, dict):
        return "n/a"
    return f"{_fmt(c.get('cosine'), '{:.6f}')} / {_fmt(c.get('top1_match'), '{}')} / {_fmt(c.get('max_abs_diff'), '{:.2e}')}"


def _status(r: Dict[str, Any]) -> str:
    st = r.get("status")
    if st is None:
        return "n/a"
    if st.get("status") == "ok":
        return "ok"
    return f"{st.get('status')}: {str(st.get('error', ''))[:120]}"


def _gqa_text(info: Any) -> str:
    if not isinstance(info, dict):
        return "n/a"
    mode = info.get("mode", "n/a")
    if info.get("expanded_outside_timing"):
        return f"{mode} (expanded outside timing)"
    if info.get("expanded_inside_forward"):
        return f"{mode} (expanded inside forward)"
    return str(mode)


def markdown(doc: Dict[str, Any]) -> str:
    """Render the result document. Every row renders, including partial and error rows; a missing value is n/a."""
    L: List[str] = []
    L.append("# gfx1151 benchmark (fa4-amd vs SDPA)\n")
    env = doc.get("environment", {})
    gqa = env.get("sdpa_gqa") or {}
    L.append(f"Device: {env.get('device', 'n/a')} ({env.get('gcn_arch', 'n/a')}), torch {env.get('torch', 'n/a')}, "
             f"HIP {env.get('hip', 'n/a')}, {env.get('time_utc', 'n/a')}. Median of N GPU-event runs, "
             f"128 MB flush between runs.")
    L.append(f"SDPA GQA mode: {gqa.get('mode', 'n/a')}"
             + (f" (fallback reason: {gqa['reason']})" if gqa.get("reason") else "") + "\n")
    res = doc.get("sections", {})
    if "attn_prefill" in res:
        L.append("## 1. BF16 forward prefill\n")
        L.append("| case | fa4 ms | fa4 TFLOP/s | fa4 % peak | SDPA ms | SDPA TFLOP/s | SDPA % peak | speedup | "
                 "SDPA backend (probed) | SDPA GQA | fa4 err / cos (vs fp32) | SDPA err / cos (vs fp32) | status |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|")
        for r in res["attn_prefill"]:
            L.append(
                f"| {_g(r, 'case', 'label') or 'n/a'} | {_fmt(_g(r, 'fa4', 'median_ms'), '{:.3f}')} | "
                f"{_fmt(_g(r, 'fa4', 'tflops'), '{:.1f}')} | {_fmt(_g(r, 'fa4', 'pct_peak'), '{:.1f}')} | "
                f"{_fmt(_g(r, 'sdpa', 'median_ms'), '{:.3f}')} | {_fmt(_g(r, 'sdpa', 'tflops'), '{:.1f}')} | "
                f"{_fmt(_g(r, 'sdpa', 'pct_peak'), '{:.1f}')} | {_fmt(r.get('speedup_vs_sdpa'), '{:.2f}')}x | "
                f"{_g(r, 'sdpa_probe', 'sdpa_backend_probed') or 'n/a'} | {_gqa_text(r.get('sdpa_gqa'))} | "
                f"{_acc(r.get('accuracy_fa4'))} | {_acc(r.get('accuracy_sdpa'))} | {_status(r)} |")
        L.append("")
    if "attn_decode" in res:
        L.append("## 2. Split-KV decode (S_q = 1)\n")
        L.append("| case | fa4 auto ms | GB/s (unique KV) | % 228 | % 256 | fa4 splits=1 ms | SDPA ms | "
                 "auto vs splits=1 | auto vs SDPA | SDPA GQA | fa4 auto err / cos | fa4 splits=1 err / cos | "
                 "SDPA err / cos | status |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|")
        for r in res["attn_decode"]:
            L.append(
                f"| {_g(r, 'case', 'label') or 'n/a'} | {_fmt(_g(r, 'fa4_splits_auto', 'median_ms'), '{:.3f}')} | "
                f"{_fmt(_g(r, 'fa4_splits_auto', 'gbs'), '{:.1f}')} | "
                f"{_fmt(_g(r, 'fa4_splits_auto', 'pct_measured_bw'), '{:.1f}')} | "
                f"{_fmt(_g(r, 'fa4_splits_auto', 'pct_spec_bw'), '{:.1f}')} | "
                f"{_fmt(_g(r, 'fa4_splits_1', 'median_ms'), '{:.3f}')} | "
                f"{_fmt(_g(r, 'sdpa', 'median_ms'), '{:.3f}')} | {_fmt(r.get('speedup_vs_splits1'), '{:.2f}')}x | "
                f"{_fmt(r.get('speedup_vs_sdpa'), '{:.2f}')}x | {_gqa_text(r.get('sdpa_gqa'))} | "
                f"{_acc(r.get('accuracy_fa4_auto'))} | {_acc(r.get('accuracy_fa4_splits_1'))} | "
                f"{_acc(r.get('accuracy_sdpa'))} | {_status(r)} |")
        L.append("")
    if "e2e" in res:
        L.append("## 3. End-to-end (random weights, only the attention backend changes)\n")
        L.append("| model | context | backend | prefill tok/s | prefill ms | decode tok/s | decode ms | "
                 "decode mode | decode fallback reason | SDPA GQA | peak GiB | status |")
        L.append("|---|---:|---|---:|---:|---:|---:|---|---|---|---:|---|")
        for r in res["e2e"]:
            L.append(
                f"| {r.get('model', 'n/a')} | {r.get('context', 'n/a')} | {r.get('backend', 'n/a')} | "
                f"{_fmt(_g(r, 'prefill', 'tok_per_s'), '{:.0f}')} | {_fmt(_g(r, 'prefill', 'median_ms'), '{:.1f}')} | "
                f"{_fmt(_g(r, 'decode', 'tok_per_s'), '{:.2f}')} | {_fmt(_g(r, 'decode', 'median_ms'), '{:.3f}')} | "
                f"{_g(r, 'decode', 'mode') or 'n/a'} | {str(r.get('decode_graph_fallback') or 'n/a')[:80]} | "
                f"{_gqa_text(r.get('sdpa_gqa'))} | {_fmt(r.get('prefill_peak_mem_gib'), '{:.2f}')} | {_status(r)} |")
        L.append("")
        L.append("First decode step, outside the timed region. Columns: cosine / top-1 match / max abs diff. "
                 "Top-2 gap is this backend's logit gap between its top-1 and top-2 (prefill / first decode step / "
                 "graph vs eager). A top-1 mismatch also shows the candidate ids and the other side's logit diff "
                 "between them.\n")
        L.append("| model | context | backend | SDPA vs fa4 (first decode step) | graph replay vs eager "
                 "(same backend) | SDPA vs fa4 (prefill last-token logits) | top-2 gap (prefill / first step / graph) |")
        L.append("|---|---:|---|---|---|---|---|")
        for r in res["e2e"]:
            if "model" not in r:
                continue
            L.append(f"| {r['model']} | {r.get('context', 'n/a')} | {r.get('backend', 'n/a')} | "
                     f"{_cmp(r.get('decode_first_step_vs_other_backend'))} | "
                     f"{_cmp(r.get('decode_first_step_graph_vs_eager'))} | "
                     f"{_cmp(r.get('prefill_logits_vs_other_backend') or r.get('agreement_vs_other_backend'))} | "
                     f"{_gap(r.get('prefill_logits_vs_other_backend'))} / {_gap(r.get('decode_first_step_vs_other_backend'))}"
                     f" / {_gap(r.get('decode_first_step_graph_vs_eager'))} |")
        L.append("")
    return "\n".join(L) + "\n"


def parse_sections(text: str) -> List[str]:
    out: List[str] = []
    for tok in text.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        num = SECTION_ALIASES.get(tok, tok)
        if num not in SECTION_NAMES:
            raise SystemExit(f"unknown section {tok!r}; use 1,2,3 or attn_prefill,attn_decode,e2e")
        if num not in out:
            out.append(num)
    return out


def selftest() -> int:
    """Offline check of the report writer (no GPU, no torch).

    Renders a saved smoke JSON (a regression fixture: a real gfx1151 smoke run from before the probe fix,
    so it has no sdpa_probe key), a copy with the current structure, and synthetic partial and error rows for every
    section. Checks the write-once guard."""
    import copy
    import tempfile

    def check(cond: bool, msg: str) -> None:
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            raise SystemExit(1)

    def refuses(fn: Callable[[], Any]) -> bool:
        try:
            fn()
        except KeyError:
            return True
        return False

    fixture = os.path.join(HERE, "fixtures", "gfx1151_smoke_pre_probe.json")
    with open(fixture, encoding="utf-8") as fh:
        smoke = json.load(fh)

    md = markdown(smoke)
    check("## 1. BF16 forward prefill" in md and "## 2. Split-KV decode" in md and "## 3. End-to-end" in md,
          "pre-probe smoke JSON renders all three sections")
    check("| llm-2k-d128-causal |" in md, "prefill rows render")
    check("| n/a | n/a |" in md or "n/a" in md, "rows without newer keys render n/a")

    doc = copy.deepcopy(smoke)
    doc["environment"]["sdpa_gqa"] = {"mode": "enable_gqa", "reason": None}
    for r in doc["sections"]["attn_prefill"]:
        r["sdpa_probe"] = {"sdpa_backend_probed": "FLASH_ATTENTION", "sdpa_kernel_names": []}
        check(isinstance(r["sdpa"], dict) and "median_ms" in r["sdpa"],
              f"timing lives under sdpa for {r['case']['label']}")
    md2 = markdown(doc)
    check("FLASH_ATTENTION" in md2, "probe backend name renders from sdpa_probe")
    check("SDPA GQA mode: enable_gqa" in md2, "header shows the SDPA GQA mode")

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "smoke.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, default=str)
        with open(p, encoding="utf-8") as fh:
            check(markdown(json.load(fh)) == md2, "JSON round trip renders identically")

    # Partial and error rows in every section must render, not raise (review finding 1).
    partial = {
        "environment": {"device": "gfx1151", "sdpa_gqa": {"mode": "repeat_interleave",
                                                          "reason": "enable_gqa unsupported (synthetic)"}},
        "sections": {
            "attn_prefill": [
                {"case": {"label": "p-err"}, "status": {"status": "oom", "error": "OutOfMemoryError: synthetic"}},
                {"case": {"label": "p-partial"}, "accuracy_fa4": {"max_abs_err": 1e-3, "cosine": 0.99},
                 "fa4": {"median_ms": 2.0, "tflops": 10.0, "pct_peak": 16.8},
                 "status": {"status": "error", "error": "RuntimeError: sdpa failed (synthetic)"}},
            ],
            "attn_decode": [
                {"case": {"label": "d-partial"}, "fa4_splits_auto": {"median_ms": 0.5, "gbs": 80.0,
                                                                   "pct_measured_bw": 35.0, "pct_spec_bw": 31.0},
                 "accuracy_fa4_auto": {"max_abs_err": 2e-3, "cosine": 0.999},
                 "status": {"status": "error", "error": "RuntimeError: fa4_splits_1 failed (synthetic)"}},
                {"case": {"label": "d-err"}, "status": {"status": "oom", "error": "OutOfMemoryError: synthetic"}},
            ],
            "e2e": [
                {"model": "m", "context": 2048, "backend": "fa4", "prefill": {"tok_per_s": 900.0, "median_ms": 2.2},
                 "status": {"status": "oom", "error": "OutOfMemoryError: decode (synthetic)"}},
                {"model": "m", "context": 8192, "backend": "sdpa",
                 "status": {"status": "error", "error": "RuntimeError: prefill (synthetic)"}},
            ],
        },
    }
    try:
        md3 = markdown(partial)
        rendered = True
    except Exception as exc:  # pragma: no cover - the check below reports it
        rendered = False
        md3 = f"{type(exc).__name__}: {exc}"
    check(rendered, "partial and error rows render in all three sections without raising")
    check("oom: OutOfMemoryError: synthetic" in md3 and "error: RuntimeError: sdpa failed" in md3,
          "error rows show the status and the error text")
    check("| d-partial |" in md3 and "0.500" in md3 and "n/a" in md3,
          "partial decode row shows completed values and n/a for missing ones")
    check("d-partial" in md3 and "2.00e-03 / 0.999000" in md3, "decode auto accuracy renders for a partial row")
    check("SDPA GQA mode: repeat_interleave (fallback reason: enable_gqa unsupported (synthetic))" in md3,
          "header shows the GQA fallback reason")

    # Decode accuracy for all three variants and the e2e first-step comparisons render when present.
    full = copy.deepcopy(partial)
    full["sections"]["attn_decode"] = [{
        "case": {"label": "d-full"}, "sdpa_gqa": {"mode": "repeat_interleave", "expanded_outside_timing": True},
        "fa4_splits_auto": {"median_ms": 0.5, "gbs": 80.0, "pct_measured_bw": 35.0, "pct_spec_bw": 31.0},
        "fa4_splits_1": {"median_ms": 0.6}, "sdpa": {"median_ms": 1.0},
        "accuracy_fa4_auto": {"max_abs_err": 2e-3, "cosine": 0.999},
        "accuracy_fa4_splits_1": {"max_abs_err": 3e-3, "cosine": 0.998},
        "accuracy_sdpa": {"max_abs_err": 4e-3, "cosine": 0.997},
        "status": {"status": "ok"},
    }]
    full["sections"]["e2e"] = [{
        "model": "m", "context": 2048, "backend": "fa4",
        "prefill": {"tok_per_s": 900.0, "median_ms": 2.2}, "decode": {"tok_per_s": 50.0, "median_ms": 20.0,
                                                                     "mode": "hip_graph"},
        "decode_first_step_vs_other_backend": {"cosine": 0.9999, "top1_match": True, "max_abs_diff": 1e-2},
        "decode_first_step_graph_vs_eager": {"cosine": 1.0, "top1_match": True, "max_abs_diff": 0.0},
        "prefill_logits_vs_other_backend": {"cosine": 0.9998, "top1_match": True, "max_abs_diff": 2e-2},
        "status": {"status": "ok"},
    }]
    full["sections"]["e2e"].append({
        "model": "m", "context": 8192, "backend": "sdpa", "sdpa_gqa": {"mode": "repeat_interleave",
                                                                        "expanded_inside_forward": True,
                                                                        "expanded_outside_timing": False},
        "status": {"status": "ok"},
    })
    full["sections"]["e2e"].append({
        "model": "m", "context": 65536, "backend": "fa4", "status": {"status": "ok"},
        "prefill_logits_vs_other_backend": {"cosine": 0.998926, "top1_match": False, "max_abs_diff": 0.5,
                                            "self_top1_id": 11, "self_top2_id": 22, "self_top2_gap": 0.0312,
                                            "other_top1_id": 22, "other_top2_id": 11, "other_top2_gap": 0.0101,
                                            "candidate_ids": [11, 22], "other_logit_diff_between_top1s": -0.0101},
        "decode_first_step_vs_other_backend": {"cosine": 0.9999, "top1_match": True, "max_abs_diff": 1e-2,
                                               "self_top1_id": 5, "self_top2_id": 6, "self_top2_gap": 1.25},
    })
    md4 = markdown(full)
    check("0.0312 (top-1 differ: 11 vs 22; other side diff -0.0101)" in md4,
          "top-2 gap column shows the near-tie and the other side's candidate diff on a top-1 mismatch")
    check("| 1.2500 |" in md4 or " 1.2500 / n/a" in md4 or "1.2500" in md4.split("## 3. End-to-end")[1],
          "top-2 gap renders for a matching top-1 without a candidate diff")
    check("repeat_interleave (expanded inside forward)" in md4 and "repeat_interleave (expanded outside timing)"
          not in md4.split("## 3. End-to-end")[1],
          "e2e fallback row renders as expanded inside forward, not outside timing")
    check("3.00e-03 / 0.998000" in md4 and "4.00e-03 / 0.997000" in md4,
          "decode splits=1 and SDPA accuracy render in their own columns")
    check("0.999900 / True / 1.00e-02" in md4 and "1.000000 / True / 0.00e+00" in md4,
          "e2e first-step SDPA-vs-fa4 and graph-vs-eager comparisons render")

    # Write-once guard: the probe and the timing share no key; a second write to any key is refused.
    row: Dict[str, Any] = {}
    put_once(row, "sdpa_probe", {"sdpa_backend_probed": "FLASH_ATTENTION"})
    put_once(row, "sdpa", {"median_ms": 1.0})
    check("sdpa_probe" in row and row["sdpa"]["median_ms"] == 1.0, "probe and timing coexist under separate keys")
    check(refuses(lambda: put_once(row, "sdpa", {"median_ms": 2.0})), "put_once refuses a second write to a key")
    check(refuses(lambda: put_once(row, "status", {"status": "ok"}) or put_once(row, "status", {"status": "error"})),
          "status is written once (a second status write is refused)")
    print("bench_gfx1151 selftest: PASS")
    return 0


# --selftest runs offline too: the report writer needs no torch.
if __name__ == "__main__" and "--selftest" in sys.argv[1:]:
    sys.exit(selftest())

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

from fa4_amd import flash_attn_func  # noqa: E402


# ---------------------------------------------------------------------------
# timing and helpers
# ---------------------------------------------------------------------------


def time_gpu(fn: Callable[[], Any], iters: int, warmup: int, flush: torch.Tensor) -> Dict[str, float]:
    """Median (and min/max) GPU-event time in ms over ``iters`` runs, with a 128 MB flush before each run."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: List[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        flush.zero_()
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return {"median_ms": statistics.median(times), "min_ms": min(times), "max_ms": max(times), "iters": iters}


def ref_attention_fp32(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    """fp32 reference. q (B,S,H,D), k/v (B,Skv,Hkv,D) -> (B,S,H,D). Loops over heads to bound memory."""
    B, S, H, D = q.shape
    Skv, Hkv = k.shape[1], k.shape[2]
    g = H // Hkv
    out = torch.empty(B, S, H, D, dtype=torch.float32, device=q.device)
    mask = None
    if causal:
        assert S == Skv, "reference causal mask assumes Sq == Skv"
        mask = torch.ones(S, Skv, dtype=torch.bool, device=q.device).triu(1)
    scale = D ** -0.5
    for h in range(H):
        kh = k[:, :, h // g].float()
        vh = v[:, :, h // g].float()
        s = torch.matmul(q[:, :, h].float(), kh.transpose(1, 2)) * scale
        if mask is not None:
            s = s.masked_fill(mask, float("-inf"))
        out[:, :, h] = torch.matmul(torch.softmax(s, dim=-1), vh)
    return out


def accuracy(actual: torch.Tensor, ref: torch.Tensor) -> Dict[str, float]:
    a = actual.float().reshape(-1)
    r = ref.float().reshape(-1)
    return {
        "max_abs_err": float((a - r).abs().max().item()),
        "cosine": float(F.cosine_similarity(a, r, dim=0).item()),
    }


def compare_logits(own: torch.Tensor, other: torch.Tensor) -> Dict[str, Any]:
    """Compare this backend's logits (``own``) with the other backend's (``other``).

    Records top-1 and top-2 ids and the logit gap between them for both sides. When the top-1s differ, also records
    the candidate ids (own top-1, other top-1) and the other side's logit difference between those two candidates."""
    a = own.float().reshape(-1)
    b = other.float().reshape(-1)
    a_vals, a_idx = torch.topk(a, 2)
    b_vals, b_idx = torch.topk(b, 2)
    a1, a2, b1, b2 = int(a_idx[0]), int(a_idx[1]), int(b_idx[0]), int(b_idx[1])
    out: Dict[str, Any] = {
        "cosine": float(F.cosine_similarity(a, b, dim=0).item()),
        "top1_match": a1 == b1,
        "max_abs_diff": float((a - b).abs().max().item()),
        "self_top1_id": a1,
        "self_top2_id": a2,
        "self_top2_gap": float((a_vals[0] - a_vals[1]).item()),
        "other_top1_id": b1,
        "other_top2_id": b2,
        "other_top2_gap": float((b_vals[0] - b_vals[1]).item()),
    }
    if a1 != b1:
        out["candidate_ids"] = [a1, b1]
        out["other_logit_diff_between_top1s"] = float((b[a1] - b[b1]).item())
    return out


def probe_sdpa_gqa() -> Dict[str, Any]:
    """Native GQA (enable_gqa=True) is used only if this torch accepts it and matches the expanded result."""
    try:
        torch.manual_seed(0)
        q = torch.randn(1, 8, 128, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 2, 128, 64, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, 2, 128, 64, device="cuda", dtype=torch.bfloat16)
        native = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        expanded = F.scaled_dot_product_attention(q, k.repeat_interleave(4, dim=1), v.repeat_interleave(4, dim=1),
                                                  is_causal=True)
        torch.cuda.synchronize()
        err = float((native.float() - expanded.float()).abs().max().item())
        if err < 5e-2:
            return {"mode": "enable_gqa", "reason": None, "probe_max_abs_err": err, "torch": torch.__version__}
        return {"mode": "repeat_interleave", "reason": f"enable_gqa result differs from expanded (max abs {err:.3e})",
                "torch": torch.__version__}
    except TypeError as exc:
        return {"mode": "repeat_interleave", "reason": f"torch SDPA has no enable_gqa: {str(exc)[:160]}",
                "torch": torch.__version__}
    except Exception as exc:
        return {"mode": "repeat_interleave", "reason": f"enable_gqa unsupported: {type(exc).__name__}: "
                                                       f"{str(exc)[:160]}", "torch": torch.__version__}


def make_sdpa_fn(q_bhsd: torch.Tensor, k_bhsd: torch.Tensor, v_bhsd: torch.Tensor, causal: bool,
                 g: int) -> Tuple[Callable[[], torch.Tensor], Dict[str, Any]]:
    """SDPA call for sections 1 and 2 on (B,H,S,D) inputs. Native GQA when GQA mode allows it; otherwise K/V are
    expanded here, outside the timed call, and the record says so."""
    if g > 1 and GQA["mode"] == "enable_gqa":
        return (lambda: F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, is_causal=causal, enable_gqa=True),
                {"mode": "enable_gqa", "expanded_outside_timing": False})
    if g > 1:
        ke = k_bhsd.repeat_interleave(g, dim=1).contiguous()
        ve = v_bhsd.repeat_interleave(g, dim=1).contiguous()
        return (lambda: F.scaled_dot_product_attention(q_bhsd, ke, ve, is_causal=causal),
                {"mode": "repeat_interleave", "expanded_outside_timing": True, "reason": GQA.get("reason")})
    return (lambda: F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, is_causal=causal),
            {"mode": "mha", "expanded_outside_timing": False})


def sdpa_backend_probe(call: Callable[[], Any]) -> Dict[str, Any]:
    """Which SDPA backend the default selection reaches. Probes each backend alone in priority order; the first
    that accepts the call is recorded. Also captures the CUDA kernel names of one default call (best effort)."""
    accepted = None
    for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"):
        backend = getattr(SDPBackend, name, None)
        if backend is None:
            continue
        try:
            with sdpa_kernel([backend]):
                call()
            torch.cuda.synchronize()
            accepted = name
            break
        except Exception:
            continue
    kernels: List[str] = []
    try:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            call()
            torch.cuda.synchronize()
        seen: List[str] = []
        for ev in prof.events():
            low = ev.name.lower()
            if any(s in low for s in ("attention", "flash", "aotriton", "fmha", "sdpa")):
                if ev.name[:160] not in seen:
                    seen.append(ev.name[:160])
        kernels = seen[:3]
    except Exception as exc:  # profiler is optional
        kernels = [f"profiler unavailable: {type(exc).__name__}"]
    return {"sdpa_backend_probed": accepted, "sdpa_kernel_names": kernels}


def gib(nbytes: int) -> float:
    return nbytes / (1024 ** 3)


def peak_mem_gib() -> float:
    return gib(torch.cuda.max_memory_allocated())


def cell_error(exc: BaseException) -> Dict[str, str]:
    oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
    return {"status": "oom" if oom else "error", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}


def finish_cell(row: Dict[str, Any], exc: Optional[BaseException] = None) -> None:
    """The one place a cell's status is written: ok, or the error/oom record. Partial results are kept."""
    put_once(row, "status", {"status": "ok"} if exc is None else cell_error(exc))


def free_cell() -> None:
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# section 1: BF16 forward prefill
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrefillCase:
    label: str
    seqlen: int
    hq: int
    hkv: int
    d: int
    causal: bool


PREFILL_CASES: Tuple[PrefillCase, ...] = (
    PrefillCase("llm-2k-d128-causal", 2048, 32, 32, 128, True),
    PrefillCase("llm-4k-d128-causal", 4096, 32, 32, 128, True),
    PrefillCase("llm-8k-d128-causal", 8192, 32, 32, 128, True),
    PrefillCase("gqa4-2k-d128-causal", 2048, 32, 8, 128, True),
    PrefillCase("gqa4-4k-d128-causal", 4096, 32, 8, 128, True),
    PrefillCase("gqa4-8k-d128-causal", 8192, 32, 8, 128, True),
    PrefillCase("llm-2k-d128-noncausal", 2048, 32, 32, 128, False),
    PrefillCase("dit-4k-d128", 4096, 24, 24, 128, False),
    PrefillCase("dit-2k-d64", 2048, 38, 38, 64, False),
    PrefillCase("qwen4-2k-d256-gqa8-causal", 2048, 16, 2, 256, True),
    PrefillCase("qwen4-8k-d256-gqa8-causal", 8192, 16, 2, 256, True),
)
PREFILL_QUICK = ("llm-2k-d128-causal", "qwen4-2k-d256-gqa8-causal")


def run_section_prefill(args, flush: torch.Tensor) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    cases = [c for c in PREFILL_CASES if (not args.quick or c.label in PREFILL_QUICK)]
    for case in cases:
        row: Dict[str, Any] = {"case": asdict(case), "batch": 1}
        try:
            torch.manual_seed(1234)
            q = torch.randn(1, case.seqlen, case.hq, case.d, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(1, case.seqlen, case.hkv, case.d, device="cuda", dtype=torch.bfloat16)
            v = torch.randn(1, case.seqlen, case.hkv, case.d, device="cuda", dtype=torch.bfloat16)
            g = case.hq // case.hkv
            qs = q.transpose(1, 2).contiguous()
            ks = k.transpose(1, 2).contiguous()
            vs = v.transpose(1, 2).contiguous()
            sdpa_fn, gqa_info = make_sdpa_fn(qs, ks, vs, case.causal, g)
            row["sdpa_gqa"] = gqa_info

            ref = ref_attention_fp32(q, k, v, case.causal)
            flops = 4.0 * case.hq * case.seqlen * case.seqlen * case.d * (0.5 if case.causal else 1.0)

            def fa4_call():
                return flash_attn_func(q, k, v, causal=case.causal, num_splits=1)

            out_fa4 = fa4_call()
            out_fa4 = out_fa4[0] if isinstance(out_fa4, tuple) else out_fa4
            out_sdpa = sdpa_fn().transpose(1, 2)
            put_once(row, "accuracy_fa4", accuracy(out_fa4, ref))
            put_once(row, "accuracy_sdpa", accuracy(out_sdpa, ref))
            put_once(row, "sdpa_probe", sdpa_backend_probe(sdpa_fn))
            del out_fa4, out_sdpa

            for name, fn in (("fa4", fa4_call), ("sdpa", sdpa_fn)):
                torch.cuda.reset_peak_memory_stats()
                t = time_gpu(fn, args.iters, args.warmup, flush)
                tf = flops / (t["median_ms"] * 1e-3) / 1e12
                put_once(row, name, {**t, "tflops": tf, "pct_peak": 100.0 * tf / PEAK_BF16_TFLOPS,
                                     "peak_mem_gib": peak_mem_gib(), "mode": "eager"})
            put_once(row, "speedup_vs_sdpa", row["sdpa"]["median_ms"] / row["fa4"]["median_ms"])
            finish_cell(row)
        except Exception as exc:
            finish_cell(row, exc)
            traceback.print_exc(limit=2)
        rows.append(row)
        print(f"[bench] prefill {case.label}: "
              f"fa4 {_fmt(_g(row, 'fa4', 'median_ms'), '{:.3f}')} ms, "
              f"sdpa {_fmt(_g(row, 'sdpa', 'median_ms'), '{:.3f}')} ms", flush=True)
        free_cell()
    return rows


# ---------------------------------------------------------------------------
# section 2: split-KV decode
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecodeCase:
    label: str
    batch: int
    hq: int
    hkv: int
    d: int
    skv: int


DECODE_CASES: Tuple[DecodeCase, ...] = (
    DecodeCase("b1-hkv8-hq32-d128-skv8k", 1, 32, 8, 128, 8192),
    DecodeCase("b1-hkv8-hq32-d128-skv16k", 1, 32, 8, 128, 16384),
    DecodeCase("b1-hkv8-hq32-d128-skv32k", 1, 32, 8, 128, 32768),
    DecodeCase("b1-hkv8-hq32-d128-skv64k", 1, 32, 8, 128, 65536),
    # Hq is not given in the spec for B=4 Hkv=4; Hq=16 (GQA 4) is assumed.
    DecodeCase("b4-hkv4-hq16-d128-skv16k", 4, 16, 4, 128, 16384),
    DecodeCase("b1-hkv2-hq16-d256-skv32k", 1, 16, 2, 256, 32768),
)


def run_section_decode(args, flush: torch.Tensor) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    cases = DECODE_CASES[:1] if args.quick else DECODE_CASES
    for case in cases:
        row: Dict[str, Any] = {"case": asdict(case)}
        try:
            torch.manual_seed(1234)
            B, Hq, Hkv, D, Skv = case.batch, case.hq, case.hkv, case.d, case.skv
            g = Hq // Hkv
            q = torch.randn(B, 1, Hq, D, device="cuda", dtype=torch.bfloat16)
            kc = torch.randn(B, Skv, Hkv, D, device="cuda", dtype=torch.bfloat16)
            vc = torch.randn(B, Skv, Hkv, D, device="cuda", dtype=torch.bfloat16)
            # Unique KV bytes per decode step (what the kernel must stream); used for effective GB/s.
            kv_bytes = 2 * B * Skv * Hkv * D * 2
            put_once(row, "kv_bytes", kv_bytes)

            ref = ref_attention_fp32(q, kc, vc, causal=False)
            qs = q.transpose(1, 2).contiguous()  # (B,Hq,1,D)
            sdpa_fn, gqa_info = make_sdpa_fn(qs, kc.transpose(1, 2).contiguous(),
                                             vc.transpose(1, 2).contiguous(), False, g)
            row["sdpa_gqa"] = gqa_info

            def fa4_auto():
                return flash_attn_func(q, kc, vc, causal=False, num_splits=0)

            def fa4_one():
                return flash_attn_func(q, kc, vc, causal=False, num_splits=1)

            def out_of(o):
                o = o[0] if isinstance(o, tuple) else o
                return o

            # Accuracy for all three variants against the fp32 reference (outside timing).
            put_once(row, "accuracy_fa4_auto", accuracy(out_of(fa4_auto()), ref))
            put_once(row, "accuracy_fa4_splits_1", accuracy(out_of(fa4_one()), ref))
            put_once(row, "accuracy_sdpa", accuracy(sdpa_fn().transpose(1, 2), ref))
            put_once(row, "sdpa_probe", sdpa_backend_probe(sdpa_fn))

            for name, fn in (("fa4_splits_auto", fa4_auto), ("fa4_splits_1", fa4_one), ("sdpa", sdpa_fn)):
                torch.cuda.reset_peak_memory_stats()
                t = time_gpu(fn, args.iters, args.warmup, flush)
                gbs = kv_bytes / (t["median_ms"] * 1e-3) / 1e9
                put_once(row, name, {**t, "gbs": gbs, "pct_measured_bw": 100.0 * gbs / BW_MEASURED_GBS,
                                     "pct_spec_bw": 100.0 * gbs / BW_SPEC_GBS, "peak_mem_gib": peak_mem_gib(),
                                     "mode": "eager"})
            put_once(row, "speedup_vs_splits1", row["fa4_splits_1"]["median_ms"] / row["fa4_splits_auto"]["median_ms"])
            put_once(row, "speedup_vs_sdpa", row["sdpa"]["median_ms"] / row["fa4_splits_auto"]["median_ms"])
            finish_cell(row)
        except Exception as exc:
            finish_cell(row, exc)
            traceback.print_exc(limit=2)
        rows.append(row)
        print(f"[bench] decode {case.label}: "
              f"auto {_fmt(_g(row, 'fa4_splits_auto', 'median_ms'), '{:.3f}')} ms", flush=True)
        free_cell()
    return rows


# ---------------------------------------------------------------------------
# section 3: end-to-end decoder (random weights; attention backend is the only variable)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelCfg:
    name: str
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    vocab: int
    rope_theta: float


LLAMA_1B = ModelCfg("llama3.2-1b-arch", 16, 2048, 32, 8, 64, 8192, 128256, 500000.0)
LLAMA_8B = ModelCfg("llama3.1-8b-arch", 32, 4096, 32, 8, 128, 14336, 128256, 500000.0)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, device="cuda", dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


def rope_tables(head_dim: int, max_pos: int, theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device="cuda") / head_dim))
    t = torch.arange(max_pos, dtype=torch.float32, device="cuda")
    freqs = torch.outer(t, inv)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x (B,S,H,D); cos/sin (S,D). Rotate-half convention."""
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    rot = torch.cat((-x2, x1), dim=-1)
    return x * cos[None, :, None, :] + rot * sin[None, :, None, :]


class Block(nn.Module):
    def __init__(self, c: ModelCfg):
        super().__init__()
        dt = dict(device="cuda", dtype=torch.bfloat16)
        self.attn_norm = RMSNorm(c.hidden)
        self.wq = nn.Linear(c.hidden, c.heads * c.head_dim, bias=False, **dt)
        self.wk = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False, **dt)
        self.wv = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False, **dt)
        self.wo = nn.Linear(c.heads * c.head_dim, c.hidden, bias=False, **dt)
        self.ffn_norm = RMSNorm(c.hidden)
        self.w_gate = nn.Linear(c.hidden, c.ffn, bias=False, **dt)
        self.w_up = nn.Linear(c.hidden, c.ffn, bias=False, **dt)
        self.w_down = nn.Linear(c.ffn, c.hidden, bias=False, **dt)
        for lin in (self.wq, self.wk, self.wv, self.wo, self.w_gate, self.w_up, self.w_down):
            nn.init.normal_(lin.weight, std=0.02)

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def _sdpa_model(q_bhsd: torch.Tensor, k_bhsd: torch.Tensor, v_bhsd: torch.Tensor, causal: bool) -> torch.Tensor:
    """SDPA in the model: native GQA when the probe allows it; otherwise HF-style repeat_kv inside the forward."""
    g = q_bhsd.shape[1] // k_bhsd.shape[1]
    if g > 1 and GQA["mode"] == "enable_gqa":
        return F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, is_causal=causal, enable_gqa=True)
    if g > 1:
        k_bhsd = k_bhsd.repeat_interleave(g, dim=1)
        v_bhsd = v_bhsd.repeat_interleave(g, dim=1)
    return F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, is_causal=causal)


class Backend:
    """Attention and KV-cache layout for one backend. Only this changes between the two runs."""

    name = "base"

    def cache_shape(self, B: int, S: int, Hkv: int, D: int) -> Tuple[int, ...]:
        raise NotImplementedError

    def write(self, cache_t: torch.Tensor, x: torch.Tensor, pos: int) -> None:
        raise NotImplementedError

    def prefill(self, q, k, v):
        raise NotImplementedError

    def decode(self, q, kc, vc):
        raise NotImplementedError


class SdpaBackend(Backend):
    name = "sdpa"

    def cache_shape(self, B, S, Hkv, D):
        return (B, Hkv, S, D)

    def write(self, cache_t, x, pos):  # x (B,S,Hkv,D) -> cache (B,Hkv,Smax,D)
        cache_t[:, :, pos:pos + x.shape[1]] = x.transpose(1, 2)

    def prefill(self, q, k, v):  # q (B,S,H,D), k/v (B,S,Hkv,D)
        o = _sdpa_model(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True)
        return o.transpose(1, 2)

    def decode(self, q, kc, vc):  # q (B,1,H,D), kc/vc (B,Hkv,S,D)
        o = _sdpa_model(q.transpose(1, 2), kc, vc, causal=False)
        return o.transpose(1, 2)


class Fa4Backend(Backend):
    name = "fa4"

    def cache_shape(self, B, S, Hkv, D):
        return (B, S, Hkv, D)

    def write(self, cache_t, x, pos):
        cache_t[:, pos:pos + x.shape[1]] = x

    def prefill(self, q, k, v):
        o = flash_attn_func(q, k, v, causal=True, num_splits=1)
        return o[0] if isinstance(o, tuple) else o

    def decode(self, q, kc, vc):
        o = flash_attn_func(q, kc, vc, causal=False, num_splits=0)
        return o[0] if isinstance(o, tuple) else o


class Decoder(nn.Module):
    def __init__(self, c: ModelCfg, max_pos: int):
        super().__init__()
        self.cfg = c
        self.emb = nn.Embedding(c.vocab, c.hidden, device="cuda", dtype=torch.bfloat16)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = RMSNorm(c.hidden)
        self.lm_head = nn.Linear(c.hidden, c.vocab, bias=False, device="cuda", dtype=torch.bfloat16)
        nn.init.normal_(self.lm_head.weight, std=0.02)
        self.cos, self.sin = rope_tables(c.head_dim, max_pos, c.rope_theta)
        self.backend: Backend = SdpaBackend()

    def forward(self, tokens: torch.Tensor, mode: str, pos: int, cache: Optional[List[torch.Tensor]]):
        """mode 'prefill': tokens (B,S), pos 0. mode 'decode': tokens (B,1), writes KV at ``pos``.
        Returns last-token logits (B, vocab). ``cache`` is a list of per-layer K/V tensors (K at 2*i, V at 2*i+1),
        or None."""
        c = self.cfg
        B, S = tokens.shape
        x = self.emb(tokens)
        cos = self.cos[pos:pos + S]
        sin = self.sin[pos:pos + S]
        be = self.backend
        for i, blk in enumerate(self.blocks):
            h = blk.attn_norm(x)
            q = blk.wq(h).view(B, S, c.heads, c.head_dim)
            k = blk.wk(h).view(B, S, c.kv_heads, c.head_dim)
            v = blk.wv(h).view(B, S, c.kv_heads, c.head_dim)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            if cache is not None:
                be.write(cache[2 * i], k, pos)
                be.write(cache[2 * i + 1], v, pos)
            if mode == "prefill":
                o = be.prefill(q, k, v)
            else:
                o = be.decode(q, cache[2 * i], cache[2 * i + 1])
            x = x + blk.wo(o.reshape(B, S, c.heads * c.head_dim))
            x = x + blk.mlp(blk.ffn_norm(x))
        x = self.norm(x[:, -1:])
        return self.lm_head(x)[:, -1]


def set_backend(model: Decoder, name: str) -> None:
    model.backend = SdpaBackend() if name == "sdpa" else Fa4Backend()


def alloc_cache(model: Decoder, B: int, S: int, backend_name: str) -> List[torch.Tensor]:
    be = SdpaBackend() if backend_name == "sdpa" else Fa4Backend()
    c = model.cfg
    shape = be.cache_shape(B, S, c.kv_heads, c.head_dim)
    out: List[torch.Tensor] = []
    for _ in range(c.layers):
        out.append(torch.zeros(shape, device="cuda", dtype=torch.bfloat16))
        out.append(torch.zeros(shape, device="cuda", dtype=torch.bfloat16))
    return out


def try_graph(fn: Callable[[], Any]) -> Tuple[Optional[torch.cuda.CUDAGraph], Any, Optional[str]]:
    """Capture ``fn`` into a HIP graph. Returns (graph, captured_output, None) or (None, None, reason)."""
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = fn()
        torch.cuda.synchronize()
        return g, out, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {str(exc)[:200]}"


def e2e_cell(model: Decoder, cfg: ModelCfg, ctx: int, backend_name: str, args, flush: torch.Tensor,
             held: Dict[Tuple[str, int, str], Dict[str, torch.Tensor]]) -> Dict[str, Any]:
    """One (model, context, backend) cell. Every key is written once; status is set once at the end."""
    row: Dict[str, Any] = {"model": cfg.name, "context": ctx, "backend": backend_name}
    tensors: Dict[str, torch.Tensor] = {}
    held[(cfg.name, ctx, backend_name)] = tensors
    if backend_name == "sdpa":
        put_once(row, "sdpa_gqa", {"mode": GQA["mode"], "reason": GQA.get("reason"),
                                   "expanded_outside_timing": False,
                                   "expanded_inside_forward": GQA["mode"] != "enable_gqa"})
    else:
        put_once(row, "sdpa_gqa", {"mode": "native (fa4-amd)", "expanded_outside_timing": False})
    try:
        set_backend(model, backend_name)
        torch.manual_seed(1234)
        tokens = torch.randint(0, cfg.vocab, (1, ctx), device="cuda")
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            tensors["prefill_logits"] = model.forward(tokens, "prefill", 0, None)[0].float().clone()
            pf = time_gpu(lambda: model.forward(tokens, "prefill", 0, None), args.iters, args.warmup, flush)
            pf["tok_per_s"] = ctx * 1000.0 / pf["median_ms"]
            pf["mode"] = "eager"
            pf["peak_mem_gib"] = peak_mem_gib()
            put_once(row, "prefill", pf)
            put_once(row, "prefill_peak_mem_gib", pf["peak_mem_gib"])

            # Decode: fill the cache with the context (prefill with cache), then one token at position ctx.
            cache = alloc_cache(model, 1, ctx + 1, backend_name)
            model.forward(tokens, "prefill", 0, cache)
            step_tok = tokens[:, :1]

            def step():
                return model.forward(step_tok, "decode", ctx, cache)

            # First decode step, eager, outside the timed region. Graph replay is compared against this.
            tensors["decode_eager"] = step()[0].float().clone()

            torch.cuda.reset_peak_memory_stats()
            graph, graph_out, reason = try_graph(step)
            if graph is not None:
                graph.replay()
                torch.cuda.synchronize()
                put_once(row, "decode_first_step_graph_vs_eager",
                         compare_logits(graph_out[0], tensors["decode_eager"]))
                d = time_gpu(graph.replay, args.decode_iters, args.warmup, flush)
                mode = "hip_graph"
            else:
                put_once(row, "decode_graph_fallback", reason)
                d = time_gpu(step, args.decode_iters, args.warmup, flush)
                mode = "eager"
            graph = None
            graph_out = None
            d["tok_per_s"] = 1000.0 / d["median_ms"]
            d["mode"] = mode
            d["peak_mem_gib"] = peak_mem_gib()
            put_once(row, "decode", d)
            cache = None
        finish_cell(row)
    except Exception as exc:
        finish_cell(row, exc)
        traceback.print_exc(limit=2)
    return row


def run_section_e2e(args, flush: torch.Tensor) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    configs = [(LLAMA_1B, [2048, 8192, 32768, 65536, 131072]), (LLAMA_8B, [2048, 8192, 32768, 65536])]
    if args.quick:
        configs = [(LLAMA_1B, [2048, 8192])]
    for cfg, contexts in configs:
        max_ctx = max(contexts)
        torch.manual_seed(1234)
        try:
            model = Decoder(cfg, max_pos=max_ctx + 2)
        except Exception as exc:
            rows.append({"model": cfg.name, "status": cell_error(exc)})
            free_cell()
            continue
        held: Dict[Tuple[str, int, str], Dict[str, torch.Tensor]] = {}
        for ctx in contexts:
            cells: Dict[str, Dict[str, Any]] = {}
            for backend_name in ("sdpa", "fa4"):
                row = e2e_cell(model, cfg, ctx, backend_name, args, flush, held)
                cells[backend_name] = row
                rows.append(row)
                print(f"[bench] e2e {cfg.name} ctx={ctx} {backend_name}: "
                      f"prefill {_fmt(_g(row, 'prefill', 'tok_per_s'), '{:.0f}')} tok/s, "
                      f"decode {_fmt(_g(row, 'decode', 'tok_per_s'), '{:.1f}')} tok/s "
                      f"[{_g(row, 'decode', 'mode') or '-'}]", flush=True)
                free_cell()
            # Cross-backend comparisons, computed after both cells, outside the timed regions.
            a, b = held.get((cfg.name, ctx, "sdpa"), {}), held.get((cfg.name, ctx, "fa4"), {})
            if "prefill_logits" in a and "prefill_logits" in b:
                put_once(cells["sdpa"], "prefill_logits_vs_other_backend", compare_logits(a["prefill_logits"],
                                                                                          b["prefill_logits"]))
                put_once(cells["fa4"], "prefill_logits_vs_other_backend", compare_logits(b["prefill_logits"],
                                                                                         a["prefill_logits"]))
            if "decode_eager" in a and "decode_eager" in b:
                put_once(cells["sdpa"], "decode_first_step_vs_other_backend",
                         compare_logits(a["decode_eager"], b["decode_eager"]))
                put_once(cells["fa4"], "decode_first_step_vs_other_backend",
                         compare_logits(b["decode_eager"], a["decode_eager"]))
        held.clear()
        model = None
        free_cell()
    return rows


# ---------------------------------------------------------------------------
# environment, output, CLI
# ---------------------------------------------------------------------------


def environment() -> Dict[str, Any]:
    env: Dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "host": platform.node(),
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sdpa_gqa": dict(GQA),
    }
    try:
        p = torch.cuda.get_device_properties(0)
        env["device"] = p.name
        env["gcn_arch"] = getattr(p, "gcnArchName", None)
        env["total_mem_gib"] = gib(p.total_memory)
        env["multi_processor_count"] = p.multi_processor_count
    except Exception as exc:
        env["device_error"] = str(exc)[:200]
    try:
        import fa4_amd

        env["fa4_amd_file"] = getattr(fa4_amd, "__file__", None)
    except Exception:
        pass
    return env


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.out:
        build_parser().error("--out is required")
    if args.quick:
        args.iters, args.decode_iters, args.warmup = min(args.iters, 3), min(args.decode_iters, 3), min(args.warmup, 1)
    sections = parse_sections(args.sections)
    if not torch.cuda.is_available():
        print("bench_gfx1151: no GPU visible (torch.cuda.is_available() is False)", file=sys.stderr)
        return 2
    GQA.clear()
    GQA.update(probe_sdpa_gqa())
    print(f"[bench] SDPA GQA mode: {GQA['mode']}" + (f" ({GQA['reason']})" if GQA.get("reason") else ""), flush=True)
    flush = torch.empty(FLUSH_BYTES // 4, dtype=torch.float32, device="cuda")
    doc: Dict[str, Any] = {
        "environment": environment(),
        "args": {k: v for k, v in vars(args).items()},
        "constants": {"peak_bf16_tflops": PEAK_BF16_TFLOPS, "bw_measured_gbs": BW_MEASURED_GBS,
                      "bw_spec_gbs": BW_SPEC_GBS, "flush_bytes": FLUSH_BYTES},
        "sections": {},
    }
    runners = {"1": run_section_prefill, "2": run_section_decode, "3": run_section_e2e}
    for num in sections:
        name = SECTION_NAMES[num]
        t0 = time.time()
        print(f"[bench] section {num} ({name}) start", flush=True)
        doc["sections"][name] = runners[num](args, flush)
        doc["sections"][name + "_elapsed_s"] = time.time() - t0
    base = args.out[:-5] if args.out.endswith(".json") else args.out
    os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
    with open(base + ".json", "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, default=str)
    with open(base + ".md", "w", encoding="utf-8") as fh:
        fh.write(markdown(doc))
    print(f"[bench] wrote {base}.json and {base}.md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
