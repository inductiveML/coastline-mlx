"""Tests for Coastline MLX Inkling-2-Mini (`inkling2_loop`) variable-rate runtime & server integration."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from coastline_mlx.hub import detect_model_arch
from coastline_mlx.inkling2 import (
    BYTES_PER_BLOCK,
    CANONICAL_RATES,
    var_tg8k_dense_gemv,
    var_tg8k_dense_qkvg,
    var_tg8k_moe_2d,
    var_tg8k_moe_dedup_smallb,
    var_tg8k_moe_gate_up_2d,
    var_tg8k_moe_gate_up_dedup_smallb,
    var_unpack_indices,
)
from coastline_mlx.inkling2.gemv import gpu_build_dedup_csr
from coastline_mlx.server import _decode_inkling2_display, _normalize_reasoning_effort


def test_detect_model_arch_inkling2(tmp_path: Path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"model_type": "inkling2_loop"}), encoding="utf-8")
    assert detect_model_arch(tmp_path) == "inkling2_loop"

    cfg.write_text(json.dumps({"text_config": {"model_type": "inkling2_loop"}}), encoding="utf-8")
    assert detect_model_arch(tmp_path) == "inkling2_loop"


def test_reasoning_effort_and_think_display_formatting():
    assert _normalize_reasoning_effort("off", None) == "none"
    assert _normalize_reasoning_effort("medium", None) == "medium"
    assert _normalize_reasoning_effort(None, False) == "none"
    assert _normalize_reasoning_effort(None, True) == "high"
    assert _normalize_reasoning_effort(None, None) is None

    class _FakeTok:
        def decode(self, ids, skip_special_tokens=False):
            return (
                "<|message_model|><|content_thinking|>Step 1.<|end_message|>"
                "<|message_model|><|content_text|>Answer.<|end_message|>"
            )

    assert _decode_inkling2_display(_FakeTok(), [1, 2]) == "<think>\nStep 1.\n</think>\n\nAnswer."


def test_nine_rate_unpack_and_b1_b5_exact_parity():
    """Verify all 9 variable rates (0.75-3.00 bpw) unpack cleanly and B=1 vs B=5 matches to 0.0."""
    rng = np.random.default_rng(42)
    luts = mx.array(rng.standard_normal((16, 4096)).astype(np.float16))
    M, N = 1152, 2304
    mt, kt = M // 16, N // 16

    chunks, offs, rids, cids = [], [], [], []
    off = 0
    for rid, _ in enumerate(CANONICAL_RATES):
        bpb = BYTES_PER_BLOCK[rid]
        raw = rng.integers(0, 256, size=(16, bpb), dtype=np.uint8)
        idx = var_unpack_indices(mx.array(raw.reshape(-1)), rate_id=rid, n_blocks=16)
        mx.eval(idx)
        assert idx.shape == (16, 256)
        assert int(mx.max(idx).item()) < 4096

        eb = rng.integers(0, 256, size=(mt * kt * bpb,), dtype=np.uint8)
        chunks.append(eb)
        offs.append(off)
        rids.append(rid)
        cids.append(rid)
        off += eb.size

    arena = mx.array(np.concatenate(chunks), dtype=mx.uint8)
    offs_mx = mx.array(offs, dtype=mx.uint32)
    rids_mx = mx.array(rids, dtype=mx.uint8)
    cids_mx = mx.array(cids, dtype=mx.uint8)
    ralpha = mx.array(rng.uniform(0.5, 1.5, size=(9, M)).astype(np.float16))
    x5 = mx.array(rng.standard_normal((5, N)).astype(np.float32))
    idx5 = mx.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [1, 2, 3, 4, 5, 6, 7, 8],
            [0, 2, 4, 6, 8, 1, 3, 5],
            [8, 7, 6, 5, 4, 3, 2, 1],
            [0, 1, 2, 3, 4, 5, 6, 8],
        ],
        dtype=mx.uint32,
    )

    y2d = var_tg8k_moe_2d(x5[0:1], arena, offs_mx, rids_mx, cids_mx, luts, ralpha, idx5[0:1], M, shared_x=True)
    ue, ro, srt = gpu_build_dedup_csr(idx5)
    ydedup = var_tg8k_moe_dedup_smallb(x5, arena, offs_mx, rids_mx, cids_mx, luts, ralpha, ue, ro, srt, M, 5, shared_x=True)
    gf, uf = var_tg8k_moe_gate_up_2d(
        x5[0:1],
        arena, offs_mx, rids_mx, cids_mx, luts, ralpha,
        arena, offs_mx, rids_mx, cids_mx, luts, ralpha,
        idx5[0:1],
    )
    gdf, udf = var_tg8k_moe_gate_up_dedup_smallb(
        x5,
        arena, offs_mx, rids_mx, cids_mx, luts, ralpha,
        arena, offs_mx, rids_mx, cids_mx, luts, ralpha,
        ue, ro, srt, 5,
    )
    mx.eval(y2d, ydedup, gf, uf, gdf, udf)
    assert float(mx.max(mx.abs(y2d[0] - ydedup[0]))) == 0.0
    assert float(mx.max(mx.abs(y2d - gf))) == 0.0
    assert float(mx.max(mx.abs(y2d - uf))) == 0.0
    assert float(mx.max(mx.abs(ydedup - gdf))) == 0.0
    assert float(mx.max(mx.abs(ydedup - udf))) == 0.0

    # Fused 4-in-1 QKVG parity
    qb = mx.array(rng.integers(0, 256, size=(192 * 144 * 96,), dtype=np.uint8))
    gb = mx.array(rng.integers(0, 256, size=(192 * 144 * 96,), dtype=np.uint8))
    kb = mx.array(rng.integers(0, 256, size=(64 * 144 * 96,), dtype=np.uint8))
    vb = mx.array(rng.integers(0, 256, size=(64 * 144 * 96,), dtype=np.uint8))
    qa = mx.ones((3072,), dtype=mx.float16)
    ka = mx.ones((1024,), dtype=mx.float16)
    qo, go, ko, vo = var_tg8k_dense_qkvg(
        x5, x5, x5, qb, luts[0], qa, gb, luts[1], qa, kb, luts[2], ka, vb, luts[3], ka
    )
    qr = var_tg8k_dense_gemv(x5, qb, luts[0], qa, 3072, 2304)
    kr = var_tg8k_dense_gemv(x5, kb, luts[2], ka, 1024, 2304)
    mx.eval(qo, go, ko, vo, qr, kr)
    assert float(mx.max(mx.abs(qo - qr))) == 0.0
    assert float(mx.max(mx.abs(ko - kr))) == 0.0
