"""Pure-MLX runtime parity tests for Coastline Apple Silicon Metal kernels (zero PyTorch)."""

from __future__ import annotations

import sys

import mlx.core as mx
import numpy as np
import pytest

from coastline_mlx.kernels.decode import (
    embed_lookup_cquant_mlx,
    repack_175_soa,
    repack_175_soa_u2,
    repack_200_soa,
    repack_200_soa_u4,
    unpack_175_sequences_mlx,
    unpack_200_sequences_mlx,
    unpack_cquant_to_dense_mlx,
    unrepack_soa_to_raw,
)
from coastline_mlx.kernels.fused import (
    fused_attn_gate_basis_6144,
    fused_gated_delta_with_snapshots,
    fused_gdn_pre_delta_decode,
    fused_gdn_pre_delta_multi,
    fused_qknorm_rope_decode,
    fused_qknorm_rope_multi,
    fused_rmsnorm_gated_basis_6144,
)
from coastline_mlx.kernels.gemv import (
    build_paired_lut_200,
    build_paired_luts_175,
    cquant_dual_gemm_small_b_175,
    cquant_dual_gemv_v5_hyb_175,
    cquant_gemm_small_b,
    cquant_gemv_v4_vec,
    cquant_gemv_v5_hyb_175,
    cquant_gemv_v5_hyb_200,
    cquant_lm_head_shortlist_gemv,
    cquant_unpack_soa_v5_to_dense,
    shortlist_argmax_and_confidence,
)
from coastline_mlx.kernels.transforms import (
    BACKBONE_LEFT_SEED,
    BACKBONE_RIGHT_SEED,
    fused_mlp_basis_swiglu_basis_17408,
    fused_basis_inv_residual_add_5120,
    fused_rmsnorm_basis_forward_5120,
    get_ortho_basis,
)
from coastline_mlx.layers import CoastlineQuantLMHead
from coastline_mlx.model import _gated_delta_ops_with_snapshots
from coastline_mlx.mtp import build_draft_shortlist_tiles, shortlist_tiles_to_row_ids


def _ref_unpack_175_np(packed: np.ndarray) -> np.ndarray:
    """Pure-NumPy bit-exact reference unpacker for 1.75 bpw circular shift-register sequences."""
    n = packed.shape[0]
    out = np.empty((n, 256), dtype=np.uint16)
    for row in range(n):
        bits = int.from_bytes(packed[row].tobytes(), "big")
        s = bits & 0xFFF
        pos = 448
        for g in range(64):
            pos -= 7
            v = (bits >> pos) & 0x7F
            w19 = (s << 7) | v
            out[row, g * 4 + 0] = (w19 >> 5) & 0xFFF
            out[row, g * 4 + 1] = (w19 >> 3) & 0xFFF
            out[row, g * 4 + 2] = (w19 >> 1) & 0xFFF
            out[row, g * 4 + 3] = w19 & 0xFFF
            s = w19 & 0xFFF
    return out


def _ref_unpack_200_np(packed: np.ndarray) -> np.ndarray:
    """Pure-NumPy bit-exact reference unpacker for 2.00 bpw circular shift-register sequences."""
    n = packed.shape[0]
    out = np.empty((n, 256), dtype=np.uint16)
    for row in range(n):
        bits = int.from_bytes(packed[row].tobytes(), "big")
        s = bits & 0xFFF
        pos = 512
        for g in range(256):
            pos -= 2
            s = ((s << 2) | ((bits >> pos) & 0x3)) & 0xFFF
            out[row, g] = s
    return out


def test_no_torch_imported():
    assert "torch" not in sys.modules


def test_unpack_175_and_200_sequences_exact():
    rng = np.random.default_rng(101)
    p175 = rng.integers(0, 256, size=(16, 56), dtype=np.uint8)
    p200 = rng.integers(0, 256, size=(16, 64), dtype=np.uint8)

    got175 = np.asarray(unpack_175_sequences_mlx(mx.array(p175)))
    got200 = np.asarray(unpack_200_sequences_mlx(mx.array(p200)))
    assert np.array_equal(got175, _ref_unpack_175_np(p175))
    assert np.array_equal(got200, _ref_unpack_200_np(p200))


def test_soa_and_vec_repack_roundtrip():
    mx.random.seed(202)
    m, n = 64, 1024
    raw175 = mx.random.randint(0, 256, ((m * n) // 256, 56), dtype=mx.uint8)
    raw200 = mx.random.randint(0, 256, ((m * n) // 256, 64), dtype=mx.uint8)

    for rep in (repack_175_soa(raw175, m, n, group_size=32), repack_175_soa_u2(raw175, m, n, group_size=32)):
        rt = unrepack_soa_to_raw(rep, m, n, bpw=1.75)
        mx.eval(rt)
        assert mx.array_equal(rt, raw175)

    for rep in (repack_200_soa(raw200, m, n, group_size=32), repack_200_soa_u4(raw200, m, n, group_size=32)):
        rt = unrepack_soa_to_raw(rep, m, n, bpw=2.0)
        mx.eval(rt)
        assert mx.array_equal(rt, raw200)


@pytest.mark.parametrize("d", [48, 1024, 5120, 6144, 10240, 12288, 17408])
def test_metal_transform_invertibility_all_dims(d: int):
    mx.random.seed(300 + d)
    basis = get_ortho_basis(d, BACKBONE_RIGHT_SEED)
    x = mx.random.normal((2, d)).astype(mx.float32)
    y = basis.apply_last(x, out_dtype=mx.float32)
    x_rec = basis.apply_last_inv(y, out_dtype=mx.float32)
    mx.eval(x, y, x_rec)
    assert float(mx.max(mx.abs(x_rec - x)).item()) < 5e-5


def test_fused_block_transforms_5120_and_17408():
    mx.random.seed(404)
    x = mx.random.normal((1, 2, 5120)).astype(mx.bfloat16)
    res = mx.random.normal((1, 2, 5120)).astype(mx.bfloat16)
    w_p1 = (1.0 + mx.random.normal((5120,)) * 0.05).astype(mx.float32)
    basis_r = get_ortho_basis(5120, BACKBONE_RIGHT_SEED)
    basis_l = get_ortho_basis(5120, BACKBONE_LEFT_SEED)

    got_pro = fused_rmsnorm_basis_forward_5120(x, w_p1, 1e-6, basis_r.signs, basis_r.U_p, out_dtype=mx.float32)
    ref_pro = basis_r.apply_last(mx.fast.rms_norm(x.astype(mx.float32), w_p1, 1e-6), out_dtype=mx.float32)
    mx.eval(got_pro, ref_pro)
    assert float(mx.max(mx.abs(got_pro - ref_pro)).item()) < 1e-4

    got_epi = fused_basis_inv_residual_add_5120(x, res, basis_l.signs, basis_l.U_p_T, out_dtype=mx.float32)
    ref_epi = res.astype(mx.float32) + basis_l.apply_last_inv(x, out_dtype=mx.float32)
    mx.eval(got_epi, ref_epi)
    assert float(mx.max(mx.abs(got_epi - ref_epi)).item()) < 1e-4

    # 17408 SwiGLU transition
    g_rot = mx.random.normal((1, 2, 17408)).astype(mx.bfloat16)
    u_rot = mx.random.normal((1, 2, 17408)).astype(mx.bfloat16)
    basis_ml = get_ortho_basis(17408, BACKBONE_LEFT_SEED)
    basis_mr = get_ortho_basis(17408, BACKBONE_RIGHT_SEED)
    got_mlp = fused_mlp_basis_swiglu_basis_17408(
        g_rot, u_rot, basis_ml.signs, basis_ml.U_p_T, basis_mr.signs, basis_mr.U_p, out_dtype=mx.float32
    )
    g_d = basis_ml.apply_last_inv(g_rot, out_dtype=mx.float32)
    u_d = basis_ml.apply_last_inv(u_rot, out_dtype=mx.float32)
    act = (g_d * mx.sigmoid(g_d)) * u_d
    ref_mlp = basis_mr.apply_last(act, out_dtype=mx.float32)
    mx.eval(got_mlp, ref_mlp)
    assert float(mx.max(mx.abs(got_mlp - ref_mlp)).item()) < 5e-4


@pytest.mark.parametrize("B", [1, 2, 4, 5, 6, 7, 8, 9])
def test_gemv_and_small_b_kernels_exact(B: int):
    mx.random.seed(500 + B)
    m, n = 512, 1024
    raw_a = mx.random.randint(0, 256, ((m * n) // 256, 56), dtype=mx.uint8)
    raw_b = mx.random.randint(0, 256, ((m * n) // 256, 56), dtype=mx.uint8)
    soa_a = repack_175_soa(raw_a, m, n, group_size=32)
    soa_b = repack_175_soa(raw_b, m, n, group_size=32)
    lut_a = (mx.random.normal((4096,)) * 0.3).astype(mx.float16)
    lut_b = (mx.random.normal((4096,)) * 0.3).astype(mx.float16)
    p1_a, p2_a = build_paired_luts_175(lut_a)
    p1_b, p2_b = build_paired_luts_175(lut_b)
    alpha_a = mx.random.uniform(0.5, 1.5, (m,)).astype(mx.float16)
    alpha_b = mx.random.uniform(0.5, 1.5, (m,)).astype(mx.float16)
    x = mx.random.normal((1, B, n)).astype(mx.bfloat16)

    q_a = unpack_cquant_to_dense_mlx(raw_a, lut_a, m, n, 1.75, out_dtype=mx.float32, repacked_soa=False)
    q_b = unpack_cquant_to_dense_mlx(raw_b, lut_b, m, n, 1.75, out_dtype=mx.float32, repacked_soa=False)
    ref_a = mx.matmul(x.astype(mx.float32), q_a.T) * alpha_a.astype(mx.float32)
    ref_b = mx.matmul(x.astype(mx.float32), q_b.T) * alpha_b.astype(mx.float32)

    if B == 1:
        got_a = cquant_gemv_v5_hyb_175(x, soa_a, p1_a, p2_a, alpha_a, m, n, out_dtype=mx.float32)
        da, db = cquant_dual_gemv_v5_hyb_175(
            x, soa_a, p1_a, p2_a, alpha_a, soa_b, p1_b, p2_b, alpha_b, m, n, out_dtype=mx.float32
        )
        # Also test V5 dense unpack parity
        q_v5 = cquant_unpack_soa_v5_to_dense(soa_a, p1_a, p2_a, m, n, out_dtype=mx.float32)
        mx.eval(q_v5, q_a)
        assert float(mx.max(mx.abs(q_v5 - q_a)).item()) == 0.0
    else:
        got_a = cquant_gemm_small_b(
            x, soa_a, lut_a, alpha_a, m, n, 1.75, lut_p1=p1_a, lut_p2=p2_a, out_dtype=mx.float32
        )
        da, db = cquant_dual_gemm_small_b_175(
            x, soa_a, p1_a, p2_a, alpha_a, soa_b, p1_b, p2_b, alpha_b, m, n, out_dtype=mx.float32
        )

    mx.eval(ref_a, ref_b, got_a, da, db)
    assert float(mx.max(mx.abs(got_a - ref_a)).item()) < 1e-4
    assert float(mx.max(mx.abs(da - ref_a)).item()) < 1e-4
    assert float(mx.max(mx.abs(db - ref_b)).item()) < 1e-4

    # 2.00 bpw u4
    raw200 = mx.random.randint(0, 256, ((m * n) // 256, 64), dtype=mx.uint8)
    u4 = repack_200_soa_u4(raw200, m, n, group_size=32)
    q200 = unpack_cquant_to_dense_mlx(raw200, lut_a, m, n, 2.0, out_dtype=mx.float32, repacked_soa=False)
    ref200 = mx.matmul(x.astype(mx.float32), q200.T) * alpha_a.astype(mx.float32)
    if B == 1:
        p2_200 = build_paired_lut_200(lut_a)
        got200 = cquant_gemv_v5_hyb_200(x, u4, lut_a, p2_200, alpha_a, m, n, is_u4=True, out_dtype=mx.float32)
    else:
        got200 = cquant_gemm_small_b(x, u4, lut_a, alpha_a, m, n, 2.0, is_u2_or_u4=True, out_dtype=mx.float32)
    mx.eval(ref200, got200)
    assert float(mx.max(mx.abs(got200 - ref200)).item()) < 1e-4


def test_shortlist_lm_head_and_argmax_conf_exact():
    mx.random.seed(4501)
    m, n = 32768, 5120
    w_raw = mx.random.randint(0, 256, ((m * n) // 256, 64), dtype=mx.uint8)
    w_u4 = repack_200_soa_u4(w_raw, m, n, group_size=32)
    lut = (mx.random.normal((4096,)) * 0.25).astype(mx.float16)
    alpha = mx.random.uniform(0.5, 1.5, (m,)).astype(mx.float16)
    x = (mx.random.normal((1, 1, n)) * 0.25).astype(mx.bfloat16)

    ref_full = cquant_gemv_v4_vec(
        x, w_u4, lut, alpha, m, n, 2.0,
        group_size=32, num_sg=4, m_tiles_per_tg=2, split_k=1, use_tg_lut=True, out_dtype=mx.float32,
    )
    mx.eval(ref_full)

    tids_2k = mx.array(list(range(1536)) + [1800, 2000, 2047], dtype=mx.uint32)
    rows_2k = shortlist_tiles_to_row_ids(tids_2k)
    got_2k = cquant_lm_head_shortlist_gemv(x, w_u4, lut, alpha, tids_2k, out_dtype=mx.float32)
    ref_2k = mx.take(ref_full, rows_2k.astype(mx.int32), axis=-1)
    mx.eval(got_2k, ref_2k)
    assert float(mx.max(mx.abs(got_2k - ref_2k)).item()) == 0.0

    # Fused argmax + confidence (both compute_conf=True and compute_conf=False)
    sl_bf16 = got_2k.astype(mx.bfloat16)
    vid, conf = shortlist_argmax_and_confidence(sl_bf16, tids_2k, compute_conf=True)
    vid_nc, conf_nc = shortlist_argmax_and_confidence(sl_bf16, tids_2k, compute_conf=False)
    mx.eval(vid, conf, vid_nc, conf_nc)

    lg_np = np.asarray(sl_bf16.astype(mx.float32)).reshape(-1)
    best_slot = int(np.argmax(lg_np))
    tids_np = np.asarray(tids_2k)
    exp_gid = int(tids_np[best_slot >> 4]) * 16 + (best_slot & 15)
    sorted_vals = np.sort(lg_np)
    exp_p1 = float(1.0 / np.sum(np.exp(lg_np - sorted_vals[-1])))
    assert int(vid[0].item()) == exp_gid and int(vid_nc[0].item()) == exp_gid
    assert abs(float(conf[0].item()) - float(sorted_vals[-1])) < 1e-5
    assert abs(float(conf[1].item()) - float(sorted_vals[-2])) < 1e-5
    assert abs(float(conf[2].item()) - exp_p1) < 1e-5

    # Zero persistent RAM duplication check
    hd = CoastlineQuantLMHead(
        w_u4, lut, alpha, vocab_size=m, hidden_size=n, bpw=2.0, group_size=32, is_repacked=True, is_u2_or_u4=True
    )
    mx.eval(hd.w_packed, hd.lut, hd.row_alpha)
    mx.clear_cache()
    ram_before = mx.get_active_memory()
    sl_out = hd.forward_shortlist(x, tids_2k)
    mx.eval(sl_out)
    del sl_out
    mx.clear_cache()
    assert (mx.get_active_memory() - ram_before) / 1e6 < 5.0

    # Tile builder check
    built = build_draft_shortlist_tiles([10, 40000], vocab_size=248320, base_size=32768, extra_special_ids={248046})
    blist = [int(v) for v in built.tolist()]
    assert blist == sorted(set(blist)) and blist[:2048] == list(range(2048))
    assert (40000 // 16) in blist and 15502 in blist


def test_embedding_row256_and_gdn_vec4_snapshots():
    mx.random.seed(606)
    v, d = 32, 512
    raw = mx.random.randint(0, 256, (v * (d // 256), 56), dtype=mx.uint8)
    lut = (mx.random.normal((4096,)) * 0.2).astype(mx.float16)
    alpha = mx.random.uniform(0.5, 1.5, (v,)).astype(mx.float16)
    toks = mx.array([[0, 5, 17, 31]], dtype=mx.int32)
    got = embed_lookup_cquant_mlx(raw, lut, alpha, toks, hidden_size=d)
    st_all = unpack_175_sequences_mlx(raw).reshape(v, d)
    ref = mx.take(lut.astype(mx.float32), st_all.astype(mx.int32))[toks] * alpha.astype(mx.float32)[toks][..., None]
    mx.eval(got, ref)
    assert float(mx.max(mx.abs(got - ref)).item()) < 1e-5

    # Dk=128 float4-vectorized GDN snapshot parity
    B, T, Hk, Hv, Dk, Dv = 1, 6, 4, 8, 128, 128
    q = (mx.random.normal((B, T, Hk, Dk)) * 0.1).astype(mx.bfloat16)
    k = (mx.random.normal((B, T, Hk, Dk)) * 0.1).astype(mx.bfloat16)
    vv = (mx.random.normal((B, T, Hv, Dv)) * 0.1).astype(mx.bfloat16)
    g = mx.random.uniform(0.5, 0.99, (B, T, Hv)).astype(mx.float32)
    beta = mx.random.uniform(0.05, 0.5, (B, T, Hv)).astype(mx.float32)
    st0 = (mx.random.normal((B, Hv, Dv, Dk)) * 0.05).astype(mx.float32)
    yk, stk, snk = fused_gated_delta_with_snapshots(q, k, vv, g, beta, st0)
    yr, str_, snr = _gated_delta_ops_with_snapshots(q, k, vv, g, beta, st0)
    mx.eval(yk, stk, snk, yr, str_, snr)
    assert float(mx.max(mx.abs(yk.astype(mx.float32) - yr.astype(mx.float32))).item()) < 5e-3
    assert float(mx.max(mx.abs(stk - str_)).item()) < 1e-5
    assert float(mx.max(mx.abs(snk - snr)).item()) < 1e-5

    # Fused GDN pre-delta & attn gate smoke parity
    qkv = mx.random.normal((1, 4, 10240)).astype(mx.bfloat16)
    a_in = mx.random.normal((1, 4, 48)).astype(mx.bfloat16)
    b_in = mx.random.normal((1, 4, 48)).astype(mx.bfloat16)
    cs = mx.zeros((1, 3, 10240), dtype=mx.bfloat16)
    cw = (mx.random.normal((10240, 4)) * 0.1).astype(mx.bfloat16)
    al = mx.zeros((48,), dtype=mx.float32)
    db = mx.zeros((48,), dtype=mx.float32)
    qm, km, vm, gm, bm, hist = fused_gdn_pre_delta_multi(qkv, a_in, b_in, cs, cw, al, db)
    q1, k1, v1, g1, b1, cs1 = fused_gdn_pre_delta_decode(qkv[:, :1, :], a_in[:, :1, :], b_in[:, :1, :], cs, cw, al, db)
    mx.eval(qm, km, vm, gm, bm, hist, q1, k1, v1, g1, b1, cs1)
    assert float(mx.max(mx.abs(qm[:, :1].astype(mx.float32) - q1.astype(mx.float32))).item()) < 1e-4
    assert float(mx.max(mx.abs(hist[:, 1:4, :].astype(mx.float32) - cs1.astype(mx.float32))).item()) == 0.0

    # Fused QK-norm + RoPE multi vs decode parity
    q_proj = mx.random.normal((1, 3, 24 * 256 * 2)).astype(mx.bfloat16)
    k_proj = mx.random.normal((1, 3, 4 * 256)).astype(mx.bfloat16)
    qn_w = mx.ones((256,), dtype=mx.float32)
    kn_w = mx.ones((256,), dtype=mx.float32)
    q_m, k_m, g_m = fused_qknorm_rope_multi(q_proj, k_proj, qn_w, kn_w, 1e-6, 7)
    q_d, k_d, g_d = fused_qknorm_rope_decode(q_proj[:, :1, :], k_proj[:, :1, :], qn_w, kn_w, 1e-6, 7)
    mx.eval(q_m, k_m, g_m, q_d, k_d, g_d)
    assert float(mx.max(mx.abs(q_m[:, :, :1, :].astype(mx.float32) - q_d.astype(mx.float32))).item()) < 1e-4

    # Fused 6144 gate/norm+Basis smoke
    rht6 = get_ortho_basis(6144, BACKBONE_RIGHT_SEED)
    a6 = mx.random.normal((1, 2, 6144)).astype(mx.bfloat16)
    g6 = mx.random.normal((1, 2, 6144)).astype(mx.bfloat16)
    w_n = mx.ones((128,), dtype=mx.bfloat16)
    out_ag = fused_attn_gate_basis_6144(a6, g6, rht6.signs, rht6.U_p)
    out_rg = fused_rmsnorm_gated_basis_6144(a6.reshape(1, 2, 48, 128), g6.reshape(1, 2, 48, 128), w_n, 1e-6, rht6.signs, rht6.U_p)
    mx.eval(out_ag, out_rg)
    assert out_ag.shape == (1, 2, 6144) and out_rg.shape == (1, 2, 6144)
