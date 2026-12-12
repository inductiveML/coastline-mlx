"""Fused Apple Silicon Metal architectural kernels for Coastline Inkling-2-Mini.

Exact mathematical parity with the 48-visit looped Inkling-2-Mini specification:
  - Block Attention Residual: RMS-normalized K and V, `1 / sqrt(2304)` scaling, FP32 softmax
  - Rank-64 MessageGate: `(1 - tanh(F z)) * h + tanh(G z) * m`, `z = D [rms(h), rms(m)]`
  - Exact Softcapped SwiGLU: `(4 * tanh(g / 4)) * sigmoid(g) * (25 * tanh(u / 25))` (uncapped g in sigmoid!)
  - Static 4-tap short-conv: `(conv + x) / sqrt(5)`
  - Dynamic 4-tap short-conv (full layers L5, L11, L17, L23): `(sum_lag (static[lag] + dyn[lag]) * x[t-lag] + x) / 3.0`
  - Online-softmax GQA over 40 ring buffers `[1024, 8, 128]` FP16 and 8 dynamic global KV caches,
    with 1,024-band `rel_proj` bias, per-query zero-value `sink`, and sigmoid output gate
  - Exact FP32 Sigmoid Top-8 Router (`route_scale = 8.0`)
"""

from __future__ import annotations

import functools
import math
from typing import Optional, Tuple

import mlx.core as mx

from coastline_mlx.inkling2.basis import BASIS_METAL_HEADER, unitary_small_mx

_INV_SQRT_2304 = 1.0 / 48.0
_INV_SQRT_5 = 1.0 / math.sqrt(5.0)


# ---------------------------------------------------------------------------
# 1. Fused Block AttnRes + optional MessageGate + RMSNorm + Mix2304
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_fused_attnres_msggate_norm_mix2304_kernel(
    skip_attnres: bool,
    with_msg_gate: bool,
    with_mix: bool,
):
    """1-TG (288 threads = 9 SGs, 8 floats/lane = 256 elems/SG) fused sublayer input kernel.

    Outputs:
      out_raw: [B, 2304] bfloat16 (post-RMSNorm, for router / rel_proj / sink / dynamic conv)
      out_mix: [B, 2304] float32  (post-perm + signs + 9xB_256, when with_mix=True)
    """
    inputs = ["states"]
    if not skip_attnres:
        inputs.append("query")
    if with_msg_gate:
        inputs.extend(["msg", "mg_down", "mg_forget", "mg_gain"])
    inputs.append("norm_w")
    if with_mix:
        inputs.extend(["perm", "signs"])

    outputs = ["out_raw", "out_mix"] if with_mix else ["out_raw"]

    if skip_attnres:
        attnres_code = r"""
            float v[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint pos = blk_off + i * 32u + lane;
                v[i] = float(states[b_off + ulong(pos)]);
            }
        """
    else:
        attnres_code = f"""
            float q[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint pos = blk_off + i * 32u + lane;
                q[i] = query[pos];
            }}
            const uint n_blk = uint(states_shape[0]);
            const uint b_tot = uint(states_shape[1]);
            float logits[8];
            float inv_rms_k[8];
            float max_l = -1e30f;
            for (uint k = 0u; k < n_blk; ++k) {{
                ulong soff = (ulong(k) * ulong(b_tot) + ulong(b_idx)) * 2304ul;
                float sq = 0.0f;
                float dt = 0.0f;
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {{
                    uint pos = blk_off + i * 32u + lane;
                    float sv = float(states[soff + ulong(pos)]);
                    sq = metal::fma(sv, sv, sq);
                    dt = metal::fma(sv, q[i], dt);
                }}
                sq = metal::simd_sum(sq);
                dt = metal::simd_sum(dt);
                if (lane == 0u) {{ smem[sg] = sq; smem[9u + sg] = dt; }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot_sq = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7] + smem[8];
                float tot_dt = smem[9] + smem[10] + smem[11] + smem[12] + smem[13] + smem[14] + smem[15] + smem[16] + smem[17];
                float inv_r = metal::rsqrt(tot_sq / 2304.0f + 1e-6f);
                inv_rms_k[k] = inv_r;
                float lg = (tot_dt * inv_r) * {_INV_SQRT_2304:.9g}f;
                logits[k] = lg;
                max_l = max(max_l, lg);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            float sum_e = 0.0f;
            for (uint k = 0u; k < n_blk; ++k) {{
                logits[k] = metal::exp(logits[k] - max_l);
                sum_e += logits[k];
            }}
            float inv_e = 1.0f / sum_e;
            float v[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
            for (uint k = 0u; k < n_blk; ++k) {{
                float w = (logits[k] * inv_e) * inv_rms_k[k];
                ulong soff = (ulong(k) * ulong(b_tot) + ulong(b_idx)) * 2304ul;
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {{
                    uint pos = blk_off + i * 32u + lane;
                    v[i] = metal::fma(w, float(states[soff + ulong(pos)]), v[i]);
                }}
            }}
        """

    if with_msg_gate:
        extra_tg = "threadgroup float tg_msg[2304]; threadgroup float z_rank[64];"
        msg_code = r"""
            float m[8];
            float h_sq = 0.0f, m_sq = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint pos = blk_off + i * 32u + lane;
                float mv = float(msg[b_off + ulong(pos)]);
                m[i] = mv;
                h_sq = metal::fma(v[i], v[i], h_sq);
                m_sq = metal::fma(mv, mv, m_sq);
            }
            h_sq = metal::simd_sum(h_sq);
            m_sq = metal::simd_sum(m_sq);
            if (lane == 0u) { smem[sg] = h_sq; smem[9u + sg] = m_sq; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_h = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7] + smem[8];
            float tot_m = smem[9] + smem[10] + smem[11] + smem[12] + smem[13] + smem[14] + smem[15] + smem[16] + smem[17];
            float inv_h = metal::rsqrt(tot_h / 2304.0f + 1e-6f);
            float inv_m = metal::rsqrt(tot_m / 2304.0f + 1e-6f);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint pos = blk_off + i * 32u + lane;
                tg_buf[pos] = float(bfloat16_t(v[i] * inv_h));
                tg_msg[pos] = float(bfloat16_t(m[i] * inv_m));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u) {
                float acc = 0.0f;
                const device bfloat16_t* row_h = mg_down + ulong(tid) * 4608ul;
                const device bfloat16_t* row_m = row_h + 2304ul;
                for (uint c = 0u; c < 2304u; c += 4u) {
                    acc = metal::fma(float(row_h[c]),      tg_buf[c],      acc);
                    acc = metal::fma(float(row_h[c + 1u]), tg_buf[c + 1u], acc);
                    acc = metal::fma(float(row_h[c + 2u]), tg_buf[c + 2u], acc);
                    acc = metal::fma(float(row_h[c + 3u]), tg_buf[c + 3u], acc);
                    acc = metal::fma(float(row_m[c]),      tg_msg[c],      acc);
                    acc = metal::fma(float(row_m[c + 1u]), tg_msg[c + 1u], acc);
                    acc = metal::fma(float(row_m[c + 2u]), tg_msg[c + 2u], acc);
                    acc = metal::fma(float(row_m[c + 3u]), tg_msg[c + 3u], acc);
                }
                z_rank[tid] = float(bfloat16_t(acc));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint ch = blk_off + i * 32u + lane;
                const device bfloat16_t* rf = mg_forget + ulong(ch) * 64ul;
                const device bfloat16_t* rg = mg_gain   + ulong(ch) * 64ul;
                float fa = 0.0f, ga = 0.0f;
                for (uint r = 0u; r < 64u; r += 4u) {
                    fa = metal::fma(float(rf[r]),      z_rank[r],      fa);
                    fa = metal::fma(float(rf[r + 1u]), z_rank[r + 1u], fa);
                    fa = metal::fma(float(rf[r + 2u]), z_rank[r + 2u], fa);
                    fa = metal::fma(float(rf[r + 3u]), z_rank[r + 3u], fa);
                    ga = metal::fma(float(rg[r]),      z_rank[r],      ga);
                    ga = metal::fma(float(rg[r + 1u]), z_rank[r + 1u], ga);
                    ga = metal::fma(float(rg[r + 2u]), z_rank[r + 2u], ga);
                    ga = metal::fma(float(rg[r + 3u]), z_rank[r + 3u], ga);
                }
                v[i] = (1.0f - metal::tanh(fa)) * v[i] + metal::tanh(ga) * m[i];
            }
        """
    else:
        extra_tg = ""
        msg_code = ""

    if with_mix:
        mix_code = r"""
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float mv[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint pos = blk_off + i * 32u + lane;
                uint src_idx = uint(perm[pos]);
                mv[i] = tg_buf[src_idx] * signs[pos];
            }
            bfly_256_simd(mv, lane);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint pos = blk_off + i * 32u + lane;
                out_mix[b_off + ulong(pos)] = mv[i];
            }
        """
    else:
        mix_code = ""

    src = f"""
        threadgroup float smem[18];
        threadgroup float tg_buf[2304];
        {extra_tg}
        const uint tid = thread_position_in_threadgroup.x; // 0..287 (9 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint b_idx = threadgroup_position_in_grid.y;
        const uint blk_off = sg * 256u;
        const ulong b_off = ulong(b_idx) * 2304ul;

        // 1. Block AttnRes (RMS-normalized K & V, 1/sqrt(2304) scale)
        {attnres_code}

        // 2. Optional rank-64 MessageGate
        {msg_code}

        // 3. RMSNorm + BF16 snap (matches Inkling2RMSNorm -> .to(bf16))
        float nsq = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) nsq = metal::fma(v[i], v[i], nsq);
        nsq = metal::simd_sum(nsq);
        if (lane == 0u) smem[sg] = nsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_n = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7] + smem[8];
        float inv_n = metal::rsqrt(tot_n / 2304.0f + 1e-6f);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            bfloat16_t bv = bfloat16_t(v[i] * inv_n * float(norm_w[pos]));
            out_raw[b_off + ulong(pos)] = bv;
            tg_buf[pos] = float(bv);
        }}

        // 4. Optional stratified perm + signs + 9xB_256
        {mix_code}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_ar_sk{int(skip_attnres)}_mg{int(with_msg_gate)}_mx{int(with_mix)}",
        input_names=inputs,
        output_names=outputs,
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_attnres_msggate_norm_mix2304(
    states: mx.array,
    query: Optional[mx.array],
    norm_w: mx.array,
    *,
    perm: Optional[mx.array] = None,
    signs: Optional[mx.array] = None,
    msg: Optional[mx.array] = None,
    mg_down: Optional[mx.array] = None,
    mg_forget: Optional[mx.array] = None,
    mg_gain: Optional[mx.array] = None,
) -> Tuple[mx.array, Optional[mx.array]]:
    """Fused Block AttnRes + optional MessageGate + RMSNorm + optional orthogonal_mix_2304.

    - If `query is None`: `states` has shape `(B, 2304)` (skips AttnRes, e.g. Layer 0).
    - Otherwise: `states` has shape `(n_blk, B, 2304)`.
    Returns `(out_raw [B, 2304] bf16, out_mix [B, 2304] fp32 or None)`.
    """
    skip_ar = query is None
    with_mg = msg is not None
    with_mix = (perm is not None) and (signs is not None)
    b = int(states.shape[0] if skip_ar else states.shape[1])

    inp = [states.astype(mx.float32)]
    if not skip_ar:
        inp.append(query.astype(mx.float32))
    if with_mg:
        inp.extend([
            msg.astype(mx.float32),
            mg_down.astype(mx.bfloat16),
            mg_forget.astype(mx.bfloat16),
            mg_gain.astype(mx.bfloat16),
        ])
    inp.append(norm_w.astype(mx.bfloat16))
    if with_mix:
        inp.extend([perm.astype(mx.int16), signs.astype(mx.float32)])

    k = _get_fused_attnres_msggate_norm_mix2304_kernel(skip_ar, with_mg, with_mix)
    out_shapes = [(b, 2304), (b, 2304)] if with_mix else [(b, 2304)]
    out_dtypes = [mx.bfloat16, mx.float32] if with_mix else [mx.bfloat16]
    res = k(
        inputs=inp,
        grid=(288, b, 1),
        threadgroup=(288, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    return (res[0], res[1]) if with_mix else (res[0], None)


# ---------------------------------------------------------------------------
# 2. Fused Mid-MoE Kernel: inv(H_36 x H_32) + Exact Softcap SwiGLU + fwd(H_36 x H_32)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_fused_mid_1152_kernel():
    """1-TG (192 threads = 6 SGs, 9 KB TG SRAM) per active (b, slot):
    inv_mix1152(g_rot), inv_mix1152(u_rot) -> (4*tanh(g/4))*sigmoid(g)*(25*tanh(u/25)) -> fwd_mix1152.
    """
    src = r"""
        const uint b = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup; // 0..5
        const uint lane = thread_index_in_simdgroup;    // 0..31
        const ulong row_base = ulong(b) * 1152ul;

        threadgroup float tg_g[1152];
        threadgroup float tg_u[1152];

        MLX_MTL_PRAGMA_UNROLL
        for (uint r = sg; r < 36u; r += 6u) {
            uint pos = r * 32u + lane;
            tg_g[pos] = g_rot[row_base + ulong(pos)];
            tg_u[pos] = u_rot[row_base + ulong(pos)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // inv_mix1152 -> exact softcapped SwiGLU (sigmoid on UNCAPPED g!) -> fwd B_32
        float act_bfly[6];
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {
            uint r = sg + k * 6u;
            const device float* ut_row = U36_T + r * 36u;
            float ag = 0.0f, au = 0.0f;
            for (uint j = 0u; j < 36u; ++j) {
                float u = ut_row[j];
                uint idx = j * 32u + lane;
                ag = metal::fma(u, tg_g[idx], ag);
                au = metal::fma(u, tg_u[idx], au);
            }
            uint pos = r * 32u + lane;
            float s = signs[pos];
            float gv = bfly_32_simd(ag, lane) * s;
            float uv = bfly_32_simd(au, lane) * s;
            // EXACT Inkling-2-Mini SwiGLU (v1 Deviation #7): sigmoid takes UNCAPPED gv!
            float act = (4.0f * metal::tanh(gv * 0.25f))
                      * (1.0f / (1.0f + metal::exp(-gv)))
                      * (25.0f * metal::tanh(uv * 0.04f));
            act_bfly[k] = bfly_32_simd(act * s, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {
            uint r = sg + k * 6u;
            tg_g[r * 32u + lane] = act_bfly[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // fwd U_36
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {
            uint r = sg + k * 6u;
            const device float* u_row = U36 + r * 36u;
            float acc = 0.0f;
            for (uint j = 0u; j < 36u; ++j) {
                acc = metal::fma(u_row[j], tg_g[j * 32u + lane], acc);
            }
            out[row_base + ulong(r * 32u + lane)] = acc;
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_fused_mid_1152_swiglu",
        input_names=["g_rot", "u_rot", "signs", "U36_T", "U36"],
        output_names=["out"],
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_inv1152_swiglu_fwd1152(
    g_rot: mx.array,
    u_rot: mx.array,
    signs: mx.array,
) -> mx.array:
    """Fused inv_mix1152 + exact (4*tanh(g/4))*sigmoid(g)*(25*tanh(u/25)) + fwd_mix1152."""
    orig = g_rot.shape
    n = g_rot.size // 1152
    k = _get_fused_mid_1152_kernel()
    u36 = unitary_small_mx(36, transpose=False)
    u36_t = unitary_small_mx(36, transpose=True)
    y = k(
        inputs=[g_rot.reshape(n, 1152).astype(mx.float32), u_rot.reshape(n, 1152).astype(mx.float32), signs, u36_t, u36],
        grid=(192, n, 1),
        threadgroup=(192, 1, 1),
        output_shapes=[(n, 1152)],
        output_dtypes=[mx.float32],
    )[0]
    return y.reshape(orig)


# ---------------------------------------------------------------------------
# 3. Fused MoE Top-8 Combine + inv(H_36 x H_64) + 4-Tap ShortConv + Residual
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_fused_top8_inv2304_kernel():
    """1-TG (192 threads = 6 SGs, 9 KB TG SRAM) per token: top-8 weighted sum + inv(H_36 x H_64) -> bf16."""
    src = r"""
        const uint b = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup; // 0..5
        const uint lane = thread_index_in_simdgroup;    // 0..31

        float w[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint s = 0u; s < 8u; ++s) w[s] = weights[b * 8u + s];

        threadgroup float tg[2304];
        MLX_MTL_PRAGMA_UNROLL
        for (uint r = sg; r < 36u; r += 6u) {
            uint p0 = r * 64u + lane;
            uint p1 = p0 + 32u;
            float s0 = 0.0f, s1 = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 8u; ++s) {
                ulong off = ulong(b * 8u + s) * 2304ul;
                s0 = metal::fma(w[s], dn_rot[off + ulong(p0)], s0);
                s1 = metal::fma(w[s], dn_rot[off + ulong(p1)], s1);
            }
            tg[p0] = s0;
            tg[p1] = s1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong out_base = ulong(b) * 2304ul;
        MLX_MTL_PRAGMA_UNROLL
        for (uint r = sg; r < 36u; r += 6u) {
            const device float* ut_row = U36_T + r * 36u;
            float v[2] = {0.0f, 0.0f};
            for (uint j = 0u; j < 36u; ++j) {
                float u = ut_row[j];
                v[0] = metal::fma(u, tg[j * 64u + lane], v[0]);
                v[1] = metal::fma(u, tg[j * 64u + lane + 32u], v[1]);
            }
            bfly_64_simd(v, lane);
            uint p0 = r * 64u + lane;
            out[out_base + ulong(p0)]       = bfloat16_t(v[0] * signs[p0]);
            out[out_base + ulong(p0 + 32u)] = bfloat16_t(v[1] * signs[p0 + 32u]);
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_fused_top8_inv2304",
        input_names=["dn_rot", "weights", "signs", "U36_T"],
        output_names=["out"],
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_top8_inv2304(dn_rot: mx.array, weights: mx.array, signs: mx.array) -> mx.array:
    """Top-8 weighted MoE combine + inv(H_36 x H_64) -> `(B, 2304) bfloat16`."""
    b = int(weights.shape[0])
    k = _get_fused_top8_inv2304_kernel()
    u36_t = unitary_small_mx(36, transpose=True)
    return k(
        inputs=[dn_rot.reshape(b * 8, 2304).astype(mx.float32), weights.reshape(b, 8).astype(mx.float32), signs, u36_t],
        grid=(192, b, 1),
        threadgroup=(192, 1, 1),
        output_shapes=[(b, 2304)],
        output_dtypes=[mx.bfloat16],
    )[0]


# ---------------------------------------------------------------------------
# 4. Exact FP32 Sigmoid Top-8 Router (`route_scale = 8.0`)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_fused_sigmoid_topk8_router_kernel():
    """1-TG (128 threads, 1 thread per expert) exact FP32 [128 x 2304] router + sigmoid + bias + top-8."""
    src = r"""
        threadgroup float tg_x[2304];
        threadgroup float tg_sc[128];
        threadgroup float tg_bi[128];
        const uint tid = thread_position_in_threadgroup.x; // 0..127
        const uint b_idx = threadgroup_position_in_grid.y;
        const device bfloat16_t* x_row = x + ulong(b_idx) * 2304ul;
        for (uint c = tid; c < 2304u; c += 128u) {
            tg_x[c] = float(x_row[c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device bfloat16_t* w_row = gate_w + ulong(tid) * 2304ul;
        float acc = 0.0f;
        for (uint c = 0u; c < 2304u; c += 4u) {
            acc = metal::fma(float(w_row[c]),      tg_x[c],      acc);
            acc = metal::fma(float(w_row[c + 1u]), tg_x[c + 1u], acc);
            acc = metal::fma(float(w_row[c + 2u]), tg_x[c + 2u], acc);
            acc = metal::fma(float(w_row[c + 3u]), tg_x[c + 3u], acc);
        }
        float s = 1.0f / (1.0f + metal::exp(-acc));
        tg_sc[tid] = s;
        tg_bi[tid] = s + gate_b[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint top_i[8];
            float top_w[8];
            float w_sum = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                float best_v = -1e30f;
                uint best_j = 0u;
                for (uint j = 0u; j < 128u; ++j) {
                    float v = tg_bi[j];
                    if (v > best_v) { best_v = v; best_j = j; }
                }
                tg_bi[best_j] = -1e30f;
                top_i[k] = best_j;
                top_w[k] = tg_sc[best_j];
                w_sum += top_w[k];
            }
            float inv = 8.0f / (w_sum + 1e-20f);
            for (uint k = 0u; k < 8u; ++k) {
                out_idx[b_idx * 8u + k] = top_i[k];
                out_w[b_idx * 8u + k] = top_w[k] * inv;
            }
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_inkling2_router_fp32",
        input_names=["x", "gate_w", "gate_b"],
        output_names=["out_idx", "out_w"],
        source=src,
        ensure_row_contiguous=True,
    )


def fused_sigmoid_topk8_router(x: mx.array, gate_w: mx.array, gate_b: mx.array) -> Tuple[mx.array, mx.array]:
    b = int(x.shape[0])
    k = _get_fused_sigmoid_topk8_router_kernel()
    return k(
        inputs=[x.astype(mx.bfloat16), gate_w.astype(mx.bfloat16), gate_b.astype(mx.float32)],
        grid=(128, b, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, 8), (b, 8)],
        output_dtypes=[mx.uint32, mx.float32],
    )


# ---------------------------------------------------------------------------
# 5. Fused 4-Tap Static & Dynamic Short-Convolutions (Exact Causal Decode & Prefill)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_static_sconv_step_kernel(with_residual: bool, out_bf16: bool):
    """Exact 4-tap static short-conv `(conv + x) / sqrt(5)` (+ optional residual add) for any T >= 1.

    conv_w: [C, 4] float32/bf16 (w[c, 3] multiplies current x[t], w[c, 0] multiplies x[t-3]).
    state:  [3, C] float32 (oldest..newest = [x[-3], x[-2], x[-1]]).
    x:      [T, C] float32/bf16.
    Outputs: (out [T, C], new_state [3, C] float32).
    """
    out_t = "bfloat16_t" if out_bf16 else "float"
    inputs = ["x", "state", "conv_w", "residual"] if with_residual else ["x", "state", "conv_w"]
    res_add = "+ float(residual[ulong(t) * ulong(C) + ulong(c)])" if with_residual else ""
    src = f"""
        const uint c = thread_position_in_grid.x;
        const uint C = uint(x_shape[1]);
        const uint T = uint(x_shape[0]);
        if (c >= C) return;

        float w0 = float(conv_w[ulong(c) * 4ul + 0ul]);
        float w1 = float(conv_w[ulong(c) * 4ul + 1ul]);
        float w2 = float(conv_w[ulong(c) * 4ul + 2ul]);
        float w3 = float(conv_w[ulong(c) * 4ul + 3ul]);

        float s0 = state[0ul * ulong(C) + ulong(c)];
        float s1 = state[1ul * ulong(C) + ulong(c)];
        float s2 = state[2ul * ulong(C) + ulong(c)];

        for (uint t = 0u; t < T; ++t) {{
            float cur = float(x[ulong(t) * ulong(C) + ulong(c)]);
            float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
            float y = (conv + cur) * {_INV_SQRT_5:.9g}f;
            out[ulong(t) * ulong(C) + ulong(c)] = {out_t}(y {res_add});
            s0 = s1; s1 = s2; s2 = cur;
        }}
        new_state[0ul * ulong(C) + ulong(c)] = s0;
        new_state[1ul * ulong(C) + ulong(c)] = s1;
        new_state[2ul * ulong(C) + ulong(c)] = s2;
    """
    return mx.fast.metal_kernel(
        name=f"coastline_static_sconv_r{int(with_residual)}_bf{int(out_bf16)}",
        input_names=inputs,
        output_names=["out", "new_state"],
        source=src,
        ensure_row_contiguous=True,
    )


def static_short_conv(
    x: mx.array,
    state: mx.array,
    conv_w: mx.array,
    *,
    residual: Optional[mx.array] = None,
    out_bf16: bool = True,
) -> Tuple[mx.array, mx.array]:
    """Exact causal 4-tap static short-conv `(conv + x) / sqrt(5)` (+ optional residual add)."""
    t, c = int(x.shape[0]), int(x.shape[1])
    with_res = residual is not None
    k = _get_static_sconv_step_kernel(with_res, out_bf16)
    inp = (
        [x.astype(mx.float32), state.astype(mx.float32), conv_w.reshape(c, 4).astype(mx.float32), residual.astype(mx.float32)]
        if with_res
        else [x.astype(mx.float32), state.astype(mx.float32), conv_w.reshape(c, 4).astype(mx.float32)]
    )
    out_dt = mx.bfloat16 if out_bf16 else mx.float32
    n_tg = (c + 127) // 128
    return k(
        inputs=inp,
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t, c), (3, c)],
        output_dtypes=[out_dt, mx.float32],
    )


@functools.lru_cache(maxsize=None)
def _get_dynamic_sconv_step_kernel():
    """Exact 4-tap dynamic short-conv on full layers (L5, L11, L17, L23): `(conv + x) / 3.0`.

    x:           [T, 1024] float32 (k or v before conv)
    state:       [3, 1024] float32 ([x[-3], x[-2], x[-1]])
    static_w:    [4, 1024] float32 (lag 0..3 -> static_w[0] multiplies current x[t]!)
    dyn_w:       [T, 8, 4] float32 (weight_proj(dynamic_input), lag 0..3 per KV head!)
    Outputs: (out [T, 1024] bfloat16, new_state [3, 1024] float32).
    """
    src = r"""
        const uint c = thread_position_in_grid.x; // 0..1023
        if (c >= 1024u) return;
        const uint T = uint(x_shape[0]);
        const uint h = c >> 7; // KV head 0..7

        float sw0 = static_w[0ul * 1024ul + ulong(c)]; // lag 0 (cur)
        float sw1 = static_w[1ul * 1024ul + ulong(c)]; // lag 1 (t-1)
        float sw2 = static_w[2ul * 1024ul + ulong(c)]; // lag 2 (t-2)
        float sw3 = static_w[3ul * 1024ul + ulong(c)]; // lag 3 (t-3)

        float s0 = state[0ul * 1024ul + ulong(c)]; // t-3
        float s1 = state[1ul * 1024ul + ulong(c)]; // t-2
        float s2 = state[2ul * 1024ul + ulong(c)]; // t-1

        for (uint t = 0u; t < T; ++t) {
            float cur = x[ulong(t) * 1024ul + ulong(c)];
            ulong doff = (ulong(t) * 8ul + ulong(h)) * 4ul;
            float w0 = sw0 + dyn_w[doff + 0ul];
            float w1 = sw1 + dyn_w[doff + 1ul];
            float w2 = sw2 + dyn_w[doff + 2ul];
            float w3 = sw3 + dyn_w[doff + 3ul];
            float conv = w0 * cur + w1 * s2 + w2 * s1 + w3 * s0;
            out[ulong(t) * 1024ul + ulong(c)] = bfloat16_t((conv + cur) * (1.0f / 3.0f));
            s0 = s1; s1 = s2; s2 = cur;
        }
        new_state[0ul * 1024ul + ulong(c)] = s0;
        new_state[1ul * 1024ul + ulong(c)] = s1;
        new_state[2ul * 1024ul + ulong(c)] = s2;
    """
    return mx.fast.metal_kernel(
        name="coastline_dynamic_sconv_1024",
        input_names=["x", "state", "static_w", "dyn_w"],
        output_names=["out", "new_state"],
        source=src,
        ensure_row_contiguous=True,
    )


def dynamic_short_conv(
    x: mx.array,
    state: mx.array,
    static_w: mx.array,
    dyn_w: mx.array,
) -> Tuple[mx.array, mx.array]:
    """Exact 4-tap dynamic short-conv for full-attention k/v projections (`(conv + x) / 3.0`)."""
    t = int(x.shape[0])
    k = _get_dynamic_sconv_step_kernel()
    return k(
        inputs=[
            x.reshape(t, 1024).astype(mx.float32),
            state.reshape(3, 1024).astype(mx.float32),
            static_w.reshape(4, 1024).astype(mx.float32),
            dyn_w.reshape(t, 8, 4).astype(mx.float32),
        ],
        grid=(1024, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t, 1024), (3, 1024)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )


# ---------------------------------------------------------------------------
# 6. Fused Online-Softmax GQA Decode/Verify Kernel (Ring Local & Dynamic Global)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_gqa_online_softmax_kernel(is_ring: bool):
    """Exact online-softmax GQA for T in {1..6} decode/verify tokens over FP16 KV cache.

    1 SIMD-group (32 lanes, 4 floats/lane = 128 head_dim) per `(head=0..23, t=0..T-1)`.
    Inputs:
      q:          [T, 24, 128] float32 (scaled, l2-clipped, log-scaled if full)
      k_cache:    [CAP, 8, 128] float16
      v_cache:    [CAP, 8, 128] float16
      rel_logits: [T, 24, 1024] float32 (r @ rel_proj)
      sinks:      [T, 24] float32
      gate:       [T, 3072] float32 (pre-sigmoid output gate)
      meta:       [4] int32:
                    meta[0] = n_valid  (total valid keys in cache, <= 1024 for ring, == total_len for global)
                    meta[1] = oldest   (physical ring start index if is_ring, else 0)
                    meta[2] = q_start_abs (absolute position of query t=0; last key is at q_start_abs + T - 1)
                    meta[3] = k_start_abs (absolute position of oldest valid key in cache)
    Output:
      out:        [T, 3072] float32 (attention output * sigmoid(gate))
    """
    phys_idx = "(oldest + ki) & 1023" if is_ring else "ki"
    src = f"""
        const uint head = threadgroup_position_in_grid.x; // 0..23
        const uint t_idx = threadgroup_position_in_grid.y; // 0..T-1
        const uint lane = thread_index_in_simdgroup;       // 0..31
        const uint kv_head = head / 3u;                    // 0..7 (GQA 24Q / 8KV)

        const int n_valid = meta[0];
        const int oldest = meta[1];
        const int q_abs = meta[2] + int(t_idx);
        const int k_start_abs = meta[3];
        const int max_ki = min(n_valid, q_abs - k_start_abs + 1);

        const ulong q_off = (ulong(t_idx) * 24ul + ulong(head)) * 128ul;
        const float scale = 0.08838834764831845f; // 1 / sqrt(128)
        float q0 = q[q_off + lane]       * scale;
        float q1 = q[q_off + lane + 32u] * scale;
        float q2 = q[q_off + lane + 64u] * scale;
        float q3 = q[q_off + lane + 96u] * scale;

        const device float* rel_row = rel_logits + (ulong(t_idx) * 24ul + ulong(head)) * 1024ul;

        // Per-query zero-value sink initializes online softmax cleanly!
        float m_max = sinks[ulong(t_idx) * 24ul + ulong(head)];
        float l_sum = 1.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        for (int ki = 0; ki < max_ki; ++ki) {{
            int dist = q_abs - (k_start_abs + ki);
            if ({'dist >= 1024' if is_ring else 'false'}) continue;
            int phys = {phys_idx};
            ulong kv_off = (ulong(phys) * 8ul + ulong(kv_head)) * 128ul;
            float k0 = float(k_cache[kv_off + lane]);
            float k1 = float(k_cache[kv_off + lane + 32u]);
            float k2 = float(k_cache[kv_off + lane + 64u]);
            float k3 = float(k_cache[kv_off + lane + 96u]);

            float dot = metal::simd_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
            if (dist >= 0 && dist < 1024) {{
                dot += rel_row[dist];
            }}

            float new_m = max(m_max, dot);
            float alpha = metal::exp(m_max - new_m);
            float p = metal::exp(dot - new_m);
            l_sum = l_sum * alpha + p;
            o0 = metal::fma(p, float(v_cache[kv_off + lane]),       o0 * alpha);
            o1 = metal::fma(p, float(v_cache[kv_off + lane + 32u]), o1 * alpha);
            o2 = metal::fma(p, float(v_cache[kv_off + lane + 64u]), o2 * alpha);
            o3 = metal::fma(p, float(v_cache[kv_off + lane + 96u]), o3 * alpha);
            m_max = new_m;
        }}

        float inv_l = 1.0f / l_sum;
        ulong g_off = ulong(t_idx) * 3072ul + ulong(head) * 128ul;
        // Cast attention output to bf16 before sigmoid(gate) multiply (matches Inkling2GatedOutputProjection)
        float g0 = 1.0f / (1.0f + metal::exp(-gate[g_off + lane]));
        float g1 = 1.0f / (1.0f + metal::exp(-gate[g_off + lane + 32u]));
        float g2 = 1.0f / (1.0f + metal::exp(-gate[g_off + lane + 64u]));
        float g3 = 1.0f / (1.0f + metal::exp(-gate[g_off + lane + 96u]));

        out[g_off + lane]       = float(bfloat16_t(float(bfloat16_t(o0 * inv_l)) * g0));
        out[g_off + lane + 32u] = float(bfloat16_t(float(bfloat16_t(o1 * inv_l)) * g1));
        out[g_off + lane + 64u] = float(bfloat16_t(float(bfloat16_t(o2 * inv_l)) * g2));
        out[g_off + lane + 96u] = float(bfloat16_t(float(bfloat16_t(o3 * inv_l)) * g3));
    """
    return mx.fast.metal_kernel(
        name=f"coastline_gqa_online_ring{int(is_ring)}",
        input_names=["q", "k_cache", "v_cache", "rel_logits", "sinks", "gate", "meta"],
        output_names=["out"],
        source=src,
        ensure_row_contiguous=True,
    )


def gqa_online_decode(
    q: mx.array,
    k_cache: mx.array,
    v_cache: mx.array,
    rel_logits: mx.array,
    sinks: mx.array,
    gate: mx.array,
    *,
    is_ring: bool,
    n_valid: int,
    oldest: int,
    q_start_abs: int,
    k_start_abs: int,
) -> mx.array:
    """Fused online-softmax GQA decode/verify with 1024-band rel_proj bias, per-query sink, and sigmoid gate."""
    t = int(q.shape[0])
    meta = mx.array([n_valid, oldest, q_start_abs, k_start_abs], dtype=mx.int32)
    k = _get_gqa_online_softmax_kernel(is_ring)
    return k(
        inputs=[
            q.reshape(t, 24, 128).astype(mx.float32),
            k_cache,
            v_cache,
            rel_logits.reshape(t, 24, 1024).astype(mx.float32),
            sinks.reshape(t, 24).astype(mx.float32),
            gate.reshape(t, 3072).astype(mx.float32),
            meta,
        ],
        grid=(24 * 32, t, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(t, 3072)],
        output_dtypes=[mx.float32],
    )[0]


# ---------------------------------------------------------------------------
# 7. Fused Decode/Verify Epilogues (Zero Pipeline Bubbles + B=1..6 Bit-Identity)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_fused_qg_inv3072_clip_kernel(apply_log_scale: bool):
    """Fused 2-in-1 inv_mix3072(q) + l2_clip(q_scale) [+ log_scale] AND inv_mix3072(g).

    Grid: `(384, 2 * T, 1)`, threadgroup `(384, 1, 1)` (12 SGs, 1 SG = 256 elems = 2 heads of 128!).
      y in [0..T-1]     -> q_rot[t] -> q_out[t, 24, 128] bf16
      y in [T..2*T-1]   -> g_rot[t] -> g_out[t, 3072]    bf16
    """
    log_code = r"""
        float pos_f = float(q_start_abs[0] + int(t_idx)) + 1.0f;
        float tau = 1.0f + 0.1f * metal::log(max(pos_f * (1.0f / 8192.0f), 1.0f));
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            v[i] = float(bfloat16_t(v[i] * tau));
        }
    """ if apply_log_scale else ""
    inputs = (
        ["q_rot", "g_rot", "q_signs", "g_signs", "q_scale", "U12_T", "q_start_abs"]
        if apply_log_scale
        else ["q_rot", "g_rot", "q_signs", "g_signs", "q_scale", "U12_T"]
    )
    src = f"""
        const uint T = uint(q_rot_shape[0]);
        const uint y_idx = threadgroup_position_in_grid.y;
        const bool is_g = (y_idx >= T);
        const uint t_idx = is_g ? (y_idx - T) : y_idx;
        const uint sg = simdgroup_index_in_threadgroup; // 0..11
        const uint lane = thread_index_in_simdgroup;    // 0..31
        const ulong row_base = ulong(t_idx) * 3072ul;

        const device float* x_in = is_g ? g_rot : q_rot;
        const device float* sgns = is_g ? g_signs : q_signs;

        threadgroup float tg[3072];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = sg * 256u + i * 32u + lane;
            tg[pos] = x_in[row_base + ulong(pos)];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float* ut_row = U12_T + sg * 12u;
        float v[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
        for (uint j = 0u; j < 12u; ++j) {{
            float u = ut_row[j];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                v[i] = metal::fma(u, tg[j * 256u + i * 32u + lane], v[i]);
            }}
        }}
        bfly_256_simd(v, lane);

        if (is_g) {{
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint pos = sg * 256u + i * 32u + lane;
                g_out[row_base + ulong(pos)] = bfloat16_t(v[i] * sgns[pos]);
            }}
        }} else {{
            // Snap to bf16 first (exact match with orthogonal_mix_3072(..., bf16) -> _l2_clip)
            float sq0 = 0.0f, sq1 = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 4u; ++i) {{
                uint pos = sg * 256u + i * 32u + lane;
                float val = float(bfloat16_t(v[i] * sgns[pos])) * q_scale[pos];
                v[i] = val;
                sq0 = metal::fma(val, val, sq0);
            }}
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 4u; i < 8u; ++i) {{
                uint pos = sg * 256u + i * 32u + lane;
                float val = float(bfloat16_t(v[i] * sgns[pos])) * q_scale[pos];
                v[i] = val;
                sq1 = metal::fma(val, val, sq1);
            }}
            float fac0 = min(22.627416997969522f / (metal::sqrt(metal::simd_sum(sq0)) + 1e-6f), 1.0f);
            float fac1 = min(22.627416997969522f / (metal::sqrt(metal::simd_sum(sq1)) + 1e-6f), 1.0f);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 4u; ++i) v[i] = float(bfloat16_t(v[i] * fac0));
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 4u; i < 8u; ++i) v[i] = float(bfloat16_t(v[i] * fac1));
            {log_code}
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint pos = sg * 256u + i * 32u + lane;
                q_out[row_base + ulong(pos)] = bfloat16_t(v[i]);
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_fused_qg_inv3072_ls{int(apply_log_scale)}",
        input_names=inputs,
        output_names=["q_out", "g_out"],
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_qg_inv3072_clip(
    q_rot: mx.array,
    g_rot: mx.array,
    q_signs: mx.array,
    g_signs: mx.array,
    q_scale: mx.array,
    *,
    is_sliding: bool,
    q_start_abs: int,
) -> Tuple[mx.array, mx.array]:
    """Fused inv_mix3072 + l2_clip + optional log_scale for Q, and inv_mix3072 for G."""
    t = int(q_rot.shape[0])
    apply_ls = not is_sliding
    u12_t = unitary_small_mx(12, transpose=True)
    k = _get_fused_qg_inv3072_clip_kernel(apply_ls)
    inp = [
        q_rot.reshape(t, 3072).astype(mx.float32),
        g_rot.reshape(t, 3072).astype(mx.float32),
        q_signs, g_signs, q_scale.reshape(3072), u12_t,
    ]
    if apply_ls:
        inp.append(mx.array([q_start_abs], dtype=mx.int32))
    q_o, g_o = k(
        inputs=inp,
        grid=(384, 2 * t, 1),
        threadgroup=(384, 1, 1),
        output_shapes=[(t, 3072), (t, 3072)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return q_o.reshape(t, 24, 128), g_o


@functools.lru_cache(maxsize=None)
def _get_fused_kv_inv1024_sconv_norm_kernel(is_dynamic: bool, save_hist: bool):
    """Zero-spill 8-SG (256 threads/TG, 4 floats/lane = 1 KV head/SG) inv_mix1024 + 4-tap sconv + clip/norm.

    Grid: `(256, 2, 1)`, threadgroup `(256, 1, 1)` (TG y=0 -> K, TG y=1 -> V).
    Uses ONLY 4 KB TG SRAM (`tg[1024]`) and ~24 registers/thread (zero register spill!).
    """
    inputs = [
        "k_rot", "v_rot", "k_signs", "v_signs",
        "k_state", "v_state", "k_conv_w", "v_conv_w",
    ]
    if is_dynamic:
        inputs.extend(["k_raw", "v_raw", "k_wproj", "v_wproj"])
    outputs = ["k_out", "v_out", "new_k_state", "new_v_state"]
    if save_hist:
        outputs.extend(["k_hist", "v_hist"])

    hist_init = r"""
        device float* p_hist = is_v ? v_hist : k_hist;
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            uint col = sg * 128u + j * 32u + lane;
            p_hist[0ul * 1024ul + ulong(col)] = s0[j];
            p_hist[1ul * 1024ul + ulong(col)] = s1[j];
            p_hist[2ul * 1024ul + ulong(col)] = s2[j];
        }
    """ if save_hist else ""

    hist_write = r"""
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            p_hist[ulong(3u + t) * 1024ul + ulong(sg * 128u + j * 32u + lane)] = cur[j];
        }
    """ if save_hist else ""

    if not is_dynamic:
        w_load = r"""
            float w0[4], w1[4], w2[4], w3[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {
                ulong cw_off = ulong(sg * 128u + j * 32u + lane) * 4ul;
                w0[j] = p_cw[cw_off + 0ul];
                w1[j] = p_cw[cw_off + 1ul];
                w2[j] = p_cw[cw_off + 2ul];
                w3[j] = p_cw[cw_off + 3ul];
            }
        """
        conv_step = f"""
            float cv[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {{
                float cval = w0[j] * s0[j] + w1[j] * s1[j] + w2[j] * s2[j] + w3[j] * cur[j];
                cv[j] = float(bfloat16_t((cval + cur[j]) * {_INV_SQRT_5:.9g}f));
                s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = cur[j];
            }}
        """
    else:
        w_load = r"""
            const device bfloat16_t* p_raw   = is_v ? v_raw   : k_raw;
            const device bfloat16_t* p_wproj = is_v ? v_wproj : k_wproj;
            float sw0[4], sw1[4], sw2[4], sw3[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {
                ulong col = ulong(sg * 128u + j * 32u + lane);
                sw0[j] = p_cw[0ul * 1024ul + col];
                sw1[j] = p_cw[1ul * 1024ul + col];
                sw2[j] = p_cw[2ul * 1024ul + col];
                sw3[j] = p_cw[3ul * 1024ul + col];
            }
        """
        conv_step = r"""
            // Each of the 8 SGs computes its own KV head's 4 dynamic weights in parallel (4-wide vectorized)!
            const device bfloat16_t* raw_t = p_raw + ulong(t) * 2304ul;
            float dw[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint lag = 0u; lag < 4u; ++lag) {
                const device bfloat16_t* wr = p_wproj + ulong(sg * 4u + lag) * 2304ul;
                float acc = 0.0f;
                for (uint c = lane * 4u; c < 2304u; c += 128u) {
                    acc = metal::fma(float(raw_t[c]),      float(wr[c]),      acc);
                    acc = metal::fma(float(raw_t[c + 1u]), float(wr[c + 1u]), acc);
                    acc = metal::fma(float(raw_t[c + 2u]), float(wr[c + 2u]), acc);
                    acc = metal::fma(float(raw_t[c + 3u]), float(wr[c + 3u]), acc);
                }
                dw[lag] = metal::simd_sum(acc);
            }
            float cv[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {
                float cval = (sw0[j] + dw[0]) * cur[j] + (sw1[j] + dw[1]) * s2[j]
                           + (sw2[j] + dw[2]) * s1[j]  + (sw3[j] + dw[3]) * s0[j];
                cv[j] = float(bfloat16_t((cval + cur[j]) * (1.0f / 3.0f)));
                s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = cur[j];
            }
        """

    src = f"""
        const bool is_v = (threadgroup_position_in_grid.y == 1u);
        const uint sg = simdgroup_index_in_threadgroup; // 0..7 (= KV head h!)
        const uint lane = thread_index_in_simdgroup;    // 0..31
        const uint T = uint(k_rot_shape[0]);

        const device float* p_rot   = is_v ? v_rot   : k_rot;
        const device float* p_sgns  = is_v ? v_signs : k_signs;
        const device float* p_st    = is_v ? v_state : k_state;
        const device float* p_cw    = is_v ? v_conv_w : k_conv_w;
        device bfloat16_t*  p_out   = is_v ? v_out   : k_out;
        device float*       p_nst   = is_v ? new_v_state : new_k_state;

        float s0[4], s1[4], s2[4];
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {{
            ulong col = ulong(sg * 128u + j * 32u + lane);
            s0[j] = p_st[0ul * 1024ul + col];
            s1[j] = p_st[1ul * 1024ul + col];
            s2[j] = p_st[2ul * 1024ul + col];
        }}
        {hist_init}
        {w_load}

        threadgroup float tg[1024];
        for (uint t = 0u; t < T; ++t) {{
            ulong row_base = ulong(t) * 1024ul;
            // Exact length-1024 butterfly via 4 SGs (bfly_256_simd) + radix-4 across 4 blocks of 256!
            if (sg < 4u) {{
                float v[8];
                uint blk_off = sg * 256u;
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {{
                    v[i] = p_rot[row_base + ulong(blk_off + i * 32u + lane)];
                }}
                bfly_256_simd(v, lane);
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {{
                    tg[blk_off + i * 32u + lane] = v[i];
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Radix-4 stage across the 4 blocks of 256 (scale 0.5 -> total 0.0625 * 0.5 = 1/32 = 0.03125!)
            // Each of the 8 SGs owns 4 elements of its KV head (sg*128 + j*32 + lane)
            // Block q = sg >> 1 (0..3), offset inside 256-block = ((sg & 1u) * 4u + j) * 32u + lane
            const uint q_blk = sg >> 1;
            const uint half_off = (sg & 1u) * 128u;
            float cur[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {{
                uint off256 = half_off + j * 32u + lane;
                float a0 = tg[0u   + off256];
                float a1 = tg[256u + off256];
                float a2 = tg[512u + off256];
                float a3 = tg[768u + off256];
                float b0 = a0 + a1, b1 = a0 - a1;
                float b2 = a2 + a3, b3 = a2 - a3;
                float y;
                if (q_blk == 0u)      y = (b0 + b2) * 0.5f;
                else if (q_blk == 1u) y = (b1 + b3) * 0.5f;
                else if (q_blk == 2u) y = (b0 - b2) * 0.5f;
                else                  y = (b1 - b3) * 0.5f;
                uint col = sg * 128u + j * 32u + lane;
                cur[j] = float(bfloat16_t(y * p_sgns[col]));
            }}
            {hist_write}
            {conv_step}
            float sq = cv[0] * cv[0] + cv[1] * cv[1] + cv[2] * cv[2] + cv[3] * cv[3];
            sq = metal::simd_sum(sq);
            float scale = is_v
                ? metal::rsqrt(sq * (1.0f / 128.0f) + 1e-6f)
                : min(22.627416997969522f / (metal::sqrt(sq) + 1e-6f), 1.0f);
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {{
                uint col = sg * 128u + j * 32u + lane;
                p_out[row_base + ulong(col)] = bfloat16_t(cv[j] * scale);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {{
            ulong col = ulong(sg * 128u + j * 32u + lane);
            p_nst[0ul * 1024ul + col] = s0[j];
            p_nst[1ul * 1024ul + col] = s1[j];
            p_nst[2ul * 1024ul + col] = s2[j];
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_fused_kv_inv1024_v2_dyn{int(is_dynamic)}_h{int(save_hist)}",
        input_names=inputs,
        output_names=outputs,
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_kv_inv1024_sconv_norm(
    k_rot: mx.array,
    v_rot: mx.array,
    k_signs: mx.array,
    v_signs: mx.array,
    k_state: mx.array,
    v_state: mx.array,
    k_conv_w: mx.array,
    v_conv_w: mx.array,
    *,
    is_dynamic: bool = False,
    k_raw: Optional[mx.array] = None,
    v_raw: Optional[mx.array] = None,
    k_wproj: Optional[mx.array] = None,
    v_wproj: Optional[mx.array] = None,
    save_hist: bool = False,
):
    """Fused inv_mix1024 + static/dynamic 4-tap short-conv + K L2-clip / V RMSNorm."""
    t = int(k_rot.shape[0])
    k = _get_fused_kv_inv1024_sconv_norm_kernel(is_dynamic, save_hist)
    inp = [
        k_rot.reshape(t, 1024).astype(mx.float32),
        v_rot.reshape(t, 1024).astype(mx.float32),
        k_signs, v_signs,
        k_state.reshape(3, 1024).astype(mx.float32),
        v_state.reshape(3, 1024).astype(mx.float32),
        k_conv_w.reshape(-1).astype(mx.float32),
        v_conv_w.reshape(-1).astype(mx.float32),
    ]
    if is_dynamic:
        assert k_raw is not None and v_raw is not None and k_wproj is not None and v_wproj is not None
        inp.extend([
            k_raw.reshape(t, 2304).astype(mx.bfloat16),
            v_raw.reshape(t, 2304).astype(mx.bfloat16),
            k_wproj.reshape(32, 2304).astype(mx.bfloat16),
            v_wproj.reshape(32, 2304).astype(mx.bfloat16),
        ])
    out_shapes = [(t, 1024), (t, 1024), (3, 1024), (3, 1024)]
    out_dtypes = [mx.bfloat16, mx.bfloat16, mx.float32, mx.float32]
    if save_hist:
        out_shapes.extend([(3 + t, 1024), (3 + t, 1024)])
        out_dtypes.extend([mx.float32, mx.float32])
    res = k(
        inputs=inp,
        grid=(256, 2, 1),
        threadgroup=(256, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    k_h = res[0].reshape(t, 8, 128)
    v_h = res[1].reshape(t, 8, 128)
    if save_hist:
        return k_h, v_h, res[2], res[3], res[4], res[5]
    return k_h, v_h, res[2], res[3], None, None


@functools.lru_cache(maxsize=None)
def _get_fused_rel_sink_prep_kernel(apply_log_scale: bool):
    """Vectorized 4-wide rel_linear + l2_clip + rel_proj + sink_proj (256 threads/TG, B=1..6 bit-exact!)."""
    log_code = r"""
        float pos_f = float(q_start_abs[0] + int(t_idx)) + 1.0f;
        float tau = 1.0f + 0.1f * metal::log(max(pos_f * (1.0f / 8192.0f), 1.0f));
        if (tid < 16u) {
            tg_r[tid] = float(bfloat16_t(tg_r[tid] * tau));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    """ if apply_log_scale else ""
    inputs = (
        ["q_raw", "rel_lin_w", "rel_scale", "rel_proj", "sink_w", "q_start_abs"]
        if apply_log_scale
        else ["q_raw", "rel_lin_w", "rel_scale", "rel_proj", "sink_w"]
    )
    src = f"""
        const uint head = threadgroup_position_in_grid.x; // 0..23
        const uint t_idx = threadgroup_position_in_grid.y; // 0..T-1
        const uint tid = thread_position_in_threadgroup.x; // 0..255 (8 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;

        threadgroup float tg_q[2304];
        threadgroup float tg_r[16];
        const device bfloat16_t* q_row = q_raw + ulong(t_idx) * 2304ul;
        for (uint c = tid; c < 2304u; c += 256u) {{
            tg_q[c] = float(q_row[c]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 8 SGs each compute 2 of the 16 rel_linear channels with 4-wide coalesced loads!
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 2u; ++k) {{
            uint d = sg * 2u + k;
            const device bfloat16_t* wr = rel_lin_w + ulong(head * 16u + d) * 2304ul;
            float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
            for (uint c = lane * 4u; c < 2304u; c += 128u) {{
                float4 qv = *reinterpret_cast<const threadgroup float4*>(tg_q + c);
                acc0 = metal::fma(qv.xy, float2(float(wr[c]), float(wr[c + 1u])), acc0);
                acc1 = metal::fma(qv.zw, float2(float(wr[c + 2u]), float(wr[c + 3u])), acc1);
            }}
            float2 s2 = acc0 + acc1;
            float dot = metal::simd_sum(s2.x + s2.y);
            if (lane == 0u) {{
                tg_r[d] = float(bfloat16_t(dot)) * rel_scale[head * 16u + d];
            }}
        }}
        if (sg == 0u) {{
            const device bfloat16_t* sw = sink_w + ulong(head) * 2304ul;
            float2 sa0 = float2(0.0f), sa1 = float2(0.0f);
            for (uint c = lane * 4u; c < 2304u; c += 128u) {{
                float4 qv = *reinterpret_cast<const threadgroup float4*>(tg_q + c);
                sa0 = metal::fma(qv.xy, float2(float(sw[c]), float(sw[c + 1u])), sa0);
                sa1 = metal::fma(qv.zw, float2(float(sw[c + 2u]), float(sw[c + 3u])), sa1);
            }}
            float2 s2 = sa0 + sa1;
            float sdot = metal::simd_sum(s2.x + s2.y);
            if (lane == 0u) {{
                sinks[ulong(t_idx) * 24ul + ulong(head)] = float(bfloat16_t(sdot));
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u) {{
            float sq = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint d = 0u; d < 16u; ++d) sq = metal::fma(tg_r[d], tg_r[d], sq);
            float fac = min(8.0f / (metal::sqrt(sq) + 1e-6f), 1.0f);
            tg_r[tid] = float(bfloat16_t(tg_r[tid] * fac));
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {log_code}

        // 256 threads write 4 elements each -> 1024 rel_logits
        ulong out_base = (ulong(t_idx) * 24ul + ulong(head)) * 1024ul;
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 4u; ++k) {{
            uint col = tid + k * 256u;
            float acc = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint d = 0u; d < 16u; ++d) {{
                acc = metal::fma(tg_r[d], rel_proj[ulong(d) * 1024ul + ulong(col)], acc);
            }}
            rel_logits[out_base + ulong(col)] = acc;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_fused_rel_sink_v2_ls{int(apply_log_scale)}",
        input_names=inputs,
        output_names=["rel_logits", "sinks"],
        source=src,
        ensure_row_contiguous=True,
    )


def fused_rel_sink_prep(
    q_raw: mx.array,
    rel_lin_w: mx.array,
    rel_scale: mx.array,
    rel_proj: mx.array,
    sink_w: mx.array,
    *,
    is_sliding: bool,
    q_start_abs: int,
) -> Tuple[mx.array, mx.array]:
    """Fused rel_linear + l2_clip + optional log_scale + rel_proj + sink_proj (1 launch, B=1..6 bit-exact)."""
    t = int(q_raw.shape[0])
    apply_ls = not is_sliding
    k = _get_fused_rel_sink_prep_kernel(apply_ls)
    inp = [
        q_raw.reshape(t, 2304).astype(mx.bfloat16),
        rel_lin_w, rel_scale.reshape(384), rel_proj, sink_w,
    ]
    if apply_ls:
        inp.append(mx.array([q_start_abs], dtype=mx.int32))
    return k(
        inputs=inp,
        grid=(24 * 256, t, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(t, 24, 1024), (t, 24)],
        output_dtypes=[mx.float32, mx.float32],
    )


@functools.lru_cache(maxsize=None)
def _get_fused_inv2304_sconv_res_kernel(with_res: bool, save_hist: bool):
    """Fused inv_mix2304_kron(o_rot) + post_attn 4-tap short-conv + optional block_residual -> fp32."""
    inputs = ["o_rot", "signs", "U36_T", "state", "conv_w"]
    if with_res:
        inputs.append("block_res")
    outputs = ["out", "new_state"]
    if save_hist:
        outputs.append("hist")

    hist_init = r"""
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {
            uint r = sg + k * 6u;
            uint p0 = r * 64u + lane;
            uint p1 = p0 + 32u;
            hist[0ul * 2304ul + ulong(p0)] = s0_0[k]; hist[0ul * 2304ul + ulong(p1)] = s0_1[k];
            hist[1ul * 2304ul + ulong(p0)] = s1_0[k]; hist[1ul * 2304ul + ulong(p1)] = s1_1[k];
            hist[2ul * 2304ul + ulong(p0)] = s2_0[k]; hist[2ul * 2304ul + ulong(p1)] = s2_1[k];
        }
    """ if save_hist else ""

    hist_write = r"""
        hist[ulong(3u + t) * 2304ul + ulong(p0)] = c0;
        hist[ulong(3u + t) * 2304ul + ulong(p1)] = c1;
    """ if save_hist else ""

    res_add0 = "float(block_res[row_base + ulong(p0)]) + " if with_res else ""
    res_add1 = "float(block_res[row_base + ulong(p1)]) + " if with_res else ""

    src = f"""
        const uint sg = simdgroup_index_in_threadgroup; // 0..5
        const uint lane = thread_index_in_simdgroup;    // 0..31
        const uint T = uint(o_rot_shape[0]);

        float s0_0[6], s1_0[6], s2_0[6], s0_1[6], s1_1[6], s2_1[6];
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {{
            uint r = sg + k * 6u;
            uint p0 = r * 64u + lane;
            uint p1 = p0 + 32u;
            s0_0[k] = state[0ul * 2304ul + ulong(p0)]; s0_1[k] = state[0ul * 2304ul + ulong(p1)];
            s1_0[k] = state[1ul * 2304ul + ulong(p0)]; s1_1[k] = state[1ul * 2304ul + ulong(p1)];
            s2_0[k] = state[2ul * 2304ul + ulong(p0)]; s2_1[k] = state[2ul * 2304ul + ulong(p1)];
        }}
        {hist_init}

        threadgroup float tg[2304];
        for (uint t = 0u; t < T; ++t) {{
            ulong row_base = ulong(t) * 2304ul;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = sg; r < 36u; r += 6u) {{
                uint p0 = r * 64u + lane;
                tg[p0]       = o_rot[row_base + ulong(p0)];
                tg[p0 + 32u] = o_rot[row_base + ulong(p0 + 32u)];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < 6u; ++k) {{
                uint r = sg + k * 6u;
                const device float* ut_row = U36_T + r * 36u;
                float v[2] = {{0.0f, 0.0f}};
                for (uint j = 0u; j < 36u; ++j) {{
                    float u = ut_row[j];
                    v[0] = metal::fma(u, tg[j * 64u + lane], v[0]);
                    v[1] = metal::fma(u, tg[j * 64u + lane + 32u], v[1]);
                }}
                bfly_64_simd(v, lane);
                uint p0 = r * 64u + lane;
                uint p1 = p0 + 32u;
                float c0 = float(bfloat16_t(v[0] * signs[p0]));
                float c1 = float(bfloat16_t(v[1] * signs[p1]));
                {hist_write}
                float4 cw0 = *reinterpret_cast<const device float4*>(conv_w + ulong(p0) * 4ul);
                float4 cw1 = *reinterpret_cast<const device float4*>(conv_w + ulong(p1) * 4ul);
                float cv0 = (cw0.x * s0_0[k] + cw0.y * s1_0[k] + cw0.z * s2_0[k] + cw0.w * c0 + c0) * {_INV_SQRT_5:.9g}f;
                float cv1 = (cw1.x * s0_1[k] + cw1.y * s1_1[k] + cw1.z * s2_1[k] + cw1.w * c1 + c1) * {_INV_SQRT_5:.9g}f;
                s0_0[k] = s1_0[k]; s1_0[k] = s2_0[k]; s2_0[k] = c0;
                s0_1[k] = s1_1[k]; s1_1[k] = s2_1[k]; s2_1[k] = c1;
                out[row_base + ulong(p0)] = {res_add0}float(bfloat16_t(cv0));
                out[row_base + ulong(p1)] = {res_add1}float(bfloat16_t(cv1));
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {{
            uint r = sg + k * 6u;
            uint p0 = r * 64u + lane;
            uint p1 = p0 + 32u;
            new_state[0ul * 2304ul + ulong(p0)] = s0_0[k]; new_state[0ul * 2304ul + ulong(p1)] = s0_1[k];
            new_state[1ul * 2304ul + ulong(p0)] = s1_0[k]; new_state[1ul * 2304ul + ulong(p1)] = s1_1[k];
            new_state[2ul * 2304ul + ulong(p0)] = s2_0[k]; new_state[2ul * 2304ul + ulong(p1)] = s2_1[k];
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_fused_inv2304_sc_r{int(with_res)}_h{int(save_hist)}",
        input_names=inputs,
        output_names=outputs,
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_inv2304_sconv_res(
    o_rot: mx.array,
    signs: mx.array,
    state: mx.array,
    conv_w: mx.array,
    *,
    block_residual: Optional[mx.array] = None,
    save_hist: bool = False,
):
    """Fused inv_mix2304_kron + post_attn 4-tap short-conv + optional block_residual -> fp32."""
    t = int(o_rot.shape[0])
    with_res = block_residual is not None
    u36_t = unitary_small_mx(36, transpose=True)
    k = _get_fused_inv2304_sconv_res_kernel(with_res, save_hist)
    inp = [
        o_rot.reshape(t, 2304).astype(mx.float32),
        signs, u36_t,
        state.reshape(3, 2304).astype(mx.float32),
        conv_w.reshape(2304, 4).astype(mx.float32),
    ]
    if with_res:
        inp.append(block_residual.reshape(t, 2304).astype(mx.bfloat16))
    out_shapes = [(t, 2304), (3, 2304)]
    out_dtypes = [mx.float32, mx.float32]
    if save_hist:
        out_shapes.append((3 + t, 2304))
        out_dtypes.append(mx.float32)
    res = k(
        inputs=inp,
        grid=(192, 1, 1),
        threadgroup=(192, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if save_hist:
        return res[0], res[1], res[2]
    return res[0], res[1], None


@functools.lru_cache(maxsize=None)
def _get_fused_top8_inv2304_sconv_res_kernel(save_hist: bool):
    """Fused MoE top-8 sum + inv_mix2304_kron + post_mlp 4-tap short-conv + residual -> bf16."""
    inputs = ["dn_rot", "weights", "signs", "U36_T", "state", "conv_w", "residual"]
    outputs = ["out", "new_state", "hist"] if save_hist else ["out", "new_state"]

    hist_init = r"""
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {
            uint r = sg + k * 6u;
            uint p0 = r * 64u + lane;
            uint p1 = p0 + 32u;
            hist[0ul * 2304ul + ulong(p0)] = s0_0[k]; hist[0ul * 2304ul + ulong(p1)] = s0_1[k];
            hist[1ul * 2304ul + ulong(p0)] = s1_0[k]; hist[1ul * 2304ul + ulong(p1)] = s1_1[k];
            hist[2ul * 2304ul + ulong(p0)] = s2_0[k]; hist[2ul * 2304ul + ulong(p1)] = s2_1[k];
        }
    """ if save_hist else ""

    hist_write = r"""
        hist[ulong(3u + t) * 2304ul + ulong(p0)] = c0;
        hist[ulong(3u + t) * 2304ul + ulong(p1)] = c1;
    """ if save_hist else ""

    src = f"""
        const uint sg = simdgroup_index_in_threadgroup; // 0..5
        const uint lane = thread_index_in_simdgroup;    // 0..31
        const uint T = uint(weights_shape[0]);

        float s0_0[6], s1_0[6], s2_0[6], s0_1[6], s1_1[6], s2_1[6];
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {{
            uint r = sg + k * 6u;
            uint p0 = r * 64u + lane;
            uint p1 = p0 + 32u;
            s0_0[k] = state[0ul * 2304ul + ulong(p0)]; s0_1[k] = state[0ul * 2304ul + ulong(p1)];
            s1_0[k] = state[1ul * 2304ul + ulong(p0)]; s1_1[k] = state[1ul * 2304ul + ulong(p1)];
            s2_0[k] = state[2ul * 2304ul + ulong(p0)]; s2_1[k] = state[2ul * 2304ul + ulong(p1)];
        }}
        {hist_init}

        threadgroup float tg[2304];
        for (uint t = 0u; t < T; ++t) {{
            float rw[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 8u; ++s) rw[s] = weights[t * 8u + s];

            MLX_MTL_PRAGMA_UNROLL
            for (uint r = sg; r < 36u; r += 6u) {{
                uint p0 = r * 64u + lane;
                uint p1 = p0 + 32u;
                float sm0 = 0.0f, sm1 = 0.0f;
                MLX_MTL_PRAGMA_UNROLL
                for (uint s = 0u; s < 8u; ++s) {{
                    ulong off = ulong(t * 8u + s) * 2304ul;
                    sm0 = metal::fma(rw[s], dn_rot[off + ulong(p0)], sm0);
                    sm1 = metal::fma(rw[s], dn_rot[off + ulong(p1)], sm1);
                }}
                tg[p0] = sm0;
                tg[p1] = sm1;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ulong row_base = ulong(t) * 2304ul;
            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < 6u; ++k) {{
                uint r = sg + k * 6u;
                const device float* ut_row = U36_T + r * 36u;
                float v[2] = {{0.0f, 0.0f}};
                for (uint j = 0u; j < 36u; ++j) {{
                    float u = ut_row[j];
                    v[0] = metal::fma(u, tg[j * 64u + lane], v[0]);
                    v[1] = metal::fma(u, tg[j * 64u + lane + 32u], v[1]);
                }}
                bfly_64_simd(v, lane);
                uint p0 = r * 64u + lane;
                uint p1 = p0 + 32u;
                float c0 = float(bfloat16_t(v[0] * signs[p0]));
                float c1 = float(bfloat16_t(v[1] * signs[p1]));
                {hist_write}
                float4 cw0 = *reinterpret_cast<const device float4*>(conv_w + ulong(p0) * 4ul);
                float4 cw1 = *reinterpret_cast<const device float4*>(conv_w + ulong(p1) * 4ul);
                float cv0 = (cw0.x * s0_0[k] + cw0.y * s1_0[k] + cw0.z * s2_0[k] + cw0.w * c0 + c0) * {_INV_SQRT_5:.9g}f;
                float cv1 = (cw1.x * s0_1[k] + cw1.y * s1_1[k] + cw1.z * s2_1[k] + cw1.w * c1 + c1) * {_INV_SQRT_5:.9g}f;
                s0_0[k] = s1_0[k]; s1_0[k] = s2_0[k]; s2_0[k] = c0;
                s0_1[k] = s1_1[k]; s1_1[k] = s2_1[k]; s2_1[k] = c1;
                out[row_base + ulong(p0)] = bfloat16_t(residual[row_base + ulong(p0)] + float(bfloat16_t(cv0)));
                out[row_base + ulong(p1)] = bfloat16_t(residual[row_base + ulong(p1)] + float(bfloat16_t(cv1)));
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {{
            uint r = sg + k * 6u;
            uint p0 = r * 64u + lane;
            uint p1 = p0 + 32u;
            new_state[0ul * 2304ul + ulong(p0)] = s0_0[k]; new_state[0ul * 2304ul + ulong(p1)] = s0_1[k];
            new_state[1ul * 2304ul + ulong(p0)] = s1_0[k]; new_state[1ul * 2304ul + ulong(p1)] = s1_1[k];
            new_state[2ul * 2304ul + ulong(p0)] = s2_0[k]; new_state[2ul * 2304ul + ulong(p1)] = s2_1[k];
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_fused_top8_inv2304_sc_h{int(save_hist)}",
        input_names=inputs,
        output_names=outputs,
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_top8_inv2304_sconv_res(
    dn_rot: mx.array,
    weights: mx.array,
    signs: mx.array,
    state: mx.array,
    conv_w: mx.array,
    residual: mx.array,
    *,
    save_hist: bool = False,
):
    """Fused MoE top-8 weighted combine + inv_mix2304_kron + post_mlp 4-tap short-conv + residual -> bf16."""
    t = int(weights.shape[0])
    u36_t = unitary_small_mx(36, transpose=True)
    k = _get_fused_top8_inv2304_sconv_res_kernel(save_hist)
    inp = [
        dn_rot.reshape(t * 8, 2304).astype(mx.float32),
        weights.reshape(t, 8).astype(mx.float32),
        signs, u36_t,
        state.reshape(3, 2304).astype(mx.float32),
        conv_w.reshape(2304, 4).astype(mx.float32),
        residual.reshape(t, 2304).astype(mx.float32),
    ]
    out_shapes = [(t, 2304), (3, 2304)]
    out_dtypes = [mx.bfloat16, mx.float32]
    if save_hist:
        out_shapes.append((3 + t, 2304))
        out_dtypes.append(mx.float32)
    res = k(
        inputs=inp,
        grid=(192, 1, 1),
        threadgroup=(192, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if save_hist:
        return res[0], res[1], res[2]
    return res[0], res[1], None


# ---------------------------------------------------------------------------
# 8. Fused Full-Vocab Softcap + Argmax + Top-1 Probability (4-Bit DSpark)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_vocab_softcap_argmax_stage1_kernel():
    """64-TG online-softmax + argmax reduction over V=200,058 after `30 * tanh((base + dyn)/30)`."""
    src = r"""
        const uint tg = threadgroup_position_in_grid.x;    // 0..63
        const uint tid = thread_position_in_threadgroup.x; // 0..255 (8 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint V = uint(base_row_shape[0]);

        float m = -1e30f;
        uint idx = 0u;
        float s = 0.0f;

        const uint stride = 64u * 256u;
        for (uint i = tg * 256u + tid; i < V; i += stride) {
            float z = 30.0f * metal::tanh((base_row[i] + dyn_row[i]) * (1.0f / 30.0f));
            if (z > m) {
                s = s * metal::exp(m - z) + 1.0f;
                m = z;
                idx = i;
            } else {
                s += metal::exp(z - m);
            }
        }

        // SIMD-group reduction
        float sg_m = metal::simd_max(m);
        float sg_s = metal::simd_sum(s * metal::exp(m - sg_m));
        uint cand = (m == sg_m) ? idx : 0xFFFFFFFFu;
        uint sg_idx = metal::simd_min(cand);

        threadgroup float sm_m[8];
        threadgroup float sm_s[8];
        threadgroup uint  sm_i[8];
        if (lane == 0u) { sm_m[sg] = sg_m; sm_s[sg] = sg_s; sm_i[sg] = sg_idx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float tm = sm_m[0];
            uint ti = sm_i[0];
            for (uint k = 1u; k < 8u; ++k) {
                if (sm_m[k] > tm || (sm_m[k] == tm && sm_i[k] < ti)) {
                    tm = sm_m[k]; ti = sm_i[k];
                }
            }
            float ts = 0.0f;
            for (uint k = 0u; k < 8u; ++k) ts += sm_s[k] * metal::exp(sm_m[k] - tm);
            part_max[tg] = tm;
            part_sum[tg] = ts;
            part_idx[tg] = ti;
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_vocab_softcap_argmax_s1",
        input_names=["base_row", "dyn_row"],
        output_names=["part_max", "part_sum", "part_idx"],
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_vocab_softcap_argmax_stage2_kernel():
    src = r"""
        const uint tid = thread_position_in_threadgroup.x; // 0..63
        if (tid != 0u) return;
        float gm = part_max[0];
        uint gi = part_idx[0];
        for (uint k = 1u; k < 64u; ++k) {
            if (part_max[k] > gm || (part_max[k] == gm && part_idx[k] < gi)) {
                gm = part_max[k]; gi = part_idx[k];
            }
        }
        float gs = 0.0f;
        for (uint k = 0u; k < 64u; ++k) {
            gs += part_sum[k] * metal::exp(part_max[k] - gm);
        }
        out_idx[0] = gi;
        out_prob[0] = 1.0f / gs;
    """
    return mx.fast.metal_kernel(
        name="coastline_vocab_softcap_argmax_s2",
        input_names=["part_max", "part_sum", "part_idx"],
        output_names=["out_idx", "out_prob"],
        source=src,
        ensure_row_contiguous=True,
    )


def fused_vocab_softcap_argmax_prob(base_row: mx.array, dyn_row: mx.array) -> Tuple[mx.array, mx.array]:
    """Fused full-vocab `30*tanh((base+dyn)/30)` -> `(argmax_id [], top1_prob [])` in 2 tiny launches."""
    s1 = _get_vocab_softcap_argmax_stage1_kernel()
    s2 = _get_vocab_softcap_argmax_stage2_kernel()
    pm, ps, pi = s1(
        inputs=[base_row.reshape(-1).astype(mx.float32), dyn_row.reshape(-1).astype(mx.float32)],
        grid=(64 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(64,), (64,), (64,)],
        output_dtypes=[mx.float32, mx.float32, mx.uint32],
    )
    oi, op = s2(
        inputs=[pm, ps, pi],
        grid=(64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1,), (1,)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    return oi[0], op[0]


# ---------------------------------------------------------------------------
# 9. Exact Row-Uniform 48-Query Pass Message AttnRes (0.0 B=1..6 Parity!)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_fused_pass_messages_kernel():
    """1-TG (288 threads = 9 SGs) per `(q_idx=0..47, t=0..T-1)` -> 100% B=1..6 bit-exact!"""
    src = f"""
        const uint q_idx = threadgroup_position_in_grid.x; // 0..47
        const uint t_idx = threadgroup_position_in_grid.y; // 0..T-1
        const uint tid = thread_position_in_threadgroup.x; // 0..287 (9 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint blk_off = sg * 256u;
        const uint n_s = uint(states_shape[0]);
        const uint b_tot = uint(states_shape[1]);

        threadgroup float smem[18];
        float q[8];
        ulong q_base = ulong(q_idx) * 2304ul;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            q[i] = msg_q[q_base + ulong(pos)];
        }}

        float logits[8];
        float inv_r[8];
        float max_l = -1e30f;
        for (uint k = 0u; k < n_s; ++k) {{
            ulong soff = (ulong(k) * ulong(b_tot) + ulong(t_idx)) * 2304ul;
            float sq = 0.0f, dt = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint pos = blk_off + i * 32u + lane;
                float sv = states[soff + ulong(pos)];
                sq = metal::fma(sv, sv, sq);
                dt = metal::fma(sv, q[i], dt);
            }}
            sq = metal::simd_sum(sq);
            dt = metal::simd_sum(dt);
            if (lane == 0u) {{ smem[sg] = sq; smem[9u + sg] = dt; }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_sq = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7] + smem[8];
            float tot_dt = smem[9] + smem[10] + smem[11] + smem[12] + smem[13] + smem[14] + smem[15] + smem[16] + smem[17];
            float ir = metal::rsqrt(tot_sq / 2304.0f + 1e-6f);
            inv_r[k] = ir;
            float lg = (tot_dt * ir) * {_INV_SQRT_2304:.9g}f;
            logits[k] = lg;
            max_l = max(max_l, lg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        float sum_e = 0.0f;
        for (uint k = 0u; k < n_s; ++k) {{
            logits[k] = metal::exp(logits[k] - max_l);
            sum_e += logits[k];
        }}
        float inv_e = 1.0f / sum_e;
        float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
        for (uint k = 0u; k < n_s; ++k) {{
            float w = (logits[k] * inv_e) * inv_r[k];
            ulong soff = (ulong(k) * ulong(b_tot) + ulong(t_idx)) * 2304ul;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint pos = blk_off + i * 32u + lane;
                acc[i] = metal::fma(w, states[soff + ulong(pos)], acc[i]);
            }}
        }}
        ulong out_base = (ulong(t_idx) * 48ul + ulong(q_idx)) * 2304ul;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            out[out_base + ulong(pos)] = acc[i];
        }}
    """
    return mx.fast.metal_kernel(
        name="coastline_fused_pass_messages_48q",
        input_names=["states", "msg_q"],
        output_names=["out"],
        source=src,
        ensure_row_contiguous=True,
    )


def fused_pass_messages(states: mx.array, message_query: mx.array) -> mx.array:
    """Exact row-uniform 48-query pass-message AttnRes -> `[T, 12, 4, 2304]` fp32 (B=1..6 bit-exact!)."""
    t = int(states.shape[1])
    k = _get_fused_pass_messages_kernel()
    out = k(
        inputs=[states.astype(mx.float32), message_query.reshape(48, 2304).astype(mx.float32)],
        grid=(48 * 288, t, 1),
        threadgroup=(288, 1, 1),
        output_shapes=[(t, 48, 2304)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(t, 12, 4, 2304)


__all__ = [
    "dynamic_short_conv",
    "fused_attnres_msggate_norm_mix2304",
    "fused_inv1152_swiglu_fwd1152",
    "fused_inv2304_sconv_res",
    "fused_kv_inv1024_sconv_norm",
    "fused_pass_messages",
    "fused_qg_inv3072_clip",
    "fused_rel_sink_prep",
    "fused_sigmoid_topk8_router",
    "fused_top8_inv2304",
    "fused_top8_inv2304_sconv_res",
    "fused_vocab_softcap_argmax_prob",
    "gqa_online_decode",
    "static_short_conv",
]
