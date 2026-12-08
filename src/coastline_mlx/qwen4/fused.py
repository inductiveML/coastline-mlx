"""Rung 3 Fused Metal Decode Kernels for Qwen4-35B-A3B (HyperConnections, GDN, QSA).

Collapses ~1,300+ small elementwise/Basis Metal dispatches per token across:
  1. 81x 4-stream HyperConnections:
       - `fused_hc_prologue_8192`: 4-group zero-centered RMSNorm + block_inject_weight (4x8192) + fwd_Basis_8192
       - `fused_hc_mid_rht256_silu_rht256`: 1-SG register-only inv_Basis_256 -> silu(x/4) -> fwd_Basis_256
       - `fused_hc_epilogue_rht8192_mix`: inv_Basis_8192 -> sigmoid(up) * normed -> 4-stream mean -> (2048,) BF16
       - `fused_hc_residual_inject_8192`: hyper_in + sub_out * inj_w -> (8192,) BF16
  2. 30x GDN Output:
       - `fused_gdn_norm_sigmoid_rht4096`: per-head-128 RMSNorm * weight * sigmoid(z) + fwd_Basis_4096
  3. 10x QSA Output:
       - `fused_qsa_gate_rht4096`: attn * sigmoid(gate) + fwd_Basis_4096
"""

from __future__ import annotations

import functools
import math
from typing import Tuple

import mlx.core as mx

from coastline_mlx.qwen4.basis import _FWHT_POW2_HEADER


# ==============================================================================
# 1. Fused HyperConnection Kernels (B = 1 Decode)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_fused_hc_prologue_8192_kernel(with_inject: bool):
    """Single-TG (16 SGs x 512 = 512 threads, 32 KB TG SRAM):
      1. 4-group (group_size=2048) zero-centered FP32 RMSNorm -> `normed_out` (8192,) BF16
      2. Optional: `inj_w[s] = 2 * sigmoid((normed_out @ block_inject_w[s]) / 4)` -> `inj_w` (4,) BF16
      3. `fwd_Basis_8192(normed_out)` -> `normed_rot` (8192,) FP32
    """
    scale_8192 = 1.0 / math.sqrt(8192.0)
    inject_decl = ""
    inject_body = ""
    if with_inject:
        inject_body = """
        // Compute dot product with block_inject_w[0..3] over this SG's 512 elements using smem[0][0..63]
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            float d_acc = 0.0f;
            const device bfloat16_t* wj = block_inject_w + ulong(j) * 8192ul + ulong(block_off);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 16u; ++i) {
                uint c = i * 32u + lane;
                d_acc = metal::fma(norm_v[i], float(wj[c]), d_acc);
            }
            float s_dot = metal::simd_sum(d_acc);
            if (lane == 0u) smem[0][j * 16u + sg] = s_dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4u) {
            float tot = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 16u; ++s) tot += smem[0][tid * 16u + s];
            float val = 2.0f / (1.0f + metal::exp(-(tot * 0.25f)));
            inj_w[tid] = bfloat16_t(val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
    else:
        inject_body = ""

    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..511
        uint sg = tid >> 5;                          // 0..15 (4 SGs per 2048-stream!)
        uint lane = tid & 31u;
        uint stream = sg >> 2;                       // 0..3
        uint sub_sg = sg & 3u;                       // 0..3 within stream
        uint block_off = sg * 512u;

        threadgroup float smem[16][512];             // Exact 32,768 B (reused for reductions before FWHT!)

        // Step 1: Load 16 elements/lane & compute partial sum of squares for stream RMSNorm
        float raw_v[16];
        float sq_sum = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            float xv = float(hyper_in[block_off + c]);
            raw_v[i] = xv;
            sq_sum = metal::fma(xv, xv, sq_sum);
        }}
        float s_sq = metal::simd_sum(sq_sum);
        if (lane == 0u) smem[0][stream * 4u + sub_sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float stream_sq = smem[0][stream * 4u + 0u] + smem[0][stream * 4u + 1u] + smem[0][stream * 4u + 2u] + smem[0][stream * 4u + 3u];
        float rrms = metal::rsqrt(stream_sq * (1.0f / 2048.0f) + eps[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Apply zero-centered RMSNorm (1 + w) and write BF16 normed_out + prepare Basis_8192 input
        float norm_v[16];
        float v[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            float nv = float(bfloat16_t(raw_v[i] * rrms * hc_norm_w1[col]));
            norm_v[i] = nv;
            normed_out[col] = bfloat16_t(nv);
            v[i] = nv * signs_8192[col];
        }}
        {inject_body}

        // Stage 1 of FWHT_8192 (inner FWHT_512 per SG)
        fwht_512_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            smem[sg][c] = v[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 2 of FWHT_8192 (outer FWHT_16 across 16 SGs, 1 col/thread for tid=0..511)
        float u[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint b = 0u; b < 16u; ++b) u[b] = smem[b][tid];
        fwht_16_in_reg(u);
        MLX_MTL_PRAGMA_UNROLL
        for (uint b = 0u; b < 16u; ++b) {{
            normed_rot[b * 512u + tid] = u[b] * {scale_8192:.9g}f;
        }}
    """
    in_names = ["hyper_in", "hc_norm_w1", "signs_8192", "eps"]
    out_names = ["normed_out", "normed_rot"]
    if with_inject:
        in_names.append("block_inject_w")
        out_names.append("inj_w")
    return mx.fast.metal_kernel(
        name=f"qwen4_fused_hc_prologue_8192_{'inj' if with_inject else 'noinj'}",
        input_names=in_names,
        output_names=out_names,
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


_EPS_CACHE: dict[float, mx.array] = {}


def _get_eps_arr(eps: float) -> mx.array:
    arr = _EPS_CACHE.get(eps)
    if arr is None:
        arr = mx.array([eps], dtype=mx.float32)
        _EPS_CACHE[eps] = arr
    return arr


def fused_hc_prologue_8192(
    hyper_in: mx.array,
    hc_norm_w1: mx.array,
    signs_8192: mx.array,
    eps: float,
    block_inject_w: mx.array | None = None,
):
    """Fused HC norm + optional inject weights + fwd_Basis_8192 for B=1."""
    eps_arr = _get_eps_arr(eps)
    x1 = hyper_in.reshape(8192)
    if block_inject_w is not None:
        k = _get_fused_hc_prologue_8192_kernel(True)
        normed_out, normed_rot, inj_w = k(
            inputs=[x1, hc_norm_w1, signs_8192, eps_arr, block_inject_w],
            grid=(512, 1, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(8192,), (8192,), (4,)],
            output_dtypes=[mx.bfloat16, mx.float32, mx.bfloat16],
        )
        return normed_out, normed_rot, inj_w
    k = _get_fused_hc_prologue_8192_kernel(False)
    normed_out, normed_rot = k(
        inputs=[x1, hc_norm_w1, signs_8192, eps_arr],
        grid=(512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(8192,), (8192,)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return normed_out, normed_rot, None


@functools.lru_cache(maxsize=None)
def _get_fused_hc_mid_rht256_silu_rht256_kernel():
    """1-SG register-only inv_Basis_256 -> silu(x / 4.0) -> fwd_Basis_256 (0 B TG SRAM, < 2 us!)."""
    source = r"""
        uint lane = thread_position_in_threadgroup.x; // 0..31 (8 floats/lane)
        float v[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            uint col = i * 32u + lane;
            v[i] = float(down_rot[col]);
        }
        fwht_256_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            uint col = i * 32u + lane;
            float x = (v[i] * 0.0625f * signs_left[col]) * 0.25f;
            float act = float(bfloat16_t(x / (1.0f + metal::exp(-x))));
            v[i] = act * signs_right[col];
        }
        fwht_256_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            uint col = i * 32u + lane;
            out[col] = v[i] * 0.0625f;
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_hc_mid_256",
        input_names=["down_rot", "signs_left", "signs_right"],
        output_names=["out"],
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


def fused_hc_mid_rht256_silu_rht256(
    down_rot: mx.array,
    signs_left: mx.array,
    signs_right: mx.array,
) -> mx.array:
    k = _get_fused_hc_mid_rht256_silu_rht256_kernel()
    return k(
        inputs=[down_rot.reshape(256).astype(mx.float32), signs_left, signs_right],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(256,)],
        output_dtypes=[mx.float32],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_fused_hc_epilogue_rht8192_mix_kernel():
    """Single-TG (16 SGs x 512, 32 KB TG SRAM): inv_Basis_8192(up_rot) -> sigmoid(up) * normed -> 4-stream mean (2048,)."""
    scale_8192 = 1.0 / math.sqrt(8192.0)
    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..511
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint block_off = sg * 512u;

        threadgroup float smem[16][512];

        float v[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            v[i] = float(up_rot[block_off + c]);
        }}
        fwht_512_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            smem[sg][c] = v[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 2: outer FWHT_16 -> 16 outputs for column `tid` across 4 streams x 4 sub-blocks (512 each)
        // Notice: col = b * 512 + tid. Stream s = b >> 2 (0..3), local_in_2048 = (b & 3) * 512 + tid!
        float u[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint b = 0u; b < 16u; ++b) u[b] = smem[b][tid];
        fwht_16_in_reg(u);

        // For each of the 4 sub-blocks `sub in 0..3` of 512 elements in [0..2047], average across streams s=0..3!
        MLX_MTL_PRAGMA_UNROLL
        for (uint sub = 0u; sub < 4u; ++sub) {{
            float acc = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 4u; ++s) {{
                uint b = s * 4u + sub;
                uint col = b * 512u + tid;
                float up_val = u[b] * {scale_8192:.9g}f * signs_left_8192[col];
                float sig_w = float(bfloat16_t(1.0f / (1.0f + metal::exp(-up_val))));
                acc += float(bfloat16_t(sig_w * float(normed[col])));
            }}
            mixed_out[sub * 512u + tid] = bfloat16_t(acc * 0.25f);
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_hc_epilogue_8192_mix",
        input_names=["up_rot", "normed", "signs_left_8192"],
        output_names=["mixed_out"],
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


def fused_hc_epilogue_rht8192_mix(
    up_rot: mx.array,
    normed: mx.array,
    signs_left_8192: mx.array,
) -> mx.array:
    k = _get_fused_hc_epilogue_rht8192_mix_kernel()
    return k(
        inputs=[up_rot.reshape(8192).astype(mx.float32), normed.reshape(8192), signs_left_8192],
        grid=(512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(1, 1, 2048)],
        output_dtypes=[mx.bfloat16],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_fused_hc_residual_inject_8192_kernel():
    """1-kernel 4-stream residual update: hyper_out[s*2048 + i] = hyper_in[s*2048 + i] + sub_out[i] * inj_w[s]."""
    source = r"""
        uint idx = thread_position_in_grid.x; // 0..2047
        float sub = float(sub_out[idx]);
        float w0 = float(inj_w[0]);
        float w1 = float(inj_w[1]);
        float w2 = float(inj_w[2]);
        float w3 = float(inj_w[3]);
        hyper_out[0u * 2048u + idx] = bfloat16_t(float(hyper_in[0u * 2048u + idx]) + float(bfloat16_t(sub * w0)));
        hyper_out[1u * 2048u + idx] = bfloat16_t(float(hyper_in[1u * 2048u + idx]) + float(bfloat16_t(sub * w1)));
        hyper_out[2u * 2048u + idx] = bfloat16_t(float(hyper_in[2u * 2048u + idx]) + float(bfloat16_t(sub * w2)));
        hyper_out[3u * 2048u + idx] = bfloat16_t(float(hyper_in[3u * 2048u + idx]) + float(bfloat16_t(sub * w3)));
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_hc_residual_8192",
        input_names=["hyper_in", "sub_out", "inj_w"],
        output_names=["hyper_out"],
        source=source,
        ensure_row_contiguous=True,
    )


def fused_hc_residual_inject_8192(hyper_in: mx.array, sub_out: mx.array, inj_w: mx.array) -> mx.array:
    k = _get_fused_hc_residual_inject_8192_kernel()
    return k(
        inputs=[hyper_in.reshape(8192), sub_out.reshape(2048), inj_w.reshape(4)],
        grid=(2048, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 1, 8192)],
        output_dtypes=[mx.bfloat16],
    )[0]


# ==============================================================================
# 2. Fused GDN Sigmoid-Gated RMSNorm + Basis_4096 & QSA Gate + Basis_4096
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_fused_gdn_norm_sigmoid_rht4096_kernel():
    """Single-TG (16 SGs x 256, 16 KB TG SRAM): per-head-128 RMSNorm * w * sigmoid(z) + fwd_Basis_4096."""
    scale_4096 = 1.0 / math.sqrt(4096.0)
    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..511
        uint sg = tid >> 5;                          // 0..15 (each SG owns 256 elements = 2 heads of 128!)
        uint lane = tid & 31u;
        uint block_off = sg * 256u;

        threadgroup float smem[16][256];

        // 2 heads of 128 per SG: head A = elements [0..127] (i=0..3), head B = elements [128..255] (i=4..7)
        float v[8];
        float sq_a = 0.0f, sq_b = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 4u; ++i) {{
            uint c = i * 32u + lane;
            float xv = float(x[block_off + c]);
            v[i] = xv;
            sq_a = metal::fma(xv, xv, sq_a);
        }}
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 4u; i < 8u; ++i) {{
            uint c = i * 32u + lane;
            float xv = float(x[block_off + c]);
            v[i] = xv;
            sq_b = metal::fma(xv, xv, sq_b);
        }}
        float rrms_a = metal::rsqrt(metal::simd_sum(sq_a) * (1.0f / 128.0f) + eps[0]);
        float rrms_b = metal::rsqrt(metal::simd_sum(sq_b) * (1.0f / 128.0f) + eps[0]);

        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 4u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            float nv = float(bfloat16_t(v[i] * rrms_a)) * float(norm_w[c]);
            float g = 1.0f / (1.0f + metal::exp(-float(z[col])));
            v[i] = float(bfloat16_t(nv * g)) * signs_4096[col];
        }}
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 4u; i < 8u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            float nv = float(bfloat16_t(v[i] * rrms_b)) * float(norm_w[c - 128u]);
            float g = 1.0f / (1.0f + metal::exp(-float(z[col])));
            v[i] = float(bfloat16_t(nv * g)) * signs_4096[col];
        }}

        fwht_256_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint c = i * 32u + lane;
            smem[sg][c] = v[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 256u) {{
            float u[16];
            MLX_MTL_PRAGMA_UNROLL
            for (uint b = 0u; b < 16u; ++b) u[b] = smem[b][tid];
            fwht_16_in_reg(u);
            MLX_MTL_PRAGMA_UNROLL
            for (uint b = 0u; b < 16u; ++b) {{
                out_rot[b * 256u + tid] = u[b] * {scale_4096:.9g}f;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_gdn_norm_sig_rht4096",
        input_names=["x", "z", "norm_w", "signs_4096", "eps"],
        output_names=["out_rot"],
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


def fused_gdn_norm_sigmoid_rht4096(
    x: mx.array,
    z: mx.array,
    norm_w: mx.array,
    signs_4096: mx.array,
    eps: float = 1e-6,
) -> mx.array:
    k = _get_fused_gdn_norm_sigmoid_rht4096_kernel()
    return k(
        inputs=[x.reshape(4096), z.reshape(4096), norm_w, signs_4096, _get_eps_arr(eps)],
        grid=(512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(1, 1, 4096)],
        output_dtypes=[mx.float32],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_fused_qsa_gate_rht4096_kernel():
    """Single-TG (16 SGs x 256, 16 KB TG SRAM): attn * sigmoid(gate) + fwd_Basis_4096."""
    scale_4096 = 1.0 / math.sqrt(4096.0)
    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint block_off = sg * 256u;

        threadgroup float smem[16][256];

        float v[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            float g = 1.0f / (1.0f + metal::exp(-float(gate[col])));
            v[i] = float(bfloat16_t(float(attn[col]) * g)) * signs_4096[col];
        }}
        fwht_256_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint c = i * 32u + lane;
            smem[sg][c] = v[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 256u) {{
            float u[16];
            MLX_MTL_PRAGMA_UNROLL
            for (uint b = 0u; b < 16u; ++b) u[b] = smem[b][tid];
            fwht_16_in_reg(u);
            MLX_MTL_PRAGMA_UNROLL
            for (uint b = 0u; b < 16u; ++b) {{
                out_rot[b * 256u + tid] = u[b] * {scale_4096:.9g}f;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_qsa_gate_rht4096",
        input_names=["attn", "gate", "signs_4096"],
        output_names=["out_rot"],
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


def fused_qsa_gate_rht4096(attn: mx.array, gate: mx.array, signs_4096: mx.array) -> mx.array:
    k = _get_fused_qsa_gate_rht4096_kernel()
    return k(
        inputs=[attn.reshape(4096), gate.reshape(4096), signs_4096],
        grid=(512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(1, 1, 4096)],
        output_dtypes=[mx.float32],
    )[0]
