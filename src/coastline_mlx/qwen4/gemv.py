"""Apple Silicon Metal Coastline 2.00 / 3.00 bpw GEMV, Small-Batch GEMM & Indexed MoE Kernels for Qwen4-35B-A3B.

Implements:
  1. Rung 0 Raw GEMV (`cquant_gemv_raw`): direct `[mt*kt, 64/96]` uint8 tile16x16 GEMV
  2. Rung 1 Zero-Bloat Lane-Disjoint SoA GEMV (`cquant_gemv_soa`) with 3 LUT hierarchy variants:
       - `l1_8k`        (K_L1_8K: 8 KB FP16 LUT in L1/constant, 0 B TG SRAM)
       - `tg_32k_4bank` (K_TG_32K_4Bank: 4-way bank-replicated 32 KB TG SRAM)
       - `paired`       (K_Paired_64K for 2.00 bpw / K_Paired_128K for 3.00 bpw: half2 LUT)
     plus configurable `split_k in {1, 2, 4}` and `m_tiles_per_tg in {1, 2}`
  3. Rung 2 Single-Launch Indexed MoE Pipeline:
       - `fused_moe_router_topk8`: [256 x 2048] BF16 GEMV + softmax + top-8 + normalize in 1 TG
       - `cquant_moe_indexed_gate_up_soa`: 1 Metal launch for all 8 active experts x (gate, up)
       - `cquant_moe_indexed_down_reduce_soa`: Variant A (1-TG-per-16-rows looping 8 experts in regs)
       - `cquant_moe_indexed_down_2d_soa`: Variant B (2D (128, 8) grid + weighted sum)
  4. Rung 4 Small-Batch (`2 <= B <= 8`) weight-stationary SoA GEMM & fast dense prefill unpack
"""

from __future__ import annotations

import functools
from typing import Dict, Optional, Tuple

import mlx.core as mx

from coastline_mlx.qwen4.decode import unpack_cquant_to_dense_mlx, unpack_soa_to_dense_mlx


# ==============================================================================
# 0. Paired Half2 LUT Builders (2.00 bpw -> 16384 x half2 = 64 KB; 3.00 bpw -> 32768 x half2 = 128 KB)
# ==============================================================================

_IDX14_PAIR: Optional[Tuple[mx.array, mx.array]] = None
_IDX15_PAIR: Optional[Tuple[mx.array, mx.array]] = None


def build_paired_lut_200(lut_fp16: mx.array) -> mx.array:
    """Build `[..., 16384, 2]` FP16 paired LUT for 2.00 bpw (64 KB per LUT)."""
    global _IDX14_PAIR
    if _IDX14_PAIR is None:
        idx = mx.arange(16384, dtype=mx.uint32)
        _IDX14_PAIR = ((idx >> 2) & 0xFFF, idx & 0xFFF)
    i0, i1 = _IDX14_PAIR
    lut_h = lut_fp16 if lut_fp16.dtype == mx.float16 else lut_fp16.astype(mx.float16)
    return mx.stack([lut_h[..., i0], lut_h[..., i1]], axis=-1)


def build_paired_lut_300(lut_fp16: mx.array) -> mx.array:
    """Build `[..., 32768, 2]` FP16 paired LUT for 3.00 bpw (128 KB per LUT)."""
    global _IDX15_PAIR
    if _IDX15_PAIR is None:
        idx = mx.arange(32768, dtype=mx.uint32)
        _IDX15_PAIR = ((idx >> 3) & 0xFFF, idx & 0xFFF)
    i0, i1 = _IDX15_PAIR
    lut_h = lut_fp16 if lut_fp16.dtype == mx.float16 else lut_fp16.astype(mx.float16)
    return mx.stack([lut_h[..., i0], lut_h[..., i1]], axis=-1)


# ==============================================================================
# 1. Rung 0 Raw Tile16x16 GEMV (2.00 & 3.00 bpw, B = 1..8)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_gemv_raw_kernel(bpw_int: int):
    """Exact raw `[mt*kt, 64/96]` uint8 GEMV for B >= 1 (1 SIMD-group per 16 rows)."""
    if bpw_int == 200:
        bpb = 64
        decode_step = r"""
            ulong pbase = ulong(seq_idx) * 64ul + ulong(lane) * 2ul;
            uint u16 = (uint(packed[pbase]) << 8) | uint(packed[pbase + 1ul]);
            uint u16_prev = metal::simd_shuffle(u16, ushort((lane + 31u) & 31u));
            uint w26 = ((u16_prev & 0x3FFu) << 16) | u16;
            float w0 = float(lut[(w26 >> 14) & 0xFFFu]);
            float w1 = float(lut[(w26 >> 12) & 0xFFFu]);
            float w2 = float(lut[(w26 >> 10) & 0xFFFu]);
            float w3 = float(lut[(w26 >>  8) & 0xFFFu]);
            float w4 = float(lut[(w26 >>  6) & 0xFFFu]);
            float w5 = float(lut[(w26 >>  4) & 0xFFFu]);
            float w6 = float(lut[(w26 >>  2) & 0xFFFu]);
            float w7 = float(lut[ w26        & 0xFFFu]);
        """
    elif bpw_int == 300:
        bpb = 96
        decode_step = r"""
            ulong pbase = ulong(seq_idx) * 96ul + ulong(lane) * 3ul;
            uint u24 = (uint(packed[pbase]) << 16) | (uint(packed[pbase + 1ul]) << 8) | uint(packed[pbase + 2ul]);
            uint u24_prev = metal::simd_shuffle(u24, ushort((lane + 31u) & 31u));
            ulong w33 = (ulong(u24_prev & 0x1FFu) << 24) | ulong(u24);
            float w0 = float(lut[(w33 >> 21) & 0xFFFul]);
            float w1 = float(lut[(w33 >> 18) & 0xFFFul]);
            float w2 = float(lut[(w33 >> 15) & 0xFFFul]);
            float w3 = float(lut[(w33 >> 12) & 0xFFFul]);
            float w4 = float(lut[(w33 >>  9) & 0xFFFul]);
            float w5 = float(lut[(w33 >>  6) & 0xFFFul]);
            float w6 = float(lut[(w33 >>  3) & 0xFFFul]);
            float w7 = float(lut[ w33        & 0xFFFul]);
        """
    else:
        raise ValueError(f"Unsupported bpw_int={bpw_int}")

    source = f"""
        uint lane = thread_position_in_threadgroup.x; // 0..31
        uint m_tile = threadgroup_position_in_grid.x;
        uint b_idx = threadgroup_position_in_grid.y;
        uint n_cols = uint(x_shape[1]);
        uint kt = n_cols >> 4;
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;

        const device float* x_row = x + ulong(b_idx) * ulong(n_cols);
        float acc = 0.0f;
        uint seq_base = m_tile * kt;
        for (uint k_t = 0u; k_t < kt; ++k_t) {{
            uint seq_idx = seq_base + k_t;
            {decode_step}
            uint col0 = k_t * 16u + local_c0;
            float4 xv0 = *reinterpret_cast<const device float4*>(x_row + col0);
            float4 xv1 = *reinterpret_cast<const device float4*>(x_row + col0 + 4u);
            acc = metal::fma(w0, xv0.x, acc);
            acc = metal::fma(w1, xv0.y, acc);
            acc = metal::fma(w2, xv0.z, acc);
            acc = metal::fma(w3, xv0.w, acc);
            acc = metal::fma(w4, xv1.x, acc);
            acc = metal::fma(w5, xv1.y, acc);
            acc = metal::fma(w6, xv1.z, acc);
            acc = metal::fma(w7, xv1.w, acc);
        }}
        acc += metal::simd_shuffle_xor(acc, ushort(1));
        if ((lane & 1u) == 0u) {{
            uint row = m_tile * 16u + local_r;
            uint m_rows = uint(row_alpha_shape[0]);
            out[ulong(b_idx) * ulong(m_rows) + ulong(row)] = acc * float(row_alpha[row]);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_gemv_raw_{bpw_int}",
        input_names=["x", "packed", "lut", "row_alpha"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_gemv_raw(
    x_rot: mx.array,
    packed: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
) -> mx.array:
    """Raw `[mt*kt, 64/96]` uint8 GEMV returning FP32 `(*batch, m)`."""
    orig_shape = x_rot.shape
    b = x_rot.size // n
    x2 = x_rot.reshape(b, n).astype(mx.float32)
    lut_h = lut if lut.dtype == mx.float16 else lut.astype(mx.float16)
    ra_h = row_alpha if row_alpha.dtype == mx.float16 else row_alpha.astype(mx.float16)
    bpw_int = int(round(float(bpw) * 100))
    k = _get_gemv_raw_kernel(bpw_int)
    out = k(
        inputs=[x2, packed, lut_h, ra_h],
        grid=((m // 16) * 32, b, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b, m)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(*orig_shape[:-1], m)


# ==============================================================================
# 2. Rung 1 Zero-Bloat Lane-Disjoint SoA GEMV (L1-8K / TG-32K-4Bank / Paired-Half2 + Split-K)
# ==============================================================================


def _soa_tile_fma_snippet(bpw_int: int, lut_mode: str, u_expr: str, col_expr: str) -> str:
    """Generate MSL snippet to decode 1 tile (8 weights/lane) from `u_expr` and FMA with `x_row + col_expr`."""
    if bpw_int == 200:
        if lut_mode == "tg8k":
            return f"""{{
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                uint _w26 = ((_up & 0x3FFu) << 16) | _u;
                float4 _xv0 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}));
                float4 _xv1 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}) + 4u);
                acc0 = metal::fma(float2(float(tg_lut[(_w26 >> 14) & 0xFFFu]), float(tg_lut[(_w26 >> 12) & 0xFFFu])), _xv0.xy, acc0);
                acc1 = metal::fma(float2(float(tg_lut[(_w26 >> 10) & 0xFFFu]), float(tg_lut[(_w26 >>  8) & 0xFFFu])), _xv0.zw, acc1);
                acc0 = metal::fma(float2(float(tg_lut[(_w26 >>  6) & 0xFFFu]), float(tg_lut[(_w26 >>  4) & 0xFFFu])), _xv1.xy, acc0);
                acc1 = metal::fma(float2(float(tg_lut[(_w26 >>  2) & 0xFFFu]), float(tg_lut[ _w26        & 0xFFFu])), _xv1.zw, acc1);
            }}"""
        if lut_mode == "paired":
            return f"""{{
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                uint _w26 = ((_up & 0x3FFu) << 16) | _u;
                const device half2* _plut = reinterpret_cast<const device half2*>(lut);
                float4 _xv0 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}));
                float4 _xv1 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}) + 4u);
                acc0 = metal::fma(float2(_plut[(_w26 >> 12) & 0x3FFFu]), _xv0.xy, acc0);
                acc1 = metal::fma(float2(_plut[(_w26 >>  8) & 0x3FFFu]), _xv0.zw, acc1);
                acc0 = metal::fma(float2(_plut[(_w26 >>  4) & 0x3FFFu]), _xv1.xy, acc0);
                acc1 = metal::fma(float2(_plut[ _w26        & 0x3FFFu]), _xv1.zw, acc1);
            }}"""
        lut_ref = "tg_lut[bank]" if lut_mode == "tg_32k_4bank" else "lut"
        return f"""{{
            uint _u = ({u_expr});
            uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
            uint _w26 = ((_up & 0x3FFu) << 16) | _u;
            float4 _xv0 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}));
            float4 _xv1 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}) + 4u);
            acc = metal::fma(float({lut_ref}[(_w26 >> 14) & 0xFFFu]), _xv0.x, acc);
            acc = metal::fma(float({lut_ref}[(_w26 >> 12) & 0xFFFu]), _xv0.y, acc);
            acc = metal::fma(float({lut_ref}[(_w26 >> 10) & 0xFFFu]), _xv0.z, acc);
            acc = metal::fma(float({lut_ref}[(_w26 >>  8) & 0xFFFu]), _xv0.w, acc);
            acc = metal::fma(float({lut_ref}[(_w26 >>  6) & 0xFFFu]), _xv1.x, acc);
            acc = metal::fma(float({lut_ref}[(_w26 >>  4) & 0xFFFu]), _xv1.y, acc);
            acc = metal::fma(float({lut_ref}[(_w26 >>  2) & 0xFFFu]), _xv1.z, acc);
            acc = metal::fma(float({lut_ref}[ _w26        & 0xFFFu]), _xv1.w, acc);
        }}"""
    elif bpw_int == 300:
        if lut_mode == "tg8k":
            return f"""{{
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                float4 _xv0 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}));
                float4 _xv1 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}) + 4u);
                acc0 = metal::fma(float2(float(tg_lut[((_up & 0x1FFu) << 3) | (_u >> 21)]),
                                         float(tg_lut[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)])), _xv0.xy, acc0);
                acc1 = metal::fma(float2(float(tg_lut[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)]),
                                         float(tg_lut[(_u >> 12) & 0xFFFu])), _xv0.zw, acc1);
                acc0 = metal::fma(float2(float(tg_lut[(_u >>  9) & 0xFFFu]),
                                         float(tg_lut[(_u >>  6) & 0xFFFu])), _xv1.xy, acc0);
                acc1 = metal::fma(float2(float(tg_lut[(_u >>  3) & 0xFFFu]),
                                         float(tg_lut[ _u        & 0xFFFu])), _xv1.zw, acc1);
            }}"""
        if lut_mode == "paired":
            return f"""{{
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                const device half2* _plut = reinterpret_cast<const device half2*>(lut);
                float4 _xv0 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}));
                float4 _xv1 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}) + 4u);
                uint _p0 = ((_up & 0x1FFu) << 6) | (_u >> 18);
                uint _p1 = ((_up & 0x7u) << 12) | ((_u >> 12) & 0xFFFu);
                uint _p2 = (_u >> 6) & 0x7FFFu;
                uint _p3 = _u & 0x7FFFu;
                acc0 = metal::fma(float2(_plut[_p0]), _xv0.xy, acc0);
                acc1 = metal::fma(float2(_plut[_p1]), _xv0.zw, acc1);
                acc0 = metal::fma(float2(_plut[_p2]), _xv1.xy, acc0);
                acc1 = metal::fma(float2(_plut[_p3]), _xv1.zw, acc1);
            }}"""
        lut_ref = "tg_lut[bank]" if lut_mode == "tg_32k_4bank" else "lut"
        return f"""{{
            uint _u = ({u_expr});
            uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
            float4 _xv0 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}));
            float4 _xv1 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}) + 4u);
            acc = metal::fma(float({lut_ref}[((_up & 0x1FFu) << 3) | (_u >> 21)]), _xv0.x, acc);
            acc = metal::fma(float({lut_ref}[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)]), _xv0.y, acc);
            acc = metal::fma(float({lut_ref}[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)]), _xv0.z, acc);
            acc = metal::fma(float({lut_ref}[(_u >> 12) & 0xFFFu]), _xv0.w, acc);
            acc = metal::fma(float({lut_ref}[(_u >>  9) & 0xFFFu]), _xv1.x, acc);
            acc = metal::fma(float({lut_ref}[(_u >>  6) & 0xFFFu]), _xv1.y, acc);
            acc = metal::fma(float({lut_ref}[(_u >>  3) & 0xFFFu]), _xv1.z, acc);
            acc = metal::fma(float({lut_ref}[ _u        & 0xFFFu]), _xv1.w, acc);
        }}"""
    raise ValueError(f"Unsupported bpw_int={bpw_int}")


@functools.lru_cache(maxsize=None)
def _get_gemv_soa_kernel(bpw_int: int, lut_mode: str, split_k: int, num_sg: int, mt_per_sg: int = 1):
    """Coalesced lane-disjoint SoA GEMV kernel (`l1_8k` / `tg_32k_4bank` / `paired`, `split_k`, `num_sg`, `mt_per_sg`).

    - `num_sg` SIMD-groups per TG: each SG handles `mt_per_sg` distinct M-tiles (`num_sg * mt_per_sg * 16` rows per TG)
      so there is ZERO inter-SG reduction barrier and TG LUT load is amortized over `mt_per_sg` M-tiles!
    - `split_k > 1`: `threadgroup_position_in_grid.y` splits K-superblocks into `split_k` partitions.
    """
    assert lut_mode in ("l1_8k", "tg_32k_4bank", "paired", "tg8k")
    assert split_k in (1, 2, 4)
    assert num_sg in (1, 2, 4, 8)
    assert mt_per_sg in (1, 2, 4)

    tg_setup = ""
    if lut_mode == "tg8k":
        n_threads = num_sg * 32
        tg_setup = f"""
        threadgroup uint4 tg_lut_u4[512];
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_lut_u4);
        const device uint4* lut_v4 = reinterpret_cast<const device uint4*>(lut);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) {{
            tg_lut_u4[idx] = lut_v4[idx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
    elif lut_mode == "tg_32k_4bank":
        n_threads = num_sg * 32
        tg_setup = f"""
        threadgroup half tg_lut[4][4096];
        for (uint idx = tid; idx < 4096u; idx += {n_threads}u) {{
            half lv = lut[idx];
            tg_lut[0][idx] = lv;
            tg_lut[1][idx] = lv;
            tg_lut[2][idx] = lv;
            tg_lut[3][idx] = lv;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint bank = lane & 3u;
        """

    if bpw_int == 200:
        inner_body = f"""
            ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 2ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint k0 = kb * 256u + local_c0;
            {_soa_tile_fma_snippet(200, lut_mode, "c0.x >> 16",      "k0 +   0u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.x & 0xFFFFu",  "k0 +  16u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.y >> 16",      "k0 +  32u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.y & 0xFFFFu",  "k0 +  48u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.z >> 16",      "k0 +  64u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.z & 0xFFFFu",  "k0 +  80u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.w >> 16",      "k0 +  96u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.w & 0xFFFFu",  "k0 + 112u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.x >> 16",      "k0 + 128u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.x & 0xFFFFu",  "k0 + 144u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.y >> 16",      "k0 + 160u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.y & 0xFFFFu",  "k0 + 176u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.z >> 16",      "k0 + 192u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.z & 0xFFFFu",  "k0 + 208u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.w >> 16",      "k0 + 224u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.w & 0xFFFFu",  "k0 + 240u")}
        """
    else:
        inner_body = f"""
            ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint4 c2 = p4[64];
            uint k0 = kb * 256u + local_c0;
            // Group 0: c0.x, c0.y, c0.z
            {_soa_tile_fma_snippet(300, lut_mode, "c0.x >> 8",                                "k0 +   0u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.x & 0xFFu) << 16) | (c0.y >> 16)",    "k0 +  16u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)",   "k0 +  32u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c0.z & 0xFFFFFFu",                         "k0 +  48u")}
            // Group 1: c0.w, c1.x, c1.y
            {_soa_tile_fma_snippet(300, lut_mode, "c0.w >> 8",                                "k0 +  64u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.w & 0xFFu) << 16) | (c1.x >> 16)",    "k0 +  80u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)",   "k0 +  96u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c1.y & 0xFFFFFFu",                         "k0 + 112u")}
            // Group 2: c1.z, c1.w, c2.x
            {_soa_tile_fma_snippet(300, lut_mode, "c1.z >> 8",                                "k0 + 128u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.z & 0xFFu) << 16) | (c1.w >> 16)",    "k0 + 144u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)",   "k0 + 160u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c2.x & 0xFFFFFFu",                         "k0 + 176u")}
            // Group 3: c2.y, c2.z, c2.w
            {_soa_tile_fma_snippet(300, lut_mode, "c2.y >> 8",                                "k0 + 192u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c2.y & 0xFFu) << 16) | (c2.z >> 16)",    "k0 + 208u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)",   "k0 + 224u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c2.w & 0xFFFFFFu",                         "k0 + 240u")}
        """

    if lut_mode in ("tg8k", "paired"):
        acc_init = "float2 acc0 = float2(0.0f); float2 acc1 = float2(0.0f);"
        acc_finish = "float2 _as = acc0 + acc1; float acc = _as.x + _as.y;"
    else:
        acc_init = "float acc = 0.0f;"
        acc_finish = ""
    write_expr = (
        "out[ulong(sk) * ulong(m_rows) + ulong(row)] = acc * float(row_alpha[row]);"
        if split_k > 1
        else "out[row] = acc * float(row_alpha[row]);"
    )

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint m_tile_base = (threadgroup_position_in_grid.x * {num_sg}u + sg) * {mt_per_sg}u;
        uint sk = threadgroup_position_in_grid.y;
        uint m_tiles_total = uint(soa_shape[0]);
        uint kb_total = uint(soa_shape[1]);

        {tg_setup}

        uint kb_per = (kb_total + {split_k}u - 1u) / {split_k}u;
        uint kb_start = sk * kb_per;
        uint kb_end = min(kb_start + kb_per, kb_total);

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        const device float* x_row = x;

        for (uint mt_i = 0u; mt_i < {mt_per_sg}u; ++mt_i) {{
            uint m_tile = m_tile_base + mt_i;
            if (m_tile >= m_tiles_total) break;
            {acc_init}

            for (uint kb = kb_start; kb < kb_end; ++kb) {{
                {inner_body}
            }}

            {acc_finish}
            acc += metal::simd_shuffle_xor(acc, ushort(1));
            if ((lane & 1u) == 0u) {{
                uint row = m_tile * 16u + local_r;
                uint m_rows = m_tiles_total * 16u;
                {write_expr}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_gemv_soa_{bpw_int}_{lut_mode}_sk{split_k}_sg{num_sg}_mt{mt_per_sg}",
        input_names=["x", "soa", "lut", "row_alpha"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_gemv_soa(
    x_rot: mx.array,
    soa: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
    lut_mode: str = "l1_8k",
    split_k: int = 1,
    num_sg: int = 2,
    mt_per_sg: int = 1,
) -> mx.array:
    """Coalesced lane-disjoint SoA GEMV for B=1 returning FP32 `(*batch, m)`."""
    orig_shape = x_rot.shape
    x1 = x_rot.reshape(n).astype(mx.float32)
    lut_h = lut if lut.dtype == mx.float16 else lut.astype(mx.float16)
    ra_h = row_alpha if row_alpha.dtype == mx.float16 else row_alpha.astype(mx.float16)
    bpw_int = int(round(float(bpw) * 100))
    mt = m // 16
    kb_total = n // 256
    sk = min(split_k, kb_total)
    if sk not in (1, 2, 4):
        sk = 1
    k = _get_gemv_soa_kernel(bpw_int, lut_mode, sk, num_sg, mt_per_sg)
    tiles_per_tg = num_sg * mt_per_sg
    n_tg_x = (mt + tiles_per_tg - 1) // tiles_per_tg
    out_shape = (sk, m) if sk > 1 else (m,)
    out = k(
        inputs=[x1, soa, lut_h, ra_h],
        grid=(n_tg_x * num_sg * 32, sk, 1),
        threadgroup=(num_sg * 32, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[mx.float32],
    )[0]
    if sk > 1:
        out = mx.sum(out, axis=0)
    return out.reshape(*orig_shape[:-1], m)


@functools.lru_cache(maxsize=None)
def _get_dual_gemv_300_soa_kernel(lut_mode: str, num_sg: int):
    """Single-launch 2D dual 3.00 bpw GEMV (e.g. shared_expert gate+up `[512 x 2048]` x 2)."""
    assert lut_mode in ("l1_8k", "paired")
    if lut_mode in ("tg8k", "paired"):
        acc_init = "float2 acc0 = float2(0.0f); float2 acc1 = float2(0.0f);"
        acc_finish = "float2 _as = acc0 + acc1; float acc = _as.x + _as.y;"
    else:
        acc_init = "float acc = 0.0f;"
        acc_finish = ""
    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        uint branch = threadgroup_position_in_grid.y; // 0 = A, 1 = B
        uint m_tiles_total = uint(soa_a_shape[0]);
        uint kb_total = uint(soa_a_shape[1]);
        if (m_tile >= m_tiles_total) return;

        const device uint32_t* soa = (branch == 0u) ? soa_a : soa_b;
        const device half* lut = (branch == 0u) ? lut_a : lut_b;
        const device half* row_alpha = (branch == 0u) ? alpha_a : alpha_b;

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        const device float* x_row = x;
        {acc_init}

        for (uint kb = 0u; kb < kb_total; ++kb) {{
            ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint4 c2 = p4[64];
            uint k0 = kb * 256u + local_c0;
            {_soa_tile_fma_snippet(300, lut_mode, "c0.x >> 8",                              "k0 +   0u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.x & 0xFFu) << 16) | (c0.y >> 16)",  "k0 +  16u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", "k0 +  32u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c0.z & 0xFFFFFFu",                       "k0 +  48u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c0.w >> 8",                              "k0 +  64u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.w & 0xFFu) << 16) | (c1.x >> 16)",  "k0 +  80u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", "k0 +  96u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c1.y & 0xFFFFFFu",                       "k0 + 112u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c1.z >> 8",                              "k0 + 128u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.z & 0xFFu) << 16) | (c1.w >> 16)",  "k0 + 144u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", "k0 + 160u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c2.x & 0xFFFFFFu",                       "k0 + 176u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c2.y >> 8",                              "k0 + 192u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c2.y & 0xFFu) << 16) | (c2.z >> 16)",  "k0 + 208u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", "k0 + 224u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c2.w & 0xFFFFFFu",                       "k0 + 240u")}
        }}
        {acc_finish}
        acc += metal::simd_shuffle_xor(acc, ushort(1));
        if ((lane & 1u) == 0u) {{
            uint row = m_tile * 16u + local_r;
            float val = acc * float(row_alpha[row]);
            if (branch == 0u) out_a[row] = val;
            else out_b[row] = val;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_dual_gemv_300_{lut_mode}_sg{num_sg}",
        input_names=["x", "soa_a", "lut_a", "alpha_a", "soa_b", "lut_b", "alpha_b"],
        output_names=["out_a", "out_b"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_dual_gemv_300_soa(
    x_rot: mx.array,
    soa_a: mx.array,
    lut_a: mx.array,
    alpha_a: mx.array,
    soa_b: mx.array,
    lut_b: mx.array,
    alpha_b: mx.array,
    m: int,
    n: int,
    lut_mode: str = "l1_8k",
    num_sg: int = 1,
) -> Tuple[mx.array, mx.array]:
    """Single-launch dual 3.00 bpw SoA GEMV for B=1 -> `(out_a[1, m], out_b[1, m])` FP32."""
    k = _get_dual_gemv_300_soa_kernel(lut_mode, num_sg)
    mt = m // 16
    n_tg_x = (mt + num_sg - 1) // num_sg
    oa, ob = k(
        inputs=[x_rot.reshape(n).astype(mx.float32), soa_a, lut_a, alpha_a, soa_b, lut_b, alpha_b],
        grid=(n_tg_x * num_sg * 32, 2, 1),
        threadgroup=(num_sg * 32, 1, 1),
        output_shapes=[(1, m), (1, m)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return oa, ob


# ==============================================================================
# 3. Rung 2 Single-Launch Indexed MoE Pipeline (Router + Gate/Up + Down)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_fused_moe_router_topk8_kernel():
    """Single-TG [256 x 2048] BF16 router GEMV + FP32 softmax + top-8 + norm (zero CPU sync!)."""
    source = r"""
        // 8 SIMD-groups (256 threads): 1 thread per expert (256 experts)!
        uint tid = thread_position_in_threadgroup.x; // 0..255 = expert e
        uint sg = tid >> 5;
        uint lane = tid & 31u;

        // Load x (2048 floats) cooperatively into TG SRAM (8 KB)
        threadgroup float xs[2048];
        for (uint i = tid; i < 2048u; i += 256u) {
            xs[i] = float(x[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute dot product for expert `tid` (2048 BF16 weights)
        const device bfloat16_t* w_row = router_w + ulong(tid) * 2048ul;
        float acc = 0.0f;
        for (uint i = 0u; i < 2048u; i += 4u) {
            acc = metal::fma(float(w_row[i + 0u]), xs[i + 0u], acc);
            acc = metal::fma(float(w_row[i + 1u]), xs[i + 1u], acc);
            acc = metal::fma(float(w_row[i + 2u]), xs[i + 2u], acc);
            acc = metal::fma(float(w_row[i + 3u]), xs[i + 3u], acc);
        }

        // Round router logit to BF16 to match PyTorch/MLX BF16 linear -> FP32 softmax exactly!
        acc = float(bfloat16_t(acc));

        // Softmax across 256 experts in TG SRAM
        threadgroup float logits[256];
        logits[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mx_v = metal::simd_max(acc);
        threadgroup float sg_max[8];
        if (lane == 0u) sg_max[sg] = mx_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g_max = sg_max[0];
        MLX_MTL_PRAGMA_UNROLL
        for (uint s = 1u; s < 8u; ++s) g_max = max(g_max, sg_max[s]);

        float ex = metal::exp(acc - g_max);
        float sg_s = metal::simd_sum(ex);
        threadgroup float sg_sum[8];
        if (lane == 0u) sg_sum[sg] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g_sum = sg_sum[0];
        MLX_MTL_PRAGMA_UNROLL
        for (uint s = 1u; s < 8u; ++s) g_sum += sg_sum[s];

        float prob = ex / g_sum;
        logits[tid] = prob;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Top-8 selection on lane 0 (256 floats in TG SRAM -> 8 passes, < 0.5 us)
        if (tid == 0u) {
            uint top_idx[8];
            float top_val[8];
            float sum_top = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                float best_v = -1.0f;
                uint best_i = 0u;
                for (uint e = 0u; e < 256u; ++e) {
                    float v = logits[e];
                    if (v > best_v) {
                        best_v = v;
                        best_i = e;
                    }
                }
                top_idx[k] = best_i;
                top_val[k] = best_v;
                sum_top += best_v;
                logits[best_i] = -2.0f;
            }
            float inv_sum = 1.0f / sum_top;
            for (uint k = 0u; k < 8u; ++k) {
                expert_ids[k] = uint16_t(top_idx[k]);
                expert_weights[k] = top_val[k] * inv_sum;
            }
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_moe_router_topk8",
        input_names=["x", "router_w"],
        output_names=["expert_ids", "expert_weights"],
        source=source,
        ensure_row_contiguous=True,
    )


def fused_moe_router_topk8(x: mx.array, router_w: mx.array) -> Tuple[mx.array, mx.array]:
    """Single-TG B=1 router GEMV + softmax + top-8 + norm -> `(expert_ids[8] uint16, weights[8] fp32)`."""
    k = _get_fused_moe_router_topk8_kernel()
    return k(
        inputs=[x.reshape(2048), router_w],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(8,), (8,)],
        output_dtypes=[mx.uint16, mx.float32],
    )


@functools.lru_cache(maxsize=None)
def _get_moe_indexed_gate_up_soa_kernel(lut_mode: str, num_sg: int):
    """Single-launch 2D indexed 2.00 bpw gate + up GEMV across all 8 active experts!

    Grid:
      - x: `m_tiles = 32` (`512 / 16`) divided by `num_sg`
      - y: `16` slots (`0..7` = gate for experts `0..7`, `8..15` = up for experts `0..7`)
    Total TGs at `num_sg=1`: `32 * 16 = 512` TGs -> saturates all 40 M4 Max GPU cores!
    """
    assert lut_mode in ("l1_8k", "paired")
    if lut_mode in ("tg8k", "paired"):
        acc_init = "float2 acc0 = float2(0.0f); float2 acc1 = float2(0.0f);"
        acc_finish = "float2 _as = acc0 + acc1; float acc = _as.x + _as.y;"
    else:
        acc_init = "float acc = 0.0f;"
        acc_finish = ""
    lut_stride = 16384 * 2 if lut_mode == "paired" else 4096

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        uint slot_gu = threadgroup_position_in_grid.y; // 0..7 gate, 8..15 up
        if (m_tile >= 32u) return;

        bool is_up = (slot_gu >= 8u);
        uint slot = slot_gu & 7u;
        uint e_idx = uint(expert_ids[slot]);

        const device uint32_t* soa_base = is_up ? up_soa : gate_soa;
        const device half* alpha_base = is_up ? up_alpha : gate_alpha;
        uint cid = uint(is_up ? up_cid[e_idx] : gate_cid[e_idx]);
        const device half* lut = (is_up ? up_luts : gate_luts) + ulong(cid) * {lut_stride}ul;

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        const device float* x_row = x_rot;
        {acc_init}

        // Each expert has 32 m_tiles x 8 kb_total (K=2048 -> 8 superblocks of 256)
        ulong exp_mt_base = (ulong(e_idx) * 32ul + ulong(m_tile)) * 8ul;
        for (uint kb = 0u; kb < 8u; ++kb) {{
            ulong blk_idx = exp_mt_base + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa_base) + (blk_idx * 2ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint k0 = kb * 256u + local_c0;
            {_soa_tile_fma_snippet(200, lut_mode, "c0.x >> 16",      "k0 +   0u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.x & 0xFFFFu",  "k0 +  16u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.y >> 16",      "k0 +  32u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.y & 0xFFFFu",  "k0 +  48u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.z >> 16",      "k0 +  64u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.z & 0xFFFFu",  "k0 +  80u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.w >> 16",      "k0 +  96u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.w & 0xFFFFu",  "k0 + 112u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.x >> 16",      "k0 + 128u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.x & 0xFFFFu",  "k0 + 144u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.y >> 16",      "k0 + 160u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.y & 0xFFFFu",  "k0 + 176u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.z >> 16",      "k0 + 192u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.z & 0xFFFFu",  "k0 + 208u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.w >> 16",      "k0 + 224u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.w & 0xFFFFu",  "k0 + 240u")}
        }}

        {acc_finish}
        acc += metal::simd_shuffle_xor(acc, ushort(1));
        if ((lane & 1u) == 0u) {{
            uint row = m_tile * 16u + local_r;
            float val = acc * float(alpha_base[ulong(e_idx) * 512ul + ulong(row)]);
            if (is_up) {{
                up_out[ulong(slot) * 512ul + ulong(row)] = val;
            }} else {{
                gate_out[ulong(slot) * 512ul + ulong(row)] = val;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_idx_gu_200_{lut_mode}_sg{num_sg}",
        input_names=[
            "x_rot", "expert_ids",
            "gate_soa", "gate_luts", "gate_alpha", "gate_cid",
            "up_soa", "up_luts", "up_alpha", "up_cid",
        ],
        output_names=["gate_out", "up_out"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_moe_indexed_gate_up_soa(
    x_rot: mx.array,
    expert_ids: mx.array,
    gate_soa: mx.array,
    gate_luts: mx.array,
    gate_alpha: mx.array,
    gate_cid: mx.array,
    up_soa: mx.array,
    up_luts: mx.array,
    up_alpha: mx.array,
    up_cid: mx.array,
    lut_mode: str = "l1_8k",
    num_sg: int = 1,
) -> Tuple[mx.array, mx.array]:
    """Single-launch indexed 2.00 bpw gate + up GEMV for 8 active experts -> `(gate[8,512], up[8,512])`."""
    k = _get_moe_indexed_gate_up_soa_kernel(lut_mode, num_sg)
    n_tg_x = (32 + num_sg - 1) // num_sg
    return k(
        inputs=[
            x_rot.reshape(2048).astype(mx.float32),
            expert_ids.astype(mx.uint16),
            gate_soa, gate_luts, gate_alpha, gate_cid,
            up_soa, up_luts, up_alpha, up_cid,
        ],
        grid=(n_tg_x * num_sg * 32, 16, 1),
        threadgroup=(num_sg * 32, 1, 1),
        output_shapes=[(8, 512), (8, 512)],
        output_dtypes=[mx.float32, mx.float32],
    )


@functools.lru_cache(maxsize=None)
def _get_moe_indexed_down_reduce_soa_kernel(lut_mode: str, num_sg: int):
    """Variant A: 1 SIMD-group per 16 rows loops over all 8 active experts in registers & accumulates weighted sum!

    `down_proj` is `[2048 x 512]` @ 3.00 bpw (`128` M-tiles x `2` K-superblocks of 256).
    128 M-tiles across 40 cores = zero `[8, 2048]` HBM intermediate!
    """
    assert lut_mode in ("l1_8k", "paired")
    lut_stride = 32768 * 2 if lut_mode == "paired" else 4096
    if lut_mode in ("tg8k", "paired"):
        acc_init = "float2 acc0 = float2(0.0f); float2 acc1 = float2(0.0f);"
        acc_finish = "float2 _as = acc0 + acc1; float acc = _as.x + _as.y;"
    else:
        acc_init = "float acc = 0.0f;"
        acc_finish = ""

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        if (m_tile >= 128u) return;

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        uint row = m_tile * 16u + local_r;
        float total_acc = 0.0f;

        for (uint slot = 0u; slot < 8u; ++slot) {{
            uint e_idx = uint(expert_ids[slot]);
            float w_exp = expert_weights[slot];
            uint cid = uint(down_cid[e_idx]);
            const device half* lut = down_luts + ulong(cid) * {lut_stride}ul;
            const device float* x_row = mid_rot + ulong(slot) * 512ul;
            {acc_init}

            ulong exp_mt_base = (ulong(e_idx) * 128ul + ulong(m_tile)) * 2ul;
            MLX_MTL_PRAGMA_UNROLL
            for (uint kb = 0u; kb < 2u; ++kb) {{
                ulong blk_idx = exp_mt_base + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
                uint4 c0 = p4[0];
                uint4 c1 = p4[32];
                uint4 c2 = p4[64];
                uint k0 = kb * 256u + local_c0;
                {_soa_tile_fma_snippet(300, lut_mode, "c0.x >> 8",                                "k0 +   0u")}
                {_soa_tile_fma_snippet(300, lut_mode, "((c0.x & 0xFFu) << 16) | (c0.y >> 16)",    "k0 +  16u")}
                {_soa_tile_fma_snippet(300, lut_mode, "((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)",   "k0 +  32u")}
                {_soa_tile_fma_snippet(300, lut_mode, "c0.z & 0xFFFFFFu",                         "k0 +  48u")}
                {_soa_tile_fma_snippet(300, lut_mode, "c0.w >> 8",                                "k0 +  64u")}
                {_soa_tile_fma_snippet(300, lut_mode, "((c0.w & 0xFFu) << 16) | (c1.x >> 16)",    "k0 +  80u")}
                {_soa_tile_fma_snippet(300, lut_mode, "((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)",   "k0 +  96u")}
                {_soa_tile_fma_snippet(300, lut_mode, "c1.y & 0xFFFFFFu",                         "k0 + 112u")}
                {_soa_tile_fma_snippet(300, lut_mode, "c1.z >> 8",                                "k0 + 128u")}
                {_soa_tile_fma_snippet(300, lut_mode, "((c1.z & 0xFFu) << 16) | (c1.w >> 16)",    "k0 + 144u")}
                {_soa_tile_fma_snippet(300, lut_mode, "((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)",   "k0 + 160u")}
                {_soa_tile_fma_snippet(300, lut_mode, "c2.x & 0xFFFFFFu",                         "k0 + 176u")}
                {_soa_tile_fma_snippet(300, lut_mode, "c2.y >> 8",                                "k0 + 192u")}
                {_soa_tile_fma_snippet(300, lut_mode, "((c2.y & 0xFFu) << 16) | (c2.z >> 16)",    "k0 + 208u")}
                {_soa_tile_fma_snippet(300, lut_mode, "((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)",   "k0 + 224u")}
                {_soa_tile_fma_snippet(300, lut_mode, "c2.w & 0xFFFFFFu",                         "k0 + 240u")}
            }}
            {acc_finish}
            acc += metal::simd_shuffle_xor(acc, ushort(1));
            float alpha = float(down_alpha[ulong(e_idx) * 2048ul + ulong(row)]);
            total_acc = metal::fma(acc * alpha, w_exp, total_acc);
        }}

        if ((lane & 1u) == 0u) {{
            out[row] = total_acc;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_idx_dn_red_300_{lut_mode}_sg{num_sg}",
        input_names=["mid_rot", "expert_ids", "expert_weights", "down_soa", "down_luts", "down_alpha", "down_cid"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_moe_indexed_down_reduce_soa(
    mid_rot: mx.array,
    expert_ids: mx.array,
    expert_weights: mx.array,
    down_soa: mx.array,
    down_luts: mx.array,
    down_alpha: mx.array,
    down_cid: mx.array,
    lut_mode: str = "l1_8k",
    num_sg: int = 1,
) -> mx.array:
    """Variant A: single-launch indexed 3.00 bpw down_proj + weighted sum -> `(2048,)` FP32."""
    k = _get_moe_indexed_down_reduce_soa_kernel(lut_mode, num_sg)
    n_tg_x = (128 + num_sg - 1) // num_sg
    return k(
        inputs=[
            mid_rot.reshape(8, 512).astype(mx.float32),
            expert_ids.astype(mx.uint16),
            expert_weights.astype(mx.float32),
            down_soa, down_luts, down_alpha, down_cid,
        ],
        grid=(n_tg_x * num_sg * 32, 1, 1),
        threadgroup=(num_sg * 32, 1, 1),
        output_shapes=[(2048,)],
        output_dtypes=[mx.float32],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_moe_indexed_down_2d_soa_kernel(lut_mode: str, num_sg: int):
    """Variant B: 2D `(128, 8)` grid writing weighted `[8, 2048]` FP32 for fast parallel reduction."""
    assert lut_mode in ("l1_8k", "paired")
    lut_stride = 32768 * 2 if lut_mode == "paired" else 4096
    if lut_mode in ("tg8k", "paired"):
        acc_init = "float2 acc0 = float2(0.0f); float2 acc1 = float2(0.0f);"
        acc_finish = "float2 _as = acc0 + acc1; float acc = _as.x + _as.y;"
    else:
        acc_init = "float acc = 0.0f;"
        acc_finish = ""

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        uint slot = threadgroup_position_in_grid.y;
        if (m_tile >= 128u) return;

        uint e_idx = uint(expert_ids[slot]);
        float w_exp = expert_weights[slot];
        uint cid = uint(down_cid[e_idx]);
        const device half* lut = down_luts + ulong(cid) * {lut_stride}ul;
        const device float* x_row = mid_rot + ulong(slot) * 512ul;

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        {acc_init}

        ulong exp_mt_base = (ulong(e_idx) * 128ul + ulong(m_tile)) * 2ul;
        MLX_MTL_PRAGMA_UNROLL
        for (uint kb = 0u; kb < 2u; ++kb) {{
            ulong blk_idx = exp_mt_base + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint4 c2 = p4[64];
            uint k0 = kb * 256u + local_c0;
            {_soa_tile_fma_snippet(300, lut_mode, "c0.x >> 8",                                "k0 +   0u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.x & 0xFFu) << 16) | (c0.y >> 16)",    "k0 +  16u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)",   "k0 +  32u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c0.z & 0xFFFFFFu",                         "k0 +  48u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c0.w >> 8",                                "k0 +  64u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.w & 0xFFu) << 16) | (c1.x >> 16)",    "k0 +  80u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)",   "k0 +  96u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c1.y & 0xFFFFFFu",                         "k0 + 112u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c1.z >> 8",                                "k0 + 128u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.z & 0xFFu) << 16) | (c1.w >> 16)",    "k0 + 144u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)",   "k0 + 160u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c2.x & 0xFFFFFFu",                         "k0 + 176u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c2.y >> 8",                                "k0 + 192u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c2.y & 0xFFu) << 16) | (c2.z >> 16)",    "k0 + 208u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)",   "k0 + 224u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c2.w & 0xFFFFFFu",                         "k0 + 240u")}
        }}
        {acc_finish}
        acc += metal::simd_shuffle_xor(acc, ushort(1));
        if ((lane & 1u) == 0u) {{
            uint row = m_tile * 16u + local_r;
            float alpha = float(down_alpha[ulong(e_idx) * 2048ul + ulong(row)]);
            out[ulong(slot) * 2048ul + ulong(row)] = acc * alpha * w_exp;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_idx_dn_2d_300_{lut_mode}_sg{num_sg}",
        input_names=["mid_rot", "expert_ids", "expert_weights", "down_soa", "down_luts", "down_alpha", "down_cid"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_moe_indexed_down_2d_soa(
    mid_rot: mx.array,
    expert_ids: mx.array,
    expert_weights: mx.array,
    down_soa: mx.array,
    down_luts: mx.array,
    down_alpha: mx.array,
    down_cid: mx.array,
    lut_mode: str = "l1_8k",
    num_sg: int = 1,
) -> mx.array:
    """Variant B: 2D `(128, 8)` indexed down_proj + reduction -> `(2048,)` FP32."""
    k = _get_moe_indexed_down_2d_soa_kernel(lut_mode, num_sg)
    n_tg_x = (128 + num_sg - 1) // num_sg
    part = k(
        inputs=[
            mid_rot.reshape(8, 512).astype(mx.float32),
            expert_ids.astype(mx.uint16),
            expert_weights.astype(mx.float32),
            down_soa, down_luts, down_alpha, down_cid,
        ],
        grid=(n_tg_x * num_sg * 32, 8, 1),
        threadgroup=(num_sg * 32, 1, 1),
        output_shapes=[(8, 2048)],
        output_dtypes=[mx.float32],
    )[0]
    return mx.sum(part, axis=0)


# ==============================================================================
# 4. Small-Batch (2 <= B <= 8) Weight-Stationary SoA GEMM & Unified Linear Dispatch
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_gemm_small_b_soa_kernel(bpw_int: int, batch_b: int, num_sg: int):
    """Weight-stationary coalesced lane-disjoint SoA GEMM for 2 <= B <= 8 (reads weights ONCE!)."""
    assert bpw_int in (200, 300) and 2 <= batch_b <= 8

    def _tile_b(u_expr: str, col_expr: str) -> str:
        if bpw_int == 200:
            dec = f"""
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                uint _w26 = ((_up & 0x3FFu) << 16) | _u;
                float _w0 = float(lut[(_w26 >> 14) & 0xFFFu]);
                float _w1 = float(lut[(_w26 >> 12) & 0xFFFu]);
                float _w2 = float(lut[(_w26 >> 10) & 0xFFFu]);
                float _w3 = float(lut[(_w26 >>  8) & 0xFFFu]);
                float _w4 = float(lut[(_w26 >>  6) & 0xFFFu]);
                float _w5 = float(lut[(_w26 >>  4) & 0xFFFu]);
                float _w6 = float(lut[(_w26 >>  2) & 0xFFFu]);
                float _w7 = float(lut[ _w26        & 0xFFFu]);
            """
        else:
            dec = f"""
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                ulong _w33 = (ulong(_up & 0x1FFu) << 24) | ulong(_u);
                float _w0 = float(lut[uint((_w33 >> 21) & 0xFFFul)]);
                float _w1 = float(lut[uint((_w33 >> 18) & 0xFFFul)]);
                float _w2 = float(lut[uint((_w33 >> 15) & 0xFFFul)]);
                float _w3 = float(lut[uint((_w33 >> 12) & 0xFFFul)]);
                float _w4 = float(lut[uint((_w33 >>  9) & 0xFFFul)]);
                float _w5 = float(lut[uint((_w33 >>  6) & 0xFFFul)]);
                float _w6 = float(lut[uint((_w33 >>  3) & 0xFFFul)]);
                float _w7 = float(lut[uint( _w33        & 0xFFFul)]);
            """
        return f"""{{
            {dec}
            uint _c = ({col_expr});
            MLX_MTL_PRAGMA_UNROLL
            for (uint _b = 0u; _b < {batch_b}u; ++_b) {{
                const device float* _xr = x + ulong(_b) * ulong(n_cols) + _c;
                float4 _xv0 = *reinterpret_cast<const device float4*>(_xr);
                float4 _xv1 = *reinterpret_cast<const device float4*>(_xr + 4u);
                acc[_b] = metal::fma(_w0, _xv0.x, acc[_b]);
                acc[_b] = metal::fma(_w1, _xv0.y, acc[_b]);
                acc[_b] = metal::fma(_w2, _xv0.z, acc[_b]);
                acc[_b] = metal::fma(_w3, _xv0.w, acc[_b]);
                acc[_b] = metal::fma(_w4, _xv1.x, acc[_b]);
                acc[_b] = metal::fma(_w5, _xv1.y, acc[_b]);
                acc[_b] = metal::fma(_w6, _xv1.z, acc[_b]);
                acc[_b] = metal::fma(_w7, _xv1.w, acc[_b]);
            }}
        }}"""

    if bpw_int == 200:
        inner = f"""
            ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 2ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint k0 = kb * 256u + local_c0;
            {_tile_b("c0.x >> 16",     "k0 +   0u")}
            {_tile_b("c0.x & 0xFFFFu", "k0 +  16u")}
            {_tile_b("c0.y >> 16",     "k0 +  32u")}
            {_tile_b("c0.y & 0xFFFFu", "k0 +  48u")}
            {_tile_b("c0.z >> 16",     "k0 +  64u")}
            {_tile_b("c0.z & 0xFFFFu", "k0 +  80u")}
            {_tile_b("c0.w >> 16",     "k0 +  96u")}
            {_tile_b("c0.w & 0xFFFFu", "k0 + 112u")}
            {_tile_b("c1.x >> 16",     "k0 + 128u")}
            {_tile_b("c1.x & 0xFFFFu", "k0 + 144u")}
            {_tile_b("c1.y >> 16",     "k0 + 160u")}
            {_tile_b("c1.y & 0xFFFFu", "k0 + 176u")}
            {_tile_b("c1.z >> 16",     "k0 + 192u")}
            {_tile_b("c1.z & 0xFFFFu", "k0 + 208u")}
            {_tile_b("c1.w >> 16",     "k0 + 224u")}
            {_tile_b("c1.w & 0xFFFFu", "k0 + 240u")}
        """
    else:
        inner = f"""
            ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint4 c2 = p4[64];
            uint k0 = kb * 256u + local_c0;
            {_tile_b("c0.x >> 8",                              "k0 +   0u")}
            {_tile_b("((c0.x & 0xFFu) << 16) | (c0.y >> 16)",  "k0 +  16u")}
            {_tile_b("((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", "k0 +  32u")}
            {_tile_b("c0.z & 0xFFFFFFu",                       "k0 +  48u")}
            {_tile_b("c0.w >> 8",                              "k0 +  64u")}
            {_tile_b("((c0.w & 0xFFu) << 16) | (c1.x >> 16)",  "k0 +  80u")}
            {_tile_b("((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", "k0 +  96u")}
            {_tile_b("c1.y & 0xFFFFFFu",                       "k0 + 112u")}
            {_tile_b("c1.z >> 8",                              "k0 + 128u")}
            {_tile_b("((c1.z & 0xFFu) << 16) | (c1.w >> 16)",  "k0 + 144u")}
            {_tile_b("((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", "k0 + 160u")}
            {_tile_b("c2.x & 0xFFFFFFu",                       "k0 + 176u")}
            {_tile_b("c2.y >> 8",                              "k0 + 192u")}
            {_tile_b("((c2.y & 0xFFu) << 16) | (c2.z >> 16)",  "k0 + 208u")}
            {_tile_b("((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", "k0 + 224u")}
            {_tile_b("c2.w & 0xFFFFFFu",                       "k0 + 240u")}
        """

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        uint m_tiles_total = uint(soa_shape[0]);
        uint kb_total = uint(soa_shape[1]);
        if (m_tile >= m_tiles_total) return;

        uint n_cols = kb_total * 256u;
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        float acc[{batch_b}];
        MLX_MTL_PRAGMA_UNROLL
        for (uint _b = 0u; _b < {batch_b}u; ++_b) acc[_b] = 0.0f;

        for (uint kb = 0u; kb < kb_total; ++kb) {{
            {inner}
        }}

        uint row = m_tile * 16u + local_r;
        uint m_rows = m_tiles_total * 16u;
        float alpha = float(row_alpha[row]);
        MLX_MTL_PRAGMA_UNROLL
        for (uint _b = 0u; _b < {batch_b}u; ++_b) {{
            acc[_b] += metal::simd_shuffle_xor(acc[_b], ushort(1));
            if ((lane & 1u) == 0u) {{
                out[ulong(_b) * ulong(m_rows) + ulong(row)] = acc[_b] * alpha;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_gemm_smallb_{bpw_int}_b{batch_b}_sg{num_sg}",
        input_names=["x", "soa", "lut", "row_alpha"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_gemm_small_b_soa(
    x_rot: mx.array,
    soa: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
    num_sg: int = 2,
) -> mx.array:
    """Weight-stationary SoA GEMM for 2 <= B <= 8 -> FP32 `(*batch, m)`."""
    orig_shape = x_rot.shape
    b = x_rot.size // n
    assert 2 <= b <= 8
    x2 = x_rot.reshape(b, n).astype(mx.float32)
    lut_h = lut if lut.dtype == mx.float16 else lut.astype(mx.float16)
    ra_h = row_alpha if row_alpha.dtype == mx.float16 else row_alpha.astype(mx.float16)
    bpw_int = int(round(float(bpw) * 100))
    mt = m // 16
    k = _get_gemm_small_b_soa_kernel(bpw_int, b, num_sg)
    n_tg_x = (mt + num_sg - 1) // num_sg
    out = k(
        inputs=[x2, soa, lut_h, ra_h],
        grid=(n_tg_x * num_sg * 32, 1, 1),
        threadgroup=(num_sg * 32, 1, 1),
        output_shapes=[(b, m)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(*orig_shape[:-1], m)


def cquant_linear_rot(
    x_rot: mx.array,
    packed: Optional[mx.array],
    soa: Optional[mx.array],
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
    lut_mode: str = "l1_8k",
    paired_lut: Optional[mx.array] = None,
    split_k: int = 1,
    num_sg: int = 2,
    mt_per_sg: int = 1,
) -> mx.array:
    """Unified rotated Coastline linear `(x_rot @ Q^T) * row_alpha` returning FP32 `(*batch, m)`."""
    orig_shape = x_rot.shape
    b = x_rot.size // n
    if b == 1:
        if soa is not None:
            use_lut = paired_lut if (lut_mode == "paired" and paired_lut is not None) else lut
            use_mode = lut_mode if (lut_mode != "paired" or paired_lut is not None) else "l1_8k"
            return cquant_gemv_soa(x_rot, soa, use_lut, row_alpha, m, n, bpw, use_mode, split_k, num_sg, mt_per_sg)
        assert packed is not None
        return cquant_gemv_raw(x_rot, packed, lut, row_alpha, m, n, bpw)
    if 2 <= b <= 8 and soa is not None:
        return cquant_gemm_small_b_soa(x_rot, soa, lut, row_alpha, m, n, bpw, num_sg=num_sg)
    # Prefill (B > 8): direct unpack -> BF16 matmul -> FP32 row_alpha
    if soa is not None:
        q_mat = unpack_soa_to_dense_mlx(soa, lut, m, n, bpw, out_dtype=mx.bfloat16)
    else:
        assert packed is not None, "Either soa or raw packed tensor required for prefill"
        q_mat = unpack_cquant_to_dense_mlx(packed, lut, m, n, bpw, out_dtype=mx.bfloat16)
    x_bf16 = x_rot.reshape(b, n).astype(mx.bfloat16)
    y_raw = mx.matmul(x_bf16, q_mat.T).astype(mx.float32)
    y_rot = y_raw * row_alpha.astype(mx.float32)
    return y_rot.reshape(*orig_shape[:-1], m)
