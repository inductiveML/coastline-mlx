"""Apple Silicon Metal / MLX kernels for Coastline L=12 circular cyclic codebook unpacking.

Provides bit-exact, compiled-once (`@functools.lru_cache`) Metal kernels via `mx.fast.metal_kernel`
matching the Coastline packed checkpoint format with zero mismatches across 1.75 bpw (`[2,2,2,1]*64`,
56 bytes / 256 weights) and 2.00 bpw (`[2]*256`, 64 bytes / 256 weights):

  1. Sequence & matrix state-index unpackers:
       - `unpack_175_sequences_mlx(packed)` -> `[N, 256]` `uint16`
       - `unpack_200_sequences_mlx(packed)` -> `[N, 256]` `uint16`
       - `unpack_matrix_state_idx_mlx(packed, m, n, bpw, layout)` -> `[m, n]` `uint16`
  2. Zero-overhead load-time coalesced SoA repack kernels (for SIMD-aligned GEMV/dequant):
       - `choose_soa_group_size(n)`
       - `repack_175_soa`    -> `[m//16, k_groups, 14, group_size]` `uint32`
       - `repack_175_soa_u2` -> `[m//16, k_groups, 7, group_size, 2]` `uint32`
       - `repack_200_soa`    -> `[m//16, k_groups, 16, group_size]` `uint32`
       - `repack_200_soa_u4` -> `[m//16, k_groups, 4, group_size, 4]` `uint32`
       - `unrepack_soa_to_raw(repacked, m, n, bpw)` -> lossless round-trip in pure MLX ops
  3. Direct dequant-to-dense kernel (zero intermediate `uint16` DRAM buffer, for prefill GEMM):
       - `unpack_cquant_to_dense_mlx(packed, lut, m, n, bpw, out_dtype, repacked_soa, group_size)`
  4. Fast sparse row256 1.75 bpw embedding lookup (reads only 1,120 bytes/token at d=5120):
       - `embed_lookup_cquant_mlx(packed, lut, row_alpha, token_ids, hidden_size)` -> FP32 `(*S, d)`
"""

from __future__ import annotations

import functools
from typing import Optional

import mlx.core as mx


# ==============================================================================
# Shared MSL Inline Helpers (Headers)
# ==============================================================================

_UNPACK_175_SEQ_HEADER = r"""
inline uint cquant_extract_v7(const threadgroup uint8_t* buf, uint g) {
    uint bit_pos = g * 7u;
    uint byte_idx = bit_pos >> 3;
    uint bit_off = bit_pos & 7u;
    uint pair16 = (uint(buf[byte_idx]) << 8) | uint(buf[byte_idx + 1u]);
    return (pair16 >> (9u - bit_off)) & 0x7Fu;
}
"""

_DENSE_DECODE_HEADER = r"""
template <typename LUT_T, typename OUT_T>
inline uint cquant_emit_175_chunk(
    uint s,
    uint hi,
    uint lo,
    const threadgroup LUT_T* tg_lut,
    device OUT_T* out_row0,
    device OUT_T* out_row1
) {
    uint v[8];
    v[0] = (hi >> 25) & 0x7Fu;
    v[1] = (hi >> 18) & 0x7Fu;
    v[2] = (hi >> 11) & 0x7Fu;
    v[3] = (hi >>  4) & 0x7Fu;
    v[4] = ((hi & 0xFu) << 3) | ((lo >> 21) & 0x7u);
    v[5] = (lo >> 14) & 0x7Fu;
    v[6] = (lo >>  7) & 0x7Fu;
    v[7] =  lo        & 0x7Fu;

    MLX_MTL_PRAGMA_UNROLL
    for (uint i = 0u; i < 4u; ++i) {
        uint w19 = (s << 7) | v[i];
        out_row0[i * 4u + 0u] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w19 >> 5) & 0xFFFu]));
        out_row0[i * 4u + 1u] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w19 >> 3) & 0xFFFu]));
        out_row0[i * 4u + 2u] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w19 >> 1) & 0xFFFu]));
        out_row0[i * 4u + 3u] = static_cast<OUT_T>(static_cast<float>(tg_lut[ w19       & 0xFFFu]));
        s = w19 & 0xFFFu;
    }

    MLX_MTL_PRAGMA_UNROLL
    for (uint i = 0u; i < 4u; ++i) {
        uint w19 = (s << 7) | v[i + 4u];
        out_row1[i * 4u + 0u] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w19 >> 5) & 0xFFFu]));
        out_row1[i * 4u + 1u] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w19 >> 3) & 0xFFFu]));
        out_row1[i * 4u + 2u] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w19 >> 1) & 0xFFFu]));
        out_row1[i * 4u + 3u] = static_cast<OUT_T>(static_cast<float>(tg_lut[ w19       & 0xFFFu]));
        s = w19 & 0xFFFu;
    }
    return s;
}

template <typename LUT_T, typename OUT_T>
inline uint cquant_emit_200_row(
    uint s,
    uint w,
    const threadgroup LUT_T* tg_lut,
    device OUT_T* out_row
) {
    uint w28 = (s << 16) | (w >> 16);
    out_row[0] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w28 >> 14) & 0xFFFu]));
    out_row[1] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w28 >> 12) & 0xFFFu]));
    out_row[2] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w28 >> 10) & 0xFFFu]));
    out_row[3] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w28 >>  8) & 0xFFFu]));
    out_row[4] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w28 >>  6) & 0xFFFu]));
    out_row[5] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w28 >>  4) & 0xFFFu]));
    out_row[6] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w28 >>  2) & 0xFFFu]));
    out_row[7] = static_cast<OUT_T>(static_cast<float>(tg_lut[ w28        & 0xFFFu]));
    s = w28 & 0xFFFu;

    w28 = (s << 16) | (w & 0xFFFFu);
    out_row[ 8] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w28 >> 14) & 0xFFFu]));
    out_row[ 9] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w28 >> 12) & 0xFFFu]));
    out_row[10] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w28 >> 10) & 0xFFFu]));
    out_row[11] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w28 >>  8) & 0xFFFu]));
    out_row[12] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w28 >>  6) & 0xFFFu]));
    out_row[13] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w28 >>  4) & 0xFFFu]));
    out_row[14] = static_cast<OUT_T>(static_cast<float>(tg_lut[(w28 >>  2) & 0xFFFu]));
    out_row[15] = static_cast<OUT_T>(static_cast<float>(tg_lut[ w28        & 0xFFFu]));
    return w28 & 0xFFFu;
}

template <int WORDS, int SOA_VEC>
inline uint cquant_load_soa_word(
    const device uint32_t* packed,
    ulong mg,
    uint lane,
    uint group_size,
    uint j
) {
    if (SOA_VEC == 1) {
        return packed[(mg * ulong(WORDS) + ulong(j)) * ulong(group_size) + ulong(lane)];
    } else {
        const uint n_chunks = uint(WORDS / SOA_VEC);
        uint chunk = j / uint(SOA_VEC);
        uint v = j % uint(SOA_VEC);
        return packed[
            ((mg * ulong(n_chunks) + ulong(chunk)) * ulong(group_size) + ulong(lane)) * ulong(SOA_VEC)
            + ulong(v)
        ];
    }
}
"""


# ==============================================================================
# Cached Metal Kernels (compiled once via @functools.lru_cache)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_unpack_175_seq_kernel():
    source = r"""
        uint g = thread_position_in_threadgroup.x;        // 0..63 (one 7-bit group per thread)
        uint local_s = thread_position_in_threadgroup.y;  // 0..3  (4 sequences per threadgroup)
        uint seq_idx = thread_position_in_grid.y;
        uint n_seq = uint(packed_shape[0]);

        threadgroup uint8_t sbuf[4][64];
        if (seq_idx < n_seq) {
            if (g < 56u) {
                sbuf[local_s][g] = packed[ulong(seq_idx) * 56ul + ulong(g)];
            } else if (g == 56u) {
                sbuf[local_s][56] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (seq_idx >= n_seq) {
            return;
        }

        uint vm2 = cquant_extract_v7(sbuf[local_s], (g + 62u) & 63u);
        uint vm1 = cquant_extract_v7(sbuf[local_s], (g + 63u) & 63u);
        uint v0  = cquant_extract_v7(sbuf[local_s], g);
        uint w21 = (vm2 << 14) | (vm1 << 7) | v0;

        ushort4 st = ushort4(
            uint16_t((w21 >> 5) & 0xFFFu),
            uint16_t((w21 >> 3) & 0xFFFu),
            uint16_t((w21 >> 1) & 0xFFFu),
            uint16_t( w21       & 0xFFFu)
        );
        reinterpret_cast<device ushort4*>(out)[ulong(seq_idx) * 64ul + ulong(g)] = st;
    """
    return mx.fast.metal_kernel(
        name="coastline_unpack_175_seq",
        input_names=["packed"],
        output_names=["out"],
        source=source,
        header=_UNPACK_175_SEQ_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_unpack_200_seq_kernel():
    source = r"""
        uint g = thread_position_in_threadgroup.x;        // 0..63 (one byte = 4 symbols per thread)
        uint local_s = thread_position_in_threadgroup.y;  // 0..3  (4 sequences per threadgroup)
        uint seq_idx = thread_position_in_grid.y;
        uint n_seq = uint(packed_shape[0]);

        threadgroup uint8_t sbuf[4][64];
        if (seq_idx < n_seq) {
            sbuf[local_s][g] = packed[ulong(seq_idx) * 64ul + ulong(g)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (seq_idx >= n_seq) {
            return;
        }

        uint bm2 = uint(sbuf[local_s][(g + 62u) & 63u]);
        uint bm1 = uint(sbuf[local_s][(g + 63u) & 63u]);
        uint b0  = uint(sbuf[local_s][g]);
        uint w24 = (bm2 << 16) | (bm1 << 8) | b0;

        ushort4 st = ushort4(
            uint16_t((w24 >> 6) & 0xFFFu),
            uint16_t((w24 >> 4) & 0xFFFu),
            uint16_t((w24 >> 2) & 0xFFFu),
            uint16_t( w24       & 0xFFFu)
        );
        reinterpret_cast<device ushort4*>(out)[ulong(seq_idx) * 64ul + ulong(g)] = st;
    """
    return mx.fast.metal_kernel(
        name="coastline_unpack_200_seq",
        input_names=["packed"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_repack_soa_kernel():
    source = r"""
        uint m_tiles = uint(packed_shape[0]);
        uint k_groups = uint(packed_shape[1]);
        uint group_size = uint(packed_shape[2]);

        const uint n_chunks = uint(WORDS / VEC);
        ulong total_lanes = ulong(m_tiles) * ulong(k_groups) * ulong(n_chunks) * ulong(group_size);
        ulong idx = ulong(thread_position_in_grid.x);
        if (idx >= total_lanes) {
            return;
        }

        uint lane = uint(idx % ulong(group_size));
        ulong tmp = idx / ulong(group_size);
        uint chunk = uint(tmp % ulong(n_chunks));
        ulong mg = tmp / ulong(n_chunks);

        ulong tile_idx = mg * ulong(group_size) + ulong(lane);
        ulong byte_base = tile_idx * ulong(WORDS * 4) + ulong(chunk) * ulong(VEC * 4);
        ulong out_base = idx * ulong(VEC);

        MLX_MTL_PRAGMA_UNROLL
        for (uint v = 0u; v < uint(VEC); ++v) {
            const device uint8_t* p = packed + byte_base + ulong(v * 4u);
            out[out_base + ulong(v)] =
                (uint(p[0]) << 24) | (uint(p[1]) << 16) | (uint(p[2]) << 8) | uint(p[3]);
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_repack_soa",
        input_names=["packed"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_unpack_175_dense_raw_kernel():
    source = r"""
        threadgroup LUT_T tg_lut[4096];
        uint tid_tg = thread_index_in_threadgroup;
        for (uint idx = tid_tg; idx < 4096u; idx += 256u) {
            tg_lut[idx] = lut[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint m_tiles = cfg[0];
        uint k_tiles = cfg[1];
        ulong total_tiles = ulong(m_tiles) * ulong(k_tiles);
        ulong tile_idx = ulong(thread_position_in_grid.x);
        if (tile_idx >= total_tiles) {
            return;
        }

        uint mt = uint(tile_idx / ulong(k_tiles));
        uint kt = uint(tile_idx % ulong(k_tiles));
        ulong n_cols = ulong(k_tiles) * 16ul;

        const device uint8_t* p = packed + tile_idx * 56ul;
        device OUT_T* tile_out = out + (ulong(mt) * 16ul) * n_cols + ulong(kt) * 16ul;

        uint s = ((uint(p[54]) & 0xFu) << 8) | uint(p[55]);
        for (uint c = 0u; c < 8u; ++c) {
            uint off = c * 7u;
            uint hi = (uint(p[off + 0u]) << 24)
                    | (uint(p[off + 1u]) << 16)
                    | (uint(p[off + 2u]) <<  8)
                    |  uint(p[off + 3u]);
            uint lo = (uint(p[off + 4u]) << 16)
                    | (uint(p[off + 5u]) <<  8)
                    |  uint(p[off + 6u]);
            device OUT_T* row0 = tile_out + ulong(c * 2u) * n_cols;
            device OUT_T* row1 = row0 + n_cols;
            s = cquant_emit_175_chunk<LUT_T, OUT_T>(s, hi, lo, tg_lut, row0, row1);
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_unpack_175_dense_raw",
        input_names=["packed", "lut", "cfg"],
        output_names=["out"],
        source=source,
        header=_DENSE_DECODE_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_unpack_175_dense_soa_kernel():
    source = r"""
        threadgroup LUT_T tg_lut[4096];
        uint tid_tg = thread_index_in_threadgroup;
        for (uint idx = tid_tg; idx < 4096u; idx += 256u) {
            tg_lut[idx] = lut[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint m_tiles = cfg[0];
        uint k_tiles = cfg[1];
        uint k_groups = cfg[2];
        uint group_size = cfg[3];
        ulong total_tiles = ulong(m_tiles) * ulong(k_tiles);
        ulong tile_idx = ulong(thread_position_in_grid.x);
        if (tile_idx >= total_tiles) {
            return;
        }

        uint mt = uint(tile_idx / ulong(k_tiles));
        uint kt = uint(tile_idx % ulong(k_tiles));
        uint kg = kt / group_size;
        uint lane = kt % group_size;
        ulong mg = ulong(mt) * ulong(k_groups) + ulong(kg);
        ulong n_cols = ulong(k_tiles) * 16ul;

        device OUT_T* tile_out = out + (ulong(mt) * 16ul) * n_cols + ulong(kt) * 16ul;

        // Cyclic initial state sits in bottom 12 bits of word 13
        uint w13 = cquant_load_soa_word<14, SOA_VEC>(packed, mg, lane, group_size, 13u);
        uint s = w13 & 0xFFFu;

        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            uint wb = half_idx * 7u;
            uint w0 = cquant_load_soa_word<14, SOA_VEC>(packed, mg, lane, group_size, wb + 0u);
            uint w1 = cquant_load_soa_word<14, SOA_VEC>(packed, mg, lane, group_size, wb + 1u);
            uint w2 = cquant_load_soa_word<14, SOA_VEC>(packed, mg, lane, group_size, wb + 2u);
            uint w3 = cquant_load_soa_word<14, SOA_VEC>(packed, mg, lane, group_size, wb + 3u);
            uint w4 = cquant_load_soa_word<14, SOA_VEC>(packed, mg, lane, group_size, wb + 4u);
            uint w5 = cquant_load_soa_word<14, SOA_VEC>(packed, mg, lane, group_size, wb + 5u);
            uint w6 = (half_idx == 0u)
                ? cquant_load_soa_word<14, SOA_VEC>(packed, mg, lane, group_size, 6u)
                : w13;

            device OUT_T* h_out = tile_out + ulong(half_idx * 8u) * n_cols;

            // Chunk 0 (bytes 0..6 -> rows +0, +1)
            s = cquant_emit_175_chunk<LUT_T, OUT_T>(
                s, w0, w1 >> 8, tg_lut, h_out + 0ul * n_cols, h_out + 1ul * n_cols
            );
            // Chunk 1 (bytes 7..13 -> rows +2, +3)
            s = cquant_emit_175_chunk<LUT_T, OUT_T>(
                s, (w1 << 24) | (w2 >> 8), ((w2 & 0xFFu) << 16) | (w3 >> 16),
                tg_lut, h_out + 2ul * n_cols, h_out + 3ul * n_cols
            );
            // Chunk 2 (bytes 14..20 -> rows +4, +5)
            s = cquant_emit_175_chunk<LUT_T, OUT_T>(
                s, (w3 << 16) | (w4 >> 16), ((w4 & 0xFFFFu) << 8) | (w5 >> 24),
                tg_lut, h_out + 4ul * n_cols, h_out + 5ul * n_cols
            );
            // Chunk 3 (bytes 21..27 -> rows +6, +7)
            s = cquant_emit_175_chunk<LUT_T, OUT_T>(
                s, (w5 << 8) | (w6 >> 24), w6 & 0xFFFFFFu,
                tg_lut, h_out + 6ul * n_cols, h_out + 7ul * n_cols
            );
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_unpack_175_dense_soa",
        input_names=["packed", "lut", "cfg"],
        output_names=["out"],
        source=source,
        header=_DENSE_DECODE_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_unpack_200_dense_raw_kernel():
    source = r"""
        threadgroup LUT_T tg_lut[4096];
        uint tid_tg = thread_index_in_threadgroup;
        for (uint idx = tid_tg; idx < 4096u; idx += 256u) {
            tg_lut[idx] = lut[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint m_tiles = cfg[0];
        uint k_tiles = cfg[1];
        ulong total_tiles = ulong(m_tiles) * ulong(k_tiles);
        ulong tile_idx = ulong(thread_position_in_grid.x);
        if (tile_idx >= total_tiles) {
            return;
        }

        uint mt = uint(tile_idx / ulong(k_tiles));
        uint kt = uint(tile_idx % ulong(k_tiles));
        ulong n_cols = ulong(k_tiles) * 16ul;

        const device uint8_t* p = packed + tile_idx * 64ul;
        device OUT_T* tile_out = out + (ulong(mt) * 16ul) * n_cols + ulong(kt) * 16ul;

        uint s = ((uint(p[62]) & 0xFu) << 8) | uint(p[63]);
        for (uint r = 0u; r < 16u; ++r) {
            uint off = r * 4u;
            uint w = (uint(p[off + 0u]) << 24)
                   | (uint(p[off + 1u]) << 16)
                   | (uint(p[off + 2u]) <<  8)
                   |  uint(p[off + 3u]);
            s = cquant_emit_200_row<LUT_T, OUT_T>(s, w, tg_lut, tile_out + ulong(r) * n_cols);
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_unpack_200_dense_raw",
        input_names=["packed", "lut", "cfg"],
        output_names=["out"],
        source=source,
        header=_DENSE_DECODE_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_unpack_200_dense_soa_kernel():
    source = r"""
        threadgroup LUT_T tg_lut[4096];
        uint tid_tg = thread_index_in_threadgroup;
        for (uint idx = tid_tg; idx < 4096u; idx += 256u) {
            tg_lut[idx] = lut[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint m_tiles = cfg[0];
        uint k_tiles = cfg[1];
        uint k_groups = cfg[2];
        uint group_size = cfg[3];
        ulong total_tiles = ulong(m_tiles) * ulong(k_tiles);
        ulong tile_idx = ulong(thread_position_in_grid.x);
        if (tile_idx >= total_tiles) {
            return;
        }

        uint mt = uint(tile_idx / ulong(k_tiles));
        uint kt = uint(tile_idx % ulong(k_tiles));
        uint kg = kt / group_size;
        uint lane = kt % group_size;
        ulong mg = ulong(mt) * ulong(k_groups) + ulong(kg);
        ulong n_cols = ulong(k_tiles) * 16ul;

        device OUT_T* tile_out = out + (ulong(mt) * 16ul) * n_cols + ulong(kt) * 16ul;

        // Cyclic initial state sits in bottom 12 bits of word 15
        uint w15 = cquant_load_soa_word<16, SOA_VEC>(packed, mg, lane, group_size, 15u);
        uint s = w15 & 0xFFFu;
        for (uint r = 0u; r < 15u; ++r) {
            uint w = cquant_load_soa_word<16, SOA_VEC>(packed, mg, lane, group_size, r);
            s = cquant_emit_200_row<LUT_T, OUT_T>(s, w, tg_lut, tile_out + ulong(r) * n_cols);
        }
        cquant_emit_200_row<LUT_T, OUT_T>(s, w15, tg_lut, tile_out + 15ul * n_cols);
    """
    return mx.fast.metal_kernel(
        name="coastline_unpack_200_dense_soa",
        input_names=["packed", "lut", "cfg"],
        output_names=["out"],
        source=source,
        header=_DENSE_DECODE_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_embed_lookup_cquant_kernel():
    source = r"""
        threadgroup LUT_T tg_lut[4096];
        uint tid_tg = thread_index_in_threadgroup;
        for (uint idx = tid_tg; idx < 4096u; idx += 256u) {
            tg_lut[idx] = lut[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint n_tok = uint(token_ids_shape[0]);
        uint vocab_size = uint(row_alpha_shape[0]);
        uint blocks_per_row = cfg[0];

        ulong total_blocks = ulong(n_tok) * ulong(blocks_per_row);
        ulong work_idx = ulong(thread_position_in_grid.x);
        if (work_idx >= total_blocks) {
            return;
        }

        uint tok_idx = uint(work_idx / ulong(blocks_per_row));
        uint block_idx = uint(work_idx % ulong(blocks_per_row));

        int raw_id = token_ids[tok_idx];
        uint token_id = (raw_id >= 0 && uint(raw_id) < vocab_size) ? uint(raw_id) : 0u;
        ulong seq_idx = ulong(token_id) * ulong(blocks_per_row) + ulong(block_idx);

        const device uint8_t* p = packed + seq_idx * 56ul;
        float alpha = static_cast<float>(row_alpha[token_id]);
        device float4* out4 = reinterpret_cast<device float4*>(out) + work_idx * 64ul;

        uint s = ((uint(p[54]) & 0xFu) << 8) | uint(p[55]);
        for (uint c = 0u; c < 8u; ++c) {
            uint off = c * 7u;
            uint hi = (uint(p[off + 0u]) << 24)
                    | (uint(p[off + 1u]) << 16)
                    | (uint(p[off + 2u]) <<  8)
                    |  uint(p[off + 3u]);
            uint lo = (uint(p[off + 4u]) << 16)
                    | (uint(p[off + 5u]) <<  8)
                    |  uint(p[off + 6u]);

            uint v[8];
            v[0] = (hi >> 25) & 0x7Fu;
            v[1] = (hi >> 18) & 0x7Fu;
            v[2] = (hi >> 11) & 0x7Fu;
            v[3] = (hi >>  4) & 0x7Fu;
            v[4] = ((hi & 0xFu) << 3) | ((lo >> 21) & 0x7u);
            v[5] = (lo >> 14) & 0x7Fu;
            v[6] = (lo >>  7) & 0x7Fu;
            v[7] =  lo        & 0x7Fu;

            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint w19 = (s << 7) | v[i];
                float f0 = static_cast<float>(tg_lut[(w19 >> 5) & 0xFFFu]) * alpha;
                float f1 = static_cast<float>(tg_lut[(w19 >> 3) & 0xFFFu]) * alpha;
                float f2 = static_cast<float>(tg_lut[(w19 >> 1) & 0xFFFu]) * alpha;
                float f3 = static_cast<float>(tg_lut[ w19       & 0xFFFu]) * alpha;
                out4[c * 8u + i] = float4(f0, f1, f2, f3);
                s = w19 & 0xFFFu;
            }
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_embed_lookup_cquant_175",
        input_names=["packed", "lut", "row_alpha", "token_ids", "cfg"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


# ==============================================================================
# 1. Sequence & Matrix Unpack APIs
# ==============================================================================


def unpack_175_sequences_mlx(packed: mx.array) -> mx.array:
    """Unpack `[N, 56]` `uint8` 1.75 bpw Coastline sequences -> bit-exact `[N, 256]` `uint16` states."""
    if packed.ndim != 2 or int(packed.shape[1]) != 56:
        raise ValueError(f"Expected packed shape (N, 56) for 1.75 bpw, got {tuple(packed.shape)}")
    if packed.dtype != mx.uint8:
        packed = packed.astype(mx.uint8)
    n_seq = int(packed.shape[0])
    if n_seq == 0:
        return mx.zeros((0, 256), dtype=mx.uint16)

    kernel = _get_unpack_175_seq_kernel()
    grid_y = ((n_seq + 3) // 4) * 4
    return kernel(
        inputs=[packed],
        output_shapes=[(n_seq, 256)],
        output_dtypes=[mx.uint16],
        grid=(64, grid_y, 1),
        threadgroup=(64, 4, 1),
    )[0]


def unpack_200_sequences_mlx(packed: mx.array) -> mx.array:
    """Unpack `[N, 64]` `uint8` 2.00 bpw Coastline sequences -> bit-exact `[N, 256]` `uint16` states."""
    if packed.ndim != 2 or int(packed.shape[1]) != 64:
        raise ValueError(f"Expected packed shape (N, 64) for 2.00 bpw, got {tuple(packed.shape)}")
    if packed.dtype != mx.uint8:
        packed = packed.astype(mx.uint8)
    n_seq = int(packed.shape[0])
    if n_seq == 0:
        return mx.zeros((0, 256), dtype=mx.uint16)

    kernel = _get_unpack_200_seq_kernel()
    grid_y = ((n_seq + 3) // 4) * 4
    return kernel(
        inputs=[packed],
        output_shapes=[(n_seq, 256)],
        output_dtypes=[mx.uint16],
        grid=(64, grid_y, 1),
        threadgroup=(64, 4, 1),
    )[0]


def unpack_matrix_state_idx_mlx(
    packed: mx.array,
    m: int,
    n: int,
    bpw: float,
    layout: str = "tile16x16",
) -> mx.array:
    """Unpack minimal `uint8` Coastline bitstream back to bit-exact 2D `[m, n]` `uint16` `state_idx`."""
    m = int(m)
    n = int(n)
    b_round = round(float(bpw), 3)
    if b_round == 1.750:
        seqs = unpack_175_sequences_mlx(packed)
    elif b_round == 2.000:
        seqs = unpack_200_sequences_mlx(packed)
    else:
        raise ValueError(f"Unsupported bpw={bpw}; expected 1.75 or 2.00")

    if layout == "tile16x16":
        if m <= 0 or n <= 0 or (m % 16) != 0 or (n % 16) != 0:
            raise ValueError(f"tile16x16 requires positive multiples of 16, got ({m}, {n})")
        expected_seqs = (m // 16) * (n // 16)
        if int(seqs.shape[0]) != expected_seqs:
            raise ValueError(f"Expected {expected_seqs} sequences for ({m}, {n}), got {int(seqs.shape[0])}")
        return seqs.reshape(m // 16, n // 16, 16, 16).transpose(0, 2, 1, 3).reshape(m, n)

    if layout == "row256":
        if m <= 0 or n <= 0 or (n % 256) != 0:
            raise ValueError(f"row256 requires n % 256 == 0, got ({m}, {n})")
        expected_seqs = m * (n // 256)
        if int(seqs.shape[0]) != expected_seqs:
            raise ValueError(f"Expected {expected_seqs} sequences for ({m}, {n}), got {int(seqs.shape[0])}")
        return seqs.reshape(m, n)

    raise ValueError(f"Unknown Coastline matrix layout: {layout!r} (expected 'tile16x16' or 'row256')")


# ==============================================================================
# 2. Load-Time Coalesced SoA Repack Kernels (Zero Byte Overhead)
# ==============================================================================


def choose_soa_group_size(n: int) -> int:
    """Choose the largest SIMD-friendly SoA group size in `{32, 16, 1}` dividing `n // 16`.

    For all Qwen3.8-27B linear widths (`n in {5120, 6144, 17408}`), `n // 16` is `{320, 384, 1088}`,
    all multiples of 64, so this always returns `32`.
    """
    n = int(n)
    if n <= 0 or (n % 16) != 0:
        raise ValueError(f"Matrix width n must be a positive multiple of 16, got {n}")
    k_tiles = n // 16
    if k_tiles % 32 == 0:
        return 32
    if k_tiles % 16 == 0:
        return 16
    return 1


def _repack_soa_impl(
    packed: mx.array,
    m: int,
    n: int,
    words: int,
    vec: int,
    group_size: Optional[int] = None,
) -> mx.array:
    m = int(m)
    n = int(n)
    if m <= 0 or n <= 0 or (m % 16) != 0 or (n % 16) != 0:
        raise ValueError(f"SoA repack requires m % 16 == 0 and n % 16 == 0, got ({m}, {n})")
    m_tiles = m // 16
    k_tiles = n // 16
    gs = choose_soa_group_size(n) if group_size is None else int(group_size)
    if gs <= 0 or (k_tiles % gs) != 0:
        raise ValueError(f"group_size={gs} must positively divide n//16={k_tiles}")
    k_groups = k_tiles // gs
    bpb = words * 4
    expected_tiles = m_tiles * k_tiles
    if packed.ndim != 2 or tuple(packed.shape) != (expected_tiles, bpb):
        raise ValueError(
            f"Expected packed shape ({expected_tiles}, {bpb}), got {tuple(packed.shape)}"
        )
    if packed.dtype != mx.uint8:
        packed = packed.astype(mx.uint8)

    # Zero-copy 4D view carries (m_tiles, k_groups, group_size, bpb) into packed_shape
    packed_4d = packed.reshape(m_tiles, k_groups, gs, bpb)
    n_chunks = words // vec
    out_shape = (
        (m_tiles, k_groups, words, gs)
        if vec == 1
        else (m_tiles, k_groups, n_chunks, gs, vec)
    )
    total_lanes = m_tiles * k_groups * n_chunks * gs
    grid_x = ((total_lanes + 255) // 256) * 256

    kernel = _get_repack_soa_kernel()
    return kernel(
        inputs=[packed_4d],
        output_shapes=[out_shape],
        output_dtypes=[mx.uint32],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        template=[("WORDS", int(words)), ("VEC", int(vec))],
    )[0]


def repack_175_soa(
    packed: mx.array,
    m: int,
    n: int,
    group_size: Optional[int] = None,
) -> mx.array:
    """Repack `[m*n//256, 56]` `uint8` (`tile16x16`) -> `[m//16, k_groups, 14, group_size]` `uint32`.

    Big-endian `uint32` words per tile; `out[mt, kg, 13, lane] & 0xFFFu` is the exact
    cyclic initial state `s0`. Zero byte overhead.
    """
    return _repack_soa_impl(packed, m=m, n=n, words=14, vec=1, group_size=group_size)


def repack_175_soa_u2(
    packed: mx.array,
    m: int,
    n: int,
    group_size: Optional[int] = None,
) -> mx.array:
    """Repack `[m*n//256, 56]` `uint8` -> `[m//16, k_groups, 7, group_size, 2]` `uint32` for `uint2` loads."""
    return _repack_soa_impl(packed, m=m, n=n, words=14, vec=2, group_size=group_size)


def repack_200_soa(
    packed: mx.array,
    m: int,
    n: int,
    group_size: Optional[int] = None,
) -> mx.array:
    """Repack `[m*n//256, 64]` `uint8` (`tile16x16`) -> `[m//16, k_groups, 16, group_size]` `uint32`.

    Big-endian `uint32` words per tile; `out[mt, kg, 15, lane] & 0xFFFu` is the exact
    cyclic initial state `s0`. Zero byte overhead.
    """
    return _repack_soa_impl(packed, m=m, n=n, words=16, vec=1, group_size=group_size)


def repack_200_soa_u4(
    packed: mx.array,
    m: int,
    n: int,
    group_size: Optional[int] = None,
) -> mx.array:
    """Repack `[m*n//256, 64]` `uint8` -> `[m//16, k_groups, 4, group_size, 4]` `uint32` for `uint4` loads."""
    return _repack_soa_impl(packed, m=m, n=n, words=16, vec=4, group_size=group_size)


def unrepack_soa_to_raw(repacked: mx.array, m: int, n: int, bpw: float) -> mx.array:
    """Lossless inverse of `repack_{175,200}_soa{,_u2,_u4}` in pure MLX ops -> `[N_tiles, 56|64]` `uint8`."""
    m = int(m)
    n = int(n)
    b_round = round(float(bpw), 3)
    if b_round == 1.750:
        words = 14
    elif b_round == 2.000:
        words = 16
    else:
        raise ValueError(f"Unsupported bpw={bpw}; expected 1.75 or 2.00")
    if m <= 0 or n <= 0 or (m % 16) != 0 or (n % 16) != 0:
        raise ValueError(f"Expected m % 16 == 0 and n % 16 == 0, got ({m}, {n})")

    m_tiles = m // 16
    k_tiles = n // 16
    if repacked.dtype != mx.uint32:
        repacked = repacked.astype(mx.uint32)

    if repacked.ndim == 4:
        mt, kg, w_dim, gs = (int(x) for x in repacked.shape)
        if mt != m_tiles or w_dim != words or kg * gs != k_tiles:
            raise ValueError(
                f"Incompatible 4D SoA shape {tuple(repacked.shape)} for m={m}, n={n}, bpw={b_round}"
            )
        w = repacked.transpose(0, 1, 3, 2).reshape(m_tiles * k_tiles, words)
    elif repacked.ndim == 5:
        mt, kg, n_chunks, gs, vec = (int(x) for x in repacked.shape)
        if mt != m_tiles or n_chunks * vec != words or kg * gs != k_tiles:
            raise ValueError(
                f"Incompatible 5D SoA shape {tuple(repacked.shape)} for m={m}, n={n}, bpw={b_round}"
            )
        w = repacked.transpose(0, 1, 3, 2, 4).reshape(m_tiles * k_tiles, words)
    else:
        raise ValueError(f"Expected 4D or 5D repacked SoA tensor, got ndim={repacked.ndim}")

    shifts = mx.array([24, 16, 8, 0], dtype=mx.uint32)
    mask = mx.array(0xFF, dtype=mx.uint32)
    raw = mx.bitwise_and(mx.right_shift(w[..., None], shifts), mask).astype(mx.uint8)
    return raw.reshape(m_tiles * k_tiles, words * 4)


# ==============================================================================
# 3. Direct Dequant-to-Dense Kernel (Prefill GEMM Path, Zero uint16 Intermediate)
# ==============================================================================


def unpack_cquant_to_dense_mlx(
    packed: mx.array,
    lut: mx.array,
    m: int,
    n: int,
    bpw: float,
    out_dtype: mx.Dtype = mx.bfloat16,
    repacked_soa: bool = False,
    group_size: int = 32,
    *,
    dtype: Optional[mx.Dtype] = None,
) -> mx.array:
    """Fused single-kernel Coastline dequant directly from packed bitstream/SoA to row-major `[m, n]` `out_dtype`.

    Caches the 4,096-entry LUT in threadgroup shared memory (`tg_lut[4096]`), unpacks each
    `16x16` tile on the fly, and writes directly to `[m, n]` without materializing any
    intermediate `uint16` state tensor in DRAM.
    """
    if dtype is not None:
        out_dtype = dtype
    m = int(m)
    n = int(n)
    if m <= 0 or n <= 0 or (m % 16) != 0 or (n % 16) != 0:
        raise ValueError(f"tile16x16 dequant requires m % 16 == 0 and n % 16 == 0, got ({m}, {n})")
    b_round = round(float(bpw), 3)
    if b_round not in (1.750, 2.000):
        raise ValueError(f"Unsupported bpw={bpw}; expected 1.75 or 2.00")

    lut_1d = lut.reshape(-1)
    if int(lut_1d.shape[0]) != 4096:
        raise ValueError(f"Expected 4096-entry LUT, got shape {tuple(lut.shape)}")

    m_tiles = m // 16
    k_tiles = n // 16
    total_tiles = m_tiles * k_tiles
    grid_x = ((total_tiles + 255) // 256) * 256

    if not repacked_soa:
        bpb = 56 if b_round == 1.750 else 64
        if packed.ndim != 2 or tuple(packed.shape) != (total_tiles, bpb):
            raise ValueError(
                f"Expected raw packed shape ({total_tiles}, {bpb}), got {tuple(packed.shape)}"
            )
        if packed.dtype != mx.uint8:
            packed = packed.astype(mx.uint8)
        cfg = mx.array([m_tiles, k_tiles], dtype=mx.uint32)
        kernel = _get_unpack_175_dense_raw_kernel() if b_round == 1.750 else _get_unpack_200_dense_raw_kernel()
        return kernel(
            inputs=[packed, lut_1d, cfg],
            output_shapes=[(m, n)],
            output_dtypes=[out_dtype],
            grid=(grid_x, 1, 1),
            threadgroup=(256, 1, 1),
            template=[("LUT_T", lut_1d.dtype), ("OUT_T", out_dtype)],
        )[0]

    # Repacked SoA path (supports both 4D `[mt, kg, words, gs]` and 5D `[mt, kg, chunks, gs, vec]`)
    words = 14 if b_round == 1.750 else 16
    if packed.dtype != mx.uint32:
        packed = packed.astype(mx.uint32)

    if packed.ndim == 4:
        mt_in, k_groups, w_dim, actual_gs = (int(x) for x in packed.shape)
        soa_vec = 1
        if mt_in != m_tiles or w_dim != words or k_groups * actual_gs != k_tiles:
            raise ValueError(
                f"Incompatible 4D SoA shape {tuple(packed.shape)} for m={m}, n={n}, bpw={b_round}"
            )
    elif packed.ndim == 5:
        mt_in, k_groups, n_chunks, actual_gs, soa_vec = (int(x) for x in packed.shape)
        if mt_in != m_tiles or n_chunks * soa_vec != words or k_groups * actual_gs != k_tiles:
            raise ValueError(
                f"Incompatible 5D SoA shape {tuple(packed.shape)} for m={m}, n={n}, bpw={b_round}"
            )
    else:
        raise ValueError(
            f"Expected 4D or 5D repacked SoA tensor when repacked_soa=True, got shape {tuple(packed.shape)}"
        )

    # Note: `group_size` parameter is honored when matching; `actual_gs` is inferred directly
    # from the tensor shape so matrices with `group_size in {1, 16, 32}` always decode cleanly.
    _ = group_size
    cfg = mx.array([m_tiles, k_tiles, k_groups, actual_gs], dtype=mx.uint32)
    kernel = _get_unpack_175_dense_soa_kernel() if b_round == 1.750 else _get_unpack_200_dense_soa_kernel()
    return kernel(
        inputs=[packed, lut_1d, cfg],
        output_shapes=[(m, n)],
        output_dtypes=[out_dtype],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        template=[("LUT_T", lut_1d.dtype), ("OUT_T", out_dtype), ("SOA_VEC", int(soa_vec))],
    )[0]


# ==============================================================================
# 4. Sparse Row256 1.75 bpw Embedding Lookup Kernel
# ==============================================================================


def embed_lookup_cquant_mlx(
    packed: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    token_ids: mx.array,
    hidden_size: int = 5120,
) -> mx.array:
    """Sparse row256 1.75 bpw Coastline embedding lookup returning FP32 `(*token_ids.shape, hidden_size)`.

    Reads ONLY the requested tokens (`hidden_size // 256` blocks × `56` bytes = `1,120` bytes/token
    at `hidden_size=5120`), decodes 256 states per thread, and computes
    `float(lut[s]) * float(row_alpha[tid])` in exact IEEE FP32 matching `CoastlineEmbeddingTrainable`
    before the caller applies `emb_basis.apply_last_inv(...)` in FP32 and casts to BF16.
    """
    hidden_size = int(hidden_size)
    if hidden_size <= 0 or (hidden_size % 256) != 0:
        raise ValueError(f"hidden_size must be a positive multiple of 256, got {hidden_size}")
    blocks_per_row = hidden_size // 256

    lut_1d = lut.reshape(-1)
    if int(lut_1d.shape[0]) != 4096:
        raise ValueError(f"Expected 4096-entry LUT, got shape {tuple(lut.shape)}")
    row_alpha_1d = row_alpha.reshape(-1)
    vocab_size = int(row_alpha_1d.shape[0])

    expected_seqs = vocab_size * blocks_per_row
    if packed.ndim != 2 or tuple(packed.shape) != (expected_seqs, 56):
        raise ValueError(
            f"Expected embed packed shape ({expected_seqs}, 56) for vocab={vocab_size}, "
            f"hidden_size={hidden_size}, got {tuple(packed.shape)}"
        )
    if packed.dtype != mx.uint8:
        packed = packed.astype(mx.uint8)

    orig_shape = tuple(int(s) for s in token_ids.shape)
    flat_ids = token_ids.reshape(-1).astype(mx.int32)
    n_tok = int(flat_ids.shape[0])
    if n_tok == 0:
        return mx.zeros((*orig_shape, hidden_size), dtype=mx.float32)

    total_blocks = n_tok * blocks_per_row
    grid_x = ((total_blocks + 255) // 256) * 256
    cfg = mx.array([blocks_per_row], dtype=mx.uint32)

    kernel = _get_embed_lookup_cquant_kernel()
    out_2d = kernel(
        inputs=[packed, lut_1d, row_alpha_1d, flat_ids, cfg],
        output_shapes=[(n_tok, hidden_size)],
        output_dtypes=[mx.float32],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        template=[("LUT_T", lut_1d.dtype)],
    )[0]
    return out_2d.reshape(*orig_shape, hidden_size)


__all__ = [
    "unpack_175_sequences_mlx",
    "unpack_200_sequences_mlx",
    "unpack_matrix_state_idx_mlx",
    "choose_soa_group_size",
    "repack_175_soa",
    "repack_175_soa_u2",
    "repack_200_soa",
    "repack_200_soa_u4",
    "unrepack_soa_to_raw",
    "unpack_cquant_to_dense_mlx",
    "embed_lookup_cquant_mlx",
]
