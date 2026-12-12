"""Zero-dependency orthogonal transform kernels for Coastline Inkling-2-Mini (MLX / Metal).

Implements exact zero-padding orthogonal basis transforms without importing PyTorch:
  - `orthogonal_mix_2304` (block-256 stratified): `(I_9 (x) B_256) diag(s) P_pi`
  - `orthogonal_mix_1152` (Kronecker 36x32):      `(U_36 (x) B_32) diag(s)`
  - `orthogonal_mix_2304_kron` (Kronecker 36x64): `(U_36 (x) B_64) diag(s)`
  - `orthogonal_mix_3072` (Kronecker 12x256):     `(U_12 (x) B_256) diag(s)`
  - `orthogonal_mix_1024` (block 1024):           `B_1024 diag(s)`

All transforms follow row-vector convention:
  - forward(x) = x @ R^T
  - inverse(y) = y @ R

All Metal kernels compute internally in FP32 with <= 16 KB threadgroup memory.
"""

from __future__ import annotations

import functools
from typing import Dict, Optional, Tuple

import mlx.core as mx
import numpy as np

# ---------------------------------------------------------------------------
# Deterministic MT19937 sign generator (zero PyTorch dependency)
# ---------------------------------------------------------------------------

_MT_N: int = 624
_MT_M: int = 397
_MT_MATRIX_A: int = 0x9908B0DF
_MT_UPPER_MASK: int = 0x80000000
_MT_LOWER_MASK: int = 0x7FFFFFFF


def _mt19937_bits(d: int, manual_seed: int) -> np.ndarray:
    """Bit-exact MT19937 low-bit stream matching CPU generator manual_seed."""
    n = int(d)
    if n == 0:
        return np.empty((0,), dtype=np.int8)
    mt = [0] * _MT_N
    mt[0] = int(manual_seed) & 0xFFFFFFFF
    for i in range(1, _MT_N):
        prev = mt[i - 1]
        mt[i] = (1812433253 * (prev ^ (prev >> 30)) + i) & 0xFFFFFFFF

    out = np.empty((n,), dtype=np.int8)
    pos = 0
    upper = _MT_UPPER_MASK
    lower = _MT_LOWER_MASK
    mat_a = _MT_MATRIX_A
    n_minus_m = _MT_N - _MT_M

    while pos < n:
        for k in range(n_minus_m):
            y = (mt[k] & upper) | (mt[k + 1] & lower)
            mt[k] = mt[k + _MT_M] ^ (y >> 1) ^ (mat_a if (y & 1) else 0)
        for k in range(n_minus_m, _MT_N - 1):
            y = (mt[k] & upper) | (mt[k + 1] & lower)
            mt[k] = mt[k - n_minus_m] ^ (y >> 1) ^ (mat_a if (y & 1) else 0)
        y = (mt[_MT_N - 1] & upper) | (mt[0] & lower)
        mt[_MT_N - 1] = mt[_MT_M - 1] ^ (y >> 1) ^ (mat_a if (y & 1) else 0)

        take = min(_MT_N, n - pos)
        block = np.array(mt[:take], dtype=np.uint32)
        block ^= block >> np.uint32(11)
        block ^= (block << np.uint32(7)) & np.uint32(0x9D2C5680)
        block ^= (block << np.uint32(15)) & np.uint32(0xEFC60000)
        block ^= block >> np.uint32(18)
        out[pos : pos + take] = (block & np.uint32(1)).astype(np.int8)
        pos += take
    return out


@functools.lru_cache(maxsize=512)
def sign_vector_np(d: int, seed: int) -> np.ndarray:
    """Return deterministic FP32 +-1 sign vector of length `d` for `seed`."""
    manual_seed = int(seed) * 2 + 31
    bits = _mt19937_bits(int(d), manual_seed)
    return np.ascontiguousarray(bits.astype(np.float32) * 2.0 - 1.0, dtype=np.float32)


def sign_vector_mx(d: int, seed: int) -> mx.array:
    return mx.array(sign_vector_np(d, seed))


def layer_basis_seeds(layer: int) -> Dict[str, int]:
    """Deterministic per-layer basis seeds for Inkling-2-Mini."""
    return {
        "moe_in": 1000 + layer,
        "moe_mid": 2000 + layer,
        "moe_out": 3000 + layer,
        "attn_in": 4000 + layer,
        "q_out": 5000 + layer,
        "g_out": 5100 + layer,
        "k_out": 5200 + layer,
        "v_out": 5300 + layer,
        "o_in": 5400 + layer,
        "o_out": 5500 + layer,
    }


HEAD_BASIS_SEED: int = 9001
EMBED_BASIS_SEED: int = 9002


# ---------------------------------------------------------------------------
# Exact Unitary Small Orthogonal Matrices U_12 (skew) and U_36 (symmetric)
# ---------------------------------------------------------------------------


def _legendre_char_matrix(q: int) -> np.ndarray:
    squares = {(x * x) % q for x in range(1, q)}
    chi = np.array([0.0] + [1.0 if x in squares else -1.0 for x in range(1, q)], dtype=np.float64)
    idx = np.arange(q, dtype=np.int64)
    return chi[(idx[:, None] - idx[None, :]) % q]


@functools.lru_cache(maxsize=16)
def unitary_small_matrix_np(p: int) -> np.ndarray:
    """Build exact FP32 unitary +-1/sqrt(p) matrix for p in {1, 12, 36}."""
    if p == 1:
        return np.ones((1, 1), dtype=np.float32)
    if p == 12:
        # Skew-symmetric construction (q = 11 == 3 mod 4): U_12^T != U_12
        q = 11
        qm = _legendre_char_matrix(q)
        s = np.zeros((12, 12), dtype=np.float64)
        s[0, 1:] = 1.0
        s[1:, 0] = -1.0
        s[1:, 1:] = qm
        h = np.eye(12, dtype=np.float64) + s
    elif p == 36:
        # Type-II symmetric construction (q = 17 == 1 mod 4): U_36^T == U_36
        q = 17
        qm = _legendre_char_matrix(q)
        m = q + 1
        s = np.zeros((m, m), dtype=np.float64)
        s[0, 1:] = 1.0
        s[1:, 0] = 1.0
        s[1:, 1:] = qm
        a_blk = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64)
        b_blk = np.array([[1.0, -1.0], [-1.0, -1.0]], dtype=np.float64)
        h = np.kron(s, a_blk) + np.kron(np.eye(m, dtype=np.float64), b_blk)
    else:
        raise ValueError(f"Unsupported small orthogonal order p={p}")
    u = (h * (float(p) ** -0.5)).astype(np.float32)
    return np.ascontiguousarray(u, dtype=np.float32)


@functools.lru_cache(maxsize=16)
def unitary_small_mx(p: int, transpose: bool = False) -> mx.array:
    u = unitary_small_matrix_np(p)
    if transpose:
        u = np.ascontiguousarray(u.T, dtype=np.float32)
    arr = mx.array(u)
    mx.eval(arr)
    return arr


# ---------------------------------------------------------------------------
# Shared Metal Butterfly Header (B_32, B_64, B_256, B_1024 — 0 B TG SRAM)
# ---------------------------------------------------------------------------

BASIS_METAL_HEADER = r"""
#define COASTLINE_BFLY_SIMD(N, MASK) {                                          \
    const float s = (lane & uint(MASK)) ? -1.0f : 1.0f;                         \
    MLX_MTL_PRAGMA_UNROLL                                                       \
    for (uint i = 0u; i < (N); ++i) {                                           \
        float other = metal::simd_shuffle_xor(v[i], ushort(MASK));              \
        v[i] = metal::fma(s, v[i], other);                                      \
    }                                                                           \
}

// Unitary length-32 butterfly across 1 SIMD-group (1 float/lane, scale 1/sqrt(32))
static inline float bfly_32_simd(float v0, uint lane) {
    float v = v0;
    float o;
    o = metal::simd_shuffle_xor(v, ushort(1));  v = (lane & 1u)  ? (o - v) : (v + o);
    o = metal::simd_shuffle_xor(v, ushort(2));  v = (lane & 2u)  ? (o - v) : (v + o);
    o = metal::simd_shuffle_xor(v, ushort(4));  v = (lane & 4u)  ? (o - v) : (v + o);
    o = metal::simd_shuffle_xor(v, ushort(8));  v = (lane & 8u)  ? (o - v) : (v + o);
    o = metal::simd_shuffle_xor(v, ushort(16)); v = (lane & 16u) ? (o - v) : (v + o);
    return v * 0.17677669529663688f;
}

// Unitary length-64 butterfly across 1 SIMD-group (2 floats/lane, scale 1/8 = 0.125f)
static inline void bfly_64_simd(thread float* v, uint lane) {
    float a = v[0], c = v[1];
    v[0] = a + c;
    v[1] = a - c;
    COASTLINE_BFLY_SIMD(2u, 1u);
    COASTLINE_BFLY_SIMD(2u, 2u);
    COASTLINE_BFLY_SIMD(2u, 4u);
    COASTLINE_BFLY_SIMD(2u, 8u);
    COASTLINE_BFLY_SIMD(2u, 16u);
    v[0] *= 0.125f;
    v[1] *= 0.125f;
}

// Unitary length-256 butterfly across 1 SIMD-group (8 floats/lane, scale 1/16 = 0.0625f).
// Valid for both striped (col = i*32 + lane) and blocked (col = lane*8 + i) lane maps.
static inline void bfly_256_simd(thread float* v, uint lane) {
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 8u; b += 2u) {
        float a = v[b], c = v[b + 1u];
        v[b] = a + c; v[b + 1u] = a - c;
    }
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 8u; b += 4u) {
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 2u; ++j) {
            float a = v[b + j], c = v[b + j + 2u];
            v[b + j] = a + c; v[b + j + 2u] = a - c;
        }
    }
    MLX_MTL_PRAGMA_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
        float a = v[j], c = v[j + 4u];
        v[j] = a + c; v[j + 4u] = a - c;
    }
    COASTLINE_BFLY_SIMD(8u, 1u);
    COASTLINE_BFLY_SIMD(8u, 2u);
    COASTLINE_BFLY_SIMD(8u, 4u);
    COASTLINE_BFLY_SIMD(8u, 8u);
    COASTLINE_BFLY_SIMD(8u, 16u);
    MLX_MTL_PRAGMA_UNROLL
    for (uint i = 0u; i < 8u; ++i) v[i] *= 0.0625f;
}

// Unitary length-1024 butterfly across 1 SIMD-group (32 floats/lane, scale 1/32 = 0.03125f).
static inline void bfly_1024_simd(thread float* v, uint lane) {
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 32u; b += 2u) {
        float a = v[b], c = v[b + 1u];
        v[b] = a + c; v[b + 1u] = a - c;
    }
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 32u; b += 4u) {
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 2u; ++j) {
            float a = v[b + j], c = v[b + j + 2u];
            v[b + j] = a + c; v[b + j + 2u] = a - c;
        }
    }
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 32u; b += 8u) {
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            float a = v[b + j], c = v[b + j + 4u];
            v[b + j] = a + c; v[b + j + 4u] = a - c;
        }
    }
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 32u; b += 16u) {
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 8u; ++j) {
            float a = v[b + j], c = v[b + j + 8u];
            v[b + j] = a + c; v[b + j + 8u] = a - c;
        }
    }
    MLX_MTL_PRAGMA_UNROLL
    for (uint j = 0u; j < 16u; ++j) {
        float a = v[j], c = v[j + 16u];
        v[j] = a + c; v[j + 16u] = a - c;
    }
    COASTLINE_BFLY_SIMD(32u, 1u);
    COASTLINE_BFLY_SIMD(32u, 2u);
    COASTLINE_BFLY_SIMD(32u, 4u);
    COASTLINE_BFLY_SIMD(32u, 8u);
    COASTLINE_BFLY_SIMD(32u, 16u);
    MLX_MTL_PRAGMA_UNROLL
    for (uint i = 0u; i < 32u; ++i) v[i] *= 0.03125f;
}

#undef COASTLINE_BFLY_SIMD
"""


# ---------------------------------------------------------------------------
# Standalone Fast Orthogonal Basis Metal Kernels
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_block256_mix_kernel(inverse: bool, with_perm: bool):
    """9-SG (288 threads/TG), 9 KB TG SRAM (or 0 B if no perm) block-256 orthogonal mix for d=2304."""
    if not inverse:
        if with_perm:
            src = r"""
                const uint b = threadgroup_position_in_grid.y;
                const uint sg = simdgroup_index_in_threadgroup; // 0..8
                const uint lane = thread_index_in_simdgroup;    // 0..31
                const ulong row_base = ulong(b) * 2304ul;
                const uint blk_off = sg * 256u;

                float v[8];
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {
                    uint pos = blk_off + i * 32u + lane;
                    uint src_idx = uint(perm[pos]);
                    v[i] = float(x[row_base + ulong(src_idx)]) * signs[pos];
                }
                bfly_256_simd(v, lane);
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {
                    uint pos = blk_off + i * 32u + lane;
                    out[row_base + ulong(pos)] = static_cast<T_OUT>(v[i]);
                }
            """
            inp = ["x", "perm", "signs"]
        else:
            src = r"""
                const uint b = threadgroup_position_in_grid.y;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint lane = thread_index_in_simdgroup;
                const ulong row_base = ulong(b) * 2304ul;
                const uint blk_off = sg * 256u;

                float v[8];
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {
                    uint pos = blk_off + i * 32u + lane;
                    v[i] = float(x[row_base + ulong(pos)]) * signs[pos];
                }
                bfly_256_simd(v, lane);
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {
                    uint pos = blk_off + i * 32u + lane;
                    out[row_base + ulong(pos)] = static_cast<T_OUT>(v[i]);
                }
            """
            inp = ["x", "signs"]
    else:
        if with_perm:
            src = r"""
                const uint b = threadgroup_position_in_grid.y;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint lane = thread_index_in_simdgroup;
                const ulong row_base = ulong(b) * 2304ul;
                const uint blk_off = sg * 256u;

                float v[8];
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {
                    uint pos = blk_off + i * 32u + lane;
                    v[i] = float(x[row_base + ulong(pos)]);
                }
                bfly_256_simd(v, lane);
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {
                    uint pos = blk_off + i * 32u + lane;
                    uint dst_idx = uint(perm[pos]);
                    out[row_base + ulong(dst_idx)] = static_cast<T_OUT>(v[i] * signs[pos]);
                }
            """
            inp = ["x", "perm", "signs"]
        else:
            src = r"""
                const uint b = threadgroup_position_in_grid.y;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint lane = thread_index_in_simdgroup;
                const ulong row_base = ulong(b) * 2304ul;
                const uint blk_off = sg * 256u;

                float v[8];
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {
                    uint pos = blk_off + i * 32u + lane;
                    v[i] = float(x[row_base + ulong(pos)]);
                }
                bfly_256_simd(v, lane);
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {
                    uint pos = blk_off + i * 32u + lane;
                    out[row_base + ulong(pos)] = static_cast<T_OUT>(v[i] * signs[pos]);
                }
            """
            inp = ["x", "signs"]

    return mx.fast.metal_kernel(
        name=f"coastline_mix2304_inv{int(inverse)}_p{int(with_perm)}",
        input_names=inp,
        output_names=["out"],
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def orthogonal_mix_2304(
    x: mx.array,
    signs: mx.array,
    perm: Optional[mx.array] = None,
    *,
    inverse: bool = False,
    out_dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Apply (I_9 (x) B_256) diag(s) P_pi (or its exact inverse) along the last dim (2304)."""
    orig = x.shape
    b = x.size // 2304
    x2 = x.reshape(b, 2304)
    k = _get_block256_mix_kernel(inverse, perm is not None)
    inp = [x2, perm, signs] if perm is not None else [x2, signs]
    y = k(
        inputs=inp,
        template=[("T_OUT", out_dtype)],
        grid=(288, b, 1),
        threadgroup=(288, 1, 1),
        output_shapes=[(b, 2304)],
        output_dtypes=[out_dtype],
    )[0]
    return y.reshape(orig)


@functools.lru_cache(maxsize=None)
def _get_kron_36x32_kernel(inverse: bool):
    """Single-TG (192 threads = 6 SGs, 4.5 KB TG SRAM) Kronecker U_36 (x) B_32 for d=1152."""
    if not inverse:
        src = r"""
            const uint b = threadgroup_position_in_grid.y;
            const uint sg = simdgroup_index_in_threadgroup; // 0..5
            const uint lane = thread_index_in_simdgroup;    // 0..31
            const ulong row_base = ulong(b) * 1152ul;

            threadgroup float tg[1152];
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = sg; r < 36u; r += 6u) {
                uint pos = r * 32u + lane;
                float v = float(x[row_base + ulong(pos)]) * signs[pos];
                tg[pos] = bfly_32_simd(v, lane);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            MLX_MTL_PRAGMA_UNROLL
            for (uint r = sg; r < 36u; r += 6u) {
                const device float* u_row = U_mat + r * 36u;
                float acc = 0.0f;
                for (uint j = 0u; j < 36u; ++j) {
                    acc = metal::fma(u_row[j], tg[j * 32u + lane], acc);
                }
                out[row_base + ulong(r * 32u + lane)] = static_cast<T_OUT>(acc);
            }
        """
    else:
        src = r"""
            const uint b = threadgroup_position_in_grid.y;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const ulong row_base = ulong(b) * 1152ul;

            threadgroup float tg[1152];
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = sg; r < 36u; r += 6u) {
                uint pos = r * 32u + lane;
                tg[pos] = float(x[row_base + ulong(pos)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            MLX_MTL_PRAGMA_UNROLL
            for (uint r = sg; r < 36u; r += 6u) {
                const device float* u_row = U_mat + r * 36u;
                float acc = 0.0f;
                for (uint j = 0u; j < 36u; ++j) {
                    acc = metal::fma(u_row[j], tg[j * 32u + lane], acc);
                }
                float y = bfly_32_simd(acc, lane);
                uint pos = r * 32u + lane;
                out[row_base + ulong(pos)] = static_cast<T_OUT>(y * signs[pos]);
            }
        """
    return mx.fast.metal_kernel(
        name=f"coastline_mix1152_inv{int(inverse)}",
        input_names=["x", "signs", "U_mat"],
        output_names=["out"],
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def orthogonal_mix_1152(
    x: mx.array,
    signs: mx.array,
    *,
    inverse: bool = False,
    out_dtype: mx.Dtype = mx.float32,
) -> mx.array:
    orig = x.shape
    b = x.size // 1152
    k = _get_kron_36x32_kernel(inverse)
    u = unitary_small_mx(36, transpose=inverse)
    y = k(
        inputs=[x.reshape(b, 1152), signs, u],
        template=[("T_OUT", out_dtype)],
        grid=(192, b, 1),
        threadgroup=(192, 1, 1),
        output_shapes=[(b, 1152)],
        output_dtypes=[out_dtype],
    )[0]
    return y.reshape(orig)


@functools.lru_cache(maxsize=None)
def _get_kron_36x64_kernel(inverse: bool):
    """Single-TG (192 threads = 6 SGs, 9 KB TG SRAM) Kronecker U_36 (x) B_64 for d=2304."""
    if not inverse:
        src = r"""
            const uint b = threadgroup_position_in_grid.y;
            const uint sg = simdgroup_index_in_threadgroup; // 0..5
            const uint lane = thread_index_in_simdgroup;    // 0..31
            const ulong row_base = ulong(b) * 2304ul;

            threadgroup float tg[2304];
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = sg; r < 36u; r += 6u) {
                uint p0 = r * 64u + lane;
                uint p1 = p0 + 32u;
                float v[2];
                v[0] = float(x[row_base + ulong(p0)]) * signs[p0];
                v[1] = float(x[row_base + ulong(p1)]) * signs[p1];
                bfly_64_simd(v, lane);
                tg[p0] = v[0];
                tg[p1] = v[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            MLX_MTL_PRAGMA_UNROLL
            for (uint r = sg; r < 36u; r += 6u) {
                const device float* u_row = U_mat + r * 36u;
                float a0 = 0.0f, a1 = 0.0f;
                for (uint j = 0u; j < 36u; ++j) {
                    float u = u_row[j];
                    a0 = metal::fma(u, tg[j * 64u + lane], a0);
                    a1 = metal::fma(u, tg[j * 64u + lane + 32u], a1);
                }
                uint p0 = r * 64u + lane;
                out[row_base + ulong(p0)]       = static_cast<T_OUT>(a0);
                out[row_base + ulong(p0 + 32u)] = static_cast<T_OUT>(a1);
            }
        """
    else:
        src = r"""
            const uint b = threadgroup_position_in_grid.y;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const ulong row_base = ulong(b) * 2304ul;

            threadgroup float tg[2304];
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = sg; r < 36u; r += 6u) {
                uint p0 = r * 64u + lane;
                tg[p0]       = float(x[row_base + ulong(p0)]);
                tg[p0 + 32u] = float(x[row_base + ulong(p0 + 32u)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            MLX_MTL_PRAGMA_UNROLL
            for (uint r = sg; r < 36u; r += 6u) {
                const device float* u_row = U_mat + r * 36u;
                float v[2] = {0.0f, 0.0f};
                for (uint j = 0u; j < 36u; ++j) {
                    float u = u_row[j];
                    v[0] = metal::fma(u, tg[j * 64u + lane], v[0]);
                    v[1] = metal::fma(u, tg[j * 64u + lane + 32u], v[1]);
                }
                bfly_64_simd(v, lane);
                uint p0 = r * 64u + lane;
                out[row_base + ulong(p0)]       = static_cast<T_OUT>(v[0] * signs[p0]);
                out[row_base + ulong(p0 + 32u)] = static_cast<T_OUT>(v[1] * signs[p0 + 32u]);
            }
        """
    return mx.fast.metal_kernel(
        name=f"coastline_mix2304kron_inv{int(inverse)}",
        input_names=["x", "signs", "U_mat"],
        output_names=["out"],
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def orthogonal_mix_2304_kron(
    x: mx.array,
    signs: mx.array,
    *,
    inverse: bool = False,
    out_dtype: mx.Dtype = mx.float32,
) -> mx.array:
    orig = x.shape
    b = x.size // 2304
    k = _get_kron_36x64_kernel(inverse)
    u = unitary_small_mx(36, transpose=inverse)
    y = k(
        inputs=[x.reshape(b, 2304), signs, u],
        template=[("T_OUT", out_dtype)],
        grid=(192, b, 1),
        threadgroup=(192, 1, 1),
        output_shapes=[(b, 2304)],
        output_dtypes=[out_dtype],
    )[0]
    return y.reshape(orig)


@functools.lru_cache(maxsize=None)
def _get_kron_12x256_kernel(inverse: bool):
    """Single-TG (384 threads = 12 SGs, 12 KB TG SRAM) Kronecker U_12 (x) B_256 for d=3072."""
    if not inverse:
        src = r"""
            const uint b = threadgroup_position_in_grid.y;
            const uint pi = simdgroup_index_in_threadgroup; // 0..11
            const uint lane = thread_index_in_simdgroup;    // 0..31
            const ulong row_base = ulong(b) * 3072ul + ulong(pi) * 256ul;
            const uint sign_base = pi * 256u;

            float v[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint col = i * 32u + lane;
                v[i] = float(x[row_base + ulong(col)]) * signs[sign_base + col];
            }
            bfly_256_simd(v, lane);

            threadgroup float tg[3072];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                tg[sign_base + i * 32u + lane] = v[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const device float* u_row = U_mat + pi * 12u;
            for (uint j = 0u; j < 12u; ++j) {
                float u = u_row[j];
                const threadgroup float* tg_row = tg + j * 256u + lane;
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {
                    acc[i] = metal::fma(u, tg_row[i * 32u], acc[i]);
                }
            }
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                out[row_base + ulong(i * 32u + lane)] = static_cast<T_OUT>(acc[i]);
            }
        """
    else:
        src = r"""
            const uint b = threadgroup_position_in_grid.y;
            const uint pi = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const ulong row_base = ulong(b) * 3072ul + ulong(pi) * 256ul;
            const uint sign_base = pi * 256u;

            threadgroup float tg[3072];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint col = i * 32u + lane;
                tg[sign_base + col] = float(x[row_base + ulong(col)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const device float* u_row = U_mat + pi * 12u;
            for (uint j = 0u; j < 12u; ++j) {
                float u = u_row[j];
                const threadgroup float* tg_row = tg + j * 256u + lane;
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {
                    v[i] = metal::fma(u, tg_row[i * 32u], v[i]);
                }
            }
            bfly_256_simd(v, lane);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint col = i * 32u + lane;
                out[row_base + ulong(col)] = static_cast<T_OUT>(v[i] * signs[sign_base + col]);
            }
        """
    return mx.fast.metal_kernel(
        name=f"coastline_mix3072_inv{int(inverse)}",
        input_names=["x", "signs", "U_mat"],
        output_names=["out"],
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def orthogonal_mix_3072(
    x: mx.array,
    signs: mx.array,
    *,
    inverse: bool = False,
    out_dtype: mx.Dtype = mx.float32,
) -> mx.array:
    orig = x.shape
    b = x.size // 3072
    k = _get_kron_12x256_kernel(inverse)
    u = unitary_small_mx(12, transpose=inverse)
    y = k(
        inputs=[x.reshape(b, 3072), signs, u],
        template=[("T_OUT", out_dtype)],
        grid=(384, b, 1),
        threadgroup=(384, 1, 1),
        output_shapes=[(b, 3072)],
        output_dtypes=[out_dtype],
    )[0]
    return y.reshape(orig)


@functools.lru_cache(maxsize=None)
def _get_mix_1024_kernel(inverse: bool):
    """Single-SIMD-group (32 threads, 0 B TG SRAM) B_1024 for d=1024."""
    if not inverse:
        src = r"""
            const uint b = threadgroup_position_in_grid.y;
            const uint lane = thread_index_in_simdgroup;
            const ulong row_base = ulong(b) * 1024ul;
            float v[32];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 32u; ++i) {
                uint col = i * 32u + lane;
                v[i] = float(x[row_base + ulong(col)]) * signs[col];
            }
            bfly_1024_simd(v, lane);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 32u; ++i) {
                out[row_base + ulong(i * 32u + lane)] = static_cast<T_OUT>(v[i]);
            }
        """
    else:
        src = r"""
            const uint b = threadgroup_position_in_grid.y;
            const uint lane = thread_index_in_simdgroup;
            const ulong row_base = ulong(b) * 1024ul;
            float v[32];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 32u; ++i) {
                uint col = i * 32u + lane;
                v[i] = float(x[row_base + ulong(col)]);
            }
            bfly_1024_simd(v, lane);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 32u; ++i) {
                uint col = i * 32u + lane;
                out[row_base + ulong(col)] = static_cast<T_OUT>(v[i] * signs[col]);
            }
        """
    return mx.fast.metal_kernel(
        name=f"coastline_mix1024_inv{int(inverse)}",
        input_names=["x", "signs"],
        output_names=["out"],
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def orthogonal_mix_1024(
    x: mx.array,
    signs: mx.array,
    *,
    inverse: bool = False,
    out_dtype: mx.Dtype = mx.float32,
) -> mx.array:
    orig = x.shape
    b = x.size // 1024
    k = _get_mix_1024_kernel(inverse)
    y = k(
        inputs=[x.reshape(b, 1024), signs],
        template=[("T_OUT", out_dtype)],
        grid=(32, b, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b, 1024)],
        output_dtypes=[out_dtype],
    )[0]
    return y.reshape(orig)


__all__ = [
    "BASIS_METAL_HEADER",
    "EMBED_BASIS_SEED",
    "HEAD_BASIS_SEED",
    "layer_basis_seeds",
    "orthogonal_mix_1024",
    "orthogonal_mix_1152",
    "orthogonal_mix_2304",
    "orthogonal_mix_2304_kron",
    "orthogonal_mix_3072",
    "sign_vector_mx",
    "sign_vector_np",
    "unitary_small_matrix_np",
    "unitary_small_mx",
]
