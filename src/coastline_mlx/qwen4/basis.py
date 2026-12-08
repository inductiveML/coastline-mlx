"""Pure Power-of-2 Metal fast orthogonal & SignVector Basis Kernels for Qwen4-35B-A3B.

Every quantized dimension in Qwen4-35B-A3B is an exact power of 2:
    128, 256, 512, 1024, 2048, 4096, 8192
Zero Factor outer matmuls!
  - d in {128, 256, 512, 1024}: 1 SIMD-group (32 lanes), 100% in registers (0 B TG SRAM, 0 barriers)
  - d = 2048: 8 SIMD-groups x 256 (8 KB TG SRAM, 1 barrier)
  - d = 4096: 16 SIMD-groups x 256 (16 KB TG SRAM, 1 barrier)
  - d = 8192: 16 SIMD-groups x 512 (32 KB TG SRAM, 1 barrier)

Matches `coastline.ortho.KroneckerBasis1D` to < 1e-5 FP32:
  - Forward apply_last(x)     = FWHT(x * signs)
  - Inverse apply_last_inv(x) = FWHT(x) * signs
"""

from __future__ import annotations

import functools
import math
from typing import Dict, Tuple

import mlx.core as mx

from coastline_mlx.kernels.transforms import sample_sign_vector_np

_FWHT_POW2_HEADER = r"""
#define Q4_FWHT_SIMD_STEP(N, MASK) {                                         \
    const float s = (lane & uint(MASK)) ? -1.0f : 1.0f;                      \
    MLX_MTL_PRAGMA_UNROLL                                                    \
    for (uint i = 0u; i < (N); ++i) {                                        \
        float other = metal::simd_shuffle_xor(v[i], ushort(MASK));           \
        v[i] = metal::fma(s, v[i], other);                                   \
    }                                                                        \
}

// Unscaled Sylvester FWHT for M = 128 (32 lanes x 4 floats/lane)
static inline void fwht_128_unscaled(thread float* v, uint lane) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3;
    v[2] = a0 - a2; v[3] = a1 - a3;
    Q4_FWHT_SIMD_STEP(4u, 1u);
    Q4_FWHT_SIMD_STEP(4u, 2u);
    Q4_FWHT_SIMD_STEP(4u, 4u);
    Q4_FWHT_SIMD_STEP(4u, 8u);
    Q4_FWHT_SIMD_STEP(4u, 16u);
}

// Unscaled Sylvester FWHT for M = 256 (32 lanes x 8 floats/lane)
static inline void fwht_256_unscaled(thread float* v, uint lane) {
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
    Q4_FWHT_SIMD_STEP(8u, 1u);
    Q4_FWHT_SIMD_STEP(8u, 2u);
    Q4_FWHT_SIMD_STEP(8u, 4u);
    Q4_FWHT_SIMD_STEP(8u, 8u);
    Q4_FWHT_SIMD_STEP(8u, 16u);
}

// Unscaled Sylvester FWHT for M = 512 (32 lanes x 16 floats/lane)
static inline void fwht_512_unscaled(thread float* v, uint lane) {
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 16u; b += 2u) {
        float a = v[b], c = v[b + 1u];
        v[b] = a + c; v[b + 1u] = a - c;
    }
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 16u; b += 4u) {
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 2u; ++j) {
            float a = v[b + j], c = v[b + j + 2u];
            v[b + j] = a + c; v[b + j + 2u] = a - c;
        }
    }
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 16u; b += 8u) {
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            float a = v[b + j], c = v[b + j + 4u];
            v[b + j] = a + c; v[b + j + 4u] = a - c;
        }
    }
    MLX_MTL_PRAGMA_UNROLL
    for (uint j = 0u; j < 8u; ++j) {
        float a = v[j], c = v[j + 8u];
        v[j] = a + c; v[j + 8u] = a - c;
    }
    Q4_FWHT_SIMD_STEP(16u, 1u);
    Q4_FWHT_SIMD_STEP(16u, 2u);
    Q4_FWHT_SIMD_STEP(16u, 4u);
    Q4_FWHT_SIMD_STEP(16u, 8u);
    Q4_FWHT_SIMD_STEP(16u, 16u);
}

// Unscaled Sylvester FWHT for M = 1024 (32 lanes x 32 floats/lane)
static inline void fwht_1024_unscaled(thread float* v, uint lane) {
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
    Q4_FWHT_SIMD_STEP(32u, 1u);
    Q4_FWHT_SIMD_STEP(32u, 2u);
    Q4_FWHT_SIMD_STEP(32u, 4u);
    Q4_FWHT_SIMD_STEP(32u, 8u);
    Q4_FWHT_SIMD_STEP(32u, 16u);
}

static inline void fwht_8_in_reg(thread float* u) {
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 8u; b += 2u) {
        float a = u[b], c = u[b + 1u];
        u[b] = a + c; u[b + 1u] = a - c;
    }
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 8u; b += 4u) {
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 2u; ++j) {
            float a = u[b + j], c = u[b + j + 2u];
            u[b + j] = a + c; u[b + j + 2u] = a - c;
        }
    }
    MLX_MTL_PRAGMA_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
        float a = u[j], c = u[j + 4u];
        u[j] = a + c; u[j + 4u] = a - c;
    }
}

static inline void fwht_16_in_reg(thread float* u) {
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 16u; b += 2u) {
        float a = u[b], c = u[b + 1u];
        u[b] = a + c; u[b + 1u] = a - c;
    }
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 16u; b += 4u) {
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 2u; ++j) {
            float a = u[b + j], c = u[b + j + 2u];
            u[b + j] = a + c; u[b + j + 2u] = a - c;
        }
    }
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 16u; b += 8u) {
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            float a = u[b + j], c = u[b + j + 4u];
            u[b + j] = a + c; u[b + j + 4u] = a - c;
        }
    }
    MLX_MTL_PRAGMA_UNROLL
    for (uint j = 0u; j < 8u; ++j) {
        float a = u[j], c = u[j + 8u];
        u[j] = a + c; u[j + 8u] = a - c;
    }
}
"""


@functools.lru_cache(maxsize=None)
def _get_ortho_basis_small_kernel(d: int, inverse: bool):
    """Register-only 1-SIMD-group Basis for d in {128, 256, 512, 1024}."""
    assert d in (128, 256, 512, 1024)
    n_per_lane = d // 32
    scale = 1.0 / math.sqrt(float(d))
    fwht_fn = f"fwht_{d}_unscaled"
    if not inverse:
        load_expr = "float(x[base + col]) * signs[col]"
        store_expr = f"static_cast<T>(v[i] * {scale:.9g}f)"
    else:
        load_expr = "float(x[base + col])"
        store_expr = f"static_cast<T>(v[i] * {scale:.9g}f * signs[col])"

    source = f"""
        uint lane = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.x;
        ulong base = ulong(row) * {d}ul;
        float v[{n_per_lane}];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < {n_per_lane}u; ++i) {{
            uint col = i * 32u + lane;
            v[i] = {load_expr};
        }}
        {fwht_fn}(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < {n_per_lane}u; ++i) {{
            uint col = i * 32u + lane;
            out[base + col] = {store_expr};
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_basis_{'inv' if inverse else 'fwd'}_{d}",
        input_names=["x", "signs"],
        output_names=["out"],
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_ortho_basis_2stage_kernel(d: int, inverse: bool):
    """2-stage TG-SRAM Basis for d in {2048, 4096, 8192}.

    d = n_sg * sub_d:
      - 2048 =  8 * 256 ( 8 KB TG SRAM)
      - 4096 = 16 * 256 (16 KB TG SRAM)
      - 8192 = 16 * 512 (32 KB TG SRAM)
    Uses Kronecker factorization H_{n_sg * sub_d} = H_{n_sg} (x) H_{sub_d}.
    Stage 1: each SIMD-group runs FWHT_{sub_d} on its contiguous block [sg*sub_d .. (sg+1)*sub_d)
             and writes into TG SRAM `smem[sg][col]`.
    Stage 2: each thread handles `n_per_lane` columns across all `n_sg` blocks:
             reads `smem[0..n_sg-1][col]`, runs `fwht_{n_sg}_in_reg`, scales by `1/sqrt(d)`, writes out!
    """
    if d == 2048:
        n_sg, sub_d, outer_fn = 8, 256, "fwht_8_in_reg"
    elif d == 4096:
        n_sg, sub_d, outer_fn = 16, 256, "fwht_16_in_reg"
    elif d == 8192:
        n_sg, sub_d, outer_fn = 16, 512, "fwht_16_in_reg"
    else:
        raise ValueError(f"Unsupported 2-stage Basis dim: {d}")

    n_per_lane = sub_d // 32
    scale = 1.0 / math.sqrt(float(d))
    inner_fn = f"fwht_{sub_d}_unscaled"
    # Stage 2: total threads = n_sg * 32. Total columns in sub_d = sub_d.
    # For 2048: 256 threads, sub_d=256 -> 1 col/thread!
    # For 4096: 512 threads, sub_d=256 -> 256 active threads (tid < 256), 1 col/thread!
    # For 8192: 512 threads, sub_d=512 -> 1 col/thread!
    total_threads = n_sg * 32
    assert sub_d <= total_threads

    if not inverse:
        load_expr = "float(x[base + col]) * signs[col]"
        store_expr = f"static_cast<T>(u[b] * {scale:.9g}f)"
    else:
        load_expr = "float(x[base + col])"
        store_expr = f"static_cast<T>(u[b] * {scale:.9g}f * signs[col])"

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint row = threadgroup_position_in_grid.x;
        ulong base = ulong(row) * {d}ul;

        threadgroup float smem[{n_sg}][{sub_d}];

        float v[{n_per_lane}];
        uint block_off = sg * {sub_d}u;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < {n_per_lane}u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            v[i] = {load_expr};
        }}
        {inner_fn}(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < {n_per_lane}u; ++i) {{
            uint c = i * 32u + lane;
            smem[sg][c] = v[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < {sub_d}u) {{
            float u[{n_sg}];
            MLX_MTL_PRAGMA_UNROLL
            for (uint b = 0u; b < {n_sg}u; ++b) {{
                u[b] = smem[b][tid];
            }}
            {outer_fn}(u);
            MLX_MTL_PRAGMA_UNROLL
            for (uint b = 0u; b < {n_sg}u; ++b) {{
                uint col = b * {sub_d}u + tid;
                out[base + col] = {store_expr};
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_basis_{'inv' if inverse else 'fwd'}_{d}",
        input_names=["x", "signs"],
        output_names=["out"],
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


def basis_forward_pow2(x: mx.array, signs: mx.array, out_dtype: mx.Dtype | None = None) -> mx.array:
    """Apply unitary power-of-2 forward Basis: `FWHT(x * signs)` along the last axis."""
    orig_shape = x.shape
    d = int(orig_shape[-1])
    rows = x.size // d
    dt = out_dtype if out_dtype is not None else x.dtype
    x2 = x.reshape(rows, d)
    if d in (128, 256, 512, 1024):
        k = _get_ortho_basis_small_kernel(d, inverse=False)
        tg_x = 32
    elif d == 2048:
        k = _get_ortho_basis_2stage_kernel(d, inverse=False)
        tg_x = 256
    elif d in (4096, 8192):
        k = _get_ortho_basis_2stage_kernel(d, inverse=False)
        tg_x = 512
    else:
        raise ValueError(f"Unsupported power-of-2 Basis dim: {d}")
    out = k(
        inputs=[x2, signs],
        template=[("T", dt)],
        grid=(rows * tg_x, 1, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(rows, d)],
        output_dtypes=[dt],
    )[0]
    return out.reshape(orig_shape)


def basis_inverse_pow2(x: mx.array, signs: mx.array, out_dtype: mx.Dtype | None = None) -> mx.array:
    """Apply unitary power-of-2 inverse Basis: `FWHT(x) * signs` along the last axis."""
    orig_shape = x.shape
    d = int(orig_shape[-1])
    rows = x.size // d
    dt = out_dtype if out_dtype is not None else x.dtype
    x2 = x.reshape(rows, d)
    if d in (128, 256, 512, 1024):
        k = _get_ortho_basis_small_kernel(d, inverse=True)
        tg_x = 32
    elif d == 2048:
        k = _get_ortho_basis_2stage_kernel(d, inverse=True)
        tg_x = 256
    elif d in (4096, 8192):
        k = _get_ortho_basis_2stage_kernel(d, inverse=True)
        tg_x = 512
    else:
        raise ValueError(f"Unsupported power-of-2 Basis dim: {d}")
    out = k(
        inputs=[x2, signs],
        template=[("T", dt)],
        grid=(rows * tg_x, 1, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(rows, d)],
        output_dtypes=[dt],
    )[0]
    return out.reshape(orig_shape)


class PowerOf2BasisMLX:
    """Cached power-of-2 Basis object with deterministic PyTorch-exact SignVector signs."""

    def __init__(self, d: int, seed: int) -> None:
        assert d > 0 and (d & (d - 1)) == 0, f"Expected power-of-2 dim, got {d}"
        self.d = int(d)
        self.seed = int(seed)
        self.signs = mx.array(sample_sign_vector_np(self.d, self.seed), dtype=mx.float32)

    def apply_last(self, x: mx.array, out_dtype: mx.Dtype | None = None) -> mx.array:
        return basis_forward_pow2(x, self.signs, out_dtype=out_dtype)

    def apply_last_inv(self, x: mx.array, out_dtype: mx.Dtype | None = None) -> mx.array:
        return basis_inverse_pow2(x, self.signs, out_dtype=out_dtype)


_Basis_CACHE: Dict[Tuple[int, int], PowerOf2BasisMLX] = {}


def get_qwen4_basis(d: int, seed: int) -> PowerOf2BasisMLX:
    key = (int(d), int(seed))
    obj = _Basis_CACHE.get(key)
    if obj is None:
        obj = PowerOf2BasisMLX(d, seed)
        _Basis_CACHE[key] = obj
    return obj


# ==============================================================================
# Fused Register-Only MoE Transition: inv_Basis_512(gate/up) -> SwiGLU -> fwd_Basis_512
# ==============================================================================

@functools.lru_cache(maxsize=None)
def _get_fused_moe_rht512_swiglu_rht512_kernel():
    """1 SIMD-group per row (32 lanes x 16 floats/lane, 0 B TG SRAM, 0 barriers!)."""
    scale = 1.0 / math.sqrt(512.0)
    source = f"""
        uint lane = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.x;
        ulong base = ulong(row) * 512ul;

        float g[16];
        float u[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint col = i * 32u + lane;
            g[i] = float(gate_rot[base + col]);
            u[i] = float(up_rot[base + col]);
        }}
        fwht_512_unscaled(g, lane);
        fwht_512_unscaled(u, lane);

        constexpr float inv_s = {scale:.9g}f;
        float mid[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint col = i * 32u + lane;
            float sL = signs_gu_left[col];
            float sR = signs_dn_right[col];
            float ga = g[i] * inv_s * sL;
            float ua = u[i] * inv_s * sL;
            float silu_g = ga / (1.0f + metal::exp(-ga));
            mid[i] = (silu_g * ua) * sR;
        }}
        fwht_512_unscaled(mid, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint col = i * 32u + lane;
            out[base + col] = static_cast<T>(mid[i] * inv_s);
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_moe_rht512_swiglu_rht512",
        input_names=["gate_rot", "up_rot", "signs_gu_left", "signs_dn_right"],
        output_names=["out"],
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


def fused_moe_rht512_swiglu_rht512(
    gate_rot: mx.array,
    up_rot: mx.array,
    signs_gu_left: mx.array,
    signs_dn_right: mx.array,
    out_dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Compute `fwd_Basis_512(silu(inv_Basis_512(gate_rot)) * inv_Basis_512(up_rot))` in 1 register-only kernel."""
    orig_shape = gate_rot.shape
    assert orig_shape[-1] == 512 and up_rot.shape == orig_shape
    rows = gate_rot.size // 512
    k = _get_fused_moe_rht512_swiglu_rht512_kernel()
    out = k(
        inputs=[
            gate_rot.reshape(rows, 512),
            up_rot.reshape(rows, 512),
            signs_gu_left,
            signs_dn_right,
        ],
        template=[("T", out_dtype)],
        grid=(rows * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, 512)],
        output_dtypes=[out_dtype],
    )[0]
    return out.reshape(orig_shape)
