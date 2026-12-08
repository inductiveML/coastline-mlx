"""Zero-dependency pure-Python/NumPy exact SignVector & factored orthogonal matrices for MLX.

Deterministic MT19937 SignVector sign
vectors and exact FP64->FP32 Factor Type I / Type II / Sylvester unitary Orthogonal matrices
bit-for-bit using pure NumPy.

Verified Qwen3.8-27B factored orthogonal factorizations (zero padding):
    48    = 12 * 2^2   (Factor-I H_12  ⊗ H_4)
    1024  =  1 * 2^10  (Sylvester H_1024)
    5120  = 20 * 2^8   (Factor-I H_20  ⊗ H_256)
    6144  = 12 * 2^9   (Factor-I H_12  ⊗ H_512)
    10240 = 20 * 2^9   (Factor-I H_20  ⊗ H_512)
    12288 = 12 * 2^10  (Factor-I H_12  ⊗ H_1024)
    17408 = 68 * 2^8   (Factor-I H_68  ⊗ H_256)
"""

from __future__ import annotations

import functools
from typing import List, Optional, Tuple

import math
from typing import Dict

import mlx.core as mx
import numpy as np

# ==============================================================================
# Deterministic Coastline Qwen3.8-27B Basis Seeds
# ==============================================================================

BACKBONE_SEED: int = 42
BACKBONE_LEFT_SEED: int = BACKBONE_SEED * 1009 + 3   # 42381 -> manual_seed 84793
BACKBONE_RIGHT_SEED: int = BACKBONE_SEED * 1009 + 7  # 42385 -> manual_seed 84801
EMBED_SEED: int = 9501                               # 9501  -> manual_seed 19033
LM_HEAD_SEED: int = 9502                             # 9502  -> manual_seed 19035

# Standard MT19937 parameters
_MT_N: int = 624
_MT_M: int = 397
_MT_MATRIX_A: int = 0x9908B0DF
_MT_UPPER_MASK: int = 0x80000000
_MT_LOWER_MASK: int = 0x7FFFFFFF


# ==============================================================================
# 1. Deterministic MT19937 Sign Sampler
# ==============================================================================


def _mt19937_randint_0_2(d: int, manual_seed: int) -> np.ndarray:
    """Deterministic MT19937 uniform binary sampler (`{0, 1}^d`, `int8`).

    Standard MT19937 recurrence (`N=624, M=397`):
      - Seeding: `mt[0] = seed & 0xffffffff`,
        `mt[i] = (1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & 0xffffffff` for `i = 1..623`.
      - Extraction for `randint(0, 2, dtype=int8)`: draws one 32-bit tempered output `y`
        per element via `engine.random()` and returns `y & 1` (`y % 2`) as `int8`.
    """
    n = int(d)
    if n < 0:
        raise ValueError(f"Dimension d must be non-negative, got {n}")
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
    n_minus_m = _MT_N - _MT_M  # 227

    while pos < n:
        # Standard MT19937 twist (624 words)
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
        # Standard MT19937 tempering (vectorized in uint32)
        block ^= block >> np.uint32(11)
        block ^= (block << np.uint32(7)) & np.uint32(0x9D2C5680)
        block ^= (block << np.uint32(15)) & np.uint32(0xEFC60000)
        block ^= block >> np.uint32(18)
        out[pos : pos + take] = (block & np.uint32(1)).astype(np.int8)
        pos += take

    return out


def sample_sign_vector_np(d: int, seed: int) -> np.ndarray:
    """Return bit-exact FP32 SignVector sign vector in `{-1.0, +1.0}^d`.

    Takes the `KroneckerBasis1D` `seed` (e.g. `BACKBONE_LEFT_SEED`, `BACKBONE_RIGHT_SEED`,
    `EMBED_SEED`, `LM_HEAD_SEED`), derives `manual_seed = seed * 2 + 31` identically to
    deterministic Coastline sign generation, and returns a contiguous
    `float32` NumPy array of shape `(d,)`.
    """
    manual_seed = int(seed) * 2 + 31
    bits = _mt19937_randint_0_2(d, manual_seed)
    signs = (bits.astype(np.float32) * np.float32(2.0)) - np.float32(1.0)
    return np.ascontiguousarray(signs, dtype=np.float32)


# ==============================================================================
# 2. Exact factored orthogonal Factorization & Unitary Matrix Builders
# ==============================================================================


def _factor_dim(d: int) -> Tuple[int, int]:
    """Factor positive integer `d = r * 2^m` with `r` odd and `m >= 0`."""
    if d <= 0:
        raise ValueError(f"Dimension must be positive, got {d}")
    m = 0
    r = int(d)
    while (r & 1) == 0:
        r >>= 1
        m += 1
    return r, m


def _prime_power_factor(q: int) -> Optional[Tuple[int, int]]:
    """Return `(prime r, exponent e)` if `q = r^e` is an odd prime power (`q >= 3`), else `None`."""
    if q < 3 or (q & 1) == 0:
        return None
    r = 3
    while r * r <= q:
        if q % r == 0:
            break
        r += 2
    else:
        return (q, 1)
    e = 0
    rem = q
    while rem % r == 0:
        rem //= r
        e += 1
    if rem != 1:
        return None
    return (r, e)


def _poly_trim(p: List[int]) -> List[int]:
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def _poly_mod(a: List[int], b: List[int], mod_r: int) -> List[int]:
    a = [c % mod_r for c in a]
    _poly_trim(a)
    b = [c % mod_r for c in b]
    _poly_trim(b)
    deg_b = len(b) - 1
    inv_lead = pow(b[-1], mod_r - 2, mod_r)
    while len(a) - 1 >= deg_b and not (len(a) == 1 and a[0] == 0):
        shift = len(a) - 1 - deg_b
        coef = (a[-1] * inv_lead) % mod_r
        for i in range(deg_b + 1):
            a[shift + i] = (a[shift + i] - coef * b[i]) % mod_r
        _poly_trim(a)
    return a


def _poly_mul_mod(
    a: Tuple[int, ...],
    b: Tuple[int, ...],
    irred: List[int],
    mod_r: int,
    deg: int,
) -> Tuple[int, ...]:
    prod = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            if cb == 0:
                continue
            prod[i + j] = (prod[i + j] + ca * cb) % mod_r
    rem = _poly_mod(prod, irred, mod_r)
    if len(rem) < deg:
        rem.extend([0] * (deg - len(rem)))
    return tuple(rem[:deg])


def _find_irreducible_poly(r: int, e: int) -> List[int]:
    """Find the first monic irreducible polynomial of degree `e` over `GF(r)` (matches `ortho.py`)."""
    def _all_monic(deg: int) -> List[List[int]]:
        out: List[List[int]] = []
        total = r ** deg
        for idx in range(total):
            coeffs: List[int] = []
            v = idx
            for _ in range(deg):
                coeffs.append(v % r)
                v //= r
            coeffs.append(1)
            out.append(coeffs)
        return out

    divisors: List[List[int]] = []
    for d in range(1, e // 2 + 1):
        divisors.extend(_all_monic(d))

    for cand in _all_monic(e):
        if cand[0] == 0:
            continue
        is_irred = True
        for div in divisors:
            rem = _poly_mod(cand, div, r)
            if len(rem) == 1 and rem[0] == 0:
                is_irred = False
                break
        if is_irred:
            return cand
    raise RuntimeError(f"Failed to find irreducible polynomial of degree {e} over GF({r})")


def _build_jacobsthal_matrix_fp64(q: int) -> np.ndarray:
    """Build exact `q x q` FP64 Jacobsthal quadratic-character matrix `Q` over `GF(q)`."""
    pp = _prime_power_factor(q)
    if pp is None:
        raise ValueError(f"q={q} is not an odd prime power")
    r, e = pp

    if e == 1:
        squares = {(x * x) % q for x in range(1, q)}
        chi = np.array([0.0] + [1.0 if x in squares else -1.0 for x in range(1, q)], dtype=np.float64)
        idx = np.arange(q, dtype=np.int64)
        diff = (idx[:, None] - idx[None, :]) % q
        return chi[diff]

    # General prime power GF(r^e)
    irred = _find_irreducible_poly(r, e)
    elems: List[Tuple[int, ...]] = []
    for idx in range(q):
        v = idx
        tup: List[int] = []
        for _ in range(e):
            tup.append(v % r)
            v //= r
        elems.append(tuple(tup))

    zero = tuple([0] * e)
    squares_gf = {_poly_mul_mod(el, el, irred, r, e) for el in elems if el != zero}
    chi_map = {el: (0.0 if el == zero else (1.0 if el in squares_gf else -1.0)) for el in elems}

    q_mat = np.zeros((q, q), dtype=np.float64)
    for i, a in enumerate(elems):
        for j, b in enumerate(elems):
            if i == j:
                continue
            d_el = tuple((a[t] - b[t]) % r for t in range(e))
            q_mat[i, j] = chi_map[d_el]
    return q_mat


def _classify_factor_order(p: int) -> Optional[str]:
    """Return `'sylvester'`, `'factor1'`, `'factor2'`, or `None` for order `p`."""
    if p <= 0:
        return None
    if (p & (p - 1)) == 0:
        return "sylvester"
    if p % 4 != 0:
        return None
    q1 = p - 1
    if q1 % 4 == 3 and _prime_power_factor(q1) is not None:
        return "factor1"
    if p % 2 == 0:
        q2 = (p // 2) - 1
        if q2 % 4 == 1 and _prime_power_factor(q2) is not None:
            return "factor2"
    return None


def factor_factored_ortho(d: int) -> Tuple[int, int]:
    """Factor positive integer `d = p * 2^k` matching exact factorizations `d = p * 2^k`.

    Returns `(p, k)` with smallest exact Factor Orthogonal order `p` (or `p = 1` for powers of 2).
    """
    r, m = _factor_dim(d)
    if r == 1:
        return (1, m)

    for s in range(2, m + 1):
        p_cand = r * (1 << s)
        kind = _classify_factor_order(p_cand)
        if kind in ("factor1", "factor2"):
            return (p_cand, m - s)

    return (r, m)


@functools.lru_cache(maxsize=None)
def _build_sylvester_fp64_cached(n: int) -> np.ndarray:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Sylvester order n must be a positive power of 2, got {n}")
    h = np.ones((1, 1), dtype=np.float64)
    cur = 1
    while cur < n:
        top = np.concatenate((h, h), axis=1)
        bot = np.concatenate((h, -h), axis=1)
        h = np.concatenate((top, bot), axis=0)
        cur <<= 1
    return np.ascontiguousarray(h, dtype=np.float64)


@functools.lru_cache(maxsize=None)
def _build_factor_ortho_fp64_cached(p: int) -> np.ndarray:
    kind = _classify_factor_order(p)
    if kind is None:
        raise ValueError(f"Order p={p} is not a Sylvester or Factor Type I/II Orthogonal order")

    if kind == "sylvester":
        h = _build_sylvester_fp64_cached(p)
    elif kind == "factor1":
        # Factor Type I: q = p - 1 == 3 (mod 4) prime power.
        # Skew-symmetric conference matrix S (S[0, 1:] = +1, S[1:, 0] = -1, Q[i, j] = chi[(i-j)%q]),
        # H_p = I_p + S -> H_p^T != H_p!
        q = p - 1
        q_mat = _build_jacobsthal_matrix_fp64(q)
        s = np.zeros((p, p), dtype=np.float64)
        s[0, 1:] = 1.0
        s[1:, 0] = -1.0
        s[1:, 1:] = q_mat
        h = np.eye(p, dtype=np.float64) + s
    else:
        # Factor Type II: q = p/2 - 1 == 1 (mod 4) prime power.
        q = (p // 2) - 1
        q_mat = _build_jacobsthal_matrix_fp64(q)
        m = q + 1
        s = np.zeros((m, m), dtype=np.float64)
        s[0, 1:] = 1.0
        s[1:, 0] = 1.0
        s[1:, 1:] = q_mat
        a_blk = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64)
        b_blk = np.array([[1.0, -1.0], [-1.0, -1.0]], dtype=np.float64)
        h = np.kron(s, a_blk) + np.kron(np.eye(m, dtype=np.float64), b_blk)

    # Exact FP64 orthogonality & +-1 verification (matching ortho.py)
    gram = (h.T @ h) / float(p)
    err = float(np.max(np.abs(gram - np.eye(p, dtype=np.float64))))
    if err >= 1e-5:
        raise RuntimeError(f"Factor Orthogonal orthogonality failed for p={p} ({kind}): err={err:.3e}")
    if float(np.max(np.abs(np.abs(h) - 1.0))) >= 1e-12:
        raise RuntimeError(f"Non +-1 entry encountered in H_{p}")

    return np.ascontiguousarray(h, dtype=np.float64)


def build_factor_unitary_np(p: int) -> np.ndarray:
    """Build exact FP64->FP32 unitary Factor/Sylvester Orthogonal matrix `H_p / sqrt(p)` of shape `(p, p)`.

    Matches exact FP64->FP32 unitary matrices bit-for-bit.
    Note: Factor Type I matrices (`p in {12, 20, 68, ...}`) are skew-Orthogonal (`H_p.T != H_p`).
    """
    h64 = _build_factor_ortho_fp64_cached(int(p))
    u = (h64 * (float(p) ** -0.5)).astype(np.float32)
    return np.ascontiguousarray(u, dtype=np.float32)


def build_sylvester_unitary_np(n: int) -> np.ndarray:
    """Build exact FP64->FP32 unitary Sylvester fast orthogonal matrix `H_n / sqrt(n)` of shape `(n, n)`.

    Matches exact FP64->FP32 unitary matrices bit-for-bit.
    """
    h64 = _build_sylvester_fp64_cached(int(n))
    u = (h64 * (float(n) ** -0.5)).astype(np.float32)
    return np.ascontiguousarray(u, dtype=np.float32)




# ==============================================================================
# 3. Metal Fused Orthogonal Transform & Block Prologue/Epilogue Kernels
# ==============================================================================

_FWHT_HEADER = r"""
// Unitary Sylvester FWHT for M = 4 (k = 2, scale = 1 / 2 = 0.5f).
static inline void fwht_4_in_reg(thread float* v) {
    float a0 = v[0] + v[1];
    float a1 = v[0] - v[1];
    float a2 = v[2] + v[3];
    float a3 = v[2] - v[3];
    v[0] = (a0 + a2) * 0.5f;
    v[1] = (a1 + a3) * 0.5f;
    v[2] = (a0 - a2) * 0.5f;
    v[3] = (a1 - a3) * 0.5f;
}

// Butterfly across Apple Silicon 32-lane SIMD-group:
//   lo lane ((lane & MASK) == 0): lo + hi = +1.0f * v[i] + other
//   hi lane ((lane & MASK) != 0): lo - hi = -1.0f * v[i] + other = other - v[i]
#define COASTLINE_FWHT_SIMD_STEP(N, MASK) {                                     \
    const float s = (lane & uint(MASK)) ? -1.0f : 1.0f;                         \
    MLX_MTL_PRAGMA_UNROLL                                                       \
    for (uint i = 0u; i < (N); ++i) {                                           \
        float other = metal::simd_shuffle_xor(v[i], ushort(MASK));              \
        v[i] = metal::fma(s, v[i], other);                                      \
    }                                                                           \
}

// Unitary Sylvester FWHT for M = 256 (k = 8, scale = 1 / 16 = 0.0625f).
// Uses 1 SIMD-group (32 lanes x 8 floats/lane). Because popcount(c & r) is
// bitwise-separable, this exact butterfly computes the standard Sylvester WHT
// for both striped (col = i * 32 + lane) and blocked (col = lane * 8 + i) maps.
// All kernels below use striped mapping for unit-stride coalesced global I/O
// and bank-conflict-free threadgroup memory.
static inline void fwht_256_simd(thread float* v, uint lane) {
    // Stage 0 (stride 1 in v)
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 8u; b += 2u) {
        float a = v[b];
        float c = v[b + 1u];
        v[b] = a + c;
        v[b + 1u] = a - c;
    }
    // Stage 1 (stride 2 in v)
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 8u; b += 4u) {
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 2u; ++j) {
            float a = v[b + j];
            float c = v[b + j + 2u];
            v[b + j] = a + c;
            v[b + j + 2u] = a - c;
        }
    }
    // Stage 2 (stride 4 in v)
    MLX_MTL_PRAGMA_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
        float a = v[j];
        float c = v[j + 4u];
        v[j] = a + c;
        v[j + 4u] = a - c;
    }
    // Stages 3..7 across the 32 SIMD lanes
    COASTLINE_FWHT_SIMD_STEP(8u, 1u);
    COASTLINE_FWHT_SIMD_STEP(8u, 2u);
    COASTLINE_FWHT_SIMD_STEP(8u, 4u);
    COASTLINE_FWHT_SIMD_STEP(8u, 8u);
    COASTLINE_FWHT_SIMD_STEP(8u, 16u);

    MLX_MTL_PRAGMA_UNROLL
    for (uint i = 0u; i < 8u; ++i) {
        v[i] *= 0.0625f;
    }
}

// Unitary Sylvester FWHT for M = 512 (k = 9, scale = 1 / sqrt(512)).
// Uses 1 SIMD-group (32 lanes x 16 floats/lane).
static inline void fwht_512_simd(thread float* v, uint lane) {
    // Stage 0 (stride 1 in v)
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 16u; b += 2u) {
        float a = v[b];
        float c = v[b + 1u];
        v[b] = a + c;
        v[b + 1u] = a - c;
    }
    // Stage 1 (stride 2 in v)
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 16u; b += 4u) {
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 2u; ++j) {
            float a = v[b + j];
            float c = v[b + j + 2u];
            v[b + j] = a + c;
            v[b + j + 2u] = a - c;
        }
    }
    // Stage 2 (stride 4 in v)
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 16u; b += 8u) {
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            float a = v[b + j];
            float c = v[b + j + 4u];
            v[b + j] = a + c;
            v[b + j + 4u] = a - c;
        }
    }
    // Stage 3 (stride 8 in v)
    MLX_MTL_PRAGMA_UNROLL
    for (uint j = 0u; j < 8u; ++j) {
        float a = v[j];
        float c = v[j + 8u];
        v[j] = a + c;
        v[j + 8u] = a - c;
    }
    // Stages 4..8 across the 32 SIMD lanes
    COASTLINE_FWHT_SIMD_STEP(16u, 1u);
    COASTLINE_FWHT_SIMD_STEP(16u, 2u);
    COASTLINE_FWHT_SIMD_STEP(16u, 4u);
    COASTLINE_FWHT_SIMD_STEP(16u, 8u);
    COASTLINE_FWHT_SIMD_STEP(16u, 16u);

    constexpr float inv_sqrt_512 = 0.04419417382415922f;
    MLX_MTL_PRAGMA_UNROLL
    for (uint i = 0u; i < 16u; ++i) {
        v[i] *= inv_sqrt_512;
    }
}

// Unitary Sylvester FWHT for M = 1024 (k = 10, scale = 1 / 32 = 0.03125f).
// Uses 1 SIMD-group (32 lanes x 32 floats/lane, 0 B TG mem, 0 barriers).
static inline void fwht_1024_simd(thread float* v, uint lane) {
    // Stage 0 (stride 1 in v)
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 32u; b += 2u) {
        float a = v[b];
        float c = v[b + 1u];
        v[b] = a + c;
        v[b + 1u] = a - c;
    }
    // Stage 1 (stride 2 in v)
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 32u; b += 4u) {
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 2u; ++j) {
            float a = v[b + j];
            float c = v[b + j + 2u];
            v[b + j] = a + c;
            v[b + j + 2u] = a - c;
        }
    }
    // Stage 2 (stride 4 in v)
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 32u; b += 8u) {
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            float a = v[b + j];
            float c = v[b + j + 4u];
            v[b + j] = a + c;
            v[b + j + 4u] = a - c;
        }
    }
    // Stage 3 (stride 8 in v)
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < 32u; b += 16u) {
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 8u; ++j) {
            float a = v[b + j];
            float c = v[b + j + 8u];
            v[b + j] = a + c;
            v[b + j + 8u] = a - c;
        }
    }
    // Stage 4 (stride 16 in v)
    MLX_MTL_PRAGMA_UNROLL
    for (uint j = 0u; j < 16u; ++j) {
        float a = v[j];
        float c = v[j + 16u];
        v[j] = a + c;
        v[j + 16u] = a - c;
    }
    // Stages 5..9 across the 32 SIMD lanes
    COASTLINE_FWHT_SIMD_STEP(32u, 1u);
    COASTLINE_FWHT_SIMD_STEP(32u, 2u);
    COASTLINE_FWHT_SIMD_STEP(32u, 4u);
    COASTLINE_FWHT_SIMD_STEP(32u, 8u);
    COASTLINE_FWHT_SIMD_STEP(32u, 16u);

    MLX_MTL_PRAGMA_UNROLL
    for (uint i = 0u; i < 32u; ++i) {
        v[i] *= 0.03125f;
    }
}

#undef COASTLINE_FWHT_SIMD_STEP
"""

_FWHT_FN_BY_M = {
    256: ("fwht_256_simd", 8),
    512: ("fwht_512_simd", 16),
    1024: ("fwht_1024_simd", 32),
}


# ---------------------------------------------------------------------------
# Lazy-compiled Metal kernel builders (cached per kernel configuration)
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _get_kernel_basis_48(inverse: bool):
    """Single-pass TG-resident Basis kernel for d = 48 = 12 * 4 (32 threads/TG)."""
    if not inverse:
        source = """
            const uint b = threadgroup_position_in_grid.y;
            const uint tid = thread_index_in_threadgroup;
            threadgroup float tg[48];

            if (tid < 12u) {
                const ulong row_base = ulong(b) * 48ul + ulong(tid) * 4ul;
                const uint s_base = tid * 4u;
                float v[4];
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 4u; ++i) {
                    T_IN raw = x[row_base + i];
                    v[i] = float(raw) * signs[s_base + i];
                }
                fwht_4_in_reg(v);
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 4u; ++i) {
                    tg[s_base + i] = v[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 12u) {
                const ulong row_base = ulong(b) * 48ul + ulong(tid) * 4ul;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const device float* u_row = U_mat + tid * 12u;
                for (uint j = 0u; j < 12u; ++j) {
                    float u = u_row[j];
                    const threadgroup float* tg_row = tg + j * 4u;
                    MLX_MTL_PRAGMA_UNROLL
                    for (uint i = 0u; i < 4u; ++i) {
                        acc[i] = metal::fma(u, tg_row[i], acc[i]);
                    }
                }
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 4u; ++i) {
                    out[row_base + i] = static_cast<T_OUT>(acc[i]);
                }
            }
        """
        name = "coastline_basis_fwd_48"
    else:
        source = """
            const uint b = threadgroup_position_in_grid.y;
            const uint tid = thread_index_in_threadgroup;
            threadgroup float tg[48];

            if (tid < 12u) {
                const ulong row_base = ulong(b) * 48ul + ulong(tid) * 4ul;
                const uint s_base = tid * 4u;
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 4u; ++i) {
                    T_IN raw = x[row_base + i];
                    tg[s_base + i] = float(raw);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 12u) {
                const ulong row_base = ulong(b) * 48ul + ulong(tid) * 4ul;
                const uint s_base = tid * 4u;
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const device float* u_row = U_mat + tid * 12u;
                for (uint j = 0u; j < 12u; ++j) {
                    float u = u_row[j];
                    const threadgroup float* tg_row = tg + j * 4u;
                    MLX_MTL_PRAGMA_UNROLL
                    for (uint i = 0u; i < 4u; ++i) {
                        v[i] = metal::fma(u, tg_row[i], v[i]);
                    }
                }
                fwht_4_in_reg(v);
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 4u; ++i) {
                    out[row_base + i] = static_cast<T_OUT>(v[i] * signs[s_base + i]);
                }
            }
        """
        name = "coastline_basis_inv_48"

    return mx.fast.metal_kernel(
        name=name,
        input_names=["x", "signs", "U_mat"],
        output_names=["out"],
        source=source,
        header=_FWHT_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_kernel_basis_sylvester(m_pow2: int, inverse: bool):
    """Single-SIMD-group register-only Basis kernel for pure Sylvester d in {256, 512, 1024}."""
    fwht_fn, elems = _FWHT_FN_BY_M[m_pow2]
    if not inverse:
        source = f"""
            const uint b = threadgroup_position_in_grid.y;
            const uint lane = thread_index_in_simdgroup;
            const ulong row_base = ulong(b) * {m_pow2}ul;

            float v[{elems}];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems}u; ++i) {{
                uint col = i * 32u + lane;
                T_IN raw = x[row_base + col];
                v[i] = float(raw) * signs[col];
            }}
            {fwht_fn}(v, lane);

            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems}u; ++i) {{
                uint col = i * 32u + lane;
                out[row_base + col] = static_cast<T_OUT>(v[i]);
            }}
        """
        name = f"coastline_basis_fwd_sylv_{m_pow2}"
    else:
        source = f"""
            const uint b = threadgroup_position_in_grid.y;
            const uint lane = thread_index_in_simdgroup;
            const ulong row_base = ulong(b) * {m_pow2}ul;

            float v[{elems}];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems}u; ++i) {{
                uint col = i * 32u + lane;
                T_IN raw = x[row_base + col];
                v[i] = float(raw);
            }}
            {fwht_fn}(v, lane);

            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems}u; ++i) {{
                uint col = i * 32u + lane;
                out[row_base + col] = static_cast<T_OUT>(v[i] * signs[col]);
            }}
        """
        name = f"coastline_basis_inv_sylv_{m_pow2}"

    return mx.fast.metal_kernel(
        name=name,
        input_names=["x", "signs"],
        output_names=["out"],
        source=source,
        header=_FWHT_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_kernel_basis_single_pass(p: int, m_pow2: int, inverse: bool):
    """Single-pass TG-resident factored orthogonal Basis kernel (e.g. d=5120=20*256, d=6144=12*512).

    Launches 1 threadgroup of `p * 32` threads (`p` SIMD-groups) per batch row.
    Threadgroup memory: `p * m_pow2 * 4` bytes (20 KB for 5120, 24 KB for 6144 <= 32 KB).
    """
    d = p * m_pow2
    fwht_fn, elems = _FWHT_FN_BY_M[m_pow2]
    if not inverse:
        source = f"""
            const uint b = threadgroup_position_in_grid.y;
            const uint pi = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const ulong row_base = ulong(b) * {d}ul + ulong(pi) * {m_pow2}ul;
            const uint sign_base = pi * {m_pow2}u;

            float v[{elems}];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems}u; ++i) {{
                uint col = i * 32u + lane;
                T_IN raw = x[row_base + col];
                v[i] = float(raw) * signs[sign_base + col];
            }}
            {fwht_fn}(v, lane);

            threadgroup float tg[{d}];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems}u; ++i) {{
                tg[sign_base + i * 32u + lane] = v[i];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float acc[{elems}];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems}u; ++i) {{
                acc[i] = 0.0f;
            }}
            const device float* u_row = U_mat + pi * {p}u;
            for (uint j = 0u; j < {p}u; ++j) {{
                float u = u_row[j];
                const threadgroup float* tg_row = tg + j * {m_pow2}u + lane;
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < {elems}u; ++i) {{
                    acc[i] = metal::fma(u, tg_row[i * 32u], acc[i]);
                }}
            }}

            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems}u; ++i) {{
                out[row_base + i * 32u + lane] = static_cast<T_OUT>(acc[i]);
            }}
        """
        name = f"coastline_basis_fwd_p{p}_m{m_pow2}"
    else:
        source = f"""
            const uint b = threadgroup_position_in_grid.y;
            const uint pi = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const ulong row_base = ulong(b) * {d}ul + ulong(pi) * {m_pow2}ul;
            const uint sign_base = pi * {m_pow2}u;

            threadgroup float tg[{d}];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems}u; ++i) {{
                uint col = i * 32u + lane;
                T_IN raw = x[row_base + col];
                tg[sign_base + col] = float(raw);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float v[{elems}];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems}u; ++i) {{
                v[i] = 0.0f;
            }}
            const device float* u_row = U_mat + pi * {p}u;
            for (uint j = 0u; j < {p}u; ++j) {{
                float u = u_row[j];
                const threadgroup float* tg_row = tg + j * {m_pow2}u + lane;
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < {elems}u; ++i) {{
                    v[i] = metal::fma(u, tg_row[i * 32u], v[i]);
                }}
            }}

            {fwht_fn}(v, lane);

            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems}u; ++i) {{
                uint col = i * 32u + lane;
                out[row_base + col] = static_cast<T_OUT>(v[i] * signs[sign_base + col]);
            }}
        """
        name = f"coastline_basis_inv_p{p}_m{m_pow2}"

    return mx.fast.metal_kernel(
        name=name,
        input_names=["x", "signs", "U_mat"],
        output_names=["out"],
        source=source,
        header=_FWHT_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_kernel_fwht_rows(p: int, m_pow2: int, pre_sign: bool, post_sign: bool):
    """Row-parallel in-register FWHT kernel (1 SIMD-group per (b, pi) slice).

    Used as Pass 1 (pre_sign=True) for forward and Pass 2 (post_sign=True) for inverse
    on large dims (d = 10240, 12288, 17408). Launches `p` threadgroups per batch row
    so even B=1 saturates Apple Silicon GPU cores with 0 B TG mem and 0 barriers.
    """
    fwht_fn, elems = _FWHT_FN_BY_M[m_pow2]
    load_expr = (
        "float(raw) * signs[sign_base + col]" if pre_sign else "float(raw)"
    )
    store_expr = (
        "static_cast<T_OUT>(v[i] * signs[sign_base + col])"
        if post_sign
        else "static_cast<T_OUT>(v[i])"
    )
    source = f"""
        const uint pi = threadgroup_position_in_grid.x;
        const uint b = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const ulong row_base = (ulong(b) * {p}ul + ulong(pi)) * {m_pow2}ul;
        const uint sign_base = pi * {m_pow2}u;

        float v[{elems}];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < {elems}u; ++i) {{
            uint col = i * 32u + lane;
            T_IN raw = x[row_base + col];
            v[i] = {load_expr};
        }}
        {fwht_fn}(v, lane);

        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < {elems}u; ++i) {{
            uint col = i * 32u + lane;
            out[row_base + col] = {store_expr};
        }}
    """
    tag = ("pre" if pre_sign else "") + ("post" if post_sign else "")
    return mx.fast.metal_kernel(
        name=f"coastline_fwht_rows_p{p}_m{m_pow2}_{tag or 'plain'}",
        input_names=["x", "signs"],
        output_names=["out"],
        source=source,
        header=_FWHT_HEADER,
        ensure_row_contiguous=True,
    )


def _choose_factor_rows_per_sg(p: int) -> int:
    """Choose output rows per SIMD-group (4 SIMD-groups/TG) to maximize B=1 occupancy."""
    if p == 68:
        # 68 / 16 -> 5 row tiles x 8 col tiles (m=256) = 40 TGs (exact M4 Max 40-core fill)
        return 4
    if p == 20:
        # 20 / 8 -> 3 row tiles x 16 col tiles (m=512) = 48 TGs; 2 divides 20 evenly
        return 2
    if p == 12:
        # 12 / 12 -> 1 row tile x 32 col tiles (m=1024) = 32 TGs; 3 divides 12 evenly
        return 3
    if p >= 32:
        return 4
    if p >= 16:
        return 2
    return max(1, (p + 3) // 4)


@functools.lru_cache(maxsize=None)
def _get_kernel_factor_matmul(p: int, m_pow2: int, rows_per_sg: int):
    """L2-resident tiled Factor matmul: out[b, pi, col] = sum_j U_mat[pi, j] * x[b, j, col].

    Threadgroup = (128, 1, 1) = 4 SIMD-groups covering a 32-column tile (`TILE_C = 32`).
    Caches all `p` rows of the 32-column tile in `threadgroup float tg_x[p * 32]`
    (1.5 KB for p=12, 2.5 KB for p=20, 8.5 KB for p=68) with zero bank conflicts.
    """
    d = p * m_pow2
    rows_per_tg = 4 * rows_per_sg
    source = f"""
        const uint col_tile = threadgroup_position_in_grid.x;
        const uint row_tile = threadgroup_position_in_grid.y;
        const uint b = threadgroup_position_in_grid.z;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint col = col_tile * 32u + lane;
        const ulong b_base = ulong(b) * {d}ul;

        threadgroup float tg_x[{p * 32}];
        for (uint j = sg; j < {p}u; j += 4u) {{
            T_IN raw = x[b_base + ulong(j) * {m_pow2}ul + ulong(col)];
            tg_x[j * 32u + lane] = float(raw);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint r_base = row_tile * {rows_per_tg}u + sg * {rows_per_sg}u;
        if (r_base + {rows_per_sg}u <= {p}u) {{
            float acc[{rows_per_sg}];
            MLX_MTL_PRAGMA_UNROLL
            for (uint ri = 0u; ri < {rows_per_sg}u; ++ri) {{
                acc[ri] = 0.0f;
            }}
            for (uint j = 0u; j < {p}u; ++j) {{
                float xv = tg_x[j * 32u + lane];
                MLX_MTL_PRAGMA_UNROLL
                for (uint ri = 0u; ri < {rows_per_sg}u; ++ri) {{
                    acc[ri] = metal::fma(U_mat[(r_base + ri) * {p}u + j], xv, acc[ri]);
                }}
            }}
            MLX_MTL_PRAGMA_UNROLL
            for (uint ri = 0u; ri < {rows_per_sg}u; ++ri) {{
                out[b_base + ulong(r_base + ri) * {m_pow2}ul + ulong(col)] =
                    static_cast<T_OUT>(acc[ri]);
            }}
        }} else if (r_base < {p}u) {{
            float acc[{rows_per_sg}];
            MLX_MTL_PRAGMA_UNROLL
            for (uint ri = 0u; ri < {rows_per_sg}u; ++ri) {{
                acc[ri] = 0.0f;
            }}
            for (uint j = 0u; j < {p}u; ++j) {{
                float xv = tg_x[j * 32u + lane];
                MLX_MTL_PRAGMA_UNROLL
                for (uint ri = 0u; ri < {rows_per_sg}u; ++ri) {{
                    uint pi = r_base + ri;
                    if (pi < {p}u) {{
                        acc[ri] = metal::fma(U_mat[pi * {p}u + j], xv, acc[ri]);
                    }}
                }}
            }}
            MLX_MTL_PRAGMA_UNROLL
            for (uint ri = 0u; ri < {rows_per_sg}u; ++ri) {{
                uint pi = r_base + ri;
                if (pi < {p}u) {{
                    out[b_base + ulong(pi) * {m_pow2}ul + ulong(col)] =
                        static_cast<T_OUT>(acc[ri]);
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_factor_mm_p{p}_m{m_pow2}_r{rows_per_sg}",
        input_names=["x", "U_mat"],
        output_names=["out"],
        source=source,
        header="",
        ensure_row_contiguous=True,
    )


# ---------------------------------------------------------------------------
# Fused Qwen3.8-27B Block Metal Kernels
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _get_kernel_fused_rmsnorm_basis_5120():
    """Single-kernel RMSNorm(x, weight_plus_1, eps) -> H_R(5120).apply_last.

    640 threads/TG (20 SIMD-groups x 32 lanes), 20.08 KB TG mem, 3 barriers.
    """
    source = """
        const uint b = threadgroup_position_in_grid.y;
        const uint pi = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const ulong row_base = ulong(b) * 5120ul + ulong(pi) * 256ul;
        const uint sign_base = pi * 256u;

        float x_val[8];
        float local_sq = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            uint col = i * 32u + lane;
            T_IN raw = x[row_base + col];
            float xv = float(raw);
            x_val[i] = xv;
            local_sq = metal::fma(xv, xv, local_sq);
        }

        float sg_sq = metal::simd_sum(local_sq);
        threadgroup float sg_sum[20];
        threadgroup float tg_inv_rms;
        if (lane == 0u) {
            sg_sum[pi] = sg_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pi == 0u) {
            float partial = (lane < 20u) ? sg_sum[lane] : 0.0f;
            float total_sq = metal::simd_sum(partial);
            if (lane == 0u) {
                tg_inv_rms = metal::rsqrt(total_sq / 5120.0f + eps_buf[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = tg_inv_rms;
        float v[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            uint col = i * 32u + lane;
            T_W rw = weight_plus_1[sign_base + col];
            v[i] = (x_val[i] * inv_rms) * float(rw) * signs[sign_base + col];
        }
        fwht_256_simd(v, lane);

        threadgroup float tg[5120];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            tg[sign_base + i * 32u + lane] = v[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const device float* u_row = U_p + pi * 20u;
        for (uint j = 0u; j < 20u; ++j) {
            float u = u_row[j];
            const threadgroup float* tg_row = tg + j * 256u + lane;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                acc[i] = metal::fma(u, tg_row[i * 32u], acc[i]);
            }
        }

        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            out[row_base + i * 32u + lane] = static_cast<T_OUT>(acc[i]);
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_fused_rmsnorm_basis_fwd_5120",
        input_names=["x", "weight_plus_1", "eps_buf", "signs", "U_p"],
        output_names=["out"],
        source=source,
        header=_FWHT_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_kernel_fused_basis_inv_res_add_5120():
    """Single-kernel residual + H_L(5120).apply_last_inv(y_rot) in FP32 -> out_dtype.

    640 threads/TG (20 SIMD-groups x 32 lanes), 20 KB TG mem, 1 barrier.
    """
    source = """
        const uint b = threadgroup_position_in_grid.y;
        const uint pi = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const ulong row_base = ulong(b) * 5120ul + ulong(pi) * 256ul;
        const uint sign_base = pi * 256u;

        threadgroup float tg[5120];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            uint col = i * 32u + lane;
            T_Y ry = y_rot[row_base + col];
            tg[sign_base + col] = float(ry);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const device float* u_row = U_p_T + pi * 20u;
        for (uint j = 0u; j < 20u; ++j) {
            float u = u_row[j];
            const threadgroup float* tg_row = tg + j * 256u + lane;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                v[i] = metal::fma(u, tg_row[i * 32u], v[i]);
            }
        }

        fwht_256_simd(v, lane);

        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            uint col = i * 32u + lane;
            T_RES rres = residual[row_base + col];
            float val = metal::fma(v[i], signs[sign_base + col], float(rres));
            out[row_base + col] = static_cast<T_OUT>(val);
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_fused_basis_inv_res_add_5120",
        input_names=["y_rot", "residual", "signs", "U_p_T"],
        output_names=["out"],
        source=source,
        header=_FWHT_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_kernel_dual_factor68_matmul_256():
    """Dual Factor-68 inverse matmul: g1 = U_p_T_L @ gate_rot, u1 = U_p_T_L @ up_rot (FP32).

    Reads U_p_T_L once for both projections. Threadgroup = (128, 1, 1) (4 SIMD-groups,
    16 output rows/TG, 32 cols/TG), 17 KB TG mem, 40 TGs/batch row -> 100% M4 Max fill.
    """
    source = """
        const uint col_tile = threadgroup_position_in_grid.x;
        const uint row_tile = threadgroup_position_in_grid.y;
        const uint b = threadgroup_position_in_grid.z;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint col = col_tile * 32u + lane;
        const ulong b_base = ulong(b) * 17408ul;

        threadgroup float tg_g[68 * 32];
        threadgroup float tg_u[68 * 32];

        for (uint j = sg; j < 68u; j += 4u) {
            ulong off = b_base + ulong(j) * 256ul + ulong(col);
            T_G rg = gate_rot[off];
            T_U ru = up_rot[off];
            tg_g[j * 32u + lane] = float(rg);
            tg_u[j * 32u + lane] = float(ru);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint r_base = row_tile * 16u + sg * 4u;
        if (r_base < 68u) {
            // 68 = 4 * 17 so r_base + 4 <= 68 holds for every active SIMD-group.
            float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint j = 0u; j < 68u; ++j) {
                float gv = tg_g[j * 32u + lane];
                float uv = tg_u[j * 32u + lane];
                MLX_MTL_PRAGMA_UNROLL
                for (uint ri = 0u; ri < 4u; ++ri) {
                    float w = U_p_T_L[(r_base + ri) * 68u + j];
                    acc_g[ri] = metal::fma(w, gv, acc_g[ri]);
                    acc_u[ri] = metal::fma(w, uv, acc_u[ri]);
                }
            }
            MLX_MTL_PRAGMA_UNROLL
            for (uint ri = 0u; ri < 4u; ++ri) {
                ulong out_off = b_base + ulong(r_base + ri) * 256ul + ulong(col);
                g1[out_off] = acc_g[ri];
                u1[out_off] = acc_u[ri];
            }
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_dual_factor68_mm_256",
        input_names=["gate_rot", "up_rot", "U_p_T_L"],
        output_names=["g1", "u1"],
        source=source,
        header="",
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_kernel_fused_fwht256_swiglu_fwht256_68():
    """Fused triple-FWHT + SwiGLU middle stage for d = 17408 = 68 * 256.

    Computes: fwht_256((silu(fwht_256(g1) * signs_L) * (fwht_256(u1) * signs_L)) * signs_R)
    with ZERO intermediate memory writes, 0 B TG mem, 0 barriers, 68 TGs per batch row.
    """
    source = """
        const uint pi = threadgroup_position_in_grid.x;
        const uint b = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const ulong row_base = (ulong(b) * 68ul + ulong(pi)) * 256ul;
        const uint sign_base = pi * 256u;

        float gv[8];
        float uv[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            uint col = i * 32u + lane;
            gv[i] = g1[row_base + col];
            uv[i] = u1[row_base + col];
        }

        fwht_256_simd(gv, lane);
        fwht_256_simd(uv, lane);

        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            uint col = i * 32u + lane;
            float sL = signs_L[sign_base + col];
            float g = gv[i] * sL;
            float u = uv[i] * sL;
            float silu_g = (g < -80.0f) ? 0.0f : (g / (1.0f + metal::exp(-g)));
            gv[i] = (silu_g * u) * signs_R[sign_base + col];
        }

        fwht_256_simd(gv, lane);

        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            m1[row_base + i * 32u + lane] = gv[i];
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_fused_fwht256_swiglu_fwht256_68",
        input_names=["g1", "u1", "signs_L", "signs_R"],
        output_names=["m1"],
        source=source,
        header=_FWHT_HEADER,
        ensure_row_contiguous=True,
    )


# ---------------------------------------------------------------------------
# Small buffer / matrix caches & general MLX fallback
# ---------------------------------------------------------------------------

_EPS_BUF_CACHE: Dict[float, mx.array] = {}
_SYLVESTER_MLX_CACHE: Dict[int, mx.array] = {}
_FACTOR_MLX_CACHE: Dict[int, Tuple[mx.array, mx.array]] = {}


def _get_eps_buf(eps: float) -> mx.array:
    key = float(eps)
    buf = _EPS_BUF_CACHE.get(key)
    if buf is None:
        buf = mx.array([key], dtype=mx.float32)
        mx.eval(buf)
        _EPS_BUF_CACHE[key] = buf
    return buf


def _ensure_fp32(arr: mx.array) -> mx.array:
    return arr if arr.dtype == mx.float32 else arr.astype(mx.float32)


def _get_sylvester_unitary_mlx(n: int) -> mx.array:
    mat = _SYLVESTER_MLX_CACHE.get(n)
    if mat is None:
        arr_np = np.ascontiguousarray(build_sylvester_unitary_np(n), dtype=np.float32)
        mat = mx.array(arr_np, dtype=mx.float32)
        mx.eval(mat)
        _SYLVESTER_MLX_CACHE[n] = mat
    return mat


def _get_factor_unitary_pair_mlx(p: int) -> Tuple[mx.array, mx.array]:
    pair = _FACTOR_MLX_CACHE.get(p)
    if pair is None:
        u_np = np.ascontiguousarray(build_factor_unitary_np(p), dtype=np.float32)
        u_t_np = np.ascontiguousarray(u_np.T, dtype=np.float32)
        pair = (mx.array(u_np, dtype=mx.float32), mx.array(u_t_np, dtype=mx.float32))
        mx.eval(pair[0], pair[1])
        _FACTOR_MLX_CACHE[p] = pair
    return pair


def _fwht_unitary_fallback_mlx(y: mx.array, k: int) -> mx.array:
    """Exact unitary Sylvester FWHT along last dim in FP32 using Kronecker split."""
    if k == 0:
        return y
    if k <= 7:
        h = _get_sylvester_unitary_mlx(1 << k)
        return mx.matmul(y, h)
    orig_shape = y.shape
    k1 = k // 2
    k2 = k - k1
    m1 = 1 << k1
    m2 = 1 << k2
    v = y.reshape(-1, m1, m2)
    if k2 <= 7:
        v = mx.matmul(v, _get_sylvester_unitary_mlx(m2))
    else:
        v = _fwht_unitary_fallback_mlx(v, k2)
    if k1 <= 7:
        v = mx.matmul(_get_sylvester_unitary_mlx(m1), v)
    else:
        v = _fwht_unitary_fallback_mlx(mx.swapaxes(v, -1, -2), k1)
        v = mx.swapaxes(v, -1, -2)
    return v.reshape(orig_shape)


def _basis_fallback_mlx(
    x: mx.array,
    p: int,
    k: int,
    signs: mx.array,
    U_mat: mx.array | None,
    inverse: bool,
    out_dtype: mx.Dtype,
) -> mx.array:
    """General exact FP32 factored orthogonal Basis fallback for arbitrary valid d = p * 2^k."""
    orig_shape = x.shape
    m_pow2 = 1 << k
    y = _ensure_fp32(x)
    if not inverse:
        y = (y * signs).reshape(-1, p, m_pow2)
        if k > 0:
            y = _fwht_unitary_fallback_mlx(y, k)
        if p > 1 and U_mat is not None:
            y = mx.matmul(U_mat, y)
        y = y.reshape(orig_shape)
    else:
        y = y.reshape(-1, p, m_pow2)
        if p > 1 and U_mat is not None:
            y = mx.matmul(U_mat, y)
        if k > 0:
            y = _fwht_unitary_fallback_mlx(y, k)
        y = y.reshape(orig_shape) * signs
    return y if out_dtype == mx.float32 else y.astype(out_dtype)


# ---------------------------------------------------------------------------
# Fast Metal dispatch helpers for OrthogonalBasis1DMLX
# ---------------------------------------------------------------------------

def _dispatch_basis_metal(
    x: mx.array,
    p: int,
    k: int,
    signs: mx.array,
    U_mat: mx.array | None,
    inverse: bool,
    out_dtype: mx.Dtype,
) -> mx.array:
    d = p * (1 << k)
    orig_shape = x.shape
    if len(orig_shape) == 0 or orig_shape[-1] != d:
        raise ValueError(f"Expected last dim {d}, got shape {orig_shape}")

    B = math.prod(orig_shape[:-1]) if len(orig_shape) > 1 else 1
    if B == 0:
        return mx.zeros(orig_shape, dtype=out_dtype)

    m_pow2 = 1 << k
    x_2d = x.reshape(B, d)
    signs_f32 = _ensure_fp32(signs)

    # 1. Exact single-pass TG-resident kernel for d = 48 (p=12, k=2)
    if p == 12 and m_pow2 == 4 and U_mat is not None:
        kernel = _get_kernel_basis_48(inverse=inverse)
        (y_2d,) = kernel(
            inputs=[x_2d, signs_f32, _ensure_fp32(U_mat)],
            output_shapes=[(B, 48)],
            output_dtypes=[out_dtype],
            grid=(32, B, 1),
            threadgroup=(32, 1, 1),
            template=[("T_IN", x_2d.dtype), ("T_OUT", out_dtype)],
        )
        return y_2d.reshape(orig_shape)

    # 2. Pure Sylvester (p == 1, m in {256, 512, 1024}): 0 B TG mem, 0 barriers
    if p == 1 and m_pow2 in _FWHT_FN_BY_M:
        kernel = _get_kernel_basis_sylvester(m_pow2, inverse=inverse)
        (y_2d,) = kernel(
            inputs=[x_2d, signs_f32],
            output_shapes=[(B, m_pow2)],
            output_dtypes=[out_dtype],
            grid=(32, B, 1),
            threadgroup=(32, 1, 1),
            template=[("T_IN", x_2d.dtype), ("T_OUT", out_dtype)],
        )
        return y_2d.reshape(orig_shape)

    # 3. Single-pass TG-resident factored orthogonal (d=5120=20*256, d=6144=12*512, etc.)
    #    Constraints: p*32 <= 1024 threads/TG and d*4 <= 32768 bytes TG mem.
    if (
        p > 1
        and p <= 32
        and m_pow2 in _FWHT_FN_BY_M
        and d <= 8192
        and U_mat is not None
    ):
        kernel = _get_kernel_basis_single_pass(p, m_pow2, inverse=inverse)
        tg_x = p * 32
        (y_2d,) = kernel(
            inputs=[x_2d, signs_f32, _ensure_fp32(U_mat)],
            output_shapes=[(B, d)],
            output_dtypes=[out_dtype],
            grid=(tg_x, B, 1),
            threadgroup=(tg_x, 1, 1),
            template=[("T_IN", x_2d.dtype), ("T_OUT", out_dtype)],
        )
        return y_2d.reshape(orig_shape)

    # 4. 2-pass L2-resident factored orthogonal (d=10240, 12288, 17408, and general p <= 256)
    if p > 1 and p <= 256 and m_pow2 in _FWHT_FN_BY_M and U_mat is not None:
        u_f32 = _ensure_fp32(U_mat)
        rows_per_sg = _choose_factor_rows_per_sg(p)
        rows_per_tg = 4 * rows_per_sg
        num_row_tiles = (p + rows_per_tg - 1) // rows_per_tg
        num_col_tiles = m_pow2 // 32

        if not inverse:
            # Pass 1: signs + FWHT -> FP32 intermediate (B, d)
            k_fwht = _get_kernel_fwht_rows(p, m_pow2, pre_sign=True, post_sign=False)
            (mid_2d,) = k_fwht(
                inputs=[x_2d, signs_f32],
                output_shapes=[(B, d)],
                output_dtypes=[mx.float32],
                grid=(32 * p, B, 1),
                threadgroup=(32, 1, 1),
                template=[("T_IN", x_2d.dtype), ("T_OUT", mx.float32)],
            )
            # Pass 2: Factor matmul U_p @ mid -> out_dtype
            k_mm = _get_kernel_factor_matmul(p, m_pow2, rows_per_sg)
            (y_2d,) = k_mm(
                inputs=[mid_2d, u_f32],
                output_shapes=[(B, d)],
                output_dtypes=[out_dtype],
                grid=(num_col_tiles * 128, num_row_tiles, B),
                threadgroup=(128, 1, 1),
                template=[("T_IN", mx.float32), ("T_OUT", out_dtype)],
            )
            return y_2d.reshape(orig_shape)
        else:
            # Pass 1: Factor matmul U_p^T @ x -> FP32 intermediate (B, d)
            k_mm = _get_kernel_factor_matmul(p, m_pow2, rows_per_sg)
            (mid_2d,) = k_mm(
                inputs=[x_2d, u_f32],
                output_shapes=[(B, d)],
                output_dtypes=[mx.float32],
                grid=(num_col_tiles * 128, num_row_tiles, B),
                threadgroup=(128, 1, 1),
                template=[("T_IN", x_2d.dtype), ("T_OUT", mx.float32)],
            )
            # Pass 2: FWHT + post-signs -> out_dtype
            k_fwht = _get_kernel_fwht_rows(p, m_pow2, pre_sign=False, post_sign=True)
            (y_2d,) = k_fwht(
                inputs=[mid_2d, signs_f32],
                output_shapes=[(B, d)],
                output_dtypes=[out_dtype],
                grid=(32 * p, B, 1),
                threadgroup=(32, 1, 1),
                template=[("T_IN", mx.float32), ("T_OUT", out_dtype)],
            )
            return y_2d.reshape(orig_shape)

    # 5. General fallback for any other valid factored orthogonal / Haar dimension
    return _basis_fallback_mlx(
        x=x,
        p=p,
        k=k,
        signs=signs_f32,
        U_mat=_ensure_fp32(U_mat) if U_mat is not None else None,
        inverse=inverse,
        out_dtype=out_dtype,
    )


# ---------------------------------------------------------------------------
# Public Fused Qwen3.8-27B Block Functions
# ---------------------------------------------------------------------------

def fused_rmsnorm_basis_forward_5120(
    x: mx.array,
    weight_plus_1: mx.array,
    eps: float,
    signs: mx.array,
    U_p: mx.array,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Fused RMSNorm + Forward factored orthogonal Basis for d = 5120 = 20 * 256.

    Computes `H_R(5120).apply_last((x / sqrt(mean(x^2) + eps)) * weight_plus_1)`
    in a single 640-thread Metal kernel with FP32 internal accumulation.
    Note: `weight_plus_1` already has `(1.0 + w)` pre-added.
    """
    orig_shape = x.shape
    if len(orig_shape) == 0 or orig_shape[-1] != 5120:
        raise ValueError(f"Expected last dim 5120, got shape {orig_shape}")
    if weight_plus_1.shape != (5120,):
        raise ValueError(f"Expected weight_plus_1 shape (5120,), got {weight_plus_1.shape}")

    target_dtype = x.dtype if out_dtype is None else out_dtype
    B = math.prod(orig_shape[:-1]) if len(orig_shape) > 1 else 1
    if B == 0:
        return mx.zeros(orig_shape, dtype=target_dtype)

    x_2d = x.reshape(B, 5120)
    kernel = _get_kernel_fused_rmsnorm_basis_5120()
    (y_2d,) = kernel(
        inputs=[
            x_2d,
            weight_plus_1,
            _get_eps_buf(eps),
            _ensure_fp32(signs),
            _ensure_fp32(U_p),
        ],
        output_shapes=[(B, 5120)],
        output_dtypes=[target_dtype],
        grid=(640, B, 1),
        threadgroup=(640, 1, 1),
        template=[
            ("T_IN", x_2d.dtype),
            ("T_W", weight_plus_1.dtype),
            ("T_OUT", target_dtype),
        ],
    )
    return y_2d.reshape(orig_shape)


def fused_basis_inv_residual_add_5120(
    y_rot: mx.array,
    residual: mx.array,
    signs: mx.array,
    U_p_T: mx.array,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Fused Inverse factored orthogonal Basis + Residual Add for d = 5120 = 20 * 256.

    Computes `residual + H_L(5120).apply_last_inv(y_rot)` in a single 640-thread
    Metal kernel with FP32 internal accumulation.
    """
    if y_rot.shape != residual.shape:
        y_rot, residual = mx.broadcast_arrays(y_rot, residual)
    orig_shape = y_rot.shape
    if len(orig_shape) == 0 or orig_shape[-1] != 5120:
        raise ValueError(f"Expected last dim 5120, got shape {orig_shape}")

    target_dtype = residual.dtype if out_dtype is None else out_dtype
    B = math.prod(orig_shape[:-1]) if len(orig_shape) > 1 else 1
    if B == 0:
        return mx.zeros(orig_shape, dtype=target_dtype)

    y_2d = y_rot.reshape(B, 5120)
    res_2d = residual.reshape(B, 5120)
    kernel = _get_kernel_fused_basis_inv_res_add_5120()
    (out_2d,) = kernel(
        inputs=[y_2d, res_2d, _ensure_fp32(signs), _ensure_fp32(U_p_T)],
        output_shapes=[(B, 5120)],
        output_dtypes=[target_dtype],
        grid=(640, B, 1),
        threadgroup=(640, 1, 1),
        template=[
            ("T_Y", y_2d.dtype),
            ("T_RES", res_2d.dtype),
            ("T_OUT", target_dtype),
        ],
    )
    return out_2d.reshape(orig_shape)


def fused_mlp_basis_swiglu_basis_17408(
    gate_rot: mx.array,
    up_rot: mx.array,
    signs_L: mx.array,
    U_p_T_L: mx.array,
    signs_R: mx.array,
    U_p_R: mx.array,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Fused MLP activation bridge for d = 17408 = 68 * 256 in 3 Metal kernels.

    Computes:
        H_R(17408).apply_last(
            silu(H_L(17408).apply_last_inv(gate_rot))
            * H_L(17408).apply_last_inv(up_rot)
        )
    Pipeline:
      1. Dual Factor-68 inverse (`U_p_T_L @ gate_rot`, `U_p_T_L @ up_rot`), reading `U_p_T_L` once.
      2. Fused triple-FWHT-256 + `signs_L` + `SiLU(g) * u` + `signs_R` (0 intermediate writes).
      3. Factor-68 forward (`U_p_R @ m1`) -> `out_dtype`.
    """
    if gate_rot.shape != up_rot.shape:
        gate_rot, up_rot = mx.broadcast_arrays(gate_rot, up_rot)
    orig_shape = gate_rot.shape
    if len(orig_shape) == 0 or orig_shape[-1] != 17408:
        raise ValueError(f"Expected last dim 17408, got shape {orig_shape}")

    target_dtype = gate_rot.dtype if out_dtype is None else out_dtype
    B = math.prod(orig_shape[:-1]) if len(orig_shape) > 1 else 1
    if B == 0:
        return mx.zeros(orig_shape, dtype=target_dtype)

    g_2d = gate_rot.reshape(B, 17408)
    u_2d = up_rot.reshape(B, 17408)
    sL_f32 = _ensure_fp32(signs_L)
    sR_f32 = _ensure_fp32(signs_R)
    uTL_f32 = _ensure_fp32(U_p_T_L)
    uR_f32 = _ensure_fp32(U_p_R)

    # Stage 1: Dual Factor-68 inverse matmul (40 TGs per batch row)
    k_dual = _get_kernel_dual_factor68_matmul_256()
    g1, u1 = k_dual(
        inputs=[g_2d, u_2d, uTL_f32],
        output_shapes=[(B, 17408), (B, 17408)],
        output_dtypes=[mx.float32, mx.float32],
        grid=(8 * 128, 5, B),
        threadgroup=(128, 1, 1),
        template=[("T_G", g_2d.dtype), ("T_U", u_2d.dtype)],
    )

    # Stage 2: Fused FWHT-256(g) + FWHT-256(u) + SwiGLU + FWHT-256(m) (68 TGs per batch row)
    k_mid = _get_kernel_fused_fwht256_swiglu_fwht256_68()
    (m1,) = k_mid(
        inputs=[g1, u1, sL_f32, sR_f32],
        output_shapes=[(B, 17408)],
        output_dtypes=[mx.float32],
        grid=(32 * 68, B, 1),
        threadgroup=(32, 1, 1),
    )

    # Stage 3: Factor-68 forward matmul -> out_dtype (40 TGs per batch row)
    k_factor_fwd = _get_kernel_factor_matmul(68, 256, 4)
    (out_2d,) = k_factor_fwd(
        inputs=[m1, uR_f32],
        output_shapes=[(B, 17408)],
        output_dtypes=[target_dtype],
        grid=(8 * 128, 5, B),
        threadgroup=(128, 1, 1),
        template=[("T_IN", mx.float32), ("T_OUT", target_dtype)],
    )
    return out_2d.reshape(orig_shape)


# ---------------------------------------------------------------------------
# OrthogonalBasis1DMLX Class & Singleton Cache Registry
# ---------------------------------------------------------------------------

class OrthogonalBasis1DMLX:
    """1D exact orthogonal factored orthogonal Basis on Apple Silicon Metal / MLX.

    Exact mathematical twin of deterministic Coastline sign generation:
      - `signs` is sampled with `sample_sign_vector_np(d, seed)` (which internally
        derives `manual_seed = seed * 2 + 31`, matching `KroneckerBasis1D.create`).
      - `U_p = H_p / sqrt(p)` and `U_p_T = U_p.T` are pre-materialized contiguous FP32
        arrays when `p > 1`, and `None` when `p == 1` (pure Sylvester).
    """

    def __init__(self, d: int, seed: int) -> None:
        self.d: int = int(d)
        self.seed: int = int(seed)
        factored = factor_factored_ortho(self.d)
        self.p: int = int(factored[0])
        self.k: int = int(factored[1])
        self.m_pow2: int = 1 << self.k

        # `sample_sign_vector_np(d, seed)` applies `manual_seed = seed * 2 + 31` internally,
        # matching deterministic Coastline sign generation bit-for-bit.
        signs_np = np.ascontiguousarray(
            sample_sign_vector_np(self.d, self.seed), dtype=np.float32
        )
        self.signs: mx.array = mx.array(signs_np, dtype=mx.float32)
        mx.eval(self.signs)

        if self.p == 1:
            self.U_p: mx.array | None = None
            self.U_p_T: mx.array | None = None
        else:
            self.U_p, self.U_p_T = _get_factor_unitary_pair_mlx(self.p)

        # Lazily materialized (m_pow2, m_pow2) unitary Sylvester matrix for fallback/inspection
        self._U_m: mx.array | None = None

    @property
    def U_m(self) -> mx.array:
        """Cached (m_pow2, m_pow2) FP32 unitary Sylvester matrix (for fallback/inspection)."""
        if self._U_m is None:
            self._U_m = _get_sylvester_unitary_mlx(self.m_pow2)
        return self._U_m

    def apply_last(self, x: mx.array, out_dtype: mx.Dtype | None = None) -> mx.array:
        """Compute `x @ H^T` along the last dimension with internal FP32 precision."""
        target_dtype = x.dtype if out_dtype is None else out_dtype
        return _dispatch_basis_metal(
            x=x,
            p=self.p,
            k=self.k,
            signs=self.signs,
            U_mat=self.U_p,
            inverse=False,
            out_dtype=target_dtype,
        )

    def apply_last_inv(self, x: mx.array, out_dtype: mx.Dtype | None = None) -> mx.array:
        """Compute `x @ H` along the last dimension with internal FP32 precision."""
        target_dtype = x.dtype if out_dtype is None else out_dtype
        return _dispatch_basis_metal(
            x=x,
            p=self.p,
            k=self.k,
            signs=self.signs,
            U_mat=self.U_p_T,
            inverse=True,
            out_dtype=target_dtype,
        )


_Basis_REGISTRY: Dict[Tuple[int, int], OrthogonalBasis1DMLX] = {}


def get_ortho_basis(d: int, seed: int) -> OrthogonalBasis1DMLX:
    """Return cached singleton `OrthogonalBasis1DMLX` for `(d, seed)`."""
    key = (int(d), int(seed))
    basis = _Basis_REGISTRY.get(key)
    if basis is None:
        basis = OrthogonalBasis1DMLX(key[0], key[1])
        _Basis_REGISTRY[key] = basis
    return basis


__all__ = [
    "BACKBONE_SEED",
    "BACKBONE_LEFT_SEED",
    "BACKBONE_RIGHT_SEED",
    "EMBED_SEED",
    "LM_HEAD_SEED",
    "sample_sign_vector_np",
    "factor_factored_ortho",
    "build_factor_unitary_np",
    "build_sylvester_unitary_np",
    "OrthogonalBasis1DMLX",
    "get_ortho_basis",
    "fused_rmsnorm_basis_forward_5120",
    "fused_basis_inv_residual_add_5120",
    "fused_mlp_basis_swiglu_basis_17408",
]
