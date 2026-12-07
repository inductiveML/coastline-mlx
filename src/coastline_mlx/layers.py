"""MLX QTIP quantized linear, embedding, and chunked LM head layers for Project Coastline.

Implements the exact three quantized layer families of `model.safetensors`:
  1. `CoastlineQTIPLinear`: Two-sided Paley-Kronecker rotated QTIP linear
         W_hat = H_L^T @ (diag(row_alpha) @ Q(lut)) @ H_R
     Supports skipping `H_R` (`apply_right=False`) when `x_rot` is shared across sibling
     projections from a fused RMSNorm+RHT prologue, and skipping `H_L^T` (`apply_left=False`)
     when `H_L^T` is fused into a residual-add or SwiGLU epilogue.
  2. `CoastlineQTIPEmbedding`: Row-independent `row256` 1.75 bpw QTIP embedding lookup
     (reads only 1.12 KB per token for d=5120), computing FP32 `y_rot` then FP32 RHT -> BF16
     to match the packed reference embedding bit-for-bit.
  3. `CoastlineQTIPLMHead`: Input-rotated 2.00 bpw QTIP LM head with automatic vocab-block
     chunking (`31,040` rows x 8 blocks on 248,320 vocab) for `B * T > 4` so peak temporary
     dense materialization stays < 320 MB during prefill and PPL evaluation.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from coastline_mlx.kernels.gemv import (
    build_paired_lut_200,
    build_paired_luts_175,
    qtip_linear_rot,
    qtip_lm_head_shortlist_gemv,
)
from coastline_mlx.kernels.transforms import (
    BACKBONE_LEFT_SEED,
    BACKBONE_RIGHT_SEED,
    EMBED_SEED,
    LM_HEAD_SEED,
    KroneckerRHT1DMLX,
    get_rht,
)
from coastline_mlx.kernels.decode import (
    choose_soa_group_size,
    embed_lookup_qtip_mlx,
    repack_175_soa,
    repack_175_soa_u2,
    repack_200_soa,
    repack_200_soa_u4,
    unpack_qtip_to_dense_mlx,
)


def _repack_tile16x16_weights(
    packed_raw: mx.array,
    m: int,
    n: int,
    bpw: float,
    *,
    repack_mode: str = "soa",
    use_u2_u4: bool = False,
    group_size: Optional[int] = None,
) -> Tuple[mx.array, int, bool, bool]:
    """Repack raw `tile16x16` uint8 bitstreams into coalesced SoA uint32 (or keep raw).

    Returns `(w_packed, resolved_group_size, is_repacked, is_u2_or_u4)`.
    """
    mode = (repack_mode or "raw").lower()
    if mode == "raw":
        return packed_raw, 1, False, False
    if mode not in ("soa", "soa_u2", "soa_u4", "u2", "u4"):
        raise ValueError(f"Unsupported repack_mode={repack_mode!r}; expected 'soa' or 'raw'")

    want_vec = bool(use_u2_u4 or mode in ("soa_u2", "soa_u4", "u2", "u4"))
    b_round = round(float(bpw), 3)
    gs = int(group_size) if group_size is not None else int(choose_soa_group_size(n))

    # Fused SoA GEMV/GEMM kernels require group_size == 32 (n % 512 == 0).
    # For narrow synthetic test matrices (n % 512 != 0), keep raw uint8 automatically
    # unless the caller explicitly pinned a custom group_size.
    if group_size is None and gs != 32:
        return packed_raw, 1, False, False

    if b_round == 1.750:
        fn = repack_175_soa_u2 if want_vec else repack_175_soa
    elif b_round == 2.000:
        fn = repack_200_soa_u4 if want_vec else repack_200_soa
    else:
        raise ValueError(f"Unsupported QTIP bpw={bpw} for tile16x16 repack (expected 1.75 or 2.00)")

    w_packed = fn(packed_raw, m, n, group_size=gs)
    return w_packed, int(gs), True, bool(want_vec)


def _call_qtip_linear_rot(
    x_rot: mx.array,
    w_packed: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
    group_size: int,
    is_repacked: bool,
    is_u2_or_u4: bool,
    variant: str = "auto",
    lut_p1: Optional[mx.array] = None,
    lut_p2: Optional[mx.array] = None,
) -> mx.array:
    """Invoke `qtip_linear_rot` preserving arbitrary leading batch/sequence dimensions."""
    orig_shape = x_rot.shape
    if x_rot.shape[-1] != n:
        raise ValueError(f"Expected last dim {n}, got {x_rot.shape[-1]} for shape {orig_shape}")

    if is_repacked and group_size != 32:
        # Generic SoA fallback for non-512-aligned widths with explicit group_size
        mm_dtype = x_rot.dtype if x_rot.dtype in (mx.bfloat16, mx.float16, mx.float32) else mx.float32
        q_mat = unpack_qtip_to_dense_mlx(
            w_packed,
            lut,
            m,
            n,
            bpw=bpw,
            out_dtype=mm_dtype,
            repacked_soa=True,
            group_size=group_size,
        )
        y_raw = mx.matmul(x_rot.reshape(-1, n).astype(mm_dtype), q_mat.T)
        out = (y_raw.astype(mx.float32) * row_alpha.astype(mx.float32)).astype(x_rot.dtype)
        return out.reshape(*orig_shape[:-1], m)

    out = qtip_linear_rot(
        x_rot,
        w_packed,
        lut,
        row_alpha,
        m,
        n,
        bpw,
        variant=variant,
        group_size=group_size,
        is_u2_or_u4=is_u2_or_u4,
        lut_p1=lut_p1,
        lut_p2=lut_p2,
    )
    expected_shape = (*orig_shape[:-1], m)
    if out.shape != expected_shape:
        out = out.reshape(expected_shape)
    return out


def _vocab_chunk_ranges(vocab_size: int, n_blocks: int, align_rows: int) -> List[Tuple[int, int]]:
    """Partition `[0, vocab_size)` into up to `n_blocks` tile/group-aligned slices."""
    if n_blocks <= 1 or vocab_size <= align_rows:
        return [(0, vocab_size)]
    raw_step = (vocab_size + n_blocks - 1) // n_blocks
    step = ((raw_step + align_rows - 1) // align_rows) * align_rows
    step = max(align_rows, step)
    ranges: List[Tuple[int, int]] = []
    v0 = 0
    while v0 < vocab_size:
        v1 = min(v0 + step, vocab_size)
        ranges.append((v0, v1))
        v0 = v1
    return ranges


class CoastlineQTIPLinear(nn.Module):
    """Two-sided Paley-Kronecker rotated QTIP linear projection (`1.75` or `2.00` bpw).

    Implements:
        x_rot = x @ H_R^T                           (when `apply_right=True`)
        y_rot = (x_rot @ Q(lut)^T) * row_alpha      (via `forward_rot`)
        y     = y_rot @ H_L                         (when `apply_left=True`)
    """

    def __init__(
        self,
        w_packed: mx.array,
        lut: mx.array,
        row_alpha: mx.array,
        m: int,
        n: int,
        bpw: float = 1.75,
        group_size: int = 1,
        is_repacked: bool = True,
        is_u2_or_u4: bool = False,
        rht_left: Optional[KroneckerRHT1DMLX] = None,
        rht_right: Optional[KroneckerRHT1DMLX] = None,
        *,
        left_seed: int = BACKBONE_LEFT_SEED,
        right_seed: int = BACKBONE_RIGHT_SEED,
        bias: Optional[mx.array] = None,
    ) -> None:
        super().__init__()
        self.w_packed = w_packed
        self.lut = lut.astype(mx.float16) if lut.dtype != mx.float16 else lut
        self.row_alpha = row_alpha.astype(mx.float16) if row_alpha.dtype != mx.float16 else row_alpha
        self.bias = bias

        self.m = int(m)
        self.n = int(n)
        self.bpw = float(bpw)
        self.group_size = int(group_size)
        self.is_repacked = bool(is_repacked)
        self.is_u2_or_u4 = bool(is_u2_or_u4)

        self.rht_left = rht_left if rht_left is not None else get_rht(self.m, int(left_seed))
        self.rht_right = rht_right if rht_right is not None else get_rht(self.n, int(right_seed))

        self.lut_p1: Optional[mx.array] = None
        self.lut_p2: Optional[mx.array] = None
        if (
            self.is_repacked
            and (not self.is_u2_or_u4)
            and self.group_size == 32
            and (self.n % 512) == 0
            and round(self.bpw, 3) == 1.750
        ):
            self.lut_p1, self.lut_p2 = build_paired_luts_175(self.lut)

    @classmethod
    def from_raw_packed(
        cls,
        packed_raw: mx.array,
        lut: mx.array,
        row_alpha: mx.array,
        m: int,
        n: int,
        bpw: float = 1.75,
        *,
        rht_left: Optional[KroneckerRHT1DMLX] = None,
        rht_right: Optional[KroneckerRHT1DMLX] = None,
        left_seed: int = BACKBONE_LEFT_SEED,
        right_seed: int = BACKBONE_RIGHT_SEED,
        repack_mode: str = "soa",
        use_u2_u4: bool = False,
        group_size: Optional[int] = None,
        bias: Optional[mx.array] = None,
    ) -> "CoastlineQTIPLinear":
        w_packed, gs, is_rep, is_vec = _repack_tile16x16_weights(
            packed_raw,
            m,
            n,
            bpw=bpw,
            repack_mode=repack_mode,
            use_u2_u4=use_u2_u4,
            group_size=group_size,
        )
        return cls(
            w_packed=w_packed,
            lut=lut,
            row_alpha=row_alpha,
            m=m,
            n=n,
            bpw=bpw,
            group_size=gs,
            is_repacked=is_rep,
            is_u2_or_u4=is_vec,
            rht_left=rht_left,
            rht_right=rht_right,
            left_seed=left_seed,
            right_seed=right_seed,
            bias=bias,
        )

    def forward_rot(self, x_rot: mx.array, variant: str = "auto") -> mx.array:
        """Compute only the rotated linear `(x_rot @ Q.T) * row_alpha` without RHTs."""
        return _call_qtip_linear_rot(
            x_rot,
            self.w_packed,
            self.lut,
            self.row_alpha,
            m=self.m,
            n=self.n,
            bpw=self.bpw,
            group_size=self.group_size,
            is_repacked=self.is_repacked,
            is_u2_or_u4=self.is_u2_or_u4,
            variant=variant,
            lut_p1=self.lut_p1,
            lut_p2=self.lut_p2,
        )

    def __call__(
        self,
        x: mx.array,
        apply_right: bool = True,
        apply_left: bool = True,
        variant: str = "auto",
    ) -> mx.array:
        out_dtype = x.dtype
        x_rot = self.rht_right.apply_last(x, out_dtype=out_dtype) if apply_right else x
        y_rot = self.forward_rot(x_rot, variant=variant)
        y = self.rht_left.apply_last_inv(y_rot, out_dtype=out_dtype) if apply_left else y_rot
        if self.bias is not None:
            y = y + self.bias.astype(y.dtype)
        return y


class CoastlineQTIPEmbedding(nn.Module):
    """Row-wise `row256` 1.75 bpw QTIP embedding table (zero cross-token mixing).

    Decodes ONLY requested token IDs (`1,120` bytes/token for `d=5120`) into FP32 `y_rot`,
    then applies `rht.apply_last_inv(y_rot, out_dtype=mx.bfloat16)` to match PyTorch
    `QTIPEmbeddingTrainable` bit-for-bit.
    """

    def __init__(
        self,
        packed: mx.array,
        lut: mx.array,
        row_alpha: mx.array,
        vocab_size: int,
        hidden_size: int,
        bpw: float = 1.75,
        rht: Optional[KroneckerRHT1DMLX] = None,
        *,
        seed: int = EMBED_SEED,
        out_dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        super().__init__()
        self.packed = packed
        self.lut = lut.astype(mx.float16) if lut.dtype != mx.float16 else lut
        self.row_alpha = row_alpha.astype(mx.float16) if row_alpha.dtype != mx.float16 else row_alpha
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.bpw = float(bpw)
        self.out_dtype = out_dtype
        self.rht = rht if rht is not None else get_rht(self.hidden_size, int(seed))

    def __call__(self, token_ids: mx.array) -> mx.array:
        y_rot = embed_lookup_qtip_mlx(
            self.packed,
            self.lut,
            self.row_alpha,
            token_ids,
            hidden_size=self.hidden_size,
        )
        return self.rht.apply_last_inv(y_rot, out_dtype=self.out_dtype)


class CoastlineQTIPLMHead(nn.Module):
    """Input-rotated 2.00 bpw QTIP LM head (`W_hat = diag(row_alpha) @ Q(lut) @ H_head`).

    For decode / small batches (`B * T <= 9`), invokes `qtip_linear_rot` directly (using our
    single-pass Quarter-Tile 2.00 bpw u4 kernel for `2 <= B * T <= 9` with zero dense buffer).
    For prefill / PPL evaluation (`B * T > 9`), slices vocab into `n_vocab_blocks` (default 8,
    i.e., `31,040` rows per block on 248,320 vocab) so temporary unpacked dense blocks stay
    `< 320 MB` instead of materializing `[248320, 5120]` (~2.54 GB).
    """

    def __init__(
        self,
        w_packed: mx.array,
        lut: mx.array,
        row_alpha: mx.array,
        vocab_size: int,
        hidden_size: int,
        bpw: float = 2.0,
        group_size: int = 1,
        is_repacked: bool = True,
        is_u2_or_u4: bool = False,
        rht: Optional[KroneckerRHT1DMLX] = None,
        *,
        seed: int = LM_HEAD_SEED,
        n_vocab_blocks: int = 8,
    ) -> None:
        super().__init__()
        self.w_packed = w_packed
        self.lut = lut.astype(mx.float16) if lut.dtype != mx.float16 else lut
        self.row_alpha = row_alpha.astype(mx.float16) if row_alpha.dtype != mx.float16 else row_alpha
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.bpw = float(bpw)
        self.group_size = int(group_size)
        self.is_repacked = bool(is_repacked)
        self.is_u2_or_u4 = bool(is_u2_or_u4)
        self.n_vocab_blocks = int(n_vocab_blocks)
        self.rht = rht if rht is not None else get_rht(self.hidden_size, int(seed))

        self.lut_p2: Optional[mx.array] = None
        if (
            self.is_repacked
            and self.group_size == 32
            and (self.hidden_size % 512) == 0
            and round(self.bpw, 3) == 2.000
        ):
            self.lut_p2 = build_paired_lut_200(self.lut)

    @classmethod
    def from_raw_packed(
        cls,
        packed_raw: mx.array,
        lut: mx.array,
        row_alpha: mx.array,
        vocab_size: int,
        hidden_size: int,
        bpw: float = 2.0,
        *,
        rht: Optional[KroneckerRHT1DMLX] = None,
        seed: int = LM_HEAD_SEED,
        repack_mode: str = "soa",
        use_u2_u4: bool = False,
        group_size: Optional[int] = None,
        n_vocab_blocks: int = 8,
    ) -> "CoastlineQTIPLMHead":
        # Always repack 2.00 bpw lm_head to uint4 SoA (`repack_200_soa_u4`) when n % 512 == 0
        # so V5 `qtip_gemv_v5_hyb_200` gets coalesced 128-bit `uint4` loads on M4 Max.
        eff_use_u2_u4 = bool(use_u2_u4)
        if (
            (repack_mode or "raw").lower() != "raw"
            and round(float(bpw), 3) == 2.000
            and (int(hidden_size) % 512) == 0
            and (group_size is None or int(group_size) == 32)
        ):
            eff_use_u2_u4 = True
        w_packed, gs, is_rep, is_vec = _repack_tile16x16_weights(
            packed_raw,
            vocab_size,
            hidden_size,
            bpw=bpw,
            repack_mode=repack_mode,
            use_u2_u4=eff_use_u2_u4,
            group_size=group_size,
        )
        return cls(
            w_packed=w_packed,
            lut=lut,
            row_alpha=row_alpha,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            bpw=bpw,
            group_size=gs,
            is_repacked=is_rep,
            is_u2_or_u4=is_vec,
            rht=rht,
            seed=seed,
            n_vocab_blocks=n_vocab_blocks,
        )

    def _chunk_alignment_rows(self) -> int:
        m_tiles = self.vocab_size // 16
        if not self.is_repacked:
            return 16
        axis0 = int(self.w_packed.shape[0])
        if self.group_size > 1 and axis0 == m_tiles // self.group_size:
            return 16 * self.group_size
        return 16

    def _slice_w_packed_rows(self, v0: int, v1: int) -> mx.array:
        """Slice `w_packed` along vocab rows `[v0, v1)` regardless of raw or SoA layout."""
        mt0 = v0 // 16
        mt1 = v1 // 16
        m_tiles = self.vocab_size // 16
        k_tiles = self.hidden_size // 16

        if not self.is_repacked:
            return self.w_packed[mt0 * k_tiles : mt1 * k_tiles]

        axis0 = int(self.w_packed.shape[0])
        if axis0 == m_tiles:
            return self.w_packed[mt0:mt1]
        if self.group_size > 1 and axis0 == m_tiles // self.group_size:
            return self.w_packed[mt0 // self.group_size : mt1 // self.group_size]
        if axis0 % m_tiles == 0:
            stride = axis0 // m_tiles
            return self.w_packed[mt0 * stride : mt1 * stride]
        raise ValueError(
            f"Cannot slice repacked lm_head w_packed of shape {self.w_packed.shape} "
            f"for vocab_size={self.vocab_size}, group_size={self.group_size}"
        )

    def forward_rot(self, h_rot: mx.array, variant: str = "auto") -> mx.array:
        """Compute `(h_rot @ Q.T) * row_alpha` with automatic vocab chunking for large prefill."""
        n_tok = int(math.prod(h_rot.shape[:-1]))
        small_limit = 4 if variant == "dense" else 9
        if n_tok <= small_limit or self.n_vocab_blocks <= 1:
            return _call_qtip_linear_rot(
                h_rot,
                self.w_packed,
                self.lut,
                self.row_alpha,
                m=self.vocab_size,
                n=self.hidden_size,
                bpw=self.bpw,
                group_size=self.group_size,
                is_repacked=self.is_repacked,
                is_u2_or_u4=self.is_u2_or_u4,
                variant=variant,
                lut_p2=self.lut_p2,
            )

        align = self._chunk_alignment_rows()
        ranges = _vocab_chunk_ranges(self.vocab_size, self.n_vocab_blocks, align)
        if len(ranges) == 1:
            return _call_qtip_linear_rot(
                h_rot,
                self.w_packed,
                self.lut,
                self.row_alpha,
                m=self.vocab_size,
                n=self.hidden_size,
                bpw=self.bpw,
                group_size=self.group_size,
                is_repacked=self.is_repacked,
                is_u2_or_u4=self.is_u2_or_u4,
                variant=variant,
                lut_p2=self.lut_p2,
            )

        chunks: List[mx.array] = []
        for v0, v1 in ranges:
            w_sub = self._slice_w_packed_rows(v0, v1)
            a_sub = self.row_alpha[v0:v1]
            y_sub = _call_qtip_linear_rot(
                h_rot,
                w_sub,
                self.lut,
                a_sub,
                m=v1 - v0,
                n=self.hidden_size,
                bpw=self.bpw,
                group_size=self.group_size,
                is_repacked=self.is_repacked,
                is_u2_or_u4=self.is_u2_or_u4,
                variant=variant,
                lut_p2=self.lut_p2,
            )
            chunks.append(y_sub)
        return mx.concatenate(chunks, axis=-1)

    def forward_shortlist(
        self,
        h: mx.array,
        tile_ids: mx.array,
        *,
        out_dtype: Optional[mx.Dtype] = None,
    ) -> mx.array:
        """Zero-RAM draft-only vocab shortlist projection (`B * T == 1`).

        Indexes directly into `self.w_packed` at 16-row tiles `tile_ids` (`uint32[M_active]`)
        with zero duplicated weight buffers, returning `[..., M_active * 16]` logits.
        Falls back cleanly to row-sliced full logits on small synthetic test models.
        """
        h_rot = self.rht.apply_last(h, out_dtype=h.dtype)
        orig_shape = h_rot.shape
        n_tok = int(math.prod(orig_shape[:-1]))
        out_dt = h_rot.dtype if out_dtype is None else out_dtype

        if (
            n_tok == 1
            and self.is_repacked
            and self.is_u2_or_u4
            and self.group_size == 32
            and (self.hidden_size % 512) == 0
            and round(self.bpw, 3) == 2.000
        ):
            return qtip_lm_head_shortlist_gemv(
                h_rot,
                self.w_packed,
                self.lut,
                self.row_alpha,
                tile_ids,
                out_dtype=out_dt,
            )

        # Fallback for synthetic non-u4 / narrow-K test models
        full_logits = self.forward_rot(h_rot, variant="auto")
        tids = tile_ids.reshape(-1).astype(mx.int32)
        offsets = mx.arange(16, dtype=mx.int32)
        row_ids = (tids[:, None] * 16 + offsets[None, :]).reshape(-1)
        sub = mx.take(full_logits, row_ids, axis=-1)
        return sub.astype(out_dt) if sub.dtype != out_dt else sub

    def __call__(self, h: mx.array, variant: str = "auto") -> mx.array:
        h_rot = self.rht.apply_last(h, out_dtype=h.dtype)
        return self.forward_rot(h_rot, variant=variant)


__all__ = [
    "CoastlineQTIPLinear",
    "CoastlineQTIPEmbedding",
    "CoastlineQTIPLMHead",
]
