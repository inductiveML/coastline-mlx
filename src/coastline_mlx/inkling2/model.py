"""Native Apple Silicon MLX runtime for Coastline Inkling-2-Mini (`inkling2_loop`, 0.75-3.00 bpw).

Zero-bloat architecture:
  - Keeps all 9,216 MoE expert matrices packed in 72 contiguous zero-padding byte arenas (`moe.{l}.{p}.bits`),
    preserving the exact 5.494 GB on-disk weight footprint in unified Metal RAM (`<= 6.2 GB` active RAM
    including 4-bit DSpark speculator and 48-visit KV/conv caches).
  - Exact 48-visit looped graph (6 Prelude + 3 x 12 Core with Pass-2/3 rank-64 MessageGates and
    per-pass row scaling + 6 Coda) with 40 pre-allocated `[1024, 8, 128]` FP16 local ring buffers,
    8 dynamic global KV caches (`L5, 3xL11, 3xL17, L23`), static & dynamic 4-tap short-convs,
    exact SwiGLU `(4*tanh(g/4))*sigmoid(g)*(25*tanh(u/25))`, and exact O(1) speculative rollback.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors import safe_open

from coastline_mlx.inkling2.basis import (
    EMBED_BASIS_SEED,
    HEAD_BASIS_SEED,
    layer_basis_seeds,
    orthogonal_mix_1024,
    orthogonal_mix_2304,
    orthogonal_mix_2304_kron,
    orthogonal_mix_3072,
    sign_vector_mx,
)
from coastline_mlx.inkling2.fused import (
    dynamic_short_conv,
    fused_attnres_msggate_norm_mix2304,
    fused_inv1152_swiglu_fwd1152,
    fused_inv2304_sconv_res,
    fused_kv_inv1024_sconv_norm,
    fused_pass_messages,
    fused_qg_inv3072_clip,
    fused_rel_sink_prep,
    fused_sigmoid_topk8_router,
    fused_top8_inv2304,
    fused_top8_inv2304_sconv_res,
    gqa_online_decode,
    static_short_conv,
)
from coastline_mlx.inkling2.gemv import (
    build_expert_arena_index,
    gpu_build_dedup_csr,
    var_embed_lookup,
    var_tg8k_dense_gemv,
    var_tg8k_dense_qkvg,
    var_tg8k_moe_2d,
    var_tg8k_moe_dedup_smallb,
    var_tg8k_moe_gate_up_2d,
    var_tg8k_moe_gate_up_dedup_smallb,
    var_tg8k_moe_persistent_80tg,
    var_unpack_moe_selected,
)

DSPARK_TAP_VISITS: Tuple[int, ...] = (5, 23, 41, 48)


@dataclass
class CoastlineInkling2Config:
    hidden_size: int = 2304
    num_hidden_layers: int = 24
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    d_rel: int = 16
    rel_extent: int = 1024
    sliding_window_size: int = 1024
    sconv_kernel_size: int = 4
    n_layers_per_attn_res_block: int = 6
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    intermediate_size: int = 1152
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    route_scale: float = 8.0
    rms_norm_eps: float = 1e-6
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    log_scaling_alpha: float = 0.1
    log_scaling_n_floor: int = 8192
    final_logit_softcapping: float = 30.0
    vocab_size: int = 200064
    unpadded_vocab_size: int = 200058
    eos_token_id: int = 200006
    core_start: int = 6
    core_end: int = 18
    num_passes: int = 3
    gate_rank: int = 64
    local_layer_ids: Tuple[int, ...] = (
        0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22
    )
    embed_bpw: float = 2.25

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], embed_bpw: float = 2.25) -> "CoastlineInkling2Config":
        tc = raw.get("text_config", raw)
        lc = tc.get("loop_config", {})
        local_ids = tuple(int(x) for x in tc.get("local_layer_ids", cls.local_layer_ids))
        return cls(
            hidden_size=int(tc.get("hidden_size", 2304)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 24)),
            num_attention_heads=int(tc.get("num_attention_heads", 24)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 8)),
            head_dim=int(tc.get("head_dim", 128)),
            d_rel=int(tc.get("d_rel", 16)),
            rel_extent=int(tc.get("rel_extent", 1024)),
            sliding_window_size=int(tc.get("sliding_window_size", 1024)),
            sconv_kernel_size=int(tc.get("sconv_kernel_size", 4)),
            n_layers_per_attn_res_block=int(tc.get("n_layers_per_attn_res_block", 6)),
            n_routed_experts=int(tc.get("n_routed_experts", 128)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            intermediate_size=int(tc.get("intermediate_size", 1152)),
            mlp_gate_softcap=float(tc.get("mlp_gate_softcap", 4.0)),
            mlp_up_softcap=float(tc.get("mlp_up_softcap", 25.0)),
            route_scale=float(tc.get("route_scale", 8.0)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            qk_l2_clip_threshold=float(tc.get("qk_l2_clip_threshold", 22.627416997969522)),
            rel_l2_clip_threshold=float(tc.get("rel_l2_clip_threshold", 8.0)),
            log_scaling_alpha=float(tc.get("log_scaling_alpha", 0.1)),
            log_scaling_n_floor=int(tc.get("log_scaling_n_floor", 8192)),
            final_logit_softcapping=float(tc.get("final_logit_softcapping", 30.0)),
            vocab_size=200064,
            unpadded_vocab_size=int(tc.get("unpadded_vocab_size", 200058)),
            eos_token_id=int(raw.get("eos_token_id", tc.get("eos_token_id", 200006))),
            core_start=int(lc.get("core_start", tc.get("loop_layer_index_start", 6))),
            core_end=int(lc.get("core_end", tc.get("loop_layer_index_end", 18))),
            num_passes=int(lc.get("num_passes", tc.get("loop_num_passes", 3))),
            gate_rank=int(lc.get("gate_rank", tc.get("loop_gate_rank", 64))),
            local_layer_ids=local_ids,
            embed_bpw=float(embed_bpw),
        )

    @property
    def num_visits(self) -> int:
        return self.num_hidden_layers + (self.num_passes - 1) * (self.core_end - self.core_start)

    def is_sliding(self, layer_idx: int) -> bool:
        return layer_idx in self.local_layer_ids

    def visit_schedule(self) -> List[Tuple[int, int, int]]:
        """Returns list of `(visit_idx, layer_idx, pass_id)` for all 48 visits."""
        sched: List[Tuple[int, int, int]] = []
        for l in range(self.core_start):
            sched.append((len(sched), l, 0))
        for p in range(self.num_passes):
            for l in range(self.core_start, self.core_end):
                sched.append((len(sched), l, p))
        for l in range(self.core_end, self.num_hidden_layers):
            sched.append((len(sched), l, 0))
        return sched


# ---------------------------------------------------------------------------
# 48-Visit KV & Short-Conv Cache with Exact O(1) Speculative Rollback
# ---------------------------------------------------------------------------


class VisitKVCache:
    """Per-visit KV cache: fixed `[1024, 8, 128]` FP16 ring (local) or dynamic `[cap, 8, 128]` FP16 (global)."""

    STEP = 256

    def __init__(self, is_ring: bool, window: int = 1024, n_kv: int = 8, head_dim: int = 128):
        self.is_ring = bool(is_ring)
        self.window = int(window)
        self.n_kv = int(n_kv)
        self.head_dim = int(head_dim)
        self.offset: int = 0  # total tokens written so far
        self.ring_ptr: int = 0
        if self.is_ring:
            self.k = mx.zeros((self.window, self.n_kv, self.head_dim), dtype=mx.float16)
            self.v = mx.zeros((self.window, self.n_kv, self.head_dim), dtype=mx.float16)
        else:
            self.k = mx.zeros((self.STEP, self.n_kv, self.head_dim), dtype=mx.float16)
            self.v = mx.zeros((self.STEP, self.n_kv, self.head_dim), dtype=mx.float16)

    def append(self, k_new: mx.array, v_new: mx.array) -> Tuple[int, int, int, int]:
        """Append `[T, 8, 128]` K/V and return `(n_valid, oldest, q_start_abs, k_start_abs)`."""
        t = int(k_new.shape[0])
        k16 = k_new.astype(mx.float16)
        v16 = v_new.astype(mx.float16)
        q_start_abs = self.offset

        if self.is_ring:
            w = self.window
            if t >= w:
                self.k = k16[t - w :]
                self.v = v16[t - w :]
                self.ring_ptr = 0
                self.offset += t
            else:
                p = self.ring_ptr
                end = p + t
                if end <= w:
                    self.k[p:end] = k16
                    self.v[p:end] = v16
                else:
                    first = w - p
                    self.k[p:w] = k16[:first]
                    self.v[p:w] = v16[:first]
                    self.k[: t - first] = k16[first:]
                    self.v[: t - first] = v16[first:]
                self.ring_ptr = end & (w - 1)
                self.offset += t
            n_valid = min(self.offset, w)
            oldest = self.ring_ptr if self.offset >= w else 0
            k_start_abs = self.offset - n_valid
            return n_valid, oldest, q_start_abs, k_start_abs

        # Dynamic global cache
        need = self.offset + t
        cap = int(self.k.shape[0])
        if need > cap:
            new_cap = ((need + self.STEP - 1) // self.STEP) * self.STEP
            pad = new_cap - cap
            self.k = mx.concatenate([self.k, mx.zeros((pad, self.n_kv, self.head_dim), dtype=mx.float16)], axis=0)
            self.v = mx.concatenate([self.v, mx.zeros((pad, self.n_kv, self.head_dim), dtype=mx.float16)], axis=0)
        self.k[self.offset : need] = k16
        self.v[self.offset : need] = v16
        self.offset = need
        return self.offset, 0, q_start_abs, 0

    def fetch_chronological(self) -> Tuple[mx.array, mx.array]:
        """Return chronological `[n_valid, 8, 128]` K, V views (used by prefill)."""
        if not self.is_ring:
            return self.k[: self.offset], self.v[: self.offset]
        w = self.window
        if self.offset <= w:
            return self.k[: self.offset], self.v[: self.offset]
        p = self.ring_ptr
        if p == 0:
            return self.k, self.v
        return (
            mx.concatenate([self.k[p:], self.k[:p]], axis=0),
            mx.concatenate([self.v[p:], self.v[:p]], axis=0),
        )


class CoastlineInkling2Cache:
    """Complete 48-visit state container (40 local ring KV + 8 global KV + 48x4 short-conv states)."""

    def __init__(self, cfg: CoastlineInkling2Config):
        self.cfg = cfg
        self.schedule = cfg.visit_schedule()
        self.kv: List[VisitKVCache] = []
        self.k_conv: List[mx.array] = []
        self.v_conv: List[mx.array] = []
        self.attn_conv: List[mx.array] = []
        self.mlp_conv: List[mx.array] = []
        for _, lid, _ in self.schedule:
            self.kv.append(VisitKVCache(is_ring=cfg.is_sliding(lid), window=cfg.sliding_window_size))
            self.k_conv.append(mx.zeros((3, cfg.num_key_value_heads * cfg.head_dim), dtype=mx.float32))
            self.v_conv.append(mx.zeros((3, cfg.num_key_value_heads * cfg.head_dim), dtype=mx.float32))
            self.attn_conv.append(mx.zeros((3, cfg.hidden_size), dtype=mx.float32))
            self.mlp_conv.append(mx.zeros((3, cfg.hidden_size), dtype=mx.float32))
        self._rollback_snap: Optional[Dict[str, Any]] = None

    @property
    def offset(self) -> int:
        return self.kv[0].offset

    @property
    def state(self) -> List[mx.array]:
        arrs: List[mx.array] = []
        for kv in self.kv:
            arrs.append(kv.k)
            arrs.append(kv.v)
        arrs.extend(self.k_conv)
        arrs.extend(self.v_conv)
        arrs.extend(self.attn_conv)
        arrs.extend(self.mlp_conv)
        return arrs

    def begin_verify_snapshot(self, batch_size: int) -> None:
        """Prepare O(1) rollback state before a B-token speculative verify pass."""
        ring_backups: Dict[int, Tuple[int, mx.array, mx.array]] = {}
        for vi, kv in enumerate(self.kv):
            if kv.is_ring and (kv.offset + batch_size > kv.window):
                # Save only the B overwritten slots (tiny: <= 6 slots!)
                w = kv.window
                p = kv.ring_ptr
                end = p + batch_size
                if end <= w:
                    bk = mx.array(kv.k[p:end])
                    bv = mx.array(kv.v[p:end])
                else:
                    first = w - p
                    bk = mx.concatenate([kv.k[p:w], kv.k[: batch_size - first]], axis=0)
                    bv = mx.concatenate([kv.v[p:w], kv.v[: batch_size - first]], axis=0)
                ring_backups[vi] = (p, bk, bv)
        self._rollback_snap = {
            "batch_size": int(batch_size),
            "prev_offsets": [kv.offset for kv in self.kv],
            "prev_ptrs": [kv.ring_ptr for kv in self.kv],
            "ring_backups": ring_backups,
            # Per-visit conv histories `[3 + B, C]` populated during forward when snapshot is active
            "k_hist": [None] * len(self.kv),
            "v_hist": [None] * len(self.kv),
            "attn_hist": [None] * len(self.kv),
            "mlp_hist": [None] * len(self.kv),
        }

    def commit_verify(self, n_keep: int) -> None:
        """Commit the first `n_keep` (1 <= n_keep <= B) verified tokens and roll back the rest in O(1)."""
        snap = self._rollback_snap
        self._rollback_snap = None
        if snap is None:
            return
        b = snap["batch_size"]
        if n_keep == b:
            return
        w = self.cfg.sliding_window_size
        ring_backups = snap["ring_backups"]
        for vi, kv in enumerate(self.kv):
            prev_off = snap["prev_offsets"][vi]
            prev_ptr = snap["prev_ptrs"][vi]
            kv.offset = prev_off + n_keep
            if kv.is_ring:
                kv.ring_ptr = (prev_ptr + n_keep) & (w - 1)
                if vi in ring_backups:
                    p0, bk, bv = ring_backups[vi]
                    # Restore slots [n_keep .. b-1] that were overwritten by rejected draft tokens
                    for r in range(n_keep, b):
                        slot = (p0 + r) & (w - 1)
                        kv.k[slot] = bk[r]
                        kv.v[slot] = bv[r]
            # Exact short-conv rollback: slice [n_keep : n_keep + 3] from `[3 + B, C]` history!
            kh = snap["k_hist"][vi]
            vh = snap["v_hist"][vi]
            ah = snap["attn_hist"][vi]
            mh = snap["mlp_hist"][vi]
            if kh is not None:
                self.k_conv[vi] = kh[n_keep : n_keep + 3]
            if vh is not None:
                self.v_conv[vi] = vh[n_keep : n_keep + 3]
            if ah is not None:
                self.attn_conv[vi] = ah[n_keep : n_keep + 3]
            if mh is not None:
                self.mlp_conv[vi] = mh[n_keep : n_keep + 3]


# ---------------------------------------------------------------------------
# Packed Variable-Rate Modules
# ---------------------------------------------------------------------------


class CoastlineVariableLinear:
    """Packed 3.00 bpw dense projection (with pre-computed orthogonal basis signs)."""

    def __init__(
        self,
        bits: mx.array,
        lut: mx.array,
        row_alpha: mx.array,
        out_dim: int,
        in_dim: int,
        out_signs: Optional[mx.array] = None,
    ):
        self.bits = bits
        self.lut = lut
        self.row_alpha = row_alpha
        self.out_dim = int(out_dim)
        self.in_dim = int(in_dim)
        self.out_signs = out_signs

    def __call__(self, x_rot: mx.array, *, softcap_vocab: int = 0) -> mx.array:
        return var_tg8k_dense_gemv(
            x_rot, self.bits, self.lut, self.row_alpha,
            self.out_dim, self.in_dim, softcap_vocab=softcap_vocab,
        )

    def arrays(self) -> List[mx.array]:
        out = [self.bits, self.lut, self.row_alpha]
        if self.out_signs is not None:
            out.append(self.out_signs)
        return out


class CoastlineVariableMoEProj:
    """Contiguous zero-padding 128-expert variable-rate arena (0.75-3.00 bpw, 16-way codebook)."""

    def __init__(
        self,
        arena: mx.array,
        offsets: mx.array,
        rates: mx.array,
        cids: mx.array,
        luts: mx.array,
        row_alpha: mx.array,
        pass_row_alpha: Optional[mx.array],
        out_dim: int,
        in_dim: int,
    ):
        self.arena = arena
        self.offsets = offsets
        self.rates = rates
        self.cids = cids
        self.luts = luts
        self.row_alpha = row_alpha
        self.pass_row_alpha = pass_row_alpha  # [2, E, M] fp16 for Core L6-17, else None
        self.out_dim = int(out_dim)
        self.in_dim = int(in_dim)

    def _pa(self, pass_id: int) -> Optional[mx.array]:
        if self.pass_row_alpha is not None and pass_id > 0:
            return self.pass_row_alpha[pass_id - 1]
        return None

    def forward_b1(
        self,
        x_rot: mx.array,
        indices: mx.array,
        pass_id: int,
        *,
        shared_x: bool,
        persistent_80tg: bool = False,
    ) -> mx.array:
        pa = self._pa(pass_id)
        if persistent_80tg:
            return var_tg8k_moe_persistent_80tg(
                x_rot, self.arena, self.offsets, self.rates, self.cids, self.luts,
                self.row_alpha, indices, self.out_dim, shared_x=shared_x, pass_alpha=pa,
            )
        return var_tg8k_moe_2d(
            x_rot, self.arena, self.offsets, self.rates, self.cids, self.luts,
            self.row_alpha, indices, self.out_dim, shared_x=shared_x, pass_alpha=pa,
        )

    def forward_smallb(
        self,
        x_rot: mx.array,
        uniq_exp: mx.array,
        route_offs: mx.array,
        sorted_rt: mx.array,
        b: int,
        pass_id: int,
        *,
        shared_x: bool,
    ) -> mx.array:
        return var_tg8k_moe_dedup_smallb(
            x_rot, self.arena, self.offsets, self.rates, self.cids, self.luts,
            self.row_alpha, uniq_exp, route_offs, sorted_rt, self.out_dim, b,
            shared_x=shared_x, pass_alpha=self._pa(pass_id),
        )

    def unpack_selected(self, exp_ids: mx.array, pass_id: int) -> mx.array:
        return var_unpack_moe_selected(
            self.arena, self.offsets, self.rates, self.cids, self.luts,
            self.row_alpha, exp_ids, self.out_dim, self.in_dim, pass_alpha=self._pa(pass_id),
        )

    def arrays(self) -> List[mx.array]:
        arrs = [self.arena, self.offsets, self.rates, self.cids, self.luts, self.row_alpha]
        if self.pass_row_alpha is not None:
            arrs.append(self.pass_row_alpha)
        return arrs


# ---------------------------------------------------------------------------
# Helpers for Exact L2 Clip / Log Scale / Prefill Banded Attention
# ---------------------------------------------------------------------------


def _l2_clip(x: mx.array, threshold: float, scale: Optional[mx.array] = None) -> mx.array:
    xf = x.astype(mx.float32)
    if scale is not None:
        xf = xf * scale.astype(mx.float32)
    norm = mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True))
    fac = mx.minimum(threshold / (norm + 1e-6), 1.0)
    return (xf * fac).astype(x.dtype)


def _log_scale(x: mx.array, positions: mx.array, alpha: float, n_floor: int) -> mx.array:
    tau = 1.0 + alpha * mx.log(mx.maximum((positions.astype(mx.float32) + 1.0) / float(n_floor), 1.0))
    return (x.astype(mx.float32) * tau[:, None, None]).astype(x.dtype)


def _prefill_sdpa_with_rel_and_sink(
    q: mx.array,           # [T, 24, 128] bf16
    k_all: mx.array,       # [S, 8, 128] fp16/bf16
    v_all: mx.array,       # [S, 8, 128] fp16/bf16
    rel_logits: mx.array,  # [T, 24, 1024] fp32
    sinks: mx.array,       # [T, 24] fp32
    q_start_abs: int,
    k_start_abs: int,
    is_sliding: bool,
    window: int,
    rel_extent: int,
) -> mx.array:
    """Exact prefill GQA with 1024-band relative position bias and per-query zero-value sink."""
    t = int(q.shape[0])
    s = int(k_all.shape[0])
    dtype = q.dtype

    # Append 1 zero K/V sink slot -> [1, 8, S+1, 128]
    zero_kv = mx.zeros((1, 8, 128), dtype=dtype)
    k_cat = mx.concatenate([k_all.astype(dtype), zero_kv], axis=0).transpose(1, 0, 2)[None, :, :, :]
    v_cat = mx.concatenate([v_all.astype(dtype), zero_kv], axis=0).transpose(1, 0, 2)[None, :, :, :]

    # Process in query chunks of 128 to bound mask RAM (<= 24 * 128 * S * 4 B)
    chunk_sz = 128
    outs: List[mx.array] = []
    k_pos = mx.arange(k_start_abs, k_start_abs + s, dtype=mx.int32)[None, :]  # [1, S]
    for q0 in range(0, t, chunk_sz):
        q1 = min(t, q0 + chunk_sz)
        qc = q1 - q0
        q_pos = mx.arange(q_start_abs + q0, q_start_abs + q1, dtype=mx.int32)[:, None]  # [qc, 1]
        dist = q_pos - k_pos  # [qc, S]

        # Banded relative position bias
        dist_clamped = mx.clip(dist, 0, rel_extent - 1)  # [qc, S]
        # rel_logits[q0:q1]: [qc, 24, 1024] -> transpose [24, qc, 1024]
        rl = rel_logits[q0:q1].transpose(1, 0, 2)  # [24, qc, 1024]
        idx = mx.broadcast_to(dist_clamped[None, :, :], (24, qc, s))
        bias = mx.take_along_axis(rl, idx, axis=-1)
        in_band = (dist >= 0) & (dist < rel_extent)
        bias = mx.where(in_band[None, :, :], bias, 0.0)

        # Causal + sliding mask
        if is_sliding:
            valid = (dist >= 0) & (dist < window)
        else:
            valid = dist >= 0
        mask = mx.where(valid[None, :, :], bias, mx.array(-1e9, dtype=mx.float32))
        sink_col = sinks[q0:q1].transpose(1, 0)[:, :, None]  # [24, qc, 1]
        mask_full = mx.concatenate([mask, sink_col], axis=-1)[None, :, :, :].astype(dtype)

        q_c = q[q0:q1].transpose(1, 0, 2)[None, :, :, :]  # [1, 24, qc, 128]
        o_c = mx.fast.scaled_dot_product_attention(q_c, k_cat, v_cat, scale=128.0 ** -0.5, mask=mask_full)
        outs.append(o_c[0].transpose(1, 0, 2).reshape(qc, 3072))
    return mx.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]


# ---------------------------------------------------------------------------
# 24-Layer / 48-Visit Inkling-2-Mini Layer & Model
# ---------------------------------------------------------------------------


class CoastlineInkling2Layer:
    def __init__(self, layer_idx: int, cfg: CoastlineInkling2Config, tensors: Dict[str, mx.array], raw_rates: Dict[str, np.ndarray]):
        self.layer_idx = int(layer_idx)
        self.cfg = cfg
        self.is_sliding = cfg.is_sliding(layer_idx)
        self.is_core = cfg.core_start <= layer_idx < cfg.core_end
        self.is_block_boundary = (layer_idx % cfg.n_layers_per_attn_res_block) == 0

        sd = layer_basis_seeds(layer_idx)
        H, I, Q_DIM, KV_DIM = cfg.hidden_size, cfg.intermediate_size, 3072, 1024

        # Basis signs & permutations
        self.attn_perm = tensors[f"attn.{layer_idx}.perm"].astype(mx.int16)
        self.moe_perm = tensors[f"moe.{layer_idx}.perm"].astype(mx.int16)
        self.attn_in_signs = sign_vector_mx(H, sd["attn_in"])
        self.moe_in_signs = sign_vector_mx(H, sd["moe_in"])
        self.moe_mid_signs = sign_vector_mx(I, sd["moe_mid"])
        self.moe_out_signs = sign_vector_mx(H, sd["moe_out"])
        self.q_out_signs = sign_vector_mx(Q_DIM, sd["q_out"])
        self.g_out_signs = sign_vector_mx(Q_DIM, sd["g_out"])
        self.k_out_signs = sign_vector_mx(KV_DIM, sd["k_out"])
        self.v_out_signs = sign_vector_mx(KV_DIM, sd["v_out"])
        self.o_in_signs = sign_vector_mx(Q_DIM, sd["o_in"])
        self.o_out_signs = sign_vector_mx(H, sd["o_out"])

        # Dense 3.00 bpw GQA projections
        self.q_proj = CoastlineVariableLinear(
            tensors[f"attn.{layer_idx}.q.bits"], tensors[f"attn.{layer_idx}.q.lut"],
            tensors[f"attn.{layer_idx}.q.row_alpha"], Q_DIM, H, self.q_out_signs,
        )
        self.g_proj = CoastlineVariableLinear(
            tensors[f"attn.{layer_idx}.g.bits"], tensors[f"attn.{layer_idx}.g.lut"],
            tensors[f"attn.{layer_idx}.g.row_alpha"], Q_DIM, H, self.g_out_signs,
        )
        self.k_proj = CoastlineVariableLinear(
            tensors[f"attn.{layer_idx}.k.bits"], tensors[f"attn.{layer_idx}.k.lut"],
            tensors[f"attn.{layer_idx}.k.row_alpha"], KV_DIM, H, self.k_out_signs,
        )
        self.v_proj = CoastlineVariableLinear(
            tensors[f"attn.{layer_idx}.v.bits"], tensors[f"attn.{layer_idx}.v.lut"],
            tensors[f"attn.{layer_idx}.v.row_alpha"], KV_DIM, H, self.v_out_signs,
        )
        self.o_proj = CoastlineVariableLinear(
            tensors[f"attn.{layer_idx}.o.bits"], tensors[f"attn.{layer_idx}.o.lut"],
            tensors[f"attn.{layer_idx}.o.row_alpha"], H, Q_DIM, self.o_out_signs,
        )

        # MoE variable-rate arenas (0 B padding!)
        for nm, (mo, ni) in (("gate", (I, H)), ("up", (I, H)), ("down", (H, I))):
            offs_np, rids_np, tot_b = build_expert_arena_index(raw_rates[nm], mo, ni)
            arena = tensors[f"moe.{layer_idx}.{nm}.bits"]
            assert int(arena.size) == tot_b, f"L{layer_idx}.{nm}: arena {arena.size} != {tot_b}"
            pa_key = f"moe.{layer_idx}.{nm}.pass_row_alpha"
            pa = tensors.get(pa_key, None)
            setattr(
                self,
                f"moe_{nm}",
                CoastlineVariableMoEProj(
                    arena=arena,
                    offsets=mx.array(offs_np, dtype=mx.uint32),
                    rates=mx.array(rids_np, dtype=mx.uint8),
                    cids=tensors[f"moe.{layer_idx}.{nm}.cid"].astype(mx.uint8),
                    luts=tensors[f"moe.{layer_idx}.{nm}.lut"],
                    row_alpha=tensors[f"moe.{layer_idx}.{nm}.row_alpha"],
                    pass_row_alpha=pa,
                    out_dim=mo,
                    in_dim=ni,
                ),
            )

        # Protected structural tensors
        p = f"p.model.layers.{layer_idx}."
        self.attention_input_query = tensors.get(p + "attention_input.query", None)
        self.mlp_input_query = tensors[p + "mlp_input.query"].astype(mx.float32)
        if self.is_sliding:
            self.input_layernorm_w = tensors[p + "input_layernorm.weight"].astype(mx.bfloat16)
            self.q_norm_w = self.k_norm_w = self.v_norm_w = self.input_layernorm_w
        else:
            self.input_layernorm_w = None
            self.q_norm_w = tensors[p + "q_input_layernorm.weight"].astype(mx.bfloat16)
            self.k_norm_w = tensors[p + "k_input_layernorm.weight"].astype(mx.bfloat16)
            self.v_norm_w = tensors[p + "v_input_layernorm.weight"].astype(mx.bfloat16)
        self.post_attention_layernorm_w = tensors[p + "post_attention_layernorm.weight"].astype(mx.bfloat16)

        # Attention metadata & short-convs
        self.q_scale = tensors[p + "self_attn.q_proj.norm.scale"].astype(mx.float32)
        self.rel_linear_w = tensors[p + "self_attn.relative_position_bias.linear.weight"].astype(mx.bfloat16)
        self.rel_scale = tensors[p + "self_attn.relative_position_bias.norm.scale"].astype(mx.float32)
        self.rel_proj = tensors[p + "self_attn.relative_position_bias.proj"].astype(mx.float32)
        self.sink_proj_w = tensors[p + "self_attn.sink_proj.weight"].astype(mx.bfloat16)

        if self.is_sliding:
            self.k_sconv_w = tensors[p + "self_attn.k_proj.sconv.conv1d.weight"].reshape(KV_DIM, 4).astype(mx.float32)
            self.v_sconv_w = tensors[p + "self_attn.v_proj.sconv.conv1d.weight"].reshape(KV_DIM, 4).astype(mx.float32)
            self.k_sconv_wproj = self.v_sconv_wproj = None
        else:
            self.k_sconv_w = tensors[p + "self_attn.k_proj.sconv.static_weight"].astype(mx.float32)
            self.k_sconv_wproj = tensors[p + "self_attn.k_proj.sconv.weight_proj.weight"].astype(mx.bfloat16)
            self.v_sconv_w = tensors[p + "self_attn.v_proj.sconv.static_weight"].astype(mx.float32)
            self.v_sconv_wproj = tensors[p + "self_attn.v_proj.sconv.weight_proj.weight"].astype(mx.bfloat16)

        self.post_attn_conv_w = tensors[p + "post_attention_convolution.conv1d.weight"].reshape(H, 4).astype(mx.float32)
        self.post_mlp_conv_w = tensors[p + "post_mlp_convolution.conv1d.weight"].reshape(H, 4).astype(mx.float32)

        # Router
        self.router_w = tensors[p + "mlp.gate.weight"].astype(mx.bfloat16)
        self.router_b = tensors[p + "mlp.gate.e_score_correction_bias"].astype(mx.float32)

        # Core rank-64 MessageGates (L6-17)
        if self.is_core:
            for gn in ("q", "k", "v", "mlp"):
                setattr(self, f"{gn}_mg_down", tensors[p + f"{gn}_message_gate.down_proj.weight"].astype(mx.bfloat16))
                setattr(self, f"{gn}_mg_forget", tensors[p + f"{gn}_message_gate.forget_gate_proj.weight"].astype(mx.bfloat16))
                setattr(self, f"{gn}_mg_gain", tensors[p + f"{gn}_message_gate.message_gate_proj.weight"].astype(mx.bfloat16))

    def arrays(self) -> List[mx.array]:
        arrs: List[mx.array] = [
            self.attn_perm, self.moe_perm,
            self.attn_in_signs, self.moe_in_signs, self.moe_mid_signs, self.moe_out_signs,
            self.q_out_signs, self.g_out_signs, self.k_out_signs, self.v_out_signs,
            self.o_in_signs, self.o_out_signs,
            self.mlp_input_query, self.post_attention_layernorm_w,
            self.q_scale, self.rel_linear_w, self.rel_scale, self.rel_proj, self.sink_proj_w,
            self.k_sconv_w, self.v_sconv_w, self.post_attn_conv_w, self.post_mlp_conv_w,
            self.router_w, self.router_b,
        ]
        if self.attention_input_query is not None:
            arrs.append(self.attention_input_query)
        if self.is_sliding:
            arrs.append(self.input_layernorm_w)
        else:
            arrs.extend([self.q_norm_w, self.k_norm_w, self.v_norm_w, self.k_sconv_wproj, self.v_sconv_wproj])
        for proj in (self.q_proj, self.g_proj, self.k_proj, self.v_proj, self.o_proj):
            arrs.extend(proj.arrays())
        for mproj in (self.moe_gate, self.moe_up, self.moe_down):
            arrs.extend(mproj.arrays())
        if self.is_core:
            for gn in ("q", "k", "v", "mlp"):
                arrs.extend([
                    getattr(self, f"{gn}_mg_down"),
                    getattr(self, f"{gn}_mg_forget"),
                    getattr(self, f"{gn}_mg_gain"),
                ])
        return arrs

    def _run_moe_down_rot(
        self,
        m_raw: mx.array,     # [T, 2304] bf16
        m_mix: mx.array,     # [T, 2304] fp32
        pass_id: int,
        *,
        persistent_80tg: bool = False,
    ) -> Tuple[mx.array, mx.array]:
        """Run MoE up to `(dn_rot [T, 8, 2304], rw [T, 8])`."""
        t = int(m_raw.shape[0])
        idx, rw = fused_sigmoid_topk8_router(m_raw, self.router_w, self.router_b)

        if t == 1:
            if persistent_80tg:
                g_rot = self.moe_gate.forward_b1(m_mix, idx, pass_id, shared_x=True, persistent_80tg=True)
                u_rot = self.moe_up.forward_b1(m_mix, idx, pass_id, shared_x=True, persistent_80tg=True)
            else:
                g_rot, u_rot = var_tg8k_moe_gate_up_2d(
                    m_mix,
                    self.moe_gate.arena, self.moe_gate.offsets, self.moe_gate.rates,
                    self.moe_gate.cids, self.moe_gate.luts, self.moe_gate.row_alpha,
                    self.moe_up.arena, self.moe_up.offsets, self.moe_up.rates,
                    self.moe_up.cids, self.moe_up.luts, self.moe_up.row_alpha,
                    idx,
                    g_pa=self.moe_gate._pa(pass_id), u_pa=self.moe_up._pa(pass_id),
                )
            mid_rot = fused_inv1152_swiglu_fwd1152(g_rot, u_rot, self.moe_mid_signs)
            dn_rot = self.moe_down.forward_b1(mid_rot, idx, pass_id, shared_x=False, persistent_80tg=persistent_80tg)
            return dn_rot, rw

        if t <= 6:
            uniq_e, r_offs, s_rt = gpu_build_dedup_csr(idx)
            g_rot, u_rot = var_tg8k_moe_gate_up_dedup_smallb(
                m_mix,
                self.moe_gate.arena, self.moe_gate.offsets, self.moe_gate.rates,
                self.moe_gate.cids, self.moe_gate.luts, self.moe_gate.row_alpha,
                self.moe_up.arena, self.moe_up.offsets, self.moe_up.rates,
                self.moe_up.cids, self.moe_up.luts, self.moe_up.row_alpha,
                uniq_e, r_offs, s_rt, t,
                g_pa=self.moe_gate._pa(pass_id), u_pa=self.moe_up._pa(pass_id),
            )
            mid_rot = fused_inv1152_swiglu_fwd1152(g_rot, u_rot, self.moe_mid_signs)
            dn_rot = self.moe_down.forward_smallb(mid_rot, uniq_e, r_offs, s_rt, t, pass_id, shared_x=False)
            return dn_rot, rw

        # Prefill (T > 6): unpack ONLY active unique experts in chunks and run matrix-unit gather_mm!
        flat_e = np.array(idx.reshape(-1), dtype=np.int32)
        order = np.argsort(flat_e, kind="stable")
        sorted_e = flat_e[order]
        uniq_e_np, inv_u = np.unique(sorted_e, return_inverse=True)
        n_u = int(uniq_e_np.shape[0])

        order_mx = mx.array(order.astype(np.uint32))
        inv_order_mx = mx.array(np.argsort(order).astype(np.uint32))
        tok_mx = order_mx // 8
        xs = m_mix.astype(mx.float16)[tok_mx][:, None, :]  # [T*8, 1, 2304]

        # Chunk active experts (<= 32 per chunk) to cap transient unpack RAM <= 170 MB (8 GB Mac friendly)
        chunk_u = 32
        dn_parts: List[mx.array] = []
        counts_u = np.bincount(inv_u, minlength=n_u)
        offs_u = np.zeros(n_u + 1, dtype=np.int64)
        np.cumsum(counts_u, out=offs_u[1:])

        for u0 in range(0, n_u, chunk_u):
            u1 = min(n_u, u0 + chunk_u)
            r0, r1 = int(offs_u[u0]), int(offs_u[u1])
            e_chunk = mx.array(uniq_e_np[u0:u1].astype(np.uint32))
            local_rhs = mx.array((inv_u[r0:r1] - u0).astype(np.uint32))
            x_c = xs[r0:r1]

            wg = self.moe_gate.unpack_selected(e_chunk, pass_id)
            gc = mx.gather_mm(x_c, wg.swapaxes(-1, -2), rhs_indices=local_rhs, sorted_indices=True)[:, 0, :].astype(mx.float32)
            del wg
            wu = self.moe_up.unpack_selected(e_chunk, pass_id)
            uc = mx.gather_mm(x_c, wu.swapaxes(-1, -2), rhs_indices=local_rhs, sorted_indices=True)[:, 0, :].astype(mx.float32)
            del wu
            mid_c = fused_inv1152_swiglu_fwd1152(gc, uc, self.moe_mid_signs).astype(mx.float16)[:, None, :]
            del gc, uc
            wd = self.moe_down.unpack_selected(e_chunk, pass_id)
            dc = mx.gather_mm(mid_c, wd.swapaxes(-1, -2), rhs_indices=local_rhs, sorted_indices=True)[:, 0, :].astype(mx.float32)
            del wd, mid_c
            dn_parts.append(dc)

        dn_sorted = mx.concatenate(dn_parts, axis=0) if len(dn_parts) > 1 else dn_parts[0]
        dn_rot = dn_sorted[inv_order_mx].reshape(t, 8, self.cfg.hidden_size)
        return dn_rot, rw

    def __call__(
        self,
        hidden: mx.array,          # [T, 2304] bf16
        blocks: List[mx.array],    # list of [T, 2304] bf16
        cache: CoastlineInkling2Cache,
        visit_idx: int,
        pass_id: int,
        *,
        messages: Optional[mx.array] = None,  # [T, 4, 2304] fp32
        persistent_80tg: bool = False,
    ) -> mx.array:
        cfg = self.cfg
        t = int(hidden.shape[0])
        block_residual = hidden

        # 1) Attention input (Block AttnRes + optional MessageGate + RMSNorm + Mix2304)
        if self.attention_input_query is None:
            # Layer 0: no AttnRes, sliding, no messages
            q_raw, q_mix = fused_attnres_msggate_norm_mix2304(
                hidden, None, self.input_layernorm_w,
                perm=self.attn_perm, signs=self.attn_in_signs,
            )
            k_raw = v_raw = q_raw
            k_mix = v_mix = q_mix
        else:
            states_attn = mx.stack([*blocks, hidden], axis=0)  # [n_blk, T, 2304]
            if self.is_sliding:
                if messages is None:
                    q_raw, q_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query, self.input_layernorm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                    )
                    k_raw = v_raw = q_raw
                    k_mix = v_mix = q_mix
                else:
                    q_raw, q_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query, self.input_layernorm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                        msg=messages[:, 0, :], mg_down=self.q_mg_down, mg_forget=self.q_mg_forget, mg_gain=self.q_mg_gain,
                    )
                    k_raw, k_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query, self.input_layernorm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                        msg=messages[:, 1, :], mg_down=self.k_mg_down, mg_forget=self.k_mg_forget, mg_gain=self.k_mg_gain,
                    )
                    v_raw, v_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query, self.input_layernorm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                        msg=messages[:, 2, :], mg_down=self.v_mg_down, mg_forget=self.v_mg_forget, mg_gain=self.v_mg_gain,
                    )
            else:
                # Full-attention layer (L5, L11, L17, L23): 3 AttnRes queries + 3 separate layernorms
                if messages is None:
                    q_raw, q_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query[0], self.q_norm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                    )
                    k_raw, k_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query[1], self.k_norm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                    )
                    v_raw, v_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query[2], self.v_norm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                    )
                else:
                    q_raw, q_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query[0], self.q_norm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                        msg=messages[:, 0, :], mg_down=self.q_mg_down, mg_forget=self.q_mg_forget, mg_gain=self.q_mg_gain,
                    )
                    k_raw, k_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query[1], self.k_norm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                        msg=messages[:, 1, :], mg_down=self.k_mg_down, mg_forget=self.k_mg_forget, mg_gain=self.k_mg_gain,
                    )
                    v_raw, v_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query[2], self.v_norm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                        msg=messages[:, 2, :], mg_down=self.v_mg_down, mg_forget=self.v_mg_forget, mg_gain=self.v_mg_gain,
                    )

        # 2) Q, Gate, K, V 3.00 bpw projections + inverse output basis + short-conv + rel_proj/sink
        snap = cache._rollback_snap
        save_hist = snap is not None
        kv_cache = cache.kv[visit_idx]
        q_start_abs = kv_cache.offset

        if t <= 6:
            q_rot, g_rot, k_rot, v_rot = var_tg8k_dense_qkvg(
                q_mix, k_mix, v_mix,
                self.q_proj.bits, self.q_proj.lut, self.q_proj.row_alpha,
                self.g_proj.bits, self.g_proj.lut, self.g_proj.row_alpha,
                self.k_proj.bits, self.k_proj.lut, self.k_proj.row_alpha,
                self.v_proj.bits, self.v_proj.lut, self.v_proj.row_alpha,
            )
            q_h, g_lin = fused_qg_inv3072_clip(
                q_rot, g_rot, self.q_out_signs, self.g_out_signs, self.q_scale,
                is_sliding=self.is_sliding, q_start_abs=q_start_abs,
            )
            k_h, v_h, cache.k_conv[visit_idx], cache.v_conv[visit_idx], kh, vh = fused_kv_inv1024_sconv_norm(
                k_rot, v_rot, self.k_out_signs, self.v_out_signs,
                cache.k_conv[visit_idx], cache.v_conv[visit_idx],
                self.k_sconv_w, self.v_sconv_w,
                is_dynamic=not self.is_sliding,
                k_raw=k_raw, v_raw=v_raw,
                k_wproj=self.k_sconv_wproj, v_wproj=self.v_sconv_wproj,
                save_hist=save_hist,
            )
            if save_hist:
                snap["k_hist"][visit_idx] = kh
                snap["v_hist"][visit_idx] = vh
            rel_logits, sinks = fused_rel_sink_prep(
                q_raw, self.rel_linear_w, self.rel_scale, self.rel_proj, self.sink_proj_w,
                is_sliding=self.is_sliding, q_start_abs=q_start_abs,
            )
            n_valid, oldest, q_abs, k_abs = kv_cache.append(k_h, v_h)
            attn_gated = gqa_online_decode(
                q_h, kv_cache.k, kv_cache.v, rel_logits, sinks, g_lin,
                is_ring=kv_cache.is_ring, n_valid=n_valid, oldest=oldest,
                q_start_abs=q_abs, k_start_abs=k_abs,
            )
            o_in = orthogonal_mix_3072(attn_gated, self.o_in_signs, inverse=False, out_dtype=mx.float32)
            o_rot = self.o_proj(o_in)
            residual, cache.attn_conv[visit_idx], ah = fused_inv2304_sconv_res(
                o_rot, self.o_out_signs, cache.attn_conv[visit_idx], self.post_attn_conv_w,
                block_residual=None if self.is_block_boundary else block_residual,
                save_hist=save_hist,
            )
            if save_hist:
                snap["attn_hist"][visit_idx] = ah
            local_blocks = [*blocks, block_residual] if self.is_block_boundary else blocks
        else:
            q_lin = orthogonal_mix_3072(self.q_proj(q_mix), self.q_out_signs, inverse=True, out_dtype=mx.bfloat16)
            g_lin = orthogonal_mix_3072(self.g_proj(q_mix), self.g_out_signs, inverse=True, out_dtype=mx.bfloat16)
            k_lin = orthogonal_mix_1024(self.k_proj(k_mix), self.k_out_signs, inverse=True, out_dtype=mx.bfloat16)
            v_lin = orthogonal_mix_1024(self.v_proj(v_mix), self.v_out_signs, inverse=True, out_dtype=mx.bfloat16)

            if self.is_sliding:
                k_c, cache.k_conv[visit_idx] = static_short_conv(k_lin, cache.k_conv[visit_idx], self.k_sconv_w, out_bf16=True)
                v_c, cache.v_conv[visit_idx] = static_short_conv(v_lin, cache.v_conv[visit_idx], self.v_sconv_w, out_bf16=True)
            else:
                k_dyn = (k_raw @ self.k_sconv_wproj.T).astype(mx.float32)
                v_dyn = (v_raw @ self.v_sconv_wproj.T).astype(mx.float32)
                k_c, cache.k_conv[visit_idx] = dynamic_short_conv(k_lin, cache.k_conv[visit_idx], self.k_sconv_w, k_dyn)
                v_c, cache.v_conv[visit_idx] = dynamic_short_conv(v_lin, cache.v_conv[visit_idx], self.v_sconv_w, v_dyn)

            q_h = _l2_clip(q_lin.reshape(t, 24, 128), cfg.qk_l2_clip_threshold, self.q_scale)
            k_h = _l2_clip(k_c.reshape(t, 8, 128), cfg.qk_l2_clip_threshold)
            v_h = mx.fast.rms_norm(v_c.reshape(t, 8, 128).astype(mx.float32), None, cfg.rms_norm_eps).astype(mx.bfloat16)

            r_lin = (q_raw @ self.rel_linear_w.T).reshape(t, 24, cfg.d_rel)
            r_h = _l2_clip(r_lin, cfg.rel_l2_clip_threshold, self.rel_scale)
            if not self.is_sliding:
                pos = mx.arange(q_start_abs, q_start_abs + t, dtype=mx.int32)
                q_h = _log_scale(q_h, pos, cfg.log_scaling_alpha, cfg.log_scaling_n_floor)
                r_h = _log_scale(r_h, pos, cfg.log_scaling_alpha, cfg.log_scaling_n_floor)
            rel_logits = (r_h.astype(mx.float32) @ self.rel_proj)
            sinks = (q_raw @ self.sink_proj_w.T).astype(mx.float32)

            n_valid, oldest, q_abs, k_abs = kv_cache.append(k_h, v_h)
            k_chron, v_chron = kv_cache.fetch_chronological()
            attn_raw = _prefill_sdpa_with_rel_and_sink(
                q_h, k_chron, v_chron, rel_logits, sinks,
                q_abs, k_abs, self.is_sliding, cfg.sliding_window_size, cfg.rel_extent,
            )
            gate_s = mx.sigmoid(g_lin.astype(mx.float32))
            attn_gated = (attn_raw.astype(mx.float32) * gate_s).astype(mx.bfloat16)

            o_in = orthogonal_mix_3072(attn_gated, self.o_in_signs, inverse=False, out_dtype=mx.float32)
            o_out = orthogonal_mix_2304_kron(self.o_proj(o_in), self.o_out_signs, inverse=True, out_dtype=mx.bfloat16)

            if self.is_block_boundary:
                residual, cache.attn_conv[visit_idx] = static_short_conv(
                    o_out, cache.attn_conv[visit_idx], self.post_attn_conv_w, out_bf16=False,
                )
                residual = residual.astype(mx.bfloat16).astype(mx.float32)
                local_blocks = [*blocks, block_residual]
            else:
                conv_a, cache.attn_conv[visit_idx] = static_short_conv(
                    o_out, cache.attn_conv[visit_idx], self.post_attn_conv_w, out_bf16=True,
                )
                residual = block_residual.astype(mx.float32) + conv_a.astype(mx.float32)
                local_blocks = blocks

        # 3) MLP AttnRes + optional MessageGate + RMSNorm + Mix2304
        states_mlp = mx.stack([*local_blocks, residual], axis=0)
        if messages is None:
            m_raw, m_mix = fused_attnres_msggate_norm_mix2304(
                states_mlp, self.mlp_input_query, self.post_attention_layernorm_w,
                perm=self.moe_perm, signs=self.moe_in_signs,
            )
        else:
            m_raw, m_mix = fused_attnres_msggate_norm_mix2304(
                states_mlp, self.mlp_input_query, self.post_attention_layernorm_w,
                perm=self.moe_perm, signs=self.moe_in_signs,
                msg=messages[:, 3, :], mg_down=self.mlp_mg_down, mg_forget=self.mlp_mg_forget, mg_gain=self.mlp_mg_gain,
            )

        # 4) MoE + post-MLP 4-tap short-conv + residual
        dn_rot, rw = self._run_moe_down_rot(m_raw, m_mix, pass_id, persistent_80tg=persistent_80tg)
        if t <= 6:
            out_x, cache.mlp_conv[visit_idx], mh = fused_top8_inv2304_sconv_res(
                dn_rot, rw, self.moe_out_signs, cache.mlp_conv[visit_idx],
                self.post_mlp_conv_w, residual, save_hist=save_hist,
            )
            if save_hist:
                snap["mlp_hist"][visit_idx] = mh
            return out_x

        moe_out = fused_top8_inv2304(dn_rot, rw, self.moe_out_signs)
        conv_m, cache.mlp_conv[visit_idx] = static_short_conv(
            moe_out, cache.mlp_conv[visit_idx], self.post_mlp_conv_w, out_bf16=True,
        )
        return (residual + conv_m.astype(mx.float32)).astype(mx.bfloat16)


class CoastlineInkling2Model:
    """Full 24-layer / 48-visit Coastline Inkling-2-Mini MLX model (`<= 6.2 GB` active RAM)."""

    def __init__(
        self,
        cfg: CoastlineInkling2Config,
        tensors: Dict[str, mx.array],
        raw_rates: Dict[int, Dict[str, np.ndarray]],
        *,
        persistent_80tg: bool = False,
    ):
        self.config = cfg
        self.persistent_80tg = bool(persistent_80tg)
        self.schedule = cfg.visit_schedule()

        # Embedding (2.25 bpw 16-block or 1.75 bpw 8-block)
        self.embed_bits = tensors["embed.bits"]
        self.embed_luts = tensors["embed.luts"]
        self.embed_row_alpha = tensors["embed.row_alpha"]
        self.embed_row_cid = tensors["embed.row_cid"].astype(mx.uint8)
        self.embed_signs = sign_vector_mx(cfg.hidden_size, EMBED_BASIS_SEED)
        self.embed_norm_w = tensors["p.model.embed_tokens.embed_norm.weight"].astype(mx.bfloat16)

        # Final AttnRes + norm + message_input query
        self.final_input_query = tensors["p.model.final_input.query"].astype(mx.float32)
        self.final_norm_w = tensors["p.model.norm.weight"].astype(mx.bfloat16)
        self.message_query = tensors["p.model.message_input.query"].astype(mx.float32)  # [12, 4, 2304]

        # Trimmed 3.00 bpw lm_head [200,064 x 2,304]
        self.head_perm = tensors["head.perm"].astype(mx.int16)
        self.head_signs = sign_vector_mx(cfg.hidden_size, HEAD_BASIS_SEED)
        self.lm_head = CoastlineVariableLinear(
            tensors["head.bits"], tensors["head.lut"], tensors["head.row_alpha"],
            cfg.vocab_size, cfg.hidden_size, None,
        )

        # 24 physical layers
        self.layers: List[CoastlineInkling2Layer] = [
            CoastlineInkling2Layer(l, cfg, tensors, raw_rates[l])
            for l in range(cfg.num_hidden_layers)
        ]

    @property
    def state(self) -> List[mx.array]:
        arrs: List[mx.array] = [
            self.embed_bits, self.embed_luts, self.embed_row_alpha, self.embed_row_cid,
            self.embed_signs, self.embed_norm_w, self.final_input_query, self.final_norm_w,
            self.message_query, self.head_perm, self.head_signs, *self.lm_head.arrays(),
        ]
        for lyr in self.layers:
            arrs.extend(lyr.arrays())
        return arrs

    def make_cache(self) -> CoastlineInkling2Cache:
        return CoastlineInkling2Cache(self.config)

    def embed(self, input_ids: mx.array) -> mx.array:
        return var_embed_lookup(
            input_ids, self.embed_bits, self.embed_luts, self.embed_row_alpha,
            self.embed_row_cid, self.embed_signs, self.embed_norm_w,
            embed_bpw=self.config.embed_bpw,
        )

    def compute_logits(self, hidden: mx.array, *, apply_softcap: bool = True) -> mx.array:
        """Compute `[..., 200058]` logits from normalized hidden states `[..., 2304]`."""
        h_mix = orthogonal_mix_2304(hidden, self.head_signs, self.head_perm, inverse=False, out_dtype=mx.float32)
        sc_v = self.config.unpadded_vocab_size if apply_softcap else 0
        logits = self.lm_head(h_mix, softcap_vocab=sc_v)
        return logits[..., : self.config.unpadded_vocab_size]

    def _compute_pass_messages(self, prev_blocks: List[mx.array], prev_h: mx.array) -> mx.array:
        """Vectorized 48-query message AttentionResidual across all 12 core layers -> `[T, 12, 4, 2304]`."""
        t = int(prev_h.shape[0])
        if t <= 6:
            states = mx.stack([*prev_blocks, prev_h], axis=0)  # [n_s, T, 2304]
            return fused_pass_messages(states, self.message_query)
        stacked = mx.stack([*prev_blocks, prev_h], axis=-2).astype(mx.float32)  # [T, n_s, 2304]
        normed = mx.fast.rms_norm(stacked, None, self.config.rms_norm_eps)
        q_all = self.message_query.reshape(48, self.config.hidden_size)  # [48, 2304]
        scores = (q_all[None, :, :] @ normed.swapaxes(-1, -2)) * (self.config.hidden_size ** -0.5)
        w = mx.softmax(scores, axis=-1)
        out = w @ normed  # [T, 48, 2304]
        return out.reshape(t, 12, 4, self.config.hidden_size)

    def forward_hidden(
        self,
        input_ids: mx.array,
        cache: Optional[CoastlineInkling2Cache] = None,
        *,
        capture_taps: bool = False,
    ) -> Tuple[mx.array, Optional[mx.array]]:
        """Run all 48 visits, returning `(final_normed [T, 2304] bf16, taps [4, T, 2304] bf16 or None)`."""
        if cache is None:
            cache = self.make_cache()
        ids = input_ids.reshape(-1)
        x = self.embed(ids)  # [T, 2304] bf16
        cfg = self.config
        start, end = cfg.core_start, cfg.core_end

        blocks: List[mx.array] = []
        taps_dict: Dict[int, mx.array] = {}
        visit = 0

        def _run_visit(lid: int, pass_id: int, cur_x: mx.array, cur_blocks: List[mx.array], msgs: Optional[mx.array] = None):
            nonlocal visit
            if capture_taps and visit in DSPARK_TAP_VISITS:
                taps_dict[visit] = cur_x
            v_idx = visit
            visit += 1
            lyr = self.layers[lid]
            out_x = lyr(
                cur_x, cur_blocks, cache, v_idx, pass_id,
                messages=msgs, persistent_80tg=self.persistent_80tg,
            )
            if lyr.is_block_boundary:
                cur_blocks.append(cur_x)
            return out_x

        # Prelude: L0..5 (visits 0..5)
        for lid in range(start):
            x = _run_visit(lid, 0, x, blocks)

        pre_x = x
        pre_blocks = list(blocks)
        n_pre = len(pre_blocks)

        # Core Pass 1: L6..17 (visits 6..17)
        for lid in range(start, end):
            x = _run_visit(lid, 0, x, blocks)

        # Core Pass 2 & Pass 3: L6..17 (visits 18..29, 30..41)
        for pass_id in range(1, cfg.num_passes):
            prev_bs = blocks[n_pre + 1 :]
            prev_h = x
            x = pre_x
            blocks = list(pre_blocks)
            all_msgs = self._compute_pass_messages(prev_bs, prev_h)  # [T, 12, 4, 2304]
            for j, lid in enumerate(range(start, end)):
                x = _run_visit(lid, pass_id, x, blocks, msgs=all_msgs[:, j, :, :])

        # Coda: L18..23 (visits 42..47)
        for lid in range(end, cfg.num_hidden_layers):
            x = _run_visit(lid, 0, x, blocks)

        # Final Block AttnRes + Norm (visit 48)
        states_fin = mx.stack([*blocks, x], axis=0)
        h_fin, _ = fused_attnres_msggate_norm_mix2304(
            states_fin, self.final_input_query, self.final_norm_w,
        )
        if capture_taps:
            taps_dict[48] = h_fin
            taps = mx.stack([taps_dict[v] for v in DSPARK_TAP_VISITS], axis=0)  # [4, T, 2304]
            return h_fin, taps
        return h_fin, None

    def __call__(
        self,
        input_ids: mx.array,
        cache: Optional[CoastlineInkling2Cache] = None,
        *,
        last_only: bool = True,
        capture_taps: bool = False,
        apply_softcap: bool = True,
    ):
        """Standard forward: returns `[1, T_out, 200058]` logits (or `(logits, taps)` if `capture_taps`)."""
        h_fin, taps = self.forward_hidden(input_ids, cache=cache, capture_taps=capture_taps)
        h_eval = h_fin[-1:] if last_only else h_fin
        logits = self.compute_logits(h_eval, apply_softcap=apply_softcap)[None, :, :]
        if capture_taps:
            return logits, taps
        return logits


def resolve_inkling2_weight_path(model_dir: Path, safetensors_path: Optional[str | Path] = None) -> Path:
    if safetensors_path is not None:
        return Path(safetensors_path).expanduser().resolve()
    cands = [
        p for p in sorted(model_dir.glob("*.safetensors"))
        if "speculator" not in p.name.lower() and "dspark" not in p.name.lower() and "mtp" not in p.name.lower()
    ]
    if not cands:
        raise FileNotFoundError(f"No Inkling-2-Mini decoder .safetensors found in {model_dir}")
    # Pick largest safetensors (the 5.49 GB decoder)
    return max(cands, key=lambda p: p.stat().st_size)


def load_coastline_inkling2(
    model_dir: str | Path,
    *,
    safetensors_path: Optional[str | Path] = None,
    persistent_80tg: bool = False,
    verbose: bool = True,
) -> Tuple[CoastlineInkling2Model, Dict[str, Any]]:
    """Load Coastline Inkling-2-Mini zero-padding variable-rate weights into Metal RAM."""
    t0 = time.perf_counter()
    mdir = Path(model_dir).expanduser().resolve()
    wpath = resolve_inkling2_weight_path(mdir, safetensors_path)

    cfg_raw = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    with safe_open(str(wpath), framework="numpy") as sf:
        meta_raw = sf.metadata() or {}
        cl_meta = json.loads(meta_raw.get("coastline", "{}")) if "coastline" in meta_raw else {}
        embed_bpw = float(cl_meta.get("embed_bpw", 1.75))
        # Also detect 2.25 bpw from embed.bits size if metadata stripped
        if "embed_bpw" not in cl_meta and "embed.bits" in sf.keys():
            eb_bytes = int(sf.get_slice("embed.bits").get_shape()[0])
            if eb_bytes == 200064 * 9 * 72:
                embed_bpw = 2.25
        raw_rates: Dict[int, Dict[str, np.ndarray]] = {}
        for l in range(int(cfg_raw.get("text_config", cfg_raw).get("num_hidden_layers", 24))):
            raw_rates[l] = {
                nm: np.array(sf.get_tensor(f"moe.{l}.{nm}.rate"), dtype=np.uint8)
                for nm in ("gate", "up", "down")
            }

    cfg = CoastlineInkling2Config.from_dict(cfg_raw, embed_bpw=embed_bpw)
    tensors = mx.load(str(wpath))
    model = CoastlineInkling2Model(cfg, tensors, raw_rates, persistent_80tg=persistent_80tg)
    mx.eval(model.state)
    mx.synchronize()

    load_sec = time.perf_counter() - t0
    active_gb = float(mx.get_active_memory()) / 1e9 if hasattr(mx, "get_active_memory") else 0.0
    if verbose:
        print(
            f"[Coastline Inkling-2-Mini] Loaded {wpath.name} ({wpath.stat().st_size / 1e9:.3f} GB, "
            f"embed={embed_bpw:.2f} bpw) in {load_sec:.2f}s | Active Metal RAM: {active_gb:.2f} GB"
        )
    manifest = {
        "format": cl_meta.get("format", "coastline_v2_var"),
        "embed_bpw": embed_bpw,
        "weights_path": str(wpath),
        "weights_bytes": wpath.stat().st_size,
        "load_sec": round(load_sec, 3),
        "active_memory_gb": round(active_gb, 3),
    }
    return model, manifest


__all__ = [
    "CoastlineInkling2Cache",
    "CoastlineInkling2Config",
    "CoastlineInkling2Layer",
    "CoastlineInkling2Model",
    "CoastlineVariableLinear",
    "CoastlineVariableMoEProj",
    "DSPARK_TAP_VISITS",
    "VisitKVCache",
    "load_coastline_inkling2",
    "resolve_inkling2_weight_path",
]
