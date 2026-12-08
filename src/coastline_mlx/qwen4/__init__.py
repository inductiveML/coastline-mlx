"""Coastline MLX Qwen4-35B-A3B 2.41-bit inference runtime."""

from __future__ import annotations

from coastline_mlx.qwen4.basis import PowerOf2BasisMLX, get_qwen4_basis
from coastline_mlx.qwen4.decode import (
    embed_lookup_cquant_200_mlx,
    q4_0_engram_gather_mlx,
    repack_lane_soa_mlx,
    unpack_cquant_to_dense_mlx,
    unpack_soa_experts_batch_to_dense_mlx,
    unpack_soa_to_dense_mlx,
)
from coastline_mlx.qwen4.model import (
    CoastlineQwen4Cache,
    CoastlineQwen4Config,
    CoastlineQwen4Model,
    Qwen4Q4_0EngramTable,
    get_host_memory_gib,
    load_coastline_qwen4,
    resolve_engram_mode,
    resolve_qwen4_weight_paths,
)

__all__ = [
    "PowerOf2BasisMLX",
    "get_qwen4_basis",
    "embed_lookup_cquant_200_mlx",
    "q4_0_engram_gather_mlx",
    "repack_lane_soa_mlx",
    "unpack_cquant_to_dense_mlx",
    "unpack_soa_to_dense_mlx",
    "unpack_soa_experts_batch_to_dense_mlx",
    "CoastlineQwen4Config",
    "CoastlineQwen4Cache",
    "CoastlineQwen4Model",
    "Qwen4Q4_0EngramTable",
    "get_host_memory_gib",
    "resolve_engram_mode",
    "resolve_qwen4_weight_paths",
    "load_coastline_qwen4",
]
