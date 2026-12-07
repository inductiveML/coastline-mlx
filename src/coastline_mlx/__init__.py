"""Coastline MLX — Apple Silicon sub-2-bit inference runtime & OpenAI server by inductive.ml."""

from __future__ import annotations

from coastline_mlx.hub import (
    DEFAULT_MODEL_ID,
    DEFAULT_MTP_MODEL_ID,
    load_eos_token_ids,
    load_model_and_tokenizer,
    resolve_model_dir,
    resolve_weights_path,
)
from coastline_mlx.layers import (
    CoastlineQTIPEmbedding,
    CoastlineQTIPLinear,
    CoastlineQTIPLMHead,
)
from coastline_mlx.model import (
    CoastlineDecoderLayer,
    CoastlineFullAttention,
    CoastlineGDNCache,
    CoastlineGatedDeltaNet,
    CoastlineQwen38Config,
    CoastlineQwen38Model,
    CoastlineRMSNormGated,
    CoastlineSwiGLUMLP,
    CoastlineZeroCenteredRMSNorm,
    load_coastline_27b_mlx,
    load_coastline_from_safetensors_and_config,
    rollback_hybrid_cache,
)
from coastline_mlx.mtp import (
    CoastlineMTPDrafter,
    DraftResult,
    SpeculativeStats,
    SpeculativeStep,
    StreamStep,
    build_draft_shortlist_tiles,
    exact_shortlist_rejection_step,
    load_coastline_mtp,
    sample_next_token,
    shortlist_tiles_to_row_ids,
    speculative_stream_generate,
    stream_generate_tokens,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_MODEL_ID",
    "DEFAULT_MTP_MODEL_ID",
    "resolve_model_dir",
    "resolve_weights_path",
    "load_eos_token_ids",
    "load_model_and_tokenizer",
    "CoastlineQTIPLinear",
    "CoastlineQTIPEmbedding",
    "CoastlineQTIPLMHead",
    "CoastlineQwen38Config",
    "CoastlineZeroCenteredRMSNorm",
    "CoastlineRMSNormGated",
    "CoastlineFullAttention",
    "CoastlineGDNCache",
    "CoastlineGatedDeltaNet",
    "CoastlineSwiGLUMLP",
    "CoastlineDecoderLayer",
    "CoastlineQwen38Model",
    "load_coastline_from_safetensors_and_config",
    "load_coastline_27b_mlx",
    "rollback_hybrid_cache",
    "CoastlineMTPDrafter",
    "DraftResult",
    "SpeculativeStep",
    "SpeculativeStats",
    "StreamStep",
    "sample_next_token",
    "stream_generate_tokens",
    "build_draft_shortlist_tiles",
    "shortlist_tiles_to_row_ids",
    "exact_shortlist_rejection_step",
    "load_coastline_mtp",
    "speculative_stream_generate",
]
