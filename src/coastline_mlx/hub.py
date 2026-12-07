"""Hugging Face Hub & local checkpoint resolution for Coastline MLX."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

from coastline_mlx.model import (
    CoastlineQwen38Model,
    _resolve_safetensors_path,
    load_coastline_27b_mlx,
)
from coastline_mlx.mtp import CoastlineMTPDrafter, load_coastline_mtp

DEFAULT_MODEL_ID: str = "inductiveML/Coastline-Qwen3.8-27B-1.77bit"
DEFAULT_MTP_MODEL_ID: str = "mlx-community/Qwen3.8-27B-MTP-4bit"


def resolve_model_dir(model_path_or_id: str | Path) -> Path:
    """Resolve a local model folder or download a Hugging Face repo snapshot."""
    candidate = Path(model_path_or_id).expanduser()
    if candidate.is_dir():
        return candidate.resolve()

    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(
        repo_id=str(model_path_or_id),
        allow_patterns=[
            "*.safetensors",
            "*.json",
            "*.txt",
            "*.jinja",
            "LICENSE",
            "NOTICE",
        ],
    )
    return Path(local_dir).resolve()


def resolve_weights_path(
    model_dir: str | Path,
    safetensors_path: Optional[str | Path] = None,
) -> Path:
    """Auto-detect `model.safetensors` or `coastline_*.safetensors` inside `model_dir`."""
    return _resolve_safetensors_path(Path(model_dir), safetensors_path)


def load_eos_token_ids(
    model_dir: Path,
    tokenizer: Any,
    model: CoastlineQwen38Model,
) -> Set[int]:
    """Collect all EOS / stop token IDs from generation_config, config, and tokenizer."""
    eos: Set[int] = set()
    gen_cfg = model_dir / "generation_config.json"
    if gen_cfg.is_file():
        data = json.loads(gen_cfg.read_text(encoding="utf-8"))
        raw_eos = data.get("eos_token_id")
        if isinstance(raw_eos, int):
            eos.add(raw_eos)
        elif isinstance(raw_eos, list):
            eos.update(int(x) for x in raw_eos)

    cfg_eos = model.config.eos_token_id
    if isinstance(cfg_eos, int):
        eos.add(cfg_eos)
    elif isinstance(cfg_eos, list):
        eos.update(int(x) for x in cfg_eos)

    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int):
        eos.add(tok_eos)
    return eos


def load_model_and_tokenizer(
    model_path_or_id: str | Path,
    *,
    safetensors_path: Optional[str | Path] = None,
    use_mtp: bool = True,
    mtp_model: Optional[str | Path] = None,
    repack_mode: str = "soa",
    use_dual_gemv: bool = True,
    verbose: bool = True,
) -> Tuple[
    CoastlineQwen38Model,
    Optional[CoastlineMTPDrafter],
    Any,
    Set[int],
    Dict[str, Any],
    Path,
]:
    """Resolve and load target model, optional native MTP-4bit drafter, and tokenizer."""
    from transformers import AutoTokenizer

    model_dir = resolve_model_dir(model_path_or_id)
    weights_path = resolve_weights_path(model_dir, safetensors_path)

    model, manifest = load_coastline_27b_mlx(
        model_dir,
        safetensors_path=weights_path,
        repack_mode=repack_mode,
        use_dual_gemv=use_dual_gemv,
        verbose=verbose,
    )

    drafter: Optional[CoastlineMTPDrafter] = None
    if use_mtp:
        mtp_src = mtp_model if mtp_model is not None else DEFAULT_MTP_MODEL_ID
        drafter = load_coastline_mtp(mtp_src, verbose=verbose)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    eos_ids = load_eos_token_ids(model_dir, tokenizer, model)
    return model, drafter, tokenizer, eos_ids, manifest, model_dir


__all__ = [
    "DEFAULT_MODEL_ID",
    "DEFAULT_MTP_MODEL_ID",
    "resolve_model_dir",
    "resolve_weights_path",
    "load_eos_token_ids",
    "load_model_and_tokenizer",
]
