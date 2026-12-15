"""Model weights downloader and cache resolver (`backend/weights.py`)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional
import os

from backend.config import Settings


def ensure_weights(settings: Settings) -> Optional[str]:
    """Ensures `trillium_75m_final.pt` is available locally, fetching from Hugging Face if needed."""
    if settings.weights_path and os.path.exists(settings.weights_path):
        return settings.weights_path

    cache_root = Path(settings.cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cached_candidate = cache_root / settings.hf_weights_filename
    if cached_candidate.exists() and cached_candidate.stat().st_size > 1_000_000:
        return str(cached_candidate)

    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to download Trillium weights when not cached locally."
        ) from exc

    try:
        downloaded = hf_hub_download(
            repo_id=settings.hf_repo_id,
            filename=settings.hf_weights_filename,
            token=settings.hf_token,
            local_dir=str(cache_root),
        )
        return str(downloaded)
    except Exception as exc:
        hint = (
            " Set the HF_TOKEN secret/env var with read access to "
            f"{settings.hf_repo_id}."
            if not settings.hf_token
            else ""
        )
        raise RuntimeError(f"Failed to download {settings.hf_weights_filename} from {settings.hf_repo_id}: {exc}.{hint}") from exc
