"""Runtime configuration for Trillium Chess backend (`backend/config.py`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import os


def _parse_bool(val: Optional[str], default: bool = False) -> bool:
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    hf_repo_id: str
    hf_weights_filename: str
    hf_token: Optional[str]
    cache_dir: str
    weights_path: Optional[str]
    onnx_path: Optional[str]
    api_key: Optional[str]
    mock_engine: bool
    allowed_origins: List[str]
    port: int
    rooms_only: bool = False


def get_settings() -> Settings:
    raw_origins = os.environ.get("ALLOWED_ORIGINS", "*").strip()
    origins = [o.strip() for o in raw_origins.split(",") if o.strip()] or ["*"]
    return Settings(
        hf_repo_id=os.environ.get("HF_REPO_ID", "Wimmboo2/trillium-75m").strip(),
        hf_weights_filename=os.environ.get("HF_WEIGHTS_FILENAME", "trillium_75m_final.pt").strip(),
        hf_token=os.environ.get("HF_TOKEN", "").strip() or None,
        cache_dir=os.environ.get("TRILLIUM_CACHE_DIR", "/tmp/trillium_cache").strip(),
        weights_path=os.environ.get("TRILLIUM_WEIGHTS_PATH", "").strip() or None,
        onnx_path=os.environ.get("TRILLIUM_ONNX_PATH", "").strip() or None,
        api_key=os.environ.get("TRILLIUM_API_KEY", "").strip() or None,
        mock_engine=_parse_bool(os.environ.get("TRILLIUM_MOCK_ENGINE"), default=False),
        allowed_origins=origins,
        port=int(os.environ.get("PORT", "7860")),
        rooms_only=_parse_bool(os.environ.get("TRILLIUM_ROOMS_ONLY"), default=False),
    )
