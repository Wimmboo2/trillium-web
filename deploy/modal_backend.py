"""Modal Serverless T4/L4 GPU Backend for Trillium Chess (`deploy/modal_backend.py`).

Deploy once:
    modal secret create trillium-secrets HF_TOKEN=<hf_read_token> TRILLIUM_API_KEY=<your_secret>
    modal deploy deploy/modal_backend.py

Paste the printed `.modal.run` URL + `TRILLIUM_API_KEY` into Compute Settings in Trillium Chess.
Scales down to $0 when idle (`scaledown_window=120`).
"""
from __future__ import annotations

from pathlib import Path
import sys
import modal

APP_NAME = "trillium-75m-gpu"
CACHE_MOUNT = "/cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App(APP_NAME)
weights_vol = modal.Volume.from_name("trillium-weights-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "fastapi>=0.115.0",
        "uvicorn[standard]>=0.30.0",
        "python-chess>=1.999",
        "numpy>=1.26.0",
        "pydantic>=2.7.0",
        "huggingface_hub>=0.25.0",
    )
    .add_local_dir(str(REPO_ROOT / "backend"), remote_path="/root/trillium/backend")
)


@app.function(
    image=image,
    gpu="T4",
    volumes={CACHE_MOUNT: weights_vol},
    secrets=[modal.Secret.from_name("trillium-secrets")],
    scaledown_window=120,
    timeout=600,
)
@modal.asgi_app()
def fastapi_app():
    import os

    sys.path.insert(0, "/root/trillium")
    os.environ.setdefault("TRILLIUM_CACHE_DIR", CACHE_MOUNT)
    os.environ.setdefault("HF_REPO_ID", "Wimmboo2/trillium-75m")
    os.environ.setdefault("HF_WEIGHTS_FILENAME", "trillium_75m_final.pt")

    from backend.app import create_app

    return create_app()
