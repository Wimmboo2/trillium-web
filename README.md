---
title: Trillium Chess
sdk: docker
app_port: 7860
pinned: false
---

# Trillium Chess

Full-stack web interface for playing and analyzing chess with **Trillium-75M**, a 77.2M-parameter Lc0-style Chessformer trained to 130,000 steps and calibrated at ~3,157 Elo against Stockfish 19.

## Features

- **Play Bot (250–3200 Elo):** Smoothly calibrated playing levels with an optional toggleable Live Eval Bar, clocks, and post-game **Game Review**.
- **Play with Friend:** Instant 6-character private rooms with shareable `?room=CODE` invite links, server-authoritative `python-chess` rules & clocks, rematches, and **Game Review with Trillium** at the end.
- **Game Review & Coach:** All 10 move classification badges (`Brilliant`, `Great Move`, `Best Move`, `Excellent`, `Good`, `Book`, `Inaccuracy`, `Mistake`, `Miss`, `Blunder`), clickable win-probability graph, destination square badges, green best-move arrows, grounded SAN explanations, ECO opening detection, and annotated `.pgn` export.
- **4-Backend Compute Switcher:**
  1. **HF Space (Default, \$0):** Always-on CPU FastAPI server + multiplayer WebSocket rooms.
  2. **Colab T4 Tunnel (`deploy/trillium_colab_gpu_backend.ipynb`):** 1-cell T4 GPU boost over `cloudflared` for full 3,157-Elo MCTS speed.
  3. **Modal Serverless GPU (`deploy/modal_backend.py`):** Pay-per-second T4/L4 GPU with zero idle cost.
  4. **Browser WebGPU / ONNX (`deploy/export_onnx.py`):** Client-side `onnxruntime-web` inference cached in IndexedDB.

## Hugging Face Space Setup

1. Create a Docker Space (`Wimmboo2/trillium-chess`).
2. Add Space Secret `HF_TOKEN` with read access to `Wimmboo2/trillium-75m` so the server automatically downloads `trillium_75m_final.pt` on boot.
3. Push this repository to the Space (or add `HF_TOKEN` in GitHub Repository Secrets for automatic sync via `.github/workflows/sync-hf-space.yml`).

## Local Development

```bash
# Backend (mock heuristic mode requires zero PyTorch weights locally)
TRILLIUM_MOCK_ENGINE=1 uvicorn backend.app:app --reload --port 7860

# Frontend
cd frontend && npm install && npm run dev
```
