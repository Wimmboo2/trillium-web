"""Trillium Chess FastAPI Backend, Engine Executor, SSE Stream & WebSocket Server (`backend/app.py`)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, Optional
import asyncio
import json
import os
import threading

import chess
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.config import Settings, get_settings
from backend.rooms import GameRoom, RoomManager
from backend.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    CreateRoomRequest,
    CreateRoomResponse,
    HealthResponse,
    MoveRequest,
    MoveResponse,
    ReviewRequest,
    ReviewResponse,
    RoomInfoResponse,
    TimeControlSchema,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


class EngineHolder:
    """Thread-safe container holding the loaded Trillium engine (real or mock) and single-worker lock."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.engine: Any = None
        self.status: str = "loading"
        self.error: Optional[str] = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trillium-infer")
        self.infer_lock = asyncio.Lock()

    def load_sync(self) -> None:
        if self.settings.rooms_only:
            return
        try:
            if self.settings.mock_engine:
                from backend.engine.mcts_uci import MockTrilliumEngine

                self.engine = MockTrilliumEngine()
                self.status = "ready"
                self.error = None
                return

            try:
                import torch  # noqa: F401
                from backend.engine.mcts_uci import TrilliumMCTSEngine
            except ImportError:
                # Fallback if someone accidentally boots without PyTorch installed
                from backend.engine.mcts_uci import MockTrilliumEngine

                self.engine = MockTrilliumEngine()
                self.status = "ready"
                self.error = "PyTorch unavailable; running deterministic heuristic mock engine."
                return

            weights_path: Optional[str] = None
            if not (self.settings.onnx_path and os.path.exists(self.settings.onnx_path)):
                from backend.weights import ensure_weights

                weights_path = ensure_weights(self.settings)

            self.engine = TrilliumMCTSEngine(
                weights_path=weights_path,
                onnx_path=self.settings.onnx_path,
                allow_untrained_fallback=False,
            )
            self.status = "ready"
            self.error = None
        except Exception as exc:
            self.status = "error"
            self.error = str(exc)

    def health_payload(self) -> HealthResponse:
        if self.settings.rooms_only:
            return HealthResponse(
                status="ready",
                device="rooms-only",
                precision="none",
                model_step=130_000,
                loaded=False,
                is_mock=False,
                default_review_mode="fast",
                supports_rooms=True,
                error=None,
            )
        if self.engine is None:
            return HealthResponse(
                status=self.status if self.status in ("loading", "error") else "loading",  # type: ignore[arg-type]
                device="initializing",
                precision="pending",
                model_step=130_000,
                loaded=False,
                is_mock=self.settings.mock_engine,
                error=self.error,
            )
        is_mock = bool(getattr(self.engine, "is_mock", False))
        is_gpu = str(getattr(self.engine, "device_label", "")).startswith("cuda") and not is_mock
        return HealthResponse(
            status="ready",
            device=str(getattr(self.engine, "device_label", "cpu")),
            precision=str(getattr(self.engine, "precision_label", "cpu:float32")),
            model_step=int(getattr(self.engine, "model_step", 130_000)),
            loaded=True,
            is_mock=is_mock,
            default_review_mode="standard" if is_gpu else "fast",
            supports_rooms=True,
            error=self.error,
        )


def _require_auth(request: Request, settings: Settings) -> None:
    if not settings.api_key:
        return
    auth = request.headers.get("Authorization", "")
    expected = f"Bearer {settings.api_key}"
    if auth != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer API key.")


async def _broadcast_room_event(room: GameRoom, event_payload: Dict[str, Any]) -> None:
    dead: list[tuple[str, WebSocket]] = []
    for side, ws in list(room.connections.items()):
        msg = dict(event_payload)
        msg["your_color"] = side
        try:
            await ws.send_json(msg)
        except Exception:
            dead.append((side, ws))
    for side, ws in dead:
        if room.connections.get(side) is ws:
            room.connections.pop(side, None)


def create_app(custom_settings: Optional[Settings] = None) -> FastAPI:
    settings = custom_settings or get_settings()
    holder = EngineHolder(settings)
    rooms = RoomManager()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if not settings.rooms_only:
            if settings.mock_engine:
                holder.load_sync()
            else:
                t = threading.Thread(target=holder.load_sync, daemon=True, name="trillium-weight-loader")
                t.start()

        stop_event = asyncio.Event()

        async def _clock_loop() -> None:
            while not stop_event.is_set():
                try:
                    await asyncio.sleep(1.0)
                    expired = await rooms.tick_clocks_and_cleanup()
                    for r in expired:
                        await _broadcast_room_event(r, r.snapshot_dict(event_type="game_over"))
                except asyncio.CancelledError:
                    break
                except Exception:
                    pass

        clock_task = asyncio.create_task(_clock_loop())
        try:
            yield
        finally:
            stop_event.set()
            clock_task.cancel()
            holder.executor.shutdown(wait=False)

    app = FastAPI(title="Trillium Chess", version="1.0.0", lifespan=lifespan)
    app.state.holder = holder
    app.state.rooms = rooms
    app.state.settings = settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_ready_engine() -> Any:
        if settings.rooms_only:
            raise HTTPException(
                status_code=503,
                detail="This server runs in lightweight rooms-only mode. Select Colab T4, Modal GPU, or Browser WebGPU in Compute Settings for bot moves and Game Review.",
            )
        if holder.status == "error":
            raise HTTPException(status_code=503, detail=f"Engine failed to load: {holder.error}")
        if holder.engine is None:
            raise HTTPException(status_code=503, detail="Trillium engine is still loading weights.")
        return holder.engine

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return holder.health_payload()

    @app.post("/api/move", response_model=MoveResponse)
    async def post_move(req: MoveRequest, request: Request) -> MoveResponse:
        _require_auth(request, settings)
        engine = _get_ready_engine()
        from backend.engine.game_review import validate_strict_fen

        try:
            board = validate_strict_fen(req.fen)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if board.is_game_over():
            raise HTTPException(status_code=400, detail="Position is already game over.")

        hist_boards = []
        for hf in req.history_fens[-8:]:
            try:
                hist_boards.append(chess.Board(hf))
            except Exception:
                pass
        if not hist_boards or hist_boards[-1].fen() != board.fen():
            hist_boards.append(board.copy(stack=False))

        loop = asyncio.get_running_loop()
        async with holder.infer_lock:
            result = await loop.run_in_executor(
                holder.executor,
                lambda: engine.choose_bot_move(
                    board=board,
                    history_boards=hist_boards[-8:],
                    elo_tier=req.elo_tier,
                    max_nodes=req.max_nodes,
                    time_limit_s=req.time_limit_s,
                ),
            )
        return MoveResponse(**result)

    @app.post("/api/analyze", response_model=AnalyzeResponse)
    async def post_analyze(req: AnalyzeRequest, request: Request) -> AnalyzeResponse:
        _require_auth(request, settings)
        engine = _get_ready_engine()
        from backend.engine.game_review import analyze_position

        loop = asyncio.get_running_loop()
        try:
            async with holder.infer_lock:
                result = await loop.run_in_executor(
                    holder.executor,
                    lambda: analyze_position(
                        engine=engine,
                        fen_str=req.fen,
                        history_fens=req.history_fens,
                        num_nodes=req.num_nodes,
                        multipv=req.multipv,
                    ),
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return AnalyzeResponse(**result)

    @app.post("/api/review", response_model=ReviewResponse)
    async def post_review(req: ReviewRequest, request: Request) -> ReviewResponse:
        _require_auth(request, settings)
        engine = _get_ready_engine()
        from backend.engine.game_review import review_game

        loop = asyncio.get_running_loop()
        try:
            async with holder.infer_lock:
                result = await loop.run_in_executor(
                    holder.executor,
                    lambda: review_game(
                        engine=engine,
                        pgn_text=req.pgn,
                        uci_moves=req.uci_moves,
                        start_fen=req.start_fen,
                        depth_mode=req.depth_mode,
                        explain_all_moves=req.explain_all_moves,
                    ),
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ReviewResponse(**result)

    @app.post("/api/review/stream")
    async def post_review_stream(req: ReviewRequest, request: Request) -> StreamingResponse:
        _require_auth(request, settings)
        engine = _get_ready_engine()
        from backend.engine.game_review import review_game

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()

        def _worker() -> None:
            try:
                def _on_progress(ply: int, total: int, rec: Dict[str, Any]) -> None:
                    loop.call_soon_threadsafe(
                        queue.put_nowait,
                        {
                            "type": "progress",
                            "ply": ply,
                            "total": total,
                            "san": rec["played_san"],
                            "classification": rec["classification"],
                        },
                    )

                review_res = review_game(
                    engine=engine,
                    pgn_text=req.pgn,
                    uci_moves=req.uci_moves,
                    start_fen=req.start_fen,
                    depth_mode=req.depth_mode,
                    explain_all_moves=req.explain_all_moves,
                    progress_cb=_on_progress,
                )
                loop.call_soon_threadsafe(queue.put_nowait, {"type": "complete", "result": review_res})
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, {"type": "error", "detail": str(exc)})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        async def _sse_gen() -> AsyncGenerator[str, None]:
            async with holder.infer_lock:
                fut = loop.run_in_executor(holder.executor, _worker)
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    yield f"data: {json.dumps(item)}\n\n"
                await fut

        return StreamingResponse(_sse_gen(), media_type="text/event-stream")

    @app.post("/api/rooms", response_model=CreateRoomResponse)
    async def post_create_room(req: CreateRoomRequest) -> CreateRoomResponse:
        room, color, token = await rooms.create_room(
            player_name=req.player_name,
            side=req.side,
            initial_sec=req.initial_sec,
            increment_sec=req.increment_sec,
        )
        return CreateRoomResponse(
            room_code=room.code,
            player_token=token,
            color=color,  # type: ignore[arg-type]
            invite_path=f"/?room={room.code}",
            time_control=(
                TimeControlSchema(initial_sec=room.initial_sec, increment_sec=room.increment_sec)
                if room.initial_sec is not None
                else None
            ),
        )

    @app.get("/api/rooms/{code}", response_model=RoomInfoResponse)
    async def get_room_info(code: str) -> RoomInfoResponse:
        norm = code.strip().upper()
        room = await rooms.get_room(norm)
        if room is None:
            return RoomInfoResponse(exists=False, room_code=norm)
        host_name = room.white_name or room.black_name
        guest_name = room.black_name if room.white_name else None
        return RoomInfoResponse(
            exists=True,
            room_code=room.code,
            status=room.status,  # type: ignore[arg-type]
            host_name=host_name,
            guest_name=guest_name,
            time_control=(
                TimeControlSchema(initial_sec=room.initial_sec, increment_sec=room.increment_sec)
                if room.initial_sec is not None
                else None
            ),
            open_color=room.open_color(),  # type: ignore[arg-type]
        )

    @app.websocket("/ws/room/{code}")
    async def ws_room(ws: WebSocket, code: str) -> None:
        token = ws.query_params.get("token")
        name = ws.query_params.get("name")
        await ws.accept()
        room, color, resolved_token, err = await rooms.join_ws(code, ws, token, name)
        if err is not None or room is None or color is None or resolved_token is None:
            await ws.send_json({"type": "error", "detail": err or "Unable to join room."})
            await ws.close(code=1008)
            return

        await ws.send_json({
            **room.snapshot_dict(your_color=color),
            "type": "joined",
            "player_token": resolved_token,
        })
        await _broadcast_room_event(room, room.snapshot_dict(event_type="peer_status"))

        try:
            while True:
                raw_msg = await ws.receive_json()
                if not isinstance(raw_msg, dict):
                    continue
                cur_room, event_payload, action_err = await rooms.handle_action(code, color, raw_msg)
                if action_err is not None:
                    await ws.send_json({"type": "error", "detail": action_err})
                elif cur_room is not None and event_payload is not None:
                    await _broadcast_room_event(cur_room, event_payload)
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            cur_room = await rooms.disconnect_ws(code, color, ws)
            if cur_room is not None:
                await _broadcast_room_event(cur_room, cur_room.snapshot_dict(event_type="peer_status"))

    if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
        assets_dir = FRONTEND_DIST / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        async def spa_fallback(full_path: str):
            if full_path.startswith("api/") or full_path.startswith("ws/"):
                return JSONResponse({"detail": "Not found"}, status_code=404)
            target = FRONTEND_DIST / full_path
            if full_path and target.exists() and target.is_file():
                return FileResponse(str(target))
            return FileResponse(str(FRONTEND_DIST / "index.html"))

    return app


app = create_app()
