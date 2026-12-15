"""API, Bearer auth, SSE game review streaming, and WebSocket private room tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import create_app
from backend.config import Settings
from backend.engine.game_review import CLASSIFICATION_KEYS


def _make_settings(
    api_key: str | None = None,
    mock_engine: bool = True,
    rooms_only: bool = False,
) -> Settings:
    return Settings(
        hf_repo_id="Wimmboo2/trillium-75m",
        hf_weights_filename="trillium_75m_final.pt",
        hf_token=None,
        cache_dir="/tmp/trillium_test_cache",
        weights_path=None,
        onnx_path=None,
        api_key=api_key,
        mock_engine=mock_engine,
        allowed_origins=["*"],
        port=7860,
        rooms_only=rooms_only,
    )


def test_rest_endpoints_move_analyze_and_sse_review() -> None:
    app = create_app(_make_settings())
    sample_pgn = (
        '[Event "Test"][White "Alice"][Black "Bob"][Result "1-0"]\n\n'
        "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 1-0"
    )
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        hj = h.json()
        assert hj["status"] == "ready"
        assert hj["loaded"] is True
        assert hj["supports_rooms"] is True

        for elo in (250, 1600, 3200):
            mv = client.post(
                "/api/move",
                json={
                    "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                    "elo_tier": elo,
                },
            )
            assert mv.status_code == 200
            mj = mv.json()
            assert len(mj["move_uci"]) >= 4
            assert abs(sum(mj["eval_wdl"]) - 1.0) < 0.02

        an = client.post(
            "/api/analyze",
            json={
                "fen": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
                "num_nodes": 16,
                "multipv": 3,
            },
        )
        assert an.status_code == 200
        aj = an.json()
        assert len(aj["multipv"]) >= 1
        assert len(aj["explanation"]) > 10

        with client.stream(
            "POST",
            "/api/review/stream",
            json={"pgn": sample_pgn, "depth_mode": "fast", "explain_all_moves": True},
        ) as resp:
            assert resp.status_code == 200
            events = []
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
            progress_evts = [e for e in events if e["type"] == "progress"]
            complete_evts = [e for e in events if e["type"] == "complete"]
            assert len(progress_evts) == 10
            assert len(complete_evts) == 1
            res = complete_evts[0]["result"]
            assert res["opening"]["eco"] in ("C70", "C84")
            assert set(res["white_counts"].keys()) == set(CLASSIFICATION_KEYS)
            assert set(res["black_counts"].keys()) == set(CLASSIFICATION_KEYS)
            assert len(res["moves"]) == 10
            assert res["moves"][0]["classification"] == "book"
            assert "[BOOK]" in res["annotated_pgn"]


def test_bearer_auth_protection() -> None:
    app = create_app(_make_settings(api_key="trillium-secret"))
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        r_unauth = client.post(
            "/api/move",
            json={"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"},
        )
        assert r_unauth.status_code == 401
        r_auth = client.post(
            "/api/move",
            headers={"Authorization": "Bearer trillium-secret"},
            json={"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"},
        )
        assert r_auth.status_code == 200


def test_private_room_websocket_full_match_and_rematch() -> None:
    app = create_app(_make_settings())
    with TestClient(app) as client:
        cr = client.post(
            "/api/rooms",
            json={"player_name": "Alice", "side": "white", "initial_sec": 300, "increment_sec": 2},
        )
        assert cr.status_code == 200
        room_data = cr.json()
        code = room_data["room_code"]
        token_w = room_data["player_token"]
        assert len(code) == 6
        assert room_data["color"] == "white"

        info = client.get(f"/api/rooms/{code}").json()
        assert info["exists"] is True
        assert info["status"] == "waiting"
        assert info["open_color"] == "black"

        with client.websocket_connect(f"/ws/room/{code}?token={token_w}&name=Alice") as ws_w:
            join_w = ws_w.receive_json()
            assert join_w["type"] == "joined"
            _peer_w = ws_w.receive_json()

            with client.websocket_connect(f"/ws/room/{code}?name=Bob") as ws_b:
                join_b = ws_b.receive_json()
                assert join_b["type"] == "joined"
                assert join_b["your_color"] == "black"
                assert join_b["status"] == "playing"
                _ = ws_b.receive_json()  # peer_status to b
                _ = ws_w.receive_json()  # peer_status to w

                # Out-of-turn move by Black rejected
                ws_b.send_json({"type": "move", "uci": "e7e5"})
                err_b = ws_b.receive_json()
                assert err_b["type"] == "error"

                # Legal White move e2e4
                ws_w.send_json({"type": "move", "uci": "e2e4"})
                mv_w = ws_w.receive_json()
                mv_b = ws_b.receive_json()
                assert mv_w["type"] == "move_made" and mv_w["san"] == "e4"
                assert mv_b["type"] == "move_made" and mv_b["san"] == "e4"

                # White resigns -> game_over with PGN
                ws_w.send_json({"type": "resign"})
                go_w = ws_w.receive_json()
                go_b = ws_b.receive_json()
                assert go_w["type"] == "game_over" and go_w["result"] == "0-1"
                assert "1. e4" in (go_b["pgn"] or "")

                # Both players request rematch -> colors swap cleanly
                ws_w.send_json({"type": "request_rematch"})
                _ = ws_w.receive_json()
                _ = ws_b.receive_json()
                ws_b.send_json({"type": "request_rematch"})
                rm_w = ws_w.receive_json()
                rm_b = ws_b.receive_json()
                assert rm_w["type"] == "rematch_started"
                assert rm_w["your_color"] == "black"
                assert rm_b["your_color"] == "white"
                assert rm_w["status"] == "playing"


def test_rooms_only_mode_serves_health_and_rooms_without_engine() -> None:
    app = create_app(_make_settings(mock_engine=False, rooms_only=True))
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        hj = h.json()
        assert hj["status"] == "ready"
        assert hj["device"] == "rooms-only"
        assert hj["loaded"] is False
        assert hj["supports_rooms"] is True

        for path, body in (
            ("/api/move", {"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"}),
            ("/api/analyze", {"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"}),
            ("/api/review", {"uci_moves": ["e2e4"]}),
            ("/api/review/stream", {"uci_moves": ["e2e4"]}),
        ):
            r = client.post(path, json=body)
            assert r.status_code == 503
            assert "Compute Settings" in r.json()["detail"]

        cr = client.post(
            "/api/rooms",
            json={"player_name": "Alice", "side": "white", "initial_sec": 300, "increment_sec": 2},
        )
        assert cr.status_code == 200
        code = cr.json()["room_code"]
        token_w = cr.json()["player_token"]

        info = client.get(f"/api/rooms/{code}").json()
        assert info["exists"] is True

        with client.websocket_connect(f"/ws/room/{code}?token={token_w}&name=Alice") as ws_w:
            _ = ws_w.receive_json()
            _ = ws_w.receive_json()
            with client.websocket_connect(f"/ws/room/{code}?name=Bob") as ws_b:
                _ = ws_b.receive_json()
                _ = ws_b.receive_json()
                _ = ws_w.receive_json()
                ws_w.send_json({"type": "move", "uci": "e2e4"})
                mv_w = ws_w.receive_json()
                mv_b = ws_b.receive_json()
                assert mv_w["type"] == "move_made" and mv_w["san"] == "e4"
                assert mv_b["type"] == "move_made" and mv_b["san"] == "e4"

