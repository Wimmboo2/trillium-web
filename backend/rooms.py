"""Private Friend Room & WebSocket Multiplayer Manager (`backend/rooms.py`).

Supports:
- 6-character collision-free room codes (omitting ambiguous characters 0/O/1/I).
- Authoritative `python-chess` move validation & turn enforcement.
- Server-authoritative monotonic clocks with increment + background timeout detection.
- Reconnect via player token, draw offers, resignations, rematches (swapping colors),
  and complete PGN emission on game end for 1-click Trillium Game Review.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
import asyncio
import io
import random
import secrets
import time

import chess
import chess.pgn
from fastapi import WebSocket

_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


@dataclass
class GameRoom:
    code: str
    created_at: float
    updated_at: float
    initial_sec: Optional[int]
    increment_sec: int
    white_name: Optional[str] = None
    black_name: Optional[str] = None
    white_token: Optional[str] = None
    black_token: Optional[str] = None
    board: chess.Board = field(default_factory=chess.Board)
    uci_moves: List[str] = field(default_factory=list)
    san_moves: List[str] = field(default_factory=list)
    status: str = "waiting"  # waiting | playing | finished
    result: str = "*"        # * | 1-0 | 0-1 | 1/2-1/2
    termination: Optional[str] = None
    white_ms: Optional[int] = None
    black_ms: Optional[int] = None
    clock_last_ts: Optional[float] = None
    draw_offer_by: Optional[str] = None
    rematch_requests: Set[str] = field(default_factory=set)
    connections: Dict[str, WebSocket] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.initial_sec is not None:
            self.white_ms = int(self.initial_sec) * 1000
            self.black_ms = int(self.initial_sec) * 1000

    def color_for_token(self, token: str) -> Optional[str]:
        if token and token == self.white_token:
            return "white"
        if token and token == self.black_token:
            return "black"
        return None

    def open_color(self) -> Optional[str]:
        if self.white_token is None:
            return "white"
        if self.black_token is None:
            return "black"
        return None

    def current_clocks_ms(self, now: Optional[float] = None) -> Tuple[Optional[int], Optional[int]]:
        if self.initial_sec is None or self.white_ms is None or self.black_ms is None:
            return None, None
        w_ms = self.white_ms
        b_ms = self.black_ms
        if self.status == "playing" and self.clock_last_ts is not None and len(self.uci_moves) >= 2:
            cur_t = time.monotonic() if now is None else now
            elapsed_ms = max(0, int(round((cur_t - self.clock_last_ts) * 1000.0)))
            if self.board.turn == chess.WHITE:
                w_ms = max(0, w_ms - elapsed_ms)
            else:
                b_ms = max(0, b_ms - elapsed_ms)
        return w_ms, b_ms

    def to_pgn(self) -> str:
        game = chess.pgn.Game()
        game.headers["Event"] = f"Trillium Friend Match ({self.code})"
        game.headers["Site"] = "Trillium Chess"
        game.headers["White"] = self.white_name or "White"
        game.headers["Black"] = self.black_name or "Black"
        game.headers["Result"] = self.result
        if self.initial_sec is not None:
            game.headers["TimeControl"] = f"{self.initial_sec}+{self.increment_sec}"
        node: chess.pgn.GameNode = game
        b = chess.Board()
        for uci in self.uci_moves:
            mv = chess.Move.from_uci(uci)
            if mv not in b.legal_moves:
                break
            b.push(mv)
            node = node.add_variation(mv)
        exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
        return game.accept(exporter)

    def snapshot_dict(self, your_color: Optional[str] = None, event_type: str = "room_state") -> Dict[str, Any]:
        w_ms, b_ms = self.current_clocks_ms()
        last_move = self.uci_moves[-1] if self.uci_moves else None
        payload: Dict[str, Any] = {
            "type": event_type,
            "room_code": self.code,
            "status": self.status,
            "fen": self.board.fen(),
            "turn": "white" if self.board.turn == chess.WHITE else "black",
            "uci_moves": list(self.uci_moves),
            "san_moves": list(self.san_moves),
            "last_move": last_move,
            "in_check": self.board.is_check(),
            "white_name": self.white_name,
            "black_name": self.black_name,
            "white_connected": "white" in self.connections,
            "black_connected": "black" in self.connections,
            "time_control": (
                {"initial_sec": self.initial_sec, "increment_sec": self.increment_sec}
                if self.initial_sec is not None
                else None
            ),
            "white_ms": w_ms,
            "black_ms": b_ms,
            "result": self.result,
            "termination": self.termination,
            "draw_offer_by": self.draw_offer_by,
            "rematch_requests": sorted(self.rematch_requests),
            "pgn": self.to_pgn() if self.status == "finished" else None,
        }
        if your_color is not None:
            payload["your_color"] = your_color
        return payload


class RoomManager:
    """Thread-safe in-memory manager for private 2-player rooms."""

    def __init__(self, room_ttl_sec: int = 7200) -> None:
        self._rooms: Dict[str, GameRoom] = {}
        self._lock = asyncio.Lock()
        self._room_ttl_sec = room_ttl_sec

    def _gen_code(self) -> str:
        for _ in range(32):
            code = "".join(random.choice(_CODE_ALPHABET) for _ in range(6))
            if code not in self._rooms:
                return code
        return secrets.token_hex(3).upper()

    async def create_room(
        self,
        player_name: str,
        side: str = "white",
        initial_sec: Optional[int] = 600,
        increment_sec: int = 3,
    ) -> Tuple[GameRoom, str, str]:
        async with self._lock:
            now = time.monotonic()
            code = self._gen_code()
            assigned = side if side in ("white", "black") else random.choice(["white", "black"])
            token = secrets.token_urlsafe(16)
            room = GameRoom(
                code=code,
                created_at=now,
                updated_at=now,
                initial_sec=initial_sec,
                increment_sec=increment_sec,
            )
            clean_name = (player_name or "Player 1").strip()[:32] or "Player 1"
            if assigned == "white":
                room.white_name = clean_name
                room.white_token = token
            else:
                room.black_name = clean_name
                room.black_token = token
            self._rooms[code] = room
            return room, assigned, token

    async def get_room(self, code: str) -> Optional[GameRoom]:
        async with self._lock:
            return self._rooms.get(code.strip().upper())

    async def join_ws(
        self,
        code: str,
        ws: WebSocket,
        token: Optional[str],
        player_name: Optional[str],
    ) -> Tuple[Optional[GameRoom], Optional[str], Optional[str], Optional[str]]:
        """Attaches a WebSocket as white/black (or rejects with an error string)."""
        async with self._lock:
            room = self._rooms.get(code.strip().upper())
            if room is None:
                return None, None, None, "Room not found or expired."

            now = time.monotonic()
            room.updated_at = now
            assigned_color: Optional[str] = None
            resolved_token: Optional[str] = None
            clean_name = (player_name or "").strip()[:32]

            if token:
                existing_color = room.color_for_token(token)
                if existing_color is not None:
                    assigned_color = existing_color
                    resolved_token = token
                    if clean_name:
                        if assigned_color == "white":
                            room.white_name = clean_name
                        else:
                            room.black_name = clean_name

            if assigned_color is None:
                open_side = room.open_color()
                if open_side is None:
                    return room, None, None, "Room already has two players."
                assigned_color = open_side
                resolved_token = secrets.token_urlsafe(16)
                fallback_name = "Player 2" if (room.white_token or room.black_token) else "Player 1"
                final_name = clean_name or fallback_name
                if assigned_color == "white":
                    room.white_token = resolved_token
                    room.white_name = final_name
                else:
                    room.black_token = resolved_token
                    room.black_name = final_name

            room.connections[assigned_color] = ws
            if room.white_token and room.black_token and room.status == "waiting":
                room.status = "playing"
                room.clock_last_ts = now
            return room, assigned_color, resolved_token, None

    async def disconnect_ws(self, code: str, color: str, ws: WebSocket) -> Optional[GameRoom]:
        async with self._lock:
            room = self._rooms.get(code.strip().upper())
            if room is None:
                return None
            if room.connections.get(color) is ws:
                room.connections.pop(color, None)
            room.updated_at = time.monotonic()
            return room

    async def handle_action(
        self, code: str, color: str, payload: Dict[str, Any]
    ) -> Tuple[Optional[GameRoom], Optional[Dict[str, Any]], Optional[str]]:
        """Processes a room WS message and returns `(room, broadcast_event_or_None, error_msg_or_None)`."""
        async with self._lock:
            room = self._rooms.get(code.strip().upper())
            if room is None:
                return None, None, "Room not found."

            now = time.monotonic()
            room.updated_at = now
            msg_type = payload.get("type")

            if msg_type == "ping":
                return room, None, None

            if msg_type == "move":
                if room.status != "playing":
                    return room, None, "Game is not currently active."
                expected_color = "white" if room.board.turn == chess.WHITE else "black"
                if color != expected_color:
                    return room, None, "Not your turn."

                # Check clock expiration before applying move
                if room.initial_sec is not None and len(room.uci_moves) >= 2:
                    w_ms, b_ms = room.current_clocks_ms(now=now)
                    room.white_ms, room.black_ms = w_ms, b_ms
                    if (expected_color == "white" and (w_ms or 0) <= 0) or (
                        expected_color == "black" and (b_ms or 0) <= 0
                    ):
                        room.status = "finished"
                        room.result = "0-1" if expected_color == "white" else "1-0"
                        room.termination = f"{expected_color} ran out of time"
                        return room, room.snapshot_dict(event_type="game_over"), None

                uci = str(payload.get("uci", "")).strip().lower()
                try:
                    mv = chess.Move.from_uci(uci)
                except ValueError:
                    return room, None, f"Invalid UCI move: {uci}"
                if mv not in room.board.legal_moves:
                    return room, None, f"Illegal move: {uci}"

                # Deduct elapsed time + add increment once both sides have moved
                if room.initial_sec is not None:
                    if len(room.uci_moves) >= 2 and room.clock_last_ts is not None:
                        elapsed_ms = max(0, int(round((now - room.clock_last_ts) * 1000.0)))
                        inc_ms = room.increment_sec * 1000
                        if expected_color == "white":
                            room.white_ms = max(0, (room.white_ms or 0) - elapsed_ms) + inc_ms
                        else:
                            room.black_ms = max(0, (room.black_ms or 0) - elapsed_ms) + inc_ms
                    room.clock_last_ts = now

                san = room.board.san(mv)
                room.board.push(mv)
                room.uci_moves.append(mv.uci())
                room.san_moves.append(san)
                room.draw_offer_by = None

                if room.board.is_game_over(claim_draw=True):
                    room.status = "finished"
                    room.result = room.board.result(claim_draw=True)
                    if room.board.is_checkmate():
                        winner = "White" if room.board.turn == chess.BLACK else "Black"
                        room.termination = f"{winner} won by checkmate"
                    elif room.board.is_stalemate():
                        room.termination = "Draw by stalemate"
                    elif room.board.is_insufficient_material():
                        room.termination = "Draw by insufficient material"
                    elif room.board.can_claim_threefold_repetition():
                        room.termination = "Draw by repetition"
                    else:
                        room.termination = "Draw by 50-move rule"
                    return room, room.snapshot_dict(event_type="game_over"), None

                return room, {**room.snapshot_dict(event_type="move_made"), "move_uci": mv.uci(), "san": san}, None

            if msg_type == "resign":
                if room.status != "playing":
                    return room, None, "Game is already finished."
                room.status = "finished"
                room.result = "0-1" if color == "white" else "1-0"
                winner = "Black" if color == "white" else "White"
                room.termination = f"{winner} won by resignation"
                return room, room.snapshot_dict(event_type="game_over"), None

            if msg_type == "offer_draw":
                if room.status != "playing":
                    return room, None, "Game is not active."
                room.draw_offer_by = color
                return room, {**room.snapshot_dict(event_type="draw_offered"), "by": color}, None

            if msg_type == "respond_draw":
                if room.status != "playing" or room.draw_offer_by is None or room.draw_offer_by == color:
                    return room, None, "No pending draw offer from opponent."
                accept = bool(payload.get("accept", False))
                room.draw_offer_by = None
                if accept:
                    room.status = "finished"
                    room.result = "1/2-1/2"
                    room.termination = "Draw by agreement"
                    return room, room.snapshot_dict(event_type="game_over"), None
                return room, room.snapshot_dict(event_type="draw_declined"), None

            if msg_type == "request_rematch":
                if room.status != "finished":
                    return room, None, "Can only rematch after game finishes."
                room.rematch_requests.add(color)
                if len(room.rematch_requests) >= 2:
                    # Swap colors cleanly for the next game
                    room.white_name, room.black_name = room.black_name, room.white_name
                    room.white_token, room.black_token = room.black_token, room.white_token
                    w_ws = room.connections.get("white")
                    b_ws = room.connections.get("black")
                    room.connections.clear()
                    if b_ws is not None:
                        room.connections["white"] = b_ws
                    if w_ws is not None:
                        room.connections["black"] = w_ws
                    room.board = chess.Board()
                    room.uci_moves.clear()
                    room.san_moves.clear()
                    room.status = "playing"
                    room.result = "*"
                    room.termination = None
                    room.draw_offer_by = None
                    room.rematch_requests.clear()
                    if room.initial_sec is not None:
                        room.white_ms = int(room.initial_sec) * 1000
                        room.black_ms = int(room.initial_sec) * 1000
                    room.clock_last_ts = now
                    return room, room.snapshot_dict(event_type="rematch_started"), None
                return room, room.snapshot_dict(event_type="rematch_requested"), None

            return room, None, f"Unsupported action: {msg_type}"

    async def tick_clocks_and_cleanup(self) -> List[GameRoom]:
        """Periodic maintenance: checks clock flags on active games and removes stale rooms."""
        expired_games: List[GameRoom] = []
        async with self._lock:
            now = time.monotonic()
            stale_codes: List[str] = []
            for code, room in self._rooms.items():
                if (now - room.updated_at) > self._room_ttl_sec and not room.connections:
                    stale_codes.append(code)
                    continue
                if room.status == "playing" and room.initial_sec is not None and len(room.uci_moves) >= 2:
                    w_ms, b_ms = room.current_clocks_ms(now=now)
                    if (w_ms is not None and w_ms <= 0) or (b_ms is not None and b_ms <= 0):
                        room.white_ms, room.black_ms = w_ms, b_ms
                        loser = "white" if (w_ms or 0) <= 0 else "black"
                        room.status = "finished"
                        room.result = "0-1" if loser == "white" else "1-0"
                        room.termination = f"{'Black' if loser == 'white' else 'White'} won on time"
                        expired_games.append(room)
            for code in stale_codes:
                self._rooms.pop(code, None)
        return expired_games
