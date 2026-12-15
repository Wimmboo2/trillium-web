"""Pydantic v2 request and response schemas for Trillium Chess API (`backend/schemas.py`)."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["loading", "ready", "error"]
    device: str
    precision: str
    model_step: int
    loaded: bool
    is_mock: bool = False
    default_review_mode: Literal["fast", "standard", "deep"] = "fast"
    supports_rooms: bool = True
    error: Optional[str] = None


class MultiPVLineSchema(BaseModel):
    rank: int
    move_uci: str
    move_san: str
    pv_uci: List[str]
    pv_san: List[str]
    visits: int
    wdl: List[float]
    win_pct: float
    cp: int


class MoveRequest(BaseModel):
    fen: str
    history_fens: List[str] = Field(default_factory=list)
    elo_tier: int = Field(default=1600, ge=250, le=3200)
    max_nodes: Optional[int] = Field(default=None, ge=1, le=10_000)
    time_limit_s: Optional[float] = Field(default=None, gt=0.05, le=30.0)


class MoveResponse(BaseModel):
    move_uci: str
    san: str
    eval_wdl: List[float]
    white_win_pct: float
    cp_white: int
    plies_left: float
    multipv: List[MultiPVLineSchema]
    nodes: int
    nps: int
    elapsed_ms: int


class AnalyzeRequest(BaseModel):
    fen: str
    history_fens: List[str] = Field(default_factory=list)
    num_nodes: int = Field(default=120, ge=1, le=5_000)
    multipv: int = Field(default=3, ge=1, le=6)


class OpeningInfo(BaseModel):
    eco: str
    name: str


class AnalyzeResponse(BaseModel):
    fen: str
    turn: Literal["white", "black"]
    best_move_uci: str
    best_san: str
    best_from_sq: Optional[str] = None
    best_to_sq: Optional[str] = None
    eval_wdl: List[float]
    white_win_pct: float
    cp_white: int
    plies_left: float
    nodes: int
    nps: int
    opening: Optional[OpeningInfo] = None
    multipv: List[MultiPVLineSchema]
    explanation: str
    fact_sheet: Optional[Dict[str, Any]] = None


class ReviewRequest(BaseModel):
    pgn: Optional[str] = None
    uci_moves: Optional[List[str]] = None
    start_fen: Optional[str] = None
    depth_mode: Literal["fast", "standard", "deep"] = "fast"
    explain_all_moves: bool = True


class ReviewMoveRecord(BaseModel):
    ply: int
    move_number: int
    side: Literal["white", "black"]
    uci: str
    from_sq: str
    to_sq: str
    played_san: str
    fen_before: str
    fen_after: str
    best_move_uci: str
    best_san: str
    best_from_sq: str
    best_to_sq: str
    best_pv_san: List[str]
    best_pv_uci: List[str]
    multipv: List[MultiPVLineSchema]
    eval_wdl_after_white: List[float]
    win_before_pct: float
    win_after_pct: float
    win_drop_pct: float
    white_win_after_pct: float
    cp_after_white: int
    accuracy: float
    classification: str
    explanation: Optional[str] = None
    fact_sheet: Optional[Dict[str, Any]] = None


class ReviewResponse(BaseModel):
    opening: Optional[OpeningInfo] = None
    white_name: str
    black_name: str
    result: str
    start_fen: str
    white_accuracy: float
    black_accuracy: float
    white_counts: Dict[str, int]
    black_counts: Dict[str, int]
    white_summary: str
    black_summary: str
    win_curve: List[float]
    moves: List[ReviewMoveRecord]
    annotated_pgn: str
    depth_mode: str
    nodes_per_ply: int
    elapsed_sec: float


class CreateRoomRequest(BaseModel):
    player_name: str = Field(default="Player 1", max_length=32)
    side: Literal["white", "black", "random"] = "white"
    initial_sec: Optional[int] = Field(default=600, ge=30, le=7200)
    increment_sec: int = Field(default=3, ge=0, le=120)


class TimeControlSchema(BaseModel):
    initial_sec: int
    increment_sec: int


class CreateRoomResponse(BaseModel):
    room_code: str
    player_token: str
    color: Literal["white", "black"]
    invite_path: str
    time_control: Optional[TimeControlSchema] = None


class RoomInfoResponse(BaseModel):
    exists: bool
    room_code: str
    status: Optional[Literal["waiting", "playing", "finished"]] = None
    host_name: Optional[str] = None
    guest_name: Optional[str] = None
    time_control: Optional[TimeControlSchema] = None
    open_color: Optional[Literal["white", "black"]] = None
