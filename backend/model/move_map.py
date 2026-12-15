"""Exact Leela Chess Zero 1,858-move policy mapping and 112-plane board encoder.

Matches official Lc0 `kMoveStrs` (`src/neural/encoder.cc` & `tf/policy_index.py`):
- Indices 0..1791 (1,792 moves): All valid Queen-ray and Knight-jump (from_sq, to_sq) pairs
  in ascending from_sq (a1=0..h8=63), then ascending to_sq (a1=0..h8=63) order from the
  side-to-move perspective. Per Lc0 `types.h` (`kKnight = 0`), a pawn move from rank 7 to
  rank 8 in indices 0..1791 encodes Knight underpromotion.
- Indices 1792..1857 (66 moves): Explicit 5-character promotion entries (`q`, `r`, `b` in
  exact order) across all 22 pawn promotion trajectories (`a7a8q`, `a7a8r`, `a7a8b`, ...).

Note: `test80` V6 training records use `input_format == 1` (classical 112-plane encoding,
`canonical=False`, `transform=0`, `canonical_castling=True`).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import chess

try:
    import torch
except ImportError:  # Allows pure-NumPy/mock execution without PyTorch installed
    torch = None  # type: ignore[assignment]

FILES = "abcdefgh"

# Lc0 canonical board symmetry bitflags (matches `lc0/src/chess/bitboard.h` & `encoder.cc`)
NO_TRANSFORM = 0
FLIP_TRANSFORM = 1       # Horizontal file mirror: file -> 7 - file
MIRROR_TRANSFORM = 2     # Vertical rank flip:     rank -> 7 - rank
TRANSPOSE_TRANSFORM = 4  # Anti-diagonal transpose: (rank, file) -> (7 - file, 7 - rank)


def sq_to_algebraic(sq: int) -> str:
    return FILES[sq & 7] + str((sq >> 3) + 1)


def algebraic_to_sq(name: str) -> int:
    return (ord(name[1]) - ord("1")) * 8 + (ord(name[0]) - ord("a"))


def transform_sq(sq: int, transform: int) -> int:
    """Applies Lc0 `Transform(Square, int)` dihedral symmetry (`encoder.cc` / `bitboard.cc`)."""
    file_idx = sq & 7
    rank_idx = sq >> 3
    if (transform & FLIP_TRANSFORM) != 0:
        file_idx = 7 - file_idx
    if (transform & MIRROR_TRANSFORM) != 0:
        rank_idx = 7 - rank_idx
    if (transform & TRANSPOSE_TRANSFORM) != 0:
        rank_idx = 7 - rank_idx
        file_idx = 7 - file_idx
        rank_idx, file_idx = file_idx, rank_idx
    return (rank_idx << 3) | file_idx


def inverse_transform_bits(transform: int) -> int:
    """Computes inverse dihedral transform matching `MoveFromNNIndex` in `encoder.cc`."""
    if (transform & TRANSPOSE_TRANSFORM) != 0:
        inv = TRANSPOSE_TRANSFORM
        if (transform & FLIP_TRANSFORM) != 0:
            inv |= MIRROR_TRANSFORM
        if (transform & MIRROR_TRANSFORM) != 0:
            inv |= FLIP_TRANSFORM
        return inv
    return transform


def _build_lc0_tables() -> Tuple[
    Tuple[str, ...],
    Dict[str, int],
    Any,
    Any,
    Any,
    Any,
    Any,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    moves: List[str] = []
    from_indices: List[int] = []
    to_indices: List[int] = []
    gather_indices: List[int] = []

    # 1. Standard 1,792 (from_sq, to_sq) moves (includes knight underpromotions on rank 7 -> 8)
    for f_sq in range(64):
        fr, ff = divmod(f_sq, 8)
        for t_sq in range(64):
            if t_sq == f_sq:
                continue
            tr, tf = divmod(t_sq, 8)
            dr, df = abs(tr - fr), abs(tf - ff)
            is_queen_ray = (dr == 0) or (df == 0) or (dr == df)
            is_knight_jump = (dr == 1 and df == 2) or (dr == 2 and df == 1)
            if is_queen_ray or is_knight_jump:
                moves.append(sq_to_algebraic(f_sq) + sq_to_algebraic(t_sq))
                from_indices.append(f_sq)
                to_indices.append(t_sq)
                gather_indices.append(f_sq * 64 + t_sq)

    assert len(moves) == 1792, f"Expected 1792 base moves, got {len(moves)}"

    # 2. 66 explicit pawn promotion entries (22 rank-7->rank-8 trajectories x 3 pieces: q, r, b)
    promo_from_files: List[int] = []
    promo_to_files: List[int] = []
    promo_slot = 0
    for ff in range(8):
        f_sq = 48 + ff
        for tf in (ff - 1, ff, ff + 1):
            if 0 <= tf < 8:
                t_sq = 56 + tf
                promo_from_files.append(ff)
                promo_to_files.append(tf)
                for p_char in ("q", "r", "b"):
                    moves.append(sq_to_algebraic(f_sq) + sq_to_algebraic(t_sq) + p_char)
                    from_indices.append(f_sq)
                    to_indices.append(t_sq)
                    gather_indices.append(4096 + promo_slot)
                    promo_slot += 1

    assert len(moves) == 1858, f"Expected 1858 total policy moves, got {len(moves)}"
    assert promo_slot == 66, f"Expected 66 promotion entries, got {promo_slot}"

    move_to_idx = {m: idx for idx, m in enumerate(moves)}
    assert len(move_to_idx) == 1858, "Duplicate move strings detected!"

    gather_np = np.array(gather_indices, dtype=np.int64)
    promo_from_np = np.array(promo_from_files, dtype=np.int64)
    promo_to_np = np.array(promo_to_files, dtype=np.int64)

    if torch is not None:
        return (
            tuple(moves),
            move_to_idx,
            torch.tensor(from_indices, dtype=torch.long),
            torch.tensor(to_indices, dtype=torch.long),
            torch.tensor(gather_indices, dtype=torch.long),
            torch.tensor(promo_from_files, dtype=torch.long),
            torch.tensor(promo_to_files, dtype=torch.long),
            gather_np,
            promo_from_np,
            promo_to_np,
        )

    return (
        tuple(moves),
        move_to_idx,
        None,
        None,
        None,
        None,
        None,
        gather_np,
        promo_from_np,
        promo_to_np,
    )


(
    LC0_POLICY_MOVES,
    MOVE_STR_TO_IDX,
    FROM_SQ_INDICES,
    TO_SQ_INDICES,
    POLICY_GATHER_INDICES,
    PROMO_FROM_FILES,
    PROMO_TO_FILES,
    POLICY_GATHER_INDICES_NP,
    PROMO_FROM_FILES_NP,
    PROMO_TO_FILES_NP,
) = _build_lc0_tables()

POLICY_DIM = 1858
POLICY_SIZE = 1858
PROMO_PIECE_TO_CHAR = {
    chess.QUEEN: "q",
    chess.ROOK: "r",
    chess.BISHOP: "b",
}
CHAR_TO_PROMO_PIECE = {
    "q": chess.QUEEN,
    "r": chess.ROOK,
    "b": chess.BISHOP,
}


def gather_lc0_policy_logits(
    from_to_logits: Any,
    promo_qrb_logits: Any,
    gather_idx: Optional[Any] = None,
) -> Any:
    """Gathers (B, 64, 64) from-to logits + (B, 66) or (B, 22, 3) q/r/b promotion logits -> (B, 1858)."""
    if torch is None:
        raise RuntimeError("PyTorch is required for gather_lc0_policy_logits")
    bsz = from_to_logits.shape[0]
    flat_ft = from_to_logits.reshape(bsz, 4096)
    flat_promo = promo_qrb_logits.reshape(bsz, 66)
    combined = torch.cat([flat_ft, flat_promo], dim=-1)  # (B, 4162)
    idx = POLICY_GATHER_INDICES.to(combined.device) if gather_idx is None else gather_idx
    return torch.index_select(combined, dim=-1, index=idx)


def choose_canonical_transform(board: chess.Board) -> int:
    """Matches Lc0 `ChooseTransform` for canonical input formats (e.g. `test80` format 3/4)."""
    if bool(board.castling_rights):
        return NO_TRANSFORM
    stm = board.turn
    king_sq = board.king(stm)
    if king_sq is None:
        return NO_TRANSFORM
    if stm == chess.BLACK:
        king_sq ^= 56

    transform = NO_TRANSFORM
    k_file = king_sq & 7
    k_rank = king_sq >> 3
    if k_file < 4:
        transform |= FLIP_TRANSFORM
        k_file = 7 - k_file

    if bool(board.pawns):
        return transform

    if k_rank >= 4:
        transform |= MIRROR_TRANSFORM
        k_rank = 7 - k_rank

    if (k_file + k_rank) > 7:
        transform |= TRANSPOSE_TRANSFORM
    return transform


def move_to_lc0_index(
    move: chess.Move,
    board: chess.Board,
    transform: int = 0,
    canonical_castling: bool = True,
) -> int:
    """Maps a legal `python-chess` Move to its exact Lc0 [0..1857] policy index."""
    f_sq = move.from_square
    t_sq = move.to_square

    # In Lc0 canonical/960 formats (such as test80), castling is encoded as king-captures-rook
    if canonical_castling and board.is_castling(move) and not board.chess960:
        rank_base = 0 if board.turn == chess.WHITE else 56
        if board.is_kingside_castling(move):
            t_sq = rank_base + 7
        else:
            t_sq = rank_base + 0

    if board.turn == chess.BLACK:
        f_sq ^= 56
        t_sq ^= 56

    if transform != 0:
        f_sq = transform_sq(f_sq, transform)
        t_sq = transform_sq(t_sq, transform)

    uci_key = sq_to_algebraic(f_sq) + sq_to_algebraic(t_sq)
    if move.promotion is not None and move.promotion != chess.KNIGHT:
        uci_key += PROMO_PIECE_TO_CHAR[move.promotion]

    return MOVE_STR_TO_IDX[uci_key]


def lc0_index_to_move(
    idx: int,
    board: chess.Board,
    transform: int = 0,
) -> chess.Move:
    """Inverts an Lc0 [0..1857] policy index back into a `python-chess` Move on `board`."""
    m_str = LC0_POLICY_MOVES[idx]
    f_sq = algebraic_to_sq(m_str[0:2])
    t_sq = algebraic_to_sq(m_str[2:4])

    if transform != 0:
        inv = inverse_transform_bits(transform)
        f_sq = transform_sq(f_sq, inv)
        t_sq = transform_sq(t_sq, inv)

    if board.turn == chess.BLACK:
        f_sq ^= 56
        t_sq ^= 56

    if len(m_str) == 5:
        return chess.Move(f_sq, t_sq, promotion=CHAR_TO_PROMO_PIECE[m_str[4]])

    piece = board.piece_at(f_sq)
    if piece is not None:
        # 4-char pawn move reaching back rank is Lc0's Knight underpromotion encoding
        if piece.piece_type == chess.PAWN and (t_sq >> 3) in (0, 7):
            return chess.Move(f_sq, t_sq, promotion=chess.KNIGHT)
        # Convert king-captures-rook castling back to standard UCI king destination when !chess960
        if piece.piece_type == chess.KING and not board.chess960:
            target_piece = board.piece_at(t_sq)
            if target_piece is not None and target_piece.color == board.turn and target_piece.piece_type == chess.ROOK:
                rank_base = 0 if board.turn == chess.WHITE else 56
                t_sq = (rank_base + 6) if (t_sq & 7) > (f_sq & 7) else (rank_base + 2)

    return chess.Move(f_sq, t_sq)


def legal_move_mask(
    board: chess.Board,
    transform: int = 0,
    canonical_castling: bool = True,
) -> Tuple[np.ndarray, Dict[int, chess.Move]]:
    """Returns boolean mask of shape (1858,) and {lc0_idx: chess.Move} for all legal moves."""
    mask = np.zeros(POLICY_DIM, dtype=bool)
    idx_to_move: Dict[int, chess.Move] = {}
    for mv in board.legal_moves:
        idx = move_to_lc0_index(mv, board, transform=transform, canonical_castling=canonical_castling)
        mask[idx] = True
        idx_to_move[idx] = mv
    return mask, idx_to_move


_PIECE_TYPES_ORDER = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)


def encode_board_to_planes(
    board: chess.Board,
    history_boards: Optional[Sequence[chess.Board]] = None,
    canonical: bool = False,
) -> Tuple[np.ndarray, int]:
    """Encodes a `python-chess` Board (+ optional up to 8-ply history ending in `board`)
    into an exact `(64, 112)` float32 tensor.

    Defaults to `canonical=False` matching `test80` `input_format == 1` used to train
    Trillium-75M (classical 112-plane encoding, castling planes 104..107, black-to-move
    plane 108, rule50/99 plane 109, zero plane 110, all-ones plane 111).

    Returns `(planes_64x112, transform_bits)`.
    """
    planes = np.zeros((64, 112), dtype=np.float32)
    stm = board.turn
    flip_stm = (stm == chess.BLACK)
    transform = choose_canonical_transform(board) if canonical else NO_TRANSFORM

    if history_boards is None or len(history_boards) == 0:
        hist = [board]
    else:
        hist = list(history_boards[-8:])
        if hist[-1] is not board and hist[-1].fen() != board.fen():
            hist.append(board)
            hist = hist[-8:]

    seen_keys: Dict[object, int] = {}
    rep_flags: List[bool] = []
    for b in hist:
        key = b._transposition_key()
        cnt = seen_keys.get(key, 0)
        rep_flags.append(cnt >= 1)
        seen_keys[key] = cnt + 1

    for h_idx in range(min(8, len(hist))):
        b = hist[-1 - h_idx]
        base_c = h_idx * 13
        us_color = stm
        them_color = not stm

        for p_offset, p_type in enumerate(_PIECE_TYPES_ORDER):
            for sq in b.pieces(p_type, us_color):
                s = (sq ^ 56) if flip_stm else sq
                if transform != 0:
                    s = transform_sq(s, transform)
                planes[s, base_c + p_offset] = 1.0
            for sq in b.pieces(p_type, them_color):
                s = (sq ^ 56) if flip_stm else sq
                if transform != 0:
                    s = transform_sq(s, transform)
                planes[s, base_c + 6 + p_offset] = 1.0

        if rep_flags[-1 - h_idx]:
            planes[:, base_c + 12] = 1.0

    us_king_side = board.has_kingside_castling_rights(stm)
    us_queen_side = board.has_queenside_castling_rights(stm)
    them_king_side = board.has_kingside_castling_rights(not stm)
    them_queen_side = board.has_queenside_castling_rights(not stm)

    if canonical:
        if us_queen_side:
            planes[0, 104] = 1.0   # a1
        if them_queen_side:
            planes[56, 104] = 1.0  # a8
        if us_king_side:
            planes[7, 105] = 1.0   # h1
        if them_king_side:
            planes[63, 105] = 1.0  # h8

        if board.ep_square is not None:
            ep_file = board.ep_square & 7
            if (transform & FLIP_TRANSFORM) != 0:
                ep_file = 7 - ep_file
            planes[56 + ep_file, 108] = 1.0
        planes[:, 109] = float(board.halfmove_clock) / 100.0
    else:
        if us_queen_side:
            planes[:, 104] = 1.0
        if us_king_side:
            planes[:, 105] = 1.0
        if them_queen_side:
            planes[:, 106] = 1.0
        if them_king_side:
            planes[:, 107] = 1.0
        if stm == chess.BLACK:
            planes[:, 108] = 1.0
        planes[:, 109] = float(board.halfmove_clock) / 99.0

    planes[:, 110] = 0.0
    planes[:, 111] = 1.0
    return planes, transform
