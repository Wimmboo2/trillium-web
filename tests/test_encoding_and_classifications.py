"""Unit tests for canonical=False Lc0 encoding, ECO opening book, all 10 move classifications, and explainer."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import chess
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.engine.explainer import explain_offline, extract_contrastive_fact_sheet
from backend.engine.game_review import CLASSIFICATION_KEYS, classify_move
from backend.engine.opening_book import _RAW_ECO_LINES, detect_game_opening, lookup_opening
from backend.model.move_map import (
    LC0_POLICY_MOVES,
    POLICY_DIM,
    encode_board_to_planes,
    lc0_index_to_move,
    move_to_lc0_index,
)

EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def test_lc0_policy_table_and_roundtrip() -> None:
    assert len(LC0_POLICY_MOVES) == POLICY_DIM == 1858
    assert len(set(LC0_POLICY_MOVES)) == 1858

    test_fens = [
        chess.STARTING_FEN,
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",   # White castling both sides
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",   # Black castling both sides
        "4k3/P7/8/8/8/8/7p/4K3 w - - 0 1",        # White promotions q, r, b, n
        "4k3/P7/8/8/8/8/7p/4K3 b - - 0 1",        # Black promotions q, r, b, n
    ]
    for fen in test_fens:
        b = chess.Board(fen)
        for mv in b.legal_moves:
            idx = move_to_lc0_index(mv, b, transform=0, canonical_castling=True)
            assert 0 <= idx < 1858
            back = lc0_index_to_move(idx, b, transform=0)
            assert back == mv, f"Roundtrip failed for {mv.uci()} on {fen}: got {back.uci()}"


def test_classical_input_format_1_encoding() -> None:
    b_white = chess.Board()
    p_w, tf_w = encode_board_to_planes(b_white, [b_white], canonical=False)
    assert p_w.shape == (64, 112)
    assert tf_w == 0
    assert np.all(p_w[:, 104] == 1.0)
    assert np.all(p_w[:, 105] == 1.0)
    assert np.all(p_w[:, 106] == 1.0)
    assert np.all(p_w[:, 107] == 1.0)
    assert np.all(p_w[:, 108] == 0.0)
    assert np.all(p_w[:, 110] == 0.0)
    assert np.all(p_w[:, 111] == 1.0)

    b_black = chess.Board()
    b_black.push_san("e4")
    p_b, tf_b = encode_board_to_planes(b_black, [b_white, b_black], canonical=False)
    assert tf_b == 0
    assert np.all(p_b[:, 108] == 1.0)  # Black to move
    assert p_b[12 ^ 56, 6] == 1.0 or p_b[28 ^ 56, 6] == 1.0  # Black sees opponent pawn on e4 flipped
    # Verify e4 square (sq 28 -> flipped sq 28 ^ 56 = 36) is enemy pawn in plane 6
    assert p_b[28 ^ 56, 6] == 1.0


def test_eco_opening_book() -> None:
    assert len(_RAW_ECO_LINES) >= 240
    b = chess.Board()
    boards = [b.copy()]
    for san in ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6"]:
        b.push_san(san)
        boards.append(b.copy())
        assert lookup_opening(b) is not None, f"Missing intermediate book hit after {san}"
    op = detect_game_opening(boards)
    assert op is not None and op["eco"] in ("C70", "C78") and "Morphy" in op["name"]


def test_all_10_classifications_and_explainer() -> None:
    seen = set()

    # 1. Book
    b = chess.Board()
    mv = chess.Move.from_uci("e2e4")
    b_after = b.copy(); b_after.push(mv)
    cls_book = classify_move(b, mv, mv, 0.52, 0.52, second_best_win=0.51, book_hit=lookup_opening(b_after))
    assert cls_book == "book"
    seen.add(cls_book)

    # 2. Brilliant (piece sacrifice on attacked square with unique edge >= 0.06)
    b_bril = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2P2N2/PP1P1PPP/RNBQK2R w KQkq - 3 5")
    mv_sac = chess.Move.from_uci("c4f7")  # Bxf7+ sacrifice on f7 attacked by king
    cls_bril = classify_move(b_bril, mv_sac, mv_sac, 0.56, 0.72, second_best_win=0.58)
    assert cls_bril == "brilliant"
    seen.add(cls_bril)

    # 3. Great Move (non-sacrifice only winning/saving move with >= 15% edge over #2)
    mv_quiet = chess.Move.from_uci("e1g1")
    cls_great = classify_move(b_bril, mv_quiet, mv_quiet, 0.55, 0.74, second_best_win=0.52)
    assert cls_great == "great"
    seen.add(cls_great)

    # 4. Best Move
    cls_best = classify_move(b_bril, mv_quiet, mv_quiet, 0.52, 0.52, second_best_win=0.50)
    assert cls_best == "best"
    seen.add(cls_best)

    # 5. Excellent
    other = chess.Move.from_uci("d2d3")
    cls_exc = classify_move(b_bril, other, mv_quiet, 0.52, 0.505, second_best_win=0.505)
    assert cls_exc == "excellent"
    seen.add(cls_exc)

    # 6. Good
    cls_good = classify_move(b_bril, other, mv_quiet, 0.55, 0.51, second_best_win=0.51)
    assert cls_good == "good"
    seen.add(cls_good)

    # 7. Miss (win_before >= 0.65, drop >= 0.15, yet position remains >= 0.35)
    cls_miss = classify_move(b_bril, other, mv_quiet, 0.80, 0.52, second_best_win=0.52)
    assert cls_miss == "miss"
    seen.add(cls_miss)

    # 8. Inaccuracy
    cls_inacc = classify_move(b_bril, other, mv_quiet, 0.52, 0.44, second_best_win=0.44)
    assert cls_inacc == "inaccuracy"
    seen.add(cls_inacc)

    # 9. Mistake
    cls_mist = classify_move(b_bril, other, mv_quiet, 0.52, 0.36, second_best_win=0.36)
    assert cls_mist == "mistake"
    seen.add(cls_mist)

    # 10. Blunder
    cls_blund = classify_move(b_bril, other, mv_quiet, 0.55, 0.22, second_best_win=0.22)
    assert cls_blund == "blunder"
    seen.add(cls_blund)

    assert seen == set(CLASSIFICATION_KEYS)

    # Verify grounded explainer outputs clean prose with zero emojis
    for cls_name in ("book", "brilliant", "great", "miss", "blunder"):
        fs = extract_contrastive_fact_sheet(
            board_before=b_bril,
            best_move=mv_sac,
            best_pv=[mv_sac],
            wdl_before=[0.40, 0.30, 0.30],
            wdl_best=[0.65, 0.20, 0.15],
            played_move=mv_quiet if cls_name in ("great", "book") else mv_sac if cls_name == "brilliant" else other,
            played_pv=[other],
            wdl_after=[0.15, 0.15, 0.70] if cls_name == "blunder" else [0.65, 0.20, 0.15],
            classification=cls_name,
            opening_name="C50 Italian Game",
        )
        txt = explain_offline(fs)
        assert isinstance(txt, str) and len(txt) > 20
        assert not EMOJI_RE.search(txt), f"Unexpected emoji found in explainer text: {txt}"
