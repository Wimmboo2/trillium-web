"""FEN & PGN Game Review Analyzer with All 10 Classifications & Grounded Coach (`backend/engine/game_review.py`).

Supports:
- Strict `python-chess` FEN/PGN validation.
- Exact 10 Chess.com-style move classifications:
  `book`, `brilliant`, `great`, `best`, `excellent`, `good`, `miss`, `inaccuracy`, `mistake`, `blunder`.
- Adaptive search depth (`fast`, `standard`, `deep`) with CPU-friendly targeted refinement.
- Incremental SSE progress callbacks, recurring pattern summaries, and `{ ... }` annotated PGN export.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import io
import math
import time

import chess
import chess.pgn

from backend.engine.explainer import (
    PIECE_VALUES,
    explain_with_llm,
    extract_contrastive_fact_sheet,
    material_balance,
)
from backend.engine.opening_book import detect_game_opening, lookup_opening

CLASSIFICATION_KEYS: Tuple[str, ...] = (
    "book",
    "brilliant",
    "great",
    "best",
    "excellent",
    "good",
    "miss",
    "inaccuracy",
    "mistake",
    "blunder",
)

TAG_LABELS: Dict[str, str] = {
    "hanging_piece": "leaving pieces undefended / hanging",
    "allowed_fork": "allowing opponent double-attacks & forks",
    "pin_or_skewer": "walking into pins or skewers along open lines",
    "king_safety_or_mate": "king-shelter exposure & back-rank/checkmate threats",
    "missed_tactic": "missing available tactical shots or captures",
    "positional_drift": "middlegame positional drift & passive piece placement",
    "endgame_conversion": "endgame conversion & late-game precision",
}


def validate_strict_fen(fen_str: str) -> chess.Board:
    """Strictly parses and validates a FEN string via `python-chess`, raising ValueError if illegal."""
    try:
        board = chess.Board(fen_str.strip())
    except Exception as exc:
        raise ValueError(f"Malformed FEN syntax: {exc}") from exc
    status = board.status()
    if status != chess.STATUS_VALID:
        raise ValueError(f"Illegal chess position in FEN (status={int(status)})")
    return board


def move_accuracy_from_win_drop(win_drop_01: float) -> float:
    """Standard exponential win-chance-loss accuracy formula mapping drop in [0, 1] -> [0, 100]."""
    loss_pct = max(0.0, float(win_drop_01) * 100.0)
    acc = 103.1668 * math.exp(-0.04354 * loss_pct) - 3.1669
    return min(100.0, max(0.0, acc))


def normalize_classification_counts(counter: Counter) -> Dict[str, int]:
    return {k: int(counter.get(k, 0)) for k in CLASSIFICATION_KEYS}


def classify_move(
    board_before: chess.Board,
    played_move: chess.Move,
    best_move: Optional[chess.Move],
    win_before: float,
    win_after: float,
    second_best_win: Optional[float] = None,
    book_hit: Optional[Dict[str, Any]] = None,
    best_cp: Optional[int] = None,
    win_after_cp: Optional[int] = None,
    opp_erred_before: bool = False,
) -> str:
    """Classifies move quality across all 10 Chess.com categories in priority order."""
    win_drop = max(0.0, float(win_before) - float(win_after))
    mover = board_before.turn

    # 1. Book move (within ECO repertoire and reasonable opening stability)
    if book_hit is not None and win_drop <= 0.20:
        return "book"

    # 2. Brilliant (top/near-top move in competitive position offering material sacrifice)
    is_top = (played_move == best_move) or (win_drop <= 0.015)
    if is_top and 0.15 <= win_before <= 0.92 and win_after >= 0.50:
        mat_before = material_balance(board_before, mover)
        b_next = board_before.copy(stack=False)
        b_next.push(played_move)
        moved_pt = b_next.piece_type_at(played_move.to_square) or chess.PAWN
        moved_val = PIECE_VALUES[moved_pt]
        enemy_atks = b_next.attackers(not mover, played_move.to_square)
        own_defs = b_next.attackers(mover, played_move.to_square)
        min_enemy_atk = (
            min(PIECE_VALUES[b_next.piece_type_at(sq) or chess.KING] for sq in enemy_atks)
            if enemy_atks
            else 999
        )
        offers_sacrifice = (moved_val >= 3 and bool(enemy_atks) and (not own_defs or min_enemy_atk < moved_val))
        unique_edge = (second_best_win is None) or ((win_after - second_best_win) >= 0.06)
        if offers_sacrifice and unique_edge and material_balance(b_next, mover) <= mat_before + 1:
            return "brilliant"

    # 3. Great Move (only winning/saving move with wide margin over #2 candidate)
    if (played_move == best_move or win_drop <= 0.01) and 0.10 <= win_after <= 0.95:
        if second_best_win is not None and (win_after - second_best_win) >= 0.15:
            return "great"

    # 4-6. Best / Excellent / Good
    if played_move == best_move or win_drop <= 0.005:
        return "best"
    if win_drop <= 0.02:
        return "excellent"
    if win_drop <= 0.05:
        return "good"

    # 7. Miss (failed to convert a clear winning advantage or opponent error while staying >= 35%)
    best_was_decisive = (win_before >= 0.65) or (best_cp is not None and best_cp >= 500)
    allows_mate = win_after_cp is not None and win_after_cp <= -5000
    if not allows_mate and win_after >= 0.35:
        if best_was_decisive and win_drop >= 0.15:
            return "miss"
        if opp_erred_before and win_before >= 0.58 and win_drop >= 0.12:
            return "miss"

    # 8-10. Inaccuracy / Mistake / Blunder
    if not allows_mate and win_drop <= 0.10:
        return "inaccuracy"
    if not allows_mate and win_drop <= 0.20:
        return "mistake"
    return "blunder"


def _serialize_multipv(lines: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for line in lines:
        out.append({
            "rank": int(line["rank"]),
            "move_uci": str(line["move_uci"]),
            "move_san": str(line["move_san"]),
            "pv_uci": list(line["pv_uci"]),
            "pv_san": list(line["pv_san"]),
            "visits": int(line["visits"]),
            "wdl": [round(float(x), 4) for x in line["wdl"]],
            "win_pct": round(float(line["win_pct"]) * 100.0, 1),
            "cp": int(line["cp"]),
        })
    return out


def analyze_position(
    engine: Any,
    fen_str: str,
    history_fens: Optional[Sequence[str]] = None,
    num_nodes: int = 120,
    multipv: int = 3,
    llm_api_fn: Optional[Callable[[str, str], str]] = None,
) -> Dict[str, Any]:
    """Evaluates a single FEN position with MultiPV and grounded Coach explanation."""
    board = validate_strict_fen(fen_str)
    hist_boards: List[chess.Board] = []
    if history_fens:
        for hf in history_fens[-8:]:
            try:
                hist_boards.append(chess.Board(hf))
            except Exception:
                pass
    if not hist_boards or hist_boards[-1].fen() != board.fen():
        hist_boards.append(board.copy(stack=False))

    res = engine.search_position(
        board, history_boards=hist_boards[-8:], num_nodes=num_nodes, multipv=multipv, reuse_tree=False
    )
    best_mv: Optional[chess.Move] = res["best_move"]
    wdl_stm = res["wdl"]
    if board.turn == chess.WHITE:
        wdl_white = [round(float(x), 4) for x in wdl_stm]
        white_win_pct = round(float(res["win_pct"]) * 100.0, 2)
        cp_white = int(res["cp"])
    else:
        wdl_white = [round(float(wdl_stm[2]), 4), round(float(wdl_stm[1]), 4), round(float(wdl_stm[0]), 4)]
        white_win_pct = round((1.0 - float(res["win_pct"])) * 100.0, 2)
        cp_white = -int(res["cp"])

    coach_explanation = "Game over (no legal moves in this position)."
    fact_sheet: Optional[Dict[str, Any]] = None
    if best_mv is not None and res["multipv"]:
        top_line = res["multipv"][0]
        fact_sheet = extract_contrastive_fact_sheet(
            board_before=board,
            best_move=best_mv,
            best_pv=top_line["pv_moves"],
            wdl_before=wdl_stm,
            wdl_best=top_line["wdl"],
            runner_up_lines=res["multipv"][1:],
            classification="fen_analysis",
        )
        coach_explanation = explain_with_llm(fact_sheet, api_fn=llm_api_fn)

    opening = lookup_opening(board)
    return {
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "best_move_uci": res["best_move_uci"],
        "best_san": res["best_move_san"],
        "best_from_sq": chess.square_name(best_mv.from_square) if best_mv else None,
        "best_to_sq": chess.square_name(best_mv.to_square) if best_mv else None,
        "eval_wdl": wdl_white,
        "white_win_pct": white_win_pct,
        "cp_white": cp_white,
        "plies_left": float(res["plies_left"]),
        "nodes": int(res["nodes"]),
        "nps": int(res["nps"]),
        "opening": {"eco": str(opening["eco"]), "name": str(opening["name"])} if opening else None,
        "multipv": _serialize_multipv(res["multipv"]),
        "explanation": coach_explanation,
        "fact_sheet": fact_sheet,
    }


def _plural(n: int, singular: str, plural: str) -> str:
    return f"{n} {singular if n == 1 else plural}"


def _summarize_player_patterns(side_name: str, tag_counter: Counter, counts: Dict[str, int], accuracy: float) -> str:
    notable = counts["inaccuracy"] + counts["mistake"] + counts["miss"] + counts["blunder"]
    if notable == 0:
        return f"{side_name} ({accuracy:.1f}% accuracy) played clean chess with zero inaccuracies, mistakes, misses, or blunders."
    top_patterns = [TAG_LABELS.get(tag, tag) for tag, _ in tag_counter.most_common(2)]
    pattern_txt = " and ".join(top_patterns) if top_patterns else "subtle positional inaccuracies"
    details = ", ".join([
        _plural(counts["inaccuracy"], "inaccuracy", "inaccuracies"),
        _plural(counts["mistake"], "mistake", "mistakes"),
        _plural(counts["miss"], "miss", "misses"),
        _plural(counts["blunder"], "blunder", "blunders"),
    ])
    return (
        f"{side_name} ({accuracy:.1f}% accuracy; {details}): "
        f"primary recurring theme was {pattern_txt}."
    )


def _sanitize_pgn_comment(text: str) -> str:
    return text.replace("{", "(").replace("}", ")").replace("\n", " ").strip()


def _resolve_depth_budgets(engine: Any, depth_mode: str) -> Tuple[int, int]:
    mode = (depth_mode or "fast").lower()
    is_mock = bool(getattr(engine, "is_mock", False))
    is_gpu = str(getattr(engine, "device_label", "")).startswith("cuda") and not is_mock
    if is_gpu:
        if mode == "deep":
            return 400, 400
        if mode == "standard":
            return 200, 200
        return 64, 64
    if is_mock:
        if mode == "deep":
            return 32, 32
        if mode == "standard":
            return 16, 16
        return 16, 16
    if mode == "deep":
        return 64, 64
    if mode == "standard":
        return 24, 24
    return 1, 16


def review_game(
    engine: Any,
    pgn_text: Optional[str] = None,
    uci_moves: Optional[Sequence[str]] = None,
    start_fen: Optional[str] = None,
    depth_mode: str = "fast",
    explain_all_moves: bool = True,
    llm_api_fn: Optional[Callable[[str, str], str]] = None,
    progress_cb: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Reviews a complete game (from PGN or UCI move list) with 10-badge classification & Coach explanations."""
    t_start = time.perf_counter()
    headers: Dict[str, str] = {}

    if pgn_text and pgn_text.strip():
        game = chess.pgn.read_game(io.StringIO(pgn_text.strip()))
        if game is None:
            raise ValueError("Could not parse a valid PGN game from input.")
        mainline_moves = list(game.mainline_moves())
        if not mainline_moves:
            raise ValueError("PGN game contains zero moves.")
        board = game.board()
        if board.status() != chess.STATUS_VALID:
            raise ValueError(f"Invalid starting FEN in PGN: {board.fen()}")
        for k, v in game.headers.items():
            headers[k] = v
    elif uci_moves:
        board = validate_strict_fen(start_fen) if start_fen else chess.Board()
        mainline_moves = [chess.Move.from_uci(u.strip()) for u in uci_moves if u.strip()]
        if not mainline_moves:
            raise ValueError("Move list contains zero moves.")
        headers = {"White": "White", "Black": "Black", "Result": board.result(claim_draw=True) if board.is_game_over() else "*"}
        if start_fen and start_fen != chess.STARTING_FEN:
            headers["FEN"] = start_fen
    else:
        raise ValueError("Provide either pgn_text or uci_moves.")

    if len(mainline_moves) > 400:
        raise ValueError("Game exceeds 400-ply review limit.")

    engine.new_game()
    init_board = board.copy(stack=False)
    boards_seq: List[chess.Board] = [board.copy(stack=False)]
    for mv in mainline_moves:
        if mv not in board.legal_moves:
            raise ValueError(f"Illegal move {mv.uci()} at ply {len(boards_seq)}")
        board.push(mv)
        boards_seq.append(board.copy(stack=False))

    detected_opening = detect_game_opening(boards_seq)
    base_nodes, refine_nodes = _resolve_depth_budgets(engine, depth_mode)

    evals_cache: Dict[int, Dict[str, Any]] = {}

    def eval_index(idx: int, nodes: int) -> Dict[str, Any]:
        cached = evals_cache.get(idx)
        if cached is not None and int(cached.get("nodes", 0)) >= nodes:
            return cached
        hist_window = boards_seq[max(0, idx - 7) : idx + 1]
        ev = engine.search_position(
            board=boards_seq[idx],
            history_boards=hist_window,
            num_nodes=nodes,
            multipv=3,
            reuse_tree=(nodes > 1),
        )
        evals_cache[idx] = ev
        return ev

    # Prime initial board eval
    eval_index(0, base_nodes)

    white_accs: List[float] = []
    black_accs: List[float] = []
    white_counts: Counter = Counter()
    black_counts: Counter = Counter()
    white_tags: Counter = Counter()
    black_tags: Counter = Counter()
    ply_records: List[Dict[str, Any]] = []
    white_win_curve: List[float] = []

    annotated_game = chess.pgn.Game.from_board(init_board)
    for hk, hv in headers.items():
        annotated_game.headers[hk] = hv
    annotated_game.headers["Annotator"] = "Trillium-75M Coach"
    ann_node: chess.pgn.GameNode = annotated_game

    opp_erred_before = False
    total_plies = len(mainline_moves)

    for ply_idx, played_mv in enumerate(mainline_moves):
        b_before = boards_seq[ply_idx]
        b_after = boards_seq[ply_idx + 1]
        mover = b_before.turn
        played_san = b_before.san(played_mv)

        ev_before = eval_index(ply_idx, base_nodes)
        ev_after_opp = eval_index(ply_idx + 1, base_nodes)

        win_before = float(ev_before["win_pct"])
        opp_wdl = ev_after_opp["wdl"]
        wdl_after_mover = [opp_wdl[2], opp_wdl[1], opp_wdl[0]]
        win_after_mover = float(wdl_after_mover[0] + 0.5 * wdl_after_mover[1])

        # Targeted CPU refinement on sharp/critical plies when in fast 1-node mode
        if refine_nodes > base_nodes:
            rough_drop = max(0.0, win_before - win_after_mover)
            rough_second = float(ev_before["multipv"][1]["win_pct"]) if len(ev_before["multipv"]) >= 2 else None
            needs_refine = (
                rough_drop >= 0.08
                or (played_mv == ev_before["best_move"] and rough_second is not None and (win_before - rough_second) >= 0.12)
            )
            if needs_refine and lookup_opening(b_after, max_ply=20) is None:
                ev_before = eval_index(ply_idx, refine_nodes)
                ev_after_opp = eval_index(ply_idx + 1, refine_nodes)
                win_before = float(ev_before["win_pct"])
                opp_wdl = ev_after_opp["wdl"]
                wdl_after_mover = [opp_wdl[2], opp_wdl[1], opp_wdl[0]]
                win_after_mover = float(wdl_after_mover[0] + 0.5 * wdl_after_mover[1])

        wdl_before = ev_before["wdl"]
        white_win_before = (win_before if mover == chess.WHITE else (1.0 - win_before)) * 100.0
        white_win_after = (win_after_mover if mover == chess.WHITE else (1.0 - win_after_mover)) * 100.0
        if ply_idx == 0:
            white_win_curve.append(round(white_win_before, 2))
        white_win_curve.append(round(white_win_after, 2))

        white_wdl_after = (
            [round(float(wdl_after_mover[0]), 4), round(float(wdl_after_mover[1]), 4), round(float(wdl_after_mover[2]), 4)]
            if mover == chess.WHITE
            else [round(float(opp_wdl[0]), 4), round(float(opp_wdl[1]), 4), round(float(opp_wdl[2]), 4)]
        )
        cp_after_white = (-int(ev_after_opp["cp"])) if b_after.turn == chess.BLACK else int(ev_after_opp["cp"])

        book_hit = lookup_opening(b_after, max_ply=20)
        second_win = float(ev_before["multipv"][1]["win_pct"]) if len(ev_before["multipv"]) >= 2 else None
        best_cp = int(ev_before["cp"])
        after_mover_cp = -int(ev_after_opp["cp"])

        cls = classify_move(
            board_before=b_before,
            played_move=played_mv,
            best_move=ev_before["best_move"],
            win_before=win_before,
            win_after=win_after_mover,
            second_best_win=second_win,
            book_hit=book_hit,
            best_cp=best_cp,
            win_after_cp=after_mover_cp,
            opp_erred_before=opp_erred_before,
        )

        win_drop = max(0.0, win_before - win_after_mover)
        acc_score = 100.0 if cls == "book" else move_accuracy_from_win_drop(win_drop)
        if mover == chess.WHITE:
            white_accs.append(acc_score)
            white_counts[cls] += 1
        else:
            black_accs.append(acc_score)
            black_counts[cls] += 1

        opp_erred_before = cls in ("inaccuracy", "mistake", "miss", "blunder")

        best_mv = ev_before["best_move"] or played_mv
        best_san = ev_before["best_move_san"] if ev_before["best_move"] else played_san
        best_pv_moves = ev_before["multipv"][0]["pv_moves"] if ev_before["multipv"] else [best_mv]
        best_pv_san = ev_before["multipv"][0]["pv_san"] if ev_before["multipv"] else [best_san]
        best_pv_uci = ev_before["multipv"][0]["pv_uci"] if ev_before["multipv"] else [best_mv.uci()]
        best_wdl = ev_before["multipv"][0]["wdl"] if ev_before["multipv"] else wdl_before
        opp_reply_pv = ev_after_opp["multipv"][0]["pv_moves"] if ev_after_opp["multipv"] else []
        played_pv_moves = [played_mv] + list(opp_reply_pv)

        is_turning_point = abs(white_win_after - white_win_before) >= 12.0
        is_notable = cls in ("brilliant", "great", "miss", "inaccuracy", "mistake", "blunder") or is_turning_point

        explanation_text: Optional[str] = None
        fact_sheet: Optional[Dict[str, Any]] = None
        if explain_all_moves or is_notable:
            opening_label = f"{book_hit['eco']} {book_hit['name']}" if book_hit else None
            fact_sheet = extract_contrastive_fact_sheet(
                board_before=b_before,
                best_move=best_mv,
                best_pv=best_pv_moves,
                wdl_before=wdl_before,
                wdl_best=best_wdl,
                played_move=played_mv,
                played_pv=played_pv_moves,
                wdl_after=wdl_after_mover,
                runner_up_lines=ev_before["multipv"][1:],
                classification=cls,
                opening_name=opening_label,
            )
            explanation_text = explain_with_llm(fact_sheet, api_fn=llm_api_fn)
            for tag in fact_sheet.get("recurring_tags", []):
                if mover == chess.WHITE:
                    white_tags[tag] += 1
                else:
                    black_tags[tag] += 1

        ann_node = ann_node.add_variation(played_mv)
        if explanation_text is not None and (is_notable or cls == "book"):
            ann_node.comment = _sanitize_pgn_comment(f"[{cls.upper()}] {explanation_text}")

        rec: Dict[str, Any] = {
            "ply": ply_idx + 1,
            "move_number": b_before.fullmove_number,
            "side": "white" if mover == chess.WHITE else "black",
            "uci": played_mv.uci(),
            "from_sq": chess.square_name(played_mv.from_square),
            "to_sq": chess.square_name(played_mv.to_square),
            "played_san": played_san,
            "fen_before": b_before.fen(),
            "fen_after": b_after.fen(),
            "best_move_uci": best_mv.uci(),
            "best_san": best_san,
            "best_from_sq": chess.square_name(best_mv.from_square),
            "best_to_sq": chess.square_name(best_mv.to_square),
            "best_pv_san": list(best_pv_san),
            "best_pv_uci": list(best_pv_uci),
            "multipv": _serialize_multipv(ev_before["multipv"]),
            "eval_wdl_after_white": white_wdl_after,
            "win_before_pct": round(win_before * 100.0, 1),
            "win_after_pct": round(win_after_mover * 100.0, 1),
            "win_drop_pct": round(win_drop * 100.0, 1),
            "white_win_after_pct": round(white_win_after, 1),
            "cp_after_white": int(cp_after_white),
            "accuracy": round(acc_score, 1),
            "classification": cls,
            "explanation": explanation_text,
            "fact_sheet": fact_sheet,
        }
        ply_records.append(rec)

        if progress_cb is not None:
            progress_cb(ply_idx + 1, total_plies, rec)

    white_accuracy = round(sum(white_accs) / max(1, len(white_accs)), 1)
    black_accuracy = round(sum(black_accs) / max(1, len(black_accs)), 1)

    w_counts_full = normalize_classification_counts(white_counts)
    b_counts_full = normalize_classification_counts(black_counts)

    white_summary = _summarize_player_patterns("White", white_tags, w_counts_full, white_accuracy)
    black_summary = _summarize_player_patterns("Black", black_tags, b_counts_full, black_accuracy)
    annotated_game.comment = _sanitize_pgn_comment(f"Trillium-75M Game Review | {white_summary} | {black_summary}")

    exporter = chess.pgn.StringExporter(headers=True, variations=True, comments=True)
    annotated_pgn_str = annotated_game.accept(exporter)

    return {
        "opening": detected_opening,
        "white_name": headers.get("White", "White"),
        "black_name": headers.get("Black", "Black"),
        "result": headers.get("Result", "*"),
        "start_fen": init_board.fen(),
        "white_accuracy": white_accuracy,
        "black_accuracy": black_accuracy,
        "white_counts": w_counts_full,
        "black_counts": b_counts_full,
        "white_summary": white_summary,
        "black_summary": black_summary,
        "win_curve": white_win_curve,
        "moves": ply_records,
        "annotated_pgn": annotated_pgn_str,
        "depth_mode": depth_mode,
        "nodes_per_ply": base_nodes,
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
    }
