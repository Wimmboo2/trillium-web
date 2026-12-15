"""Grounded Contrastive Chess Concept, Tactical Motif & Natural-Language Coach Explainer.

Extracts 100% deterministic, `python-chess`-verified board facts contrastively across
`(board_before, played_move, played_pv, best_move, best_pv, wdl_before, wdl_after, wdl_best)`
and renders clean, chess-native coach explanations via `explain_offline(fact_sheet)`
or `explain_with_llm(fact_sheet, api_fn=None)`.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import chess

PIECE_VALUES: Dict[int, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}
PIECE_NAMES: Dict[int, str] = {
    chess.PAWN: "pawn",
    chess.KNIGHT: "knight",
    chess.BISHOP: "bishop",
    chess.ROOK: "rook",
    chess.QUEEN: "queen",
    chess.KING: "king",
}
CENTER_SQUARES: Tuple[int, ...] = (chess.D4, chess.D5, chess.E4, chess.E5)
RAY_DELTAS: Tuple[Tuple[int, int, Tuple[int, ...]], ...] = (
    (1, 0, (chess.ROOK, chess.QUEEN)),
    (-1, 0, (chess.ROOK, chess.QUEEN)),
    (0, 1, (chess.ROOK, chess.QUEEN)),
    (0, -1, (chess.ROOK, chess.QUEEN)),
    (1, 1, (chess.BISHOP, chess.QUEEN)),
    (1, -1, (chess.BISHOP, chess.QUEEN)),
    (-1, 1, (chess.BISHOP, chess.QUEEN)),
    (-1, -1, (chess.BISHOP, chess.QUEEN)),
)


def wdl_to_win_pct(wdl: Sequence[float]) -> float:
    return float(wdl[0]) + 0.5 * float(wdl[1])


def material_balance(board: chess.Board, pov_color: chess.Color) -> int:
    score = 0
    for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        val = PIECE_VALUES[pt]
        score += val * (len(board.pieces(pt, pov_color)) - len(board.pieces(pt, not pov_color)))
    return score


def detect_hanging_pieces(board: chess.Board, victim_color: chess.Color) -> List[Dict[str, Any]]:
    """Finds undefended or favorably capturable pieces belonging to `victim_color`."""
    attacker_color = not victim_color
    hanging: List[Dict[str, Any]] = []
    for sq, piece in board.piece_map().items():
        if piece.color != victim_color or piece.piece_type == chess.KING:
            continue
        attackers = board.attackers(attacker_color, sq)
        if not attackers:
            continue
        defenders = board.attackers(victim_color, sq)
        sq_name = chess.square_name(sq)
        p_val = PIECE_VALUES[piece.piece_type]
        min_atk_val = min(PIECE_VALUES[board.piece_type_at(a) or chess.KING] for a in attackers)
        if len(defenders) == 0:
            hanging.append({
                "square": sq_name,
                "piece": PIECE_NAMES[piece.piece_type],
                "value": p_val,
                "reason": "undefended",
            })
        elif min_atk_val < p_val:
            hanging.append({
                "square": sq_name,
                "piece": PIECE_NAMES[piece.piece_type],
                "value": p_val,
                "reason": f"attacked by lower-value piece (worth {min_atk_val})",
            })
    hanging.sort(key=lambda d: d["value"], reverse=True)
    return hanging


def detect_forks(board: chess.Board, attacker_color: chess.Color) -> List[Dict[str, Any]]:
    """Detects pieces of `attacker_color` simultaneously attacking >=2 valuable or undefended targets."""
    victim_color = not attacker_color
    forks: List[Dict[str, Any]] = []
    for sq, piece in board.piece_map().items():
        if piece.color != attacker_color:
            continue
        atk_val = PIECE_VALUES[piece.piece_type]
        targets: List[str] = []
        for t_sq in board.attacks(sq):
            t_piece = board.piece_at(t_sq)
            if t_piece is None or t_piece.color != victim_color:
                continue
            t_val = PIECE_VALUES[t_piece.piece_type]
            is_undefended = len(board.attackers(victim_color, t_sq)) == 0
            if t_piece.piece_type == chess.KING or t_val > atk_val or (t_val >= 3 and is_undefended):
                targets.append(f"{PIECE_NAMES[t_piece.piece_type]} on {chess.square_name(t_sq)}")
        if len(targets) >= 2:
            forks.append({
                "attacker_piece": PIECE_NAMES[piece.piece_type],
                "attacker_square": chess.square_name(sq),
                "targets": targets,
            })
    return forks


def detect_pins_and_skewers(
    board: chess.Board, attacker_color: chess.Color
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Detects absolute/relative pins and skewers created by `attacker_color` sliders."""
    pins: List[Dict[str, Any]] = []
    skewers: List[Dict[str, Any]] = []

    for sq, piece in board.piece_map().items():
        if piece.color != attacker_color or piece.piece_type not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
            continue
        r0, f0 = sq >> 3, sq & 7
        for dr, df, valid_sliders in RAY_DELTAS:
            if piece.piece_type not in valid_sliders:
                continue
            r, f = r0 + dr, f0 + df
            first_enemy: Optional[Tuple[int, chess.Piece]] = None
            second_enemy: Optional[Tuple[int, chess.Piece]] = None
            blocked_by_friend = False
            while 0 <= r < 8 and 0 <= f < 8:
                c_sq = (r << 3) | f
                occ = board.piece_at(c_sq)
                if occ is not None:
                    if occ.color == attacker_color:
                        blocked_by_friend = True
                        break
                    if first_enemy is None:
                        first_enemy = (c_sq, occ)
                    else:
                        second_enemy = (c_sq, occ)
                        break
                r += dr
                f += df
            if blocked_by_friend or first_enemy is None or second_enemy is None:
                continue

            sq1, p1 = first_enemy
            sq2, p2 = second_enemy
            v1, v2 = PIECE_VALUES[p1.piece_type], PIECE_VALUES[p2.piece_type]
            slider_desc = f"{PIECE_NAMES[piece.piece_type]} on {chess.square_name(sq)}"

            if p2.piece_type == chess.KING:
                pins.append({
                    "kind": "absolute pin",
                    "slider": slider_desc,
                    "pinned": f"{PIECE_NAMES[p1.piece_type]} on {chess.square_name(sq1)}",
                    "behind": f"king on {chess.square_name(sq2)}",
                })
            elif v2 > v1 and v2 >= 5:
                pins.append({
                    "kind": "relative pin",
                    "slider": slider_desc,
                    "pinned": f"{PIECE_NAMES[p1.piece_type]} on {chess.square_name(sq1)}",
                    "behind": f"{PIECE_NAMES[p2.piece_type]} on {chess.square_name(sq2)}",
                })
            elif (p1.piece_type == chess.KING or v1 > v2) and v2 >= 3:
                skewers.append({
                    "slider": slider_desc,
                    "front": f"{PIECE_NAMES[p1.piece_type]} on {chess.square_name(sq1)}",
                    "exposed_behind": f"{PIECE_NAMES[p2.piece_type]} on {chess.square_name(sq2)}",
                })
    return pins, skewers


def detect_discovered_attack(
    board_before: chess.Board, move: chess.Move, mover_color: chess.Color
) -> List[str]:
    """Detects discovered checks/attacks unleashed by pieces OTHER than the moved piece."""
    board_after = board_before.copy(stack=False)
    board_after.push(move)
    victim_color = not mover_color
    discoveries: List[str] = []

    for sq, piece in board_after.piece_map().items():
        if sq == move.to_square or piece.color != mover_color:
            continue
        if piece.piece_type not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
            continue
        before_atks = board_before.attacks(sq)
        after_atks = board_after.attacks(sq)
        newly_exposed = after_atks & ~before_atks
        for t_sq in newly_exposed:
            target = board_after.piece_at(t_sq)
            if target is None or target.color != victim_color:
                continue
            if target.piece_type == chess.KING:
                discoveries.append(
                    f"discovered check from {PIECE_NAMES[piece.piece_type]} on {chess.square_name(sq)}"
                )
            elif PIECE_VALUES[target.piece_type] >= 5 or len(board_after.attackers(victim_color, t_sq)) == 0:
                discoveries.append(
                    f"discovered attack by {PIECE_NAMES[piece.piece_type]} on {chess.square_name(sq)} "
                    f"against {PIECE_NAMES[target.piece_type]} on {chess.square_name(t_sq)}"
                )
    return discoveries


def has_back_rank_weakness(board: chess.Board, defender_color: chess.Color) -> bool:
    """Checks if `defender_color` king is trapped on its home back rank with no escape square."""
    king_sq = board.king(defender_color)
    if king_sq is None:
        return False
    back_rank = 0 if defender_color == chess.WHITE else 7
    if (king_sq >> 3) != back_rank:
        return False
    attacker_color = not defender_color
    has_heavy = bool(board.pieces(chess.ROOK, attacker_color) | board.pieces(chess.QUEEN, attacker_color))
    if not has_heavy:
        return False

    for adj in board.attacks(king_sq):
        if (adj >> 3) == back_rank:
            continue
        occ = board.piece_at(adj)
        if (occ is None or occ.color != defender_color) and not board.is_attacked_by(attacker_color, adj):
            return False
    return True


def find_passed_pawns(board: chess.Board, color: chess.Color) -> List[str]:
    enemy_pawns = board.pieces(chess.PAWN, not color)
    passed: List[str] = []
    for sq in board.pieces(chess.PAWN, color):
        f, r = sq & 7, sq >> 3
        is_passed = True
        for ep in enemy_pawns:
            ef, er = ep & 7, ep >> 3
            if abs(ef - f) <= 1:
                if (color == chess.WHITE and er > r) or (color == chess.BLACK and er < r):
                    is_passed = False
                    break
        if is_passed:
            passed.append(chess.square_name(sq))
    return passed


def find_open_file_rooks(board: chess.Board, color: chess.Color) -> List[str]:
    all_pawns = board.pieces(chess.PAWN, chess.WHITE) | board.pieces(chess.PAWN, chess.BLACK)
    own_pawns = board.pieces(chess.PAWN, color)
    notes: List[str] = []
    for sq in board.pieces(chess.ROOK, color):
        f = sq & 7
        file_name = "abcdefgh"[f]
        pawns_on_file = [p for p in all_pawns if (p & 7) == f]
        own_on_file = [p for p in own_pawns if (p & 7) == f]
        if not pawns_on_file:
            notes.append(f"rook on open {file_name}-file ({chess.square_name(sq)})")
        elif not own_on_file:
            notes.append(f"rook on half-open {file_name}-file ({chess.square_name(sq)})")
    return notes


def positional_snapshot(board: chess.Board, pov_color: chess.Color) -> Dict[str, Any]:
    center_ctrl = sum(
        len(board.attackers(pov_color, sq)) - len(board.attackers(not pov_color, sq))
        for sq in CENTER_SQUARES
    )
    for sq in CENTER_SQUARES:
        occ = board.piece_at(sq)
        if occ is not None:
            center_ctrl += 1 if occ.color == pov_color else -1

    mobility = sum(
        len(board.attacks(sq))
        for sq, p in board.piece_map().items()
        if p.color == pov_color and p.piece_type != chess.KING
    )

    king_sq = board.king(pov_color)
    king_attackers = 0
    pawn_shield = 0
    if king_sq is not None:
        for zone_sq in (board.attacks(king_sq) | chess.SquareSet([king_sq])):
            king_attackers += len(board.attackers(not pov_color, zone_sq))
            occ = board.piece_at(zone_sq)
            if occ is not None and occ.color == pov_color and occ.piece_type == chess.PAWN:
                pawn_shield += 1

    return {
        "material": material_balance(board, pov_color),
        "center_control": center_ctrl,
        "piece_activity": mobility,
        "passed_pawns": find_passed_pawns(board, pov_color),
        "open_file_rooks": find_open_file_rooks(board, pov_color),
        "king_shield_pawns": pawn_shield,
        "enemy_king_zone_attacks": king_attackers,
        "opponent_back_rank_weak": has_back_rank_weakness(board, not pov_color),
    }


def _walk_line_facts(
    start_board: chess.Board,
    pv_moves: Sequence[chess.Move],
    mover_color: chess.Color,
) -> Dict[str, Any]:
    b = start_board.copy(stack=False)
    san_seq: List[str] = []
    events: List[str] = []
    mat_start = material_balance(b, mover_color)

    for ply_idx, mv in enumerate(pv_moves[:6]):
        if mv not in b.legal_moves:
            break
        actor = b.turn
        san = b.san(mv)
        san_seq.append(san)
        captured = b.piece_at(mv.to_square)
        disc = detect_discovered_attack(b, mv, actor)
        is_castle = b.is_castling(mv)
        is_promo = mv.promotion is not None

        b.push(mv)

        side_label = "White" if actor == chess.WHITE else "Black"
        if b.is_checkmate():
            events.append(f"{side_label} delivers checkmate with {san}")
            break
        if is_promo and mv.promotion is not None:
            events.append(f"{side_label} promotes to {PIECE_NAMES[mv.promotion]} with {san}")
        if is_castle:
            events.append(f"{side_label} castles ({san}) to safeguard the king and activate a rook")
        if captured is not None and PIECE_VALUES[captured.piece_type] >= 3:
            events.append(
                f"{side_label} captures the {PIECE_NAMES[captured.piece_type]} on {chess.square_name(mv.to_square)} ({san})"
            )
        for d_evt in disc:
            events.append(f"{side_label} unleashes {d_evt} via {san}")

        forks = detect_forks(b, actor)
        if forks:
            f0 = forks[0]
            events.append(
                f"{side_label} lands a {f0['attacker_piece']} fork on {f0['attacker_square']} ({san}) "
                f"targeting {' and '.join(f0['targets'][:2])}"
            )
        pins, skewers = detect_pins_and_skewers(b, actor)
        if ply_idx <= 2 and pins:
            p0 = pins[0]
            events.append(f"{side_label} creates an {p0['kind']} ({p0['slider']} pinning {p0['pinned']} to {p0['behind']})")
        if ply_idx <= 2 and skewers:
            s0 = skewers[0]
            events.append(f"{side_label} skewers {s0['front']} exposing {s0['exposed_behind']}")

    snap_end = positional_snapshot(b, mover_color)
    return {
        "pv_san": san_seq,
        "material_delta": snap_end["material"] - mat_start,
        "end_snapshot": snap_end,
        "tactical_events": events[:5],
        "ends_in_mate": b.is_checkmate(),
    }


def extract_contrastive_fact_sheet(
    board_before: chess.Board,
    best_move: chess.Move,
    best_pv: Sequence[chess.Move],
    wdl_before: Sequence[float],
    wdl_best: Sequence[float],
    played_move: Optional[chess.Move] = None,
    played_pv: Optional[Sequence[chess.Move]] = None,
    wdl_after: Optional[Sequence[float]] = None,
    runner_up_lines: Optional[Sequence[Dict[str, Any]]] = None,
    classification: str = "analysis",
    opening_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Builds a 100% board-verified `fact_sheet` dictionary with zero invented moves or squares."""
    mover = board_before.turn
    mover_name = "White" if mover == chess.WHITE else "Black"
    opp_name = "Black" if mover == chess.WHITE else "White"

    snap_before = positional_snapshot(board_before, mover)
    best_san = board_before.san(best_move)
    best_seq = list(best_pv) if best_pv else [best_move]
    if best_seq[0] != best_move:
        best_seq = [best_move] + best_seq
    best_walk = _walk_line_facts(board_before, best_seq, mover)

    win_before = wdl_to_win_pct(wdl_before)
    win_best = wdl_to_win_pct(wdl_best)

    b_after_best_1 = board_before.copy(stack=False)
    b_after_best_1.push(best_move)
    hanging_on_best_sq = (
        len(b_after_best_1.attackers(not mover, best_move.to_square)) > 0
        and (
            len(b_after_best_1.attackers(mover, best_move.to_square)) == 0
            or PIECE_VALUES[b_after_best_1.piece_type_at(best_move.to_square) or chess.PAWN] >= 5
        )
    )
    best_is_sacrifice = (
        (best_walk["material_delta"] < 0 or hanging_on_best_sq)
        and (win_best >= win_before - 0.02)
        and win_best >= 0.52
    )

    fact_sheet: Dict[str, Any] = {
        "fen": board_before.fen(),
        "side_to_move": mover_name,
        "opponent": opp_name,
        "move_number": board_before.fullmove_number,
        "classification": classification,
        "opening_name": opening_name,
        "wdl_before": [round(float(x), 4) for x in wdl_before],
        "win_pct_before": round(win_before * 100.0, 1),
        "best_move_san": best_san,
        "best_pv_san": best_walk["pv_san"],
        "wdl_best": [round(float(x), 4) for x in wdl_best],
        "win_pct_best": round(win_best * 100.0, 1),
        "initial_hanging_own": detect_hanging_pieces(board_before, mover),
        "initial_hanging_opp": detect_hanging_pieces(board_before, not mover),
        "best_line_facts": {
            "material_delta": best_walk["material_delta"],
            "center_delta": best_walk["end_snapshot"]["center_control"] - snap_before["center_control"],
            "activity_delta": best_walk["end_snapshot"]["piece_activity"] - snap_before["piece_activity"],
            "new_passed_pawns": [
                sq for sq in best_walk["end_snapshot"]["passed_pawns"] if sq not in snap_before["passed_pawns"]
            ],
            "open_file_rooks": best_walk["end_snapshot"]["open_file_rooks"],
            "opponent_back_rank_weak": best_walk["end_snapshot"]["opponent_back_rank_weak"],
            "is_sacrifice": bool(best_is_sacrifice),
            "tactical_events": best_walk["tactical_events"],
        },
        "runner_ups": [],
        "played_move_facts": None,
        "recurring_tags": [],
    }

    if runner_up_lines:
        for r_line in runner_up_lines[:2]:
            fact_sheet["runner_ups"].append({
                "move_san": r_line["move_san"],
                "win_pct": round(float(r_line["win_pct"]) * 100.0, 1),
                "cp": int(r_line["cp"]),
                "pv_san": list(r_line["pv_san"][:5]),
            })

    if played_move is not None:
        played_san = board_before.san(played_move)
        p_seq = list(played_pv) if played_pv else [played_move]
        if p_seq[0] != played_move:
            p_seq = [played_move] + p_seq
        played_walk = _walk_line_facts(board_before, p_seq, mover)

        b_after_1 = board_before.copy(stack=False)
        b_after_1.push(played_move)
        newly_hanging_own = detect_hanging_pieces(b_after_1, mover)
        opp_forks_immediate = detect_forks(b_after_1, not mover)
        own_back_rank = has_back_rank_weakness(b_after_1, mover)

        w_after_vec = list(wdl_after) if wdl_after is not None else list(wdl_before)
        win_after = wdl_to_win_pct(w_after_vec)
        win_drop_pct = round(max(0.0, (win_before - win_after) * 100.0), 1)

        tags: List[str] = []
        if win_drop_pct >= 5.0:
            if newly_hanging_own:
                tags.append("hanging_piece")
            if any("fork" in e for e in played_walk["tactical_events"]) or opp_forks_immediate:
                tags.append("allowed_fork")
            if any("pin" in e or "skewer" in e for e in played_walk["tactical_events"]):
                tags.append("pin_or_skewer")
            if played_walk["ends_in_mate"] or own_back_rank:
                tags.append("king_safety_or_mate")
            if any("fork" in e or "checkmate" in e or "captures" in e for e in best_walk["tactical_events"]):
                tags.append("missed_tactic")
            if not tags:
                tags.append("positional_drift" if snap_before["piece_activity"] > 12 else "endgame_conversion")

        fact_sheet["recurring_tags"] = tags
        fact_sheet["played_move_facts"] = {
            "played_move_san": played_san,
            "matches_best": (played_move == best_move),
            "played_pv_san": played_walk["pv_san"],
            "wdl_after": [round(float(x), 4) for x in w_after_vec],
            "win_pct_after": round(win_after * 100.0, 1),
            "win_pct_drop": win_drop_pct,
            "material_delta": played_walk["material_delta"],
            "newly_hanging_own": newly_hanging_own[:2],
            "own_back_rank_weak": own_back_rank,
            "refutation_events": played_walk["tactical_events"],
        }

    return fact_sheet


def explain_offline(fact_sheet: Dict[str, Any]) -> str:
    """Deterministic, zero-API coach-style natural-language explanation strictly from `fact_sheet`."""
    stm = fact_sheet["side_to_move"]
    opp = fact_sheet["opponent"]
    best_san = fact_sheet["best_move_san"]
    best_pv_str = " ".join(fact_sheet["best_pv_san"][:5])
    bf = fact_sheet["best_line_facts"]
    pf = fact_sheet["played_move_facts"]
    opening_name = fact_sheet.get("opening_name")

    best_clauses: List[str] = []
    if bf["tactical_events"]:
        best_clauses.append("; ".join(bf["tactical_events"][:2]))
    if bf["is_sacrifice"]:
        best_clauses.append(f"{stm} invests material for strong initiative")
    if bf["material_delta"] > 0:
        best_clauses.append(f"{stm} wins +{bf['material_delta']} pts of material along the line")
    if bf["new_passed_pawns"]:
        best_clauses.append(f"{stm} creates a passed pawn on {', '.join(bf['new_passed_pawns'])}")
    if bf["center_delta"] >= 2:
        best_clauses.append(f"{stm} strengthens central control (+{bf['center_delta']} on d4/d5/e4/e5)")
    if bf["activity_delta"] >= 3:
        best_clauses.append(f"{stm} increases piece mobility (+{bf['activity_delta']} squares)")
    if bf["open_file_rooks"]:
        best_clauses.append(f"{stm} activates a {bf['open_file_rooks'][0]}")
    if bf["opponent_back_rank_weak"]:
        best_clauses.append(f"{stm} targets {opp}'s vulnerable back rank")
    if not best_clauses:
        best_clauses.append(f"{stm} maintains harmonious piece coordination and a steady evaluation")

    best_sentence = ". ".join(best_clauses[:2]) + "."

    if pf is None:
        parts = [
            f"{stm} to move (expected score {fact_sheet['win_pct_best']:.1f}%, "
            f"WDL {fact_sheet['wdl_best'][0]*100:.0f}%/{fact_sheet['wdl_best'][1]*100:.0f}%/{fact_sheet['wdl_best'][2]*100:.0f}%)."
        ]
        if fact_sheet["initial_hanging_opp"]:
            h0 = fact_sheet["initial_hanging_opp"][0]
            parts.append(f"{opp}'s {h0['piece']} on {h0['square']} is {h0['reason']}.")
        if fact_sheet["initial_hanging_own"]:
            h1 = fact_sheet["initial_hanging_own"][0]
            parts.append(f"{stm} should also watch the {h1['reason']} {h1['piece']} on {h1['square']}.")
        parts.append(f"Trillium recommends {best_san} ({best_pv_str}). {best_sentence}")
        if fact_sheet["runner_ups"]:
            alts = ", ".join(f"{r['move_san']} ({r['win_pct']:.1f}%)" for r in fact_sheet["runner_ups"])
            parts.append(f"Runner-up options ({alts}) yield lower expected win probability.")
        return " ".join(parts)

    played_san = pf["played_move_san"]
    cls = fact_sheet["classification"]

    if cls == "book":
        if opening_name:
            return f"{played_san} follows established opening theory in the {opening_name} (expected score {pf['win_pct_after']:.1f}%)."
        return f"{played_san} is a standard opening book move (expected score {pf['win_pct_after']:.1f}%)."

    if cls == "brilliant":
        return (
            f"Brilliant sacrifice {played_san}! It keeps a strong position ({pf['win_pct_after']:.1f}% expected score) "
            f"along {' '.join(pf['played_pv_san'][:5])}. {best_sentence}"
        )

    if cls == "great":
        return (
            f"Great find with {played_san}! This was the critical move to keep the edge ({pf['win_pct_after']:.1f}% expected score) "
            f"along {' '.join(pf['played_pv_san'][:5])}. {best_sentence}"
        )

    if pf["matches_best"] or cls in ("best", "excellent", "good"):
        pv_preview = " ".join(pf["played_pv_san"][:5])
        if cls == "best":
            lead = f"{played_san} is Trillium's top move (expected score {pf['win_pct_after']:.1f}%)."
        else:
            lead = f"{played_san} is a solid {cls} move (expected score {pf['win_pct_after']:.1f}%)."
        return f"{lead} Continuing {pv_preview}: {best_sentence}"

    ref_clauses: List[str] = []
    if pf["refutation_events"]:
        ref_clauses.append("; ".join(pf["refutation_events"][:2]))
    if pf["newly_hanging_own"]:
        nh = pf["newly_hanging_own"][0]
        ref_clauses.append(f"the {nh['piece']} on {nh['square']} is left {nh['reason']}")
    if pf["own_back_rank_weak"]:
        ref_clauses.append(f"{stm}'s back rank becomes exposed to heavy-piece invasion")
    if pf["material_delta"] < bf["material_delta"]:
        diff = bf["material_delta"] - pf["material_delta"]
        ref_clauses.append(f"{stm} loses {diff} pts of relative material value")
    if not ref_clauses:
        ref_clauses.append(f"{stm} concedes initiative and drops the WDL evaluation")

    ref_pv = " ".join(pf["played_pv_san"][:5])
    capped_refs = [c[0].upper() + c[1:] if c else c for c in ref_clauses[:2]]
    ref_sentence = ". ".join(capped_refs) + "."
    if cls == "miss":
        return (
            f"{played_san} misses a winning opportunity (expected score drops {fact_sheet['win_pct_before']:.1f}% to {pf['win_pct_after']:.1f}%). "
            f"Instead, {best_san} ({best_pv_str}) was sharper: {best_sentence}"
        )

    article = "an" if cls[0].lower() in ("a", "e", "i", "o", "u") else "a"
    return (
        f"{played_san} is {article} {cls} (-{pf['win_pct_drop']:.1f}% win chance: {fact_sheet['win_pct_before']:.1f}% to {pf['win_pct_after']:.1f}%). "
        f"Along {ref_pv}, {ref_sentence} "
        f"Instead, {best_san} ({best_pv_str}) was stronger: {best_sentence}"
    )


GROUNDED_LLM_SYSTEM_PROMPT = """You are Trillium Coach, a Grandmaster chess analyst.
STRICT GROUNDING RULES:
1. Rely EXCLUSIVELY on the verified JSON `fact_sheet` provided by the user.
2. NEVER invent, guess, or mention ANY move, square, piece, capture, check, or tactic that does not appear verbatim in `fact_sheet`.
3. Write 2-4 crisp sentences covering: (a) why the played move succeeds or fails, (b) the concrete SAN refutation/threat, and (c) what Trillium's recommended best move achieves."""


def build_grounded_llm_prompts(fact_sheet: Dict[str, Any]) -> Tuple[str, str]:
    user_prompt = (
        "Explain this chess position/move strictly from the verified JSON fact sheet below:\n"
        + json.dumps(fact_sheet, indent=2)
    )
    return GROUNDED_LLM_SYSTEM_PROMPT, user_prompt


def explain_with_llm(
    fact_sheet: Dict[str, Any],
    api_fn: Optional[Callable[[str, str], str]] = None,
) -> str:
    """Calls `api_fn(system_prompt, user_prompt)` with strictly grounded JSON facts, or falls back to `explain_offline`."""
    if api_fn is None:
        return explain_offline(fact_sheet)
    sys_prompt, usr_prompt = build_grounded_llm_prompts(fact_sheet)
    try:
        response = api_fn(sys_prompt, usr_prompt)
        if isinstance(response, str) and response.strip():
            return response.strip()
    except Exception:
        pass
    return explain_offline(fact_sheet)
