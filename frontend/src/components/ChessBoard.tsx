import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Chess, type Square } from "chess.js";
import { ChessPieceSvg, type PieceKey } from "../assets/pieces";
import { ClassificationBadge } from "../assets/badges";
import type { MoveClassification, SideColor } from "../types/chess";

const FILES = ["a", "b", "c", "d", "e", "f", "g", "h"];
const RANKS = ["8", "7", "6", "5", "4", "3", "2", "1"];

interface ChessBoardProps {
  fen: string;
  orientation: SideColor;
  interactive?: boolean;
  playerColor?: SideColor | "both";
  lastMove?: { from: string; to: string } | null;
  bestArrow?: { from: string; to: string; color?: string } | null;
  badgeOverlay?: { square: string; classification: MoveClassification } | null;
  animateMoves?: boolean;
  onMove?: (from: string, to: string, promotion?: "q" | "r" | "b" | "n") => void;
}

interface BoardPieceItem {
  id: string;
  square: string;
  pieceKey: PieceKey;
  color: "w" | "b";
  row: number;
  col: number;
}

function squareToGrid(sq: string, orientation: SideColor): { row: number; col: number } {
  const f = sq.charCodeAt(0) - 97;
  const r = Number(sq[1]) - 1;
  if (orientation === "white") {
    return { row: 7 - r, col: f };
  }
  return { row: r, col: 7 - f };
}

function gridToSquare(row: number, col: number, orientation: SideColor): Square {
  if (orientation === "white") {
    return `${FILES[col]}${8 - row}` as Square;
  }
  return `${FILES[7 - col]}${row + 1}` as Square;
}

export const ChessBoard: React.FC<ChessBoardProps> = ({
  fen,
  orientation,
  interactive = false,
  playerColor = "both",
  lastMove = null,
  bestArrow = null,
  badgeOverlay = null,
  animateMoves = true,
  onMove,
}) => {
  const boardRef = useRef<HTMLDivElement | null>(null);
  const wasDragDropRef = useRef<boolean>(false);
  const [selectedSq, setSelectedSq] = useState<string | null>(null);
  const [pendingPromo, setPendingPromo] = useState<{ from: string; to: string; color: "w" | "b" } | null>(null);
  const [slideOrigin, setSlideOrigin] = useState<{ square: string; col: number; row: number } | null>(null);
  const [dragState, setDragState] = useState<{
    from: string;
    pieceKey: PieceKey;
    xPct: number;
    yPct: number;
    moved: boolean;
  } | null>(null);

  const chess = useMemo(() => {
    try {
      return new Chess(fen);
    } catch {
      return new Chess();
    }
  }, [fen]);

  useEffect(() => {
    setSelectedSq(null);
    setPendingPromo(null);
    setDragState(null);
  }, [fen]);

  useLayoutEffect(() => {
    if (!animateMoves || !lastMove || wasDragDropRef.current) {
      wasDragDropRef.current = false;
      setSlideOrigin(null);
      return;
    }
    const fromPos = squareToGrid(lastMove.from, orientation);
    setSlideOrigin({ square: lastMove.to, col: fromPos.col, row: fromPos.row });
    let raf2 = 0;
    const raf1 = requestAnimationFrame(() => {
      raf2 = requestAnimationFrame(() => setSlideOrigin(null));
    });
    return () => {
      cancelAnimationFrame(raf1);
      cancelAnimationFrame(raf2);
    };
  }, [fen, orientation, animateMoves, lastMove]);

  const canAct = useMemo(() => {
    if (!interactive || chess.isGameOver()) return false;
    if (playerColor === "both") return true;
    return (chess.turn() === "w" ? "white" : "black") === playerColor;
  }, [interactive, chess, playerColor]);

  const legalTargets = useMemo(() => {
    const map = new Map<string, { capture: boolean; promo: boolean }>();
    if (!canAct || !selectedSq) return map;
    const moves = chess.moves({ square: selectedSq as Square, verbose: true });
    for (const mv of moves) {
      map.set(mv.to, {
        capture: Boolean(mv.captured) || mv.flags.includes("e"),
        promo: Boolean(mv.promotion),
      });
    }
    return map;
  }, [canAct, selectedSq, chess]);

  const checkKingSq = useMemo(() => {
    if (!chess.inCheck()) return null;
    const turn = chess.turn();
    const grid = chess.board();
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const cell = grid[r][c];
        if (cell && cell.type === "k" && cell.color === turn) {
          return `${FILES[c]}${8 - r}`;
        }
      }
    }
    return null;
  }, [chess]);

  const pieces = useMemo(() => {
    const out: BoardPieceItem[] = [];
    const grid = chess.board();
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const cell = grid[r][c];
        if (!cell) continue;
        const sq = `${FILES[c]}${8 - r}`;
        const pos = squareToGrid(sq, orientation);
        const pieceKey = `${cell.color}${cell.type.toUpperCase()}` as PieceKey;
        out.push({
          id: `${sq}-${pieceKey}`,
          square: sq,
          pieceKey,
          color: cell.color,
          row: pos.row,
          col: pos.col,
        });
      }
    }
    return out;
  }, [chess, orientation]);

  const trySubmitMove = useCallback(
    (fromSq: string, toSq: string) => {
      if (!canAct || !onMove) return;
      const moves = chess.moves({ square: fromSq as Square, verbose: true });
      const matching = moves.filter((m) => m.to === toSq);
      if (matching.length === 0) return;
      if (matching.some((m) => m.promotion)) {
        setPendingPromo({ from: fromSq, to: toSq, color: chess.turn() });
        setSelectedSq(null);
        return;
      }
      setSelectedSq(null);
      onMove(fromSq, toSq);
    },
    [canAct, onMove, chess]
  );

  const clientToGrid = useCallback(
    (clientX: number, clientY: number): { row: number; col: number; xPct: number; yPct: number } | null => {
      const el = boardRef.current;
      if (!el) return null;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      const relX = Math.max(0, Math.min(rect.width - 0.1, clientX - rect.left));
      const relY = Math.max(0, Math.min(rect.height - 0.1, clientY - rect.top));
      const col = Math.min(7, Math.max(0, Math.floor((relX / rect.width) * 8)));
      const row = Math.min(7, Math.max(0, Math.floor((relY / rect.height) * 8)));
      return {
        row,
        col,
        xPct: (relX / rect.width) * 100,
        yPct: (relY / rect.height) * 100,
      };
    },
    []
  );

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!canAct || e.button !== 0 || pendingPromo) return;
    const pos = clientToGrid(e.clientX, e.clientY);
    if (!pos) return;
    const sq = gridToSquare(pos.row, pos.col, orientation);
    const pieceAtSq = chess.get(sq);
    const stm = chess.turn();

    if (selectedSq && selectedSq !== sq && legalTargets.has(sq)) {
      trySubmitMove(selectedSq, sq);
      return;
    }

    if (pieceAtSq && pieceAtSq.color === stm) {
      setSelectedSq(sq);
      const pKey = `${pieceAtSq.color}${pieceAtSq.type.toUpperCase()}` as PieceKey;
      setDragState({
        from: sq,
        pieceKey: pKey,
        xPct: pos.xPct,
        yPct: pos.yPct,
        moved: false,
      });
    } else {
      setSelectedSq(null);
    }
  };

  useEffect(() => {
    if (!dragState) return;
    const handleMove = (e: PointerEvent) => {
      const pos = clientToGrid(e.clientX, e.clientY);
      if (!pos) return;
      setDragState((prev) =>
        prev
          ? {
              ...prev,
              xPct: pos.xPct,
              yPct: pos.yPct,
              moved: prev.moved || Math.abs(pos.xPct - prev.xPct) > 0.4 || Math.abs(pos.yPct - prev.yPct) > 0.4,
            }
          : null
      );
    };
    const handleUp = (e: PointerEvent) => {
      const pos = clientToGrid(e.clientX, e.clientY);
      setDragState((prev) => {
        if (!prev) return null;
        if (pos && prev.moved) {
          const dropSq = gridToSquare(pos.row, pos.col, orientation);
          if (dropSq !== prev.from) {
            wasDragDropRef.current = true;
            trySubmitMove(prev.from, dropSq);
          }
        }
        return null;
      });
    };
    window.addEventListener("pointermove", handleMove);
    window.addEventListener("pointerup", handleUp);
    window.addEventListener("pointercancel", handleUp);
    return () => {
      window.removeEventListener("pointermove", handleMove);
      window.removeEventListener("pointerup", handleUp);
      window.removeEventListener("pointercancel", handleUp);
    };
  }, [dragState !== null, clientToGrid, orientation, trySubmitMove]);

  const arrowCoords = useMemo(() => {
    if (!bestArrow) return null;
    const f = squareToGrid(bestArrow.from, orientation);
    const t = squareToGrid(bestArrow.to, orientation);
    const fx = f.col * 100 + 50;
    const fy = f.row * 100 + 50;
    const tx = t.col * 100 + 50;
    const ty = t.row * 100 + 50;
    const dx = tx - fx;
    const dy = ty - fy;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len;
    const uy = dy / len;
    const headLen = 28;
    const shaftEndX = tx - ux * headLen * 0.72;
    const shaftEndY = ty - uy * headLen * 0.72;
    const leftX = tx - ux * headLen + -uy * 15;
    const leftY = ty - uy * headLen + ux * 15;
    const rightX = tx - ux * headLen - -uy * 15;
    const rightY = ty - uy * headLen - ux * 15;
    return { fx, fy, shaftEndX, shaftEndY, points: `${tx},${ty} ${leftX},${leftY} ${rightX},${rightY}` };
  }, [bestArrow, orientation]);

  const badgeGrid = useMemo(() => {
    if (!badgeOverlay) return null;
    return squareToGrid(badgeOverlay.square, orientation);
  }, [badgeOverlay, orientation]);

  return (
    <div ref={boardRef} className="chessboard-frame" onPointerDown={handlePointerDown}>
      <div className="chessboard-grid">
        {Array.from({ length: 64 }, (_, i) => {
          const row = Math.floor(i / 8);
          const col = i % 8;
          const sq = gridToSquare(row, col, orientation);
          const fileIdx = sq.charCodeAt(0) - 97;
          const rankIdx = Number(sq[1]) - 1;
          const isLight = (fileIdx + rankIdx) % 2 === 1;
          const isLast = lastMove && (lastMove.from === sq || lastMove.to === sq);
          const isSelected = selectedSq === sq;
          const isCheck = checkKingSq === sq;
          const targetInfo = legalTargets.get(sq);

          const sqCls = [
            "board-square",
            isLight ? "is-light" : "is-dark",
            isLast ? "is-last-move" : "",
            isSelected ? "is-selected" : "",
            isCheck ? "is-check" : "",
          ]
            .filter(Boolean)
            .join(" ");

          const coordCls = isLight ? "coord-on-light" : "coord-on-dark";
          const rankLabel = orientation === "white" ? RANKS[row] : RANKS[7 - row];
          const fileLabel = orientation === "white" ? FILES[col] : FILES[7 - col];

          return (
            <div key={sq} className={sqCls} data-square={sq}>
              {col === 0 && <span className={`coord-rank ${coordCls}`}>{rankLabel}</span>}
              {row === 7 && <span className={`coord-file ${coordCls}`}>{fileLabel}</span>}
              {targetInfo && !targetInfo.capture && <span className="legal-dot" />}
              {targetInfo && targetInfo.capture && <span className="legal-ring" />}
            </div>
          );
        })}
      </div>

      {/* Pieces Layer */}
      <div className="pieces-layer">
        {pieces.map((item) => {
          const isBeingDragged = dragState && dragState.from === item.square && dragState.moved;
          const isStartingSlide = slideOrigin && slideOrigin.square === item.square;
          const tx = isBeingDragged
            ? dragState.xPct * 8 - 50
            : isStartingSlide
            ? slideOrigin.col * 100
            : item.col * 100;
          const ty = isBeingDragged
            ? dragState.yPct * 8 - 50
            : isStartingSlide
            ? slideOrigin.row * 100
            : item.row * 100;
          const spriteCls = [
            "piece-sprite",
            animateMoves && !isBeingDragged && !isStartingSlide ? "is-animated" : "",
            isBeingDragged ? "is-dragging" : "",
          ]
            .filter(Boolean)
            .join(" ");

          return (
            <div
              key={item.id}
              className={spriteCls}
              style={{
                transform: `translate3d(${tx}%, ${ty}%, 0)${isBeingDragged ? " scale(1.07)" : ""}`,
              }}
            >
              <div className="piece-svg-wrap">
                <ChessPieceSvg piece={item.pieceKey} />
              </div>
            </div>
          );
        })}
      </div>

      {/* Best Move Arrow Overlay */}
      {arrowCoords && (
        <svg viewBox="0 0 800 800" className="board-arrows-svg" aria-hidden="true">
          <line
            x1={arrowCoords.fx}
            y1={arrowCoords.fy}
            x2={arrowCoords.shaftEndX}
            y2={arrowCoords.shaftEndY}
            stroke={bestArrow?.color ?? "rgba(129, 182, 76, 0.85)"}
            strokeWidth="16"
            strokeLinecap="round"
          />
          <polygon
            points={arrowCoords.points}
            fill={bestArrow?.color ?? "rgba(129, 182, 76, 0.92)"}
          />
        </svg>
      )}

      {/* Classification Badge on Destination Square */}
      {badgeGrid && badgeOverlay && (
        <div
          className="dest-badge-overlay"
          style={{
            transform: `translate3d(${badgeGrid.col * 100}%, ${badgeGrid.row * 100}%, 0)`,
          }}
        >
          <div
            className="dest-badge-chip"
            style={{
              top: badgeGrid.row === 0 ? "2px" : "-6px",
              right: badgeGrid.col === 7 ? "2px" : "-6px",
            }}
          >
            <ClassificationBadge classification={badgeOverlay.classification} size={26} />
          </div>
        </div>
      )}

      {/* Pawn Promotion Modal */}
      {pendingPromo && (
        <div
          className="modal-backdrop"
          onClick={() => setPendingPromo(null)}
          style={{ position: "absolute" }}
        >
          <div className="promo-dialog" onClick={(e) => e.stopPropagation()}>
            <div style={{ fontSize: 13, fontWeight: 700, color: "var(--text-primary)" }}>
              Promote Pawn
            </div>
            <div className="promo-grid">
              {(["q", "r", "b", "n"] as const).map((promoChar) => {
                const pk = `${pendingPromo.color}${promoChar.toUpperCase()}` as PieceKey;
                return (
                  <button
                    key={promoChar}
                    type="button"
                    className="promo-choice"
                    onClick={() => {
                      const { from, to } = pendingPromo;
                      setPendingPromo(null);
                      onMove?.(from, to, promoChar);
                    }}
                  >
                    <ChessPieceSvg piece={pk} />
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
