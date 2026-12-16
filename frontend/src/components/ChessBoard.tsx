import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Chess, type PieceSymbol, type Square } from "chess.js";
import { ChessPieceSvg, type PieceKey } from "../assets/pieces";
import { ClassificationBadge } from "../assets/badges";
import {
  buildVirtualBoardState,
  getPremoveTargets,
  isPremovePromotion,
  MAX_PREMOVE_QUEUE,
  normalizePremoveTarget,
  type PremoveEntry,
} from "../engine/premoves";
import type { MoveClassification, SideColor } from "../types/chess";

const FILES = ["a", "b", "c", "d", "e", "f", "g", "h"];
const RANKS = ["8", "7", "6", "5", "4", "3", "2", "1"];

type AnnotationColorKey = "orange" | "red" | "green" | "blue";

const ARROW_RGB: Record<AnnotationColorKey, string> = {
  orange: "rgb(255, 170, 0)",
  red: "rgb(235, 97, 80)",
  green: "rgb(150, 188, 75)",
  blue: "rgb(82, 176, 220)",
};
const ARROW_OPACITY = 0.8;

const HIGHLIGHT_RGBA: Record<AnnotationColorKey, string> = {
  red: "rgba(235, 97, 80, 0.72)",
  orange: "rgba(255, 170, 0, 0.72)",
  green: "rgba(150, 188, 75, 0.72)",
  blue: "rgba(82, 176, 220, 0.72)",
};

interface UserArrow {
  from: Square;
  to: Square;
  color: AnnotationColorKey;
}

interface UserHighlight {
  square: Square;
  color: AnnotationColorKey;
}

interface RightDragState {
  from: Square;
  current: Square;
  ctrlKey: boolean;
  shiftKey: boolean;
  altKey: boolean;
}

interface DragState {
  from: string;
  pieceKey: PieceKey;
  xPct: number;
  yPct: number;
  startXPct: number;
  startYPct: number;
  moved: boolean;
  wasSelectedBeforeDown: boolean;
  mode: "move" | "premove";
}

interface PendingPromoState {
  from: string;
  to: string;
  color: "w" | "b";
  isPremove: boolean;
}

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
  premoveEnabled?: boolean;
  premoveQueue?: PremoveEntry[];
  onQueuePremove?: (entry: PremoveEntry) => void;
  onCancelPremoves?: () => void;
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

function resolveArrowColor(mods: { ctrlKey: boolean; shiftKey: boolean; altKey: boolean }): AnnotationColorKey {
  if (mods.altKey) return "blue";
  if (mods.shiftKey) return "green";
  if (mods.ctrlKey) return "red";
  return "orange";
}

function resolveHighlightColor(mods: { ctrlKey: boolean; shiftKey: boolean; altKey: boolean }): AnnotationColorKey {
  if (mods.altKey) return "blue";
  if (mods.shiftKey) return "green";
  if (mods.ctrlKey) return "orange";
  return "red";
}

function splitColorOpacity(
  color: string | undefined,
  defaultRgb: string,
  defaultOpacity: number
): { rgb: string; opacity: number } {
  if (!color) return { rgb: defaultRgb, opacity: defaultOpacity };
  const rgbaMatch = color.match(/rgba\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\)/i);
  if (rgbaMatch) {
    return {
      rgb: `rgb(${rgbaMatch[1]}, ${rgbaMatch[2]}, ${rgbaMatch[3]})`,
      opacity: Number(rgbaMatch[4]),
    };
  }
  return { rgb: color, opacity: defaultOpacity };
}

function renderArrow(
  key: string,
  from: string,
  to: string,
  fillRgb: string,
  opacity: number,
  orientation: SideColor,
  source: "best" | "user" | "preview",
  colorLabel: string
): React.ReactElement {
  const f = squareToGrid(from, orientation);
  const t = squareToGrid(to, orientation);
  const fx = f.col * 100 + 50;
  const fy = f.row * 100 + 50;
  const tx = t.col * 100 + 50;
  const ty = t.row * 100 + 50;

  const dCol = t.col - f.col;
  const dRow = t.row - f.row;
  const isKnight = (Math.abs(dCol) === 2 && Math.abs(dRow) === 1) || (Math.abs(dCol) === 1 && Math.abs(dRow) === 2);

  const TAIL_OFFSET = 22;
  const SHAFT_WIDTH = 19;
  const HEAD_LEN = 36;
  const HEAD_HALF_W = 24;
  const TIP_PAST_CENTER = 10;

  if (isKnight) {
    const elbowX = Math.abs(dCol) === 2 ? tx : fx;
    const elbowY = Math.abs(dCol) === 2 ? fy : ty;

    const dx1 = elbowX - fx;
    const dy1 = elbowY - fy;
    const len1 = Math.hypot(dx1, dy1) || 1;
    const ux1 = dx1 / len1;
    const uy1 = dy1 / len1;
    const startX = fx + ux1 * TAIL_OFFSET;
    const startY = fy + uy1 * TAIL_OFFSET;

    const dx2 = tx - elbowX;
    const dy2 = ty - elbowY;
    const len2 = Math.hypot(dx2, dy2) || 1;
    const ux2 = dx2 / len2;
    const uy2 = dy2 / len2;

    const tipX = tx + ux2 * TIP_PAST_CENTER;
    const tipY = ty + uy2 * TIP_PAST_CENTER;
    const headBaseX = tipX - ux2 * HEAD_LEN;
    const headBaseY = tipY - uy2 * HEAD_LEN;
    const shaftEndX = headBaseX + ux2 * 2;
    const shaftEndY = headBaseY + uy2 * 2;
    const leftX = headBaseX - uy2 * HEAD_HALF_W;
    const leftY = headBaseY + ux2 * HEAD_HALF_W;
    const rightX = headBaseX + uy2 * HEAD_HALF_W;
    const rightY = headBaseY - ux2 * HEAD_HALF_W;

    return (
      <g
        key={key}
        opacity={opacity}
        data-arrow-from={from}
        data-arrow-to={to}
        data-arrow-kind="knight"
        data-arrow-source={source}
        data-arrow-color={colorLabel}
      >
        <polyline
          points={`${startX},${startY} ${elbowX},${elbowY} ${shaftEndX},${shaftEndY}`}
          fill="none"
          stroke={fillRgb}
          strokeWidth={SHAFT_WIDTH}
          strokeLinejoin="round"
          strokeLinecap="butt"
        />
        <polygon points={`${tipX},${tipY} ${leftX},${leftY} ${rightX},${rightY}`} fill={fillRgb} />
      </g>
    );
  }

  const dx = tx - fx;
  const dy = ty - fy;
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len;
  const uy = dy / len;

  const startX = fx + ux * TAIL_OFFSET;
  const startY = fy + uy * TAIL_OFFSET;
  const tipX = tx + ux * TIP_PAST_CENTER;
  const tipY = ty + uy * TIP_PAST_CENTER;
  const headBaseX = tipX - ux * HEAD_LEN;
  const headBaseY = tipY - uy * HEAD_LEN;
  const shaftEndX = headBaseX + ux * 2;
  const shaftEndY = headBaseY + uy * 2;
  const leftX = headBaseX - uy * HEAD_HALF_W;
  const leftY = headBaseY + ux * HEAD_HALF_W;
  const rightX = headBaseX + uy * HEAD_HALF_W;
  const rightY = headBaseY - ux * HEAD_HALF_W;

  return (
    <g
      key={key}
      opacity={opacity}
      data-arrow-from={from}
      data-arrow-to={to}
      data-arrow-kind="straight"
      data-arrow-source={source}
      data-arrow-color={colorLabel}
    >
      <line
        x1={startX}
        y1={startY}
        x2={shaftEndX}
        y2={shaftEndY}
        stroke={fillRgb}
        strokeWidth={SHAFT_WIDTH}
        strokeLinecap="butt"
      />
      <polygon points={`${tipX},${tipY} ${leftX},${leftY} ${rightX},${rightY}`} fill={fillRgb} />
    </g>
  );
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
  premoveEnabled = false,
  premoveQueue = [],
  onQueuePremove,
  onCancelPremoves,
}) => {
  const boardRef = useRef<HTMLDivElement | null>(null);
  const wasDragDropRef = useRef<boolean>(false);
  const dragStateRef = useRef<DragState | null>(null);
  const rightDragRef = useRef<RightDragState | null>(null);

  const [selectedSq, setSelectedSq] = useState<string | null>(null);
  const [pendingPromo, setPendingPromo] = useState<PendingPromoState | null>(null);
  const [slideOrigin, setSlideOrigin] = useState<{ square: string; col: number; row: number } | null>(null);
  const [dragState, setDragState] = useState<DragState | null>(null);

  const [userArrows, setUserArrows] = useState<UserArrow[]>([]);
  const [userHighlights, setUserHighlights] = useState<UserHighlight[]>([]);
  const [rightDrag, setRightDrag] = useState<RightDragState | null>(null);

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
    dragStateRef.current = null;
    setDragState(null);
    rightDragRef.current = null;
    setRightDrag(null);
    setUserArrows([]);
    setUserHighlights([]);
  }, [fen]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setPendingPromo(null);
        setSelectedSq(null);
        dragStateRef.current = null;
        setDragState(null);
        rightDragRef.current = null;
        setRightDrag(null);
        if (premoveQueue.length > 0) {
          onCancelPremoves?.();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [premoveQueue.length, onCancelPremoves]);

  useLayoutEffect(() => {
    if (!animateMoves || !lastMove || wasDragDropRef.current || premoveQueue.length > 0) {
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
  }, [fen, orientation, animateMoves, lastMove, premoveQueue.length]);

  const canAct = useMemo(() => {
    if (!interactive || chess.isGameOver()) return false;
    if (playerColor === "both") return true;
    return (chess.turn() === "w" ? "white" : "black") === playerColor;
  }, [interactive, chess, playerColor]);

  const isPremoveTurn = useMemo(() => {
    if (!premoveEnabled || canAct || chess.isGameOver()) return false;
    if (playerColor === "both") return false;
    return (chess.turn() === "w" ? "white" : "black") !== playerColor;
  }, [premoveEnabled, canAct, chess, playerColor]);

  const virtualState = useMemo(() => {
    if ((!isPremoveTurn && premoveQueue.length === 0) || playerColor === "both") return null;
    return buildVirtualBoardState(fen, premoveQueue, playerColor);
  }, [fen, premoveQueue, playerColor, isPremoveTurn]);

  const premoveSquares = useMemo(() => {
    const set = new Set<string>();
    for (const pm of premoveQueue) {
      set.add(pm.from);
      set.add(pm.to);
    }
    return set;
  }, [premoveQueue]);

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

  const premoveTargets = useMemo(() => {
    if (
      !isPremoveTurn ||
      !selectedSq ||
      !virtualState ||
      playerColor === "both" ||
      premoveQueue.length >= MAX_PREMOVE_QUEUE
    ) {
      return new Set<Square>();
    }
    return getPremoveTargets(virtualState.board, selectedSq as Square, playerColor, virtualState.castling);
  }, [isPremoveTurn, selectedSq, virtualState, playerColor, premoveQueue.length]);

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
    if (premoveQueue.length > 0 && virtualState) {
      for (const [sq, cell] of virtualState.board.entries()) {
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
      return out;
    }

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
  }, [chess, orientation, premoveQueue.length, virtualState]);

  const trySubmitMove = useCallback(
    (fromSq: string, toSq: string) => {
      if (!canAct || !onMove) return;
      const moves = chess.moves({ square: fromSq as Square, verbose: true });
      const matching = moves.filter((m) => m.to === toSq);
      if (matching.length === 0) return;
      if (matching.some((m) => m.promotion)) {
        setPendingPromo({ from: fromSq, to: toSq, color: chess.turn(), isPremove: false });
        setSelectedSq(null);
        return;
      }
      setSelectedSq(null);
      onMove(fromSq, toSq);
    },
    [canAct, onMove, chess]
  );

  const trySubmitPremove = useCallback(
    (fromSq: Square, toSq: Square): boolean => {
      if (!isPremoveTurn || !virtualState || playerColor === "both" || !onQueuePremove) return false;
      if (premoveQueue.length >= MAX_PREMOVE_QUEUE) return false;

      const validTargets = getPremoveTargets(virtualState.board, fromSq, playerColor, virtualState.castling);
      if (!validTargets.has(toSq)) return false;

      const normalizedTo = normalizePremoveTarget(virtualState.board, fromSq, toSq, virtualState.castling);
      if (isPremovePromotion(virtualState.board, fromSq, normalizedTo)) {
        setPendingPromo({
          from: fromSq,
          to: normalizedTo,
          color: playerColor === "white" ? "w" : "b",
          isPremove: true,
        });
        setSelectedSq(null);
        return true;
      }

      setSelectedSq(null);
      onQueuePremove({ from: fromSq, to: normalizedTo });
      return true;
    },
    [isPremoveTurn, virtualState, playerColor, onQueuePremove, premoveQueue.length]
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

  const clearUserAnnotations = useCallback(() => {
    setUserArrows((prev) => (prev.length > 0 ? [] : prev));
    setUserHighlights((prev) => (prev.length > 0 ? [] : prev));
    rightDragRef.current = null;
    setRightDrag(null);
  }, []);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button === 2) {
      e.preventDefault();
      if (premoveQueue.length > 0) {
        onCancelPremoves?.();
        setSelectedSq(null);
        setPendingPromo(null);
        dragStateRef.current = null;
        setDragState(null);
        return;
      }
      const pos = clientToGrid(e.clientX, e.clientY);
      if (!pos) return;
      const sq = gridToSquare(pos.row, pos.col, orientation);
      const nextDrag: RightDragState = {
        from: sq,
        current: sq,
        ctrlKey: e.ctrlKey,
        shiftKey: e.shiftKey,
        altKey: e.altKey,
      };
      rightDragRef.current = nextDrag;
      setRightDrag(nextDrag);
      return;
    }

    if (e.button !== 0) return;
    clearUserAnnotations();
    if (pendingPromo) return;

    const pos = clientToGrid(e.clientX, e.clientY);
    if (!pos) return;
    const sq = gridToSquare(pos.row, pos.col, orientation);

    if (canAct) {
      const pieceAtSq = chess.get(sq);
      const stm = chess.turn();

      if (selectedSq && selectedSq !== sq && legalTargets.has(sq)) {
        trySubmitMove(selectedSq, sq);
        return;
      }

      if (pieceAtSq && pieceAtSq.color === stm) {
        const wasSelected = selectedSq === sq;
        setSelectedSq(sq);
        const pKey = `${pieceAtSq.color}${pieceAtSq.type.toUpperCase()}` as PieceKey;
        const nextDrag: DragState = {
          from: sq,
          pieceKey: pKey,
          xPct: pos.xPct,
          yPct: pos.yPct,
          startXPct: pos.xPct,
          startYPct: pos.yPct,
          moved: false,
          wasSelectedBeforeDown: wasSelected,
          mode: "move",
        };
        dragStateRef.current = nextDrag;
        setDragState(nextDrag);
      } else {
        setSelectedSq(null);
      }
      return;
    }

    if (isPremoveTurn && virtualState && playerColor !== "both") {
      const myChar = playerColor === "white" ? "w" : "b";
      const vPiece = virtualState.board.get(sq);

      if (selectedSq && selectedSq !== sq && premoveTargets.has(sq)) {
        trySubmitPremove(selectedSq as Square, sq);
        return;
      }

      if (vPiece && vPiece.color === myChar && premoveQueue.length < MAX_PREMOVE_QUEUE) {
        const wasSelected = selectedSq === sq;
        setSelectedSq(sq);
        const pKey = `${vPiece.color}${vPiece.type.toUpperCase()}` as PieceKey;
        const nextDrag: DragState = {
          from: sq,
          pieceKey: pKey,
          xPct: pos.xPct,
          yPct: pos.yPct,
          startXPct: pos.xPct,
          startYPct: pos.yPct,
          moved: false,
          wasSelectedBeforeDown: wasSelected,
          mode: "premove",
        };
        dragStateRef.current = nextDrag;
        setDragState(nextDrag);
      } else {
        setSelectedSq(null);
        if (premoveQueue.length > 0) {
          onCancelPremoves?.();
        }
      }
      return;
    }

    setSelectedSq(null);
  };

  // Left-drag move & premove window listeners
  useEffect(() => {
    if (!dragState) return;
    const handleMove = (e: PointerEvent) => {
      const pos = clientToGrid(e.clientX, e.clientY);
      if (!pos) return;
      const cur = dragStateRef.current;
      if (!cur) return;
      const hasMoved =
        cur.moved ||
        Math.abs(pos.xPct - cur.startXPct) > 0.8 ||
        Math.abs(pos.yPct - cur.startYPct) > 0.8;
      const updated: DragState = {
        ...cur,
        xPct: pos.xPct,
        yPct: pos.yPct,
        moved: hasMoved,
      };
      dragStateRef.current = updated;
      setDragState(updated);
    };

    const handleUp = (e: PointerEvent) => {
      if (e.button !== 0 && e.type === "pointerup") return;
      const prev = dragStateRef.current;
      dragStateRef.current = null;
      setDragState(null);
      if (!prev) return;

      const pos = clientToGrid(e.clientX, e.clientY);
      if (pos && prev.moved) {
        const dropSq = gridToSquare(pos.row, pos.col, orientation);
        if (dropSq !== prev.from) {
          if (prev.mode === "move") {
            wasDragDropRef.current = true;
            trySubmitMove(prev.from, dropSq);
          } else {
            const ok = trySubmitPremove(prev.from as Square, dropSq);
            if (!ok && premoveQueue.length > 0) {
              setSelectedSq(null);
              onCancelPremoves?.();
            }
          }
          return;
        }
        if (prev.mode === "premove" && premoveSquares.has(prev.from)) {
          setSelectedSq(null);
          onCancelPremoves?.();
        }
        return;
      }

      if (prev.wasSelectedBeforeDown) {
        setSelectedSq(null);
        if (prev.mode === "premove" && premoveQueue.length > 0 && premoveSquares.has(prev.from)) {
          onCancelPremoves?.();
        }
      }
    };

    window.addEventListener("pointermove", handleMove);
    window.addEventListener("pointerup", handleUp);
    window.addEventListener("pointercancel", handleUp);
    return () => {
      window.removeEventListener("pointermove", handleMove);
      window.removeEventListener("pointerup", handleUp);
      window.removeEventListener("pointercancel", handleUp);
    };
  }, [
    dragState !== null,
    clientToGrid,
    orientation,
    trySubmitMove,
    trySubmitPremove,
    premoveQueue.length,
    premoveSquares,
    onCancelPremoves,
  ]);

  // Right-drag annotation window listeners
  useEffect(() => {
    if (!rightDrag) return;
    const handleMove = (e: PointerEvent) => {
      const pos = clientToGrid(e.clientX, e.clientY);
      const cur = rightDragRef.current;
      if (!cur) return;
      const nextSq = pos ? gridToSquare(pos.row, pos.col, orientation) : cur.current;
      const updated: RightDragState = {
        ...cur,
        current: nextSq,
        ctrlKey: e.ctrlKey,
        shiftKey: e.shiftKey,
        altKey: e.altKey,
      };
      rightDragRef.current = updated;
      setRightDrag(updated);
    };

    const handleModifiers = (e: KeyboardEvent) => {
      const cur = rightDragRef.current;
      if (!cur) return;
      const updated: RightDragState = {
        ...cur,
        ctrlKey: e.ctrlKey,
        shiftKey: e.shiftKey,
        altKey: e.altKey,
      };
      rightDragRef.current = updated;
      setRightDrag(updated);
    };

    const handleUp = (e: PointerEvent) => {
      if (e.button !== 2) return;
      const prev = rightDragRef.current;
      rightDragRef.current = null;
      setRightDrag(null);
      if (!prev) return;

      const pos = clientToGrid(e.clientX, e.clientY);
      const endSq = pos ? gridToSquare(pos.row, pos.col, orientation) : prev.current;
      const mods = { ctrlKey: e.ctrlKey, shiftKey: e.shiftKey, altKey: e.altKey };

      if (endSq === prev.from) {
        const hlColor = resolveHighlightColor(mods);
        setUserHighlights((list) => {
          const idx = list.findIndex((h) => h.square === endSq);
          if (idx === -1) return [...list, { square: endSq, color: hlColor }];
          if (list[idx].color === hlColor) return list.filter((_, i) => i !== idx);
          return list.map((h, i) => (i === idx ? { square: endSq, color: hlColor } : h));
        });
      } else {
        const arrowColor = resolveArrowColor(mods);
        setUserArrows((list) => {
          const idx = list.findIndex((a) => a.from === prev.from && a.to === endSq);
          if (idx === -1) return [...list, { from: prev.from, to: endSq, color: arrowColor }];
          if (list[idx].color === arrowColor) return list.filter((_, i) => i !== idx);
          return list.map((a, i) => (i === idx ? { from: prev.from, to: endSq, color: arrowColor } : a));
        });
      }
    };

    const handleCancel = () => {
      rightDragRef.current = null;
      setRightDrag(null);
    };

    window.addEventListener("pointermove", handleMove);
    window.addEventListener("keydown", handleModifiers);
    window.addEventListener("keyup", handleModifiers);
    window.addEventListener("pointerup", handleUp);
    window.addEventListener("pointercancel", handleCancel);
    return () => {
      window.removeEventListener("pointermove", handleMove);
      window.removeEventListener("keydown", handleModifiers);
      window.removeEventListener("keyup", handleModifiers);
      window.removeEventListener("pointerup", handleUp);
      window.removeEventListener("pointercancel", handleCancel);
    };
  }, [rightDrag !== null, clientToGrid, orientation]);

  const userHighlightMap = useMemo(() => {
    const map = new Map<string, AnnotationColorKey>();
    for (const h of userHighlights) {
      map.set(h.square, h.color);
    }
    return map;
  }, [userHighlights]);

  const badgeGrid = useMemo(() => {
    if (!badgeOverlay) return null;
    return squareToGrid(badgeOverlay.square, orientation);
  }, [badgeOverlay, orientation]);

  const hasAnyArrow = Boolean(bestArrow) || userArrows.length > 0 || Boolean(rightDrag && rightDrag.current !== rightDrag.from);

  return (
    <div
      ref={boardRef}
      className="chessboard-frame"
      onPointerDown={handlePointerDown}
      onContextMenu={(e) => e.preventDefault()}
    >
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
          const isPremoveTarget = premoveTargets.has(sq);
          const isPremoveSq = premoveSquares.has(sq);
          const userHlColor = userHighlightMap.get(sq);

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
              {userHlColor && (
                <span
                  className="sq-user-highlight"
                  data-user-highlight={userHlColor}
                  style={{ backgroundColor: HIGHLIGHT_RGBA[userHlColor] }}
                />
              )}
              {isPremoveSq && (
                <span className="sq-premove-overlay" data-premove-highlight="true" />
              )}
              {col === 0 && <span className={`coord-rank ${coordCls}`}>{rankLabel}</span>}
              {row === 7 && <span className={`coord-file ${coordCls}`}>{fileLabel}</span>}
              {targetInfo && !targetInfo.capture && <span className="legal-dot" />}
              {targetInfo && targetInfo.capture && <span className="legal-ring" />}
              {!targetInfo && isPremoveTarget && (
                <span className="legal-dot" data-premove-target={sq} />
              )}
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
            animateMoves && premoveQueue.length === 0 && !isBeingDragged && !isStartingSlide ? "is-animated" : "",
            isBeingDragged ? "is-dragging" : "",
          ]
            .filter(Boolean)
            .join(" ");

          return (
            <div
              key={item.id}
              className={spriteCls}
              data-piece-square={item.square}
              data-piece-key={item.pieceKey}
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

      {/* Unified SVG Arrows Overlay (Engine Best Move + User Annotations + Live Right-Drag Preview) */}
      {hasAnyArrow && (
        <svg viewBox="0 0 800 800" className="board-arrows-svg" aria-hidden="true">
          {bestArrow &&
            (() => {
              const { rgb, opacity } = splitColorOpacity(bestArrow.color, "rgb(129, 182, 76)", 0.85);
              return renderArrow(
                `best-${bestArrow.from}-${bestArrow.to}`,
                bestArrow.from,
                bestArrow.to,
                rgb,
                opacity,
                orientation,
                "best",
                "best"
              );
            })()}
          {userArrows.map((arrow) =>
            renderArrow(
              `user-${arrow.from}-${arrow.to}`,
              arrow.from,
              arrow.to,
              ARROW_RGB[arrow.color],
              ARROW_OPACITY,
              orientation,
              "user",
              arrow.color
            )
          )}
          {rightDrag &&
            rightDrag.current !== rightDrag.from &&
            (() => {
              const previewColor = resolveArrowColor(rightDrag);
              return renderArrow(
                `preview-${rightDrag.from}-${rightDrag.current}`,
                rightDrag.from,
                rightDrag.current,
                ARROW_RGB[previewColor],
                ARROW_OPACITY,
                orientation,
                "preview",
                previewColor
              );
            })()}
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

      {/* Pawn Promotion Modal (Normal Move or Premove) */}
      {pendingPromo && (
        <div
          className="modal-backdrop"
          onPointerDown={(e) => e.stopPropagation()}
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
                      const { from, to, isPremove } = pendingPromo;
                      setPendingPromo(null);
                      if (isPremove) {
                        onQueuePremove?.({
                          from: from as Square,
                          to: to as Square,
                          promotion: promoChar as PieceSymbol,
                        });
                      } else {
                        onMove?.(from, to, promoChar);
                      }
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
