import { Chess, type PieceSymbol, type Square } from "chess.js";
import type { SideColor } from "../types/chess";

export const MAX_PREMOVE_QUEUE = 10;
export const PREMOVES_STORAGE_KEY = "trillium_premoves_enabled";

const FILES = ["a", "b", "c", "d", "e", "f", "g", "h"] as const;

export interface PremoveEntry {
  from: Square;
  to: Square;
  promotion?: PieceSymbol;
}

export interface VirtualPiece {
  type: PieceSymbol;
  color: "w" | "b";
}

export type VirtualBoard = Map<Square, VirtualPiece>;

export interface CastlingRights {
  kingside: boolean;
  queenside: boolean;
}

export function loadPremovesEnabled(): boolean {
  if (typeof window === "undefined") return true;
  try {
    return localStorage.getItem(PREMOVES_STORAGE_KEY) !== "0";
  } catch {
    return true;
  }
}

export function savePremovesEnabled(enabled: boolean): void {
  if (typeof window === "undefined") return;
  try {
    localStorage.setItem(PREMOVES_STORAGE_KEY, enabled ? "1" : "0");
  } catch {
    // ignore storage errors
  }
}

export function extractCastlingRights(fen: string, playerColor: SideColor): CastlingRights {
  const parts = fen.trim().split(/\s+/);
  const rightsField = parts[2] ?? "-";
  if (playerColor === "white") {
    return {
      kingside: rightsField.includes("K"),
      queenside: rightsField.includes("Q"),
    };
  }
  return {
    kingside: rightsField.includes("k"),
    queenside: rightsField.includes("q"),
  };
}

function toSquare(file: number, rank: number): Square | null {
  if (file < 0 || file > 7 || rank < 0 || rank > 7) return null;
  return `${FILES[file]}${rank + 1}` as Square;
}

export function buildVirtualBoardState(
  fen: string,
  queue: PremoveEntry[],
  playerColor: SideColor
): { board: VirtualBoard; castling: CastlingRights } {
  let chess: Chess;
  try {
    chess = new Chess(fen);
  } catch {
    chess = new Chess();
  }

  const board: VirtualBoard = new Map();
  const grid = chess.board();
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const cell = grid[r][c];
      if (!cell) continue;
      const sq = `${FILES[c]}${8 - r}` as Square;
      board.set(sq, { type: cell.type, color: cell.color });
    }
  }

  const castling = extractCastlingRights(chess.fen(), playerColor);
  const myChar = playerColor === "white" ? "w" : "b";

  for (const pm of queue) {
    const moving = board.get(pm.from);
    if (!moving) continue;

    board.delete(pm.from);

    if (moving.color === myChar) {
      if (moving.type === "k") {
        if (moving.color === "w" && pm.from === "e1") {
          castling.kingside = false;
          castling.queenside = false;
          if (pm.to === "g1") {
            const rook = board.get("h1");
            if (rook && rook.type === "r" && rook.color === "w") {
              board.delete("h1");
              board.set("f1", rook);
            }
          } else if (pm.to === "c1") {
            const rook = board.get("a1");
            if (rook && rook.type === "r" && rook.color === "w") {
              board.delete("a1");
              board.set("d1", rook);
            }
          }
        } else if (moving.color === "b" && pm.from === "e8") {
          castling.kingside = false;
          castling.queenside = false;
          if (pm.to === "g8") {
            const rook = board.get("h8");
            if (rook && rook.type === "r" && rook.color === "b") {
              board.delete("h8");
              board.set("f8", rook);
            }
          } else if (pm.to === "c8") {
            const rook = board.get("a8");
            if (rook && rook.type === "r" && rook.color === "b") {
              board.delete("a8");
              board.set("d8", rook);
            }
          }
        }
      } else if (moving.type === "r") {
        if (moving.color === "w") {
          if (pm.from === "h1") castling.kingside = false;
          if (pm.from === "a1") castling.queenside = false;
        } else {
          if (pm.from === "h8") castling.kingside = false;
          if (pm.from === "a8") castling.queenside = false;
        }
      }
    }

    const nextType: PieceSymbol = moving.type === "p" && pm.promotion ? pm.promotion : moving.type;
    board.set(pm.to, { type: nextType, color: moving.color });
  }

  return { board, castling };
}

export function getPremoveTargets(
  virtualBoard: VirtualBoard,
  fromSquare: Square,
  playerColor: SideColor,
  castling?: CastlingRights
): Set<Square> {
  const targets = new Set<Square>();
  const piece = virtualBoard.get(fromSquare);
  const myChar = playerColor === "white" ? "w" : "b";
  if (!piece || piece.color !== myChar) return targets;

  const file = fromSquare.charCodeAt(0) - 97;
  const rank = Number(fromSquare[1]) - 1;

  const addIfInBounds = (f: number, r: number) => {
    const sq = toSquare(f, r);
    if (sq && sq !== fromSquare) {
      targets.add(sq);
    }
  };

  const addRay = (df: number, dr: number) => {
    let f = file + df;
    let r = rank + dr;
    while (f >= 0 && f <= 7 && r >= 0 && r <= 7) {
      addIfInBounds(f, r);
      f += df;
      r += dr;
    }
  };

  switch (piece.type) {
    case "p": {
      const dir = piece.color === "w" ? 1 : -1;
      const startRank = piece.color === "w" ? 1 : 6;
      addIfInBounds(file, rank + dir);
      if (rank === startRank) {
        addIfInBounds(file, rank + 2 * dir);
      }
      addIfInBounds(file - 1, rank + dir);
      addIfInBounds(file + 1, rank + dir);
      break;
    }
    case "n": {
      const jumps = [
        [-2, -1],
        [-2, 1],
        [-1, -2],
        [-1, 2],
        [1, -2],
        [1, 2],
        [2, -1],
        [2, 1],
      ];
      for (const [df, dr] of jumps) {
        addIfInBounds(file + df, rank + dr);
      }
      break;
    }
    case "b": {
      addRay(-1, -1);
      addRay(-1, 1);
      addRay(1, -1);
      addRay(1, 1);
      break;
    }
    case "r": {
      addRay(-1, 0);
      addRay(1, 0);
      addRay(0, -1);
      addRay(0, 1);
      break;
    }
    case "q": {
      addRay(-1, -1);
      addRay(-1, 1);
      addRay(1, -1);
      addRay(1, 1);
      addRay(-1, 0);
      addRay(1, 0);
      addRay(0, -1);
      addRay(0, 1);
      break;
    }
    case "k": {
      for (let df = -1; df <= 1; df++) {
        for (let dr = -1; dr <= 1; dr++) {
          if (df !== 0 || dr !== 0) {
            addIfInBounds(file + df, rank + dr);
          }
        }
      }
      if (piece.color === "w" && fromSquare === "e1") {
        if (castling?.kingside) {
          targets.add("g1");
          targets.add("h1");
        }
        if (castling?.queenside) {
          targets.add("c1");
          targets.add("a1");
        }
      } else if (piece.color === "b" && fromSquare === "e8") {
        if (castling?.kingside) {
          targets.add("g8");
          targets.add("h8");
        }
        if (castling?.queenside) {
          targets.add("c8");
          targets.add("a8");
        }
      }
      break;
    }
  }

  targets.delete(fromSquare);
  return targets;
}

export function normalizePremoveTarget(
  virtualBoard: VirtualBoard,
  from: Square,
  to: Square,
  castling: CastlingRights
): Square {
  const piece = virtualBoard.get(from);
  if (!piece || piece.type !== "k") return to;

  if (piece.color === "w" && from === "e1") {
    if (to === "h1" && castling.kingside) return "g1";
    if (to === "a1" && castling.queenside) return "c1";
  } else if (piece.color === "b" && from === "e8") {
    if (to === "h8" && castling.kingside) return "g8";
    if (to === "a8" && castling.queenside) return "c8";
  }
  return to;
}

export function isPremovePromotion(virtualBoard: VirtualBoard, from: Square, to: Square): boolean {
  const piece = virtualBoard.get(from);
  if (!piece || piece.type !== "p") return false;
  const targetRank = to[1];
  return (piece.color === "w" && targetRank === "8") || (piece.color === "b" && targetRank === "1");
}
