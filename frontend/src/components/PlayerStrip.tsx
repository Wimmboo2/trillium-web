import React, { useMemo } from "react";
import { Chess } from "chess.js";
import { Cpu, User } from "lucide-react";
import { ChessPieceSvg, type PieceKey } from "../assets/pieces";
import type { SideColor } from "../types/chess";

interface PlayerStripProps {
  name: string;
  subtitle?: string;
  side: SideColor;
  isBot?: boolean;
  isThinking?: boolean;
  fen: string;
  clockMs?: number | null;
  clockActive?: boolean;
  disconnected?: boolean;
}

const START_COUNTS: Record<"p" | "n" | "b" | "r" | "q", number> = {
  p: 8,
  n: 2,
  b: 2,
  r: 2,
  q: 1,
};

const VALS: Record<"p" | "n" | "b" | "r" | "q", number> = {
  p: 1,
  n: 3,
  b: 3,
  r: 5,
  q: 9,
};

function formatClock(ms: number): string {
  const totalSec = Math.max(0, Math.ceil(ms / 1000));
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

export const PlayerStrip: React.FC<PlayerStripProps> = ({
  name,
  subtitle,
  side,
  isBot = false,
  isThinking = false,
  fen,
  clockMs = null,
  clockActive = false,
  disconnected = false,
}) => {
  const { capturedPieces, advantage } = useMemo(() => {
    let b: Chess;
    try {
      b = new Chess(fen);
    } catch {
      return { capturedPieces: [] as PieceKey[], advantage: 0 };
    }
    const curCounts: Record<"w" | "b", Record<"p" | "n" | "b" | "r" | "q", number>> = {
      w: { p: 0, n: 0, b: 0, r: 0, q: 0 },
      b: { p: 0, n: 0, b: 0, r: 0, q: 0 },
    };
    let wMat = 0;
    let bMat = 0;
    for (const row of b.board()) {
      for (const cell of row) {
        if (!cell || cell.type === "k") continue;
        curCounts[cell.color][cell.type] += 1;
        if (cell.color === "w") wMat += VALS[cell.type];
        else bMat += VALS[cell.type];
      }
    }
    const myColor = side === "white" ? "w" : "b";
    const oppColor = side === "white" ? "b" : "w";
    const list: PieceKey[] = [];
    for (const pt of ["q", "r", "b", "n", "p"] as const) {
      const missing = Math.max(0, START_COUNTS[pt] - curCounts[oppColor][pt]);
      for (let i = 0; i < missing; i++) {
        list.push(`${oppColor}${pt.toUpperCase()}` as PieceKey);
      }
    }
    const diff = myColor === "w" ? wMat - bMat : bMat - wMat;
    return { capturedPieces: list, advantage: diff > 0 ? diff : 0 };
  }, [fen, side]);

  const isLowClock = clockMs !== null && clockMs <= 20_000;

  return (
    <div className="strip-aligned">
      <div className="player-strip">
        <div className="player-ident">
          <div className="player-avatar">
            {isBot ? <Cpu size={16} strokeWidth={1.75} /> : <User size={16} strokeWidth={1.75} />}
          </div>
          <span className="player-name">{name}</span>
          {subtitle && <span className="player-elo tabular-nums">{subtitle}</span>}
          {isThinking && <span className="thinking-pulse" title="Trillium is calculating" />}
          {disconnected && (
            <span style={{ fontSize: 11, color: "var(--cls-mistake)", fontWeight: 600 }}>
              Reconnecting
            </span>
          )}
        </div>

        <div className="player-right">
          {(capturedPieces.length > 0 || advantage > 0) && (
            <div className="captured-row" aria-label="Captured material">
              {capturedPieces.slice(0, 10).map((pk, idx) => (
                <div key={`${pk}-${idx}`} className="captured-mini-piece">
                  <ChessPieceSvg piece={pk} />
                </div>
              ))}
              {advantage > 0 && <span className="material-adv tabular-nums">+{advantage}</span>}
            </div>
          )}

          {clockMs !== null && (
            <div
              className={`clock-box tabular-nums${clockActive ? " is-active" : ""}${
                clockActive && isLowClock ? " is-low" : ""
              }`}
            >
              {formatClock(clockMs)}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
