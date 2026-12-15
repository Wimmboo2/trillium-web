import React from "react";
import type { SideColor } from "../types/chess";

interface EvalBarProps {
  visible: boolean;
  whiteWinPct: number;
  cpWhite: number;
  orientation: SideColor;
}

function formatEvalText(cpWhite: number, whiteWinPct: number): string {
  if (Math.abs(cpWhite) >= 5000) {
    return "M";
  }
  const pawns = cpWhite / 100;
  if (Math.abs(pawns) >= 10) {
    return `${pawns >= 0 ? "+" : ""}${Math.round(pawns)}`;
  }
  if (Math.abs(pawns) < 0.05 && Math.abs(whiteWinPct - 50) < 2) {
    return "0.0";
  }
  return `${pawns >= 0 ? "+" : ""}${pawns.toFixed(1)}`;
}

export const EvalBar: React.FC<EvalBarProps> = ({
  visible,
  whiteWinPct,
  cpWhite,
  orientation,
}) => {
  const clamped = Math.min(97, Math.max(3, whiteWinPct));
  const whiteAhead = whiteWinPct >= 50;
  const label = formatEvalText(cpWhite, whiteWinPct);

  // When White is at bottom, white bar fills from bottom; when flipped, fills from top via flex-direction.
  const whiteHeight = orientation === "white" ? clamped : 100 - clamped;
  const showAtBottom = orientation === "white" ? whiteAhead : !whiteAhead;

  return (
    <div className={`eval-bar-slot${visible ? "" : " is-hidden"}`} aria-hidden={!visible}>
      <div
        className="eval-bar"
        style={{
          backgroundColor: orientation === "white" ? "#1f1e1b" : "#ebe9e6",
        }}
        title={`White win probability: ${whiteWinPct.toFixed(1)}% (${cpWhite >= 0 ? "+" : ""}${(cpWhite / 100).toFixed(2)})`}
      >
        <div
          className="eval-bar-white"
          style={{
            height: `${whiteHeight}%`,
            backgroundColor: orientation === "white" ? "#ebe9e6" : "#1f1e1b",
          }}
        />
        <span
          className={`eval-bar-label tabular-nums ${showAtBottom ? "is-bottom" : "is-top"}`}
          style={{
            color:
              orientation === "white"
                ? showAtBottom
                  ? "#262421"
                  : "#ebe9e6"
                : showAtBottom
                  ? "#ebe9e6"
                  : "#262421",
          }}
        >
          {label}
        </span>
      </div>
    </div>
  );
};
