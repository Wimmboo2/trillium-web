import React from "react";
import { ChessBoard } from "./ChessBoard";
import { EvalBar } from "./EvalBar";
import { PlayerStrip } from "./PlayerStrip";
import type { PremoveEntry } from "../engine/premoves";
import type { MoveClassification, SideColor } from "../types/chess";

export interface StripPlayerInfo {
  name: string;
  subtitle?: string;
  isBot?: boolean;
  isThinking?: boolean;
  clockMs?: number | null;
  clockActive?: boolean;
  disconnected?: boolean;
}

interface BoardWorkspaceProps {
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
  evalVisible: boolean;
  whiteWinPct: number;
  cpWhite: number;
  whitePlayer: StripPlayerInfo;
  blackPlayer: StripPlayerInfo;
  children: React.ReactNode;
}

export const BoardWorkspace: React.FC<BoardWorkspaceProps> = ({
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
  evalVisible,
  whiteWinPct,
  cpWhite,
  whitePlayer,
  blackPlayer,
  children,
}) => {
  const topPlayer = orientation === "white" ? blackPlayer : whitePlayer;
  const topSide: SideColor = orientation === "white" ? "black" : "white";
  const bottomPlayer = orientation === "white" ? whitePlayer : blackPlayer;
  const bottomSide: SideColor = orientation === "white" ? "white" : "black";

  return (
    <div className="app-shell">
      <div className="workspace-grid">
        <div className="board-column">
          <PlayerStrip
            name={topPlayer.name}
            subtitle={topPlayer.subtitle}
            side={topSide}
            isBot={topPlayer.isBot}
            isThinking={topPlayer.isThinking}
            fen={fen}
            clockMs={topPlayer.clockMs}
            clockActive={topPlayer.clockActive}
            disconnected={topPlayer.disconnected}
          />

          <div className="board-row">
            <EvalBar
              visible={evalVisible}
              whiteWinPct={whiteWinPct}
              cpWhite={cpWhite}
              orientation={orientation}
            />
            <ChessBoard
              fen={fen}
              orientation={orientation}
              interactive={interactive}
              playerColor={playerColor}
              lastMove={lastMove}
              bestArrow={bestArrow}
              badgeOverlay={badgeOverlay}
              animateMoves={animateMoves}
              onMove={onMove}
              premoveEnabled={premoveEnabled}
              premoveQueue={premoveQueue}
              onQueuePremove={onQueuePremove}
              onCancelPremoves={onCancelPremoves}
            />
          </div>

          <PlayerStrip
            name={bottomPlayer.name}
            subtitle={bottomPlayer.subtitle}
            side={bottomSide}
            isBot={bottomPlayer.isBot}
            isThinking={bottomPlayer.isThinking}
            fen={fen}
            clockMs={bottomPlayer.clockMs}
            clockActive={bottomPlayer.clockActive}
            disconnected={bottomPlayer.disconnected}
          />
        </div>

        <aside className="side-panel">{children}</aside>
      </div>
    </div>
  );
};
