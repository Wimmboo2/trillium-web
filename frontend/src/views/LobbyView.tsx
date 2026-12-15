import React from "react";
import { Cpu, Handshake, History, Search, SlidersHorizontal, Volume2, VolumeX } from "lucide-react";
import { ChessPieceSvg } from "../assets/pieces";
import { BoardWorkspace } from "../components/BoardWorkspace";
import { backendDisplayLabel } from "../engine/adapter";
import type { BackendConfig, EngineHealth, ViewMode } from "../types/chess";

const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

interface LobbyViewProps {
  backendConfig: BackendConfig;
  health: EngineHealth | null;
  roomsStarting?: boolean;
  muted: boolean;
  onToggleMute: () => void;
  onNavigate: (mode: ViewMode) => void;
  onOpenHistory: () => void;
  onOpenCompute: () => void;
}

export const LobbyView: React.FC<LobbyViewProps> = ({
  backendConfig,
  health,
  roomsStarting = false,
  muted,
  onToggleMute,
  onNavigate,
  onOpenHistory,
  onOpenCompute,
}) => {
  const dotClass =
    health?.status === "ready"
      ? "status-dot is-ready"
      : health?.status === "error"
      ? "status-dot is-err"
      : "status-dot is-warn";

  const deviceSummary = health?.loaded
    ? health.is_mock
      ? `${backendDisplayLabel(backendConfig)} · Preview`
      : `${backendDisplayLabel(backendConfig)} · ${health.device.includes("cuda") ? "GPU" : "CPU"}`
    : backendDisplayLabel(backendConfig);

  return (
    <BoardWorkspace
      fen={START_FEN}
      orientation="white"
      interactive={false}
      evalVisible={false}
      whiteWinPct={50}
      cpWhite={0}
      whitePlayer={{ name: "You", subtitle: "White" }}
      blackPlayer={{ name: "Trillium-75M", subtitle: "3157 Elo", isBot: true }}
    >
      <div className="panel-header">
        <div className="panel-title-row">
          <div style={{ width: 26, height: 26, flexShrink: 0 }}>
            <ChessPieceSvg piece="wN" />
          </div>
          <h1 className="panel-title">Play Chess</h1>
        </div>
        <button
          type="button"
          className="btn-icon"
          onClick={onToggleMute}
          title={muted ? "Unmute move sounds" : "Mute move sounds"}
          aria-label={muted ? "Unmute move sounds" : "Mute move sounds"}
        >
          {muted ? <VolumeX size={16} strokeWidth={1.75} /> : <Volume2 size={16} strokeWidth={1.75} />}
        </button>
      </div>

      <div className="panel-body">
        <div className="lobby-cards">
          <button type="button" className="lobby-card" onClick={() => onNavigate("bot")}>
            <div className="lobby-card-icon">
              <Cpu size={20} strokeWidth={1.75} />
            </div>
            <div>
              <div className="lobby-card-title">Play Bot</div>
              <div className="lobby-card-desc">
                Challenge Trillium-75M from 250 to 3200 Elo
              </div>
            </div>
          </button>

          <button type="button" className="lobby-card" onClick={() => onNavigate("friend")}>
            <div className="lobby-card-icon">
              <Handshake size={20} strokeWidth={1.75} />
            </div>
            <div>
              <div className="lobby-card-title">Play with Friend</div>
              <div className="lobby-card-desc">
                Create a private room, share a code, and review at the end
              </div>
            </div>
          </button>

          <button type="button" className="lobby-card" onClick={() => onNavigate("review")}>
            <div className="lobby-card-icon">
              <Search size={20} strokeWidth={1.75} />
            </div>
            <div>
              <div className="lobby-card-title">Game Review</div>
              <div className="lobby-card-desc">
                Analyze any game or FEN with Trillium Coach
              </div>
            </div>
          </button>
        </div>

        {roomsStarting && (
          <div
            className="inline-banner"
            role="status"
            style={{ display: "flex", alignItems: "flex-start", gap: 8 }}
          >
            <span className="status-dot is-warn" style={{ marginTop: 4 }} />
            <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
              <span style={{ fontWeight: 600 }}>Backend service is starting...</span>
              <span style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                Waking the free-tier room server (may take up to a minute).
              </span>
            </div>
          </div>
        )}

        <div
          style={{
            marginTop: "auto",
            paddingTop: 12,
            borderTop: "1px solid var(--border-subtle)",
            display: "flex",
            flexDirection: "column",
            gap: 4,
          }}
        >
          <div style={{ fontSize: 12.5, fontWeight: 600, color: "var(--text-primary)" }}>
            Trillium-75M Chessformer
          </div>
          <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
            77.2M parameter transformer trained to 130,000 steps and calibrated at 3,157 Elo against Stockfish 19.
          </div>
        </div>
      </div>

      <div className="panel-footer">
        <button type="button" className="footer-link-btn" onClick={onOpenHistory}>
          <History size={15} strokeWidth={1.75} />
          <span>Game History</span>
        </button>

        <button type="button" className="footer-link-btn" onClick={onOpenCompute}>
          <span className={dotClass} />
          <span>{deviceSummary}</span>
          <SlidersHorizontal size={14} strokeWidth={1.75} />
        </button>
      </div>
    </BoardWorkspace>
  );
};
