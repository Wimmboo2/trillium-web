import React, { useState } from "react";
import { Copy, History, Search, Trash2, X } from "lucide-react";
import type { StoredGameRecord } from "../types/chess";

interface HistoryDrawerProps {
  open: boolean;
  games: StoredGameRecord[];
  onClose: () => void;
  onReviewGame: (pgn: string) => void;
  onClearHistory: () => void;
}

export const HistoryDrawer: React.FC<HistoryDrawerProps> = ({
  open,
  games,
  onClose,
  onReviewGame,
  onClearHistory,
}) => {
  const [copiedId, setCopiedId] = useState<string | null>(null);

  if (!open) return null;

  const handleCopy = async (g: StoredGameRecord) => {
    try {
      await navigator.clipboard.writeText(g.pgn);
      setCopiedId(g.id);
      setTimeout(() => setCopiedId(null), 1500);
    } catch {
      // ignore
    }
  };

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside
        className="drawer-panel"
        onClick={(e) => e.stopPropagation()}
        aria-label="Game History"
      >
        <div className="panel-header">
          <div className="panel-title-row">
            <History size={18} strokeWidth={1.75} />
            <h2 className="panel-title">Game History</h2>
          </div>
          <div style={{ display: "flex", gap: 6 }}>
            {games.length > 0 && (
              <button
                type="button"
                className="btn-icon"
                onClick={onClearHistory}
                title="Clear local history"
                aria-label="Clear local history"
              >
                <Trash2 size={15} strokeWidth={1.75} />
              </button>
            )}
            <button type="button" className="btn-icon" onClick={onClose} aria-label="Close">
              <X size={16} strokeWidth={1.75} />
            </button>
          </div>
        </div>

        <div className="panel-body">
          {games.length === 0 ? (
            <div className="inline-banner" style={{ color: "var(--text-secondary)" }}>
              No completed games saved in this browser yet. Finish a match vs Trillium or a friend to review it later.
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column" }}>
              {games.map((g, idx) => (
                <div
                  key={g.id}
                  style={{
                    padding: "11px 4px",
                    borderTop: idx === 0 ? "none" : "1px solid var(--border-subtle)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 6,
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
                    <span style={{ fontWeight: 700, fontSize: 13.5 }}>
                      {g.whiteName} vs {g.blackName}
                    </span>
                    <span className="mono tabular-nums" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                      {g.result}
                    </span>
                  </div>
                  <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
                    {g.termination} &middot; {new Date(g.timestamp).toLocaleDateString()}
                  </div>
                  <div style={{ display: "flex", gap: 8 }}>
                    <button
                      type="button"
                      className="btn-secondary"
                      style={{ height: 30, fontSize: 12 }}
                      onClick={() => {
                        onClose();
                        onReviewGame(g.pgn);
                      }}
                    >
                      <Search size={13} strokeWidth={1.75} />
                      Review
                    </button>
                    <button
                      type="button"
                      className="btn-secondary"
                      style={{ height: 30, fontSize: 12 }}
                      onClick={() => handleCopy(g)}
                    >
                      <Copy size={13} strokeWidth={1.75} />
                      {copiedId === g.id ? "Copied" : "Copy PGN"}
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </aside>
    </div>
  );
};
