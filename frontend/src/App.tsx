import React, { useCallback, useEffect, useMemo, useState } from "react";
import { soundFX } from "./assets/sounds";
import { ComputeDrawer } from "./components/ComputeDrawer";
import { HistoryDrawer } from "./components/HistoryDrawer";
import { loadBackendConfig, saveBackendConfig, type EngineAdapter } from "./engine/adapter";
import { appendGameHistory, clearGameHistory, loadGameHistory } from "./engine/historyStore";
import { loadPremovesEnabled, savePremovesEnabled } from "./engine/premoves";
import { RemoteEngineAdapter } from "./engine/remoteAdapter";
import { ROOMS_HTTP_BASE } from "./engine/roomsConfig";
import { WebGpuEngineAdapter } from "./engine/webgpuAdapter";
import type { BackendConfig, EngineHealth, StoredGameRecord, ViewMode } from "./types/chess";
import { GameReviewView } from "./views/GameReviewView";
import { LobbyView } from "./views/LobbyView";
import { PlayBotView } from "./views/PlayBotView";
import { PlayFriendView } from "./views/PlayFriendView";

function readInitialRoomFromUrl(): string | null {
  try {
    const params = new URLSearchParams(window.location.search);
    const code = params.get("room")?.trim().toUpperCase();
    return code && code.length >= 4 ? code : null;
  } catch {
    return null;
  }
}

export const App: React.FC = () => {
  const initialRoom = useMemo(() => readInitialRoomFromUrl(), []);
  const [mode, setMode] = useState<ViewMode>(initialRoom ? "friend" : "lobby");
  const [reviewPgn, setReviewPgn] = useState<string | null>(null);
  const [backendConfig, setBackendConfig] = useState<BackendConfig>(() => loadBackendConfig());
  const [health, setHealth] = useState<EngineHealth | null>(null);
  const [roomsStarting, setRoomsStarting] = useState<boolean>(false);
  const [onnxProgress, setOnnxProgress] = useState<number | null>(null);
  const [history, setHistory] = useState<StoredGameRecord[]>(() => loadGameHistory());

  const [computeOpen, setComputeOpen] = useState<boolean>(false);
  const [historyOpen, setHistoryOpen] = useState<boolean>(false);
  const [muted, setMuted] = useState<boolean>(soundFX.muted);
  const [premovesEnabled, setPremovesEnabled] = useState<boolean>(() => loadPremovesEnabled());

  const buildAdapter = useCallback((cfg: BackendConfig): EngineAdapter => {
    if (cfg.kind === "webgpu") {
      return new WebGpuEngineAdapter(cfg.onnxUrl, (pct) => setOnnxProgress(pct));
    }
    return new RemoteEngineAdapter(cfg);
  }, []);

  const adapter = useMemo(() => buildAdapter(backendConfig), [buildAdapter, backendConfig]);

  useEffect(() => {
    if (!ROOMS_HTTP_BASE) return;
    let cancelled = false;
    const showTimer = window.setTimeout(() => {
      if (!cancelled) setRoomsStarting(true);
    }, 350);

    const wakeRooms = async () => {
      const deadline = Date.now() + 90_000;
      while (!cancelled && Date.now() < deadline) {
        try {
          const resp = await fetch(`${ROOMS_HTTP_BASE}/api/health`, { method: "GET" });
          if (resp.ok) {
            window.clearTimeout(showTimer);
            if (!cancelled) setRoomsStarting(false);
            return;
          }
        } catch {
          // Render free instance may still be waking up
        }
        await new Promise((r) => window.setTimeout(r, 3000));
      }
      window.clearTimeout(showTimer);
      if (!cancelled) setRoomsStarting(false);
    };

    wakeRooms();
    return () => {
      cancelled = true;
      window.clearTimeout(showTimer);
    };
  }, []);

  useEffect(() => {
    if (backendConfig.kind === "webgpu") return;
    let active = true;
    adapter
      .health()
      .then((h) => {
        if (active) setHealth(h);
      })
      .catch(() => {
        if (active) setHealth(null);
      });
    return () => {
      active = false;
    };
  }, [adapter, backendConfig.kind]);

  const handleToggleMute = () => {
    const next = !muted;
    soundFX.setMuted(next);
    setMuted(next);
  };

  const handleTogglePremoves = () => {
    const next = !premovesEnabled;
    savePremovesEnabled(next);
    setPremovesEnabled(next);
  };

  const handleSaveConfig = (next: BackendConfig) => {
    setBackendConfig(next);
    saveBackendConfig(next);
  };

  const handleTestHealth = async (cfg: BackendConfig): Promise<EngineHealth> => {
    const testAdapter = buildAdapter(cfg);
    const res = await testAdapter.health();
    setHealth(res);
    return res;
  };

  const handleStartReview = (pgn: string) => {
    setReviewPgn(pgn);
    setMode("review");
  };

  const handleSaveGame = useCallback((rec: Omit<StoredGameRecord, "id" | "timestamp">) => {
    setHistory(appendGameHistory(rec));
  }, []);

  const handleClearHistory = () => {
    setHistory(clearGameHistory());
  };

  return (
    <>
      {mode === "lobby" && (
        <LobbyView
          backendConfig={backendConfig}
          health={health}
          roomsStarting={roomsStarting}
          muted={muted}
          onToggleMute={handleToggleMute}
          onNavigate={(nextMode) => {
            if (nextMode !== "review") setReviewPgn(null);
            setMode(nextMode);
          }}
          onOpenHistory={() => setHistoryOpen(true)}
          onOpenCompute={() => setComputeOpen(true)}
        />
      )}

      {mode === "bot" && (
        <PlayBotView
          adapter={adapter}
          muted={muted}
          onToggleMute={handleToggleMute}
          premovesEnabled={premovesEnabled}
          onTogglePremoves={handleTogglePremoves}
          onBack={() => setMode("lobby")}
          onOpenCompute={() => setComputeOpen(true)}
          onStartReview={handleStartReview}
          onSaveGame={handleSaveGame}
        />
      )}

      {mode === "friend" && (
        <PlayFriendView
          initialRoomCode={initialRoom}
          roomsStarting={roomsStarting}
          muted={muted}
          onToggleMute={handleToggleMute}
          premovesEnabled={premovesEnabled}
          onTogglePremoves={handleTogglePremoves}
          onBack={() => setMode("lobby")}
          onStartReview={handleStartReview}
          onSaveGame={handleSaveGame}
        />
      )}

      {mode === "review" && (
        <GameReviewView
          adapter={adapter}
          initialPgn={reviewPgn}
          muted={muted}
          onToggleMute={handleToggleMute}
          onBack={() => setMode("lobby")}
          onOpenCompute={() => setComputeOpen(true)}
        />
      )}

      <ComputeDrawer
        open={computeOpen}
        config={backendConfig}
        health={health}
        onnxProgress={onnxProgress}
        onClose={() => setComputeOpen(false)}
        onSaveConfig={handleSaveConfig}
        onTestHealth={handleTestHealth}
      />

      <HistoryDrawer
        open={historyOpen}
        games={history}
        onClose={() => setHistoryOpen(false)}
        onReviewGame={handleStartReview}
        onClearHistory={handleClearHistory}
      />
    </>
  );
};
