import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Chess } from "chess.js";
import {
  ArrowLeft,
  Check,
  Copy,
  Flag,
  Handshake,
  RotateCcw,
  Search,
  Users,
  Volume2,
  VolumeX,
} from "lucide-react";
import { soundFX } from "../assets/sounds";
import { BoardWorkspace } from "../components/BoardWorkspace";
import { MAX_PREMOVE_QUEUE, type PremoveEntry } from "../engine/premoves";
import { getRoomsWsBase, ROOMS_HTTP_BASE } from "../engine/roomsConfig";
import type { RoomSnapshot, SideColor, StoredGameRecord } from "../types/chess";

const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const SESSION_KEY = "trillium_active_room_v1";

type TimeKey = "unlimited" | "3+2" | "5+0" | "10+0";
const TIME_OPTS: Record<TimeKey, { initial_sec: number | null; increment_sec: number }> = {
  unlimited: { initial_sec: null, increment_sec: 0 },
  "3+2": { initial_sec: 180, increment_sec: 2 },
  "5+0": { initial_sec: 300, increment_sec: 0 },
  "10+0": { initial_sec: 600, increment_sec: 0 },
};

interface PlayFriendViewProps {
  initialRoomCode?: string | null;
  roomsStarting?: boolean;
  muted: boolean;
  onToggleMute: () => void;
  premovesEnabled: boolean;
  onTogglePremoves: () => void;
  onBack: () => void;
  onStartReview: (pgn: string) => void;
  onSaveGame: (rec: Omit<StoredGameRecord, "id" | "timestamp">) => void;
}

export const PlayFriendView: React.FC<PlayFriendViewProps> = ({
  initialRoomCode = null,
  roomsStarting = false,
  muted,
  onToggleMute,
  premovesEnabled,
  onTogglePremoves,
  onBack,
  onStartReview,
  onSaveGame,
}) => {
  const [tab, setTab] = useState<"create" | "join">(initialRoomCode ? "join" : "create");
  const [playerName, setPlayerName] = useState<string>("Player");
  const [sidePref, setSidePref] = useState<"white" | "random" | "black">("white");
  const [timeKey, setTimeKey] = useState<TimeKey>("5+0");
  const [joinCode, setJoinCode] = useState<string>(initialRoomCode?.toUpperCase() ?? "");

  const [room, setRoom] = useState<RoomSnapshot | null>(null);
  const [myColor, setMyColor] = useState<SideColor>("white");
  const [orientation, setOrientation] = useState<SideColor>("white");
  const [wsState, setWsState] = useState<"idle" | "connecting" | "connected" | "reconnecting">("idle");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [copiedWhat, setCopiedWhat] = useState<"code" | "link" | null>(null);
  const [clockPair, setClockPair] = useState<{ white: number | null; black: number | null }>({
    white: null,
    black: null,
  });
  const [premoveQueue, setPremoveQueue] = useState<PremoveEntry[]>([]);
  const [animateMoves, setAnimateMoves] = useState<boolean>(true);

  const wsRef = useRef<WebSocket | null>(null);
  const lastSavedKeyRef = useRef<string>("");
  const activeMoveRef = useRef<HTMLButtonElement | null>(null);
  const premoveQueueRef = useRef<PremoveEntry[]>([]);
  const premovesEnabledRef = useRef<boolean>(premovesEnabled);
  premovesEnabledRef.current = premovesEnabled;
  const myColorRef = useRef<SideColor>(myColor);
  myColorRef.current = myColor;
  const prevRoomStatusRef = useRef<string | null>(null);
  const lastExecutedPremovePlyRef = useRef<number>(-1);
  const lastSentPremoveUciRef = useRef<string | null>(null);
  const lastGameOverSoundKeyRef = useRef<string | null>(null);

  const updatePremoveQueue = useCallback((next: PremoveEntry[]) => {
    premoveQueueRef.current = next;
    setPremoveQueue(next);
  }, []);

  const clearPremoves = useCallback(() => {
    premoveQueueRef.current = [];
    setPremoveQueue([]);
  }, []);

  const enqueuePremove = useCallback((entry: PremoveEntry) => {
    const cur = premoveQueueRef.current;
    if (cur.length >= MAX_PREMOVE_QUEUE) return;
    const next = [...cur, entry];
    premoveQueueRef.current = next;
    setPremoveQueue(next);
  }, []);

  useEffect(() => {
    if (!premovesEnabled) {
      clearPremoves();
    }
  }, [premovesEnabled, clearPremoves]);

  useEffect(() => {
    activeMoveRef.current?.scrollIntoView({ block: "nearest" });
  }, [room?.san_moves.length]);

  const disconnectSocket = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.onclose = null;
      wsRef.current.close();
      wsRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      disconnectSocket();
    };
  }, [disconnectSocket]);

  const connectWs = useCallback(
    (code: string, token: string | null, name: string) => {
      disconnectSocket();
      clearPremoves();
      lastExecutedPremovePlyRef.current = -1;
      lastSentPremoveUciRef.current = null;
      lastGameOverSoundKeyRef.current = null;
      prevRoomStatusRef.current = null;

      setWsState("connecting");
      setErrorMsg(null);
      const params = new URLSearchParams();
      if (token) params.set("token", token);
      if (name.trim()) params.set("name", name.trim());
      const ws = new WebSocket(`${getRoomsWsBase()}/ws/room/${code}?${params.toString()}`);
      wsRef.current = ws;

      ws.onopen = () => {
        setWsState("connected");
        setStatusMsg(null);
      };

      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data) as RoomSnapshot & { detail?: string };
          if (msg.type === "error") {
            clearPremoves();
            setStatusMsg(null);
            setErrorMsg(msg.detail || "Room error");
            return;
          }
          if (msg.player_token) {
            try {
              sessionStorage.setItem(
                SESSION_KEY,
                JSON.stringify({ code: msg.room_code, token: msg.player_token, name })
              );
            } catch {
              // ignore
            }
          }
          if (msg.your_color) {
            myColorRef.current = msg.your_color;
            setMyColor(msg.your_color);
            if (msg.type === "joined" || msg.type === "rematch_started") {
              setOrientation(msg.your_color);
            }
          }

          if (msg.type === "joined") {
            clearPremoves();
            lastExecutedPremovePlyRef.current = -1;
            lastSentPremoveUciRef.current = null;
            lastGameOverSoundKeyRef.current = null;
          } else if (msg.type === "rematch_started") {
            clearPremoves();
            lastExecutedPremovePlyRef.current = -1;
            lastSentPremoveUciRef.current = null;
            lastGameOverSoundKeyRef.current = null;
            soundFX.playGameStart();
          } else if (
            prevRoomStatusRef.current === "waiting" &&
            msg.status === "playing" &&
            msg.uci_moves.length === 0
          ) {
            soundFX.playGameStart();
          }
          prevRoomStatusRef.current = msg.status;

          setClockPair({ white: msg.white_ms, black: msg.black_ms });

          if (msg.type === "move_made") {
            const lastSan = msg.san_moves[msg.san_moves.length - 1] ?? "";
            if (
              msg.turn === myColorRef.current &&
              msg.status === "playing" &&
              premovesEnabledRef.current &&
              premoveQueueRef.current.length > 0 &&
              lastExecutedPremovePlyRef.current !== msg.uci_moves.length
            ) {
              lastExecutedPremovePlyRef.current = msg.uci_moves.length;
              const [nextPm, ...restQueue] = premoveQueueRef.current;
              try {
                const testBoard = new Chess(msg.fen);
                const played = testBoard.move({
                  from: nextPm.from,
                  to: nextPm.to,
                  promotion: nextPm.promotion,
                });
                const uci = `${nextPm.from}${nextPm.to}${nextPm.promotion ?? ""}`;
                const isTerminal = testBoard.isGameOver();
                updatePremoveQueue(isTerminal ? [] : restQueue);
                setAnimateMoves(false);
                setRoom({
                  ...msg,
                  fen: testBoard.fen(),
                  turn: myColorRef.current === "white" ? "black" : "white",
                  last_move: uci,
                });
                lastSentPremoveUciRef.current = `${msg.uci_moves.length + 1}:${uci}`;
                if (isTerminal) {
                  lastGameOverSoundKeyRef.current = `${msg.room_code}-${msg.uci_moves.length + 1}`;
                }
                soundFX.playMove({
                  gameOver: isTerminal,
                  check: testBoard.inCheck(),
                  capture: Boolean(played.captured),
                  promote: Boolean(played.promotion),
                  castle: played.flags.includes("k") || played.flags.includes("q"),
                });
                if (ws.readyState === WebSocket.OPEN) {
                  ws.send(JSON.stringify({ type: "move", uci }));
                }
                return;
              } catch {
                updatePremoveQueue([]);
                setAnimateMoves(true);
                setRoom(msg);
                soundFX.playMoveFromSan(lastSan, { inCheck: msg.in_check });
                return;
              }
            }

            setRoom(msg);
            const expectedKey = `${msg.uci_moves.length}:${msg.last_move ?? ""}`;
            if (lastSentPremoveUciRef.current === expectedKey) {
              lastSentPremoveUciRef.current = null;
              setAnimateMoves(false);
            } else {
              setAnimateMoves(true);
              soundFX.playMoveFromSan(lastSan, { inCheck: msg.in_check });
            }
          } else if (msg.type === "game_over") {
            clearPremoves();
            lastExecutedPremovePlyRef.current = -1;
            setRoom(msg);
            const goKey = `${msg.room_code}-${msg.uci_moves.length}`;
            if (lastGameOverSoundKeyRef.current !== goKey) {
              soundFX.playGameEnd();
            }
            lastGameOverSoundKeyRef.current = null;

            const key = `${msg.room_code}-${msg.san_moves.length}-${msg.result}`;
            if (msg.pgn && lastSavedKeyRef.current !== key) {
              lastSavedKeyRef.current = key;
              onSaveGame({
                mode: "friend",
                whiteName: msg.white_name || "White",
                blackName: msg.black_name || "Black",
                result: msg.result,
                termination: msg.termination || "Finished",
                pgn: msg.pgn,
              });
            }
          } else {
            setRoom(msg);
          }
        } catch {
          // ignore malformed messages
        }
      };

      ws.onclose = () => {
        clearPremoves();
        setWsState("idle");
        setStatusMsg(null);
      };
    },
    [clearPremoves, disconnectSocket, onSaveGame, updatePremoveQueue]
  );

  // Restore active session or handle initialRoomCode query
  useEffect(() => {
    if (initialRoomCode) {
      setTab("join");
      setJoinCode(initialRoomCode.toUpperCase());
      return;
    }
    try {
      const saved = sessionStorage.getItem(SESSION_KEY);
      if (saved) {
        const parsed = JSON.parse(saved) as { code: string; token: string; name: string };
        if (parsed.code && parsed.token) {
          fetch(`${ROOMS_HTTP_BASE}/api/rooms/${parsed.code}`)
            .then((r) => r.json())
            .then((info) => {
              if (info.exists) {
                connectWs(parsed.code, parsed.token, parsed.name || "Player");
              } else {
                sessionStorage.removeItem(SESSION_KEY);
              }
            })
            .catch(() => {});
        }
      }
    } catch {
      // ignore
    }
  }, [initialRoomCode, connectWs]);

  // Smooth local clock interpolation while playing
  useEffect(() => {
    if (!room || room.status !== "playing" || !room.time_control || room.uci_moves.length < 2) {
      return;
    }
    let last = performance.now();
    const timer = window.setInterval(() => {
      const now = performance.now();
      const dt = now - last;
      last = now;
      setClockPair((prev) => ({
        white: room.turn === "white" && prev.white !== null ? Math.max(0, prev.white - dt) : prev.white,
        black: room.turn === "black" && prev.black !== null ? Math.max(0, prev.black - dt) : prev.black,
      }));
    }, 250);
    return () => window.clearInterval(timer);
  }, [room]);

  const handleCreateRoom = async () => {
    setErrorMsg(null);
    setStatusMsg("Backend service is starting...");
    const tc = TIME_OPTS[timeKey];
    try {
      const resp = await fetch(`${ROOMS_HTTP_BASE}/api/rooms`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          player_name: playerName.trim() || "Host",
          side: sidePref,
          initial_sec: tc.initial_sec,
          increment_sec: tc.increment_sec,
        }),
      });
      if (!resp.ok) throw new Error(`Failed to create room (${resp.status})`);
      const data = (await resp.json()) as {
        room_code: string;
        player_token: string;
        color: SideColor;
      };
      setMyColor(data.color);
      setOrientation(data.color);
      connectWs(data.room_code, data.player_token, playerName.trim() || "Host");
    } catch (err) {
      setStatusMsg(null);
      setErrorMsg(err instanceof Error ? err.message : "Could not create room");
    }
  };

  const handleJoinRoom = async () => {
    const clean = joinCode.trim().toUpperCase();
    if (clean.length < 4) {
      setErrorMsg("Enter a valid 6-character room code.");
      return;
    }
    setErrorMsg(null);
    setStatusMsg("Backend service is starting...");
    try {
      const infoResp = await fetch(`${ROOMS_HTTP_BASE}/api/rooms/${clean}`);
      if (!infoResp.ok) throw new Error(`Could not check room (${infoResp.status})`);
      const info = await infoResp.json();
      if (!info.exists) {
        setStatusMsg(null);
        setErrorMsg(`Room "${clean}" was not found or expired.`);
        return;
      }
      connectWs(clean, null, playerName.trim() || "Guest");
    } catch (err) {
      setStatusMsg(null);
      setErrorMsg(err instanceof Error ? err.message : "Could not check room");
    }
  };

  const sendAction = (payload: Record<string, unknown>) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(payload));
    }
  };

  const handleMove = (from: string, to: string, promo?: "q" | "r" | "b" | "n") => {
    if (!room || room.status !== "playing" || room.turn !== myColor) return;
    // Validate client-side first for crisp instant feedback
    const testBoard = new Chess(room.fen);
    try {
      testBoard.move({ from, to, promotion: promo });
    } catch {
      return;
    }
    setAnimateMoves(true);
    sendAction({ type: "move", uci: `${from}${to}${promo ?? ""}` });
  };

  const handleLeaveRoom = () => {
    clearPremoves();
    disconnectSocket();
    try {
      sessionStorage.removeItem(SESSION_KEY);
    } catch {
      // ignore
    }
    setRoom(null);
    setErrorMsg(null);
    setStatusMsg(null);
    setWsState("idle");
  };

  const copyText = async (txt: string, kind: "code" | "link") => {
    try {
      await navigator.clipboard.writeText(txt);
      setCopiedWhat(kind);
      setTimeout(() => setCopiedWhat(null), 1600);
    } catch {
      // ignore
    }
  };

  const rows = useMemo(() => {
    const list = room?.san_moves ?? [];
    const out: { num: number; w?: string; b?: string }[] = [];
    for (let i = 0; i < list.length; i += 2) {
      out.push({ num: i / 2 + 1, w: list[i], b: list[i + 1] });
    }
    return out;
  }, [room?.san_moves]);

  const lastMoveObj = room?.last_move
    ? { from: room.last_move.slice(0, 2), to: room.last_move.slice(2, 4) }
    : null;

  const whiteInfo = room
    ? {
        name: room.white_name || "Waiting for White...",
        subtitle: myColor === "white" ? "You" : "Friend",
        clockMs: clockPair.white,
        clockActive: room.status === "playing" && room.turn === "white" && room.uci_moves.length >= 2,
        disconnected: Boolean(room.white_name) && !room.white_connected,
      }
    : { name: "You", subtitle: "White" };

  const blackInfo = room
    ? {
        name: room.black_name || "Waiting for Black...",
        subtitle: myColor === "black" ? "You" : "Friend",
        clockMs: clockPair.black,
        clockActive: room.status === "playing" && room.turn === "black" && room.uci_moves.length >= 2,
        disconnected: Boolean(room.black_name) && !room.black_connected,
      }
    : { name: "Friend", subtitle: "Black" };

  const startingNotice = statusMsg ?? (roomsStarting ? "Backend service is starting..." : null);

  return (
    <BoardWorkspace
      fen={room?.fen ?? START_FEN}
      orientation={orientation}
      interactive={Boolean(room && room.status === "playing")}
      playerColor={room ? myColor : "both"}
      lastMove={lastMoveObj}
      animateMoves={animateMoves}
      onMove={handleMove}
      premoveEnabled={premovesEnabled && Boolean(room && room.status === "playing" && room.turn !== myColor)}
      premoveQueue={premoveQueue}
      onQueuePremove={enqueuePremove}
      onCancelPremoves={clearPremoves}
      evalVisible={false}
      whiteWinPct={50}
      cpWhite={0}
      whitePlayer={whiteInfo}
      blackPlayer={blackInfo}
    >
      <div className="panel-header">
        <div className="panel-title-row">
          <button
            type="button"
            className="btn-icon"
            onClick={() => {
              clearPremoves();
              disconnectSocket();
              onBack();
            }}
            aria-label="Back to Lobby"
          >
            <ArrowLeft size={16} strokeWidth={1.75} />
          </button>
          <h1 className="panel-title">Play with Friend</h1>
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          <button
            type="button"
            className="btn-icon"
            onClick={() => setOrientation((o) => (o === "white" ? "black" : "white"))}
            title="Flip board"
            aria-label="Flip board"
          >
            <RotateCcw size={15} strokeWidth={1.75} />
          </button>
          <button
            type="button"
            className="btn-icon"
            onClick={onToggleMute}
            title={muted ? "Unmute" : "Mute"}
            aria-label={muted ? "Unmute" : "Mute"}
          >
            {muted ? <VolumeX size={15} strokeWidth={1.75} /> : <Volume2 size={15} strokeWidth={1.75} />}
          </button>
        </div>
      </div>

      <div className="panel-body">
        {!room ? (
          <>
            <div className="segmented">
              <button
                type="button"
                className={`segmented-btn${tab === "create" ? " is-active" : ""}`}
                onClick={() => {
                  setTab("create");
                  setErrorMsg(null);
                }}
              >
                Create Room
              </button>
              <button
                type="button"
                className={`segmented-btn${tab === "join" ? " is-active" : ""}`}
                onClick={() => {
                  setTab("join");
                  setErrorMsg(null);
                }}
              >
                Join Room
              </button>
            </div>

            <div>
              <div className="field-label">
                <span>Display Name</span>
              </div>
              <input
                type="text"
                className="text-input"
                maxLength={24}
                value={playerName}
                onChange={(e) => setPlayerName(e.target.value)}
                placeholder="Your name"
              />
            </div>

            {tab === "create" ? (
              <>
                <div>
                  <div className="field-label">
                    <span>Play As</span>
                  </div>
                  <div className="segmented">
                    {(["white", "random", "black"] as const).map((opt) => (
                      <button
                        key={opt}
                        type="button"
                        className={`segmented-btn${sidePref === opt ? " is-active" : ""}`}
                        onClick={() => setSidePref(opt)}
                      >
                        {opt[0].toUpperCase() + opt.slice(1)}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <div className="field-label">
                    <span>Time Control</span>
                  </div>
                  <div className="segmented">
                    {(["3+2", "5+0", "10+0", "unlimited"] as const).map((tc) => (
                      <button
                        key={tc}
                        type="button"
                        className={`segmented-btn tabular-nums${timeKey === tc ? " is-active" : ""}`}
                        onClick={() => setTimeKey(tc)}
                      >
                        {tc === "unlimited" ? "Unlimited" : tc}
                      </button>
                    ))}
                  </div>
                </div>

                {errorMsg && <div className="inline-error">{errorMsg}</div>}
                {startingNotice && !errorMsg && (
                  <div
                    className="inline-banner"
                    role="status"
                    style={{ display: "flex", alignItems: "flex-start", gap: 8 }}
                  >
                    <span className="status-dot is-warn" style={{ marginTop: 4 }} />
                    <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                      <span style={{ fontWeight: 600 }}>{startingNotice}</span>
                      <span style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                        Free-tier room server may take up to a minute to spin up.
                      </span>
                    </div>
                  </div>
                )}

                <div style={{ marginTop: "auto" }}>
                  <button
                    type="button"
                    className="btn-primary"
                    onClick={handleCreateRoom}
                    disabled={Boolean(statusMsg) || wsState === "connecting"}
                  >
                    <Users size={17} strokeWidth={2} />
                    Create Room
                  </button>
                </div>
              </>
            ) : (
              <>
                <div>
                  <div className="field-label">
                    <span>Room Code</span>
                  </div>
                  <input
                    type="text"
                    className="text-input mono"
                    maxLength={8}
                    style={{ fontSize: 18, letterSpacing: "0.14em", textTransform: "uppercase" }}
                    value={joinCode}
                    onChange={(e) => setJoinCode(e.target.value.toUpperCase())}
                    placeholder="ABC123"
                  />
                </div>

                {errorMsg && <div className="inline-error">{errorMsg}</div>}
                {startingNotice && !errorMsg && (
                  <div
                    className="inline-banner"
                    role="status"
                    style={{ display: "flex", alignItems: "flex-start", gap: 8 }}
                  >
                    <span className="status-dot is-warn" style={{ marginTop: 4 }} />
                    <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                      <span style={{ fontWeight: 600 }}>{startingNotice}</span>
                      <span style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                        Free-tier room server may take up to a minute to spin up.
                      </span>
                    </div>
                  </div>
                )}

                <div style={{ marginTop: "auto" }}>
                  <button
                    type="button"
                    className="btn-primary"
                    onClick={handleJoinRoom}
                    disabled={Boolean(statusMsg) || wsState === "connecting"}
                  >
                    Join Room
                  </button>
                </div>
              </>
            )}
          </>
        ) : room.status === "waiting" ? (
          <>
            <div className="inline-banner" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div style={{ fontSize: 12.5, color: "var(--text-secondary)", fontWeight: 600 }}>
                Share this code or invite link with a friend
              </div>
              <div
                className="mono"
                style={{
                  fontSize: 28,
                  fontWeight: 600,
                  letterSpacing: "0.16em",
                  color: "var(--text-primary)",
                }}
              >
                {room.room_code}
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <button
                  type="button"
                  className="btn-secondary"
                  style={{ flex: 1 }}
                  onClick={() => copyText(room.room_code, "code")}
                >
                  {copiedWhat === "code" ? <Check size={14} /> : <Copy size={14} />}
                  {copiedWhat === "code" ? "Copied Code" : "Copy Code"}
                </button>
                <button
                  type="button"
                  className="btn-primary"
                  style={{ flex: 1, height: 36, fontSize: 13 }}
                  onClick={() =>
                    copyText(`${window.location.origin}/?room=${room.room_code}`, "link")
                  }
                >
                  {copiedWhat === "link" ? <Check size={14} /> : <Copy size={14} />}
                  {copiedWhat === "link" ? "Copied Link" : "Copy Invite Link"}
                </button>
              </div>
            </div>

            <div style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>
              Waiting for opponent to join. You are assigned {myColor}.
            </div>

            <div style={{ marginTop: "auto" }}>
              <button type="button" className="btn-secondary" style={{ width: "100%" }} onClick={handleLeaveRoom}>
                Cancel Room
              </button>
            </div>
          </>
        ) : (
          <>
            <div className="toggle-row" style={{ paddingTop: 0, borderTop: "none" }}>
              <span style={{ fontSize: 12.5, fontWeight: 600, color: "var(--text-secondary)" }}>
                Premoves
              </span>
              <button
                type="button"
                role="switch"
                aria-checked={premovesEnabled}
                aria-label="Toggle Premoves"
                className={`switch-btn${premovesEnabled ? " is-on" : ""}`}
                onClick={onTogglePremoves}
              >
                <span className="switch-knob" />
              </button>
            </div>

            {errorMsg && <div className="inline-error">{errorMsg}</div>}

            {room.draw_offer_by && room.draw_offer_by !== myColor && room.status === "playing" && (
              <div className="inline-banner" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                <span>Opponent offered a draw</span>
                <div style={{ display: "flex", gap: 6 }}>
                  <button
                    type="button"
                    className="btn-secondary"
                    style={{ height: 28, fontSize: 12, borderColor: "var(--accent)" }}
                    onClick={() => {
                      clearPremoves();
                      sendAction({ type: "respond_draw", accept: true });
                    }}
                  >
                    Accept
                  </button>
                  <button
                    type="button"
                    className="btn-secondary"
                    style={{ height: 28, fontSize: 12 }}
                    onClick={() => sendAction({ type: "respond_draw", accept: false })}
                  >
                    Decline
                  </button>
                </div>
              </div>
            )}

            <div className="move-list-scroll" aria-label="Match move list">
              {rows.length === 0 ? (
                <div style={{ padding: 14, color: "var(--text-muted)", fontSize: 12.5 }}>
                  Game live. {room.turn === myColor ? "Your move." : "Waiting for opponent's move."}
                </div>
              ) : (
                rows.map((r, idx) => {
                  const isLastWhite = idx === rows.length - 1 && !r.b;
                  const isLastBlack = idx === rows.length - 1 && Boolean(r.b);
                  return (
                    <div key={r.num} className="move-row">
                      <span className="move-num tabular-nums">{r.num}.</span>
                      <button
                        ref={isLastWhite ? activeMoveRef : null}
                        type="button"
                        className={`move-cell${isLastWhite ? " is-active" : ""}`}
                      >
                        {r.w}
                      </button>
                      {r.b ? (
                        <button
                          ref={isLastBlack ? activeMoveRef : null}
                          type="button"
                          className={`move-cell${isLastBlack ? " is-active" : ""}`}
                        >
                          {r.b}
                        </button>
                      ) : (
                        <span />
                      )}
                    </div>
                  );
                })
              )}
            </div>

            {room.status === "finished" ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div className="inline-banner">
                  <div style={{ fontWeight: 700, fontSize: 14 }}>
                    {room.result} &middot; {room.termination || "Game finished"}
                  </div>
                </div>
                {room.pgn && (
                  <button
                    type="button"
                    className="btn-primary"
                    onClick={() => {
                      clearPremoves();
                      onStartReview(room.pgn!);
                    }}
                  >
                    <Search size={17} strokeWidth={2} />
                    Game Review with Trillium
                  </button>
                )}
                <div style={{ display: "flex", gap: 8 }}>
                  <button
                    type="button"
                    className="btn-secondary"
                    style={{ flex: 1 }}
                    disabled={room.rematch_requests.includes(myColor)}
                    onClick={() => sendAction({ type: "request_rematch" })}
                  >
                    {room.rematch_requests.includes(myColor)
                      ? "Rematch Requested"
                      : "Rematch"}
                  </button>
                  <button type="button" className="btn-secondary" onClick={handleLeaveRoom}>
                    Leave
                  </button>
                </div>
              </div>
            ) : (
              <div style={{ display: "flex", gap: 8 }}>
                <button
                  type="button"
                  className="btn-secondary"
                  style={{ flex: 1 }}
                  disabled={room.draw_offer_by === myColor}
                  onClick={() => sendAction({ type: "offer_draw" })}
                >
                  <Handshake size={14} strokeWidth={1.75} />
                  {room.draw_offer_by === myColor ? "Draw Offered" : "Offer Draw"}
                </button>
                <button
                  type="button"
                  className="btn-secondary"
                  style={{ flex: 1 }}
                  onClick={() => {
                    clearPremoves();
                    sendAction({ type: "resign" });
                  }}
                >
                  <Flag size={14} strokeWidth={1.75} />
                  Resign
                </button>
              </div>
            )}
          </>
        )}
      </div>

      <div className="panel-footer">
        <span className="mono" style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
          {room ? `Room ${room.room_code}` : "Private 2-player rooms"}
        </span>
        <span style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
          Eval bar hidden during match
        </span>
      </div>
    </BoardWorkspace>
  );
};
