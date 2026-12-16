import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Chess, type PieceSymbol } from "chess.js";
import {
  ArrowLeft,
  ChevronFirst,
  ChevronLast,
  ChevronLeft,
  ChevronRight,
  Flag,
  Play,
  RotateCcw,
  Search,
  SlidersHorizontal,
  Volume2,
  VolumeX,
} from "lucide-react";
import { soundFX } from "../assets/sounds";
import { BoardWorkspace } from "../components/BoardWorkspace";
import { EloSlider, eloStopLabel } from "../components/EloSlider";
import type { EngineAdapter } from "../engine/adapter";
import { MAX_PREMOVE_QUEUE, type PremoveEntry } from "../engine/premoves";
import type { SideColor, StoredGameRecord } from "../types/chess";

const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

type TimeKey = "none" | "3+2" | "5+0" | "10+0";
const TIME_MAP: Record<TimeKey, { initialMs: number; incMs: number; label: string } | null> = {
  none: null,
  "3+2": { initialMs: 180_000, incMs: 2_000, label: "3+2" },
  "5+0": { initialMs: 300_000, incMs: 0, label: "5+0" },
  "10+0": { initialMs: 600_000, incMs: 0, label: "10+0" },
};

interface PlayBotViewProps {
  adapter: EngineAdapter;
  muted: boolean;
  onToggleMute: () => void;
  premovesEnabled: boolean;
  onTogglePremoves: () => void;
  onBack: () => void;
  onOpenCompute: () => void;
  onStartReview: (pgn: string) => void;
  onSaveGame: (rec: Omit<StoredGameRecord, "id" | "timestamp">) => void;
}

export const PlayBotView: React.FC<PlayBotViewProps> = ({
  adapter,
  muted,
  onToggleMute,
  premovesEnabled,
  onTogglePremoves,
  onBack,
  onOpenCompute,
  onStartReview,
  onSaveGame,
}) => {
  const [phase, setPhase] = useState<"setup" | "playing" | "finished">("setup");
  const [eloTier, setEloTier] = useState<number>(1600);
  const [sidePref, setSidePref] = useState<"white" | "random" | "black">("white");
  const [timeKey, setTimeKey] = useState<TimeKey>("none");
  const [evalVisible, setEvalVisible] = useState<boolean>(true);

  const [playerColor, setPlayerColor] = useState<SideColor>("white");
  const [orientation, setOrientation] = useState<SideColor>("white");
  const [fenHistory, setFenHistory] = useState<string[]>([START_FEN]);
  const [sanHistory, setSanHistory] = useState<string[]>([]);
  const [moveSquares, setMoveSquares] = useState<{ from: string; to: string }[]>([]);
  const [viewPly, setViewPly] = useState<number | null>(null);
  const [animateMoves, setAnimateMoves] = useState<boolean>(true);
  const [premoveQueue, setPremoveQueue] = useState<PremoveEntry[]>([]);

  const [whiteWinPct, setWhiteWinPct] = useState<number>(50);
  const [cpWhite, setCpWhite] = useState<number>(0);
  const [botThinking, setBotThinking] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [whiteMs, setWhiteMs] = useState<number | null>(null);
  const [blackMs, setBlackMs] = useState<number | null>(null);
  const [gameOverInfo, setGameOverInfo] = useState<{
    result: string;
    termination: string;
    pgn: string;
  } | null>(null);

  const gameRef = useRef<Chess>(new Chess());
  const sessionIdRef = useRef<number>(0);
  const activeMoveRef = useRef<HTMLButtonElement | null>(null);
  const premoveQueueRef = useRef<PremoveEntry[]>([]);
  const premovesEnabledRef = useRef<boolean>(premovesEnabled);
  premovesEnabledRef.current = premovesEnabled;
  const triggerBotTurnRef = useRef<
    ((sessId: number, currentFens: string[], currentSans: string[], pColor: SideColor) => Promise<void>) | null
  >(null);

  const liveFen = fenHistory[fenHistory.length - 1];
  const displayPly = viewPly ?? fenHistory.length - 1;
  const displayFen = fenHistory[displayPly] ?? liveFen;
  const displayLastMove = displayPly > 0 ? moveSquares[displayPly - 1] ?? null : null;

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
  }, [displayPly, sanHistory.length]);

  const finishGame = useCallback(
    (result: string, termination: string, pColor: SideColor, movesSnap?: string[]) => {
      clearPremoves();
      const c = new Chess();
      c.header(
        "Event",
        "Trillium-75M Match",
        "Site",
        "Trillium Chess",
        "White",
        pColor === "white" ? "You" : `Trillium-75M (${eloTier})`,
        "Black",
        pColor === "black" ? "You" : `Trillium-75M (${eloTier})`,
        "Result",
        result
      );
      for (const san of movesSnap ?? sanHistory) {
        c.move(san);
      }
      const pgn = c.pgn();
      setPhase("finished");
      setBotThinking(false);
      setGameOverInfo({ result, termination, pgn });
      soundFX.playGameEnd();
      onSaveGame({
        mode: "bot",
        whiteName: pColor === "white" ? "You" : `Trillium (${eloTier})`,
        blackName: pColor === "black" ? "You" : `Trillium (${eloTier})`,
        result,
        termination,
        pgn,
        eloTier,
      });
    },
    [clearPremoves, eloTier, onSaveGame, sanHistory]
  );

  const checkTerminalAndFinish = useCallback(
    (c: Chess, pColor: SideColor, movesSnap: string[]): boolean => {
      if (!c.isGameOver()) return false;
      let result = "1/2-1/2";
      let termination = "Draw";
      if (c.isCheckmate()) {
        const winnerIsWhite = c.turn() === "b";
        result = winnerIsWhite ? "1-0" : "0-1";
        termination = `${winnerIsWhite ? "White" : "Black"} won by checkmate`;
      } else if (c.isStalemate()) {
        termination = "Draw by stalemate";
      } else if (c.isThreefoldRepetition()) {
        termination = "Draw by repetition";
      } else if (c.isInsufficientMaterial()) {
        termination = "Draw by insufficient material";
      } else {
        termination = "Draw by 50-move rule";
      }
      finishGame(result, termination, pColor, movesSnap);
      return true;
    },
    [finishGame]
  );

  const triggerBotTurn = useCallback(
    async (sessId: number, currentFens: string[], currentSans: string[], pColor: SideColor) => {
      setBotThinking(true);
      setErrorMsg(null);
      try {
        const tc = TIME_MAP[timeKey];
        const moveRes = await adapter.chooseMove({
          fen: currentFens[currentFens.length - 1],
          historyFens: currentFens.slice(-8),
          eloTier,
        });
        if (sessId !== sessionIdRef.current) return;

        const c = gameRef.current;
        const fromSq = moveRes.move_uci.slice(0, 2);
        const toSq = moveRes.move_uci.slice(2, 4);
        const promo = moveRes.move_uci[4] as PieceSymbol | undefined;
        const played = c.move({ from: fromSq, to: toSq, promotion: promo });

        const nextFens = [...currentFens, c.fen()];
        const nextSans = [...currentSans, played.san];

        if (tc && nextSans.length >= 2) {
          if (played.color === "w") {
            setWhiteMs((ms) => (ms !== null ? ms + tc.incMs : null));
          } else {
            setBlackMs((ms) => (ms !== null ? ms + tc.incMs : null));
          }
        }

        if (c.isGameOver()) {
          clearPremoves();
          setAnimateMoves(true);
          setFenHistory(nextFens);
          setSanHistory(nextSans);
          setMoveSquares((prev) => [...prev, { from: played.from, to: played.to }]);
          setViewPly(null);
          setWhiteWinPct(moveRes.white_win_pct);
          setCpWhite(moveRes.cp_white);
          setBotThinking(false);
          checkTerminalAndFinish(c, pColor, nextSans);
          return;
        }

        if (premovesEnabledRef.current && premoveQueueRef.current.length > 0) {
          const [nextPm, ...restQueue] = premoveQueueRef.current;
          let pmPlayed = null;
          try {
            pmPlayed = c.move({ from: nextPm.from, to: nextPm.to, promotion: nextPm.promotion });
          } catch {
            pmPlayed = null;
          }

          if (pmPlayed) {
            updatePremoveQueue(c.isGameOver() ? [] : restQueue);
            const afterPmFens = [...nextFens, c.fen()];
            const afterPmSans = [...nextSans, pmPlayed.san];

            if (tc && afterPmSans.length >= 2) {
              if (pmPlayed.color === "w") {
                setWhiteMs((ms) => (ms !== null ? ms + tc.incMs : null));
              } else {
                setBlackMs((ms) => (ms !== null ? ms + tc.incMs : null));
              }
            }

            setAnimateMoves(false);
            setFenHistory(afterPmFens);
            setSanHistory(afterPmSans);
            setMoveSquares((prev) => [
              ...prev,
              { from: played.from, to: played.to },
              { from: pmPlayed.from, to: pmPlayed.to },
            ]);
            setViewPly(null);
            setWhiteWinPct(moveRes.white_win_pct);
            setCpWhite(moveRes.cp_white);

            if (c.isGameOver()) {
              setBotThinking(false);
              checkTerminalAndFinish(c, pColor, afterPmSans);
            } else {
              soundFX.playMove({
                capture: Boolean(pmPlayed.captured),
                check: c.inCheck(),
                promote: Boolean(pmPlayed.promotion),
                castle: pmPlayed.flags.includes("k") || pmPlayed.flags.includes("q"),
              });
              void triggerBotTurnRef.current?.(sessId, afterPmFens, afterPmSans, pColor);
            }
            return;
          }

          updatePremoveQueue([]);
        }

        setAnimateMoves(true);
        setFenHistory(nextFens);
        setSanHistory(nextSans);
        setMoveSquares((prev) => [...prev, { from: played.from, to: played.to }]);
        setViewPly(null);
        setWhiteWinPct(moveRes.white_win_pct);
        setCpWhite(moveRes.cp_white);

        soundFX.playMove({
          capture: Boolean(played.captured),
          check: c.inCheck(),
          promote: Boolean(played.promotion),
          castle: played.flags.includes("k") || played.flags.includes("q"),
        });

        setBotThinking(false);
      } catch (err) {
        if (sessId !== sessionIdRef.current) return;
        setBotThinking(false);
        setErrorMsg(err instanceof Error ? err.message : "Failed to reach Trillium backend");
      }
    },
    [adapter, checkTerminalAndFinish, clearPremoves, eloTier, timeKey, updatePremoveQueue]
  );

  triggerBotTurnRef.current = triggerBotTurn;

  const startNewGame = () => {
    const sess = ++sessionIdRef.current;
    const assigned: SideColor =
      sidePref === "random" ? (Math.random() < 0.5 ? "white" : "black") : sidePref;
    const tc = TIME_MAP[timeKey];

    clearPremoves();
    gameRef.current = new Chess();
    setPlayerColor(assigned);
    setOrientation(assigned);
    setFenHistory([START_FEN]);
    setSanHistory([]);
    setMoveSquares([]);
    setViewPly(null);
    setWhiteWinPct(50);
    setCpWhite(0);
    setErrorMsg(null);
    setGameOverInfo(null);
    setWhiteMs(tc ? tc.initialMs : null);
    setBlackMs(tc ? tc.initialMs : null);
    setPhase("playing");
    soundFX.playGameStart();

    if (assigned === "black") {
      triggerBotTurn(sess, [START_FEN], [], assigned);
    }
  };

  // Clock tick effect
  useEffect(() => {
    if (phase !== "playing" || timeKey === "none" || sanHistory.length < 2) return;
    let last = performance.now();
    const timer = window.setInterval(() => {
      const now = performance.now();
      const dt = now - last;
      last = now;
      const turn = gameRef.current.turn();
      if (turn === "w") {
        setWhiteMs((prev) => {
          if (prev === null) return null;
          const nxt = Math.max(0, prev - dt);
          if (nxt === 0) {
            finishGame("0-1", "Black won on time", playerColor);
          }
          return nxt;
        });
      } else {
        setBlackMs((prev) => {
          if (prev === null) return null;
          const nxt = Math.max(0, prev - dt);
          if (nxt === 0) {
            finishGame("1-0", "White won on time", playerColor);
          }
          return nxt;
        });
      }
    }, 200);
    return () => window.clearInterval(timer);
  }, [phase, timeKey, sanHistory.length, finishGame, playerColor]);

  // Arrow-key scrubbing
  useEffect(() => {
    if (phase === "setup") return;
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        setAnimateMoves(false);
        setViewPly((p) => Math.max(0, (p ?? fenHistory.length - 1) - 1));
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setAnimateMoves(false);
        setViewPly((p) => {
          const cur = p ?? fenHistory.length - 1;
          const nxt = Math.min(fenHistory.length - 1, cur + 1);
          return nxt === fenHistory.length - 1 ? null : nxt;
        });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [phase, fenHistory.length]);

  const handleUserMove = (from: string, to: string, promo?: "q" | "r" | "b" | "n") => {
    if (phase !== "playing" || botThinking || viewPly !== null) return;
    const c = gameRef.current;
    if ((c.turn() === "w" ? "white" : "black") !== playerColor) return;
    try {
      const mv = c.move({ from, to, promotion: promo });
      const nextFens = [...fenHistory, c.fen()];
      const nextSans = [...sanHistory, mv.san];
      const tc = TIME_MAP[timeKey];

      setAnimateMoves(true);
      setFenHistory(nextFens);
      setSanHistory(nextSans);
      setMoveSquares((prev) => [...prev, { from: mv.from, to: mv.to }]);
      setViewPly(null);

      if (tc && nextSans.length >= 2) {
        if (mv.color === "w") {
          setWhiteMs((ms) => (ms !== null ? ms + tc.incMs : null));
        } else {
          setBlackMs((ms) => (ms !== null ? ms + tc.incMs : null));
        }
      }

      if (!c.isGameOver()) {
        soundFX.playMove({
          capture: Boolean(mv.captured),
          check: c.inCheck(),
          promote: Boolean(mv.promotion),
          castle: mv.flags.includes("k") || mv.flags.includes("q"),
        });
      }

      if (!checkTerminalAndFinish(c, playerColor, nextSans)) {
        triggerBotTurn(sessionIdRef.current, nextFens, nextSans, playerColor);
      }
    } catch {
      // ignore illegal
    }
  };

  const handleResign = () => {
    if (phase !== "playing") return;
    clearPremoves();
    const res = playerColor === "white" ? "0-1" : "1-0";
    const winner = playerColor === "white" ? "Black" : "White";
    finishGame(res, `${winner} won by resignation`, playerColor);
  };

  const rows = useMemo(() => {
    const out: { num: number; w?: { san: string; ply: number }; b?: { san: string; ply: number } }[] = [];
    for (let i = 0; i < sanHistory.length; i += 2) {
      out.push({
        num: i / 2 + 1,
        w: { san: sanHistory[i], ply: i + 1 },
        b: sanHistory[i + 1] ? { san: sanHistory[i + 1], ply: i + 2 } : undefined,
      });
    }
    return out;
  }, [sanHistory]);

  const activeTurn: SideColor = liveFen.split(" ")[1] === "w" ? "white" : "black";

  const whiteInfo =
    playerColor === "white"
      ? {
          name: "You",
          subtitle: "White",
          clockMs: whiteMs,
          clockActive: phase === "playing" && activeTurn === "white" && sanHistory.length >= 2,
        }
      : {
          name: "Trillium-75M",
          subtitle: `${eloTier} · ${eloStopLabel(eloTier)}`,
          isBot: true,
          isThinking: botThinking,
          clockMs: whiteMs,
          clockActive: phase === "playing" && activeTurn === "white" && sanHistory.length >= 2,
        };

  const blackInfo =
    playerColor === "black"
      ? {
          name: "You",
          subtitle: "Black",
          clockMs: blackMs,
          clockActive: phase === "playing" && activeTurn === "black" && sanHistory.length >= 2,
        }
      : {
          name: "Trillium-75M",
          subtitle: `${eloTier} · ${eloStopLabel(eloTier)}`,
          isBot: true,
          isThinking: botThinking,
          clockMs: blackMs,
          clockActive: phase === "playing" && activeTurn === "black" && sanHistory.length >= 2,
        };

  return (
    <BoardWorkspace
      fen={displayFen}
      orientation={orientation}
      interactive={phase === "playing" && viewPly === null && !botThinking}
      playerColor={playerColor}
      lastMove={displayLastMove}
      animateMoves={animateMoves}
      onMove={handleUserMove}
      premoveEnabled={premovesEnabled && phase === "playing" && viewPly === null && activeTurn !== playerColor}
      premoveQueue={premoveQueue}
      onQueuePremove={enqueuePremove}
      onCancelPremoves={clearPremoves}
      evalVisible={evalVisible && phase !== "setup"}
      whiteWinPct={whiteWinPct}
      cpWhite={cpWhite}
      whitePlayer={whiteInfo}
      blackPlayer={blackInfo}
    >
      <div className="panel-header">
        <div className="panel-title-row">
          <button
            type="button"
            className="btn-icon"
            onClick={() => {
              sessionIdRef.current++;
              clearPremoves();
              onBack();
            }}
            aria-label="Back to Lobby"
          >
            <ArrowLeft size={16} strokeWidth={1.75} />
          </button>
          <h1 className="panel-title">Play Trillium-75M</h1>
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
        {phase === "setup" ? (
          <>
            <EloSlider value={eloTier} onChange={setEloTier} />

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
                    onClick={() => {
                      setSidePref(opt);
                      if (opt !== "random") setOrientation(opt);
                    }}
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
                {(["none", "3+2", "5+0", "10+0"] as const).map((tc) => (
                  <button
                    key={tc}
                    type="button"
                    className={`segmented-btn tabular-nums${timeKey === tc ? " is-active" : ""}`}
                    onClick={() => setTimeKey(tc)}
                  >
                    {tc === "none" ? "Unlimited" : tc}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="toggle-row">
                <div>
                  <div style={{ fontWeight: 600, fontSize: 13.5 }}>Live Eval Bar</div>
                  <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                    Show Trillium win-chance bar during play
                  </div>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={evalVisible}
                  aria-label="Toggle Live Eval Bar"
                  className={`switch-btn${evalVisible ? " is-on" : ""}`}
                  onClick={() => setEvalVisible((v) => !v)}
                >
                  <span className="switch-knob" />
                </button>
              </div>

              <div className="toggle-row" style={{ borderTop: "none" }}>
                <div>
                  <div style={{ fontWeight: 600, fontSize: 13.5 }}>Premoves</div>
                  <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                    Queue moves while waiting for opponent
                  </div>
                </div>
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
            </div>

            <div style={{ marginTop: "auto" }}>
              <button type="button" className="btn-primary" onClick={startNewGame}>
                <Play size={17} strokeWidth={2} />
                Play
              </button>
            </div>
          </>
        ) : (
          <>
            <div className="toggle-row-pair">
              <div className="toggle-compact">
                <span style={{ fontSize: 12.5, fontWeight: 600, color: "var(--text-secondary)" }}>
                  Live Eval Bar
                </span>
                <button
                  type="button"
                  role="switch"
                  aria-checked={evalVisible}
                  aria-label="Toggle Live Eval Bar"
                  className={`switch-btn${evalVisible ? " is-on" : ""}`}
                  onClick={() => setEvalVisible((v) => !v)}
                >
                  <span className="switch-knob" />
                </button>
              </div>

              <div className="toggle-compact">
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
            </div>

            {errorMsg && (
              <div className="inline-error" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                <span>{errorMsg}</span>
                <div style={{ display: "flex", gap: 8 }}>
                  <button
                    type="button"
                    className="btn-secondary"
                    style={{ height: 28, fontSize: 12 }}
                    onClick={() => triggerBotTurn(sessionIdRef.current, fenHistory, sanHistory, playerColor)}
                  >
                    Retry Move
                  </button>
                  <button
                    type="button"
                    className="btn-secondary"
                    style={{ height: 28, fontSize: 12 }}
                    onClick={onOpenCompute}
                  >
                    <SlidersHorizontal size={12} strokeWidth={1.75} />
                    Compute Settings
                  </button>
                </div>
              </div>
            )}

            <div className="move-list-scroll" aria-label="Game move list">
              {rows.length === 0 ? (
                <div style={{ padding: 14, color: "var(--text-muted)", fontSize: 12.5 }}>
                  Make your first move on the board.
                </div>
              ) : (
                rows.map((r) => (
                  <div key={r.num} className="move-row">
                    <span className="move-num tabular-nums">{r.num}.</span>
                    {r.w ? (
                      <button
                        ref={displayPly === r.w.ply ? activeMoveRef : null}
                        type="button"
                        className={`move-cell${displayPly === r.w.ply ? " is-active" : ""}`}
                        onClick={() => {
                          setAnimateMoves(false);
                          setViewPly(r.w!.ply === fenHistory.length - 1 ? null : r.w!.ply);
                        }}
                      >
                        {r.w.san}
                      </button>
                    ) : (
                      <span />
                    )}
                    {r.b ? (
                      <button
                        ref={displayPly === r.b.ply ? activeMoveRef : null}
                        type="button"
                        className={`move-cell${displayPly === r.b.ply ? " is-active" : ""}`}
                        onClick={() => {
                          setAnimateMoves(false);
                          setViewPly(r.b!.ply === fenHistory.length - 1 ? null : r.b!.ply);
                        }}
                      >
                        {r.b.san}
                      </button>
                    ) : (
                      <span />
                    )}
                  </div>
                ))
              )}
            </div>

            <div style={{ display: "flex", justifyContent: "center", gap: 6 }}>
              <button
                type="button"
                className="btn-icon"
                disabled={displayPly === 0}
                onClick={() => {
                  setAnimateMoves(false);
                  setViewPly(0);
                }}
                aria-label="First move"
              >
                <ChevronFirst size={16} strokeWidth={1.75} />
              </button>
              <button
                type="button"
                className="btn-icon"
                disabled={displayPly === 0}
                onClick={() => {
                  setAnimateMoves(false);
                  setViewPly(Math.max(0, displayPly - 1));
                }}
                aria-label="Previous move"
              >
                <ChevronLeft size={16} strokeWidth={1.75} />
              </button>
              <button
                type="button"
                className="btn-icon"
                disabled={displayPly >= fenHistory.length - 1}
                onClick={() => {
                  setAnimateMoves(false);
                  const nxt = Math.min(fenHistory.length - 1, displayPly + 1);
                  setViewPly(nxt === fenHistory.length - 1 ? null : nxt);
                }}
                aria-label="Next move"
              >
                <ChevronRight size={16} strokeWidth={1.75} />
              </button>
              <button
                type="button"
                className="btn-icon"
                disabled={viewPly === null}
                onClick={() => {
                  setAnimateMoves(false);
                  setViewPly(null);
                }}
                aria-label="Latest move"
              >
                <ChevronLast size={16} strokeWidth={1.75} />
              </button>
            </div>

            {phase === "finished" && gameOverInfo ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div className="inline-banner">
                  <div style={{ fontWeight: 700, fontSize: 14 }}>
                    {gameOverInfo.result} &middot; {gameOverInfo.termination}
                  </div>
                </div>
                <button
                  type="button"
                  className="btn-primary"
                  onClick={() => {
                    clearPremoves();
                    onStartReview(gameOverInfo.pgn);
                  }}
                >
                  <Search size={17} strokeWidth={2} />
                  Game Review
                </button>
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => {
                    sessionIdRef.current++;
                    clearPremoves();
                    setPhase("setup");
                  }}
                >
                  New Game Setup
                </button>
              </div>
            ) : (
              <div style={{ display: "flex", gap: 8 }}>
                <button type="button" className="btn-secondary" style={{ flex: 1 }} onClick={handleResign}>
                  <Flag size={14} strokeWidth={1.75} />
                  Resign
                </button>
                <button
                  type="button"
                  className="btn-secondary"
                  style={{ flex: 1 }}
                  onClick={() => {
                    sessionIdRef.current++;
                    clearPremoves();
                    setPhase("setup");
                  }}
                >
                  New Setup
                </button>
              </div>
            )}
          </>
        )}
      </div>

      <div className="panel-footer">
        <span className="mono tabular-nums" style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
          Bot strength {eloTier} Elo
        </span>
        <button type="button" className="footer-link-btn" onClick={onOpenCompute}>
          <SlidersHorizontal size={14} strokeWidth={1.75} />
          Compute
        </button>
      </div>
    </BoardWorkspace>
  );
};
