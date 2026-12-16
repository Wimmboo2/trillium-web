import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Chess } from "chess.js";
import {
  ArrowLeft,
  ChevronFirst,
  ChevronLast,
  ChevronLeft,
  ChevronRight,
  Download,
  FileText,
  RotateCcw,
  Search,
  SlidersHorizontal,
  Volume2,
  VolumeX,
} from "lucide-react";
import { CLASSIFICATION_META, ClassificationBadge } from "../assets/badges";
import { soundFX } from "../assets/sounds";
import { BoardWorkspace } from "../components/BoardWorkspace";
import { CoachBubble } from "../components/CoachBubble";
import { EvalGraph } from "../components/EvalGraph";
import type { EngineAdapter, ReviewProgressEvent } from "../engine/adapter";
import {
  ALL_CLASSIFICATIONS,
  type AnalyzeResult,
  type GameReviewResult,
  type MoveClassification,
  type SideColor,
} from "../types/chess";

const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

const SAMPLE_PGN = `[Event "Italian Tactical Sample"]
[White "Player White"]
[Black "Player Black"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 Nf6 5. d4 exd4 6. cxd4 Bb4+ 7. Nc3 Nxe4 8. O-O Nxc3 9. bxc3 Bxc3 10. Qb3 Bxa1 11. Bxf7+ Kf8 12. Bg5 Ne7 13. Ne5 d5 14. Qf3 Bf5 15. Be6 g6 16. Bh6+ Ke8 17. Bf7# 1-0`;

const SAMPLE_FEN = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2P2N2/PP1P1PPP/RNBQK2R w KQkq - 3 5";

interface GameReviewViewProps {
  adapter: EngineAdapter;
  initialPgn?: string | null;
  muted: boolean;
  onToggleMute: () => void;
  onBack: () => void;
  onOpenCompute: () => void;
}

export const GameReviewView: React.FC<GameReviewViewProps> = ({
  adapter,
  initialPgn = null,
  muted,
  onToggleMute,
  onBack,
  onOpenCompute,
}) => {
  const [subMode, setSubMode] = useState<"pgn" | "fen">("pgn");
  const [pgnInput, setPgnInput] = useState<string>(initialPgn ?? "");
  const [fenInput, setFenInput] = useState<string>(SAMPLE_FEN);
  const [depthMode, setDepthMode] = useState<"fast" | "standard" | "deep">("fast");

  const [reviewResult, setReviewResult] = useState<GameReviewResult | null>(null);
  const [fenResult, setFenResult] = useState<AnalyzeResult | null>(null);
  const [activePly, setActivePly] = useState<number>(0);
  const [showBestPreview, setShowBestPreview] = useState<boolean>(false);
  const [panelTab, setPanelTab] = useState<"moves" | "summary">("moves");
  const [orientation, setOrientation] = useState<SideColor>("white");

  const [loading, setLoading] = useState<boolean>(false);
  const [progress, setProgress] = useState<ReviewProgressEvent | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const activeMoveRef = useRef<HTMLButtonElement | null>(null);
  const autoTriggeredRef = useRef<string | null>(null);
  const activePlyRef = useRef<number>(0);
  activePlyRef.current = activePly;

  const navigateToPly = useCallback(
    (targetPly: number) => {
      if (!reviewResult) return;
      const clamped = Math.max(0, Math.min(reviewResult.moves.length, targetPly));
      const prev = activePlyRef.current;
      if (clamped !== prev) {
        activePlyRef.current = clamped;
        setActivePly(clamped);
        if (clamped > 0) {
          const rec = reviewResult.moves[clamped - 1];
          if (rec) {
            soundFX.playMoveFromSan(rec.played_san, { isGameOver: rec.played_san.includes("#") });
          }
        }
      }
    },
    [reviewResult]
  );

  const runPgnReview = useCallback(
    async (rawPgn: string, depth: "fast" | "standard" | "deep") => {
      const trimmed = rawPgn.trim();
      if (!trimmed) {
        setErrorMsg("Paste a PGN game first.");
        return;
      }
      try {
        const test = new Chess();
        test.loadPgn(trimmed);
        if (test.history().length === 0) {
          setErrorMsg("The PGN contains zero legal moves.");
          return;
        }
      } catch (err) {
        setErrorMsg(err instanceof Error ? `Invalid PGN: ${err.message}` : "Invalid PGN format.");
        return;
      }

      setSubMode("pgn");
      setLoading(true);
      setErrorMsg(null);
      setProgress({ ply: 0, total: 1 });
      setShowBestPreview(false);

      try {
        const res = await adapter.reviewGame({
          pgn: trimmed,
          depthMode: depth,
          explainAllMoves: true,
          onProgress: (evt) => setProgress(evt),
        });
        setReviewResult(res);
        const startPly = res.moves.length > 0 ? 1 : 0;
        activePlyRef.current = startPly;
        setActivePly(startPly);
        setPanelTab("moves");
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Failed to review game.");
      } finally {
        setLoading(false);
        setProgress(null);
      }
    },
    [adapter]
  );

  const runFenAnalyze = useCallback(
    async (rawFen: string) => {
      const trimmed = rawFen.trim();
      try {
        new Chess(trimmed);
      } catch (err) {
        setErrorMsg(err instanceof Error ? `Invalid FEN: ${err.message}` : "Invalid FEN string.");
        return;
      }

      setLoading(true);
      setErrorMsg(null);
      try {
        const res = await adapter.analyze({
          fen: trimmed,
          numNodes: depthMode === "deep" ? 400 : depthMode === "standard" ? 120 : 48,
          multipv: 3,
        });
        setFenResult(res);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "FEN analysis failed.");
      } finally {
        setLoading(false);
      }
    },
    [adapter, depthMode]
  );

  useEffect(() => {
    if (initialPgn && autoTriggeredRef.current !== initialPgn) {
      autoTriggeredRef.current = initialPgn;
      setPgnInput(initialPgn);
      runPgnReview(initialPgn, "fast");
    }
  }, [initialPgn, runPgnReview]);

  useEffect(() => {
    activeMoveRef.current?.scrollIntoView({ block: "nearest" });
    setShowBestPreview(false);
  }, [activePly]);

  useEffect(() => {
    if (subMode !== "pgn" || !reviewResult) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        navigateToPly(activePlyRef.current - 1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        navigateToPly(activePlyRef.current + 1);
      } else if (e.key === "Home") {
        e.preventDefault();
        navigateToPly(0);
      } else if (e.key === "End") {
        e.preventDefault();
        navigateToPly(reviewResult.moves.length);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [subMode, reviewResult, navigateToPly]);

  const activeRec = useMemo(() => {
    if (!reviewResult || activePly <= 0) return null;
    return reviewResult.moves[activePly - 1] ?? null;
  }, [reviewResult, activePly]);

  // Compute displayed board FEN, arrows, badges, and eval bar
  const stage = useMemo(() => {
    if (subMode === "fen") {
      if (fenResult) {
        return {
          fen: fenResult.fen,
          lastMove: null,
          bestArrow:
            fenResult.best_from_sq && fenResult.best_to_sq
              ? { from: fenResult.best_from_sq, to: fenResult.best_to_sq }
              : null,
          badgeOverlay: null,
          whiteWinPct: fenResult.white_win_pct,
          cpWhite: fenResult.cp_white,
          whiteName: "White",
          blackName: "Black",
          evalVisible: true,
        };
      }
      return {
        fen: fenInput.trim() || START_FEN,
        lastMove: null,
        bestArrow: null,
        badgeOverlay: null,
        whiteWinPct: 50,
        cpWhite: 0,
        whiteName: "White",
        blackName: "Black",
        evalVisible: false,
      };
    }

    if (!reviewResult) {
      return {
        fen: START_FEN,
        lastMove: null,
        bestArrow: null,
        badgeOverlay: null,
        whiteWinPct: 50,
        cpWhite: 0,
        whiteName: "White",
        blackName: "Black",
        evalVisible: false,
      };
    }

    if (!activeRec) {
      const startWin = reviewResult.win_curve[0] ?? 50;
      return {
        fen: reviewResult.start_fen || START_FEN,
        lastMove: null,
        bestArrow: null,
        badgeOverlay: null,
        whiteWinPct: startWin,
        cpWhite: 0,
        whiteName: reviewResult.white_name,
        blackName: reviewResult.black_name,
        evalVisible: true,
      };
    }

    let boardFen = activeRec.fen_after;
    let lastMv = { from: activeRec.from_sq, to: activeRec.to_sq };
    let badge: { square: string; classification: MoveClassification } | null = {
      square: activeRec.to_sq,
      classification: activeRec.classification,
    };

    if (showBestPreview) {
      try {
        const b = new Chess(activeRec.fen_before);
        const mv = b.move({
          from: activeRec.best_from_sq,
          to: activeRec.best_to_sq,
          promotion: (activeRec.best_move_uci[4] as "q" | "r" | "b" | "n" | undefined) ?? undefined,
        });
        boardFen = b.fen();
        lastMv = { from: mv.from, to: mv.to };
        badge = { square: mv.to, classification: "best" };
      } catch {
        // fallback cleanly
      }
    }

    const showSuboptimalArrow =
      activeRec.uci !== activeRec.best_move_uci &&
      ["inaccuracy", "mistake", "miss", "blunder", "good"].includes(activeRec.classification);

    return {
      fen: boardFen,
      lastMove: lastMv,
      bestArrow:
        showSuboptimalArrow || showBestPreview
          ? { from: activeRec.best_from_sq, to: activeRec.best_to_sq }
          : null,
      badgeOverlay: badge,
      whiteWinPct: activeRec.white_win_after_pct,
      cpWhite: activeRec.cp_after_white,
      whiteName: reviewResult.white_name,
      blackName: reviewResult.black_name,
      evalVisible: true,
    };
  }, [subMode, fenResult, fenInput, reviewResult, activeRec, showBestPreview]);

  const moveRows = useMemo(() => {
    if (!reviewResult) return [];
    const rows: { num: number; w?: typeof reviewResult.moves[0]; b?: typeof reviewResult.moves[0] }[] = [];
    for (let i = 0; i < reviewResult.moves.length; i += 2) {
      rows.push({
        num: reviewResult.moves[i].move_number,
        w: reviewResult.moves[i],
        b: reviewResult.moves[i + 1],
      });
    }
    return rows;
  }, [reviewResult]);

  const handleDownloadAnnotated = () => {
    if (!reviewResult?.annotated_pgn) return;
    const blob = new Blob([reviewResult.annotated_pgn], { type: "application/x-chess-pgn" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "trillium_reviewed.pgn";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <BoardWorkspace
      fen={stage.fen}
      orientation={orientation}
      interactive={false}
      premoveEnabled={false}
      lastMove={stage.lastMove}
      bestArrow={stage.bestArrow}
      badgeOverlay={stage.badgeOverlay}
      animateMoves={false}
      evalVisible={stage.evalVisible}
      whiteWinPct={stage.whiteWinPct}
      cpWhite={stage.cpWhite}
      whitePlayer={{ name: stage.whiteName, subtitle: "White" }}
      blackPlayer={{ name: stage.blackName, subtitle: "Black" }}
    >
      <div className="panel-header">
        <div className="panel-title-row">
          <button type="button" className="btn-icon" onClick={onBack} aria-label="Back to Lobby">
            <ArrowLeft size={16} strokeWidth={1.75} />
          </button>
          <h1 className="panel-title">Game Review</h1>
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          {reviewResult && subMode === "pgn" && (
            <>
              <button
                type="button"
                className="btn-icon"
                onClick={handleDownloadAnnotated}
                title="Download annotated PGN"
                aria-label="Download annotated PGN"
              >
                <Download size={15} strokeWidth={1.75} />
              </button>
              <button
                type="button"
                className="btn-icon"
                onClick={() => setReviewResult(null)}
                title="Load another PGN or FEN"
                aria-label="Load another PGN or FEN"
              >
                <FileText size={15} strokeWidth={1.75} />
              </button>
            </>
          )}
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
        {loading && progress && (
          <div className="inline-banner" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, fontWeight: 600 }}>
              <span>
                Reviewing move {progress.ply} / {progress.total}
                {progress.san ? ` (${progress.san})` : ""}
              </span>
              <span className="mono tabular-nums">
                {progress.total > 0 ? Math.round((progress.ply / progress.total) * 100) : 0}%
              </span>
            </div>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{
                  width: `${
                    progress.total > 0 ? Math.min(100, (progress.ply / progress.total) * 100) : 8
                  }%`,
                }}
              />
            </div>
          </div>
        )}

        {errorMsg && <div className="inline-error">{errorMsg}</div>}

        {/* Case A: PGN Review Results View */}
        {subMode === "pgn" && reviewResult ? (
          <>
            <div className="accuracy-pair">
              <div className="accuracy-side">
                <span style={{ fontSize: 12.5, color: "var(--text-secondary)", fontWeight: 600 }}>
                  White Accuracy
                </span>
                <span className="accuracy-val tabular-nums">{reviewResult.white_accuracy.toFixed(1)}%</span>
              </div>
              <div className="accuracy-side">
                <span style={{ fontSize: 12.5, color: "var(--text-secondary)", fontWeight: 600 }}>
                  Black Accuracy
                </span>
                <span className="accuracy-val tabular-nums">{reviewResult.black_accuracy.toFixed(1)}%</span>
              </div>
            </div>

            {reviewResult.opening && (
              <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                <span className="mono" style={{ color: "var(--text-primary)", fontWeight: 600 }}>
                  {reviewResult.opening.eco}
                </span>{" "}
                {reviewResult.opening.name}
              </div>
            )}

            <EvalGraph
              winCurve={reviewResult.win_curve}
              moves={reviewResult.moves}
              activePly={activePly}
              onSelectPly={(p) => navigateToPly(p)}
            />

            {activeRec ? (
              <CoachBubble
                classification={activeRec.classification}
                headline={`${activeRec.move_number}${activeRec.side === "white" ? "." : "..."} ${
                  activeRec.played_san
                }`}
                explanation={
                  activeRec.explanation ||
                  `${activeRec.played_san} (${activeRec.win_before_pct.toFixed(1)}% to ${activeRec.win_after_pct.toFixed(1)}%).`
                }
                bestSan={activeRec.uci !== activeRec.best_move_uci ? activeRec.best_san : undefined}
                multipv={activeRec.multipv}
                showBestLine={showBestPreview}
                onToggleBestLine={
                  activeRec.uci !== activeRec.best_move_uci
                    ? () => setShowBestPreview((s) => !s)
                    : undefined
                }
              />
            ) : (
              <div className="coach-bubble">
                <div style={{ fontWeight: 700, fontSize: 13.5 }}>Game Overview</div>
                <p className="coach-text">{reviewResult.white_summary}</p>
                <p className="coach-text">{reviewResult.black_summary}</p>
              </div>
            )}

            <div className="segmented">
              <button
                type="button"
                className={`segmented-btn${panelTab === "moves" ? " is-active" : ""}`}
                onClick={() => setPanelTab("moves")}
              >
                Moves
              </button>
              <button
                type="button"
                className={`segmented-btn${panelTab === "summary" ? " is-active" : ""}`}
                onClick={() => setPanelTab("summary")}
              >
                Summary (10 Badges)
              </button>
            </div>

            {panelTab === "moves" ? (
              <>
                <div className="move-list-scroll" aria-label="Reviewed moves">
                  {moveRows.map((row) => (
                    <div key={row.num} className="move-row">
                      <span className="move-num tabular-nums">{row.num}.</span>
                      {row.w ? (
                        <button
                          ref={activePly === row.w.ply ? activeMoveRef : null}
                          type="button"
                          className={`move-cell${activePly === row.w.ply ? " is-active" : ""}`}
                          onClick={() => navigateToPly(row.w!.ply)}
                        >
                          <ClassificationBadge classification={row.w.classification} size={16} />
                          <span>{row.w.played_san}</span>
                        </button>
                      ) : (
                        <span />
                      )}
                      {row.b ? (
                        <button
                          ref={activePly === row.b.ply ? activeMoveRef : null}
                          type="button"
                          className={`move-cell${activePly === row.b.ply ? " is-active" : ""}`}
                          onClick={() => navigateToPly(row.b!.ply)}
                        >
                          <ClassificationBadge classification={row.b.classification} size={16} />
                          <span>{row.b.played_san}</span>
                        </button>
                      ) : (
                        <span />
                      )}
                    </div>
                  ))}
                </div>

                <div style={{ display: "flex", justifyContent: "center", gap: 6 }}>
                  <button
                    type="button"
                    className="btn-icon"
                    disabled={activePly <= 0}
                    onClick={() => navigateToPly(0)}
                    aria-label="Start position"
                  >
                    <ChevronFirst size={16} strokeWidth={1.75} />
                  </button>
                  <button
                    type="button"
                    className="btn-icon"
                    disabled={activePly <= 0}
                    onClick={() => navigateToPly(activePly - 1)}
                    aria-label="Previous move"
                  >
                    <ChevronLeft size={16} strokeWidth={1.75} />
                  </button>
                  <button
                    type="button"
                    className="btn-icon"
                    disabled={activePly >= reviewResult.moves.length}
                    onClick={() => navigateToPly(activePly + 1)}
                    aria-label="Next move"
                  >
                    <ChevronRight size={16} strokeWidth={1.75} />
                  </button>
                  <button
                    type="button"
                    className="btn-icon"
                    disabled={activePly >= reviewResult.moves.length}
                    onClick={() => navigateToPly(reviewResult.moves.length)}
                    aria-label="Final move"
                  >
                    <ChevronLast size={16} strokeWidth={1.75} />
                  </button>
                </div>
              </>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <table className="scorecard-table" aria-label="10 classification counts">
                  <thead>
                    <tr style={{ borderTop: "none", color: "var(--text-muted)", fontSize: 11.5 }}>
                      <td style={{ fontWeight: 600 }}>Move Type</td>
                      <td style={{ textAlign: "right", fontWeight: 600 }}>White</td>
                      <td style={{ textAlign: "right", fontWeight: 600 }}>Black</td>
                    </tr>
                  </thead>
                  <tbody>
                    {ALL_CLASSIFICATIONS.map((key) => {
                      const meta = CLASSIFICATION_META[key];
                      return (
                        <tr key={key}>
                          <td>
                            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                              <ClassificationBadge classification={key} size={18} />
                              <span style={{ color: meta.color, fontWeight: 600 }}>{meta.label}</span>
                            </div>
                          </td>
                          <td className="mono tabular-nums" style={{ textAlign: "right" }}>
                            {reviewResult.white_counts[key] ?? 0}
                          </td>
                          <td className="mono tabular-nums" style={{ textAlign: "right" }}>
                            {reviewResult.black_counts[key] ?? 0}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>

                <div style={{ fontSize: 12.5, color: "var(--text-secondary)", lineHeight: 1.5 }}>
                  <div>{reviewResult.white_summary}</div>
                  <div style={{ marginTop: 4 }}>{reviewResult.black_summary}</div>
                </div>
              </div>
            )}
          </>
        ) : (
          /* Case B: PGN Import / FEN Analysis View */
          <>
            <div className="segmented">
              <button
                type="button"
                className={`segmented-btn${subMode === "pgn" ? " is-active" : ""}`}
                onClick={() => {
                  setSubMode("pgn");
                  setErrorMsg(null);
                }}
              >
                PGN Review
              </button>
              <button
                type="button"
                className={`segmented-btn${subMode === "fen" ? " is-active" : ""}`}
                onClick={() => {
                  setSubMode("fen");
                  setErrorMsg(null);
                }}
              >
                FEN Analysis
              </button>
            </div>

            <div>
              <div className="field-label">
                <span>Review Depth</span>
              </div>
              <div className="segmented">
                {(["fast", "standard", "deep"] as const).map((dm) => (
                  <button
                    key={dm}
                    type="button"
                    className={`segmented-btn${depthMode === dm ? " is-active" : ""}`}
                    onClick={() => setDepthMode(dm)}
                  >
                    {dm[0].toUpperCase() + dm.slice(1)}
                  </button>
                ))}
              </div>
            </div>

            {subMode === "pgn" ? (
              <>
                <div>
                  <div className="field-label">
                    <span>Paste PGN</span>
                    <button
                      type="button"
                      className="elo-stop-btn"
                      style={{ fontSize: 12, color: "var(--accent)", fontWeight: 600 }}
                      onClick={() => {
                        setPgnInput(SAMPLE_PGN);
                        setErrorMsg(null);
                      }}
                    >
                      Load Sample Game
                    </button>
                  </div>
                  <textarea
                    className="text-area"
                    placeholder="Paste PGN moves here..."
                    value={pgnInput}
                    onChange={(e) => setPgnInput(e.target.value)}
                  />
                </div>

                <div style={{ marginTop: "auto" }}>
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={loading}
                    onClick={() => runPgnReview(pgnInput, depthMode)}
                  >
                    <Search size={17} strokeWidth={2} />
                    {loading ? "Reviewing..." : "Analyze Game"}
                  </button>
                </div>
              </>
            ) : (
              <>
                <div>
                  <div className="field-label">
                    <span>FEN String</span>
                    <button
                      type="button"
                      className="elo-stop-btn"
                      style={{ fontSize: 12, color: "var(--accent)", fontWeight: 600 }}
                      onClick={() => {
                        setFenInput(SAMPLE_FEN);
                        setErrorMsg(null);
                      }}
                    >
                      Sample FEN
                    </button>
                  </div>
                  <input
                    type="text"
                    className="text-input mono"
                    value={fenInput}
                    onChange={(e) => setFenInput(e.target.value)}
                    placeholder={START_FEN}
                  />
                </div>

                {fenResult && (
                  <CoachBubble
                    classification="best"
                    headline={`Best: ${fenResult.best_san}`}
                    explanation={fenResult.explanation}
                    multipv={fenResult.multipv}
                  />
                )}

                <div style={{ marginTop: "auto" }}>
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={loading}
                    onClick={() => runFenAnalyze(fenInput)}
                  >
                    <Search size={17} strokeWidth={2} />
                    {loading ? "Analyzing..." : "Analyze Position"}
                  </button>
                </div>
              </>
            )}
          </>
        )}
      </div>

      <div className="panel-footer">
        <span className="mono tabular-nums" style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
          {reviewResult
            ? `${reviewResult.depth_mode} · ${reviewResult.elapsed_sec}s`
            : `Mode: ${depthMode}`}
        </span>
        <button type="button" className="footer-link-btn" onClick={onOpenCompute}>
          <SlidersHorizontal size={14} strokeWidth={1.75} />
          Compute
        </button>
      </div>
    </BoardWorkspace>
  );
};
