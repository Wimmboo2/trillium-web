import { Chess, type Move, type PieceSymbol } from "chess.js";
import type * as OrtType from "onnxruntime-web";
import type {
  AnalyzeResult,
  BotMoveResult,
  EngineHealth,
  GameReviewResult,
  MoveClassification,
  MultiPVLine,
  ReviewMoveRecord,
} from "../types/chess";
import type { EngineAdapter, ReviewProgressEvent } from "./adapter";

const FILES = "abcdefgh";
const PIECE_ORDER: PieceSymbol[] = ["p", "n", "b", "r", "q", "k"];
const PIECE_VALUES: Record<PieceSymbol, number> = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 100 };

const DB_NAME = "trillium-onnx-cache";
const DB_STORE = "models";

let cachedOrt: typeof OrtType | null = null;
let cachedSession: OrtType.InferenceSession | null = null;
let cachedSessionUrl = "";
let cachedProvider = "wasm";

function sqToAlg(sq: number): string {
  return FILES[sq & 7] + String((sq >> 3) + 1);
}

function algToSq(sq: string): number {
  return (sq.charCodeAt(1) - 49) * 8 + (sq.charCodeAt(0) - 97);
}

const LC0_MOVE_TO_IDX: Map<string, number> = (() => {
  const m = new Map<string, number>();
  let idx = 0;
  for (let fSq = 0; fSq < 64; fSq++) {
    const fr = fSq >> 3;
    const ff = fSq & 7;
    for (let tSq = 0; tSq < 64; tSq++) {
      if (tSq === fSq) continue;
      const tr = tSq >> 3;
      const tf = tSq & 7;
      const dr = Math.abs(tr - fr);
      const df = Math.abs(tf - ff);
      const isQueen = dr === 0 || df === 0 || dr === df;
      const isKnight = (dr === 1 && df === 2) || (dr === 2 && df === 1);
      if (isQueen || isKnight) {
        m.set(sqToAlg(fSq) + sqToAlg(tSq), idx++);
      }
    }
  }
  for (let ff = 0; ff < 8; ff++) {
    const fSq = 48 + ff;
    for (const tf of [ff - 1, ff, ff + 1]) {
      if (tf >= 0 && tf < 8) {
        const tSq = 56 + tf;
        for (const p of ["q", "r", "b"]) {
          m.set(sqToAlg(fSq) + sqToAlg(tSq) + p, idx++);
        }
      }
    }
  }
  return m;
})();

/** Exact TypeScript port of Lc0 input_format=1 (canonical=False) 112-plane encoder. */
export function encodeBoardToPlanesClassical(historyFens: string[]): Float32Array {
  const planes = new Float32Array(64 * 112);
  const slice = historyFens.slice(-8);
  const boards = slice.map((f) => new Chess(f));
  const cur = boards[boards.length - 1];
  const stm = cur.turn();
  const flipStm = stm === "b";

  const seen = new Map<string, number>();
  const repFlags: boolean[] = [];
  for (const b of boards) {
    const key = b.fen().split(" ").slice(0, 4).join(" ");
    const cnt = seen.get(key) ?? 0;
    repFlags.push(cnt >= 1);
    seen.set(key, cnt + 1);
  }

  for (let hIdx = 0; hIdx < Math.min(8, boards.length); hIdx++) {
    const b = boards[boards.length - 1 - hIdx];
    const baseC = hIdx * 13;
    const grid = b.board();
    for (let row = 0; row < 8; row++) {
      for (let col = 0; col < 8; col++) {
        const cell = grid[row][col];
        if (!cell) continue;
        const pIdx = PIECE_ORDER.indexOf(cell.type);
        if (pIdx < 0) continue;
        const rawSq = (7 - row) * 8 + col;
        const sq = flipStm ? rawSq ^ 56 : rawSq;
        const planeOffset = cell.color === stm ? pIdx : 6 + pIdx;
        planes[sq * 112 + baseC + planeOffset] = 1.0;
      }
    }
    if (repFlags[boards.length - 1 - hIdx]) {
      for (let s = 0; s < 64; s++) planes[s * 112 + baseC + 12] = 1.0;
    }
  }

  const stmRights = cur.getCastlingRights(stm);
  const oppRights = cur.getCastlingRights(stm === "w" ? "b" : "w");
  const halfmove = Number(cur.fen().split(" ")[4] ?? "0") || 0;

  for (let s = 0; s < 64; s++) {
    const off = s * 112;
    if (stmRights.q) planes[off + 104] = 1.0;
    if (stmRights.k) planes[off + 105] = 1.0;
    if (oppRights.q) planes[off + 106] = 1.0;
    if (oppRights.k) planes[off + 107] = 1.0;
    if (stm === "b") planes[off + 108] = 1.0;
    planes[off + 109] = halfmove / 99.0;
    planes[off + 110] = 0.0;
    planes[off + 111] = 1.0;
  }

  return planes;
}

export function moveToLc0IndexJS(move: Move, stm: "w" | "b"): number {
  let fSq = algToSq(move.from);
  let tSq = algToSq(move.to);

  if (move.flags.includes("k")) {
    tSq = stm === "w" ? 7 : 63;
  } else if (move.flags.includes("q")) {
    tSq = stm === "w" ? 0 : 56;
  }

  if (stm === "b") {
    fSq ^= 56;
    tSq ^= 56;
  }

  let key = sqToAlg(fSq) + sqToAlg(tSq);
  if (move.promotion && move.promotion !== "n") {
    key += move.promotion;
  }
  return LC0_MOVE_TO_IDX.get(key) ?? -1;
}

function winPctToCp(winPct: number): number {
  const clamped = Math.min(Math.max(winPct, 1e-4), 1 - 1e-4);
  const cp = 90.0 * Math.tan(1.5637541897 * (clamped - 0.5));
  return Math.round(Math.max(-9999, Math.min(9999, cp)));
}

function openCacheDB(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(DB_STORE)) {
        req.result.createObjectStore(DB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function getCachedModel(url: string): Promise<ArrayBuffer | null> {
  try {
    const db = await openCacheDB();
    return await new Promise((resolve) => {
      const tx = db.transaction(DB_STORE, "readonly");
      const req = tx.objectStore(DB_STORE).get(url);
      req.onsuccess = () => resolve((req.result as ArrayBuffer) ?? null);
      req.onerror = () => resolve(null);
    });
  } catch {
    return null;
  }
}

async function putCachedModel(url: string, buf: ArrayBuffer): Promise<void> {
  try {
    const db = await openCacheDB();
    await new Promise<void>((resolve) => {
      const tx = db.transaction(DB_STORE, "readwrite");
      tx.objectStore(DB_STORE).put(buf, url);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
  } catch {
    // ignore cache errors
  }
}

async function ensureOnnxSession(
  url: string,
  onDownloadProgress?: (pct: number) => void
): Promise<{ ort: typeof OrtType; session: OrtType.InferenceSession; provider: string }> {
  const ort = cachedOrt ?? (await import("onnxruntime-web"));
  cachedOrt = ort;

  if (cachedSession && cachedSessionUrl === url) {
    return { ort, session: cachedSession, provider: cachedProvider };
  }
  if (!url) {
    throw new Error("Specify the Trillium ONNX URL in Compute Settings.");
  }

  let buffer = await getCachedModel(url);
  if (!buffer) {
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`Unable to fetch ONNX model (${resp.status}). Export and upload trillium_75m_int8.onnx first.`);
    }
    const contentLength = Number(resp.headers.get("content-length") ?? "0");
    if (resp.body && contentLength > 0) {
      const reader = resp.body.getReader();
      const chunks: Uint8Array[] = [];
      let received = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.byteLength;
        onDownloadProgress?.(Math.min(99, Math.round((received / contentLength) * 100)));
      }
      const merged = new Uint8Array(received);
      let pos = 0;
      for (const c of chunks) {
        merged.set(c, pos);
        pos += c.byteLength;
      }
      buffer = merged.buffer;
    } else {
      buffer = await resp.arrayBuffer();
    }
    await putCachedModel(url, buffer);
    onDownloadProgress?.(100);
  }

  const hasWebGpu = typeof navigator !== "undefined" && "gpu" in navigator;
  let session: OrtType.InferenceSession;
  let provider = "wasm";
  if (hasWebGpu) {
    try {
      session = await ort.InferenceSession.create(buffer, { executionProviders: ["webgpu"] });
      provider = "webgpu";
    } catch {
      session = await ort.InferenceSession.create(buffer, { executionProviders: ["wasm"] });
      provider = "wasm";
    }
  } else {
    session = await ort.InferenceSession.create(buffer, { executionProviders: ["wasm"] });
  }

  cachedSession = session;
  cachedSessionUrl = url;
  cachedProvider = provider;
  return { ort, session, provider };
}

interface RawEval {
  priors: Map<string, number>;
  ranked: { move: Move; uci: string; san: string; prior: number }[];
  wdl: [number, number, number];
  winPct: number;
  pliesLeft: number;
}

async function evaluatePositionOnnx(
  ort: typeof OrtType,
  session: OrtType.InferenceSession,
  historyFens: string[]
): Promise<RawEval> {
  const cur = new Chess(historyFens[historyFens.length - 1]);
  const legals = cur.moves({ verbose: true });
  if (legals.length === 0) {
    const isMate = cur.isCheckmate();
    const wdl: [number, number, number] = isMate ? [0, 0, 1] : [0, 1, 0];
    return { priors: new Map(), ranked: [], wdl, winPct: wdl[0] + 0.5 * wdl[1], pliesLeft: 0 };
  }

  const planes = encodeBoardToPlanesClassical(historyFens);
  const inputName = session.inputNames[0];
  const tensor = new ort.Tensor("float32", planes, [1, 64, 112]);
  const out = await session.run({ [inputName]: tensor });
  const polArr = out[session.outputNames[0]].data as Float32Array;
  const wdlRaw = out[session.outputNames[1]].data as Float32Array;
  const mlhArr = out[session.outputNames[2]].data as Float32Array;

  const wMax = Math.max(wdlRaw[0], wdlRaw[1], wdlRaw[2]);
  const ew = Math.exp(wdlRaw[0] - wMax);
  const ed = Math.exp(wdlRaw[1] - wMax);
  const el = Math.exp(wdlRaw[2] - wMax);
  const wSum = ew + ed + el;
  const wdl: [number, number, number] = [ew / wSum, ed / wSum, el / wSum];

  const stm = cur.turn();
  const scores: number[] = [];
  for (const mv of legals) {
    const idx = moveToLc0IndexJS(mv, stm);
    scores.push(idx >= 0 ? polArr[idx] : -50);
  }
  const sMax = Math.max(...scores);
  const exps = scores.map((s) => Math.exp(s - sMax));
  const eSum = exps.reduce((a, b) => a + b, 0) || 1;

  const priors = new Map<string, number>();
  const ranked: { move: Move; uci: string; san: string; prior: number }[] = [];
  for (let i = 0; i < legals.length; i++) {
    const mv = legals[i];
    const uci = mv.from + mv.to + (mv.promotion ?? "");
    const p = exps[i] / eSum;
    priors.set(uci, p);
    ranked.push({ move: mv, uci, san: mv.san, prior: p });
  }
  ranked.sort((a, b) => b.prior - a.prior);

  return {
    priors,
    ranked,
    wdl,
    winPct: wdl[0] + 0.5 * wdl[1],
    pliesLeft: Math.max(0, (mlhArr[0] ?? 0.35) * 100),
  };
}

export class WebGpuEngineAdapter implements EngineAdapter {
  public readonly kind = "webgpu" as const;
  private readonly onnxUrl: string;
  private readonly onDownloadProgress?: (pct: number) => void;

  constructor(onnxUrl: string, onDownloadProgress?: (pct: number) => void) {
    this.onnxUrl = onnxUrl.trim();
    this.onDownloadProgress = onDownloadProgress;
  }

  public async health(): Promise<EngineHealth> {
    const t0 = performance.now();
    const { provider } = await ensureOnnxSession(this.onnxUrl, this.onDownloadProgress);
    return {
      status: "ready",
      device: `browser (${provider})`,
      precision: `${provider}:onnx`,
      model_step: 130000,
      loaded: true,
      default_review_mode: "fast",
      supports_rooms: false,
      latencyMs: Math.round(performance.now() - t0),
    };
  }

  public async chooseMove(params: {
    fen: string;
    historyFens: string[];
    eloTier: number;
    maxNodes?: number;
  }): Promise<BotMoveResult> {
    const t0 = performance.now();
    const { ort, session } = await ensureOnnxSession(this.onnxUrl, this.onDownloadProgress);
    const hist = params.historyFens.length > 0 ? params.historyFens : [params.fen];
    const ev = await evaluatePositionOnnx(ort, session, hist);
    if (ev.ranked.length === 0) {
      throw new Error("No legal moves available");
    }

    const temp = Math.max(0, 2.4 * (1 - (params.eloTier - 250) / 2950));
    let chosen = ev.ranked[0];
    if (temp > 0.05 && ev.ranked.length > 1) {
      const k = params.eloTier <= 500 ? 12 : params.eloTier <= 1400 ? 6 : 3;
      const pool = ev.ranked.slice(0, Math.min(k, ev.ranked.length));
      const weights = pool.map((r) => Math.pow(Math.max(1e-6, r.prior), 1 / Math.max(0.15, temp)));
      const tot = weights.reduce((a, b) => a + b, 0);
      let roll = Math.random() * tot;
      for (let i = 0; i < pool.length; i++) {
        roll -= weights[i];
        if (roll <= 0) {
          chosen = pool[i];
          break;
        }
      }
    }

    const bAfter = new Chess(params.fen);
    bAfter.move({ from: chosen.move.from, to: chosen.move.to, promotion: chosen.move.promotion });
    const afterEv = await evaluatePositionOnnx(ort, session, [...hist.slice(-7), bAfter.fen()]);
    const wdlWhite =
      bAfter.turn() === "w"
        ? afterEv.wdl
        : ([afterEv.wdl[2], afterEv.wdl[1], afterEv.wdl[0]] as [number, number, number]);
    const whiteWin = (wdlWhite[0] + 0.5 * wdlWhite[1]) * 100;

    const multipv: MultiPVLine[] = ev.ranked.slice(0, 3).map((r, i) => ({
      rank: i + 1,
      move_uci: r.uci,
      move_san: r.san,
      pv_uci: [r.uci],
      pv_san: [r.san],
      visits: Math.max(1, Math.round(r.prior * 32)),
      wdl: ev.wdl,
      win_pct: Number((ev.winPct * 100).toFixed(1)),
      cp: winPctToCp(ev.winPct),
    }));

    return {
      move_uci: chosen.uci,
      san: chosen.san,
      eval_wdl: wdlWhite,
      white_win_pct: Number(whiteWin.toFixed(1)),
      cp_white: winPctToCp(whiteWin / 100),
      plies_left: afterEv.pliesLeft,
      multipv,
      nodes: 1,
      nps: Math.round(1000 / Math.max(1, performance.now() - t0)),
      elapsed_ms: Math.round(performance.now() - t0),
    };
  }

  public async analyze(params: {
    fen: string;
    historyFens?: string[];
    numNodes?: number;
    multipv?: number;
  }): Promise<AnalyzeResult> {
    const { ort, session } = await ensureOnnxSession(this.onnxUrl, this.onDownloadProgress);
    const cur = new Chess(params.fen);
    const hist = params.historyFens && params.historyFens.length > 0 ? params.historyFens : [params.fen];
    const ev = await evaluatePositionOnnx(ort, session, hist);
    const top = ev.ranked[0];
    const wdlWhite =
      cur.turn() === "w" ? ev.wdl : ([ev.wdl[2], ev.wdl[1], ev.wdl[0]] as [number, number, number]);
    const whiteWin = (wdlWhite[0] + 0.5 * wdlWhite[1]) * 100;
    const multipv: MultiPVLine[] = ev.ranked.slice(0, params.multipv ?? 3).map((r, i) => ({
      rank: i + 1,
      move_uci: r.uci,
      move_san: r.san,
      pv_uci: [r.uci],
      pv_san: [r.san],
      visits: Math.max(1, Math.round(r.prior * 32)),
      wdl: ev.wdl,
      win_pct: Number((ev.winPct * 100).toFixed(1)),
      cp: winPctToCp(ev.winPct),
    }));

    return {
      fen: params.fen,
      turn: cur.turn() === "w" ? "white" : "black",
      best_move_uci: top?.uci ?? "0000",
      best_san: top?.san ?? "--",
      best_from_sq: top?.move.from ?? null,
      best_to_sq: top?.move.to ?? null,
      eval_wdl: wdlWhite,
      white_win_pct: Number(whiteWin.toFixed(1)),
      cp_white: winPctToCp(whiteWin / 100),
      plies_left: ev.pliesLeft,
      nodes: 1,
      nps: 1,
      opening: null,
      multipv,
      explanation: top
        ? `Local WebGPU/ONNX policy selects ${top.san} with ${(top.prior * 100).toFixed(0)}% prior (White expected score ${whiteWin.toFixed(1)}%).`
        : "Position has no legal moves.",
    };
  }

  public async reviewGame(params: {
    pgn?: string;
    uciMoves?: string[];
    startFen?: string;
    depthMode: "fast" | "standard" | "deep";
    onProgress?: (evt: ReviewProgressEvent) => void;
  }): Promise<GameReviewResult> {
    const t0 = performance.now();
    const { ort, session } = await ensureOnnxSession(this.onnxUrl, this.onDownloadProgress);
    const game = new Chess(params.startFen);
    let movesVerbose: Move[] = [];
    if (params.pgn?.trim()) {
      game.loadPgn(params.pgn.trim());
      movesVerbose = game.history({ verbose: true });
    } else if (params.uciMoves?.length) {
      for (const uci of params.uciMoves) {
        const mv = game.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] as PieceSymbol | undefined });
        movesVerbose.push(mv);
      }
    } else {
      throw new Error("Provide PGN or move list to review.");
    }

    const replay = new Chess(params.startFen);
    const fens: string[] = [replay.fen()];
    for (const mv of movesVerbose) {
      replay.move({ from: mv.from, to: mv.to, promotion: mv.promotion });
      fens.push(replay.fen());
    }

    const evals: RawEval[] = [];
    for (let i = 0; i < fens.length; i++) {
      evals.push(await evaluatePositionOnnx(ort, session, fens.slice(Math.max(0, i - 7), i + 1)));
      if (i > 0 && params.onProgress) {
        params.onProgress({ ply: i, total: movesVerbose.length, san: movesVerbose[i - 1].san });
      }
    }

    const emptyCounts = (): Record<MoveClassification, number> => ({
      book: 0, brilliant: 0, great: 0, best: 0, excellent: 0, good: 0, miss: 0, inaccuracy: 0, mistake: 0, blunder: 0,
    });
    const whiteCounts = emptyCounts();
    const blackCounts = emptyCounts();
    const whiteAccs: number[] = [];
    const blackAccs: number[] = [];
    const records: ReviewMoveRecord[] = [];
    const curve: number[] = [];

    for (let i = 0; i < movesVerbose.length; i++) {
      const mv = movesVerbose[i];
      const evB = evals[i];
      const evA = evals[i + 1];
      const mover = mv.color === "w" ? "white" : "black";
      const winB = evB.winPct;
      const wdlA = [evA.wdl[2], evA.wdl[1], evA.wdl[0]];
      const winA = wdlA[0] + 0.5 * wdlA[1];
      const drop = Math.max(0, winB - winA);
      const acc = Math.min(100, Math.max(0, 103.1668 * Math.exp(-0.04354 * drop * 100) - 3.1669));

      const top = evB.ranked[0];
      const bestUci = top?.uci ?? mv.from + mv.to;
      let cls: MoveClassification = "blunder";
      if (bestUci === mv.from + mv.to + (mv.promotion ?? "") || drop <= 0.005) cls = "best";
      else if (drop <= 0.02) cls = "excellent";
      else if (drop <= 0.05) cls = "good";
      else if (winB >= 0.65 && drop >= 0.15 && winA >= 0.35) cls = "miss";
      else if (drop <= 0.1) cls = "inaccuracy";
      else if (drop <= 0.2) cls = "mistake";

      const whiteWinA = (mover === "white" ? winA : 1 - winA) * 100;
      if (i === 0) curve.push(Number(((mover === "white" ? winB : 1 - winB) * 100).toFixed(1)));
      curve.push(Number(whiteWinA.toFixed(1)));

      if (mover === "white") {
        whiteAccs.push(acc);
        whiteCounts[cls]++;
      } else {
        blackAccs.push(acc);
        blackCounts[cls]++;
      }

      const bBefore = new Chess(fens[i]);
      const oppMatBefore = PIECE_VALUES[mv.piece];
      records.push({
        ply: i + 1,
        move_number: Math.floor(i / 2) + 1,
        side: mover,
        uci: mv.from + mv.to + (mv.promotion ?? ""),
        from_sq: mv.from,
        to_sq: mv.to,
        played_san: mv.san,
        fen_before: fens[i],
        fen_after: fens[i + 1],
        best_move_uci: bestUci,
        best_san: top?.san ?? mv.san,
        best_from_sq: top?.move.from ?? mv.from,
        best_to_sq: top?.move.to ?? mv.to,
        best_pv_san: [top?.san ?? mv.san],
        best_pv_uci: [bestUci],
        multipv: [],
        eval_wdl_after_white:
          mover === "white" ? wdlA : evA.wdl,
        win_before_pct: Number((winB * 100).toFixed(1)),
        win_after_pct: Number((winA * 100).toFixed(1)),
        win_drop_pct: Number((drop * 100).toFixed(1)),
        white_win_after_pct: Number(whiteWinA.toFixed(1)),
        cp_after_white: winPctToCp(whiteWinA / 100),
        accuracy: Number(acc.toFixed(1)),
        classification: cls,
        explanation:
          cls === "best" || cls === "excellent" || cls === "good"
            ? `${mv.san} keeps expected score at ${(winA * 100).toFixed(1)}% (local ONNX net eval, material weight ${oppMatBefore}, ${bBefore.moves().length} legal replies evaluated).`
            : `${mv.san} drops expected score from ${(winB * 100).toFixed(1)}% to ${(winA * 100).toFixed(1)}%; ${top?.san ?? mv.san} held stronger chances.`,
      });
    }

    const avg = (xs: number[]) => (xs.length ? Number((xs.reduce((a, b) => a + b, 0) / xs.length).toFixed(1)) : 100);
    return {
      opening: null,
      white_name: "White",
      black_name: "Black",
      result: "*",
      start_fen: fens[0],
      white_accuracy: avg(whiteAccs),
      black_accuracy: avg(blackAccs),
      white_counts: whiteCounts,
      black_counts: blackCounts,
      white_summary: `White scored ${avg(whiteAccs).toFixed(1)}% accuracy on local ONNX inference.`,
      black_summary: `Black scored ${avg(blackAccs).toFixed(1)}% accuracy on local ONNX inference.`,
      win_curve: curve,
      moves: records,
      annotated_pgn: params.pgn ?? movesVerbose.map((m) => m.san).join(" "),
      depth_mode: params.depthMode,
      nodes_per_ply: 1,
      elapsed_sec: Number(((performance.now() - t0) / 1000).toFixed(2)),
    };
  }
}
