import type {
  AnalyzeResult,
  BackendConfig,
  BackendKind,
  BotMoveResult,
  EngineHealth,
  GameReviewResult,
} from "../types/chess";
import type { EngineAdapter, ReviewProgressEvent } from "./adapter";

export class RemoteEngineAdapter implements EngineAdapter {
  public readonly kind: BackendKind;
  private readonly baseUrl: string;
  private readonly apiKey: string;

  constructor(cfg: BackendConfig) {
    this.kind = cfg.kind;
    const rawUrl = cfg.kind === "colab" ? cfg.colabUrl : cfg.modalUrl;
    const rawKey = cfg.kind === "colab" ? cfg.colabApiKey : cfg.modalApiKey;
    this.baseUrl = rawUrl.trim().replace(/\/+$/, "");
    this.apiKey = rawKey.trim();
  }

  private headers(): Record<string, string> {
    const h: Record<string, string> = { "Content-Type": "application/json" };
    if (this.apiKey) {
      h.Authorization = `Bearer ${this.apiKey}`;
    }
    return h;
  }

  private assertUrl(): void {
    if (!this.baseUrl) {
      throw new Error(`Enter your ${this.kind === "colab" ? "Colab Tunnel" : "Modal GPU"} URL in Compute Settings.`);
    }
  }

  public async health(): Promise<EngineHealth> {
    this.assertUrl();
    const t0 = performance.now();
    const resp = await fetch(`${this.baseUrl}/api/health`, {
      method: "GET",
      headers: this.apiKey ? { Authorization: `Bearer ${this.apiKey}` } : undefined,
    });
    if (!resp.ok) {
      throw new Error(`Health check failed (${resp.status})`);
    }
    const data = (await resp.json()) as EngineHealth;
    data.latencyMs = Math.round(performance.now() - t0);
    return data;
  }

  public async chooseMove(params: {
    fen: string;
    historyFens: string[];
    eloTier: number;
    maxNodes?: number;
  }): Promise<BotMoveResult> {
    this.assertUrl();
    const resp = await fetch(`${this.baseUrl}/api/move`, {
      method: "POST",
      headers: this.headers(),
      body: JSON.stringify({
        fen: params.fen,
        history_fens: params.historyFens,
        elo_tier: params.eloTier,
        max_nodes: params.maxNodes,
      }),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: `HTTP ${resp.status}` }));
      throw new Error(err.detail || `Move request failed (${resp.status})`);
    }
    return (await resp.json()) as BotMoveResult;
  }

  public async analyze(params: {
    fen: string;
    historyFens?: string[];
    numNodes?: number;
    multipv?: number;
  }): Promise<AnalyzeResult> {
    this.assertUrl();
    const resp = await fetch(`${this.baseUrl}/api/analyze`, {
      method: "POST",
      headers: this.headers(),
      body: JSON.stringify({
        fen: params.fen,
        history_fens: params.historyFens ?? [],
        num_nodes: params.numNodes ?? 64,
        multipv: params.multipv ?? 3,
      }),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: `HTTP ${resp.status}` }));
      throw new Error(err.detail || `Analyze failed (${resp.status})`);
    }
    return (await resp.json()) as AnalyzeResult;
  }

  public async reviewGame(params: {
    pgn?: string;
    uciMoves?: string[];
    startFen?: string;
    depthMode: "fast" | "standard" | "deep";
    explainAllMoves?: boolean;
    onProgress?: (evt: ReviewProgressEvent) => void;
  }): Promise<GameReviewResult> {
    this.assertUrl();
    const payload = JSON.stringify({
      pgn: params.pgn,
      uci_moves: params.uciMoves,
      start_fen: params.startFen,
      depth_mode: params.depthMode,
      explain_all_moves: params.explainAllMoves ?? true,
    });

    const resp = await fetch(`${this.baseUrl}/api/review/stream`, {
      method: "POST",
      headers: this.headers(),
      body: payload,
    });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: `HTTP ${resp.status}` }));
      throw new Error(err.detail || `Review request failed (${resp.status})`);
    }

    if (!resp.body) {
      const fallback = await fetch(`${this.baseUrl}/api/review`, {
        method: "POST",
        headers: this.headers(),
        body: payload,
      });
      if (!fallback.ok) throw new Error(`Review failed (${fallback.status})`);
      return (await fallback.json()) as GameReviewResult;
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finalResult: GameReviewResult | null = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split("\n\n");
      buffer = frames.pop() ?? "";
      for (const frame of frames) {
        const line = frame
          .split("\n")
          .find((l) => l.startsWith("data: "));
        if (!line) continue;
        const msg = JSON.parse(line.slice(6)) as {
          type: string;
          ply?: number;
          total?: number;
          san?: string;
          classification?: string;
          result?: GameReviewResult;
          detail?: string;
        };
        if (msg.type === "progress" && params.onProgress && msg.ply != null && msg.total != null) {
          params.onProgress({
            ply: msg.ply,
            total: msg.total,
            san: msg.san,
            classification: msg.classification,
          });
        } else if (msg.type === "error") {
          throw new Error(msg.detail || "Review failed");
        } else if (msg.type === "complete" && msg.result) {
          finalResult = msg.result;
        }
      }
    }

    if (!finalResult) {
      throw new Error("Review stream closed before completing.");
    }
    return finalResult;
  }
}
