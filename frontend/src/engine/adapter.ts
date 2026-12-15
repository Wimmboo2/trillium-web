import type {
  AnalyzeResult,
  BackendConfig,
  BackendKind,
  BotMoveResult,
  EngineHealth,
  GameReviewResult,
} from "../types/chess";

export interface ReviewProgressEvent {
  ply: number;
  total: number;
  san?: string;
  classification?: string;
  message?: string;
}

export interface EngineAdapter {
  readonly kind: BackendKind;
  health(): Promise<EngineHealth>;
  chooseMove(params: {
    fen: string;
    historyFens: string[];
    eloTier: number;
    maxNodes?: number;
  }): Promise<BotMoveResult>;
  analyze(params: {
    fen: string;
    historyFens?: string[];
    numNodes?: number;
    multipv?: number;
  }): Promise<AnalyzeResult>;
  reviewGame(params: {
    pgn?: string;
    uciMoves?: string[];
    startFen?: string;
    depthMode: "fast" | "standard" | "deep";
    explainAllMoves?: boolean;
    onProgress?: (evt: ReviewProgressEvent) => void;
  }): Promise<GameReviewResult>;
}

const STORAGE_KEY = "trillium_backend_config_v1";

export const DEFAULT_ONNX_URL =
  "https://huggingface.co/Wimmboo2/trillium-75m/resolve/main/trillium_75m_int8.onnx";

function isValidBackendKind(value: unknown): value is BackendKind {
  return value === "colab" || value === "modal" || value === "webgpu";
}

export const DEFAULT_BACKEND_CONFIG: BackendConfig = {
  kind: "webgpu",
  colabUrl: "",
  colabApiKey: "",
  modalUrl: "",
  modalApiKey: "",
  onnxUrl: DEFAULT_ONNX_URL,
};

export function loadBackendConfig(): BackendConfig {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_BACKEND_CONFIG };
    const parsed = JSON.parse(raw) as Partial<BackendConfig> & {
      customUrl?: string;
      apiKey?: string;
    };
    const kind = isValidBackendKind(parsed.kind) ? parsed.kind : DEFAULT_BACKEND_CONFIG.kind;
    const legacyUrl = typeof parsed.customUrl === "string" ? parsed.customUrl : "";
    const legacyKey = typeof parsed.apiKey === "string" ? parsed.apiKey : "";
    return {
      kind,
      colabUrl: parsed.colabUrl ?? (kind === "colab" ? legacyUrl : ""),
      colabApiKey: parsed.colabApiKey ?? (kind === "colab" ? legacyKey : ""),
      modalUrl: parsed.modalUrl ?? (kind === "modal" ? legacyUrl : ""),
      modalApiKey: parsed.modalApiKey ?? (kind === "modal" ? legacyKey : ""),
      onnxUrl: parsed.onnxUrl ?? DEFAULT_ONNX_URL,
    };
  } catch {
    return { ...DEFAULT_BACKEND_CONFIG };
  }
}

export function saveBackendConfig(cfg: BackendConfig): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(cfg));
  } catch {
    // ignore storage errors
  }
}

export function backendDisplayLabel(cfg: BackendConfig): string {
  switch (cfg.kind) {
    case "colab":
      return "Colab T4";
    case "modal":
      return "Modal GPU";
    case "webgpu":
      return "WebGPU";
  }
}
