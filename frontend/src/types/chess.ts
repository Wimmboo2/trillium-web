export type ViewMode = "lobby" | "bot" | "friend" | "review";

export type SideColor = "white" | "black";

export type MoveClassification =
  | "book"
  | "brilliant"
  | "great"
  | "best"
  | "excellent"
  | "good"
  | "miss"
  | "inaccuracy"
  | "mistake"
  | "blunder";

export const ALL_CLASSIFICATIONS: MoveClassification[] = [
  "brilliant",
  "great",
  "best",
  "excellent",
  "good",
  "book",
  "inaccuracy",
  "mistake",
  "miss",
  "blunder",
];

export type BackendKind = "colab" | "modal" | "webgpu";

export interface BackendConfig {
  kind: BackendKind;
  colabUrl: string;
  colabApiKey: string;
  modalUrl: string;
  modalApiKey: string;
  onnxUrl: string;
}

export interface EngineHealth {
  status: "loading" | "ready" | "error";
  device: string;
  precision: string;
  model_step: number;
  loaded: boolean;
  is_mock?: boolean;
  default_review_mode: "fast" | "standard" | "deep";
  supports_rooms: boolean;
  latencyMs?: number;
  error?: string | null;
}

export interface MultiPVLine {
  rank: number;
  move_uci: string;
  move_san: string;
  pv_uci: string[];
  pv_san: string[];
  visits: number;
  wdl: number[];
  win_pct: number;
  cp: number;
}

export interface BotMoveResult {
  move_uci: string;
  san: string;
  eval_wdl: number[];
  white_win_pct: number;
  cp_white: number;
  plies_left: number;
  multipv: MultiPVLine[];
  nodes: number;
  nps: number;
  elapsed_ms: number;
}

export interface OpeningInfo {
  eco: string;
  name: string;
}

export interface AnalyzeResult {
  fen: string;
  turn: SideColor;
  best_move_uci: string;
  best_san: string;
  best_from_sq?: string | null;
  best_to_sq?: string | null;
  eval_wdl: number[];
  white_win_pct: number;
  cp_white: number;
  plies_left: number;
  nodes: number;
  nps: number;
  opening?: OpeningInfo | null;
  multipv: MultiPVLine[];
  explanation: string;
}

export interface ReviewMoveRecord {
  ply: number;
  move_number: number;
  side: SideColor;
  uci: string;
  from_sq: string;
  to_sq: string;
  played_san: string;
  fen_before: string;
  fen_after: string;
  best_move_uci: string;
  best_san: string;
  best_from_sq: string;
  best_to_sq: string;
  best_pv_san: string[];
  best_pv_uci: string[];
  multipv: MultiPVLine[];
  eval_wdl_after_white: number[];
  win_before_pct: number;
  win_after_pct: number;
  win_drop_pct: number;
  white_win_after_pct: number;
  cp_after_white: number;
  accuracy: number;
  classification: MoveClassification;
  explanation?: string | null;
}

export interface GameReviewResult {
  opening?: OpeningInfo | null;
  white_name: string;
  black_name: string;
  result: string;
  start_fen: string;
  white_accuracy: number;
  black_accuracy: number;
  white_counts: Record<MoveClassification, number>;
  black_counts: Record<MoveClassification, number>;
  white_summary: string;
  black_summary: string;
  win_curve: number[];
  moves: ReviewMoveRecord[];
  annotated_pgn: string;
  depth_mode: string;
  nodes_per_ply: number;
  elapsed_sec: number;
}

export interface StoredGameRecord {
  id: string;
  timestamp: number;
  mode: "bot" | "friend";
  whiteName: string;
  blackName: string;
  result: string;
  termination: string;
  pgn: string;
  eloTier?: number;
}

export interface RoomTimeControl {
  initial_sec: number;
  increment_sec: number;
}

export interface RoomSnapshot {
  type: string;
  room_code: string;
  status: "waiting" | "playing" | "finished";
  fen: string;
  turn: SideColor;
  uci_moves: string[];
  san_moves: string[];
  last_move: string | null;
  in_check: boolean;
  white_name: string | null;
  black_name: string | null;
  white_connected: boolean;
  black_connected: boolean;
  time_control: RoomTimeControl | null;
  white_ms: number | null;
  black_ms: number | null;
  result: string;
  termination: string | null;
  draw_offer_by: SideColor | null;
  rematch_requests: SideColor[];
  pgn: string | null;
  your_color?: SideColor;
  player_token?: string;
}
