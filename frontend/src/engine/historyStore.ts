import type { StoredGameRecord } from "../types/chess";

const HISTORY_KEY = "trillium_game_history_v1";

export function loadGameHistory(): StoredGameRecord[] {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    if (!raw) return [];
    const arr = JSON.parse(raw);
    return Array.isArray(arr) ? arr : [];
  } catch {
    return [];
  }
}

export function appendGameHistory(entry: Omit<StoredGameRecord, "id" | "timestamp">): StoredGameRecord[] {
  const full: StoredGameRecord = {
    ...entry,
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    timestamp: Date.now(),
  };
  const next = [full, ...loadGameHistory()].slice(0, 40);
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(next));
  } catch {
    // ignore storage errors
  }
  return next;
}

export function clearGameHistory(): StoredGameRecord[] {
  try {
    localStorage.removeItem(HISTORY_KEY);
  } catch {
    // ignore
  }
  return [];
}
