export const ROOMS_HTTP_BASE = (import.meta.env.VITE_ROOMS_URL ?? "").trim().replace(/\/+$/, "");

export function getRoomsWsBase(): string {
  if (ROOMS_HTTP_BASE) {
    if (ROOMS_HTTP_BASE.startsWith("https://")) {
      return `wss://${ROOMS_HTTP_BASE.slice("https://".length)}`;
    }
    if (ROOMS_HTTP_BASE.startsWith("http://")) {
      return `ws://${ROOMS_HTTP_BASE.slice("http://".length)}`;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${ROOMS_HTTP_BASE.replace(/^\/+/, "")}`;
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}`;
}
