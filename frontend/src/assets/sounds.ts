export type SoundName =
  | "move"
  | "capture"
  | "check"
  | "promote"
  | "game-start"
  | "game-end"
  | "illegal";

interface SoundConfig {
  url: string;
  gain: number;
}

const SOUND_FILES: Record<SoundName, SoundConfig> = {
  move: { url: "/sounds/move.mp3", gain: 0.65 },
  capture: { url: "/sounds/capture.mp3", gain: 0.92 },
  check: { url: "/sounds/check.mp3", gain: 0.95 },
  promote: { url: "/sounds/promote.mp3", gain: 0.85 },
  "game-start": { url: "/sounds/game-start.mp3", gain: 0.72 },
  "game-end": { url: "/sounds/game-end.mp3", gain: 0.80 },
  illegal: { url: "/sounds/illegal.mp3", gain: 0.55 },
};

const ALL_SOUNDS = Object.keys(SOUND_FILES) as SoundName[];
const AUDIO_POOL_SIZE = 6;
const MUTE_STORAGE_KEY = "trillium_muted";

class ChessSounds {
  private ctx: AudioContext | null = null;
  private masterNode: DynamicsCompressorNode | null = null;
  private unlocked: boolean = false;
  private listenersAttached: boolean = false;

  private rawBytes = new Map<SoundName, ArrayBuffer>();
  private fetchPromises = new Map<SoundName, Promise<ArrayBuffer | null>>();
  private buffers = new Map<SoundName, AudioBuffer>();
  private decodePromises = new Map<SoundName, Promise<void>>();

  private htmlPools = new Map<SoundName, HTMLAudioElement[]>();
  private htmlPoolIdx = new Map<SoundName, number>();

  public muted: boolean = false;

  constructor() {
    if (typeof window !== "undefined") {
      try {
        this.muted = localStorage.getItem(MUTE_STORAGE_KEY) === "1";
      } catch {
        this.muted = false;
      }
      this.attachUnlockListeners();
      this.preloadBytes();
    }
  }

  public setMuted(val: boolean): void {
    this.muted = val;
    try {
      localStorage.setItem(MUTE_STORAGE_KEY, val ? "1" : "0");
    } catch {
      // ignore storage errors
    }
  }

  public preloadBytes(): void {
    if (typeof window === "undefined" || typeof fetch === "undefined") return;
    for (const name of ALL_SOUNDS) {
      void this.fetchSoundBytes(name);
    }
  }

  private attachUnlockListeners(): void {
    if (this.listenersAttached || typeof window === "undefined") return;
    this.listenersAttached = true;

    const onFirstGesture = () => {
      this.unlocked = true;
      window.removeEventListener("pointerdown", onFirstGesture, true);
      window.removeEventListener("keydown", onFirstGesture, true);
      this.ensureContext();
    };

    window.addEventListener("pointerdown", onFirstGesture, { capture: true, passive: true });
    window.addEventListener("keydown", onFirstGesture, { capture: true, passive: true });
  }

  private fetchSoundBytes(name: SoundName): Promise<ArrayBuffer | null> {
    const existing = this.rawBytes.get(name);
    if (existing) return Promise.resolve(existing);

    const inflight = this.fetchPromises.get(name);
    if (inflight) return inflight;

    const promise = fetch(SOUND_FILES[name].url)
      .then((resp) => {
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        return resp.arrayBuffer();
      })
      .then((buf) => {
        this.rawBytes.set(name, buf);
        if (this.ctx) {
          void this.decodeSound(name, buf);
        }
        return buf;
      })
      .catch(() => null);

    this.fetchPromises.set(name, promise);
    return promise;
  }

  private ensureContext(): AudioContext | null {
    if (typeof window === "undefined") return null;
    if (!this.ctx) {
      const AC =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AC) return null;
      const ctx = new AC();
      const compressor = ctx.createDynamicsCompressor();
      compressor.threshold.setValueAtTime(-8, ctx.currentTime);
      compressor.knee.setValueAtTime(12, ctx.currentTime);
      compressor.ratio.setValueAtTime(4, ctx.currentTime);
      compressor.attack.setValueAtTime(0.003, ctx.currentTime);
      compressor.release.setValueAtTime(0.1, ctx.currentTime);
      compressor.connect(ctx.destination);
      this.ctx = ctx;
      this.masterNode = compressor;
    }

    if (this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }

    this.decodeAllAvailable();
    return this.ctx;
  }

  private decodeAllAvailable(): void {
    if (!this.ctx) return;
    for (const name of ALL_SOUNDS) {
      if (this.buffers.has(name)) continue;
      const raw = this.rawBytes.get(name);
      if (raw) {
        void this.decodeSound(name, raw);
      } else {
        void this.fetchSoundBytes(name);
      }
    }
  }

  private decodeSound(name: SoundName, raw: ArrayBuffer): Promise<void> {
    if (this.buffers.has(name)) return Promise.resolve();
    const existing = this.decodePromises.get(name);
    if (existing) return existing;

    const ctx = this.ctx;
    if (!ctx) return Promise.resolve();

    const promise = ctx
      .decodeAudioData(raw.slice(0))
      .then((decoded) => {
        this.buffers.set(name, decoded);
      })
      .catch(() => {
        // leave uncached so fallback HTMLAudioElement can still handle playback
      });

    this.decodePromises.set(name, promise);
    return promise;
  }

  private playHtmlFallback(name: SoundName, volume: number, delaySec: number): void {
    if (typeof window === "undefined" || typeof Audio === "undefined") return;

    const trigger = () => {
      if (this.muted) return;
      let pool = this.htmlPools.get(name);
      if (!pool) {
        pool = Array.from({ length: AUDIO_POOL_SIZE }, () => {
          const el = new Audio(SOUND_FILES[name].url);
          el.preload = "auto";
          return el;
        });
        this.htmlPools.set(name, pool);
        this.htmlPoolIdx.set(name, 0);
      }
      const idx = this.htmlPoolIdx.get(name) ?? 0;
      const el = pool[idx];
      this.htmlPoolIdx.set(name, (idx + 1) % pool.length);

      try {
        el.currentTime = 0;
      } catch {
        // ignore seek errors before metadata load
      }
      el.volume = Math.min(1, Math.max(0, volume));
      el.play().catch(() => {});
    };

    if (delaySec > 0) {
      window.setTimeout(trigger, Math.round(delaySec * 1000));
    } else {
      trigger();
    }
  }

  public play(name: SoundName, opts?: { delaySec?: number; gainScale?: number }): void {
    if (this.muted || typeof window === "undefined") return;

    const cfg = SOUND_FILES[name];
    const delaySec = Math.max(0, opts?.delaySec ?? 0);
    const gainValue = Math.min(1.5, Math.max(0, cfg.gain * (opts?.gainScale ?? 1)));

    const userActivated =
      this.unlocked ||
      Boolean((navigator as Navigator & { userActivation?: { hasBeenActive?: boolean } }).userActivation?.hasBeenActive);

    if (userActivated && !this.ctx) {
      this.unlocked = true;
      this.ensureContext();
    }

    const ctx = this.ctx;
    const buffer = this.buffers.get(name);
    if (ctx && this.masterNode && buffer) {
      if (ctx.state === "suspended") {
        ctx.resume().catch(() => {});
      }
      const src = ctx.createBufferSource();
      src.buffer = buffer;
      const gainNode = ctx.createGain();
      const startTime = ctx.currentTime + delaySec;
      gainNode.gain.setValueAtTime(gainValue, startTime);
      src.connect(gainNode);
      gainNode.connect(this.masterNode);
      src.start(startTime);
      return;
    }

    this.playHtmlFallback(name, Math.min(1, gainValue), delaySec);
  }

  public playCastle(): void {
    this.play("move", { delaySec: 0, gainScale: 0.95 });
    this.play("move", { delaySec: 0.09, gainScale: 1.05 });
  }

  public playGameStart(): void {
    this.play("game-start");
  }

  public playGameEnd(): void {
    this.play("game-end");
  }

  public playIllegal(): void {
    this.play("illegal");
  }

  public playMove(flags?: {
    capture?: boolean;
    check?: boolean;
    promote?: boolean;
    castle?: boolean;
    gameOver?: boolean;
  }): void {
    if (flags?.gameOver) {
      this.playGameEnd();
      return;
    }
    if (flags?.check) {
      this.play("check");
      return;
    }
    if (flags?.capture) {
      this.play("capture");
      return;
    }
    if (flags?.promote) {
      this.play("promote");
      return;
    }
    if (flags?.castle) {
      this.playCastle();
      return;
    }
    this.play("move");
  }

  public playMoveFromSan(san: string, opts?: { isGameOver?: boolean; inCheck?: boolean }): void {
    const gameOver = Boolean(opts?.isGameOver) || san.includes("#");
    const check = Boolean(opts?.inCheck) || san.includes("+");
    const capture = san.includes("x");
    const promote = san.includes("=");
    const castle = san.startsWith("O-O");
    this.playMove({ gameOver, check, capture, promote, castle });
  }
}

export const soundFX = new ChessSounds();
