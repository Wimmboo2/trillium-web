class ChessSounds {
  private ctx: AudioContext | null = null;
  public muted: boolean = false;

  constructor() {
    try {
      this.muted = localStorage.getItem("trillium_muted") === "1";
    } catch {
      this.muted = false;
    }
  }

  public setMuted(val: boolean): void {
    this.muted = val;
    try {
      localStorage.setItem("trillium_muted", val ? "1" : "0");
    } catch {
      // ignore storage errors
    }
  }

  private getContext(): AudioContext | null {
    if (this.muted || typeof window === "undefined") return null;
    if (!this.ctx) {
      const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (AC) this.ctx = new AC();
    }
    if (this.ctx && this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  private tone(freq: number, durMs: number, gainVal: number, type: OscillatorType = "triangle"): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);
    osc.frequency.exponentialRampToValueAtTime(Math.max(40, freq * 0.55), now + durMs / 1000);
    gain.gain.setValueAtTime(gainVal, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + durMs / 1000);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + durMs / 1000);
  }

  public playMove(flags?: { capture?: boolean; check?: boolean; castle?: boolean; gameOver?: boolean }): void {
    if (flags?.gameOver) {
      this.tone(440, 120, 0.12, "sine");
      setTimeout(() => this.tone(330, 180, 0.12, "sine"), 110);
      return;
    }
    if (flags?.check) {
      this.tone(560, 95, 0.14, "triangle");
      return;
    }
    if (flags?.capture) {
      this.tone(240, 85, 0.18, "square");
      return;
    }
    if (flags?.castle) {
      this.tone(220, 65, 0.14, "triangle");
      setTimeout(() => this.tone(260, 65, 0.12, "triangle"), 65);
      return;
    }
    this.tone(210, 60, 0.14, "triangle");
  }
}

export const soundFX = new ChessSounds();
