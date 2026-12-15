import React from "react";

export const ELO_STOPS = [250, 1000, 1600, 2000, 2400, 3200] as const;

export function eloStopLabel(elo: number): string {
  if (elo <= 450) return "Beginner";
  if (elo <= 1150) return "Casual";
  if (elo <= 1750) return "Club";
  if (elo <= 2150) return "Expert";
  if (elo <= 2700) return "Master";
  return "Trillium Max";
}

interface EloSliderProps {
  value: number;
  onChange: (elo: number) => void;
  disabled?: boolean;
}

export const EloSlider: React.FC<EloSliderProps> = ({ value, onChange, disabled = false }) => {
  const curIdx = Math.max(
    0,
    ELO_STOPS.findIndex((s) => s === value)
  );
  const resolvedIdx = curIdx >= 0 ? curIdx : 2;
  const pct = (resolvedIdx / (ELO_STOPS.length - 1)) * 100;

  return (
    <div className="elo-slider-block">
      <div className="elo-slider-header">
        <span className="elo-slider-title">Engine</span>
        <span className="elo-slider-meta tabular-nums">
          {ELO_STOPS[resolvedIdx]} &middot; {eloStopLabel(ELO_STOPS[resolvedIdx])}
        </span>
      </div>

      <div className="elo-range-wrap">
        <div className="elo-track">
          <div className="elo-track-fill" style={{ width: `${pct}%` }} />
          {ELO_STOPS.map((stop, i) => (
            <span
              key={stop}
              className="elo-tick"
              style={{ left: `${(i / (ELO_STOPS.length - 1)) * 100}%` }}
            />
          ))}
        </div>
        <input
          type="range"
          min={0}
          max={ELO_STOPS.length - 1}
          step={1}
          value={resolvedIdx}
          disabled={disabled}
          aria-label="Trillium Engine Strength Elo"
          className="elo-range-input"
          onChange={(e) => onChange(ELO_STOPS[Number(e.target.value)])}
        />
      </div>

      <div className="elo-stops-row tabular-nums">
        {ELO_STOPS.map((stop) => (
          <button
            key={stop}
            type="button"
            disabled={disabled}
            className={`elo-stop-btn${stop === ELO_STOPS[resolvedIdx] ? " is-active" : ""}`}
            onClick={() => onChange(stop)}
          >
            {stop}
          </button>
        ))}
      </div>
    </div>
  );
};
