import React, { useMemo, useRef } from "react";
import { CLASSIFICATION_META } from "../assets/badges";
import type { ReviewMoveRecord } from "../types/chess";

interface EvalGraphProps {
  winCurve: number[];
  moves: ReviewMoveRecord[];
  activePly: number;
  onSelectPly: (ply: number) => void;
}

export const EvalGraph: React.FC<EvalGraphProps> = ({
  winCurve,
  moves,
  activePly,
  onSelectPly,
}) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const w = 360;
  const h = 76;

  const { linePoints, areaPath } = useMemo(() => {
    const n = Math.max(2, winCurve.length);
    const pts = winCurve.map((val, idx) => {
      const x = (idx / (n - 1)) * w;
      const y = ((100 - Math.min(100, Math.max(0, val))) / 100) * h;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const lastX = w.toFixed(1);
    const area = `M 0,${(h / 2).toFixed(1)} L ${pts.join(" L ")} L ${lastX},${(h / 2).toFixed(1)} Z`;
    return { linePoints: pts.join(" "), areaPath: area };
  }, [winCurve]);

  const handlePointer = (e: React.PointerEvent<SVGSVGElement>) => {
    const el = svgRef.current;
    if (!el || winCurve.length === 0) return;
    const rect = el.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const ply = Math.round(frac * (winCurve.length - 1));
    onSelectPly(ply);
  };

  const activeX = winCurve.length > 1 ? (activePly / (winCurve.length - 1)) * w : 0;

  return (
    <div className="eval-graph-box">
      <svg
        ref={svgRef}
        viewBox={`0 0 ${w} ${h}`}
        width="100%"
        height="100%"
        preserveAspectRatio="none"
        onPointerDown={handlePointer}
        aria-label="Win probability graph across game plies"
      >
        <rect x="0" y="0" width={w} height={h} fill="#1b1a18" />
        <line x1="0" y1={h / 2} x2={w} y2={h / 2} stroke="rgba(255,255,255,0.14)" strokeWidth="1" />
        <path d={areaPath} fill="#d8d6d0" fillOpacity="0.88" />
        {linePoints && (
          <polyline
            fill="none"
            stroke="#9b9892"
            strokeWidth="1.5"
            points={linePoints}
          />
        )}
        {moves.map((mv) => {
          if (!["brilliant", "great", "miss", "blunder", "mistake"].includes(mv.classification)) {
            return null;
          }
          const cx = winCurve.length > 1 ? (mv.ply / (winCurve.length - 1)) * w : 0;
          const cy = ((100 - mv.white_win_after_pct) / 100) * h;
          const color = CLASSIFICATION_META[mv.classification]?.color ?? "#ebe9e6";
          return (
            <circle
              key={mv.ply}
              cx={cx}
              cy={cy}
              r={mv.classification === "blunder" || mv.classification === "brilliant" ? 3.2 : 2.5}
              fill={color}
            />
          );
        })}
        <line
          x1={activeX}
          y1="0"
          x2={activeX}
          y2={h}
          stroke="#81b64c"
          strokeWidth="2"
        />
      </svg>
    </div>
  );
};
