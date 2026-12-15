import React from "react";
import { ArrowRight, Eye } from "lucide-react";
import { CLASSIFICATION_META, ClassificationBadge } from "../assets/badges";
import type { MoveClassification, MultiPVLine } from "../types/chess";

interface CoachBubbleProps {
  classification?: MoveClassification;
  headline: string;
  explanation: string;
  bestSan?: string;
  multipv?: MultiPVLine[];
  showBestLine?: boolean;
  onToggleBestLine?: () => void;
}

export const CoachBubble: React.FC<CoachBubbleProps> = ({
  classification = "best",
  headline,
  explanation,
  bestSan,
  multipv = [],
  showBestLine = false,
  onToggleBestLine,
}) => {
  const meta = CLASSIFICATION_META[classification] ?? CLASSIFICATION_META.good;

  return (
    <div className="coach-bubble">
      <div className="coach-head">
        <div className="coach-verdict">
          <ClassificationBadge classification={classification} size={22} />
          <span>{headline}</span>
          <span
            style={{
              fontSize: 11.5,
              fontWeight: 600,
              color: meta.color,
            }}
          >
            {meta.label}
          </span>
        </div>

        {onToggleBestLine && bestSan && (
          <button
            type="button"
            className="btn-secondary"
            style={{ height: 28, padding: "0 9px", fontSize: 12 }}
            onClick={onToggleBestLine}
          >
            <Eye size={13} strokeWidth={1.75} />
            {showBestLine ? "Hide Line" : `Show ${bestSan}`}
          </button>
        )}
      </div>

      <p className="coach-text">{explanation}</p>

      {multipv.length > 0 && (
        <table className="multipv-table" aria-label="Engine top variations">
          <tbody>
            {multipv.slice(0, 3).map((line) => (
              <tr key={line.rank}>
                <td className="tabular-nums" style={{ width: 22, color: "var(--text-muted)" }}>
                  #{line.rank}
                </td>
                <td
                  className="tabular-nums"
                  style={{
                    width: 56,
                    fontWeight: 600,
                    color: line.cp >= 0 ? "var(--text-primary)" : "var(--text-secondary)",
                  }}
                >
                  {line.cp >= 0 ? "+" : ""}
                  {(line.cp / 100).toFixed(2)}
                </td>
                <td style={{ color: "var(--text-primary)", wordBreak: "break-word" }}>
                  <span style={{ fontWeight: 600 }}>{line.move_san}</span>{" "}
                  <span style={{ color: "var(--text-secondary)" }}>
                    {line.pv_san.slice(1, 5).join(" ")}
                  </span>
                </td>
                <td
                  className="tabular-nums"
                  style={{ width: 46, textAlign: "right", color: "var(--text-muted)" }}
                >
                  <ArrowRight size={11} style={{ verticalAlign: "middle", marginRight: 2 }} />
                  {line.win_pct.toFixed(0)}%
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
};
