import React from "react";
import type { MoveClassification } from "../types/chess";

export interface ClassificationMeta {
  key: MoveClassification;
  label: string;
  color: string;
  shortGlyph: string;
}

export const CLASSIFICATION_META: Record<MoveClassification, ClassificationMeta> = {
  brilliant: { key: "brilliant", label: "Brilliant", color: "#1baca6", shortGlyph: "!!" },
  great: { key: "great", label: "Great Move", color: "#5c8bb0", shortGlyph: "!" },
  best: { key: "best", label: "Best Move", color: "#96bc4b", shortGlyph: "*" },
  excellent: { key: "excellent", label: "Excellent", color: "#81b64c", shortGlyph: "+" },
  good: { key: "good", label: "Good", color: "#96af8b", shortGlyph: "OK" },
  book: { key: "book", label: "Book", color: "#a88865", shortGlyph: "B" },
  inaccuracy: { key: "inaccuracy", label: "Inaccuracy", color: "#f7c631", shortGlyph: "?!" },
  mistake: { key: "mistake", label: "Mistake", color: "#e6912c", shortGlyph: "?" },
  miss: { key: "miss", label: "Miss", color: "#ff7769", shortGlyph: "X" },
  blunder: { key: "blunder", label: "Blunder", color: "#ca3431", shortGlyph: "??" },
};

interface BadgeProps {
  classification: MoveClassification;
  size?: number;
}

/** Crisp 24x24 vector Chess.com-style move classification badge. */
export const ClassificationBadge: React.FC<BadgeProps> = ({ classification, size = 18 }) => {
  const meta = CLASSIFICATION_META[classification] ?? CLASSIFICATION_META.good;

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      aria-label={meta.label}
      style={{ display: "inline-block", flexShrink: 0 }}
    >
      <circle cx="12" cy="12" r="11" fill={meta.color} stroke="rgba(0,0,0,0.28)" strokeWidth="1" />

      {classification === "brilliant" && (
        <g fill="#ffffff">
          <rect x="8.1" y="5.7" width="2.5" height="8.4" rx="1.1" />
          <circle cx="9.35" cy="16.9" r="1.4" />
          <rect x="13.4" y="5.7" width="2.5" height="8.4" rx="1.1" />
          <circle cx="14.65" cy="16.9" r="1.4" />
        </g>
      )}

      {classification === "great" && (
        <g fill="#ffffff">
          <rect x="10.7" y="5.4" width="2.6" height="8.8" rx="1.2" />
          <circle cx="12" cy="17.1" r="1.45" />
        </g>
      )}

      {classification === "best" && (
        <polygon
          fill="#ffffff"
          points="12,4.8 14.1,9.3 19.0,9.9 15.4,13.3 16.3,18.2 12,15.8 7.7,18.2 8.6,13.3 5.0,9.9 9.9,9.3"
        />
      )}

      {classification === "excellent" && (
        <path
          fill="#ffffff"
          d="M7.2 11.4h2.2v6.1H7.2v-6.1zm3.4-.3l2.6-4.7c.3-.5.9-.7 1.4-.4.4.3.6.8.5 1.3l-.6 2.9h3c.8 0 1.4.7 1.3 1.5l-.7 4.4c-.1.8-.8 1.4-1.6 1.4H10.6v-6.4z"
        />
      )}

      {classification === "good" && (
        <path
          fill="none"
          stroke="#ffffff"
          strokeWidth="2.7"
          strokeLinecap="round"
          strokeLinejoin="round"
          d="M6.8 12.3l3.3 3.4 7.1-7.2"
        />
      )}

      {classification === "book" && (
        <g fill="#ffffff">
          <path d="M5.8 7.6c2.2 0 4.3.6 5.6 1.6v8.1c-1.4-.9-3.4-1.4-5.6-1.4V7.6z" />
          <path d="M18.2 7.6c-2.2 0-4.3.6-5.6 1.6v8.1c1.4-.9 3.4-1.4 5.6-1.4V7.6z" />
        </g>
      )}

      {classification === "inaccuracy" && (
        <g fill="#ffffff">
          <path d="M7.2 9.4c0-1.9 1.4-3.2 3.3-3.2 1.8 0 3.1 1.1 3.1 2.7 0 1.1-.6 1.9-1.5 2.5-.6.4-.9.8-.9 1.5v.5H9.2v-.7c0-1.1.4-1.8 1.3-2.4.7-.5 1-.9 1-1.4 0-.6-.4-1-1.1-1-.7 0-1.2.4-1.2 1.1H7.2zm1.9 6.2h2.2v2.1H9.1v-2.1z" />
          <rect x="14.9" y="6.3" width="2.2" height="7.7" rx="1" />
          <circle cx="16.0" cy="16.6" r="1.25" />
        </g>
      )}

      {classification === "mistake" && (
        <g fill="#ffffff">
          <path d="M8.6 9.5c0-2 1.6-3.4 3.7-3.4 2 0 3.4 1.2 3.4 2.9 0 1.2-.6 2-1.6 2.7-.7.5-1 .9-1 1.7v.5h-2.2v-.7c0-1.2.4-1.9 1.4-2.6.7-.5 1.1-.9 1.1-1.5 0-.7-.5-1.1-1.2-1.1-.8 0-1.3.5-1.3 1.2H8.6zm2.1 6.3h2.4v2.3h-2.4v-2.3z" />
        </g>
      )}

      {classification === "miss" && (
        <path
          fill="none"
          stroke="#ffffff"
          strokeWidth="2.8"
          strokeLinecap="round"
          d="M8.1 8.1l7.8 7.8m0-7.8l-7.8 7.8"
        />
      )}

      {classification === "blunder" && (
        <g fill="#ffffff">
          <path d="M5.7 9.4c0-1.7 1.3-2.9 3-2.9 1.6 0 2.8 1 2.8 2.4 0 1-.5 1.7-1.3 2.3-.5.4-.8.7-.8 1.4v.4H7.6v-.6c0-1 .4-1.6 1.2-2.2.5-.4.8-.7.8-1.2 0-.5-.4-.9-.9-.9-.6 0-1 .4-1 1H5.7zm1.8 5.9h2v2h-2v-2z" />
          <path d="M12.5 9.4c0-1.7 1.3-2.9 3-2.9 1.6 0 2.8 1 2.8 2.4 0 1-.5 1.7-1.3 2.3-.5.4-.8.7-.8 1.4v.4h-1.8v-.6c0-1 .4-1.6 1.2-2.2.5-.4.8-.7.8-1.2 0-.5-.4-.9-.9-.9-.6 0-1 .4-1 1h-2zm1.8 5.9h2v2h-2v-2z" />
        </g>
      )}
    </svg>
  );
};
