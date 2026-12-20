import React from "react";
import { spring, useCurrentFrame, useVideoConfig } from "remotion";
import { COLORS } from "../theme";

/** Word-staggered spring headline (words pop in sequence). */
export const Headline: React.FC<{
  text: string;
  size?: number;
  delay?: number;
  color?: string;
  align?: "center" | "left";
}> = ({ text, size = 72, delay = 0, color = COLORS.text, align = "center" }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const words = text.split(" ");
  return (
    <div
      style={{
        fontSize: size,
        fontWeight: 800,
        lineHeight: 1.12,
        textAlign: align,
        color,
        maxWidth: 1500,
        alignSelf: align === "center" ? "center" : "flex-start",
      }}
    >
      {words.map((w, i) => {
        const s = spring({
          frame: frame - delay - i * 4,
          fps,
          config: { damping: 100, stiffness: 140 },
        });
        return (
          <span
            key={i}
            style={{
              display: "inline-block",
              marginRight: 18,
              opacity: s,
              transform: `translateY(${(1 - s) * 26}px) scale(${0.85 + s * 0.15})`,
            }}
          >
            {w}
          </span>
        );
      })}
    </div>
  );
};

/** A model-file card: name, size chip, accent bar. */
export const FileChip: React.FC<{
  name: string;
  size: string;
  badge?: string;
  accent?: string;
  width?: number;
}> = ({ name, size, badge, accent = COLORS.accent, width = 520 }) => (
  <div
    style={{
      width,
      background: COLORS.panel,
      border: `1px solid ${COLORS.border}`,
      borderRadius: 18,
      padding: "20px 24px",
      boxShadow: "0 18px 50px rgba(0,0,0,0.45)",
    }}
  >
    <div style={{ fontSize: 30, fontWeight: 700, marginBottom: 6 }}>{name}</div>
    <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
      <span
        style={{
          background: accent,
          color: "#fff",
          borderRadius: 999,
          padding: "3px 12px",
          fontSize: 20,
          fontWeight: 700,
        }}
      >
        {size}
      </span>
      {badge && (
        <span
          style={{
            border: `1px solid ${COLORS.border}`,
            borderRadius: 999,
            padding: "3px 12px",
            fontSize: 20,
            color: COLORS.muted,
          }}
        >
          {badge}
        </span>
      )}
    </div>
  </div>
);

/** Small mono terminal line that appears (typed) at a given frame. */
export const TermLine: React.FC<{ text: string; at: number; color?: string }> = ({
  text,
  at,
  color = COLORS.text,
}) => {
  const frame = useCurrentFrame();
  if (frame < at) return null;
  return (
    <div style={{ fontFamily: "ui-monospace, Consolas, monospace", fontSize: 25, color, lineHeight: 1.5, whiteSpace: "pre-wrap" }}>
      {text}
    </div>
  );
};
