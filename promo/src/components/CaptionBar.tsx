import React from "react";
import { interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { COLORS } from "../theme";

/** Burned-in narration caption pill (bottom-center), springs in per sentence. */
export const CaptionBar: React.FC<{ text: string }> = ({ text }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const enter = spring({ frame, fps, config: { damping: 200 } });
  const opacity = interpolate(frame, [0, 8], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  return (
    <div
      style={{
        position: "absolute",
        left: 0,
        right: 0,
        bottom: 40,
        display: "flex",
        justifyContent: "center",
        opacity,
        transform: `translateY(${(1 - enter) * 16}px)`,
        pointerEvents: "none",
      }}
    >
      <div
        style={{
          background: "rgba(10,12,16,0.85)",
          border: `1px solid ${COLORS.border}`,
          borderRadius: 999,
          padding: "14px 32px",
          fontSize: 34,
          fontWeight: 600,
          lineHeight: 1.3,
          maxWidth: 1560,
          textAlign: "center",
          color: COLORS.text,
        }}
      >
        {text}
      </div>
    </div>
  );
};
