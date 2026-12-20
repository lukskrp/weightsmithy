import React from "react";
import { interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { Headline } from "../components/bits";
import { COLORS } from "../theme";

/** Scene 5: exact for LoRA-born; loudly refused for heavy full retrains. */
export const HonestScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  const stampAt = Math.floor(durationInFrames * 0.5);
  const stamp = spring({
    frame: frame - stampAt,
    fps,
    config: { damping: 12, stiffness: 200, mass: 0.6 },
  });
  const leftPop = spring({ frame: frame - 8, fps, config: { damping: 100, stiffness: 120 } });

  return (
    <div style={{ flex: 1, display: "flex", flexDirection: "column" }}>
      <Headline text="Honest about limits." size={68} align="left" />
      <div style={{ flex: 1, display: "flex", gap: 36, alignItems: "stretch", marginTop: 40 }}>
        <div
          style={{
            flex: 1,
            background: COLORS.panel,
            border: `2px solid ${COLORS.ok}`,
            borderRadius: 24,
            padding: "40px 44px",
            opacity: leftPop,
            transform: `scale(${0.92 + leftPop * 0.08})`,
          }}
        >
          <div
            style={{
              width: 110,
              height: 110,
              borderRadius: 55,
              border: `6px solid ${COLORS.ok}`,
              color: COLORS.ok,
              fontSize: 64,
              fontWeight: 900,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              marginBottom: 26,
            }}
          >
            ✓
          </div>
          <div style={{ fontSize: 44, fontWeight: 800, marginBottom: 12 }}>LoRA-born fine-tunes</div>
          <div style={{ fontSize: 34, color: COLORS.muted, lineHeight: 1.4 }}>
            extract <span style={{ color: COLORS.text, fontWeight: 700 }}>exactly</span>
          </div>
          <div style={{ fontFamily: "ui-monospace, Consolas, monospace", fontSize: 24, color: COLORS.ok, marginTop: 22 }}>
            worst error 3.6e-6 · identical generation
          </div>
        </div>

        <div
          style={{
            flex: 1,
            background: COLORS.panel,
            border: `2px solid ${COLORS.border}`,
            borderRadius: 24,
            padding: "40px 44px",
            position: "relative",
            overflow: "hidden",
          }}
        >
          <div style={{ fontSize: 44, fontWeight: 800, marginBottom: 12 }}>Heavy full retrains</div>
          <div style={{ fontSize: 34, color: COLORS.muted, lineHeight: 1.4 }}>
            don’t fit small → refused. Loudly.
          </div>
          <div style={{ fontSize: 30, color: COLORS.muted, marginTop: 22 }}>
            never silently faked
          </div>
          {frame >= stampAt && (
            <div
              style={{
                position: "absolute",
                right: 44,
                bottom: 48,
                border: `6px solid ${COLORS.bad}`,
                color: COLORS.bad,
                borderRadius: 14,
                padding: "10px 26px",
                fontSize: 54,
                fontWeight: 900,
                letterSpacing: 4,
                transform: `rotate(-12deg) scale(${2.4 - stamp * 1.4})`,
                opacity: Math.min(1, stamp * 1.6),
                background: "rgba(224,93,93,0.08)",
              }}
            >
              REFUSED
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

/** Scene 6: sha binding + fidelity gauges (measured SmolLM2 numbers). */
export const VerifyScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const agreement = interpolate(frame, [24, 90], [0, 0.81], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const drift = interpolate(frame, [70, 130], [0, -0.3], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const lockPop = spring({ frame: frame - 6, fps, config: { damping: 100, stiffness: 120 } });

  const gauge = (label: string, valueText: string, pct: number, color: string) => (
    <div style={{ marginBottom: 34 }}>
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 30, fontWeight: 700, marginBottom: 10 }}>
        <span>{label}</span>
        <span style={{ color, fontFamily: "ui-monospace, Consolas, monospace" }}>{valueText}</span>
      </div>
      <div style={{ height: 26, borderRadius: 999, background: COLORS.panel2, border: `1px solid ${COLORS.border}`, overflow: "hidden" }}>
        <div style={{ height: "100%", width: `${Math.max(0, Math.min(100, pct))}%`, background: color, borderRadius: 999 }} />
      </div>
    </div>
  );

  return (
    <div style={{ flex: 1, display: "flex", flexDirection: "column" }}>
      <Headline text="Verified before it runs." size={66} align="left" />
      <div style={{ flex: 1, display: "flex", gap: 36, marginTop: 36 }}>
        <div
          style={{
            flex: 1,
            background: COLORS.panel,
            border: `1px solid ${COLORS.border}`,
            borderRadius: 24,
            padding: "36px 40px",
            opacity: lockPop,
            transform: `scale(${0.94 + lockPop * 0.06})`,
          }}
        >
          <svg width={150} height={120} viewBox="0 0 150 120" style={{ marginBottom: 18 }}>
            <path d="M35 58 V38 a40 40 0 0 1 80 0 V58" fill="none" stroke={COLORS.accent} strokeWidth={12} />
            <rect x={15} y={55} width={120} height={52} rx={12} fill={COLORS.panel2} stroke={COLORS.accent} strokeWidth={6} />
            <circle cx={75} cy={76} r={9} fill={COLORS.accent} />
            <rect x={70} y={80} width={10} height={16} rx={5} fill={COLORS.accent} />
          </svg>
          <div style={{ fontFamily: "ui-monospace, Consolas, monospace", fontSize: 27, marginBottom: 10 }}>
            sha256:8fa2…1ba2
          </div>
          <div style={{ fontSize: 32, fontWeight: 700 }}>Binds to the exact base</div>
          <div style={{ color: COLORS.muted, fontSize: 26, marginTop: 8, lineHeight: 1.4 }}>
            Wrong base revision? Verification fails closed.
          </div>
        </div>

        <div
          style={{
            flex: 1.25,
            background: COLORS.panel,
            border: `1px solid ${COLORS.border}`,
            borderRadius: 24,
            padding: "36px 40px",
          }}
        >
          {gauge("Greedy agreement vs base", agreement.toFixed(2), agreement * 100, COLORS.ok)}
          {gauge("Perplexity drift", `${drift >= 0 ? "+" : ""}${drift.toFixed(1)}%`, 30 + Math.abs(drift) * 40, COLORS.accent)}
          <div
            style={{
              display: "inline-block",
              border: `1px solid ${COLORS.border}`,
              borderRadius: 999,
              padding: "10px 22px",
              fontSize: 25,
              color: COLORS.muted,
            }}
          >
            evidence stored inside the recipe file
          </div>
          <div style={{ color: COLORS.muted, fontSize: 21, marginTop: 18 }}>
            measured on SmolLM2-135M (candle backend)
          </div>
        </div>
      </div>
    </div>
  );
};
