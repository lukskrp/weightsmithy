import React from "react";
import { Img, spring, staticFile, useCurrentFrame, useVideoConfig } from "remotion";
import { Headline } from "../components/bits";
import { COLORS } from "../theme";

const cardStyle: React.CSSProperties = {
  flex: 1,
  background: COLORS.panel,
  border: `1px solid ${COLORS.border}`,
  borderRadius: 24,
  padding: "32px 34px",
};

const titleStyle: React.CSSProperties = { fontSize: 38, fontWeight: 800, marginBottom: 8 };
const subStyle: React.CSSProperties = { color: COLORS.muted, fontSize: 26, lineHeight: 1.4 };

/** Scene 7: apply surfaces — candle / GPU llama / MoE experts + agent & OS strip. */
export const ApplyScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  const pop = (delay: number) =>
    spring({ frame: frame - delay, fps, config: { damping: 100, stiffness: 120 } });
  const third = Math.floor(durationInFrames * 0.33);
  const pulse = 1 + Math.sin(frame / 9) * 0.06;

  return (
    <div style={{ flex: 1, display: "flex", flexDirection: "column" }}>
      <Headline text="Apply it anywhere." size={66} align="left" />
      <div style={{ display: "flex", gap: 30, marginTop: 36 }}>
        <div style={{ ...cardStyle, opacity: pop(10), transform: `translateY(${(1 - pop(10)) * 36}px)` }}>
          <div style={titleStyle}>In memory</div>
          <div style={{ ...subStyle, marginBottom: 18 }}>candle · CPU · steers live</div>
          <svg width={200} height={110} viewBox="0 0 200 110">
            <rect x={30} y={20} width={140} height={70} rx={12} fill={COLORS.panel2} stroke={COLORS.accent} strokeWidth={5} />
            {[50, 85, 120, 155].map((x) => (
              <line key={x} x1={x} y1={90} x2={x} y2={104} stroke={COLORS.accent} strokeWidth={6} />
            ))}
            <text x={100} y={66} textAnchor="middle" fill={COLORS.text} fontSize={26} fontWeight={700}>RAM</text>
          </svg>
        </div>

        <div style={{ ...cardStyle, opacity: pop(third), transform: `translateY(${(1 - pop(third)) * 36}px)` }}>
          <div style={titleStyle}>Quantized on GPU</div>
          <div style={{ ...subStyle, marginBottom: 18 }}>llama.cpp · GGUF · Q4_K_M</div>
          <svg width={220} height={110} viewBox="0 0 220 110">
            <rect x={10} y={18} width={200} height={74} rx={12} fill={COLORS.panel2} stroke={COLORS.ok} strokeWidth={5} />
            <circle cx={70} cy={55} r={24} fill="none" stroke={COLORS.ok} strokeWidth={6} />
            <circle cx={70} cy={55} r={7} fill={COLORS.ok} />
            <text x={125} y={66} fill={COLORS.text} fontSize={26} fontWeight={700}>Q4</text>
          </svg>
        </div>

        <div style={{ ...cardStyle, opacity: pop(2 * third), transform: `translateY(${(1 - pop(2 * third)) * 36}px)` }}>
          <div style={titleStyle}>Expert by expert</div>
          <div style={{ ...subStyle, marginBottom: 18 }}>MoE · per-expert recipes</div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 44px)", gap: 10 }}>
            {Array.from({ length: 8 }, (_, i) => (
              <div
                key={i}
                style={{
                  width: 44,
                  height: 44,
                  borderRadius: 10,
                  background: i === 5 ? COLORS.accent : COLORS.panel2,
                  border: `1px solid ${COLORS.border}`,
                  transform: i === 5 ? `scale(${pulse})` : undefined,
                }}
              />
            ))}
          </div>
        </div>
      </div>

      <div
        style={{
          marginTop: 34,
          background: COLORS.panel,
          border: `1px solid ${COLORS.border}`,
          borderRadius: 20,
          padding: "22px 30px",
          display: "flex",
          alignItems: "center",
          gap: 26,
          opacity: pop(2 * third + 14),
        }}
      >
        <span style={{ fontFamily: "ui-monospace, Consolas, monospace", fontSize: 28, color: COLORS.accent, fontWeight: 700 }}>
          $ weightsmithy-mcp
        </span>
        <span style={{ fontSize: 28 }}>teach your agent — or just use the wizard</span>
        <span style={{ flex: 1 }} />
        {["Windows", "Linux", "macOS"].map((os) => (
          <span
            key={os}
            style={{ border: `1px solid ${COLORS.border}`, borderRadius: 999, padding: "6px 18px", fontSize: 24, color: COLORS.muted }}
          >
            {os}
          </span>
        ))}
      </div>
    </div>
  );
};

/** Scene 8: end card — logo, taglines, URL, alpha badge. */
export const CtaScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const logo = spring({ frame, fps, config: { damping: 90, stiffness: 110 } });
  const fade = (at: number) =>
    spring({ frame: frame - at, fps, config: { damping: 200 } });

  return (
    <div
      style={{
        flex: 1,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        gap: 30,
      }}
    >
      <div style={{ transform: `scale(${0.6 + logo * 0.4})`, opacity: logo }}>
        <Img
          src={staticFile("icon.png")}
          style={{ width: 230, height: 230, borderRadius: 48 }}
        />
      </div>
      <div
        style={{
          fontSize: 92,
          fontWeight: 900,
          textAlign: "center",
          lineHeight: 1.1,
          opacity: fade(14),
          transform: `translateY(${(1 - fade(14)) * 30}px)`,
        }}
      >
        One base file. Infinite recipes.
      </div>
      <div
        style={{
          fontSize: 42,
          color: COLORS.muted,
          fontWeight: 600,
          opacity: fade(34),
          transform: `translateY(${(1 - fade(34)) * 24}px)`,
        }}
      >
        WeightSmithy — Train elsewhere. Patch here.
      </div>
      <div
        style={{
          fontFamily: "ui-monospace, Consolas, monospace",
          fontSize: 36,
          color: COLORS.accent,
          opacity: fade(52),
        }}
      >
        github.com/lukskrp/weightsmithy
      </div>
      <div
        style={{
          border: `2px solid ${COLORS.accent}`,
          color: COLORS.accent,
          borderRadius: 999,
          padding: "8px 24px",
          fontSize: 26,
          fontWeight: 800,
          letterSpacing: 3,
          opacity: fade(66),
        }}
      >
        0.1.0-ALPHA.1
      </div>
    </div>
  );
};
