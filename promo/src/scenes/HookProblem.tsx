import React from "react";
import { interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { FileChip, Headline } from "../components/bits";
import { COLORS } from "../theme";

const VARIANTS = [
  { name: "model-abliterated.gguf", size: "14 GB" },
  { name: "model-terse.gguf", size: "14 GB" },
  { name: "model-persona.gguf", size: "14 GB" },
  { name: "model-roleplay.gguf", size: "14 GB" },
  { name: "model-uncensored-v2.gguf", size: "14 GB" },
];

/** Scene 1: a fan of near-identical model files collapses into base + recipe. */
export const HookScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  const collapseAt = Math.floor(durationInFrames * 0.52);
  const collapse = interpolate(frame, [collapseAt, collapseAt + 26], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const settled = spring({ frame: frame - collapseAt - 16, fps, config: { damping: 100, stiffness: 120 } });

  return (
    <div style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center" }}>
      <Headline text="Stop downloading the same model ten times." size={76} />
      <div style={{ position: "relative", flex: 1, width: "100%" }}>
        {VARIANTS.map((v, i) => {
          const pop = spring({ frame: frame - i * 7, fps, config: { damping: 100, stiffness: 130 } });
          const rot = (i - 2) * 5;
          const dx = (i - 2) * 120 * (1 - collapse);
          const dy = Math.abs(i - 2) * 26 * (1 - collapse) - collapse * 10;
          const scale = pop * (1 - collapse * 0.82);
          return (
            <div
              key={v.name}
              style={{
                position: "absolute",
                left: "50%",
                top: "44%",
                opacity: pop * (1 - collapse * 0.95),
                transform: `translate(-50%,-50%) translate(${dx}px,${dy}px) rotate(${rot * (1 - collapse)}deg) scale(${Math.max(scale, 0.001)})`,
              }}
            >
              <FileChip name={v.name} size={v.size} />
            </div>
          );
        })}
        {collapse > 0.55 && (
          <div
            style={{
              position: "absolute",
              left: "50%",
              top: "44%",
              transform: `translate(-50%,-50%) scale(${settled})`,
              display: "flex",
              gap: 26,
              alignItems: "center",
            }}
          >
            <FileChip name="base-model.gguf" size="14 GB" badge="the one file" width={560} />
            <div
              style={{
                background: COLORS.ok,
                color: "#08130c",
                borderRadius: 16,
                padding: "20px 24px",
                fontWeight: 800,
                fontSize: 28,
                boxShadow: "0 18px 50px rgba(0,0,0,0.45)",
              }}
            >
              recipe.ws.json
              <div style={{ fontSize: 20, fontWeight: 700, opacity: 0.75 }}>180 KB</div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

/** Scene 2: variant rows + a disk meter filling to red. */
export const ProblemScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  const rows = [
    { name: "abliterated.gguf", pct: 100 },
    { name: "terse.gguf", pct: 88 },
    { name: "persona.gguf", pct: 94 },
    { name: "roleplay.gguf", pct: 81 },
  ];
  const diskPct = interpolate(frame, [16, durationInFrames * 0.72], [4, 87], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const gb = interpolate(frame, [16, durationInFrames * 0.72], [0, 56], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  return (
    <div style={{ flex: 1, display: "flex", flexDirection: "column" }}>
      <Headline text="Same weights. Again and again." size={68} align="left" />
      <div style={{ flex: 1, display: "flex", gap: 70, alignItems: "center", marginTop: 30 }}>
        <div style={{ flex: 1.4, display: "flex", flexDirection: "column", gap: 26 }}>
          {rows.map((r, i) => {
            const s = spring({ frame: frame - i * 16, fps, config: { damping: 100, stiffness: 110 } });
            return (
              <div key={r.name} style={{ opacity: s }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 30, fontWeight: 600, marginBottom: 8 }}>
                  <span className="mono" style={{ fontFamily: "ui-monospace, Consolas, monospace" }}>{r.name}</span>
                  <span style={{ color: COLORS.muted }}>≈14 GB</span>
                </div>
                <div style={{ height: 18, borderRadius: 999, background: COLORS.panel2, border: `1px solid ${COLORS.border}`, overflow: "hidden" }}>
                  <div style={{ height: "100%", width: `${r.pct * s}%`, background: COLORS.accent, borderRadius: 999 }} />
                </div>
              </div>
            );
          })}
          <div style={{ color: COLORS.muted, fontSize: 26, marginTop: 6 }}>
            …times every variant you try. 7B-class, Q4.
          </div>
        </div>
        <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 16 }}>
          <div
            style={{
              width: 230,
              height: 480,
              borderRadius: 26,
              border: `2px solid ${COLORS.border}`,
              background: COLORS.panel,
              display: "flex",
              flexDirection: "column-reverse",
              overflow: "hidden",
            }}
          >
            <div style={{ height: `${diskPct}%`, background: diskPct > 65 ? COLORS.bad : COLORS.warn, transition: "none" }} />
          </div>
          <div style={{ fontFamily: "ui-monospace, Consolas, monospace", fontSize: 44, fontWeight: 700, color: COLORS.bad }}>
            {gb.toFixed(1)} GB
          </div>
          <div style={{ color: COLORS.muted, fontSize: 24 }}>your disk</div>
        </div>
      </div>
    </div>
  );
};
