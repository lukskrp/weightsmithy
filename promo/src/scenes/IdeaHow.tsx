import React from "react";
import { interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { FileChip, Headline, TermLine } from "../components/bits";
import { COLORS } from "../theme";

const Rungs: React.FC<{ delay: number }> = ({ delay }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const pop = (i: number) =>
    spring({ frame: frame - delay - i * 14, fps, config: { damping: 100, stiffness: 130 } });

  const card = (
    title: string,
    size: string,
    body: React.ReactNode,
    i: number,
  ) => {
    const s = pop(i);
    return (
      <div
        style={{
          width: 500,
          background: COLORS.panel,
          border: `1px solid ${COLORS.border}`,
          borderRadius: 20,
          padding: "26px 28px",
          opacity: s,
          transform: `translateY(${(1 - s) * 40}px) scale(${0.9 + s * 0.1})`,
        }}
      >
        <div style={{ fontSize: 34, fontWeight: 800, marginBottom: 4 }}>{title}</div>
        <div style={{ color: COLORS.accent, fontWeight: 700, fontSize: 24, marginBottom: 18 }}>{size}</div>
        {body}
      </div>
    );
  };

  const dots: React.ReactNode[] = [];
  for (let r = 0; r < 4; r += 1) {
    for (let c = 0; c < 8; c += 1) {
      const hot = (r === 1 && c === 2) || (r === 2 && c === 5) || (r === 3 && c === 3);
      dots.push(
        <div
          key={`${r}-${c}`}
          style={{
            width: 26,
            height: 26,
            borderRadius: 8,
            background: hot ? COLORS.accent : COLORS.panel2,
            border: `1px solid ${COLORS.border}`,
          }}
        />,
      );
    }
  }

  return (
    <div style={{ display: "flex", gap: 28, justifyContent: "center" }}>
      {card(
        "Sparse",
        "KBs",
        <div style={{ display: "grid", gridTemplateColumns: "repeat(8, 26px)", gap: 8 }}>{dots}</div>,
        0,
      )}
      {card(
        "Direction",
        "~13 KB",
        <svg width={440} height={120} viewBox="0 0 440 120">
          <line x1={20} y1={100} x2={400} y2={24} stroke={COLORS.accent} strokeWidth={10} strokeLinecap="round" />
          <circle cx={20} cy={100} r={10} fill={COLORS.text} />
          <circle cx={400} cy={24} r={10} fill={COLORS.accent} />
        </svg>,
        1,
      )}
      {card(
        "LoRA",
        "KBs at rank 1",
        <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
          <div style={{ background: COLORS.panel2, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: "18px 22px", fontSize: 26, fontWeight: 700 }}>
            B · out×r
          </div>
          <div style={{ fontSize: 36, color: COLORS.accent, fontWeight: 800 }}>×</div>
          <div style={{ background: COLORS.panel2, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: "18px 22px", fontSize: 26, fontWeight: 700 }}>
            A · r×in
          </div>
        </div>,
        2,
      )}
    </div>
  );
};

/** Scene 3: one frozen base, three small recipe rungs. */
export const IdeaScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const basePop = spring({ frame, fps, config: { damping: 100, stiffness: 120 } });
  const lineOpacity = interpolate(frame, [18, 40], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  return (
    <div style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center" }}>
      <Headline text="One frozen base. Infinite small recipes." size={70} />
      <div style={{ transform: `scale(${0.85 + basePop * 0.15})`, opacity: basePop, marginTop: 34 }}>
        <FileChip name="base-model.gguf" size="14 GB" badge="FROZEN — never modified" width={620} />
      </div>
      <div style={{ width: 3, height: 44, background: COLORS.border, opacity: lineOpacity, margin: "14px 0" }} />
      <Rungs delay={42} />
    </div>
  );
};

/** Scene 4: base + tuned -> diff -> recipe (terminal), tuned gets deleted. */
export const HowScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();
  const tunedFade = interpolate(
    frame,
    [durationInFrames * 0.8, durationInFrames * 0.95],
    [1, 0.25],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
  );
  const at = (f: number) => Math.floor(durationInFrames * f);

  return (
    <div style={{ flex: 1, display: "flex", flexDirection: "column" }}>
      <Headline text="Extract once. Keep forever." size={64} align="left" />
      <div style={{ display: "flex", alignItems: "center", gap: 22, justifyContent: "center", marginTop: 44 }}>
        <FileChip name="base.gguf" size="14 GB" width={400} />
        <div style={{ fontSize: 44, color: COLORS.muted, fontWeight: 800 }}>+</div>
        <div style={{ opacity: tunedFade }}>
          <FileChip name="tuned.gguf" size="14 GB" badge="fine-tune" width={400} accent={COLORS.warn} />
        </div>
        <div style={{ fontSize: 44, color: COLORS.accent, fontWeight: 800 }}>→ Δ →</div>
        <div style={{ background: COLORS.ok, color: "#08130c", borderRadius: 16, padding: "18px 22px", fontWeight: 800, fontSize: 27 }}>
          recipe.ws.json
          <div style={{ fontSize: 19, opacity: 0.75 }}>180 KB</div>
        </div>
      </div>

      <div
        style={{
          marginTop: 44,
          background: "#0c0e12",
          border: `1px solid ${COLORS.border}`,
          borderRadius: 16,
          padding: "22px 28px",
          minHeight: 300,
        }}
      >
        <div style={{ display: "flex", gap: 8, marginBottom: 16 }}>
          {[0, 1, 2].map((i) => (
            <div key={i} style={{ width: 14, height: 14, borderRadius: 7, background: COLORS.panel2, border: `1px solid ${COLORS.border}` }} />
          ))}
        </div>
        <TermLine at={at(0.08)} text="$ weightsmithy diff-recipe --base base.gguf --tuned tuned.gguf --name my-recipe --progress recipe.ws.json" />
        <TermLine at={at(0.34)} color={COLORS.muted} text='{"type":"progress","done":128,"total":210,"label":"…q_proj.weight"}' />
        <TermLine at={at(0.58)} color={COLORS.ok} text='{"type":"done","passed":true,"refused":0,"bytes_est":184320}' />
        <TermLine at={at(0.82)} color={COLORS.warn} text="$ rm tuned.gguf    # freed 14 GB — base + recipe remain" />
      </div>
    </div>
  );
};
