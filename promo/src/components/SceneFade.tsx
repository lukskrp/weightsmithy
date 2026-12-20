import React from "react";
import { AbsoluteFill, interpolate, useCurrentFrame } from "remotion";
import { COLORS, FONT } from "../theme";
import { CaptionBar } from "./CaptionBar";
import type { LaidOutSentence } from "../lib/timeline";
import { Audio, Sequence, staticFile } from "remotion";

/**
 * Scene container: dark canvas, padded stage (leaving room for captions),
 * fade in/out transitions, and per-sentence narration audio + captions.
 */
export const SceneFade: React.FC<{
  durationInFrames: number;
  fadeOut?: boolean;
  sentences: LaidOutSentence[];
  children: React.ReactNode;
}> = ({ durationInFrames, fadeOut = true, sentences, children }) => {
  const frame = useCurrentFrame();
  const opacityIn = interpolate(frame, [0, 12], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const opacityOut = fadeOut
    ? interpolate(frame, [durationInFrames - 12, durationInFrames], [1, 0], {
        extrapolateLeft: "clamp",
        extrapolateRight: "clamp",
      })
    : 1;
  const opacity = Math.min(opacityIn, opacityOut);

  return (
    <AbsoluteFill style={{ backgroundColor: COLORS.bg, fontFamily: FONT, color: COLORS.text }}>
      <AbsoluteFill
        style={{
          opacity,
          padding: "72px 90px 170px",
          display: "flex",
          flexDirection: "column",
        }}
      >
        {children}
      </AbsoluteFill>
      {sentences.map((s, i) => (
        <Sequence key={i} from={s.start} durationInFrames={s.frames}>
          <Audio src={staticFile(s.file)} />
          <CaptionBar text={s.text} />
        </Sequence>
      ))}
    </AbsoluteFill>
  );
};
