import React from "react";
import { Composition } from "remotion";
import { Promo } from "./Promo";
import { TIMELINE } from "./lib/timeline";
import { FPS, H, W } from "./theme";

export const RemotionRoot: React.FC = () => (
  <Composition
    id="WeightSmithyPromo"
    component={Promo}
    durationInFrames={TIMELINE.totalFrames}
    fps={FPS}
    width={W}
    height={H}
  />
);
