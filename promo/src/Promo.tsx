import React from "react";
import { AbsoluteFill, Sequence } from "remotion";
import { TIMELINE } from "./lib/timeline";
import { SceneFade } from "./components/SceneFade";
import { COLORS } from "./theme";
import { HookScene, ProblemScene } from "./scenes/HookProblem";
import { IdeaScene, HowScene } from "./scenes/IdeaHow";
import { HonestScene, VerifyScene } from "./scenes/HonestVerify";
import { ApplyScene, CtaScene } from "./scenes/ApplyCta";

const SCENES: Record<string, React.FC> = {
  hook: HookScene,
  problem: ProblemScene,
  idea: IdeaScene,
  how: HowScene,
  honest: HonestScene,
  verify: VerifyScene,
  apply: ApplyScene,
  cta: CtaScene,
};

export const Promo: React.FC = () => (
  <AbsoluteFill style={{ backgroundColor: COLORS.bg }}>
    {TIMELINE.scenes.map((scene, i) => {
      const Scene = SCENES[scene.id];
      const isLast = i === TIMELINE.scenes.length - 1;
      return (
        <Sequence key={scene.id} from={scene.start} durationInFrames={scene.duration}>
          <SceneFade
            durationInFrames={scene.duration}
            fadeOut={!isLast}
            sentences={scene.sentences}
          >
            <Scene />
          </SceneFade>
        </Sequence>
      );
    })}
  </AbsoluteFill>
);
