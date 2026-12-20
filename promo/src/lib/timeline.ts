import timingsJson from "../voiceover/timings.json";

export interface SentenceTiming {
  file: string;
  text: string;
  frames: number;
}

export interface SceneTiming {
  id: string;
  tailFrames: number;
  sentences: SentenceTiming[];
}

export interface TimingsFile {
  fps: number;
  gapFrames: number;
  totalFrames: number;
  scenes: SceneTiming[];
}

export interface LaidOutSentence extends SentenceTiming {
  /** Start frame within its scene. */
  start: number;
}

export interface SceneRange {
  id: string;
  start: number;
  duration: number;
  sentences: LaidOutSentence[];
}

const data = timingsJson as unknown as TimingsFile;

/** Lay out sentences within each scene (sentence + gap rhythm + tail). */
export function buildTimeline(): { scenes: SceneRange[]; totalFrames: number } {
  let cursor = 0;
  const scenes: SceneRange[] = data.scenes.map((scene) => {
    let offset = 0;
    const sentences = scene.sentences.map((s) => {
      const laid: LaidOutSentence = { ...s, start: offset };
      offset += s.frames + data.gapFrames;
      return laid;
    });
    const spoken = offset - data.gapFrames; // no gap after the last sentence
    const duration = spoken + scene.tailFrames;
    const range: SceneRange = { id: scene.id, start: cursor, duration, sentences };
    cursor += duration;
    return range;
  });
  return { scenes, totalFrames: cursor };
}

export const TIMELINE = buildTimeline();
