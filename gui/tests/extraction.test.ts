import { beforeEach, describe, expect, it } from "vitest";
import { canAdvance, INITIAL_JOB, useWizard } from "../src/store";
import type { ModelInfo } from "../src/lib/types";

function makeInfo(names: string[]): ModelInfo {
  return {
    path: "/models/m.safetensors",
    name: "m.safetensors",
    sizeBytes: 1000,
    format: "Safetensors",
    archGuess: "test",
    stats: names.map((n) => ({
      tensor: n,
      shape: [2, 2],
      dtype: "F32",
      count: 4,
      mean: 0,
      std: 0,
      min: 0,
      max: 0,
      sparsity_zero: 0,
      mean_abs: 0,
    })),
    dtypes: ["F32"],
  };
}

function reset() {
  localStorage.clear();
  useWizard.setState({
    step: "env",
    browserMode: false,
    env: null,
    envChecked: false,
    base: null,
    tuned: null,
    compat: null,
    settings: { recipeName: "", outPath: "", maxRelErr: 0.05, maxRank: 8 },
    plan: null,
    planLoading: false,
    planError: null,
    job: { ...INITIAL_JOB },
  });
}

describe("P2 step gating", () => {
  it("extract (settings) is always advanceable; run is terminal in P2", () => {
    const s = useWizard.getState();
    expect(canAdvance({ ...s, step: "extract" })).toBe(true);
    expect(canAdvance({ ...s, step: "run" })).toBe(false);
  });
});

describe("applyEvent job transitions", () => {
  beforeEach(reset);

  it("progress updates counters and flips idle -> running", () => {
    const s = useWizard.getState();
    s.applyEvent({ kind: "progress", done: 3, total: 10, label: "a.weight" });
    const j = useWizard.getState().job;
    expect(j.status).toBe("running");
    expect(j.done).toBe(3);
    expect(j.total).toBe(10);
    expect(j.label).toBe("a.weight");
  });

  it("refused appends tensor + log line with reason", () => {
    const s = useWizard.getState();
    s.applyEvent({ kind: "refused", tensor: "a.weight", reason: "over budget" });
    const j = useWizard.getState().job;
    expect(j.refused).toEqual(["a.weight"]);
    expect(j.lines.some((l) => l.includes("refused: a.weight"))).toBe(true);
  });

  it("unmatched appends tensor + log line", () => {
    const s = useWizard.getState();
    s.applyEvent({ kind: "unmatched", tensor: "x.weight: only in tuned" });
    const j = useWizard.getState().job;
    expect(j.unmatched).toEqual(["x.weight: only in tuned"]);
  });

  it("done records passed + bytes estimate", () => {
    const s = useWizard.getState();
    s.applyEvent({ kind: "done", passed: true, refused: 0, unmatched: 0, patches: 4, bytesEst: 1234 });
    const j = useWizard.getState().job;
    expect(j.passed).toBe(true);
    expect(j.bytesEst).toBe(1234);
  });

  it("log lines append; resetJob clears everything", () => {
    const s = useWizard.getState();
    s.applyEvent({ kind: "log", stream: "stdout", line: "hello" });
    s.applyEvent({ kind: "refused", tensor: "a.weight" });
    expect(useWizard.getState().job.lines).toContain("hello");
    useWizard.getState().resetJob();
    expect(useWizard.getState().job).toEqual(INITIAL_JOB);
  });
});

describe("setSettings merges partially", () => {
  beforeEach(reset);

  it("updates one field at a time", () => {
    const s = useWizard.getState();
    s.setSettings({ maxRelErr: 0.2 });
    expect(useWizard.getState().settings.maxRelErr).toBe(0.2);
    expect(useWizard.getState().settings.maxRank).toBe(8);
    s.setBase(makeInfo(["a.weight"]));
    s.setTuned(makeInfo(["a.weight"]));
    expect(s.base).toBeNull(); // stale snapshot, state lives in the store
  });
});
