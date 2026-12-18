import { beforeEach, describe, expect, it } from "vitest";
import {
  canAdvance,
  cudaBinPath,
  INITIAL_CUDA,
  INITIAL_FIDELITY,
  INITIAL_JOB,
  INITIAL_TESTGEN,
  INITIAL_VERIFY,
  useWizard,
} from "../src/store";

beforeEach(() => {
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
    verify: { ...INITIAL_VERIFY },
    fidelity: { ...INITIAL_FIDELITY },
    candlePaths: { configPath: "", tokenizerPath: "" },
    testgen: { ...INITIAL_TESTGEN },
    reclaim: { deleted: false, deleting: false, error: null, override: false },
    cuda: { ...INITIAL_CUDA },
  });
});

describe("P3 step gating", () => {
  it("run -> verify requires a completed extraction job", () => {
    const s = useWizard.getState();
    expect(canAdvance({ ...s, step: "run" })).toBe(false);
    expect(
      canAdvance({ ...s, step: "run", job: { ...INITIAL_JOB, status: "done" } }),
    ).toBe(true);
    expect(
      canAdvance({ ...s, step: "run", job: { ...INITIAL_JOB, status: "error" } }),
    ).toBe(false);
  });

  it("verify -> fidelity -> testgen: first two free, testgen terminal in P3", () => {
    const s = useWizard.getState();
    expect(canAdvance({ ...s, step: "verify" })).toBe(true);
    expect(canAdvance({ ...s, step: "fidelity" })).toBe(true);
    // testgen advances only once extraction produced a recipe (job done)
    expect(canAdvance({ ...s, step: "testgen" })).toBe(false);
    expect(
      canAdvance({ ...s, step: "testgen", job: { ...INITIAL_JOB, status: "done" } }),
    ).toBe(true);
  });

  it("save is advanceable; finish is terminal", () => {
    const s = useWizard.getState();
    expect(canAdvance({ ...s, step: "save" })).toBe(true);
    expect(canAdvance({ ...s, step: "finish" })).toBe(false);
  });

  it("setReclaim merges patches", () => {
    const s = useWizard.getState();
    s.setReclaim({ override: true });
    expect(useWizard.getState().reclaim.override).toBe(true);
    expect(useWizard.getState().reclaim.deleted).toBe(false);
  });
});

describe("P3 slice setters", () => {
  it("setVerify/setFidelity/setTestgen merge patches", () => {
    const s = useWizard.getState();
    s.setVerify({ requireFidelity: true, maxBytesText: "2048" });
    expect(useWizard.getState().verify.requireFidelity).toBe(true);
    expect(useWizard.getState().verify.maxBytesText).toBe("2048");

    s.setFidelity({ attach: false, maxTokens: 16 });
    expect(useWizard.getState().fidelity.attach).toBe(false);
    expect(useWizard.getState().fidelity.maxTokens).toBe(16);

    s.appendFidelityLine("line one");
    expect(useWizard.getState().fidelity.lines).toEqual(["line one"]);

    s.setTestgen({ prompt: "hello" });
    expect(useWizard.getState().testgen.prompt).toBe("hello");
    expect(useWizard.getState().testgen.maxTokens).toBe(40);
  });
});

describe("cudaBinPath", () => {
  it("is undefined unless installed and opted in", () => {
    const s = useWizard.getState();
    expect(cudaBinPath(s)).toBeUndefined();
    s.setCuda({ installedPath: "/app/cuda/weightsmithy.exe" });
    expect(cudaBinPath(useWizard.getState())).toBeUndefined();
    s.setCuda({ useCuda: true });
    expect(cudaBinPath(useWizard.getState())).toBe("/app/cuda/weightsmithy.exe");
  });
});
