import { beforeEach, describe, expect, it } from "vitest";
import { canAdvance, INITIAL_JOB, useWizard } from "../src/store";
import type { ModelInfo } from "../src/lib/types";

function makeInfo(names: string[], overrides: Partial<ModelInfo> = {}): ModelInfo {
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
    ...overrides,
  };
}

const baseState = {
  step: "env" as const,
  env: null,
  envChecked: false,
  browserMode: false,
  base: null,
  tuned: null,
  compat: null,
  job: INITIAL_JOB,
};

describe("canAdvance gating", () => {
  it("env: blocked until checked", () => {
    expect(canAdvance(baseState)).toBe(false);
  });

  it("env: browser preview may advance once checked", () => {
    expect(
      canAdvance({ ...baseState, envChecked: true, browserMode: true }),
    ).toBe(true);
  });

  it("env: desktop needs a working sidecar", () => {
    const checked = { ...baseState, envChecked: true };
    expect(
      canAdvance({
        ...checked,
        env: { isTauri: true, sidecarOk: false, platform: "Windows", diskFreeBytes: null },
      }),
    ).toBe(false);
    expect(
      canAdvance({
        ...checked,
        env: { isTauri: true, sidecarOk: true, platform: "Windows", diskFreeBytes: null },
      }),
    ).toBe(true);
  });

  it("base: needs a picked base", () => {
    expect(canAdvance({ ...baseState, step: "base" })).toBe(false);
    expect(canAdvance({ ...baseState, step: "base", base: makeInfo(["a.weight"]) })).toBe(true);
  });

  it("tuned: needs compat verdict ok/warn, not incompatible", () => {
    const withBase = { ...baseState, step: "tuned" as const, base: makeInfo(["a.weight"]) };
    expect(canAdvance(withBase)).toBe(false);
    const ok = canAdvance({
      ...withBase,
      tuned: makeInfo(["a.weight"]),
      compat: { verdict: "ok", shared: 1, onlyBase: [], onlyTuned: [], shapeMismatch: [], warnings: [] },
    });
    expect(ok).toBe(true);
    const bad = canAdvance({
      ...withBase,
      tuned: makeInfo(["a.weight"]),
      compat: { verdict: "incompatible", shared: 1, onlyBase: [], onlyTuned: [], shapeMismatch: ["a.weight"], warnings: [] },
    });
    expect(bad).toBe(false);
  });
});

describe("wizard store navigation + compat recompute", () => {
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
      job: { status: "idle", lines: [], done: 0, total: 0, refused: [], unmatched: [], passed: null, bytesEst: null },
    });
  });

  it("next() is a no-op while env unchecked, works in browser mode", () => {
    useWizard.getState().next();
    expect(useWizard.getState().step).toBe("env");
    useWizard.getState().setEnv({
      isTauri: false,
      sidecarOk: false,
      platform: "Linux",
      diskFreeBytes: null,
    });
    useWizard.getState().next();
    expect(useWizard.getState().step).toBe("base");
  });

  it("back() stops at the first step", () => {
    useWizard.getState().back();
    expect(useWizard.getState().step).toBe("env");
  });

  it("setBase/setTuned recompute compatibility", () => {
    const s = useWizard.getState();
    s.setBase(makeInfo(["a.weight", "b.weight"]));
    expect(useWizard.getState().compat).toBeNull();
    s.setTuned(makeInfo(["a.weight", "b.weight"]));
    const compat = useWizard.getState().compat;
    expect(compat?.verdict).toBe("ok");
    expect(compat?.shared).toBe(2);
  });
});
