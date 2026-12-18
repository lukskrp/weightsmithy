import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { ExtractRun } from "../src/screens/ExtractRun";
import { Settings } from "../src/screens/Settings";
import { INITIAL_JOB, useWizard } from "../src/store";
import type { ModelInfo } from "../src/lib/types";

function makeInfo(path: string, names: string[]): ModelInfo {
  return {
    path,
    name: path.split(/[\\/]/).pop() ?? path,
    sizeBytes: 2048,
    format: "Safetensors",
    archGuess: "Llama-family dense",
    stats: names.map((n) => ({
      tensor: n,
      shape: [2, 2],
      dtype: "F16",
      count: 4,
      mean: 0,
      std: 0,
      min: 0,
      max: 0,
      sparsity_zero: 0,
      mean_abs: 0,
    })),
    dtypes: ["F16"],
  };
}

function presetModels() {
  const s = useWizard.getState();
  s.setBase(makeInfo("F:\\models\\base.safetensors", ["a.weight", "b.weight"]));
  s.setTuned(makeInfo("F:\\models\\tuned.safetensors", ["a.weight", "b.weight"]));
}

beforeEach(() => {
  localStorage.clear();
  useWizard.setState({
    step: "extract",
    browserMode: true,
    env: null,
    envChecked: true,
    base: null,
    tuned: null,
    compat: null,
    settings: { recipeName: "", outPath: "", maxRelErr: 0.05, maxRank: 8 },
    plan: null,
    planLoading: false,
    planError: null,
    job: { ...INITIAL_JOB },
  });
});

describe("Settings screen", () => {
  it("renders fields with derived defaults and an enabled preview button", () => {
    presetModels();
    render(<Settings />);
    expect(screen.getByRole("heading", { name: "Extraction settings" })).toBeInTheDocument();
    expect(screen.getByLabelText(/Recipe name/i)).toBeInTheDocument();
    expect(screen.getByLabelText("Tolerance (max residual per tensor)")).toBeInTheDocument();
    const preview = screen.getByRole("button", { name: /Preview plan/i });
    expect(preview).not.toBeDisabled();
  });
});

describe("ExtractRun screen", () => {
  it("renders summary and an enabled Start button for a compatible pair", () => {
    presetModels();
    render(<ExtractRun />);
    expect(screen.getByRole("heading", { name: "Run extraction" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Start extraction" })).not.toBeDisabled();
    expect(screen.getByText("No output yet.")).toBeInTheDocument();
  });
});
