import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { ExtractRun } from "../src/screens/ExtractRun";
import { Fidelity } from "../src/screens/Fidelity";
import { Finish } from "../src/screens/Finish";
import { Save } from "../src/screens/Save";
import { Settings } from "../src/screens/Settings";
import { TestGen } from "../src/screens/TestGen";
import { Verify } from "../src/screens/Verify";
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

afterEach(() => cleanup());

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

describe("Verify screen", () => {
  it("renders heading; Run verify disabled before extraction completes", () => {
    presetModels();
    render(<Verify />);
    expect(screen.getByRole("heading", { name: "Verify recipe" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Run verify" })).toBeDisabled();
  });
});

describe("Fidelity screen (GGUF base -> llama backend)", () => {
  it("shows llama backend badge without candle fields", () => {
    const base = makeInfo("F:\\models\\base.gguf", ["a.weight", "b.weight"]);
    base.format = "GGUF";
    const tuned = makeInfo("F:\\models\\tuned.gguf", ["a.weight", "b.weight"]);
    tuned.format = "GGUF";
    const s = useWizard.getState();
    s.setBase(base);
    s.setTuned(tuned);
    render(<Fidelity />);
    expect(screen.getByRole("heading", { name: "Fidelity check" })).toBeInTheDocument();
    expect(screen.getByText("backend: llama")).toBeInTheDocument();
    expect(screen.queryByText("config.json")).not.toBeInTheDocument();
    // job not done -> Run fidelity disabled
    expect(screen.getByRole("button", { name: "Run fidelity" })).toBeDisabled();
  });
});

describe("TestGen screen", () => {
  it("disables recipe generation until extraction is done, enables base", () => {
    const base = makeInfo("F:\\models\\base.gguf", ["a.weight", "b.weight"]);
    base.format = "GGUF";
    const tuned = makeInfo("F:\\models\\tuned.gguf", ["a.weight", "b.weight"]);
    tuned.format = "GGUF";
    const s = useWizard.getState();
    s.setBase(base);
    s.setTuned(tuned);
    const view = render(<TestGen />);
    expect(screen.getByRole("heading", { name: "Test generation" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Generate base" })).not.toBeDisabled();
    expect(screen.getByRole("button", { name: "Generate with recipe" })).toBeDisabled();
    view.unmount();

    useWizard.setState({ job: { ...INITIAL_JOB, status: "done" } });
    render(<TestGen />);
    expect(screen.getByRole("button", { name: "Generate with recipe" })).not.toBeDisabled();
  });
});

describe("Save screen (P4 reclaim gate)", () => {
  it("delete button disabled until verify passes or override is ticked", () => {
    presetModels();
    render(<Save />);
    expect(screen.getByRole("heading", { name: /Save recipe/i })).toBeInTheDocument();
    const btn = screen.getByRole("button", { name: /Move tuned file to Recycle Bin/i });
    expect(btn).toBeDisabled();

    fireEvent.click(screen.getByLabelText(/delete anyway \(override\)/i));
    expect(btn).not.toBeDisabled();
  });

  it("delete button enabled after verify passes", () => {
    presetModels();
    useWizard.getState().setVerify({ status: "done", passed: true });
    render(<Save />);
    expect(
      screen.getByRole("button", { name: /Move tuned file to Recycle Bin/i }),
    ).not.toBeDisabled();
  });
});

describe("Finish screen", () => {
  it("shows checklist and inference snippet with the recipe path", () => {
    presetModels();
    useWizard.setState({ job: { ...INITIAL_JOB, status: "done" } });
    render(<Finish />);
    expect(screen.getByRole("heading", { name: /Done — base \+ recipe/i })).toBeInTheDocument();
    expect(screen.getAllByText(/tuned\.ws\.json/).length).toBeGreaterThan(0);
    expect(screen.getByRole("button", { name: "Start over" })).toBeInTheDocument();
  });
});
