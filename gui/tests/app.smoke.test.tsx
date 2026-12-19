import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import App from "../src/App";
import { useWizard } from "../src/store";

describe("App smoke (browser preview mode)", () => {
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

  it("renders the wizard shell and environment step", async () => {
    render(<App />);
    expect(screen.getByRole("heading", { name: "WeightSmithy Wizard" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Environment check" })).toBeInTheDocument();
    // jsdom has no Tauri internals -> browser-preview banner appears.
    expect(await screen.findByText(/Browser preview/i)).toBeInTheDocument();
    expect(screen.getByText(/GPU acceleration \(optional CUDA sidecar\)/i)).toBeInTheDocument();
    // >> progression separators between the 10 wizard steps
    expect(screen.getAllByText(">>")).toHaveLength(9);
  });
});
