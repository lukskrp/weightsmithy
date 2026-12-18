import { Stepper } from "./components/Stepper";
import { ExtractRun } from "./screens/ExtractRun";
import { Fidelity } from "./screens/Fidelity";
import { Finish } from "./screens/Finish";
import { PickBase } from "./screens/PickBase";
import { PickTuned } from "./screens/PickTuned";
import { Save } from "./screens/Save";
import { Settings } from "./screens/Settings";
import { TestGen } from "./screens/TestGen";
import { Verify } from "./screens/Verify";
import { WelcomeEnv } from "./screens/WelcomeEnv";
import { canAdvance, useWizard } from "./store";

export default function App() {
  const state = useWizard();
  const { step, next, back } = state;
  const advance = canAdvance(state);

  const footerNote =
    step === "finish"
      ? "Wizard complete"
      : advance
        ? ""
        : step === "env"
          ? "Waiting for the environment check…"
          : step === "base"
            ? "Pick a base model to continue"
            : step === "tuned"
              ? "Pick a compatible tuned model to continue"
              : step === "run"
                ? "Run extraction to completion to continue"
                : step === "testgen"
                  ? "Extract a recipe first (Run step) to continue"
                  : "";

  return (
    <div className="app">
      <header className="app-header">
        <h1>WeightSmithy Wizard</h1>
        <p className="app-subtitle">
          Extract a fine-tune recipe · verify it · delete the big file
        </p>
      </header>

      <Stepper current={step} />

      <main className="app-main">
        {step === "env" && <WelcomeEnv />}
        {step === "base" && <PickBase />}
        {step === "tuned" && <PickTuned />}
        {step === "extract" && <Settings />}
        {step === "run" && <ExtractRun />}
        {step === "verify" && <Verify />}
        {step === "fidelity" && <Fidelity />}
        {step === "testgen" && <TestGen />}
        {step === "save" && <Save />}
        {step === "finish" && <Finish />}
      </main>

      <footer className="app-footer">
        <button type="button" disabled={step === "env"} onClick={back}>
          Back
        </button>
        <span className="footer-note">{footerNote}</span>
        <button
          type="button"
          className="btn-primary"
          disabled={!advance}
          onClick={next}
        >
          Continue
        </button>
      </footer>
    </div>
  );
}
