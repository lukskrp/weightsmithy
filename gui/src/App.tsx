import { Stepper } from "./components/Stepper";
import { PlaceholderNext } from "./screens/PlaceholderNext";
import { PickBase } from "./screens/PickBase";
import { PickTuned } from "./screens/PickTuned";
import { WelcomeEnv } from "./screens/WelcomeEnv";
import { canAdvance, useWizard } from "./store";

export default function App() {
  const state = useWizard();
  const { step, next, back } = state;
  const advance = canAdvance(state);

  const footerNote =
    step === "extract"
      ? "Extraction settings + run arrive in P2"
      : advance
        ? ""
        : step === "env"
          ? "Waiting for the environment check…"
          : step === "base"
            ? "Pick a base model to continue"
            : "Pick a compatible tuned model to continue";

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
        {step === "extract" && <PlaceholderNext />}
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
