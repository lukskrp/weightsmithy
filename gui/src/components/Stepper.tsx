import { Fragment } from "react";
import { STEP_ORDER } from "../store";
import type { StepId } from "../lib/types";

const LABELS: Record<StepId, string> = {
  env: "Environment",
  base: "Base model",
  tuned: "Tuned model",
  extract: "Extraction",
  run: "Run extraction",
  verify: "Verify recipe",
  fidelity: "Fidelity",
  testgen: "Test generation",
  save: "Save & reclaim",
  finish: "Finish",
};

export function Stepper({ current }: { current: StepId }) {
  const currentIdx = STEP_ORDER.indexOf(current);
  return (
    <ol className="stepper" aria-label="Wizard steps">
      {STEP_ORDER.map((id, i) => (
        <Fragment key={id}>
          {i > 0 && (
            <li className="stepper-sep" aria-hidden="true">
              &gt;&gt;
            </li>
          )}
          <li
            className={
              "stepper-step" +
              (i === currentIdx ? " is-current" : "") +
              (i < currentIdx ? " is-done" : "")
            }
          >
            <span className="stepper-dot">{i < currentIdx ? "✓" : i + 1}</span>
            <span>{LABELS[id]}</span>
          </li>
        </Fragment>
      ))}
    </ol>
  );
}
