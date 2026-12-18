import { create } from "zustand";
import { persist } from "zustand/middleware";
import { compareModels } from "./lib/compat";
import type { CompatReport, EnvInfo, ModelInfo, StepId } from "./lib/types";

export const STEP_ORDER: StepId[] = ["env", "base", "tuned", "extract"];

export interface JobState {
  status: "idle" | "running" | "done" | "error";
  lines: string[];
  done: number;
  total: number;
  label?: string;
}

export interface WizardState {
  step: StepId;
  browserMode: boolean;
  env: EnvInfo | null;
  envChecked: boolean;
  base: ModelInfo | null;
  tuned: ModelInfo | null;
  compat: CompatReport | null;
  job: JobState;
  setEnv: (env: EnvInfo) => void;
  setBase: (info: ModelInfo | null) => void;
  setTuned: (info: ModelInfo | null) => void;
  next: () => void;
  back: () => void;
  goTo: (step: StepId) => void;
  setJob: (job: Partial<JobState>) => void;
  appendJobLine: (line: string) => void;
}

/** Pure gating rule: may the user advance FROM the current step? */
export function canAdvance(s: Pick<WizardState, "step" | "env" | "envChecked" | "browserMode" | "base" | "tuned" | "compat">): boolean {
  switch (s.step) {
    case "env":
      return s.envChecked && (s.browserMode || (s.env?.sidecarOk ?? false));
    case "base":
      return s.base !== null;
    case "tuned":
      return (
        s.tuned !== null &&
        s.compat !== null &&
        s.compat.verdict !== "incompatible"
      );
    case "extract":
      return false; // P2+
  }
}

function recomputeCompat(base: ModelInfo | null, tuned: ModelInfo | null): CompatReport | null {
  return base && tuned ? compareModels(base, tuned) : null;
}

export const useWizard = create<WizardState>()(
  persist(
    (set, get) => ({
      step: "env",
      browserMode: false,
      env: null,
      envChecked: false,
      base: null,
      tuned: null,
      compat: null,
      job: { status: "idle", lines: [], done: 0, total: 0 },

      setEnv: (env) =>
        set({ env, envChecked: true, browserMode: !env.isTauri }),

      setBase: (info) =>
        set((s) => ({ base: info, compat: recomputeCompat(info, s.tuned) })),
      setTuned: (info) =>
        set((s) => ({ tuned: info, compat: recomputeCompat(s.base, info) })),

      next: () => {
        const s = get();
        if (!canAdvance(s)) return;
        const idx = STEP_ORDER.indexOf(s.step);
        if (idx >= 0 && idx < STEP_ORDER.length - 1) {
          set({ step: STEP_ORDER[idx + 1] });
        }
      },
      back: () => {
        const s = get();
        const idx = STEP_ORDER.indexOf(s.step);
        if (idx > 0) set({ step: STEP_ORDER[idx - 1] });
      },
      goTo: (step) => {
        const s = get();
        const from = STEP_ORDER.indexOf(s.step);
        const to = STEP_ORDER.indexOf(step);
        if (to <= from || canAdvance(s)) set({ step });
      },

      setJob: (job) => set((s) => ({ job: { ...s.job, ...job } })),
      appendJobLine: (line) =>
        set((s) => ({ job: { ...s.job, lines: [...s.job.lines.slice(-400), line] } })),
    }),
    {
      name: "weightsmithy-wizard",
      partialize: (s) => ({ base: s.base, tuned: s.tuned }),
      onRehydrateStorage: () => (s) => {
        if (s) s.compat = recomputeCompat(s.base, s.tuned);
      },
    },
  ),
);
