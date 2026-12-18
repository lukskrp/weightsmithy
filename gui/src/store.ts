import { create } from "zustand";
import { persist } from "zustand/middleware";
import { compareModels } from "./lib/compat";
import type { CliEvent } from "./lib/cliEvents";
import type {
  CompatReport,
  DiffPlan,
  EnvInfo,
  ExtractionSettings,
  ModelInfo,
  StepId,
} from "./lib/types";

export const STEP_ORDER: StepId[] = ["env", "base", "tuned", "extract", "run"];

export interface JobState {
  status: "idle" | "running" | "done" | "error";
  lines: string[];
  done: number;
  total: number;
  label?: string;
  refused: string[];
  unmatched: string[];
  passed: boolean | null;
  bytesEst: number | null;
}

export const INITIAL_JOB: JobState = {
  status: "idle",
  lines: [],
  done: 0,
  total: 0,
  refused: [],
  unmatched: [],
  passed: null,
  bytesEst: null,
};

export interface WizardState {
  step: StepId;
  browserMode: boolean;
  env: EnvInfo | null;
  envChecked: boolean;
  base: ModelInfo | null;
  tuned: ModelInfo | null;
  compat: CompatReport | null;
  settings: ExtractionSettings;
  plan: DiffPlan | null;
  planLoading: boolean;
  planError: string | null;
  job: JobState;
  setEnv: (env: EnvInfo) => void;
  setBase: (info: ModelInfo | null) => void;
  setTuned: (info: ModelInfo | null) => void;
  setSettings: (patch: Partial<ExtractionSettings>) => void;
  setPlan: (plan: DiffPlan | null) => void;
  setPlanLoading: (loading: boolean) => void;
  setPlanError: (error: string | null) => void;
  next: () => void;
  back: () => void;
  goTo: (step: StepId) => void;
  setJob: (job: Partial<JobState>) => void;
  appendJobLine: (line: string) => void;
  applyEvent: (ev: CliEvent) => void;
  resetJob: () => void;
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
      return true; // settings are always advanceable; validation is inline
    case "run":
      return false; // verify step arrives in P3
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
      settings: { recipeName: "", outPath: "", maxRelErr: 0.05, maxRank: 8 },
      plan: null,
      planLoading: false,
      planError: null,
      job: { ...INITIAL_JOB },

      setEnv: (env) =>
        set({ env, envChecked: true, browserMode: !env.isTauri }),

      setBase: (info) =>
        set((s) => ({ base: info, compat: recomputeCompat(info, s.tuned), plan: null })),
      setTuned: (info) =>
        set((s) => ({ tuned: info, compat: recomputeCompat(s.base, info), plan: null })),

      setSettings: (patch) =>
        set((s) => ({ settings: { ...s.settings, ...patch } })),

      setPlan: (plan) => set({ plan, planError: null }),
      setPlanLoading: (loading) => set({ planLoading: loading }),
      setPlanError: (error) => set({ planError: error }),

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

      applyEvent: (ev) =>
        set((s) => {
          const job = { ...s.job };
          switch (ev.kind) {
            case "progress":
              job.done = ev.done;
              job.total = ev.total;
              job.label = ev.label;
              if (job.status === "idle") job.status = "running";
              break;
            case "refused":
              job.refused = [...job.refused, ev.tensor];
              job.lines = [
                ...job.lines.slice(-400),
                `refused: ${ev.tensor}${ev.reason ? ` — ${ev.reason}` : ""}`,
              ];
              break;
            case "unmatched":
              job.unmatched = [...job.unmatched, ev.tensor];
              job.lines = [...job.lines.slice(-400), `unmatched: ${ev.tensor}`];
              break;
            case "done":
              if (typeof ev.passed === "boolean") job.passed = ev.passed;
              if (typeof ev.bytesEst === "number") job.bytesEst = ev.bytesEst;
              break;
            case "log":
              job.lines = [...job.lines.slice(-400), ev.line];
              break;
          }
          return { job };
        }),

      resetJob: () => set({ job: { ...INITIAL_JOB } }),
    }),
    {
      name: "weightsmithy-wizard",
      partialize: (s) => ({
        base: s.base,
        tuned: s.tuned,
        settings: s.settings,
      }),
      onRehydrateStorage: () => (s) => {
        if (s) s.compat = recomputeCompat(s.base, s.tuned);
      },
    },
  ),
);
