import { create } from "zustand";
import { persist } from "zustand/middleware";
import { compareModels } from "./lib/compat";
import type { CliEvent } from "./lib/cliEvents";
import type {
  CompatReport,
  DiffPlan,
  EnvInfo,
  ExtractionSettings,
  FidelityReport,
  GenResult,
  ModelInfo,
  StepId,
} from "./lib/types";

export const STEP_ORDER: StepId[] = [
  "env",
  "base",
  "tuned",
  "extract",
  "run",
  "verify",
  "fidelity",
  "testgen",
  "save",
  "finish",
];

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

export interface VerifyState {
  status: "idle" | "running" | "done" | "error";
  passed: boolean | null;
  output: string;
  maxBytesText: string;
  requireFidelity: boolean;
}

export const INITIAL_VERIFY: VerifyState = {
  status: "idle",
  passed: null,
  output: "",
  maxBytesText: "",
  requireFidelity: false,
};

export interface FidelityState {
  status: "idle" | "running" | "done" | "error";
  report: FidelityReport | null;
  lines: string[];
  promptsText: string;
  maxTokens: number;
  attach: boolean;
}

export const INITIAL_FIDELITY: FidelityState = {
  status: "idle",
  report: null,
  lines: [],
  promptsText: "Write a haiku about the sea:\nAnswer tersely: photosynthesis.",
  maxTokens: 32,
  attach: true,
};

export interface CandlePaths {
  configPath: string;
  tokenizerPath: string;
}

export interface TestgenState {
  prompt: string;
  maxTokens: number;
  temperature: number;
  baseOut: GenResult | null;
  patchedOut: GenResult | null;
  running: "base" | "patched" | null;
  error: string | null;
}

export const INITIAL_TESTGEN: TestgenState = {
  prompt: "Write a haiku about the sea:",
  maxTokens: 40,
  temperature: 0,
  baseOut: null,
  patchedOut: null,
  running: null,
  error: null,
};

export interface ReclaimState {
  deleted: boolean;
  deleting: boolean;
  error: string | null;
  override: boolean;
}

export const INITIAL_RECLAIM: ReclaimState = {
  deleted: false,
  deleting: false,
  error: null,
  override: false,
};

export interface CudaState {
  url: string;
  installedPath: string;
  useCuda: boolean;
  downloading: boolean;
  progressReceived: number;
  progressTotal: number;
  error: string | null;
}

export const INITIAL_CUDA: CudaState = {
  url: "",
  installedPath: "",
  useCuda: false,
  downloading: false,
  progressReceived: 0,
  progressTotal: 0,
  error: null,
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
  verify: VerifyState;
  fidelity: FidelityState;
  candlePaths: CandlePaths;
  testgen: TestgenState;
  reclaim: ReclaimState;
  cuda: CudaState;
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
  setVerify: (patch: Partial<VerifyState>) => void;
  setFidelity: (patch: Partial<FidelityState>) => void;
  appendFidelityLine: (line: string) => void;
  setCandlePaths: (patch: Partial<CandlePaths>) => void;
  setTestgen: (patch: Partial<TestgenState>) => void;
  setReclaim: (patch: Partial<ReclaimState>) => void;
  setCuda: (patch: Partial<CudaState>) => void;
}

/** Pure gating rule: may the user advance FROM the current step? */
export function canAdvance(s: Pick<WizardState, "step" | "env" | "envChecked" | "browserMode" | "base" | "tuned" | "compat" | "job">): boolean {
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
      return s.job.status === "done"; // extraction produced a recipe file
    case "verify":
      return true;
    case "fidelity":
      return true;
    case "testgen":
      return s.job.status === "done"; // a recipe file must exist to save/reclaim
    case "save":
      return true;
    case "finish":
      return false; // terminal in P4
  }
}

/** Effective CUDA sidecar binary path (only when installed + opted in). */
export function cudaBinPath(s: Pick<WizardState, "cuda">): string | undefined {
  return s.cuda.useCuda && s.cuda.installedPath ? s.cuda.installedPath : undefined;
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
      verify: { ...INITIAL_VERIFY },
      fidelity: { ...INITIAL_FIDELITY },
      candlePaths: { configPath: "", tokenizerPath: "" },
      testgen: { ...INITIAL_TESTGEN },
      reclaim: { ...INITIAL_RECLAIM },
      cuda: { ...INITIAL_CUDA },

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

      setVerify: (patch) => set((s) => ({ verify: { ...s.verify, ...patch } })),
      setFidelity: (patch) =>
        set((s) => ({ fidelity: { ...s.fidelity, ...patch } })),
      appendFidelityLine: (line) =>
        set((s) => ({
          fidelity: {
            ...s.fidelity,
            lines: [...s.fidelity.lines.slice(-400), line],
          },
        })),
      setCandlePaths: (patch) =>
        set((s) => ({ candlePaths: { ...s.candlePaths, ...patch } })),
      setTestgen: (patch) =>
        set((s) => ({ testgen: { ...s.testgen, ...patch } })),
      setReclaim: (patch) =>
        set((s) => ({ reclaim: { ...s.reclaim, ...patch } })),
      setCuda: (patch) => set((s) => ({ cuda: { ...s.cuda, ...patch } })),
    }),
    {
      name: "weightsmithy-wizard",
      partialize: (s) => ({
        base: s.base,
        tuned: s.tuned,
        settings: s.settings,
        candlePaths: s.candlePaths,
        cuda: {
          ...s.cuda,
          downloading: false,
          progressReceived: 0,
          progressTotal: 0,
          error: null,
        },
      }),
      onRehydrateStorage: () => (s) => {
        if (s) s.compat = recomputeCompat(s.base, s.tuned);
      },
    },
  ),
);
