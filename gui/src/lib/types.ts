/** One tensor row from `weightsmithy stats --json` (WeightStats in core). */
export interface TensorStat {
  tensor: string;
  shape: number[];
  dtype: string;
  count: number;
  mean: number;
  std: number;
  min: number;
  max: number;
  sparsity_zero: number;
  mean_abs: number;
}

export type ModelFormat = "Safetensors" | "GGUF" | "Unknown";

/** A picked model file, enriched with stats-derived facts. */
export interface ModelInfo {
  path: string;
  name: string;
  sizeBytes: number;
  format: ModelFormat;
  archGuess: string;
  stats: TensorStat[];
  dtypes: string[];
}

export type CompatVerdict = "ok" | "warn" | "incompatible";

/** Base-vs-tuned compatibility report (P1 pre-check). */
export interface CompatReport {
  verdict: CompatVerdict;
  shared: number;
  onlyBase: string[];
  onlyTuned: string[];
  shapeMismatch: string[];
  warnings: string[];
}

/** Environment probe result (Step 1). */
export interface EnvInfo {
  isTauri: boolean;
  sidecarOk: boolean;
  sidecarDetail?: string;
  platform: string;
  diskFreeBytes: number | null;
}

export type StepId =
  | "env"
  | "base"
  | "tuned"
  | "extract"
  | "run"
  | "verify"
  | "fidelity"
  | "testgen"
  | "save"
  | "finish";

/** Fidelity evidence report (mirrors core FidelityReport JSON). */
export interface FidelityReport {
  prompts: number;
  agreement: number;
  basePpl: number;
  patchedPpl: number;
  pplDeltaFrac: number;
  seed: number;
  passed: boolean;
  backend: string;
  backendVersion?: string;
  ggufArchitecture?: string;
}

/** One generation result (text + token list as comparable strings). */
export interface GenResult {
  text: string;
  tokens: string[];
}

/** Raw extraction settings as edited in the UI (empty name/path = derive). */
export interface ExtractionSettings {
  recipeName: string;
  outPath: string;
  maxRelErr: number;
  maxRank: number;
}

/** One planned diff slice from `diff-recipe --dry-run`. */
export interface DiffPlanSlice {
  patchName: string;
  group: string;
  baseTensor: string;
  tunedTensor: string;
  out: number;
  inn: number;
  experts: number;
  baseDtype: string;
  tunedDtype: string;
}

/** Dry-run plan preview (no fitting performed). */
export interface DiffPlan {
  totalSlices: number;
  unmatched: string[];
  slices: DiffPlanSlice[];
}
