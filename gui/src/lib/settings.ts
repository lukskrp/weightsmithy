import { dirName, pathName } from "./modelInfo";
import type { DiffPlan, ExtractionSettings, ModelInfo } from "./types";

export function joinPath(dir: string, file: string): string {
  const sep = dir.includes("\\") ? "\\" : "/";
  return dir.endsWith(sep) || dir.endsWith("/") || dir.endsWith("\\")
    ? `${dir}${file}`
    : `${dir}${sep}${file}`;
}

/** Default recipe (mode) name derived from the tuned file stem, sanitized. */
export function defaultRecipeName(tuned: ModelInfo | null): string {
  if (!tuned) return "recipe";
  const stem = tuned.name
    .replace(/\.(safetensors|gguf)$/i, "")
    .replace(/[^A-Za-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return stem || "recipe";
}

/** Default output path: `<tuned dir>/<recipe name>.ws.json`. */
export function defaultOutPath(tunedPath: string, recipeName: string): string {
  return joinPath(dirName(tunedPath), `${recipeName}.ws.json`);
}

export interface EffectiveSettings {
  name: string;
  outPath: string;
  maxRelErr: number;
  maxRank: number;
}

/** Fill empty name/path from tuned-derived defaults. */
export function effectiveSettings(
  settings: ExtractionSettings,
  tuned: ModelInfo | null,
): EffectiveSettings {
  const name = settings.recipeName.trim() || defaultRecipeName(tuned);
  const outPath =
    settings.outPath.trim() ||
    (tuned ? defaultOutPath(tuned.path, name) : `${name}.ws.json`);
  return {
    name,
    outPath,
    maxRelErr: settings.maxRelErr,
    maxRank: settings.maxRank,
  };
}

/** Validation errors for the effective settings (empty = valid). */
export function validateSettings(eff: EffectiveSettings): string[] {
  const errors: string[] = [];
  if (!eff.name.trim()) errors.push("Recipe name is required.");
  if (!eff.outPath.trim()) errors.push("Output path is required.");
  if (!Number.isFinite(eff.maxRelErr) || eff.maxRelErr <= 0) {
    errors.push("Tolerance must be a positive number.");
  } else if (eff.maxRelErr > 1) {
    errors.push("Tolerance must be at most 1.");
  }
  if (!Number.isInteger(eff.maxRank) || eff.maxRank < 1) {
    errors.push("Max rank must be a positive integer.");
  }
  return errors;
}

export interface DiffRecipeArgsInput {
  basePath: string;
  tunedPath: string;
  name: string;
  out: string;
  maxRelErr: number;
  maxRank: number;
  progress?: boolean;
  dryRun?: boolean;
}

/** CLI argv for diff-recipe. Note: `out` is a positional argument (last). */
export function buildDiffRecipeArgs(i: DiffRecipeArgsInput): string[] {
  const args = [
    "diff-recipe",
    "--base", i.basePath,
    "--tuned", i.tunedPath,
    "--name", i.name,
    "--max-rel-err", String(i.maxRelErr),
    "--max-rank", String(i.maxRank),
  ];
  if (i.progress) args.push("--progress");
  if (i.dryRun) args.push("--dry-run");
  args.push(i.out);
  return args;
}

/** Parse `diff-recipe --dry-run` stdout into a DiffPlan. */
export function parseDiffPlan(text: string): DiffPlan {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new Error("dry-run output was not valid JSON");
  }
  const obj = raw as Record<string, unknown>;
  if (!Array.isArray(obj?.slices) || typeof obj?.total_slices !== "number") {
    throw new Error("dry-run output missing slices/total_slices");
  }
  const slices = (obj.slices as Record<string, unknown>[]).map((s) => {
    if (typeof s?.patch_name !== "string") {
      throw new Error("dry-run slice missing patch_name");
    }
    return {
      patchName: s.patch_name,
      group: typeof s.group === "string" ? s.group : s.patch_name,
      baseTensor: typeof s.base_tensor === "string" ? s.base_tensor : "",
      tunedTensor: typeof s.tuned_tensor === "string" ? s.tuned_tensor : "",
      out: Number(s.out ?? 0),
      inn: Number(s.inn ?? 0),
      experts: Number(s.experts ?? 1),
      baseDtype: typeof s.base_dtype === "string" ? s.base_dtype : "",
      tunedDtype: typeof s.tuned_dtype === "string" ? s.tuned_dtype : "",
    };
  });
  return {
    totalSlices: obj.total_slices,
    unmatched: Array.isArray(obj.unmatched)
      ? (obj.unmatched as unknown[]).map(String)
      : [],
    slices,
  };
}

export { pathName };
