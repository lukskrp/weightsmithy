import { hasQuantizedDtypes } from "./modelInfo";
import type { CompatReport, ModelInfo } from "./types";

function shapeEq(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

/**
 * P1 compatibility pre-check: tensor-name overlap + shape agreement
 * between base and tuned. This mirrors what `diff-recipe` will refuse
 * on, caught early with plain-language guidance.
 */
export function compareModels(base: ModelInfo, tuned: ModelInfo): CompatReport {
  const baseMap = new Map(base.stats.map((s) => [s.tensor, s]));
  const tunedMap = new Map(tuned.stats.map((s) => [s.tensor, s]));

  const onlyBase: string[] = [];
  const onlyTuned: string[] = [];
  const shapeMismatch: string[] = [];
  let shared = 0;

  for (const [name, bs] of baseMap) {
    const ts = tunedMap.get(name);
    if (!ts) {
      onlyBase.push(name);
    } else if (!shapeEq(bs.shape, ts.shape)) {
      shapeMismatch.push(name);
      shared += 1;
    } else {
      shared += 1;
    }
  }
  for (const name of tunedMap.keys()) {
    if (!baseMap.has(name)) onlyTuned.push(name);
  }
  onlyBase.sort();
  onlyTuned.sort();
  shapeMismatch.sort();

  const warnings: string[] = [];
  if (shared === 0) {
    warnings.push(
      "No shared tensor names between base and tuned — these files do not describe the same model architecture.",
    );
  }
  if (shapeMismatch.length > 0) {
    warnings.push(
      `${shapeMismatch.length} shared tensor(s) have different shapes in base vs tuned (e.g. ${shapeMismatch[0]}). ` +
        "Recipe extraction cannot proceed until the shapes match.",
    );
  }
  if (onlyBase.length > 0 || onlyTuned.length > 0) {
    warnings.push(
      `${onlyBase.length} tensor(s) exist only in base, ${onlyTuned.length} only in tuned. ` +
        "Those tensors stay unpatched (or are ignored) in the recipe.",
    );
  }
  if (hasQuantizedDtypes(tuned.dtypes)) {
    warnings.push(
      "The tuned file stores quantized weights — its delta vs. base includes quantization noise, " +
        "so the extracted recipe will be approximate. Extracting from an F16/BF16 tuned file (or importing the original LoRA) is exact.",
    );
  }
  if (base.format !== tuned.format) {
    warnings.push(
      `Mixed formats (${base.format} base, ${tuned.format} tuned) are supported by the extractor.`,
    );
  }

  let verdict: CompatReport["verdict"];
  if (shared === 0 || shapeMismatch.length > 0) verdict = "incompatible";
  else if (warnings.length > 0) verdict = "warn";
  else verdict = "ok";

  return { verdict, shared, onlyBase, onlyTuned, shapeMismatch, warnings };
}
