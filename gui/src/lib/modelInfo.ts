import type { ModelFormat, ModelInfo, TensorStat } from "./types";

/** Validate + parse `stats --json` stdout (a JSON array of WeightStats). */
export function parseStatsJson(text: string): TensorStat[] {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new Error("stats output was not valid JSON");
  }
  if (!Array.isArray(raw)) {
    throw new Error("stats output was not a JSON array");
  }
  const out: TensorStat[] = [];
  for (const row of raw) {
    const r = row as Record<string, unknown>;
    if (
      typeof r?.tensor !== "string" ||
      !Array.isArray(r?.shape) ||
      typeof r?.dtype !== "string" ||
      typeof r?.count !== "number"
    ) {
      throw new Error("stats output row missing tensor/shape/dtype/count");
    }
    out.push({
      tensor: r.tensor,
      shape: r.shape.map((n) => Number(n)),
      dtype: r.dtype,
      count: r.count,
      mean: Number(r.mean ?? 0),
      std: Number(r.std ?? 0),
      min: Number(r.min ?? 0),
      max: Number(r.max ?? 0),
      sparsity_zero: Number(r.sparsity_zero ?? 0),
      mean_abs: Number(r.mean_abs ?? 0),
    });
  }
  return out;
}

export function pathName(p: string): string {
  const parts = p.split(/[\\/]/).filter(Boolean);
  return parts.length ? parts[parts.length - 1] : p;
}

export function dirName(p: string): string {
  const idx = Math.max(p.lastIndexOf("\\"), p.lastIndexOf("/"));
  return idx > 0 ? p.slice(0, idx) : p;
}

export function detectFormat(p: string): ModelFormat {
  const lower = p.toLowerCase();
  if (lower.endsWith(".gguf")) return "GGUF";
  if (lower.endsWith(".safetensors")) return "Safetensors";
  return "Unknown";
}

/** Coarse architecture guess from tensor names (display hint only). */
export function guessArch(stats: TensorStat[]): string {
  const names = stats.map((s) => s.tensor);
  if (names.some((n) => n.includes("mlp.experts") || n.includes("ffn_gate_inp"))) {
    return "MoE (expert MLPs)";
  }
  if (names.some((n) => n.startsWith("model.layers."))) return "Llama-family dense";
  if (names.some((n) => n.includes("layers."))) return "Transformer decoder";
  return "Unknown";
}

/** True when any dtype looks like a quantized GGUF storage type. */
export function hasQuantizedDtypes(dtypes: string[]): boolean {
  return dtypes.some(
    (d) => /^(Q|IQ)\d/i.test(d) || /_K(_|$)/.test(d) || /^Q[0-9]/i.test(d),
  );
}

export function buildModelInfo(
  path: string,
  sizeBytes: number,
  stats: TensorStat[],
): ModelInfo {
  return {
    path,
    name: pathName(path),
    sizeBytes,
    format: detectFormat(path),
    archGuess: guessArch(stats),
    stats,
    dtypes: [...new Set(stats.map((s) => s.dtype))].sort(),
  };
}

export function formatBytes(n: number): string {
  if (!Number.isFinite(n) || n < 0) return "—";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let v = n;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i += 1;
  }
  return `${v.toFixed(i === 0 ? 0 : 2)} ${units[i]}`;
}
