import { dirName } from "./modelInfo";
import { joinPath } from "./settings";
import type { FidelityReport, GenResult, ModelInfo } from "./types";

/**
 * Extract every balanced {...} JSON object from mixed CLI stdout
 * (e.g. an "attached fidelity report to …" line, a pretty-printed report,
 * then a PASSED line). Brace matching is string/escape aware.
 */
export function extractJsonObjects(text: string): Record<string, unknown>[] {
  const out: Record<string, unknown>[] = [];
  let i = 0;
  while (i < text.length) {
    if (text[i] !== "{") {
      i += 1;
      continue;
    }
    let depth = 0;
    let inStr = false;
    let esc = false;
    let j = i;
    for (; j < text.length; j += 1) {
      const c = text[j];
      if (inStr) {
        if (esc) esc = false;
        else if (c === "\\") esc = true;
        else if (c === '"') inStr = false;
      } else if (c === '"') {
        inStr = true;
      } else if (c === "{") {
        depth += 1;
      } else if (c === "}") {
        depth -= 1;
        if (depth === 0) break;
      }
    }
    if (depth !== 0) break;
    try {
      const parsed = JSON.parse(text.slice(i, j + 1)) as unknown;
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        out.push(parsed as Record<string, unknown>);
      }
    } catch {
      // not JSON — keep scanning from the next character
    }
    i = j + 1;
  }
  return out;
}

/** Find + normalize the FidelityReport JSON in mixed fidelity stdout. */
export function parseFidelityReport(text: string): FidelityReport | null {
  for (const obj of extractJsonObjects(text)) {
    if (typeof obj.agreement !== "number") continue;
    return {
      prompts: Number(obj.prompts ?? 0),
      agreement: obj.agreement,
      basePpl: Number(obj.base_ppl ?? 0),
      patchedPpl: Number(obj.patched_ppl ?? 0),
      pplDeltaFrac: Number(obj.ppl_delta_frac ?? 0),
      seed: Number(obj.seed ?? 0),
      passed: obj.passed === true,
      backend: typeof obj.backend === "string" ? obj.backend : "unknown",
      backendVersion:
        typeof obj.backend_version === "string" ? obj.backend_version : undefined,
      ggufArchitecture:
        typeof obj.gguf_architecture === "string" ? obj.gguf_architecture : undefined,
    };
  }
  return null;
}

/** Find + normalize a generate-real JSON result (text + tokens). */
export function parseGeneration(text: string): GenResult | null {
  const objs = extractJsonObjects(text);
  for (let k = objs.length - 1; k >= 0; k -= 1) {
    const obj = objs[k];
    if (typeof obj.text !== "string") continue;
    const tokens = Array.isArray(obj.tokens)
      ? (obj.tokens as unknown[]).map((t) =>
          typeof t === "string" ? t : (JSON.stringify(t) ?? String(t)),
        )
      : [];
    return { text: obj.text, tokens };
  }
  return null;
}

/** Common-prefix token agreement between two token lists. */
export function tokenAgreement(
  a: string[],
  b: string[],
): { prefix: number; fraction: number } {
  const max = Math.max(a.length, b.length);
  let prefix = 0;
  while (prefix < a.length && prefix < b.length && a[prefix] === b[prefix]) {
    prefix += 1;
  }
  return { prefix, fraction: max === 0 ? 1 : prefix / max };
}

/** Common-prefix length (chars) between two texts. */
export function charPrefix(a: string, b: string): number {
  const n = Math.min(a.length, b.length);
  let i = 0;
  while (i < n && a[i] === b[i]) i += 1;
  return i;
}

/** Backend selection mirroring the CLI: GGUF → llama, otherwise candle. */
export function backendFor(base: ModelInfo | null): "llama" | "candle" {
  return base?.format === "GGUF" ? "llama" : "candle";
}

/** Sibling-file guess next to the base model (config.json / tokenizer.json). */
export function siblingPath(basePath: string, filename: string): string {
  return joinPath(dirName(basePath), filename);
}

export interface VerifyArgsInput {
  basePath: string;
  modePath: string;
  maxBytesText: string;
  requireFidelity: boolean;
}

/** `verify <model> <mode>` argv (both positional). */
export function buildVerifyArgs(i: VerifyArgsInput): string[] {
  const args = ["verify", i.basePath, i.modePath];
  const mb = i.maxBytesText.trim();
  if (mb) args.push("--max-bytes", mb);
  if (i.requireFidelity) args.push("--require-fidelity");
  return args;
}

export interface FidelityArgsInput {
  basePath: string;
  modePath: string;
  backend: "llama" | "candle";
  prompts: string[];
  maxTokens: number;
  attach: boolean;
  configPath?: string;
  tokenizerPath?: string;
}

export function buildFidelityArgs(i: FidelityArgsInput): string[] {
  const args = [
    "fidelity",
    "--model", i.basePath,
    "--backend", i.backend,
    "--mode", i.modePath,
    "--prompts", i.prompts.join(","),
    "--max-tokens", String(i.maxTokens),
  ];
  if (i.attach) args.push("--attach");
  if (i.backend === "candle") {
    if (i.configPath) args.push("--config", i.configPath);
    if (i.tokenizerPath) args.push("--tokenizer", i.tokenizerPath);
  }
  return args;
}

export interface GenerateArgsInput {
  basePath: string;
  backend: "llama" | "candle";
  prompt: string;
  modes?: string[];
  maxTokens: number;
  temperature: number;
  configPath?: string;
  tokenizerPath?: string;
}

export function buildGenerateArgs(i: GenerateArgsInput): string[] {
  const args = [
    "generate-real",
    "--model", i.basePath,
    "--backend", i.backend,
    "--prompt", i.prompt,
    "--max-tokens", String(i.maxTokens),
  ];
  if (i.temperature > 0) args.push("--temperature", String(i.temperature));
  if (i.modes && i.modes.length > 0) args.push("--modes", i.modes.join(","));
  if (i.backend === "candle") {
    if (i.configPath) args.push("--config", i.configPath);
    if (i.tokenizerPath) args.push("--tokenizer", i.tokenizerPath);
  }
  return args;
}
