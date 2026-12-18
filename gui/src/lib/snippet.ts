import { backendFor } from "./prove";
import { effectiveSettings } from "./settings";
import type { ExtractionSettings, ModelInfo } from "./types";

export interface CandlePathsLike {
  configPath: string;
  tokenizerPath: string;
}

export interface FinishSnippetInput {
  base: ModelInfo | null;
  tuned: ModelInfo | null;
  settings: ExtractionSettings;
  candlePaths: CandlePathsLike;
}

/**
 * Copy-paste inference snippets for the finished wizard: run the frozen
 * base with the extracted recipe applied. Windows paths use raw strings
 * in the Python variant so backslashes need no escaping.
 */
export function buildFinishSnippet(i: FinishSnippetInput): { python: string; cli: string } {
  const eff = effectiveSettings(i.settings, i.tuned);
  const basePath = i.base?.path ?? "<base model file>";
  const backend = backendFor(i.base);

  if (backend === "llama") {
    return {
      python: [
        "import weightsmithy as ws",
        "",
        "ws.generate_real(",
        `    r"${basePath}",`,
        `    "Write a haiku about the sea:",`,
        `    backend="llama",`,
        `    modes=[r"${eff.outPath}"],`,
        `    n_gpu_layers=99,  # GPU offload (needs the +llama.cuda wheel)`,
        ")",
      ].join("\n"),
      cli: [
        "weightsmithy generate-real \\",
        `  --backend llama \\`,
        `  --model "${basePath}" \\`,
        `  --modes "${eff.outPath}" \\`,
        `  --prompt "Write a haiku about the sea:" --max-tokens 40`,
      ].join("\n"),
    };
  }

  const cfg = i.candlePaths.configPath || "<config.json>";
  const tok = i.candlePaths.tokenizerPath || "<tokenizer.json>";
  return {
    python: [
      "import weightsmithy as ws",
      "",
      "ws.generate_real(",
      `    r"${basePath}",`,
      `    "Write a haiku about the sea:",`,
      `    config=r"${cfg}",`,
      `    tokenizer=r"${tok}",`,
      `    modes=[r"${eff.outPath}"],`,
      ")",
    ].join("\n"),
    cli: [
      "weightsmithy generate-real \\",
      `  --config "${cfg}" \\`,
      `  --tokenizer "${tok}" \\`,
      `  --model "${basePath}" \\`,
      `  --modes "${eff.outPath}" \\`,
      `  --prompt "Write a haiku about the sea:" --max-tokens 40`,
    ].join("\n"),
  };
}
