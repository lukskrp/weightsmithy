import { describe, expect, it } from "vitest";
import { buildFinishSnippet } from "../src/lib/snippet";
import type { ModelInfo } from "../src/lib/types";

function model(path: string, format: ModelInfo["format"]): ModelInfo {
  return {
    path,
    name: path.split(/[\\/]/).pop() ?? path,
    sizeBytes: 1000,
    format,
    archGuess: "test",
    stats: [],
    dtypes: [],
  };
}

const SETTINGS = { recipeName: "", outPath: "", maxRelErr: 0.05, maxRank: 8 };

describe("buildFinishSnippet llama (GGUF base)", () => {
  const s = buildFinishSnippet({
    base: model("F:\\models\\base-q4.gguf", "GGUF"),
    tuned: model("F:\\models\\tuned-q4.gguf", "GGUF"),
    settings: SETTINGS,
    candlePaths: { configPath: "", tokenizerPath: "" },
  });

  it("python snippet uses llama backend, derived recipe path, GPU layers", () => {
    expect(s.python).toContain("import weightsmithy as ws");
    expect(s.python).toContain('r"F:\\models\\base-q4.gguf"');
    expect(s.python).toContain('backend="llama"');
    expect(s.python).toContain('modes=[r"F:\\models\\tuned-q4.ws.json"]');
    expect(s.python).toContain("n_gpu_layers=99");
  });

  it("cli snippet uses --backend llama and --modes", () => {
    expect(s.cli).toContain("--backend llama");
    expect(s.cli).toContain('--modes "F:\\models\\tuned-q4.ws.json"');
    expect(s.cli).toContain("generate-real");
  });
});

describe("buildFinishSnippet candle (safetensors base)", () => {
  it("includes config/tokenizer when set", () => {
    const s = buildFinishSnippet({
      base: model("F:\\models\\model.safetensors", "Safetensors"),
      tuned: model("F:\\models\\tuned.safetensors", "Safetensors"),
      settings: SETTINGS,
      candlePaths: { configPath: "F:\\models\\config.json", tokenizerPath: "F:\\models\\tokenizer.json" },
    });
    expect(s.python).toContain('config=r"F:\\models\\config.json"');
    expect(s.python).toContain('tokenizer=r"F:\\models\\tokenizer.json"');
    expect(s.cli).toContain('--config "F:\\models\\config.json"');
  });

  it("falls back to placeholders when candle paths are empty", () => {
    const s = buildFinishSnippet({
      base: model("F:\\models\\model.safetensors", "Safetensors"),
      tuned: null,
      settings: SETTINGS,
      candlePaths: { configPath: "", tokenizerPath: "" },
    });
    expect(s.python).toContain('r"<config.json>"');
    expect(s.cli).toContain('"<tokenizer.json>"');
  });

  it("honors an explicit output path from settings", () => {
    const s = buildFinishSnippet({
      base: model("/m/base.gguf", "GGUF"),
      tuned: model("/m/tuned.gguf", "GGUF"),
      settings: { ...SETTINGS, outPath: "/recipes/mine.ws.json" },
      candlePaths: { configPath: "", tokenizerPath: "" },
    });
    expect(s.python).toContain('modes=[r"/recipes/mine.ws.json"]');
  });
});
