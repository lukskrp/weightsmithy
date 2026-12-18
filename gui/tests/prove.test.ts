import { describe, expect, it } from "vitest";
import {
  backendFor,
  buildFidelityArgs,
  buildGenerateArgs,
  buildVerifyArgs,
  charPrefix,
  extractJsonObjects,
  parseFidelityReport,
  parseGeneration,
  siblingPath,
  tokenAgreement,
} from "../src/lib/prove";
import type { ModelInfo } from "../src/lib/types";

function model(path: string, format: ModelInfo["format"]): ModelInfo {
  return {
    path,
    name: "m",
    sizeBytes: 1,
    format,
    archGuess: "test",
    stats: [],
    dtypes: [],
  };
}

describe("extractJsonObjects", () => {
  it("extracts pretty JSON amid human lines", () => {
    const text = [
      "attached fidelity report to recipe.ws.json",
      JSON.stringify({ agreement: 0.81, passed: true }, null, 2),
      "fidelity PASSED for mode 'x'",
    ].join("\n");
    const objs = extractJsonObjects(text);
    expect(objs).toHaveLength(1);
    expect(objs[0].agreement).toBe(0.81);
  });

  it("handles braces inside strings and returns [] on garbage", () => {
    const objs = extractJsonObjects('noise {"text":"a } brace","tokens":[]} tail');
    expect(objs).toHaveLength(1);
    expect(objs[0].text).toBe("a } brace");
    expect(extractJsonObjects("no json here")).toEqual([]);
    expect(extractJsonObjects("{unclosed")).toEqual([]);
  });
});

describe("parseFidelityReport", () => {
  it("normalizes a fidelity report", () => {
    const text = JSON.stringify({
      prompts: 2,
      agreement: 0.781,
      base_ppl: 81.56,
      patched_ppl: 80.5,
      ppl_delta_frac: -0.013,
      seed: 42,
      passed: true,
      backend: "llama-cpp-2",
      backend_version: "0.6.0",
      gguf_architecture: "llama",
    });
    const r = parseFidelityReport(text);
    expect(r).not.toBeNull();
    expect(r?.agreement).toBeCloseTo(0.781);
    expect(r?.passed).toBe(true);
    expect(r?.ggufArchitecture).toBe("llama");
  });

  it("returns null without an agreement field", () => {
    expect(parseFidelityReport('{"hello":"world"}')).toBeNull();
    expect(parseFidelityReport("plain text")).toBeNull();
  });
});

describe("parseGeneration", () => {
  it("parses llama output (string tokens)", () => {
    const out = parseGeneration(
      JSON.stringify({ text: "\n\nhello sea", tokens: ["Write", " a", " haiku"] }),
    );
    expect(out?.text).toContain("hello sea");
    expect(out?.tokens).toEqual(["Write", " a", " haiku"]);
  });

  it("parses candle output (numeric token ids) and takes the last result object", () => {
    const text = [
      JSON.stringify({ text: "first", tokens: [1] }),
      JSON.stringify({ prompt: "p", text: "second", tokens: [1, 2, 3] }),
    ].join("\n");
    const out = parseGeneration(text);
    expect(out?.text).toBe("second");
    expect(out?.tokens).toEqual(["1", "2", "3"]);
  });
});

describe("agreement metrics", () => {
  it("tokenAgreement computes common-prefix fraction", () => {
    expect(tokenAgreement(["a", "b", "c"], ["a", "b", "c"])).toEqual({ prefix: 3, fraction: 1 });
    const r = tokenAgreement(["a", "b", "c", "d"], ["a", "x"]);
    expect(r.prefix).toBe(1);
    expect(r.fraction).toBeCloseTo(0.25);
    expect(tokenAgreement([], [])).toEqual({ prefix: 0, fraction: 1 });
  });

  it("charPrefix finds divergence point", () => {
    expect(charPrefix("hello sea", "hello sky")).toBe(7);
    expect(charPrefix("same", "same")).toBe(4);
    expect(charPrefix("", "abc")).toBe(0);
  });
});

describe("backendFor + siblingPath", () => {
  it("maps GGUF->llama, everything else->candle", () => {
    expect(backendFor(model("m.gguf", "GGUF"))).toBe("llama");
    expect(backendFor(model("m.safetensors", "Safetensors"))).toBe("candle");
    expect(backendFor(null)).toBe("candle");
  });

  it("siblingPath joins with the base path separator", () => {
    expect(siblingPath("F:\\models\\base.safetensors", "config.json")).toBe(
      "F:\\models\\config.json",
    );
    expect(siblingPath("/home/u/base.gguf", "tokenizer.json")).toBe(
      "/home/u/tokenizer.json",
    );
  });
});

describe("arg builders", () => {
  it("verify: positional pair + optional flags", () => {
    expect(buildVerifyArgs({ basePath: "b", modePath: "m", maxBytesText: "", requireFidelity: false })).toEqual([
      "verify", "b", "m",
    ]);
    expect(
      buildVerifyArgs({ basePath: "b", modePath: "m", maxBytesText: "1000", requireFidelity: true }),
    ).toEqual(["verify", "b", "m", "--max-bytes", "1000", "--require-fidelity"]);
  });

  it("fidelity: candle gets config/tokenizer/+attach, llama omits paths", () => {
    const candle = buildFidelityArgs({
      basePath: "b.safetensors",
      modePath: "r.ws.json",
      backend: "candle",
      prompts: ["p1", "p2"],
      maxTokens: 16,
      attach: true,
      configPath: "c.json",
      tokenizerPath: "t.json",
    });
    expect(candle).toContain("--config");
    expect(candle).toContain("--attach");
    expect(candle).toContain("p1,p2");

    const llama = buildFidelityArgs({
      basePath: "b.gguf",
      modePath: "r.ws.json",
      backend: "llama",
      prompts: ["p1"],
      maxTokens: 32,
      attach: false,
      configPath: "ignored.json",
      tokenizerPath: "ignored.json",
    });
    expect(llama).not.toContain("--config");
    expect(llama).not.toContain("--attach");
    expect(llama).toContain("--backend");
  });

  it("generate: modes comma-joined, temperature only when > 0", () => {
    const base = buildGenerateArgs({
      basePath: "b.gguf",
      backend: "llama",
      prompt: "hi",
      maxTokens: 40,
      temperature: 0,
    });
    expect(base).not.toContain("--temperature");
    expect(base).not.toContain("--modes");

    const patched = buildGenerateArgs({
      basePath: "b.gguf",
      backend: "llama",
      prompt: "hi",
      modes: ["a.ws.json", "b.ws.json"],
      maxTokens: 40,
      temperature: 0.7,
    });
    expect(patched).toContain("--modes");
    expect(patched).toContain("a.ws.json,b.ws.json");
    expect(patched).toContain("--temperature");
  });
});
