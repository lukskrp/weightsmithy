import { describe, expect, it } from "vitest";
import {
  buildModelInfo,
  detectFormat,
  formatBytes,
  guessArch,
  hasQuantizedDtypes,
  parseStatsJson,
} from "../src/lib/modelInfo";
import type { TensorStat } from "../src/lib/types";

function stat(tensor: string, dtype = "F16"): TensorStat {
  return {
    tensor,
    shape: [2, 3],
    dtype,
    count: 6,
    mean: 0,
    std: 1,
    min: -1,
    max: 1,
    sparsity_zero: 0,
    mean_abs: 0.5,
  };
}

describe("parseStatsJson", () => {
  it("parses a stats --json array", () => {
    const text = JSON.stringify([
      {
        tensor: "model.layers.0.self_attn.q_proj.weight",
        shape: [8, 8],
        dtype: "F16",
        count: 64,
        mean: 0.1,
        std: 0.2,
        min: -1,
        max: 1,
        sparsity_zero: 0,
        mean_abs: 0.3,
      },
    ]);
    const rows = parseStatsJson(text);
    expect(rows).toHaveLength(1);
    expect(rows[0].tensor).toContain("q_proj");
    expect(rows[0].shape).toEqual([8, 8]);
  });

  it("rejects non-JSON and malformed rows", () => {
    expect(() => parseStatsJson("not json")).toThrow();
    expect(() => parseStatsJson("{}")).toThrow();
    expect(() => parseStatsJson('[{"tensor":1}]')).toThrow();
  });
});

describe("format + arch detection", () => {
  it("detectFormat by extension", () => {
    expect(detectFormat("C:\\models\\m.gguf")).toBe("GGUF");
    expect(detectFormat("/m/model.safetensors")).toBe("Safetensors");
    expect(detectFormat("/m/model.bin")).toBe("Unknown");
  });

  it("guessArch: MoE, Llama-family, unknown", () => {
    expect(guessArch([stat("model.layers.0.mlp.experts.0.up_proj.weight")])).toBe("MoE (expert MLPs)");
    expect(guessArch([stat("model.layers.0.self_attn.q_proj.weight")])).toBe("Llama-family dense");
    expect(guessArch([stat("encoder.layer.0.weight")])).toBe("Unknown");
  });

  it("hasQuantizedDtypes recognizes Q/K types only", () => {
    expect(hasQuantizedDtypes(["Q4_K", "F32"])).toBe(true);
    expect(hasQuantizedDtypes(["Q8_0"])).toBe(true);
    expect(hasQuantizedDtypes(["F16", "BF16", "F32"])).toBe(false);
  });

  it("buildModelInfo dedupes dtypes and keeps path parts", () => {
    const info = buildModelInfo("C:\\models\\base.gguf", 2048, [
      stat("a.weight", "Q4_K"),
      stat("b.weight", "Q4_K"),
      stat("c.weight", "F32"),
    ]);
    expect(info.name).toBe("base.gguf");
    expect(info.format).toBe("GGUF");
    expect(info.dtypes).toEqual(["F32", "Q4_K"]);
  });
});

describe("formatBytes", () => {
  it("formats units", () => {
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(1536)).toBe("1.50 KB");
    expect(formatBytes(2 * 1024 ** 3)).toBe("2.00 GB");
  });
});
