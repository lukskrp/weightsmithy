import { describe, expect, it } from "vitest";
import { compareModels } from "../src/lib/compat";
import type { ModelInfo, TensorStat } from "../src/lib/types";

function stat(tensor: string, shape: number[] = [2, 2], dtype = "F32"): TensorStat {
  return {
    tensor,
    shape,
    dtype,
    count: shape.reduce((a, b) => a * b, 1),
    mean: 0,
    std: 0,
    min: 0,
    max: 0,
    sparsity_zero: 0,
    mean_abs: 0,
  };
}

function info(path: string, stats: TensorStat[]): ModelInfo {
  return {
    path,
    name: path.split("/").pop() ?? path,
    sizeBytes: 1000,
    format: path.endsWith(".gguf") ? "GGUF" : "Safetensors",
    archGuess: "test",
    stats,
    dtypes: [...new Set(stats.map((s) => s.dtype))],
  };
}

describe("compareModels", () => {
  it("identical tensor sets -> ok", () => {
    const r = compareModels(
      info("/m/base.safetensors", [stat("a.weight"), stat("b.bias")]),
      info("/m/tuned.safetensors", [stat("a.weight"), stat("b.bias")]),
    );
    expect(r.verdict).toBe("ok");
    expect(r.shared).toBe(2);
    expect(r.warnings).toEqual([]);
  });

  it("extra/missing tensors -> warn with lists", () => {
    const r = compareModels(
      info("/m/base.safetensors", [stat("a.weight"), stat("only_base.weight")]),
      info("/m/tuned.safetensors", [stat("a.weight"), stat("only_tuned.weight")]),
    );
    expect(r.verdict).toBe("warn");
    expect(r.onlyBase).toEqual(["only_base.weight"]);
    expect(r.onlyTuned).toEqual(["only_tuned.weight"]);
  });

  it("shape mismatch on a shared tensor -> incompatible", () => {
    const r = compareModels(
      info("/m/base.safetensors", [stat("a.weight", [2, 2])]),
      info("/m/tuned.safetensors", [stat("a.weight", [4, 4])]),
    );
    expect(r.verdict).toBe("incompatible");
    expect(r.shapeMismatch).toEqual(["a.weight"]);
  });

  it("no shared names -> incompatible", () => {
    const r = compareModels(
      info("/m/base.safetensors", [stat("a.weight")]),
      info("/m/tuned.safetensors", [stat("z.weight")]),
    );
    expect(r.verdict).toBe("incompatible");
    expect(r.shared).toBe(0);
  });

  it("quantized tuned dtypes -> warning", () => {
    const r = compareModels(
      info("/m/base.safetensors", [stat("a.weight", [2, 2], "F16")]),
      info("/m/tuned.gguf", [stat("a.weight", [2, 2], "Q4_K")]),
    );
    expect(r.verdict).toBe("warn");
    expect(r.warnings.some((w) => w.includes("quantized"))).toBe(true);
    expect(r.warnings.some((w) => w.includes("Mixed formats"))).toBe(true);
  });
});
