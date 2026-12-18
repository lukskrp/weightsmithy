import { describe, expect, it } from "vitest";
import {
  buildDiffRecipeArgs,
  defaultOutPath,
  defaultRecipeName,
  effectiveSettings,
  parseDiffPlan,
  validateSettings,
} from "../src/lib/settings";
import type { ModelInfo } from "../src/lib/types";

function tuned(path: string): ModelInfo {
  return {
    path,
    name: path.split(/[\\/]/).pop() ?? path,
    sizeBytes: 1000,
    format: path.endsWith(".gguf") ? "GGUF" : "Safetensors",
    archGuess: "test",
    stats: [],
    dtypes: ["F16"],
  };
}

const EMPTY = { recipeName: "", outPath: "", maxRelErr: 0.05, maxRank: 8 };

describe("defaultRecipeName / defaultOutPath", () => {
  it("derives sanitized names from tuned stems", () => {
    expect(defaultRecipeName(null)).toBe("recipe");
    expect(defaultRecipeName(tuned("F:\\models\\My Tuned Model.safetensors"))).toBe("My-Tuned-Model");
    expect(defaultRecipeName(tuned("/m/model.Q4_K_M.gguf"))).toBe("model.Q4_K_M");
  });

  it("joins output path with the tuned file's separator", () => {
    expect(defaultOutPath("F:\\models\\tuned.safetensors", "tuned")).toBe(
      "F:\\models\\tuned.ws.json",
    );
    expect(defaultOutPath("/home/u/models/tuned.gguf", "tuned")).toBe(
      "/home/u/models/tuned.ws.json",
    );
  });
});

describe("effectiveSettings + validateSettings", () => {
  it("fills derived defaults when empty", () => {
    const t = tuned("F:\\models\\tuned.safetensors");
    const eff = effectiveSettings(EMPTY, t);
    expect(eff.name).toBe("tuned");
    expect(eff.outPath).toBe("F:\\models\\tuned.ws.json");
    expect(validateSettings(eff)).toEqual([]);
  });

  it("explicit values win over derived defaults", () => {
    const t = tuned("F:\\models\\tuned.safetensors");
    const eff = effectiveSettings(
      { recipeName: "mine", outPath: "D:\\out\\mine.json", maxRelErr: 0.1, maxRank: 4 },
      t,
    );
    expect(eff).toEqual({
      name: "mine",
      outPath: "D:\\out\\mine.json",
      maxRelErr: 0.1,
      maxRank: 4,
    });
  });

  it("validateSettings flags bad tolerance/rank/name", () => {
    expect(validateSettings({ name: "", outPath: "x", maxRelErr: 0.05, maxRank: 8 }).length).toBe(1);
    expect(validateSettings({ name: "n", outPath: "x", maxRelErr: 0, maxRank: 8 }).length).toBe(1);
    expect(validateSettings({ name: "n", outPath: "x", maxRelErr: 2, maxRank: 8 }).length).toBe(1);
    expect(validateSettings({ name: "n", outPath: "x", maxRelErr: 0.05, maxRank: 0 }).length).toBe(1);
  });
});

describe("buildDiffRecipeArgs", () => {
  it("builds full-run argv with progress and positional out last", () => {
    const args = buildDiffRecipeArgs({
      basePath: "b.safetensors",
      tunedPath: "t.safetensors",
      name: "r",
      out: "r.ws.json",
      maxRelErr: 0.05,
      maxRank: 8,
      progress: true,
    });
    expect(args[0]).toBe("diff-recipe");
    expect(args).toContain("--progress");
    expect(args).toContain("--max-rel-err");
    expect(args[args.length - 1]).toBe("r.ws.json");
  });

  it("dry-run flag swaps progress for --dry-run", () => {
    const args = buildDiffRecipeArgs({
      basePath: "b",
      tunedPath: "t",
      name: "r",
      out: "r.ws.json",
      maxRelErr: 0.1,
      maxRank: 4,
      dryRun: true,
    });
    expect(args).toContain("--dry-run");
    expect(args).not.toContain("--progress");
  });
});

describe("parseDiffPlan", () => {
  it("parses a dry-run plan", () => {
    const text = JSON.stringify({
      total_slices: 2,
      unmatched: ["x.weight: only in tuned"],
      slices: [
        {
          patch_name: "model.layers.0.self_attn.q_proj.weight",
          group: "model.layers.0.self_attn.q_proj.weight",
          base_tensor: "model.layers.0.self_attn.q_proj.weight",
          tuned_tensor: "model.layers.0.self_attn.q_proj.weight",
          out: 8,
          inn: 8,
          experts: 1,
          base_dtype: "F16",
          tuned_dtype: "F16",
        },
      ],
    });
    const plan = parseDiffPlan(text);
    expect(plan.totalSlices).toBe(2);
    expect(plan.unmatched).toEqual(["x.weight: only in tuned"]);
    expect(plan.slices[0].patchName).toContain("q_proj");
    expect(plan.slices[0].out).toBe(8);
  });

  it("rejects malformed plans", () => {
    expect(() => parseDiffPlan("nope")).toThrow();
    expect(() => parseDiffPlan("{}")).toThrow();
    expect(() => parseDiffPlan('{"total_slices":1,"slices":[{}]}')).toThrow();
  });
});
