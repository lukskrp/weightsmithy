import { describe, expect, it } from "vitest";
import { parseCliEvent } from "../src/lib/cliEvents";

describe("parseCliEvent", () => {
  it("parses progress events", () => {
    const ev = parseCliEvent('{"type":"progress","done":3,"total":10,"label":"model.layers.1.mlp.down_proj.weight"}');
    expect(ev).toEqual({
      kind: "progress",
      done: 3,
      total: 10,
      label: "model.layers.1.mlp.down_proj.weight",
    });
  });

  it("parses refused and unmatched events", () => {
    expect(parseCliEvent('{"type":"refused","tensor":"a.weight","reason":"rank"}')).toEqual({
      kind: "refused",
      tensor: "a.weight",
      reason: "rank",
    });
    expect(parseCliEvent('{"type":"unmatched","tensor":"b.weight"}')).toEqual({
      kind: "unmatched",
      tensor: "b.weight",
    });
  });

  it("parses done events with summary fields", () => {
    expect(parseCliEvent('{"type":"done"}')).toEqual({ kind: "done" });
    expect(
      parseCliEvent(
        '{"type":"done","passed":true,"refused":0,"unmatched":1,"patches":12,"bytes_est":4096}',
      ),
    ).toEqual({
      kind: "done",
      passed: true,
      refused: 0,
      unmatched: 1,
      patches: 12,
      bytesEst: 4096,
    });
  });

  it("falls back to log for plain text and malformed JSON", () => {
    expect(parseCliEvent("diff-recipe: 12 slices")).toEqual({
      kind: "log",
      stream: "stderr",
      line: "diff-recipe: 12 slices",
    });
    expect(parseCliEvent("{not json", "stdout")).toEqual({
      kind: "log",
      stream: "stdout",
      line: "{not json",
    });
    expect(parseCliEvent('{"type":"mystery"}')).toEqual({
      kind: "log",
      stream: "stderr",
      line: '{"type":"mystery"}',
    });
  });
});
