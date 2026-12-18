/**
 * Parser for the CLI's `--progress` JSONL event stream (stderr).
 * Expected event shapes (forward-compatible: unknown types → log):
 *   {"type":"progress","done":N,"total":M,"label":"tensor name"}
 *   {"type":"refused","tensor":"...","reason":"..."}
 *   {"type":"unmatched","tensor":"..."}
 *   {"type":"done"}
 * Any non-JSON line becomes a plain log entry.
 */
export type CliEvent =
  | { kind: "progress"; done: number; total: number; label?: string }
  | { kind: "refused"; tensor: string; reason?: string }
  | { kind: "unmatched"; tensor: string }
  | {
      kind: "done";
      passed?: boolean;
      refused?: number;
      unmatched?: number;
      patches?: number;
      bytesEst?: number;
    }
  | { kind: "log"; stream: "stdout" | "stderr"; line: string };

export function parseCliEvent(line: string, stream: "stdout" | "stderr" = "stderr"): CliEvent {
  const trimmed = line.trim();
  if (trimmed.startsWith("{")) {
    try {
      const obj = JSON.parse(trimmed) as Record<string, unknown>;
      switch (obj.type) {
        case "progress": {
          const done = Number(obj.done ?? 0);
          const total = Number(obj.total ?? 0);
          return {
            kind: "progress",
            done,
            total,
            label: typeof obj.label === "string" ? obj.label : undefined,
          };
        }
        case "refused":
          return {
            kind: "refused",
            tensor: String(obj.tensor ?? "(unknown tensor)"),
            reason: typeof obj.reason === "string" ? obj.reason : undefined,
          };
        case "unmatched":
          return { kind: "unmatched", tensor: String(obj.tensor ?? "(unknown tensor)") };
        case "done":
          return {
            kind: "done",
            passed: typeof obj.passed === "boolean" ? obj.passed : undefined,
            refused: typeof obj.refused === "number" ? obj.refused : undefined,
            unmatched: typeof obj.unmatched === "number" ? obj.unmatched : undefined,
            patches: typeof obj.patches === "number" ? obj.patches : undefined,
            bytesEst: typeof obj.bytes_est === "number" ? obj.bytes_est : undefined,
          };
        default:
          break;
      }
    } catch {
      // fall through to plain log
    }
  }
  return { kind: "log", stream, line };
}
