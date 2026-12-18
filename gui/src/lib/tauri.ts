import { Channel, invoke } from "@tauri-apps/api/core";
import { getCurrentWebview } from "@tauri-apps/api/webview";

/** True when running inside the Tauri desktop shell (vs browser preview/tests). */
export function isTauri(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

function requireTauri(): void {
  if (!isTauri()) {
    throw new Error("This feature needs the desktop app (browser preview is display-only).");
  }
}

/** Run the sidecar CLI to completion; resolves with stdout, throws with stderr on failure. */
export async function cliRun(args: string[]): Promise<string> {
  requireTauri();
  return invoke<string>("cli_run", { args });
}

export interface StreamLine {
  stream: string; // "stdout" | "stderr"
  line: string;
}

/**
 * Run the sidecar streaming output lines to `onLine` as they arrive.
 * Resolves with the exit code. Use `jobCancel()` to terminate early.
 */
export async function cliStream(
  args: string[],
  onLine: (l: StreamLine) => void,
): Promise<number> {
  requireTauri();
  const channel = new Channel<StreamLine>();
  channel.onmessage = onLine;
  return invoke<number>("cli_stream", { args, onLine: channel });
}

/** Terminate the currently streaming sidecar job (if any). */
export async function jobCancel(): Promise<void> {
  requireTauri();
  await invoke("job_cancel");
}

/** Free bytes on the volume containing `path` (empty path = current dir). */
export async function diskFree(path: string): Promise<number> {
  requireTauri();
  return invoke<number>("disk_free", { path });
}

/** File size in bytes. */
export async function fileSize(path: string): Promise<number> {
  requireTauri();
  return invoke<number>("file_size", { path });
}

/** Native open dialog for one model file; null when cancelled / not in Tauri. */
export async function pickModelFile(): Promise<string | null> {
  if (!isTauri()) return null;
  const { open } = await import("@tauri-apps/plugin-dialog");
  const picked = await open({
    multiple: false,
    directory: false,
    filters: [{ name: "Model weights", extensions: ["safetensors", "gguf"] }],
  });
  return typeof picked === "string" ? picked : null;
}

/** Subscribe to webview drag-drop events; returns an unsubscribe function. */
export function onFilesDropped(handler: (paths: string[]) => void): () => void {
  if (!isTauri()) return () => {};
  let unlisten: (() => void) | undefined;
  let disposed = false;
  getCurrentWebview()
    .onDragDropEvent((event) => {
      if (event.payload.type === "drop") handler(event.payload.paths);
    })
    .then((fn) => {
      if (disposed) fn();
      else unlisten = fn;
    })
    .catch(() => {});
  return () => {
    disposed = true;
    unlisten?.();
  };
}
