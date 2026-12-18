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

export interface CliRunResult {
  code: number | null;
  stdout: string;
  stderr: string;
}

/** Run the sidecar to completion; non-zero exits are data (see CliRunResult). */
export async function cliRun(args: string[], binPath?: string): Promise<CliRunResult> {
  requireTauri();
  return invoke<CliRunResult>("cli_run", { args, binPath: binPath ?? null });
}

/** Like cliRun but resolves with stdout and throws on non-zero exit. */
export async function cliRunText(args: string[], binPath?: string): Promise<string> {
  const r = await cliRun(args, binPath);
  if (r.code !== 0) {
    throw new Error((r.stderr || r.stdout).trim() || `weightsmithy exited with code ${r.code}`);
  }
  return r.stdout;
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
  binPath?: string,
): Promise<number> {
  requireTauri();
  const channel = new Channel<StreamLine>();
  channel.onmessage = onLine;
  return invoke<number>("cli_stream", { args, onLine: channel, binPath: binPath ?? null });
}

export interface DownloadProgress {
  received: number;
  total: number;
}

/**
 * Download the CUDA sidecar zip from `url`, extract it under the app-data
 * cuda-sidecar directory, and resolve with the extracted CLI binary path.
 */
export async function downloadCudaSidecar(
  url: string,
  onProgress: (p: DownloadProgress) => void,
): Promise<string> {
  requireTauri();
  const channel = new Channel<string>();
  channel.onmessage = (msg) => {
    try {
      const p = JSON.parse(msg) as DownloadProgress;
      onProgress({ received: Number(p.received ?? 0), total: Number(p.total ?? 0) });
    } catch {
      // ignore malformed progress payloads
    }
  };
  return invoke<string>("download_cuda_sidecar", { url, onProgress: channel });
}

/** Default release-asset URL for this platform's CUDA sidecar zip. */
export async function defaultCudaUrl(): Promise<string> {
  requireTauri();
  return invoke<string>("default_cuda_url");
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

/** Whether a path exists. */
export async function fileExists(path: string): Promise<boolean> {
  requireTauri();
  return invoke<boolean>("file_exists", { path });
}

/** Move a file (rename, copy+remove fallback across volumes). */
export async function moveFile(src: string, dst: string): Promise<void> {
  requireTauri();
  await invoke("move_file", { src, dst });
}

/** Send a file to the OS Recycle Bin / Trash (recoverable). */
export async function trashFile(path: string): Promise<void> {
  requireTauri();
  await invoke("trash_file", { path });
}

/** Native save dialog for the recipe file; null when cancelled / not in Tauri. */
export async function pickSavePath(defaultPath?: string): Promise<string | null> {
  if (!isTauri()) return null;
  const { save } = await import("@tauri-apps/plugin-dialog");
  const picked = await save({
    defaultPath,
    filters: [{ name: "WeightSmithy recipe", extensions: ["json"] }],
  });
  return typeof picked === "string" ? picked : null;
}

/** Native open dialog for files with the given extensions; null when cancelled. */
export async function pickFile(extensions: string[]): Promise<string | null> {
  if (!isTauri()) return null;
  const { open } = await import("@tauri-apps/plugin-dialog");
  const picked = await open({
    multiple: false,
    directory: false,
    filters: [{ name: "Files", extensions }],
  });
  return typeof picked === "string" ? picked : null;
}

/** Native open dialog for one model file; null when cancelled / not in Tauri. */
export async function pickModelFile(): Promise<string | null> {
  return pickFile(["safetensors", "gguf"]);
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
