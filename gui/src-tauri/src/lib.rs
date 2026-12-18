// WeightSmithy Wizard backend: thin Tauri commands around the bundled
// `weightsmithy` CLI sidecar (spawn / stream / cancel) plus small fs probes.
// All heavy lifting stays in the CLI; this layer only brokers processes and
// forwards their output to the frontend as typed events.

use std::path::PathBuf;
use std::sync::Mutex;

use serde::Serialize;
use tauri::ipc::Channel;
use tauri::{AppHandle, State};
use tauri_plugin_shell::{
    process::{CommandChild, CommandEvent},
    ShellExt,
};

struct JobState(Mutex<Option<CommandChild>>);

#[derive(Clone, Serialize)]
struct StreamLine {
    stream: String,
    line: String,
}

fn sidecar(app: &AppHandle) -> Result<tauri_plugin_shell::process::Command, String> {
    app.shell()
        .sidecar("weightsmithy")
        .map_err(|e| format!("sidecar not available: {e}"))
}

#[derive(Clone, Serialize)]
struct CliRunResult {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

/// Run the CLI to completion and return {code, stdout, stderr}.
/// Non-zero exits are data, not errors (verify/fidelity report on stdout
/// before failing) — only spawn/stream failures are Err.
#[tauri::command]
async fn cli_run(app: AppHandle, args: Vec<String>) -> Result<CliRunResult, String> {
    let (mut rx, _child) = sidecar(&app)?
        .args(args)
        .spawn()
        .map_err(|e| format!("failed to spawn sidecar: {e}"))?;
    let mut out = String::new();
    let mut err = String::new();
    while let Some(event) = rx.recv().await {
        match event {
            CommandEvent::Stdout(bytes) => out.push_str(&String::from_utf8_lossy(&bytes)),
            CommandEvent::Stderr(bytes) => err.push_str(&String::from_utf8_lossy(&bytes)),
            CommandEvent::Terminated(payload) => {
                return Ok(CliRunResult {
                    code: payload.code,
                    stdout: out,
                    stderr: err,
                });
            }
            CommandEvent::Error(msg) => return Err(msg),
            _ => {}
        }
    }
    Err("sidecar stream ended unexpectedly".to_string())
}

/// Run the CLI streaming each output line to the frontend channel.
/// Resolves with the exit code. `job_cancel` terminates the child.
#[tauri::command]
async fn cli_stream(
    app: AppHandle,
    args: Vec<String>,
    on_line: Channel<StreamLine>,
    state: State<'_, JobState>,
) -> Result<i32, String> {
    let (mut rx, child) = sidecar(&app)?
        .args(args)
        .spawn()
        .map_err(|e| format!("failed to spawn sidecar: {e}"))?;
    *state.0.lock().map_err(|e| e.to_string())? = Some(child);

    let mut code: i32 = -1;
    while let Some(event) = rx.recv().await {
        match event {
            CommandEvent::Stdout(bytes) => {
                let _ = on_line.send(StreamLine {
                    stream: "stdout".to_string(),
                    line: String::from_utf8_lossy(&bytes)
                        .trim_end_matches(['\n', '\r'])
                        .to_string(),
                });
            }
            CommandEvent::Stderr(bytes) => {
                let _ = on_line.send(StreamLine {
                    stream: "stderr".to_string(),
                    line: String::from_utf8_lossy(&bytes)
                        .trim_end_matches(['\n', '\r'])
                        .to_string(),
                });
            }
            CommandEvent::Terminated(payload) => {
                code = payload.code.unwrap_or(-1);
                break;
            }
            CommandEvent::Error(msg) => {
                if let Ok(mut guard) = state.0.lock() {
                    *guard = None;
                }
                return Err(msg);
            }
            _ => {}
        }
    }
    if let Ok(mut guard) = state.0.lock() {
        *guard = None;
    }
    Ok(code)
}

/// Terminate the currently streaming sidecar job, if any.
#[tauri::command]
async fn job_cancel(state: State<'_, JobState>) -> Result<(), String> {
    let mut guard = state.0.lock().map_err(|e| e.to_string())?;
    if let Some(child) = guard.take() {
        child.kill().map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Free bytes on the volume containing `path` (empty = current directory).
#[tauri::command]
async fn disk_free(path: String) -> Result<u64, String> {
    let target: PathBuf = if path.is_empty() {
        std::env::current_dir().map_err(|e| e.to_string())?
    } else {
        PathBuf::from(path)
    };
    fs2::free_space(target).map_err(|e| e.to_string())
}

/// File size in bytes.
#[tauri::command]
async fn file_size(path: String) -> Result<u64, String> {
    std::fs::metadata(&path)
        .map(|m| m.len())
        .map_err(|e| format!("cannot stat {path}: {e}"))
}

/// Whether a path exists.
#[tauri::command]
async fn file_exists(path: String) -> Result<bool, String> {
    Ok(std::path::Path::new(&path).exists())
}

/// Move a file (rename, falling back to copy+remove across volumes).
#[tauri::command]
async fn move_file(src: String, dst: String) -> Result<(), String> {
    if src == dst {
        return Ok(());
    }
    std::fs::rename(&src, &dst)
        .or_else(|_| {
            std::fs::copy(&src, &dst).map(|_| ()).and_then(|_| std::fs::remove_file(&src))
        })
        .map_err(|e| format!("move {src} -> {dst}: {e}"))
}

/// Send a file to the OS Recycle Bin / Trash (recoverable).
#[tauri::command]
async fn trash_file(path: String) -> Result<(), String> {
    trash::delete(&path).map_err(|e| format!("trash {path}: {e}"))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_shell::init())
        .manage(JobState(Mutex::new(None)))
        .invoke_handler(tauri::generate_handler![
            cli_run,
            cli_stream,
            job_cancel,
            disk_free,
            file_size,
            file_exists,
            move_file,
            trash_file
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
