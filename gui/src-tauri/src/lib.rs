// WeightSmithy Wizard backend: thin Tauri commands around the bundled
// `weightsmithy` CLI sidecar (spawn / stream / cancel) plus small fs probes.
// All heavy lifting stays in the CLI; this layer only brokers processes and
// forwards their output to the frontend as typed events.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

use serde::Serialize;
use tauri::ipc::Channel;
use tauri::{AppHandle, Manager, State};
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

/// Spawn target: an explicit binary path (e.g. downloaded CUDA sidecar)
/// when given, otherwise the bundled sidecar.
fn spawn_target(
    app: &AppHandle,
    bin_path: &Option<String>,
) -> Result<tauri_plugin_shell::process::Command, String> {
    match bin_path {
        Some(p) if !p.trim().is_empty() => Ok(app.shell().command(p.clone())),
        _ => sidecar(app),
    }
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
async fn cli_run(
    app: AppHandle,
    args: Vec<String>,
    bin_path: Option<String>,
) -> Result<CliRunResult, String> {
    let (mut rx, _child) = spawn_target(&app, &bin_path)?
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
    bin_path: Option<String>,
    on_line: Channel<StreamLine>,
    state: State<'_, JobState>,
) -> Result<i32, String> {
    let (mut rx, child) = spawn_target(&app, &bin_path)?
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

#[derive(Clone, Serialize)]
struct DownloadProgressWire {
    received: u64,
    total: u64,
}

fn unzip_to(zip_path: &std::path::Path, dest: &std::path::Path) -> Result<(), String> {
    let file = std::fs::File::open(zip_path).map_err(|e| e.to_string())?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| e.to_string())?;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| e.to_string())?;
        let Some(rel) = entry.enclosed_name().map(|p| p.to_path_buf()) else {
            continue;
        };
        let out = dest.join(rel);
        if entry.is_dir() {
            std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
            continue;
        }
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let mut out_file = std::fs::File::create(&out).map_err(|e| e.to_string())?;
        std::io::copy(&mut entry, &mut out_file).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn find_named_file(root: &std::path::Path, name: &str) -> Option<PathBuf> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let rd = match std::fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(_) => continue,
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.file_name().map(|n| n == name).unwrap_or(false) {
                return Some(p);
            }
        }
    }
    None
}

/// Download the CUDA sidecar zip, extract it under app-data/cuda-sidecar/,
/// and return the extracted CLI binary path. Progress is streamed to the
/// frontend as JSON strings {received,total} on the channel.
#[tauri::command]
async fn download_cuda_sidecar(
    app: AppHandle,
    url: String,
    on_progress: Channel<String>,
) -> Result<String, String> {
    let base = app.path().app_data_dir().map_err(|e| e.to_string())?;
    let dir = base.join("cuda-sidecar");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let zip_path = dir.join("download.zip");

    let client = reqwest::Client::new();
    let mut resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("download failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("download failed: HTTP {}", resp.status()));
    }
    let total = resp.content_length().unwrap_or(0);
    let mut file = std::fs::File::create(&zip_path).map_err(|e| e.to_string())?;
    let mut received: u64 = 0;
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("download interrupted: {e}"))?
    {
        file.write_all(&chunk).map_err(|e| e.to_string())?;
        received += chunk.len() as u64;
        let _ = on_progress.send(
            serde_json::to_string(&DownloadProgressWire { received, total })
                .unwrap_or_default(),
        );
    }
    drop(file);

    unzip_to(&zip_path, &dir)?;
    let exe_name = if cfg!(windows) {
        "weightsmithy.exe"
    } else {
        "weightsmithy"
    };
    find_named_file(&dir, exe_name)
        .map(|p| p.to_string_lossy().to_string())
        .ok_or_else(|| format!("downloaded archive contains no {exe_name}"))
}

/// Default download URL for this platform's CUDA sidecar release asset.
#[tauri::command]
async fn default_cuda_url() -> String {
    let triple = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => "x86_64-pc-windows-msvc",
        ("linux", "x86_64") => "x86_64-unknown-linux-gnu",
        ("macos", "aarch64") => "aarch64-apple-darwin",
        ("macos", "x86_64") => "x86_64-apple-darwin",
        _ => "unknown",
    };
    format!(
        "https://github.com/lukskrp/weightsmithy/releases/download/cuda-sidecar/weightsmithy-cuda-{triple}.zip"
    )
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
            trash_file,
            download_cuda_sidecar,
            default_cuda_url
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unzip_roundtrip() {
        let base = std::env::temp_dir().join(format!(
            "ws-wizard-unzip-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let zip_path = base.join("in.zip");
        {
            let f = std::fs::File::create(&zip_path).unwrap();
            let mut w = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            w.start_file("weightsmithy.exe", opts).unwrap();
            std::io::Write::write_all(&mut w, b"fake-exe").unwrap();
            w.start_file("bin/cublas64_12.dll", opts).unwrap();
            std::io::Write::write_all(&mut w, b"dll").unwrap();
            w.finish().unwrap();
        }
        let dest = base.join("out");
        unzip_to(&zip_path, &dest).unwrap();
        assert_eq!(
            std::fs::read(dest.join("weightsmithy.exe")).unwrap(),
            b"fake-exe"
        );
        assert!(dest.join("bin/cublas64_12.dll").exists());
        assert!(find_named_file(&dest, "weightsmithy.exe").is_some());
        let _ = std::fs::remove_dir_all(&base);
    }
}
