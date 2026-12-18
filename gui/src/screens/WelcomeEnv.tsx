import { useCallback, useEffect, useRef, useState } from "react";
import {
  cliRun,
  defaultCudaUrl,
  diskFree,
  downloadCudaSidecar,
  isTauri,
  trashFile,
} from "../lib/tauri";
import { ProgressCard } from "../components/ProgressCard";
import { dirName, formatBytes } from "../lib/modelInfo";
import { useWizard } from "../store";

/** Step 1: environment probe — sidecar binary, platform, disk space. */
export function WelcomeEnv() {
  const env = useWizard((s) => s.env);
  const envChecked = useWizard((s) => s.envChecked);
  const setEnv = useWizard((s) => s.setEnv);
  const cuda = useWizard((s) => s.cuda);
  const setCuda = useWizard((s) => s.setCuda);
  const [checking, setChecking] = useState(false);
  const started = useRef(false);

  const check = useCallback(async () => {
    setChecking(true);
    const tauri = isTauri();
    if (!tauri) {
      setEnv({
        isTauri: false,
        sidecarOk: false,
        platform: navigator.platform,
        diskFreeBytes: null,
      });
      setChecking(false);
      return;
    }
    let sidecarOk = false;
    let sidecarDetail: string | undefined;
    try {
      const help = await cliRun(["--help"]);
      sidecarOk = help.code === 0 && help.stdout.trim().length > 0;
      sidecarDetail = (help.stdout || help.stderr).split("\n")[0];
    } catch (e) {
      sidecarDetail = String(e);
    }
    let disk: number | null = null;
    try {
      disk = await diskFree("");
    } catch {
      disk = null;
    }
    setEnv({
      isTauri: true,
      sidecarOk,
      sidecarDetail,
      platform: navigator.platform,
      diskFreeBytes: disk,
    });
    setChecking(false);
  }, [setEnv]);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    void check();
  }, [check]);

  // Pre-fill the CUDA sidecar URL from the platform default once.
  useEffect(() => {
    if (!isTauri() || cuda.url) return;
    defaultCudaUrl()
      .then((url) => setCuda({ url }))
      .catch(() => {});
  }, [cuda.url, setCuda]);

  const download = async () => {
    setCuda({ downloading: true, error: null, progressReceived: 0, progressTotal: 0 });
    try {
      const p = await downloadCudaSidecar(cuda.url, (prog) =>
        setCuda({ progressReceived: prog.received, progressTotal: prog.total }),
      );
      setCuda({ installedPath: p, useCuda: true, downloading: false });
    } catch (e) {
      setCuda({ downloading: false, error: String(e) });
    }
  };

  const remove = async () => {
    if (!cuda.installedPath) return;
    try {
      await trashFile(dirName(cuda.installedPath));
    } catch {
      // best effort; state clears regardless
    }
    setCuda({ installedPath: "", useCuda: false, error: null });
  };

  return (
    <div>
      <h2>Environment check</h2>
      <p className="lede">
        WeightSmithy extracts a fine-tune “recipe” (a small patch file) from a
        base + tuned model pair, so you can delete the tuned file and keep
        only the base plus the recipe. Let’s verify your setup first.
      </p>

      {envChecked && env && !env.isTauri && (
        <div className="banner banner-warn" role="status">
          Browser preview — desktop features (file picking, extraction) need
          the installed app. You can still click through the wizard screens.
        </div>
      )}

      <div className="card-grid">
        <div className="card">
          <div className="card-title">Bundled engine (CLI sidecar)</div>
          {!envChecked || checking ? (
            <div className="status">Probing…</div>
          ) : env?.sidecarOk ? (
            <div className="status status-ok">✓ Found and responding</div>
          ) : (
            <div className="status status-bad">
              ✗ Not reachable
              {env?.sidecarDetail ? <div className="status-detail">{env.sidecarDetail}</div> : null}
            </div>
          )}
          <div className="card-note">Ships inside the installer — nothing to install.</div>
        </div>

        <div className="card">
          <div className="card-title">Platform</div>
          <div className="status">{env?.platform || navigator.platform}</div>
          <div className="card-note">
            Disk free here:{" "}
            {env?.diskFreeBytes != null ? formatBytes(env.diskFreeBytes) : "—"}
          </div>
        </div>

        <div className="card">
          <div className="card-title">GPU acceleration (optional CUDA sidecar)</div>
          {cuda.installedPath ? (
            <div className="status status-ok">✓ CUDA sidecar installed</div>
          ) : (
            <div className="status">Not downloaded — CPU engine bundled</div>
          )}
          {cuda.installedPath && (
            <div className="mono status-detail">{cuda.installedPath}</div>
          )}
          <div className="field" style={{ marginTop: 10 }}>
            <label htmlFor="cuda-url">Sidecar download URL</label>
            <input
              id="cuda-url"
              className="text-input mono"
              type="text"
              value={cuda.url}
              placeholder="https://…/weightsmithy-cuda-<target>.zip"
              onChange={(e) => setCuda({ url: e.target.value })}
            />
          </div>
          {cuda.downloading && (
            <ProgressCard
              done={cuda.progressReceived}
              total={cuda.progressTotal}
              label={
                cuda.progressTotal > 0
                  ? `${formatBytes(cuda.progressReceived)} of ${formatBytes(cuda.progressTotal)}`
                  : formatBytes(cuda.progressReceived)
              }
            />
          )}
          {cuda.error && <div className="banner banner-bad">{cuda.error}</div>}
          <div className="run-actions">
            <button
              type="button"
              disabled={cuda.downloading || !cuda.url.trim()}
              onClick={() => void download()}
            >
              {cuda.downloading ? "Downloading…" : "Download CUDA sidecar (~700 MB)"}
            </button>
            {cuda.installedPath && (
              <button type="button" disabled={cuda.downloading} onClick={() => void remove()}>
                Remove
              </button>
            )}
          </div>
          <label className="check-row">
            <input
              type="checkbox"
              checked={cuda.useCuda}
              disabled={!cuda.installedPath}
              onChange={(e) => setCuda({ useCuda: e.target.checked })}
            />
            Use CUDA sidecar for llama runs (fidelity + test generation)
          </label>
          <div className="card-note">
            Needs an NVIDIA GPU + recent driver. Extraction and verify always
            run on CPU; the download comes from this project’s GitHub releases.
          </div>
        </div>
      </div>

      <button type="button" className="btn-secondary" onClick={() => void check()} disabled={checking}>
        Re-check environment
      </button>
    </div>
  );
}
