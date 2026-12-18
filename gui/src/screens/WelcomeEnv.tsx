import { useCallback, useEffect, useRef, useState } from "react";
import { cliRun, diskFree, isTauri } from "../lib/tauri";
import { formatBytes } from "../lib/modelInfo";
import { useWizard } from "../store";

/** Step 1: environment probe — sidecar binary, platform, disk space. */
export function WelcomeEnv() {
  const env = useWizard((s) => s.env);
  const envChecked = useWizard((s) => s.envChecked);
  const setEnv = useWizard((s) => s.setEnv);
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
          <div className="card-title">GPU acceleration</div>
          <div className="status">Optional</div>
          <div className="card-note">
            CPU extraction works everywhere. A CUDA sidecar download for faster
            test-generation arrives in a later phase.
          </div>
          <button type="button" disabled>
            Download CUDA sidecar (later phase)
          </button>
        </div>
      </div>

      <button type="button" className="btn-secondary" onClick={() => void check()} disabled={checking}>
        Re-check environment
      </button>
    </div>
  );
}
