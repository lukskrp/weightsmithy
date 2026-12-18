import { useRef } from "react";
import { LogPane } from "../components/LogPane";
import { ProgressCard } from "../components/ProgressCard";
import { parseCliEvent } from "../lib/cliEvents";
import { formatBytes } from "../lib/modelInfo";
import {
  buildDiffRecipeArgs,
  effectiveSettings,
  validateSettings,
} from "../lib/settings";
import { cliStream, jobCancel } from "../lib/tauri";
import { useWizard } from "../store";

/** Step 5: run recipe extraction with live progress, cancel, and refusal guidance. */
export function ExtractRun() {
  const base = useWizard((s) => s.base);
  const tuned = useWizard((s) => s.tuned);
  const compat = useWizard((s) => s.compat);
  const settings = useWizard((s) => s.settings);
  const job = useWizard((s) => s.job);
  const setJob = useWizard((s) => s.setJob);
  const applyEvent = useWizard((s) => s.applyEvent);
  const appendJobLine = useWizard((s) => s.appendJobLine);
  const resetJob = useWizard((s) => s.resetJob);
  const setSettings = useWizard((s) => s.setSettings);
  const goTo = useWizard((s) => s.goTo);

  const cancelledRef = useRef(false);
  const eff = effectiveSettings(settings, tuned);
  const errors = validateSettings(eff);
  const running = job.status === "running";
  const canStart =
    !!base && !!tuned && compat?.verdict !== "incompatible" && errors.length === 0 && !running;

  const start = async () => {
    if (!base || !tuned) return;
    cancelledRef.current = false;
    resetJob();
    setJob({ status: "running" });
    const args = buildDiffRecipeArgs({
      basePath: base.path,
      tunedPath: tuned.path,
      name: eff.name,
      out: eff.outPath,
      maxRelErr: eff.maxRelErr,
      maxRank: eff.maxRank,
      progress: true,
    });
    try {
      const code = await cliStream(args, ({ stream, line }) => {
        applyEvent(parseCliEvent(line, stream === "stderr" ? "stderr" : "stdout"));
      });
      if (cancelledRef.current) {
        appendJobLine("Cancelled by user — no recipe was written.");
        setJob({ status: "error" });
        return;
      }
      const j = useWizard.getState().job;
      // The CLI writes the mode even when some tensors are refused/unmatched;
      // `done.passed` distinguishes clean vs. partial completion.
      setJob({ status: j.passed === null && code !== 0 ? "error" : "done" });
    } catch (e) {
      if (!cancelledRef.current) appendJobLine(String(e));
      setJob({ status: "error" });
    }
  };

  const cancel = async () => {
    cancelledRef.current = true;
    try {
      await jobCancel();
    } catch {
      // child already gone
    }
  };

  const loosenAndRetry = () => {
    const nextTol = Math.min(0.5, Number((eff.maxRelErr * 2).toFixed(4)));
    setSettings({ maxRelErr: nextTol });
    goTo("extract");
  };

  return (
    <div>
      <h2>Run extraction</h2>
      <p className="lede">
        Fits each tensor’s delta into the smallest patch meeting your
        tolerance. Large models can take minutes — progress streams per tensor.
      </p>

      <div className="card">
        <dl className="info-grid">
          <dt>Base</dt>
          <dd className="mono">{base ? `${base.name} (${formatBytes(base.sizeBytes)})` : "—"}</dd>
          <dt>Tuned</dt>
          <dd className="mono">{tuned ? `${tuned.name} (${formatBytes(tuned.sizeBytes)})` : "—"}</dd>
          <dt>Recipe</dt>
          <dd className="mono">{eff.outPath}</dd>
          <dt>Tolerance / max rank</dt>
          <dd>
            {eff.maxRelErr} / {eff.maxRank}
          </dd>
        </dl>
      </div>

      {errors.map((err) => (
        <div key={err} className="banner banner-bad">{err}</div>
      ))}

      <div className="run-actions">
        <button
          type="button"
          className="btn-primary"
          disabled={!canStart}
          onClick={() => void start()}
        >
          {running ? "Extracting…" : "Start extraction"}
        </button>
        {running && (
          <button type="button" className="btn-secondary" onClick={() => void cancel()}>
            Cancel
          </button>
        )}
      </div>

      {(running || job.total > 0) && (
        <ProgressCard done={job.done} total={job.total} label={job.label} />
      )}

      {job.status === "done" && job.passed === true && (
        <div className="banner banner-ok" role="status">
          ✓ Recipe extracted cleanly to <span className="mono">{eff.outPath}</span>
          {job.bytesEst != null && ` (est. ${formatBytes(job.bytesEst)})`}. Every tensor
          fit within tolerance — the verify step (P3) will double-check it against the base.
        </div>
      )}
      {job.status === "done" && job.passed === false && (
        <div className="banner banner-warn" role="status">
          Finished with {job.refused.length} refused and {job.unmatched.length} unmatched
          tensor(s). The recipe file was still written for inspection at{" "}
          <span className="mono">{eff.outPath}</span> — refused tensors are simply not
          patched. Loosen the tolerance to capture more, or continue and let
          verification judge the result.{" "}
          <button type="button" className="btn-link" onClick={loosenAndRetry}>
            Loosen tolerance (×2) and retry
          </button>
        </div>
      )}
      {job.status === "error" && (
        <div className="banner banner-bad" role="alert">
          Extraction did not complete — see the log below. Common causes: unreadable
          model files, or cancellation.
        </div>
      )}

      {job.refused.length > 0 && (
        <div className="card">
          <div className="card-title">Refused tensors ({job.refused.length})</div>
          <ul className="mono">
            {job.refused.slice(0, 10).map((t) => (
              <li key={t}>{t}</li>
            ))}
            {job.refused.length > 10 && <li>…and {job.refused.length - 10} more</li>}
          </ul>
        </div>
      )}
      {job.unmatched.length > 0 && (
        <div className="card">
          <div className="card-title">Unmatched tensors ({job.unmatched.length})</div>
          <ul className="mono">
            {job.unmatched.slice(0, 10).map((t) => (
              <li key={t}>{t}</li>
            ))}
            {job.unmatched.length > 10 && <li>…and {job.unmatched.length - 10} more</li>}
          </ul>
        </div>
      )}

      <LogPane lines={job.lines} />
    </div>
  );
}
