import { buildVerifyArgs } from "../lib/prove";
import { effectiveSettings } from "../lib/settings";
import { cliRun } from "../lib/tauri";
import { formatBytes } from "../lib/modelInfo";
import { useWizard } from "../store";

/** Step 6: verify the extracted recipe against the frozen base. */
export function Verify() {
  const base = useWizard((s) => s.base);
  const tuned = useWizard((s) => s.tuned);
  const settings = useWizard((s) => s.settings);
  const job = useWizard((s) => s.job);
  const verify = useWizard((s) => s.verify);
  const setVerify = useWizard((s) => s.setVerify);

  const eff = effectiveSettings(settings, tuned);
  const extracted = job.status === "done";
  const canRun = !!base && extracted && verify.status !== "running";

  const run = async () => {
    if (!base) return;
    setVerify({ status: "running", passed: null, output: "" });
    try {
      const r = await cliRun(
        buildVerifyArgs({
          basePath: base.path,
          modePath: eff.outPath,
          maxBytesText: verify.maxBytesText,
          requireFidelity: verify.requireFidelity,
        }),
      );
      const output = [r.stdout, r.stderr].filter(Boolean).join("\n").trim();
      setVerify({ status: "done", passed: r.code === 0, output });
    } catch (e) {
      setVerify({ status: "error", passed: false, output: String(e) });
    }
  };

  return (
    <div>
      <h2>Verify recipe</h2>
      <p className="lede">
        Checks the recipe binds to this exact base (sha256), stays within
        size/delta budgets, and — optionally — carries a passing fidelity
        report. Nothing is modified.
      </p>

      <div className="card">
        <dl className="info-grid">
          <dt>Base</dt>
          <dd className="mono">{base ? `${base.name} (${formatBytes(base.sizeBytes)})` : "—"}</dd>
          <dt>Recipe</dt>
          <dd className="mono">{eff.outPath}</dd>
          <dt>Extraction</dt>
          <dd>
            {extracted
              ? job.passed === false
                ? "done with refusals (recipe still written)"
                : "done"
              : "not run yet — go back to Run extraction"}
          </dd>
        </dl>
      </div>

      <div className="card">
        <div className="field">
          <label htmlFor="verify-max-bytes">Max recipe size (bytes, optional)</label>
          <input
            id="verify-max-bytes"
            className="text-input number-input"
            type="text"
            inputMode="numeric"
            value={verify.maxBytesText}
            placeholder="100000000 (default)"
            onChange={(e) => setVerify({ maxBytesText: e.target.value })}
          />
        </div>
        <label className="check-row">
          <input
            type="checkbox"
            checked={verify.requireFidelity}
            onChange={(e) => setVerify({ requireFidelity: e.target.checked })}
          />
          Require an attached passing fidelity report
          <span className="field-hint">(run fidelity with “attach” first)</span>
        </label>
      </div>

      <div className="run-actions">
        <button
          type="button"
          className="btn-primary"
          disabled={!canRun}
          onClick={() => void run()}
        >
          {verify.status === "running" ? "Verifying…" : "Run verify"}
        </button>
      </div>

      {verify.passed === true && (
        <div className="banner banner-ok" role="status">
          ✓ Verify passed — the recipe is bound to this base and within budgets.
        </div>
      )}
      {verify.passed === false && verify.status !== "running" && (
        <div className="banner banner-bad" role="alert">
          ✗ Verify failed — see the report below.
        </div>
      )}
      {verify.output && <pre className="output-pre">{verify.output}</pre>}
    </div>
  );
}
