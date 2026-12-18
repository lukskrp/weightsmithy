import { useState } from "react";
import { formatBytes } from "../lib/modelInfo";
import { buildFinishSnippet } from "../lib/snippet";
import { effectiveSettings } from "../lib/settings";
import { useWizard } from "../store";

/** Step 10: recap checklist + copy-paste inference snippets. */
export function Finish() {
  const base = useWizard((s) => s.base);
  const tuned = useWizard((s) => s.tuned);
  const settings = useWizard((s) => s.settings);
  const job = useWizard((s) => s.job);
  const verify = useWizard((s) => s.verify);
  const fidelity = useWizard((s) => s.fidelity);
  const reclaim = useWizard((s) => s.reclaim);
  const candlePaths = useWizard((s) => s.candlePaths);

  const [copied, setCopied] = useState<"python" | "cli" | null>(null);
  const eff = effectiveSettings(settings, tuned);
  const snippet = buildFinishSnippet({ base, tuned, settings, candlePaths });

  const copy = async (kind: "python" | "cli", text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(kind);
      setTimeout(() => setCopied(null), 2000);
    } catch {
      // clipboard unavailable in this context
    }
  };

  const statusIcon = (ok: boolean | null) => (ok === null ? "○" : ok ? "✓" : "✗");

  return (
    <div>
      <h2>Done — base + recipe is your setup now</h2>
      <p className="lede">
        Keep the base model file and the recipe together. Apply the recipe
        whenever you run inference; delete the toasted tuned file whenever
        you empty the Recycle Bin.
      </p>

      <div className="card">
        <div className="card-title">Checklist</div>
        <dl className="info-grid">
          <dt>Extraction</dt>
          <dd>
            {statusIcon(job.status === "done" ? true : null)}{" "}
            {job.status === "done"
              ? job.passed === false
                ? "done with refusals (verify judged it)"
                : "clean"
              : "not run"}
          </dd>
          <dt>Verify</dt>
          <dd>
            {statusIcon(verify.passed)}{" "}
            {verify.passed === null ? "not run" : verify.passed ? "passed" : "failed"}
          </dd>
          <dt>Fidelity</dt>
          <dd>
            {statusIcon(fidelity.report ? fidelity.report.passed : null)}{" "}
            {fidelity.report
              ? `agreement ${fidelity.report.agreement.toFixed(3)}`
              : "not run"}
          </dd>
          <dt>Tuned file</dt>
          <dd>
            {reclaim.deleted
              ? `moved to Recycle Bin (freed ${tuned ? formatBytes(tuned.sizeBytes) : "—"})`
              : tuned
                ? `kept at ${tuned.path}`
                : "—"}
          </dd>
          <dt>Recipe</dt>
          <dd className="mono">{eff.outPath}</dd>
        </dl>
      </div>

      <div className="card">
        <div className="card-title">
          Run inference — Python{" "}
          <button
            type="button"
            className="btn-secondary"
            onClick={() => void copy("python", snippet.python)}
          >
            {copied === "python" ? "Copied ✓" : "Copy"}
          </button>
        </div>
        <pre className="output-pre">{snippet.python}</pre>
        <div className="field-hint">
          Needs the Python package: <span className="mono">pip install weightsmithy</span>{" "}
          (use the <span className="mono">+llama.cuda</span> wheel for GPU offload).
        </div>
      </div>

      <div className="card">
        <div className="card-title">
          Run inference — CLI{" "}
          <button
            type="button"
            className="btn-secondary"
            onClick={() => void copy("cli", snippet.cli)}
          >
            {copied === "cli" ? "Copied ✓" : "Copy"}
          </button>
        </div>
        <pre className="output-pre">{snippet.cli}</pre>
      </div>

      <div className="run-actions">
        <button
          type="button"
          className="btn-secondary"
          onClick={() => window.location.reload()}
        >
          Start over
        </button>
      </div>
    </div>
  );
}
