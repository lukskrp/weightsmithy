import { formatBytes } from "../lib/modelInfo";
import { useWizard } from "../store";

/** Step 4 placeholder — extraction settings land in P2. */
export function PlaceholderNext() {
  const base = useWizard((s) => s.base);
  const tuned = useWizard((s) => s.tuned);
  const compat = useWizard((s) => s.compat);

  return (
    <div>
      <h2>Extraction</h2>
      <p className="lede">
        Tolerance/rank settings, dry-run plan preview, and the extraction run
        itself arrive in the next phase (P2). Your model pair is already
        validated:
      </p>
      <div className="card">
        <dl className="info-grid">
          <dt>Base</dt>
          <dd className="mono">{base ? `${base.name} (${formatBytes(base.sizeBytes)})` : "—"}</dd>
          <dt>Tuned</dt>
          <dd className="mono">{tuned ? `${tuned.name} (${formatBytes(tuned.sizeBytes)})` : "—"}</dd>
          <dt>Shared tensors</dt>
          <dd>{compat ? String(compat.shared) : "—"}</dd>
          <dt>Verdict</dt>
          <dd>{compat ? compat.verdict : "—"}</dd>
        </dl>
      </div>
    </div>
  );
}
