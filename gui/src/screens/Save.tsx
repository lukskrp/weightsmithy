import { useEffect, useState } from "react";
import { formatBytes } from "../lib/modelInfo";
import { effectiveSettings } from "../lib/settings";
import { fileSize, moveFile, pickSavePath, trashFile } from "../lib/tauri";
import { useWizard } from "../store";

/** Step 9: confirm the recipe location, then reclaim space from the tuned file. */
export function Save() {
  const base = useWizard((s) => s.base);
  const tuned = useWizard((s) => s.tuned);
  const settings = useWizard((s) => s.settings);
  const setSettings = useWizard((s) => s.setSettings);
  const verify = useWizard((s) => s.verify);
  const fidelity = useWizard((s) => s.fidelity);
  const reclaim = useWizard((s) => s.reclaim);
  const setReclaim = useWizard((s) => s.setReclaim);

  const eff = effectiveSettings(settings, tuned);
  const [recipeSize, setRecipeSize] = useState<number | null>(null);
  const [recipeStatError, setRecipeStatError] = useState<string | null>(null);
  const [dest, setDest] = useState<string | null>(null);
  const [moving, setMoving] = useState(false);
  const [confirming, setConfirming] = useState(false);

  useEffect(() => {
    let alive = true;
    setRecipeSize(null);
    setRecipeStatError(null);
    fileSize(eff.outPath)
      .then((n) => {
        if (alive) setRecipeSize(n);
      })
      .catch((e) => {
        if (alive) setRecipeStatError(String(e));
      });
    return () => {
      alive = false;
    };
  }, [eff.outPath]);

  const verifyPassed = verify.passed === true;
  const canDelete =
    !!tuned && (verifyPassed || reclaim.override) && !reclaim.deleted && !reclaim.deleting;

  const chooseDest = async () => {
    const picked = await pickSavePath(eff.outPath);
    if (picked) setDest(picked);
  };

  const moveRecipe = async () => {
    if (!dest || dest === eff.outPath) return;
    setMoving(true);
    try {
      await moveFile(eff.outPath, dest);
      setSettings({ outPath: dest });
      setDest(null);
    } catch {
      // surfaced via recipe stat error on next render cycle
    } finally {
      setMoving(false);
    }
  };

  const doDelete = async () => {
    if (!tuned) return;
    setReclaim({ deleting: true, error: null });
    try {
      await trashFile(tuned.path);
      setReclaim({ deleted: true, deleting: false });
      setConfirming(false);
    } catch (e) {
      setReclaim({ deleting: false, error: String(e) });
    }
  };

  return (
    <div>
      <h2>Save recipe &amp; reclaim space</h2>
      <p className="lede">
        Your setup from now on is just the base file plus this small recipe.
        Confirm where the recipe lives, then move the big tuned file to the
        Recycle Bin to free its space.
      </p>

      <div className="card">
        <div className="card-title">Recipe file</div>
        <dl className="info-grid">
          <dt>Current path</dt>
          <dd className="mono">{eff.outPath}</dd>
          <dt>Size</dt>
          <dd>
            {recipeSize != null
              ? formatBytes(recipeSize)
              : recipeStatError
                ? "could not stat (desktop app required)"
                : "…"}
          </dd>
          <dt>Bound to base</dt>
          <dd className="mono">{base?.name ?? "—"}</dd>
        </dl>
        {dest && dest !== eff.outPath && (
          <div className="field-hint">
            New location: <span className="mono">{dest}</span>
          </div>
        )}
        <div className="run-actions">
          <button type="button" className="btn-secondary" onClick={() => void chooseDest()}>
            Choose destination…
          </button>
          <button
            type="button"
            className="btn-primary"
            disabled={!dest || dest === eff.outPath || moving}
            onClick={() => void moveRecipe()}
          >
            {moving ? "Moving…" : "Move recipe here"}
          </button>
        </div>
      </div>

      <div className="card">
        <div className="card-title">Tuned file — reclaim its space</div>
        <dl className="info-grid">
          <dt>File</dt>
          <dd className="mono">{tuned ? `${tuned.path} (${formatBytes(tuned.sizeBytes)})` : "—"}</dd>
          <dt>Verify gate</dt>
          <dd>
            {verifyPassed ? (
              <span className="status-ok">✓ Verify passed (step 6)</span>
            ) : (
              <span className="status-bad">✗ Verify has not passed</span>
            )}
          </dd>
          <dt>Fidelity</dt>
          <dd>
            {fidelity.report
              ? fidelity.report.passed
                ? `✓ passed preservation (agreement ${fidelity.report.agreement.toFixed(3)})`
                : `○ failed preservation gate (agreement ${fidelity.report.agreement.toFixed(3)}) — informative, not blocking`
              : "not run"}
          </dd>
        </dl>

        {!verifyPassed && (
          <label className="check-row" style={{ marginTop: 10 }}>
            <input
              type="checkbox"
              checked={reclaim.override}
              onChange={(e) => setReclaim({ override: e.target.checked })}
            />
            I understand the risk — delete anyway (override)
          </label>
        )}

        {!confirming && !reclaim.deleted && (
          <div className="run-actions">
            <button
              type="button"
              className="btn-primary"
              disabled={!canDelete}
              onClick={() => setConfirming(true)}
            >
              Move tuned file to Recycle Bin…
            </button>
            {!canDelete && !reclaim.deleting && (
              <span className="field-hint">
                Run Verify (step 6) and pass it — or tick the override above.
              </span>
            )}
          </div>
        )}

        {confirming && !reclaim.deleted && (
          <div className="banner banner-warn" role="alert">
            Move <span className="mono">{tuned?.name}</span> (
            {tuned ? formatBytes(tuned.sizeBytes) : "—"}) to the Recycle Bin?
            It stays recoverable there until you empty it.
            <div className="run-actions">
              <button
                type="button"
                className="btn-primary"
                disabled={reclaim.deleting}
                onClick={() => void doDelete()}
              >
                {reclaim.deleting ? "Moving…" : "Move to Recycle Bin"}
              </button>
              <button
                type="button"
                disabled={reclaim.deleting}
                onClick={() => setConfirming(false)}
              >
                Keep the file
              </button>
            </div>
          </div>
        )}

        {reclaim.deleted && tuned && (
          <div className="banner banner-ok" role="status">
            ✓ Tuned file moved to the Recycle Bin — freed{" "}
            {formatBytes(tuned.sizeBytes)}. Empty the Recycle Bin anytime to
            reclaim the space permanently.
          </div>
        )}
        {reclaim.error && (
          <div className="banner banner-bad" role="alert">
            Could not move the file: {reclaim.error}
          </div>
        )}
      </div>
    </div>
  );
}
