import { cliRunText } from "../lib/tauri";
import {
  buildDiffRecipeArgs,
  effectiveSettings,
  parseDiffPlan,
  validateSettings,
} from "../lib/settings";
import { formatBytes } from "../lib/modelInfo";
import { useWizard } from "../store";

/** Step 4: extraction settings + dry-run plan preview (no fitting yet). */
export function Settings() {
  const base = useWizard((s) => s.base);
  const tuned = useWizard((s) => s.tuned);
  const settings = useWizard((s) => s.settings);
  const setSettings = useWizard((s) => s.setSettings);
  const plan = useWizard((s) => s.plan);
  const planLoading = useWizard((s) => s.planLoading);
  const planError = useWizard((s) => s.planError);
  const setPlan = useWizard((s) => s.setPlan);
  const setPlanLoading = useWizard((s) => s.setPlanLoading);
  const setPlanError = useWizard((s) => s.setPlanError);

  const eff = effectiveSettings(settings, tuned);
  const errors = validateSettings(eff);
  const sliderTol = Math.min(0.5, Math.max(0.001, settings.maxRelErr || 0.001));

  const preview = async () => {
    if (!base || !tuned) return;
    setPlanLoading(true);
    setPlanError(null);
    try {
      const text = await cliRunText(
        buildDiffRecipeArgs({
          basePath: base.path,
          tunedPath: tuned.path,
          name: eff.name,
          out: eff.outPath,
          maxRelErr: eff.maxRelErr,
          maxRank: eff.maxRank,
          dryRun: true,
        }),
      );
      setPlan(parseDiffPlan(text));
    } catch (e) {
      setPlanError(String(e));
    } finally {
      setPlanLoading(false);
    }
  };

  return (
    <div>
      <h2>Extraction settings</h2>
      <p className="lede">
        The extractor measures <em>tuned − base</em> per tensor and fits the
        smallest representation (low-rank or sparse) meeting your tolerance.
        LoRA-origin fine-tunes fit exactly; the recipe is refused loudly
        where nothing small fits.
      </p>

      <div className="card">
        <div className="field">
          <label htmlFor="recipe-name">Recipe name</label>
          <input
            id="recipe-name"
            className="text-input"
            type="text"
            value={settings.recipeName}
            placeholder={eff.name}
            onChange={(e) => setSettings({ recipeName: e.target.value })}
          />
          <div className="field-hint">Leave empty to derive from the tuned file name.</div>
        </div>

        <div className="field">
          <label htmlFor="recipe-out">Output file</label>
          <input
            id="recipe-out"
            className="text-input mono"
            type="text"
            value={settings.outPath}
            placeholder={eff.outPath}
            onChange={(e) => setSettings({ outPath: e.target.value })}
          />
          <div className="field-hint">
            Default: {eff.outPath} (recipes are typically KBs–MBs)
          </div>
        </div>

        <div className="field">
          <label htmlFor="recipe-tol">Tolerance (max residual per tensor)</label>
          <div className="field-row">
            <input
              id="recipe-tol"
              className="text-input number-input"
              type="number"
              min={0.001}
              max={1}
              step={0.005}
              value={Number.isFinite(settings.maxRelErr) ? settings.maxRelErr : ""}
              onChange={(e) => setSettings({ maxRelErr: Number(e.target.value) })}
            />
            <input
              aria-label="Tolerance slider"
              type="range"
              min={0.001}
              max={0.5}
              step={0.005}
              value={sliderTol}
              onChange={(e) => setSettings({ maxRelErr: Number(e.target.value) })}
            />
          </div>
          <div className="field-hint">
            0.05 means each fit must capture the delta within 5% residual.
            Lower = larger, more faithful recipes; higher = smaller, lossier.
          </div>
        </div>

        <div className="field">
          <label htmlFor="recipe-rank">Max rank tried</label>
          <select
            id="recipe-rank"
            className="text-input number-input"
            value={settings.maxRank}
            onChange={(e) => setSettings({ maxRank: Number(e.target.value) })}
          >
            {[1, 2, 4, 8, 16, 32].map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
          <div className="field-hint">
            Low-rank candidates 1, 2, 4, 8 (up to this max) are tried per tensor.
          </div>
        </div>

        {errors.map((err) => (
          <div key={err} className="banner banner-bad">{err}</div>
        ))}
      </div>

      <button
        type="button"
        className="btn-secondary"
        disabled={!base || !tuned || errors.length > 0 || planLoading}
        onClick={() => void preview()}
      >
        {planLoading ? "Planning…" : "Preview plan (dry run)"}
      </button>
      <span className="field-hint inline-hint">
        {" "}
        Plans the slices without fitting any weights — usually seconds.
      </span>

      {planError && <div className="banner banner-bad">{planError}</div>}

      {plan && (
        <div className="card">
          <div className="card-title">
            Plan preview — {plan.totalSlices} slice{plan.totalSlices === 1 ? "" : "s"}
            {plan.unmatched.length > 0 && (
              <span className="badge badge-warn">{plan.unmatched.length} unmatched</span>
            )}
          </div>
          {plan.unmatched.length > 0 && (
            <div className="compat-list">
              <div className="compat-list-title">Unmatched tensors</div>
              <ul className="mono">
                {plan.unmatched.slice(0, 8).map((u) => (
                  <li key={u}>{u}</li>
                ))}
                {plan.unmatched.length > 8 && <li>…and {plan.unmatched.length - 8} more</li>}
              </ul>
            </div>
          )}
          <div className="compat-list">
            <div className="compat-list-title">First slices</div>
            <ul className="mono">
              {plan.slices.slice(0, 10).map((s) => (
                <li key={s.patchName}>
                  {s.patchName} ({s.out}×{s.inn}
                  {s.experts > 1 ? `, ${s.experts} experts` : ""})
                </li>
              ))}
              {plan.slices.length > 10 && <li>…and {plan.slices.length - 10} more</li>}
            </ul>
          </div>
          <div className="card-note">
            Estimated recipe size is known only after fitting (next step).
            Base: {base?.name} ({base ? formatBytes(base.sizeBytes) : "—"}) · Tuned:{" "}
            {tuned?.name} ({tuned ? formatBytes(tuned.sizeBytes) : "—"})
          </div>
        </div>
      )}
    </div>
  );
}
