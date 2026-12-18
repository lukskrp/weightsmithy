import { CandlePathsFields } from "../components/CandlePathsFields";
import { LogPane } from "../components/LogPane";
import { backendFor, buildFidelityArgs, parseFidelityReport } from "../lib/prove";
import { effectiveSettings } from "../lib/settings";
import { cliStream } from "../lib/tauri";
import { cudaBinPath, useWizard } from "../store";

/** Step 7: measure behavior preservation (greedy agreement + ppl drift). */
export function Fidelity() {
  const base = useWizard((s) => s.base);
  const tuned = useWizard((s) => s.tuned);
  const settings = useWizard((s) => s.settings);
  const job = useWizard((s) => s.job);
  const fidelity = useWizard((s) => s.fidelity);
  const setFidelity = useWizard((s) => s.setFidelity);
  const appendFidelityLine = useWizard((s) => s.appendFidelityLine);
  const candlePaths = useWizard((s) => s.candlePaths);
  const setCandlePaths = useWizard((s) => s.setCandlePaths);
  const cuda = useWizard((s) => s.cuda);

  const backend = backendFor(base);
  const cudaBin = cudaBinPath({ cuda });
  const eff = effectiveSettings(settings, tuned);
  const prompts = fidelity.promptsText
    .split("\n")
    .map((p) => p.trim())
    .filter(Boolean);
  const running = fidelity.status === "running";
  const candleMissing =
    backend === "candle" &&
    (!candlePaths.configPath.trim() || !candlePaths.tokenizerPath.trim());
  const canRun =
    !!base && job.status === "done" && prompts.length > 0 && !candleMissing && !running;

  const run = async () => {
    if (!base) return;
    const stdoutLines: string[] = [];
    setFidelity({ status: "running", report: null, lines: [] });
    try {
      await cliStream(
        buildFidelityArgs({
          basePath: base.path,
          modePath: eff.outPath,
          backend,
          prompts,
          maxTokens: fidelity.maxTokens,
          attach: fidelity.attach,
          configPath: candlePaths.configPath || undefined,
          tokenizerPath: candlePaths.tokenizerPath || undefined,
        }),
        ({ stream, line }) => {
          appendFidelityLine(line);
          if (stream === "stdout") stdoutLines.push(line);
        },
        backend === "llama" ? cudaBin : undefined,
      );
      const report = parseFidelityReport(stdoutLines.join("\n"));
      setFidelity({ status: report ? "done" : "error", report });
    } catch (e) {
      appendFidelityLine(String(e));
      setFidelity({ status: "error", report: null });
    }
  };

  const report = fidelity.report;

  return (
    <div>
      <h2>Fidelity check</h2>
      <p className="lede">
        Measures how well the patched model preserves the base model’s
        behavior: greedy generation agreement on your prompts plus
        perplexity drift on a calibration text. Transformative edits
        (a persona LoRA, say) legitimately “fail” this preservation gate —
        that’s information, not necessarily a problem.
      </p>

      <div className="card">
        <div className="field-row">
          <span className="badge">backend: {backend}</span>
          {backend === "llama" && cudaBin && (
            <span className="badge badge-ok">CUDA sidecar</span>
          )}
          <span className="field-hint">
            Recipe: <span className="mono">{eff.outPath}</span>
          </span>
        </div>
        <div className="field">
          <label htmlFor="fidelity-prompts">Evaluation prompts (one per line)</label>
          <textarea
            id="fidelity-prompts"
            className="text-input mono"
            rows={3}
            value={fidelity.promptsText}
            onChange={(e) => setFidelity({ promptsText: e.target.value })}
          />
          <div className="field-hint">Avoid commas inside a prompt (CLI list separator).</div>
        </div>
        <div className="field-row">
          <div className="field">
            <label htmlFor="fidelity-max-tokens">Max tokens per prompt</label>
            <input
              id="fidelity-max-tokens"
              className="text-input number-input"
              type="number"
              min={1}
              value={fidelity.maxTokens}
              onChange={(e) => setFidelity({ maxTokens: Number(e.target.value) })}
            />
          </div>
          <label className="check-row">
            <input
              type="checkbox"
              checked={fidelity.attach}
              onChange={(e) => setFidelity({ attach: e.target.checked })}
            />
            Attach report to the recipe file
          </label>
        </div>
      </div>

      {backend === "candle" && (
        <CandlePathsFields
          paths={candlePaths}
          basePath={base?.path ?? null}
          onChange={setCandlePaths}
        />
      )}
      {candleMissing && (
        <div className="banner banner-warn">
          The candle backend needs config.json + tokenizer.json to run
          fidelity for a safetensors base.
        </div>
      )}

      <div className="run-actions">
        <button
          type="button"
          className="btn-primary"
          disabled={!canRun}
          onClick={() => void run()}
        >
          {running ? "Measuring…" : "Run fidelity"}
        </button>
      </div>

      {report && (
        <div className="card">
          <div className="card-title">
            Fidelity report{" "}
            {report.passed ? (
              <span className="badge badge-ok">PASSED</span>
            ) : (
              <span className="badge badge-bad">FAILED preservation</span>
            )}
          </div>
          <dl className="info-grid">
            <dt>Greedy agreement</dt>
            <dd>{report.agreement.toFixed(3)}</dd>
            <dt>Base perplexity</dt>
            <dd>{report.basePpl.toFixed(2)}</dd>
            <dt>Patched perplexity</dt>
            <dd>{report.patchedPpl.toFixed(2)}</dd>
            <dt>PPL drift</dt>
            <dd>
              {report.pplDeltaFrac >= 0 ? "+" : ""}
              {(report.pplDeltaFrac * 100).toFixed(1)}%
            </dd>
            <dt>Prompts</dt>
            <dd>{report.prompts}</dd>
            <dt>Backend</dt>
            <dd className="mono">
              {report.backend}
              {report.backendVersion ? ` ${report.backendVersion}` : ""}
              {report.ggufArchitecture ? ` · arch ${report.ggufArchitecture}` : ""}
            </dd>
          </dl>
        </div>
      )}
      {fidelity.status === "error" && !report && (
        <div className="banner banner-bad" role="alert">
          Fidelity run failed before producing a report — see the log.
        </div>
      )}

      <LogPane lines={fidelity.lines} />
    </div>
  );
}
