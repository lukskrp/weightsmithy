import { CandlePathsFields } from "../components/CandlePathsFields";
import { backendFor, buildGenerateArgs, charPrefix, parseGeneration, tokenAgreement } from "../lib/prove";
import { effectiveSettings } from "../lib/settings";
import { cliRun } from "../lib/tauri";
import { cudaBinPath, useWizard } from "../store";
import type { GenResult } from "../lib/types";

/** Step 8: side-by-side test generation, pristine base vs. base+recipe. */
export function TestGen() {
  const base = useWizard((s) => s.base);
  const tuned = useWizard((s) => s.tuned);
  const settings = useWizard((s) => s.settings);
  const job = useWizard((s) => s.job);
  const testgen = useWizard((s) => s.testgen);
  const setTestgen = useWizard((s) => s.setTestgen);
  const candlePaths = useWizard((s) => s.candlePaths);
  const setCandlePaths = useWizard((s) => s.setCandlePaths);
  const cuda = useWizard((s) => s.cuda);

  const backend = backendFor(base);
  const cudaBin = cudaBinPath({ cuda });
  const eff = effectiveSettings(settings, tuned);
  const extracted = job.status === "done";
  const candleMissing =
    backend === "candle" &&
    (!candlePaths.configPath.trim() || !candlePaths.tokenizerPath.trim());
  const busy = testgen.running !== null;

  const runOne = async (kind: "base" | "patched"): Promise<GenResult | null> => {
    if (!base) return null;
    setTestgen({ running: kind, error: null });
    try {
      const r = await cliRun(
        buildGenerateArgs({
          basePath: base.path,
          backend,
          prompt: testgen.prompt,
          modes: kind === "patched" ? [eff.outPath] : undefined,
          maxTokens: testgen.maxTokens,
          temperature: testgen.temperature,
          configPath: candlePaths.configPath || undefined,
          tokenizerPath: candlePaths.tokenizerPath || undefined,
        }),
        backend === "llama" ? cudaBin : undefined,
      );
      if (r.code !== 0) {
        throw new Error((r.stderr || r.stdout).trim() || `weightsmithy exited with code ${r.code}`);
      }
      const out = parseGeneration(r.stdout);
      if (!out) {
        throw new Error(`Could not parse generation output:\n${r.stdout.slice(0, 400)}`);
      }
      setTestgen(kind === "base" ? { baseOut: out } : { patchedOut: out });
      return out;
    } catch (e) {
      setTestgen({ error: String(e) });
      return null;
    } finally {
      setTestgen({ running: null });
    }
  };

  const runBoth = async () => {
    await runOne("base");
    await runOne("patched");
  };

  const { baseOut, patchedOut } = testgen;
  const agreement =
    baseOut && patchedOut ? tokenAgreement(baseOut.tokens, patchedOut.tokens) : null;
  const divergence =
    baseOut && patchedOut ? charPrefix(baseOut.text, patchedOut.text) : null;

  return (
    <div>
      <h2>Test generation</h2>
      <p className="lede">
        Generate with the pristine base and with base+recipe side by side.
        Identical output means the recipe captures the fine-tune; divergence
        shows you exactly where it kicks in.
      </p>

      <div className="card">
        <div className="field">
          <label htmlFor="testgen-prompt">Prompt</label>
          <input
            id="testgen-prompt"
            className="text-input"
            type="text"
            value={testgen.prompt}
            onChange={(e) => setTestgen({ prompt: e.target.value })}
          />
        </div>
        <div className="field-row">
          <div className="field">
            <label htmlFor="testgen-max-tokens">Max tokens</label>
            <input
              id="testgen-max-tokens"
              className="text-input number-input"
              type="number"
              min={1}
              value={testgen.maxTokens}
              onChange={(e) => setTestgen({ maxTokens: Number(e.target.value) })}
            />
          </div>
          <div className="field">
            <label htmlFor="testgen-temp">Temperature (0 = greedy)</label>
            <input
              id="testgen-temp"
              className="text-input number-input"
              type="number"
              min={0}
              step={0.1}
              value={testgen.temperature}
              onChange={(e) => setTestgen({ temperature: Number(e.target.value) })}
            />
          </div>
          <span className="badge">backend: {backend}</span>
          {backend === "llama" && cudaBin && (
            <span className="badge badge-ok">CUDA sidecar</span>
          )}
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
          The candle backend needs config.json + tokenizer.json for a
          safetensors base.
        </div>
      )}
      {!extracted && (
        <div className="banner banner-warn">
          Extract a recipe first (previous steps) to enable “with recipe”
          generation.
        </div>
      )}
      {testgen.error && (
        <div className="banner banner-bad" role="alert">{testgen.error}</div>
      )}

      <div className="run-actions">
        <button
          type="button"
          disabled={!base || busy || candleMissing}
          onClick={() => void runOne("base")}
        >
          {testgen.running === "base" ? "Generating base…" : "Generate base"}
        </button>
        <button
          type="button"
          disabled={!base || busy || !extracted || candleMissing}
          onClick={() => void runOne("patched")}
        >
          {testgen.running === "patched" ? "Generating patched…" : "Generate with recipe"}
        </button>
        <button
          type="button"
          className="btn-primary"
          disabled={!base || busy || !extracted || candleMissing}
          onClick={() => void runBoth()}
        >
          Generate both
        </button>
      </div>

      {agreement && divergence !== null && (
        <div className="banner banner-ok" role="status">
          Token-prefix agreement {(agreement.fraction * 100).toFixed(1)}% (
          {agreement.prefix} tokens identical) · text diverges at character{" "}
          {divergence}
          {agreement.fraction === 1 ? " — outputs are identical." : "."}
        </div>
      )}

      <div className="gen-grid">
        <div className="card gen-card">
          <div className="card-title">
            Base {baseOut && <span className="badge badge-soft">{baseOut.tokens.length} tokens</span>}
          </div>
          <pre className="gen-output">{baseOut?.text || "—"}</pre>
        </div>
        <div className="card gen-card">
          <div className="card-title">
            Base + recipe{" "}
            {patchedOut && (
              <span className="badge badge-soft">{patchedOut.tokens.length} tokens</span>
            )}
          </div>
          <pre className="gen-output">{patchedOut?.text || "—"}</pre>
        </div>
      </div>
    </div>
  );
}
