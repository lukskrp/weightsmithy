import { pickFile } from "../lib/tauri";
import { siblingPath } from "../lib/prove";
import type { CandlePaths } from "../store";

interface Props {
  paths: CandlePaths;
  basePath: string | null;
  onChange: (patch: Partial<CandlePaths>) => void;
}

/** config.json/tokenizer.json path fields for the candle backend. */
export function CandlePathsFields({ paths, basePath, onChange }: Props) {
  const browse = async (kind: "config" | "tokenizer") => {
    const picked = await pickFile(["json"]);
    if (!picked) return;
    onChange(kind === "config" ? { configPath: picked } : { tokenizerPath: picked });
  };

  const fillFromBase = () => {
    if (!basePath) return;
    onChange({
      configPath: siblingPath(basePath, "config.json"),
      tokenizerPath: siblingPath(basePath, "tokenizer.json"),
    });
  };

  return (
    <div className="card">
      <div className="card-title">Candle backend files</div>
      <div className="field">
        <label htmlFor="candle-config">config.json</label>
        <div className="field-row">
          <input
            id="candle-config"
            className="text-input mono"
            type="text"
            value={paths.configPath}
            placeholder="Path to the model's config.json"
            onChange={(e) => onChange({ configPath: e.target.value })}
          />
          <button type="button" onClick={() => void browse("config")}>Browse…</button>
        </div>
      </div>
      <div className="field">
        <label htmlFor="candle-tokenizer">tokenizer.json</label>
        <div className="field-row">
          <input
            id="candle-tokenizer"
            className="text-input mono"
            type="text"
            value={paths.tokenizerPath}
            placeholder="Path to the model's tokenizer.json"
            onChange={(e) => onChange({ tokenizerPath: e.target.value })}
          />
          <button type="button" onClick={() => void browse("tokenizer")}>Browse…</button>
        </div>
      </div>
      <button type="button" className="btn-secondary" disabled={!basePath} onClick={fillFromBase}>
        Fill from base model folder
      </button>
      <div className="field-hint">
        Safetensors bases need their config/tokenizer sidecar files for the
        candle backend. GGUF bases (llama backend) need neither.
      </div>
    </div>
  );
}
