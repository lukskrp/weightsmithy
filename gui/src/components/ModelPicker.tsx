import { useState } from "react";
import { FileDrop } from "../components/FileDrop";
import { cliRunText, diskFree, fileSize, pickModelFile } from "../lib/tauri";
import { buildModelInfo, dirName, formatBytes, parseStatsJson } from "../lib/modelInfo";
import type { ModelInfo } from "../lib/types";

interface Props {
  title: string;
  description: string;
  value: ModelInfo | null;
  onPicked: (info: ModelInfo) => void;
}

/** Shared base/tuned picker: drop or browse → sidecar `stats --json` → info card. */
export function ModelPicker({ title, description, value, onPicked }: Props) {
  const [loadingPath, setLoadingPath] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [driveFree, setDriveFree] = useState<number | null>(null);

  const load = async (path: string) => {
    setError(null);
    setLoadingPath(path);
    setDriveFree(null);
    try {
      const [size, statsText] = await Promise.all([
        fileSize(path),
        cliRunText(["stats", "--json", path]),
      ]);
      const info = buildModelInfo(path, size, parseStatsJson(statsText));
      onPicked(info);
      try {
        setDriveFree(await diskFree(dirName(path)));
      } catch {
        setDriveFree(null);
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setLoadingPath(null);
    }
  };

  const browse = async () => {
    const picked = await pickModelFile();
    if (picked) void load(picked);
  };

  return (
    <div>
      <h2>{title}</h2>
      <p className="lede">{description}</p>

      <FileDrop
        title={`Drop a .safetensors or .gguf file here`}
        hint="or click to browse"
        onFiles={(paths) => {
          if (paths[0]) void load(paths[0]);
        }}
        onClick={() => void browse()}
      >
        <button
          type="button"
          className="btn-primary"
          onClick={(e) => {
            e.stopPropagation();
            void browse();
          }}
        >
          Browse…
        </button>
      </FileDrop>

      {loadingPath && <p className="status">Reading tensor stats for {loadingPath}…</p>}
      {error && (
        <div className="banner banner-bad" role="alert">
          Could not read that file: {error}
        </div>
      )}

      {value && (
        <div className="card info-card">
          <div className="card-title">
            {value.name}{" "}
            <span className="badge">{value.format}</span>{" "}
            <span className="badge badge-soft">{value.archGuess}</span>
          </div>
          <dl className="info-grid">
            <dt>Path</dt>
            <dd className="mono">{value.path}</dd>
            <dt>Size</dt>
            <dd>{formatBytes(value.sizeBytes)}</dd>
            <dt>Tensors</dt>
            <dd>{value.stats.length}</dd>
            <dt>Dtypes</dt>
            <dd className="mono">{value.dtypes.join(", ") || "—"}</dd>
            <dt>Free space on this drive</dt>
            <dd>{driveFree != null ? formatBytes(driveFree) : "—"}</dd>
          </dl>
        </div>
      )}
    </div>
  );
}
