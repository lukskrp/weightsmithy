interface Props {
  done: number;
  total: number;
  label?: string;
}

/** Determinate progress bar (indeterminate shimmer when total is 0). */
export function ProgressCard({ done, total, label }: Props) {
  const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : null;
  return (
    <div className="progress-card">
      <div className="progress-track">
        <div
          className={"progress-fill" + (pct === null ? " is-loading" : "")}
          style={pct === null ? undefined : { width: `${pct}%` }}
        />
      </div>
      <div className="progress-text">
        {pct === null
          ? "Working…"
          : `${pct}% — ${done} of ${total} tensors${label ? ` (${label})` : ""}`}
      </div>
    </div>
  );
}
