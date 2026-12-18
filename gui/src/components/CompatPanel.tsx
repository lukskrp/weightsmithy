import type { CompatReport } from "../lib/types";

function NameList({ title, names }: { title: string; names: string[] }) {
  if (names.length === 0) return null;
  return (
    <div className="compat-list">
      <div className="compat-list-title">
        {title} ({names.length})
      </div>
      <ul className="mono">
        {names.slice(0, 5).map((n) => (
          <li key={n}>{n}</li>
        ))}
        {names.length > 5 && <li>…and {names.length - 5} more</li>}
      </ul>
    </div>
  );
}

/** Compatibility verdict panel shown under the tuned picker. */
export function CompatPanel({ compat }: { compat: CompatReport }) {
  const badge =
    compat.verdict === "ok"
      ? <span className="badge badge-ok">Compatible</span>
      : compat.verdict === "warn"
        ? <span className="badge badge-warn">Compatible with warnings</span>
        : <span className="badge badge-bad">Incompatible</span>;

  return (
    <div className="card">
      <div className="card-title">
        Base ↔ tuned compatibility {badge}
      </div>
      <div className="compat-counts">
        <span><strong>{compat.shared}</strong> shared tensors</span>
        <span><strong>{compat.onlyBase.length}</strong> base-only</span>
        <span><strong>{compat.onlyTuned.length}</strong> tuned-only</span>
        <span><strong>{compat.shapeMismatch.length}</strong> shape mismatches</span>
      </div>
      {compat.warnings.map((w, i) => (
        <div key={i} className="banner banner-warn">{w}</div>
      ))}
      <NameList title="Shape mismatches" names={compat.shapeMismatch} />
      <NameList title="Only in base" names={compat.onlyBase} />
      <NameList title="Only in tuned" names={compat.onlyTuned} />
    </div>
  );
}
