import { useEffect, useRef } from "react";

/** Scrollable, auto-tailing log pane (CLI output mirror). */
export function LogPane({ lines }: { lines: string[] }) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [lines]);

  return (
    <div className="log-pane" ref={ref} aria-label="Job log">
      {lines.length === 0 ? (
        <div className="log-empty">No output yet.</div>
      ) : (
        lines.map((l, i) => (
          <div key={i} className="log-line">{l}</div>
        ))
      )}
    </div>
  );
}
