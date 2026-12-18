import { useEffect, useState, type ReactNode } from "react";
import { onFilesDropped } from "../lib/tauri";

interface Props {
  title: string;
  hint: string;
  onFiles: (paths: string[]) => void;
  onClick?: () => void;
  children?: ReactNode;
}

/** Drag-and-drop target (OS files via Tauri events) + click-to-browse. */
export function FileDrop({ title, hint, onFiles, onClick, children }: Props) {
  const [active, setActive] = useState(false);

  useEffect(() => onFilesDropped((paths) => {
    setActive(false);
    onFiles(paths);
  }), [onFiles]);

  return (
    <div
      className={"file-drop" + (active ? " is-active" : "")}
      role="button"
      tabIndex={0}
      onClick={onClick}
      onKeyDown={(e) => {
        if ((e.key === "Enter" || e.key === " ") && onClick) {
          e.preventDefault();
          onClick();
        }
      }}
      onDragOver={(e) => {
        e.preventDefault();
        setActive(true);
      }}
      onDragLeave={() => setActive(false)}
      onDrop={(e) => {
        e.preventDefault();
        setActive(false);
      }}
    >
      <div className="file-drop-title">{title}</div>
      <div className="file-drop-hint">{hint}</div>
      {children}
    </div>
  );
}
