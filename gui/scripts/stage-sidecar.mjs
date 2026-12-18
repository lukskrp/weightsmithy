// Stage the weightsmithy CLI sidecar into src-tauri/binaries/ with the
// target-triple suffix Tauri expects (externalBin: "binaries/weightsmithy").
//
// Source binary resolution:
//   1. $SIDECAR_SRC (explicit path)
//   2. <repo>/target/release/weightsmithy[.exe]
//   3. <repo>/target/debug/weightsmithy[.exe]
// Build a suitable one with:
//   cargo build --release -p weightsmithy-cli --features llama
import { execSync } from "node:child_process";
import { chmodSync, copyFileSync, existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const guiDir = dirname(dirname(fileURLToPath(import.meta.url)));
const repoRoot = dirname(guiDir);

function hostTriple() {
  try {
    const out = execSync("rustc -vV", { encoding: "utf8" });
    const m = out.match(/^host:\s*(.+)$/m);
    return m ? m[1].trim() : null;
  } catch {
    return null;
  }
}

const triple = process.env.SIDECAR_TRIPLE || hostTriple();
if (!triple) {
  console.error("Could not determine host triple (rustc -vV). Set SIDECAR_TRIPLE manually.");
  process.exit(1);
}

const exe = triple.includes("windows") ? ".exe" : "";
const candidates = [
  process.env.SIDECAR_SRC,
  join(repoRoot, "target", "release", `weightsmithy${exe}`),
  join(repoRoot, "target", "debug", `weightsmithy${exe}`),
].filter(Boolean);

const src = candidates.find((p) => existsSync(p));
if (!src) {
  console.error(
    "No weightsmithy binary found. Build one first:\n" +
      "  cargo build --release -p weightsmithy-cli --features llama\n" +
      "(or set SIDECAR_SRC=/path/to/weightsmithy)",
  );
  process.exit(1);
}

const destDir = join(guiDir, "src-tauri", "binaries");
mkdirSync(destDir, { recursive: true });
const dest = join(destDir, `weightsmithy-${triple}${exe}`);
copyFileSync(src, dest);
if (!exe) chmodSync(dest, 0o755);
console.log(`sidecar: ${src} -> ${dest}`);
