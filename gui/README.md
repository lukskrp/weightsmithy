# WeightSmithy Wizard (GUI)

Step-by-step desktop wizard for the core WeightSmithy flow:
**base + fine-tune → extract recipe → verify → delete fine-tune → keep
base + small recipe file.**

Stack: **Tauri v2** shell, **React + TypeScript** (Vite), **Zustand**
state, **Vitest** tests, **Playwright-core** smoke test. The Rust backend
(`src-tauri/`) is a thin broker around the bundled `weightsmithy` CLI
**sidecar** (llama CPU flavor); all heavy lifting stays in the CLI.

## Develop

Prerequisites: Rust (stable), Node 22+, and (Windows) WebView2 — preinstalled
on Windows 10/11. Linux additionally needs Tauri's system deps
(`libwebkit2gtk-4.1-dev` etc. — see `.github/workflows/gui.yml`).

```sh
# 1. Build the CLI once (provides the sidecar binary)
cargo build --release -p weightsmithy-cli --features llama

# 2. Stage it where Tauri expects external binaries
cd gui
npm install
npm run stage:sidecar        # copies ../target/release/weightsmithy(.exe)
                             # to src-tauri/binaries/weightsmithy-<triple>

# 3. Run the wizard in dev mode
npm run tauri dev            # Vite on http://localhost:1420 + native window
```

Without Tauri (browser preview / tests), `npm run dev` serves the same UI
in display-only mode: pickers and checks report that the desktop app is
required, which is also how the Playwright smoke runs it.

## Test

```sh
npm test                     # Vitest (store gating, compat, parsers, screens)
npm run smoke                # build + vite preview + Playwright-core (Brave
                             # if found, else bundled Chromium); screenshot
                             # lands at e2e/smoke.png
```

Set `PLAYWRIGHT_BRAVE_PATH=/path/to/brave` to force a specific browser
executable for the smoke test.

## Build installers

```sh
npm run tauri build          # bundles in src-tauri/target/release/bundle/
```

CI (`.github/workflows/gui.yml`) builds the sidecar + bundles on
Windows/Linux/macOS and uploads them as artifacts.

## Layout

- `src/store.ts` — Zustand wizard state machine + step gating rules
- `src/screens/` — one component per wizard step
- `src/components/` — Stepper, FileDrop, ModelPicker, CompatPanel, LogPane, ProgressCard
- `src/lib/tauri.ts` — typed Tauri command wrappers (sidecar run/stream/cancel)
- `src/lib/cliEvents.ts` — parser for the CLI `--progress` JSONL event stream
- `src-tauri/src/lib.rs` — sidecar spawn/stream/cancel, disk/file probes

## Status

P0 (scaffolding), P1 (environment check, base/tuned pickers,
compatibility pre-check), P2 (extraction settings, dry-run plan
preview, streaming extraction run), P3 (verify, fidelity with
report attach, side-by-side test generation) and P4 (save/move
recipe, verify-gated delete-to-Recycle-Bin reclaim, finish screen
with inference snippets) are implemented. Packaging polish (P5)
follows the plan in
`~/.opencode/plan/weightsmithy-gui-wizard-plan.md`.
