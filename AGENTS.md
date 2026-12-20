# WeightSmithy — agent workflow guide

WeightSmithy represents fine-tunes as **small, auditable recipe files
(“modes”, JSON) over a frozen base model**. Base files are never modified.
The canonical agent task: given a base model and a fine-tuned version of it,
extract the recipe, verify it, and from then on keep only
**base + recipe (KBs–MBs)** and delete the tuned checkpoint.

There is **no training capability** — training happens elsewhere
(PEFT/TRL/…). WeightSmithy starts at the adapter/checkpoint boundary.

## Get the CLI binary

```sh
cargo build -p weightsmithy-cli                 # core (candle backend)
cargo build -p weightsmithy-cli --features llama # + llama.cpp/GGUF GPU path
# or: pip install weightsmithy / weightsmithy[hub] / weightsmithy[mcp]
```

The Python shim (`python/weightsmithy/_core.py`) wraps the same binary:
`diff_recipe`, `verify`, `generate_real`, `hub_fetch`, `push_mode`, …

## The recipe-extraction loop (CLI, agent-executable)

```sh
BIN=weightsmithy   # or ./target/debug/weightsmithy.exe

# 0) (optional) fetch the pair from the Hub
huggingface-cli download <base-repo>  --local-dir models/base
huggingface-cli download <tuned-repo> --local-dir models/tuned

# 1) PLAN (seconds): slice plan as JSON, nothing fitted or written
$BIN diff-recipe --base models/base/model.safetensors \
                 --tuned models/tuned/model.safetensors \
                 --name my-recipe --dry-run out.ws.json

# 2) EXTRACT: --progress streams JSONL events on stderr
$BIN diff-recipe --base … --tuned … --name my-recipe \
                 --max-rel-err 0.05 --max-rank 8 --progress out.ws.json

# 3) VERIFY against the frozen base (hash binding + budgets)
$BIN verify models/base/model.safetensors out.ws.json

# 4) FIDELITY (behavior preservation) + attach evidence to the recipe
$BIN fidelity --model … --mode out.ws.json \
              --prompts "P1, P2" --max-tokens 32 --attach
$BIN verify models/base/model.safetensors out.ws.json --require-fidelity

# 5) COMPARE generation: pristine vs patched (JSON: text + tokens)
$BIN generate-real --model … --prompt "…" --max-tokens 40
$BIN generate-real --model … --modes out.ws.json --prompt "…" --max-tokens 40
```

Backends: `--backend candle` (safetensors/GGUF dequantized, CPU, needs
`--config`/`--tokenizer` for safetensors) or `--backend llama` (GGUF,
needs a `--features llama` build; `fidelity` defaults: `.gguf`→llama,
otherwise candle).

### Machine contracts (parse these, don't scrape prose)

- **Dry-run stdout:** `{"slices":[{patch_name,group,base_tensor,tuned_tensor,
  out,inn,experts,base_dtype,tuned_dtype}…], "unmatched":[…], "total_slices":N}`
- **Progress events (stderr JSONL):**
  `{"type":"unmatched","tensor":…}` (up front) ·
  `{"type":"progress","done":i,"total":N,"label":<patch_name>}` per slice ·
  `{"type":"refused","tensor":…,"reason":…}` ·
  `{"type":"done","passed":bool,"refused":N,"unmatched":N,"patches":N,"bytes_est":N}`
- **Extract stdout:** full `DiffRecipeReport` JSON —
  `{mode, base_id, tuned_id, tensors[], unmatched[], passed, refused, total_bytes_est}`.
- **Fidelity stdout:** `FidelityReport` JSON printed *before* the pass/fail
  bail — always parse it: `{prompts, agreement, base_ppl, patched_ppl,
  ppl_delta_frac, seed, passed, backend, backend_version, gguf_architecture,…}`.
- **Verify stdout:** report JSON `{mode, base_id, passed, tensors[], file_bytes}`.

### Exit-code semantics (important!)

- `diff-recipe`: when tensors are refused/unmatched it **still writes the
  mode file and report, then exits non-zero**. Judge completeness from the
  `done` event / `report.passed` / `report.refused`, never the exit code alone.
- `fidelity`: prints the report, then bails non-zero if thresholds fail
  (defaults: agreement ≥ 0.5, ppl drift ≤ +10%). A “failure” here means
  *behavior changed* — correct for transformative edits (personas), wrong
  for preservation recipes. Report the numbers; don't hide them.
- `verify`: prints the report, then bails non-zero if `passed` is false.

### The refusal loop (normal agent behavior, not an error state)

Exact recipes exist only when the delta has low-rank/sparse structure
(LoRA-origin fine-tunes extract **exactly**). If `done.refused > 0`:

1. Re-run with looser `--max-rel-err` (e.g. 0.05 → 0.25) and/or higher
   `--max-rank`, re-check `passed` + fidelity.
2. If refusals persist, say so plainly with the tensor names — do **not**
   silently substitute an approximate recipe for an exact one.

### Caveats

- Extract from **pre-quantization** tuned weights when possible. A Q4 tuned
  file’s delta includes quantization noise everywhere → approximate fits.
  (Importing the original LoRA adapter via `import-lora` is exact instead.)
- The recipe binds to the base by **sha256** (`base_sha256`): verify fails
  closed on the wrong base revision. Use the exact ancestor weights.
- MoE **router tensors are refused by policy**; per-expert MLP edits work
  (`<tensor>.E{n}` patches).
- Default recipe budget is 100 MB (`--max-bytes`); full-rank retrains
  legitimately refuse — that's the honest boundary, not a bug.
- Proven architectures today: Llama-family dense and OLMoE (MoE).

## MCP server (optional, for MCP-only clients)

```sh
pip install "weightsmithy[mcp]"
weightsmithy-mcp            # stdio transport; or: python -m weightsmithy.mcp_server
```

Tools: `plan_diff` (dry-run), `extract_recipe` (progress events +
report summary), `verify_recipe`, `fidelity_check`, `generate_compare`
(base vs patched token-prefix agreement). Implementation:
`python/weightsmithy/mcp_server.py` (thin wrapper over this CLI; the CLI
remains the source of truth).

## GUI

`gui/` contains a Tauri+React wizard implementing this same loop
(steps 1–10). Agents with a shell don't need it; it's there for humans.

## Tests

```sh
cargo test --workspace                                        # Rust core
python -m unittest discover -s python/tests                   # shim + agent rehearsal
# (in gui/) npm test                                          # wizard UI
```

`python/tests/test_agent_workflow.py` is the executable form of this
document: tiny-pair plan/extract/verify + refusal loop (always), plus the
SmolLM2 verify→fidelity→attach→generate-compare leg when fixtures exist
under `data/pretrained/` (skipped otherwise).
