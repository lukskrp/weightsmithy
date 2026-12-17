# WeightSmithy
Editor, "weight engine" of LLM/transformer weights, edit and set individual weights through individual presets, exclude or include weights.

I'm making this since I'm tired of seeing different fine tunes of different models, requiring a full download of different model weights.
I am to make WeightSmithy, integrated with a custom inference engine at first, and experimenting, proving the concept at sub 10B active/dense parameter models first.

## Status (phased build toward final shape)

Rust-first workspace. `BaseWeights` covers safetensors + GGUF (candle dequantize-on-read).
Modes are small files applied at load time: sparse per-neuron deltas, residual-stream
directions, or LoRA factors — never full weight copies. Engine wraps existing runtimes.

- [x] Milestone 1.1 — `stats`: per-layer dumps (`cargo run -p weightsmithy-cli -- stats data/tiny.safetensors`)
- [x] Milestone 1.2 — prompt-diff machinery: `data/theme_example.json` + `diff-weights` on snapshots
- [x] Milestone 1.3 PoC — `apply`: in-memory patch, base file never touched (`data/terse-poc.json`)
- [x] Milestone 2.1 — contrastive captures: `data/captures_example.json` (N pairs, one activation key, seed)
- [x] Milestone 2.2 — RepE directions: `extract-direction --method mean|top-pc` (reading vs contrast vector + `mean_cosine`)
- [x] Milestone 2.3 — bake to weights: `bake-mode --tensor layer0.weight --alpha --threshold` (rank-1 `W'=(I-alpha·r r^T)W`, sparsified)
- [x] Milestone 2.4 — fluency gate: `verify` (base binding, touched fraction, max delta, norm drift budgets)
- [x] Milestone 2.5 — composition: `apply-stack --modes a,b` with conflict log (later wins)
- [x] Milestone 3.1 — wrapped engine: `InferenceEngine` trait (`TinyWrappedEngine` proof backend; `llama-cpp-2`/`candle` plug in later)
- [x] Milestone 3.2 — load-time patching: `generate --modes ...` applies stack before first token, base never touched
- [x] Milestone 3.3 — live introspection: `inspect` dumps `engine.input/hidden/logits` per forward
- [x] Milestone 3.4 — no-reload switching: `switch_modes()` resets from cached base + clears activation cache (covered by test)
- [x] Milestone 1.4 — GGUF loader: candle-backed dequantize-on-read (F32/F16/BF16, Q4/Q5/Q8 blocks, all K-quants); `stats`/`generate`/`bake-mode` verified at parity with safetensors (`data/tiny.gguf`)
- [x] Live candle tracing: engine forward runs on candle CPU `matmul`; `trace_hidden()` is deterministic + prompt-sensitive (tested); `inspect` dumps the live trace
- [x] Real-model candle hooks: `weightsmithy-trace` — real 2-layer decoder transformer (rmsnorm + masked MHA + MLP + residuals, LM head) with per-layer `resid_pre/attn_out/resid_mid/mlp_out/resid_post` hooks; last-token LAT readout; zero-ablation causality proof; `trace` + `trace-captures` CLI close the loop to `extract-direction`
- [x] Phase A — RoPE + KV-cache + generation: interleaved `rope_i` tables (hand-verified), per-layer `KvCache` stepwise decoding, greedy + temperature + top-k sampling, per-step `StepTrace` hooks during generation; cache-equivalence test
- [x] Phase B — real SmolLM2-135M: GQA + halves-RoPE + SwiGLU, HF/GGUF weight mapping with transpose-on-load, `tokenizers` BPE, `generate-real`/`perplexity` CLI; ppl 5.0 gate; live sweep layers 2-8 at cosine 0.89-0.92; bake→verify→generate loop with late-diverging mode
- [x] Phase C — llama.cpp backend (`--features llama`): GGUF byte-patching (F32/F16 exact-ish, all quants via dequant→patch→requant), `LlamaEngine` behind `InferenceEngine`, 10/10 prefix-token parity vs candle on Q8_0, late-diverging patched generation on F16 *and* Q8_0
- [x] Mode v2, M1 — direction encoding: `kind: direction` stores the vector, materialized at load (`terse-dir.json`: 13 KB vs 1.5 MB sparse, same behavior)
- [x] Mode v2, M2 — LoRA encoding: `kind: lora` rank-r factors, all linear layers (`terse-lora.json`: 48 KB pretty / 8.4 KB payload); sparse/direction/LoRA proven behavior-identical on the same edit
- [x] Mode v2, M3 — llama materialization: direction/LoRA → f32/F16 GGUF bytes; same late divergence through llama.cpp as candle
- [x] Mode v2, M4 — verify v2: `--max-bytes` file budget (default 100 MB), `fidelity` command (greedy agreement + ppl drift, `--attach`), `verify --require-fidelity` fails closed; thresholds calibrated on SmolLM2 (agreement 1.0 vs 0.125 blowup)
- [x] Mode v2, M5 — ladder docs below: concept docs, honest boundary, compat statement
- [x] Steer-add (runtime-steering fallback): `direction` + `rule: steer-add` on `blocks.{layer}.{resid_pre|mid|post}` adds alpha·v during generation (no weight change); `bake-mode --as-steer`; threaded through generate/fidelity; llama refuses with guidance. Measured: +alpha amplifies, −alpha suppresses; |α|≤10 sub-threshold here, α=−100 flips (calibrate per model)

## Modes: what a mode file is (v2 ladder)

A mode is a small JSON file applied to a frozen base model at load time. It never
stores full weights — it stores the *generator* of the edit, at one of three rungs:

| Rung | `kind` | Stores | Typical size | Covers |
|---|---|---|---|---|
| Surgical | `sparse-coo` | per-element indices + deltas | KBs | ROME-style edits, weight toggles |
| Direction | `direction` + `rule: biproj` | one vector + alpha | ~13 KB | abliteration baked into residual writers (`o_proj`, `down_proj`) |
| Steering | `direction` + `rule: steer-add` | one vector + alpha | ~13 KB | runtime activation steering (no weight change; needs activation hooks, so candle-only) |
| Low-rank | `lora` | rank-r A/B factors | ~8 KB at r=1 | fine-tune-style edits on **any** linear layer (q/k/v/o, gate/up/down) |

Direction (biproj) patches materialize as the rank-1 projection `W' = (I − α·r·rᵀ)W`
at load; steer-add patches skip weights entirely and add `α·v` to the named residual
stream during generation; LoRA patches as `W' = W + (α/r)·B·A`. Sparse patches apply
directly. All rungs stack with last-wins semantics and identical conflict logging.
(+alpha *amplifies* the steered direction, −alpha suppresses it — opposite of bake-alpha,
which removes; calibrate magnitude per model, see M4 notes.)

**The honest boundary.** A mode can only be small when the edit has low-dimensional
structure (a direction, a low-rank factor, a sparse set). An arbitrary full fine-tune
that touches every parameter with full-rank changes has no such structure — expressing
it *exactly* costs as much as the model itself. WeightSmithy does not pretend otherwise:
the `--max-bytes` budget (default 100 MB) rejects such files loudly. What modes replace
is not the 500 MB download — it is the *second, third, and tenth* 500 MB download for
every variant (abliterated, terse, persona...), each of which today ships as a full
checkpoint but is expressible as KBs of direction or LoRA factors over one shared base.

**v1 → v2 compatibility.** v1 files (no `kind` field, `format_version: 1`) load unchanged:
missing `kind` defaults to `sparse-coo`, and format versions 1 and 2 are both accepted.
v2 writers emit `format_version: 2`. No existing fixture changed; `apply`/`verify` on v1
files behave exactly as before (see repro below).

## Layout

- `crates/weightsmithy-core` — `BaseWeights` trait, `WeightStats`, Mode v1+v2 (`sparse-coo`, `direction`, `lora`), `materialize_deltas` shared by load + verify, `FidelityReport`
- `crates/weightsmithy-loader-safetensors` — read-only F32/F16/BF16/F64 view
- `crates/weightsmithy-loader-gguf` — candle `gguf_file` parse, streaming `sha256` base-id, all dtypes dequantized to f32
- `crates/weightsmithy-analyze` — `stats_report`, `diff_snapshots`, `PromptSet`/`DiffReport`, `repe::{ContrastCapture, Direction, extract_direction}`
- `crates/weightsmithy-modes` — JSON save/load, base-id verify, `verify`/`verify_file` fluency + byte budgets, `token_agreement`, fidelity plumbing
- `crates/weightsmithy-engine` — `InferenceEngine` trait + `TinyWrappedEngine` (candle-traced forward, load-time patch, live activations, `switch_modes`, `trace_hidden`)
- `crates/weightsmithy-trace` — real candle transformer (byte tokenizer, deterministic splitmix init, RoPE halves+interleaved, GQA, SwiGLU, greedy/temp/**top-k** sampling) + per-layer hooks + per-step `StepTrace` records during generation + `build_capture`/`build_sweep`(+`_ids`) into `ContrastCapture` + `from_llama_map` HF/GGUF loader + `nll` + `generate_ids`
- `crates/weightsmithy-llama` — `patch_gguf_bytes` (sparse + materialized direction/LoRA; F32 exact, F16 half-roundtrip, quants via dequant→patch→requant) + `LlamaEngine` (temp-copy load, greedy/temp sampling, in-place `reload`, `InferenceEngine` impl with honest empty activations)
- `crates/weightsmithy-cli` — `stats`, `diff-weights`, `apply`, `apply-stack`, `extract-direction`, `bake-mode` (`--from-direction`/`--as-lora`), `verify` (`--max-bytes`, `--require-fidelity`), `fidelity` (`--attach`), `generate`, `inspect`, `trace`, `trace-captures` (toy or `--model/--config/--tokenizer` real path), `generate-trace` (`--temperature/--top-k`, per-step trace in output), `generate-real` (`--backend candle|llama`, `--modes`, `--top-k`), `perplexity` (+ `examples/gen_tiny.rs`, loader `examples/gen_tiny_gguf.rs` fixture generators)

## Reproduce the tiny-model proofs

```sh
cargo test --workspace
cargo run -p weightsmithy-cli --example gen_tiny
./target/debug/weightsmithy stats data/tiny.safetensors
./target/debug/weightsmithy diff-weights data/snap_a.json data/snap_b.json --theme terse-vs-verbose --seed 42
./target/debug/weightsmithy apply data/tiny.safetensors data/terse-poc.json
```

## Reproduce the Phase 2 RepE loop

```sh
# 2.1 captures -> 2.2 directions (mean = reading vector, top-pc = contrast vector)
./target/debug/weightsmithy extract-direction data/captures_example.json --method top-pc data/direction_toppc.json
./target/debug/weightsmithy extract-direction data/captures_example.json --method mean data/direction_mean.json
# 2.3 bake direction into sparse mode (alpha=strength, threshold=sparsity)
./target/debug/weightsmithy bake-mode data/tiny.safetensors data/direction_toppc.json --tensor layer0.weight --alpha 1.0 --threshold 0.01 --name terse-repe data/terse-repe.json
./target/debug/weightsmithy bake-mode data/tiny.safetensors data/direction_mean.json --tensor layer0.weight --alpha 0.3 --threshold 0.2 --name terse-repe-soft data/terse-repe-soft.json
# 2.4 verify (full-strength correctly FAILS gate; soft PASSES)
./target/debug/weightsmithy verify data/tiny.safetensors data/terse-repe.json || true
./target/debug/weightsmithy verify data/tiny.safetensors data/terse-repe-soft.json
# 2.5 stack composes with conflict log (index 1 overwritten by later mode)
./target/debug/weightsmithy apply-stack data/tiny.safetensors --modes data/terse-poc.json,data/terse-repe-soft.json
```

## Reproduce the Phase 3 wrapped engine

```sh
# base behavior (verbose) vs RepE-soft shift (logits move, still verbose) vs flip-demo (terse)
./target/debug/weightsmithy generate data/tiny.safetensors --prompt "Explain photosynthesis tersely." --max-tokens 4
./target/debug/weightsmithy generate data/tiny.safetensors --prompt "Explain photosynthesis tersely." --modes data/terse-repe-soft.json --max-tokens 4
./target/debug/weightsmithy generate data/tiny.safetensors --prompt "Explain photosynthesis tersely." --modes data/flip-demo.json --max-tokens 4
# live introspection
./target/debug/weightsmithy inspect data/tiny.safetensors --prompt "Explain photosynthesis tersely." --modes data/flip-demo.json
```

## Reproduce the live tracing loop (real-model candle hooks)

```sh
# dump per-layer hooks for one prompt (resid_pre/attn_out/resid_mid/mlp_out/resid_post + logits)
./target/debug/weightsmithy trace --prompt "hello leaves"
# proper generation: RoPE + KV-cache, greedy / temperature / top-k; output carries per-step traces
./target/debug/weightsmithy generate-trace --prompt "hello leaves" --max-tokens 12
./target/debug/weightsmithy generate-trace --prompt "hello leaves" --max-tokens 12 --temperature 0.7 --seed 7 --top-k 40
# build live captures from T+/T- pairs, per layer (sweep triage input)
./target/debug/weightsmithy trace-captures --concept terse --plus "terse leaves","terse rivers" --minus "verbose leaves","verbose rivers" --layer all --seed 42 data/live-caps.json
# layer 1 separates (cosine ~0.60), layer 0 does not (~0.09) — bake from the winner
./target/debug/weightsmithy extract-direction data/live-caps.layer1.json --method top-pc data/live-dir.json
```

## Reproduce the standard-adapter import (real rank-8 PEFT LoRA)

One-time downloads into `data/pretrained/smollm2-135M-instruct/` (gitignored):
269 MB instruct base + tokenizer + config, 9.8 MB SQuAD LoRA (`nadaashraff/smollm2-135m-squad-lora`, rank 8, all 7 linears).

```sh
# import: PEFT naming -> 210 v2 lora patches, alpha from adapter_config.json
./target/debug/weightsmithy import-lora --adapter data/pretrained/smollm2-135M-instruct/adapter_model.safetensors --adapter-config data/pretrained/smollm2-135M-instruct/adapter_config.json --base data/pretrained/smollm2-135M-instruct/model.safetensors --name squad-lora data/squad-lora.json
./target/debug/weightsmithy verify data/pretrained/smollm2-135M-instruct/model.safetensors data/squad-lora.json   # PASSES (gentle adapter: drift ~0.003)
# the adapter genuinely steers: base answers fluently, adapted model goes extractive/degenerate off-format
./target/debug/weightsmithy generate-real --model .../model.safetensors --config ... --tokenizer ... --prompt "Question: What is photosynthesis? Answer:" --max-tokens 32
./target/debug/weightsmithy generate-real --model .../model.safetensors --config ... --tokenizer ... --prompt "Question: What is photosynthesis? Answer:" --max-tokens 32 --modes data/squad-lora.json
# fidelity correctly FAILS it (agreement 0.09, ppl +16%): transformative edits fail a preservation gate, as designed
./target/debug/weightsmithy fidelity --model ... --config ... --tokenizer ... --mode data/squad-lora.json --prompts "Question: What is photosynthesis? Answer:","Question: Who wrote Hamlet? Answer:" --max-tokens 16 --attach
./target/debug/weightsmithy verify data/pretrained/smollm2-135M-instruct/model.safetensors data/squad-lora.json --require-fidelity
```

## Reproduce the export/import loop (GGUF adapter roundtrip)

```sh
# export: v2 LoRA mode -> standard llama.cpp adapter GGUF (needs --features llama build)
./target/debug/weightsmithy export-lora --base data/pretrained/smollm2-135M/model-f16.gguf --modes data/real-terse-lora-f16.json --out /tmp/terse-export.gguf
# import: GGUF adapter -> v2 mode (file alpha + arch read in-band, GGUF names
# remapped to HF when the base is safetensors, arch mismatch refused)
./target/debug/weightsmithy import-lora --adapter /tmp/terse-export.gguf --base data/pretrained/smollm2-135M/model-f16.gguf --name terse-lora-rt /tmp/terse-rt.json
./target/debug/weightsmithy verify data/pretrained/smollm2-135M/model-f16.gguf /tmp/terse-rt.json   # PASSES
# roundtripped mode generates byte-identical tokens to the original via --backend llama
```

Scaling note (fixed 2026-12-16): llama.cpp applies `file_alpha/rank` itself at
apply time (`get_scale`), so the exporter folds `alpha` — not `alpha/rank` —
into B with file alpha 1.0. The old folding was off by 1/rank for rank > 1
(rank-1 e2e proofs were unaffected, which is why it survived this long).
Live rank-2 proof (sensitive by construction — full vs half diverge at token ~11):
```sh
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/smollm2-135M/model-f16.gguf --prompt "Answer tersely: photosynthesis." --max-tokens 40 --modes data/rank2-proof-full.json            # A: adapter path
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/smollm2-135M/model-f16.gguf --prompt "Answer tersely: photosynthesis." --max-tokens 40 --modes data/rank2-proof-full.json,data/rank2-proof-tiny.json  # B: byte path, same edit
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/smollm2-135M/model-f16.gguf --prompt "Answer tersely: photosynthesis." --max-tokens 40 --modes data/rank2-proof-half.json,data/rank2-proof-tiny.json  # C: byte path, half strength
# result: A and B byte-identical (adapter == v2 math at rank 2); A vs C agree
# only 0.23 — under the old folding A would have matched C instead.
```

## Reproduce steer-add (runtime steering, no weight changes)

```sh
# bake: store the 576-float direction as a steer-add on blocks.5.resid_post (13 KB, touches 0 weights)
./target/debug/weightsmithy bake-mode data/pretrained/smollm2-135M/model.safetensors data/real-dir.layer5.json --tensor model.layers.5.mlp.down_proj.weight --alpha 1.0 --as-steer --stream resid_post --name terse-steer data/real-terse-steer.json
./target/debug/weightsmithy verify data/pretrained/smollm2-135M/model.safetensors data/real-terse-steer.json   # touched 0, drift 0.0
# generate with steering active (note the "applying N steer intervention(s)" line)
./target/debug/weightsmithy generate-real --model ... --config ... --tokenizer ... --prompt "Answer tersely: photosynthesis." --max-tokens 24 --modes data/real-terse-steer.json
# fidelity measures WITH steering applied; llama backend refuses steer modes (no activation hooks there)
./target/debug/weightsmithy fidelity --model ... --config ... --tokenizer ... --mode data/real-terse-steer.json --prompts ... --max-tokens 16
```

Steering semantics (measured, not assumed): `+alpha` *amplifies* the direction, `-alpha`
*suppresses* it (opposite of bake-alpha, which removes). Magnitude must be calibrated:
unit-norm directions at |alpha|<=10 leave greedy decoding unchanged on the test prompt
(verify the machinery is live, not the idea dead — unit tests pin exact application);
alpha=-100 flips generation. Rule of thumb: scale alpha to the residual stream, not to 1.

## Reproduce M4 (file-size budget + fidelity gate)

```sh
# byte budget: 13 KB direction file vs 100-byte budget fails with a file-level reason
./target/debug/weightsmithy verify data/pretrained/smollm2-135M/model.safetensors data/real-terse-dir.json --max-bytes 100
# fidelity: greedy agreement + perplexity drift, base vs patched (defaults: agreement >= 0.5, ppl delta <= 10%)
./target/debug/weightsmithy fidelity --model ... --config ... --tokenizer ... --mode data/real-terse-lora.json --prompts "Answer tersely: leaves.","The capital of France is" --max-tokens 16
# attach the report, then verify fails closed without it and passes with it
./target/debug/weightsmithy fidelity --model ... --config ... --tokenizer ... --mode data/real-terse-dir.json --prompts ... --max-tokens 16 --attach
./target/debug/weightsmithy verify data/pretrained/smollm2-135M/model.safetensors data/real-terse-dir.json --require-fidelity
# Phase 4: same gate via the llama backend (GGUF bases incl. MoE; no config/tokenizer needed).
# Reports carry provenance (backend, version, arch, prompt texts, calibration hash).
# Measured: SmolLM2 Q8 agreement 0.78 / ppl -1.3% (llama) vs 0.81 / -0.3% (candle), both PASSED;
# OLMoE exp37-half agreement 1.0 PASSED; exp37-full on haiku calibration ppl 81.6 -> 84.4.
./target/debug/weightsmithy fidelity --backend llama --model data/pretrained/smollm2-135M/model-q8_0.gguf --mode data/real-terse-q8-dir.json --prompts "Answer tersely: photosynthesis.","The capital of France is" --attach
./target/debug/weightsmithy verify data/pretrained/smollm2-135M/model-q8_0.gguf data/real-terse-q8-dir.json --require-fidelity
./target/debug/weightsmithy fidelity --backend llama --model data/pretrained/olmoe-1b-7b/OLMoE-1B-7B-0924-Instruct-f16.gguf --mode data/olmoe-exp37-half.json --prompts "Write a haiku about the sea:","Photosynthesis in one sentence:" --attach
```

## Reproduce Mode v1 vs v2 (direction-first storage)

```sh
# v2: store the 576-float direction itself (13 KB) instead of 43k sparse entries (1.5 MB)
./target/debug/weightsmithy bake-mode data/pretrained/smollm2-135M/model.safetensors data/real-dir.layer5.json --tensor model.layers.5.mlp.down_proj.weight --alpha 1.0 --from-direction --name terse-dir data/real-terse-dir.json
./target/debug/weightsmithy verify data/pretrained/smollm2-135M/model.safetensors data/real-terse-dir.json
# v2 LoRA rung: same edit as a rank-1 adapter (48 KB pretty / 8.4 KB payload = r·(in+out)·4) — works on every linear layer
./target/debug/weightsmithy bake-mode data/pretrained/smollm2-135M/model.safetensors data/real-dir.layer5.json --tensor model.layers.5.mlp.down_proj.weight --alpha 1.0 --as-lora --name terse-lora data/real-terse-lora.json
./target/debug/weightsmithy verify data/pretrained/smollm2-135M/model.safetensors data/real-terse-lora.json
# all three encodings diverge from base identically late ("Glucose is then used to make" vs base "...simple sugar that")
./target/debug/weightsmithy generate-real --model ... --config ... --tokenizer ... --prompt "Answer tersely: photosynthesis." --max-tokens 24 --modes data/real-terse-lora.json
# v1 sparse files load and verify exactly as before (format_version 1 accepted)
./target/debug/weightsmithy apply data/tiny.safetensors data/terse-poc.json
```

## Reproduce M3 (direction/LoRA through llama.cpp — needs --features llama build)

```sh
# bake both v2 encodings against the F16 GGUF (13 KB direction, 48 KB rank-1 LoRA)
./target/debug/weightsmithy bake-mode data/pretrained/smollm2-135M/model-f16.gguf data/real-dir.layer5.json --tensor blk.5.ffn_down.weight --alpha 1.0 --from-direction --name terse-dir-f16 data/real-terse-dir-f16.json
./target/debug/weightsmithy bake-mode data/pretrained/smollm2-135M/model-f16.gguf data/real-dir.layer5.json --tensor blk.5.ffn_down.weight --alpha 1.0 --as-lora --name terse-lora-f16 data/real-terse-lora-f16.json
# base vs patched on llama.cpp: same late divergence as the candle path ("...used to make" vs "...simple sugar that")
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/smollm2-135M/model-f16.gguf --prompt "Answer tersely: photosynthesis." --max-tokens 24
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/smollm2-135M/model-f16.gguf --prompt "Answer tersely: photosynthesis." --max-tokens 24 --modes data/real-terse-dir-f16.json
# K-quant boundary LIFTED: direction mode on Q8_0 applies via dequant→patch→requant (verify the drift, then generate)
./target/debug/weightsmithy bake-mode data/pretrained/smollm2-135M/model-q8_0.gguf data/real-dir.layer5.json --tensor blk.5.ffn_down.weight --alpha 1.0 --from-direction --name terse-q8-dir data/real-terse-q8-dir.json
./target/debug/weightsmithy verify data/pretrained/smollm2-135M/model-q8_0.gguf data/real-terse-q8-dir.json
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/smollm2-135M/model-q8_0.gguf --prompt "Answer tersely: photosynthesis." --max-tokens 24 --modes data/real-terse-q8-dir.json
```

## Reproduce Phase B (real SmolLM2-135M — needs downloads, gitignored)

```sh
# one-time: 269 MB BF16 safetensors + tokenizer + config into data/pretrained/
# perplexity gate on clean English (expect ~5; transpose bugs score in the hundreds)
./target/debug/weightsmithy perplexity --model data/pretrained/smollm2-135M/model.safetensors --config data/pretrained/smollm2-135M/config.json --tokenizer data/pretrained/smollm2-135M/tokenizer.json --text "Photosynthesis is the process by which green plants ..."
# greedy generation + sampling
./target/debug/weightsmithy generate-real --model ... --config ... --tokenizer ... --prompt "The capital of France is" --max-tokens 24
# live sweep on the real model: layers 2-8 separate terse/verbose at cosine 0.89-0.92
./target/debug/weightsmithy trace-captures --concept terse --plus "Answer tersely: leaves.",... --minus "Answer verbosely: leaves.",... --layer all --seed 42 --model ... --config ... --tokenizer ... data/real-caps.json
./target/debug/weightsmithy extract-direction data/real-caps.layer5.json --method top-pc data/real-dir.layer5.json
# bake layer-5 direction into down_proj, verify, generate base vs mode (diverges late = surgical)
./target/debug/weightsmithy bake-mode data/pretrained/smollm2-135M/model.safetensors data/real-dir.layer5.json --tensor model.layers.5.mlp.down_proj.weight --alpha 1.0 --threshold 0.01 --name terse-smol-full data/real-terse-full.json
./target/debug/weightsmithy verify data/pretrained/smollm2-135M/model.safetensors data/real-terse-full.json
./target/debug/weightsmithy generate-real --model ... --prompt "Answer tersely: photosynthesis." --max-tokens 24
./target/debug/weightsmithy generate-real --model ... --prompt "Answer tersely: photosynthesis." --max-tokens 24 --modes data/real-terse-full.json
```

Layer sweep (top-pc `mean_cosine`, 4 terse/verbose pairs, `resid_post`):
layers 2/3/4/5/6/7/8 ≈ 0.91/0.92/0.92/0.92/0.92/0.91/0.89; layer 0 ≈ 0.28; layers 9-11 ≈ 0.21-0.29; layers 12-28 < 0.14 (layer 29 ≈ 0.25). Mid-early concentration, far above the random-init 0.60 ceiling — real semantic signal.

## Reproduce Phase C (llama.cpp backend — needs the C++ toolchain)

Prerequisites (one time): LLVM (libclang), CMake, MSVC Build Tools. Static CRT is
already forced repo-wide (`.cargo/config.toml`); set per shell:
`$env:LIBCLANG_PATH="C:\Program Files\LLVM\bin"`, `$env:CMAKE_MSVC_RUNTIME_LIBRARY="MultiThreaded"`.
Build with `cargo build -p weightsmithy-cli --features llama` (compiles llama.cpp, ~2 min first time).

GPU offload (optional): build with `--features llama-cuda` instead (needs the CUDA
toolkit on PATH / `$CUDA_PATH`; compiles ggml-cuda, several minutes first time), then
pass `--n-gpu-layers N` (0 = CPU; a large N offloads every layer that fits VRAM) to
`generate-real`, `llama-switch`, or `fidelity --backend llama`. Prebuilt alternatives:
the `+llama.cuda` Python wheel (bundled CUDA runtime, see `python/README.md`).

```sh
# same Q8_0 GGUF, greedy both backends — first 10 tokens identical, then natural kernel drift
./target/debug/weightsmithy generate-real --model data/pretrained/smollm2-135M/model-q8_0.gguf --config ... --tokenizer ... --prompt "The capital of France is" --max-tokens 16
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/smollm2-135M/model-q8_0.gguf --prompt "The capital of France is" --max-tokens 16
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/olmoe-1b-7b/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf --prompt "Write a haiku about the sea:" --max-tokens 40 --n-gpu-layers 99  # CUDA build: full offload
# no-reload switching: LoRA-only modes apply as a runtime adapter (KB file, no model rewrite).
# generate-real prints "using runtime LoRA adapter" and applies it per fresh context;
# byte-for-byte identical tokens to the rematerialized path on the same edit:
./target/debug/weightsmithy bake-mode data/pretrained/smollm2-135M/model-f16.gguf data/real-dir.layer5.json --tensor blk.5.ffn_down.weight --alpha 1.0 --as-lora --name terse-lora-f16 data/real-terse-lora-f16.json
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/smollm2-135M/model-f16.gguf --prompt "Answer tersely: photosynthesis." --max-tokens 24 --modes data/real-terse-lora-f16.json
# live switching: load once, generate, switch in place, generate again.
# adapter->adapter needs no model reload (~3.8s adapter init, 384-byte file,
# vs ~8.2s rematerialize+reload of the 271MB base on the byte path):
./target/debug/weightsmithy llama-switch --model data/pretrained/smollm2-135M/model-f16.gguf --prompt "Answer tersely: photosynthesis." --max-tokens 24 --modes-b data/real-terse-lora-f16.json
# K-quant boundary LIFTED: direction/LoRA/sparse modes apply to quantized tensors via
# dequantize→patch→requant (see M3 section above for the late-diverging proof); the
# verify norm-drift gate is the guard — measure, don't assume
```

## Reproduce Phase 0/1 (OLMoE-1B-7B first contact + MoE name maps)

```sh
# one-time downloads into data/pretrained/olmoe-1b-7b/ (gitignored):
# bartowski/OLMoE-1B-7B-0924-Instruct-GGUF (Apache 2.0, imatrix quants of allenai/OLMoE-1B-7B-0924-Instruct)
#   OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf (3.92 GB, sha256:3bd9ec48…40e1fe) — daily driver
#   OLMoE-1B-7B-0924-Instruct-f16.gguf (12.89 GB, sha256:44124e35…087130) — exact-math proofs
# first contact: general.architecture reads olmoe, 195 tensors (64 experts/layer top-8), sane greedy output on both files
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/olmoe-1b-7b/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf --prompt "Photosynthesis in one sentence:" --max-tokens 32
# tensor inventory with per-family shapes: see data/olmoe-inventory.md
# Phase 1 maps: HF mlp.experts.{e}.{gate,up,down}_proj <-> GGUF blk.N.ffn_{gate,up,down}_exps (+.E{e} per-expert suffix),
# mlp.gate <-> ffn_gate_inp (router: refused, not mapped for patching), q/k_norm <-> attn_{q,k}_norm
# Phase 2 (expert-LoRA rank-N proof): rank-2 shared pair on blk.5.ffn_down_exps (drift 0.46, verify PASSED).
# A (adapter, 3-D file) vs B (byte, same edit) are byte-identical over 40 tokens; C (byte, half alpha) diverges ~token 19.
# stock llama.cpp applies MoE LoRA through per-expert 3-D tensors — a 2-D shared pair segfaults, so the writer emits 3-D.
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/olmoe-1b-7b/OLMoE-1B-7B-0924-Instruct-f16.gguf --prompt "Photosynthesis in one sentence:" --max-tokens 40 --modes data/olmoe-exp-proof-full.json            # A: adapter path
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/olmoe-1b-7b/OLMoE-1B-7B-0924-Instruct-f16.gguf --prompt "Photosynthesis in one sentence:" --max-tokens 40 --modes data/olmoe-exp-proof-full.json,data/olmoe-exp-proof-tiny.json  # B: byte path, same edit
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/olmoe-1b-7b/OLMoE-1B-7B-0924-Instruct-f16.gguf --prompt "Photosynthesis in one sentence:" --max-tokens 40 --modes data/olmoe-exp-proof-half.json,data/olmoe-exp-proof-tiny.json  # C: byte path, half strength
# F1 (per-expert .E addressing): expert 37 was found by a routed-expert scan (alpha 32 flips it at
# token 11; E17 never routes on this prompt). Fixtures use the alpha 16/8 pair; full needs an
# explicit slice-drift budget because one expert's delta is concentrated in 1/64 of the stack.
# A/B are byte-identical; C (half) matches base on this prompt — sensitive by construction.
./target/debug/weightsmithy verify data/pretrained/olmoe-1b-7b/OLMoE-1B-7B-0924-Instruct-f16.gguf data/olmoe-exp37-full.json --max-norm-drift 1.0
./target/debug/weightsmithy verify data/pretrained/olmoe-1b-7b/OLMoE-1B-7B-0924-Instruct-f16.gguf data/olmoe-exp37-half.json
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/olmoe-1b-7b/OLMoE-1B-7B-0924-Instruct-f16.gguf --prompt "Write a haiku about the sea:" --max-tokens 40 --modes data/olmoe-exp37-full.json            # A: adapter path (.E37)
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/olmoe-1b-7b/OLMoE-1B-7B-0924-Instruct-f16.gguf --prompt "Write a haiku about the sea:" --max-tokens 40 --modes data/olmoe-exp37-full.json,data/olmoe-exp-proof-tiny.json  # B: byte path, same edit
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/olmoe-1b-7b/OLMoE-1B-7B-0924-Instruct-f16.gguf --prompt "Write a haiku about the sea:" --max-tokens 40 --modes data/olmoe-exp37-half.json,data/olmoe-exp-proof-tiny.json  # C: byte path, half strength
```

## Reproduce Phase 3 (diff-recipe: original -> finetune)

```sh
# exact recovery: a known rank-1 LoRA finetune is recovered at rel err ~3e-7 (unit-tested
# in core/modes; e2e verified by materializing data/real-terse-lora.json into a tuned
# safetensors copy and diffing it back — verify PASSED on the recovered mode).
# real pair, safetensors (committed report: data/diff-recipe-smollm2-report.json):
#   tol 0.05 -> REFUSED by the 100 MB budget (40 patches fit, 232 refused) — a full
#   instruct finetune is not a small edit. tol 0.25 -> complete approximate recipe
#   (272 rank-1/8 LoRA patches, median rel err 0.91: rank-8 captures ~17% energy).
./target/debug/weightsmithy diff-recipe --base data/pretrained/smollm2-135M/model.safetensors --tuned data/pretrained/smollm2-135M-instruct/model.safetensors --name smollm2-instruct-recipe --max-rel-err 0.25 --emit-script reproduce.sh /tmp/smollm2-instruct-mode.json
# real MoE pair, GGUF F16 (base: allenai/OLMoE-1B-7B-0924-GGUF olmoe-1b-7b-0924-f16.gguf,
# sha256:89342470…395b9; tuned: bartowski Instruct F16 above). Layer-5 filtered run:
# 196/196 patches (attention + all 192 expert slices), 0 refused, median rel err 0.978
# (rank-8 captures ~4% energy) — same honest answer. Report: data/diff-recipe-olmoe-layer5-report.json
./target/debug/weightsmithy diff-recipe --base data/pretrained/olmoe-1b-7b/olmoe-1b-7b-0924-f16.gguf --tuned data/pretrained/olmoe-1b-7b/OLMoE-1B-7B-0924-Instruct-f16.gguf --name olmoe-layer5-recipe --tensors blk.5.attn_q.weight,blk.5.attn_k.weight,blk.5.attn_v.weight,blk.5.attn_output.weight,blk.5.ffn_down_exps,blk.5.ffn_gate_exps,blk.5.ffn_up_exps --emit-script reproduce.sh /tmp/olmoe-layer5-mode.json
# SQuAD-LoRA full-vs-adapter comparison (committed: data/diff-recipe-squad-comparison.json):
# materialize the adapter into a full tuned safetensors, diff it back, and compare.
# Recovered 210/210 patches, worst materialized-delta rel diff 3.6e-6 (f32 rounding),
# generation identical across tuned-full / base+original / base+recovered on both prompts.
# (--noise-mult 0: the adapter's ~0.3% drift sits below the BF16 noise heuristic.)
./target/debug/weightsmithy import-lora --adapter data/pretrained/smollm2-135M-instruct/adapter_model.safetensors --adapter-config data/pretrained/smollm2-135M-instruct/adapter_config.json --base data/pretrained/smollm2-135M-instruct/model.safetensors --name squad-lora data/squad-lora.json
./target/debug/weightsmithy diff-recipe --base data/pretrained/smollm2-135M-instruct/model.safetensors --tuned /tmp/smol-squad-tuned-f32.safetensors --name squad-recovered --max-rel-err 0.001 --noise-mult 0 /tmp/squad-recovered.json
```

## Python shim (`python/`)

Thin wrapper over the CLI binary (train elsewhere, patch here):

```sh
pip install ./python
python -m unittest discover -s python/tests   # 3 tests (verify + exact diff-recipe)
```

```python
import weightsmithy as ws
ws.import_lora(adapter="adapter_model.safetensors", adapter_config="adapter_config.json",
               base="model.safetensors", name="squad-lora", out="squad-lora.json")
report = ws.verify("model.safetensors", "squad-lora.json")   # dict report
out = ws.generate_real("model.safetensors", "Question: ... Answer:",
                       config="config.json", tokenizer="tokenizer.json",
                       modes=["squad-lora.json"])
recipe = ws.diff_recipe("model.safetensors", "tuned.safetensors",
                        "my-recipe", "recipe.json", max_rel_err=0.001, noise_mult=0)
```

Binary discovery: `$WEIGHTSMITHY_BIN`, bundled `weightsmithy/_bin/`, `PATH`, then
repo `target/debug|release` builds. Worked example: `python/examples/peft_to_mode.py`
(and the matching `.ipynb`).

Platform wheels with the binary bundled (CI matrix in
`.github/workflows/wheels.yml`: 3 OSes × core/llama flavors; the llama flavor
carries a `+llama` local version so flavors never collide):

```sh
python python/scripts/build_wheel.py          # core wheel (2.9 MB)
python python/scripts/build_wheel.py --llama  # llama wheel (4.8 MB, --backend llama works)
python python/scripts/build_wheel.py --cuda   # +llama.cuda wheel (438 MB, bundled CUDA runtime)
pip install python/dist/weightsmithy-0.1.0*.whl
```

Sharded checkpoints: the safetensors loader accepts a shard directory or a
`model.safetensors.index.json` directly (headers parsed by seek, tensor bytes
read on demand — no whole-checkpoint residency), e.g.
`weightsmithy stats data/pretrained/olmoe-1b-7b-hf/` or with the index path.

Hub fetch/push (`pip install "weightsmithy[hub]"`): `ws.hub_fetch(...)` downloads
models/files, `ws.push_mode(...)` uploads a mode (creating the repo if needed),
and `diff-recipe --base-repo/--tuned-repo` makes the emitted reproduce script
fetch its inputs from the Hub first.

## Reproduce the GGUF path (milestone 1.4, parity with safetensors)

```sh
cargo run -p weightsmithy-loader-gguf --example gen_tiny_gguf
./target/debug/weightsmithy stats data/tiny.gguf
# identical means to the safetensors fixture: layer0.weight mean 2.5, layer1.bias mean 0.0
./target/debug/weightsmithy bake-mode data/tiny.gguf data/direction_mean.json --tensor layer0.weight --alpha 0.3 --threshold 0.2 --name terse-gguf data/terse-gguf.json
./target/debug/weightsmithy verify data/tiny.gguf data/terse-gguf.json
./target/debug/weightsmithy generate data/tiny.gguf --prompt "Explain photosynthesis tersely." --modes data/terse-gguf.json --max-tokens 3
# hidden shifts 61.0 -> 41.27, same graded edit as the safetensors path
```

Principles: base file NEVER modified; modes are small diffable JSON; runs are reproducible via seed + saved prompt sets.
