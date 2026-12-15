# WeightSmithy
Editor, "weight engine" of LLM/transformer weights, edit and set individual weights through individual presets, exclude or include weights.

I'm making this since I'm tired of seeing different fine tunes of different models, requiring a full download of different model weights.
I am to make WeightSmithy, integrated with a custom inference engine at first, and experimenting, proving the concept at sub 10B active/dense parameter models first.

## Status (phased build toward final shape)

Rust-first workspace. `BaseWeights` covers safetensors + GGUF (candle dequantize-on-read).
Granularity is per-neuron/element sparse overlays. Engine wraps existing runtimes.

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
- [x] Phase A — RoPE + KV-cache: interleaved `rope_i` tables (hand-verified rotation test), per-layer `KvCache` stepwise decoding, greedy + temperature sampling with seed, `generate-trace` CLI; cache-equivalence test (stepwise ≡ masked full forward); sweep still triages (layer1 cosine 0.60 vs layer0 0.09)

## Layout

- `crates/weightsmithy-core` — `BaseWeights` trait, `WeightStats`, Mode v1 (`sparse-coo` + `zeroed`), `apply_stack`, `bake_projection_patch`
- `crates/weightsmithy-loader-safetensors` — read-only F32/F16/BF16/F64 view
- `crates/weightsmithy-loader-gguf` — candle `gguf_file` parse, streaming `sha256` base-id, all dtypes dequantized to f32
- `crates/weightsmithy-analyze` — `stats_report`, `diff_snapshots`, `PromptSet`/`DiffReport`, `repe::{ContrastCapture, Direction, extract_direction}`
- `crates/weightsmithy-modes` — JSON save/load, base-id verify, `verify` fluency budgets + `VerifyReport`
- `crates/weightsmithy-engine` — `InferenceEngine` trait + `TinyWrappedEngine` (candle-traced forward, load-time patch, live activations, `switch_modes`, `trace_hidden`)
- `crates/weightsmithy-trace` — real candle transformer (byte tokenizer, deterministic splitmix init, RoPE halves+interleaved, GQA, SwiGLU) + per-layer hooks + `build_capture`/`build_sweep`(+`_ids`) into `ContrastCapture` + `from_llama_map` HF/GGUF loader + `nll` + `generate_ids`
- `crates/weightsmithy-llama` — `patch_gguf_bytes` (F32/F16 only) + `LlamaEngine` (temp-copy load, greedy/temp sampling, in-place `reload`, `InferenceEngine` impl with honest empty activations)
- `crates/weightsmithy-cli` — `stats`, `diff-weights`, `apply`, `apply-stack`, `extract-direction`, `bake-mode`, `verify`, `generate`, `inspect`, `trace`, `trace-captures` (toy or `--model/--config/--tokenizer` real path), `generate-trace`, `generate-real` (`--backend candle|llama`, `--modes`), `perplexity` (+ `examples/gen_tiny.rs`, loader `examples/gen_tiny_gguf.rs` fixture generators)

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
# proper generation: RoPE + KV-cache, greedy (deterministic) or temperature
./target/debug/weightsmithy generate-trace --prompt "hello leaves" --max-tokens 12
./target/debug/weightsmithy generate-trace --prompt "hello leaves" --max-tokens 12 --temperature 0.7 --seed 7
# build live captures from T+/T- pairs, per layer (sweep triage input)
./target/debug/weightsmithy trace-captures --concept terse --plus "terse leaves","terse rivers" --minus "verbose leaves","verbose rivers" --layer all --seed 42 data/live-caps.json
# layer 1 separates (cosine ~0.60), layer 0 does not (~0.09) — bake from the winner
./target/debug/weightsmithy extract-direction data/live-caps.layer1.json --method top-pc data/live-dir.json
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

```sh
# same Q8_0 GGUF, greedy both backends — first 10 tokens identical, then natural kernel drift
./target/debug/weightsmithy generate-real --model data/pretrained/smollm2-135M/model-q8_0.gguf --config ... --tokenizer ... --prompt "The capital of France is" --max-tokens 16
./target/debug/weightsmithy generate-real --backend llama --model data/pretrained/smollm2-135M/model-q8_0.gguf --prompt "The capital of France is" --max-tokens 16
# K-quant boundary, both directions:
./target/debug/weightsmithy bake-mode data/pretrained/smollm2-135M/model-q8_0.gguf data/real-dir.layer5.json --tensor blk.5.ffn_down.weight --alpha 1.0 --threshold 0.01 --name terse-q8 data/real-terse-q8.json
./target/debug/weightsmithy generate-real --model .../model-q8_0.gguf --config ... --tokenizer ... --prompt "..." --modes data/real-terse-q8.json   # works (dequant-apply)
./target/debug/weightsmithy generate-real --backend llama --model .../model-q8_0.gguf --prompt "..." --modes data/real-terse-q8.json                # clean refusal naming tensor+dtype
```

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
