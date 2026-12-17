# Python shim for WeightSmithy

Thin wrapper around the Rust `weightsmithy` CLI binary. No training here:
train with your usual toolkit (PEFT/TRL/…), then represent, verify, and
deploy the result as a WeightSmithy mode.

## Install

```sh
pip install ./python          # from the repo root; installs the `weightsmithy` console script
```

Wheels bundle the Rust binary (`weightsmithy/_bin/`):

| Flavor | Version suffix | Size (win_amd64, cp311) | GPU | Notes |
|---|---|---|---|---|
| core | `0.1.0` | 2.9 MB | — | candle backend only |
| llama | `0.1.0+llama` | 4.8 MB | — | + llama.cpp (CPU) |
| cuda | `0.1.0+llama.cuda` | 438 MB | NVIDIA | + CUDA runtime bundled (cublas/cudart); Windows/Linux only |

The cuda flavor offloads to NVIDIA GPUs (`--n-gpu-layers`) and bundles the
CUDA runtime libraries — no toolkit install needed, just a recent NVIDIA
driver (≥ 550 recommended; the bundled runtime is CUDA 13.x on Windows
builds, 12.x on Linux CI builds — any newer driver works). Local proof
builds used a single architecture (`sm_86`); CI wheels target
`80;86;89;90` and may differ slightly in size:

```sh
pip install dist/weightsmithy-0.1.0-cp311-cp311-win_amd64.whl            # core
pip install dist/weightsmithy-0.1.0+llama-cp311-cp311-win_amd64.whl      # +llama (CPU)
pip install dist/weightsmithy-0.1.0+llama.cuda-cp311-cp311-win_amd64.whl # +llama.cuda (GPU)
python python/scripts/build_wheel.py [--llama] [--cuda]   # rebuild a flavor
```

Without a wheel, point the shim at a binary with `$WEIGHTSMITHY_BIN`, put
`weightsmithy` on `PATH`, or drop one at `weightsmithy/_bin/weightsmithy(.exe)`.
In a repo checkout, `target/debug` / `target/release` builds are found
automatically. The llama.cpp backend needs a featured build
(`cargo build -p weightsmithy-cli --features llama`, or
`--features llama-cuda` for GPU offload).

## Quickstart

```python
import weightsmithy as ws

# PEFT adapter -> v2 mode, verified against the base it was trained on
ws.import_lora(
    adapter="adapter_model.safetensors",
    adapter_config="adapter_config.json",
    base="model.safetensors",
    name="my-lora",
    out="my-lora.json",
)
report = ws.verify("model.safetensors", "my-lora.json")
print(report["passed"])
```

See `examples/peft_to_mode.py` (and the matching notebook) for the full
SQuAD-LoRA worked example, and the top-level README for `diff-recipe`
(original -> finetune) usage.

## Hub fetch/push (optional)

```sh
pip install "weightsmithy[hub]"
```

```python
import weightsmithy as ws
ws.hub_fetch("org/base-model", filename="model.safetensors", local_dir=".")
ws.push_mode("my-mode.json", "org/my-modes")   # creates the repo if needed; uses $HF_TOKEN
recipe = ws.diff_recipe("model.safetensors", "tuned.safetensors", "r", "recipe.json",
                        emit_script="reproduce.sh",
                        base_repo="org/base-model", tuned_repo="org/tuned-model")
# reproduce.sh now starts with huggingface-cli download lines for both inputs.
```
