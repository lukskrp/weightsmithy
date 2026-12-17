# Python shim for WeightSmithy

Thin wrapper around the Rust `weightsmithy` CLI binary. No training here:
train with your usual toolkit (PEFT/TRL/…), then represent, verify, and
deploy the result as a WeightSmithy mode.

## Install

```sh
pip install ./python          # from the repo root; installs the `weightsmithy` console script
```

Wheels bundle the Rust binary (`weightsmithy/_bin/`): the default flavor is
core-only (2.9 MB); the `+llama` flavor adds the llama.cpp backend (4.8 MB,
needs `--backend llama` support at runtime):

```sh
pip install dist/weightsmithy-0.1.0-cp311-cp311-win_amd64.whl            # core
pip install dist/weightsmithy-0.1.0+llama-cp311-cp311-win_amd64.whl      # +llama
python python/scripts/build_wheel.py [--llama]   # rebuild either flavor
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
