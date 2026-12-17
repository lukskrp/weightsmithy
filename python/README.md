# Python shim for WeightSmithy

Thin wrapper around the Rust `weightsmithy` CLI binary. No training here:
train with your usual toolkit (PEFT/TRL/…), then represent, verify, and
deploy the result as a WeightSmithy mode.

## Install

```sh
pip install ./python          # from the repo root; installs the `weightsmithy` console script
```

The Python package does not bundle the Rust binary (yet). Point the shim at
one with `$WEIGHTSMITHY_BIN`, put `weightsmithy` on `PATH`, or drop a binary
at `weightsmithy/_bin/weightsmithy(.exe)` inside the package. In a repo
checkout, `target/debug` / `target/release` builds are found automatically.

The llama.cpp backend additionally needs a featured build
(`cargo build -p weightsmithy-cli --features llama`).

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
