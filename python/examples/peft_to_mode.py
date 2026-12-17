"""Worked example: PEFT SQuAD-LoRA -> WeightSmithy mode -> generate.

Prereqs (gitignored, see top-level README):
  data/pretrained/smollm2-135M-instruct/{model.safetensors, adapter_model.safetensors,
                                          adapter_config.json, config.json, tokenizer.json}
Run from the repo root:  python python/examples/peft_to_mode.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import weightsmithy as ws

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
PRE = os.path.join(ROOT, "data/pretrained/smollm2-135M-instruct")
BASE = os.path.join(PRE, "model.safetensors")
OUT_MODE = os.path.join(ROOT, "data/squad-lora.json")

print(ws.import_lora(
    adapter=os.path.join(PRE, "adapter_model.safetensors"),
    adapter_config=os.path.join(PRE, "adapter_config.json"),
    base=BASE,
    name="squad-lora",
    out=OUT_MODE,
).strip())

report = ws.verify(BASE, OUT_MODE)
print(f"verify passed={report['passed']} tensors={len(report['tensors'])}")

gen_kw = dict(config=os.path.join(PRE, "config.json"),
              tokenizer=os.path.join(PRE, "tokenizer.json"),
              max_tokens=32)
prompt = "Question: What is photosynthesis? Answer:"
base_out = ws.generate_real(BASE, prompt, **gen_kw)
patched = ws.generate_real(BASE, prompt, modes=[OUT_MODE], **gen_kw)
print("BASE   :", repr(base_out["text"][:120]))
print("PATCHED:", repr(patched["text"][:120]))
print(f"agreement: {ws.verify.__name__} n/a; tokens base={len(base_out['tokens'])} patched={len(patched['tokens'])}")
