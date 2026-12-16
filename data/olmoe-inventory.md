# OLMoE-1B-7B first-contact inventory (Phase 0)

Source: `bartowski/OLMoE-1B-7B-0924-Instruct-GGUF` (imatrix quants of
`allenai/OLMoE-1B-7B-0924-Instruct`; Apache 2.0). Base for the pair work is
`allenai/OLMoE-1B-7B-0924` (same repo family).

## Files (`data/pretrained/olmoe-1b-7b/`, gitignored)

| File | Size | SHA256 | Role |
|---|---|---|---|
| `OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf` | 3.92 GB | `3bd9ec48…40e1fe` | daily driver, full VRAM offload |
| `OLMoE-1B-7B-0924-Instruct-f16.gguf` | 12.89 GB | `44124e35…087130` | exact-math proofs |

## Identity (from GGUF metadata)

- `general.architecture = olmoe`, GGUF v3, `general.type = model`
- `general.base_model.0.repo_url = https://huggingface.co/allenai/OLMoE-1B-7B-0924-SFT`
- Hyperparams: 16 layers, hidden 2048, 16 attn heads (full MHA, kv=16),
  64 experts top-8, expert FFN 1024, vocab 50304, ctx 4096, RoPE base 10000
- Chat template present (`tokenizer.chat_template`, `<|user|>` / `<|assistant|>` turns)

## Tensor families (195 tensors)

Per layer (×16): `attn_q/k/v/output.weight` [2048×2048], `attn_q_norm`,
`attn_k_norm`, `attn_norm`, `ffn_norm` (vectors, 2048), expert stacks
`ffn_up_exps` [2048×1024×64], `ffn_gate_exps` [2048×1024×64],
`ffn_down_exps` [1024×2048×64], router `ffn_gate_inp` [2048×64].
Global: `token_embd.weight`, `output.weight` [2048×50304], `output_norm.weight`.
No dense MLP linears (MoE replaces them); no shared expert in 0924.

## First contact (2026-12-16)

Q4_K_M, prompt "Photosynthesis in one sentence:", 32 tokens, greedy:
"Plants use sunlight, water, and carbon dioxide to produce glucose and oxygen
through the process of photosynthesis." — sane, on-topic. (Trailing
instruction-tune rambling past the answer; not a defect for first contact.)

F16, same prompt: "Plants use sunlight, water, and carbon dioxide to produce
glucose and oxygen through a series of complex chemical reactions called
photosynthesis." — sane, on-topic. Both files load via `--backend llama`
with no arch or tensor errors.

## Phase 1 work list (from this inventory)

- Map expert stacks (`ffn_{up,gate,down}_exps`) — note the HF side is
  per-expert tensors (`mlp.experts.{e}.*`), GGUF side is stacked 3-D; the
  current 2-D LoRA assumptions do not cover this. Design decision required.
- Router `ffn_gate_inp` → refuse list (routing ≠ weight editing).
- Norm vectors (`attn_{q,k}_norm`, `attn_norm`, `ffn_norm`, `output_norm`) →
  skip list (1-D, LoRA-inapplicable; validation rejects anyway).
- `token_embd` / `output` → passthrough (standard layout; llama.cpp validates).
